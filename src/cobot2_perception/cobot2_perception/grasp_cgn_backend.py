"""Contact-GraspNet 기반 6-DoF 파지 추론 백엔드(지연 import 플러그인).

설계 원칙:
  - 순수 Python 계층: `rclpy` 비의존, 모듈 임포트 시점에 `torch`/`tensorflow`를 요구하지 않음.
  - CPU 전용 환경에서는 `mock_mode=True` 또는 단위 테스트용 주입 백엔드로 동일 파이프라인을 검증.
  - 외부 모델의 `Panda` 좌표계 규약(`+Z`=접근, `+X`=개폐, 원점=플랜지 기준)을
    `cobot2` 정식 규약(`+Z`=접근, `+Y`=개폐, `+X=-Panda_Y`, 원점=패드 파지 중심)으로 변환.
  - `filter_mode`:
      - `"raw"`: 모델 신뢰도 점수 1위 후보를 그대로 반환 (순수 모델 기준선 비교용).
      - `"filtered"`: `gpg_6dof`와 동일한 폭 한계·손목 중심 리치 마진(`ik_checker`)·
        RG2 7-링크 STL 충돌·깊이맵 자유공간 게이트를 통과한 최고 점수 후보를 반환.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .grasp_6dof_gpg import (
    Gpg6DConfig,
    _check_approach_free_space,
    _check_scene_stl_collision,
    _get_self_filter,
    _tip_z_for_width,
    _voxel_downsample,
    extract_scene_planes,
)
from .grasp_types import GraspEstimate, yaw_deg_from_quat
from .urdf_self_filter import UrdfMeshSelfFilter


# ---------------------------------------------------------------------------
# 설정 및 결과 데이터 모델
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CgnConfig:
    """Contact-GraspNet 추론 및 후보 필터링 파라미터."""

    checkpoint_dir: str = ""
    filter_mode: str = "filtered"          # "raw" | "filtered"
    max_width_m: float = 0.095             # RG2 최대 가용 파지 폭
    min_width_m: float = 0.005
    panda_grasp_depth_m: float = 0.1034    # Panda base origin -> 패드 접촉 중심 (+Z)
    local_regions: bool = True
    forward_passes: int = 1
    z_range_m: Tuple[float, float] = (0.15, 1.50)
    device: str = "cuda"
    mock_mode: bool = False
    enable_free_space_gate: bool = True
    enable_stl_collision: bool = True
    max_candidates_out: int = 10


@dataclass(frozen=True)
class CgnRawGrasp:
    """단일 모델 예측 결과 (`base_link` 정규화 완료 상태)."""

    grasp_center_m: Tuple[float, float, float]
    quat_xyzw: Tuple[float, float, float, float]
    approach_axis: Tuple[float, float, float]
    closing_axis: Tuple[float, float, float]
    width_m: float
    open_width_m: float
    model_score: float
    contact_pt_m: Optional[Tuple[float, float, float]] = None
    tip_z_m: float = 0.0
    min_scene_dist_m: Optional[float] = None


@dataclass
class CgnSelection:
    """Contact-GraspNet 후보 선정 및 필터링 진단 결과."""

    best: Optional[CgnRawGrasp]
    top_candidates: List[CgnRawGrasp] = field(default_factory=list)
    total_predicted: int = 0
    passed_count: int = 0
    rejected_reasons: Dict[str, int] = field(default_factory=dict)
    filter_mode: str = "filtered"
    model_name: str = "contact_graspnet"
    inference_ms: float = 0.0
    error_reason: str = ""


# ---------------------------------------------------------------------------
# Panda <-> cobot2 좌표계 변환
# ---------------------------------------------------------------------------

def _rg2_open_width_m(width_m: float, max_open_m: float = 0.095) -> float:
    return max(0.025, min(float(max_open_m), float(width_m) + 0.022))


def panda_pose_to_cobot2_matrix(
    T_panda: np.ndarray,
    *,
    panda_grasp_depth_m: float = 0.1034,
) -> np.ndarray:
    """Contact-GraspNet Panda 4×4 포즈를 `cobot2` TCP 규약 4×4 포즈로 변환한다.

    Panda 규약 (contact_graspnet 공식):
      - 원점: gripper base (`panda_hand`)
      - `+Z`: 접근축 (손가락 끝 방향)
      - `+X`: 개폐축 (손가락 사이)
      - `+Y`: 직교축
    `cobot2` 규약 (`docs/interface_contract.md`):
      - 원점: RG2 패드 파지 중심 (`p_base + Z_panda * panda_grasp_depth_m`)
      - `+Z`: 접근축 (`+Z_panda`)
      - `+Y`: 닫힘축 (`+X_panda`)
      - `+X`: `Y × Z = X_panda × Z_panda = -Y_panda` (`det(R) = +1` 오른손 좌표계)
    """
    T = np.asarray(T_panda, dtype=np.float64).reshape(4, 4)
    x_p = T[:3, 0]
    y_p = T[:3, 1]
    z_p = T[:3, 2]

    z_c = z_p / max(1e-12, float(np.linalg.norm(z_p)))
    y_c = x_p - float(np.dot(x_p, z_c)) * z_c
    y_norm = float(np.linalg.norm(y_c))
    if y_norm < 1e-9:
        # 퇴화 입력 방어: y_p 기준 직교화
        x_c = -y_p + float(np.dot(y_p, z_c)) * z_c
        x_c /= max(1e-12, float(np.linalg.norm(x_c)))
        y_c = np.cross(z_c, x_c)
    else:
        y_c /= y_norm
        x_c = np.cross(y_c, z_c)
        x_c /= max(1e-12, float(np.linalg.norm(x_c)))

    T_out = np.eye(4, dtype=np.float64)
    T_out[:3, 0] = x_c
    T_out[:3, 1] = y_c
    T_out[:3, 2] = z_c
    T_out[:3, 3] = T[:3, 3] + float(panda_grasp_depth_m) * z_c
    return T_out


def convert_cam_grasps_to_base(
    pred_grasps_cam: np.ndarray,
    scores: np.ndarray,
    openings: Optional[np.ndarray],
    T_base_cam: np.ndarray,
    *,
    contact_pts_cam: Optional[np.ndarray] = None,
    panda_grasp_depth_m: float = 0.1034,
    max_open_m: float = 0.095,
    default_width_m: float = 0.060,
) -> List[CgnRawGrasp]:
    """카메라 optical 좌표계의 Contact-GraspNet 출력을 `base_link` 정규 후보 목록으로 변환한다."""
    grasps_arr = np.asarray(pred_grasps_cam, dtype=np.float64)
    if grasps_arr.size == 0:
        return []
    grasps_arr = grasps_arr.reshape(-1, 4, 4)
    scores_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = min(grasps_arr.shape[0], scores_arr.shape[0])
    if n == 0:
        return []

    T_bc = np.asarray(T_base_cam, dtype=np.float64).reshape(4, 4)
    has_open = openings is not None and np.asarray(openings).size >= n
    open_arr = np.asarray(openings, dtype=np.float64).reshape(-1) if has_open else None
    has_cp = contact_pts_cam is not None and np.asarray(contact_pts_cam).size >= 3 * n
    cp_arr = np.asarray(contact_pts_cam, dtype=np.float64).reshape(-1, 3) if has_cp else None

    out: List[CgnRawGrasp] = []
    for i in range(n):
        T_cam_c2 = panda_pose_to_cobot2_matrix(
            grasps_arr[i], panda_grasp_depth_m=panda_grasp_depth_m
        )
        T_base_c2 = T_bc @ T_cam_c2
        R_b = T_base_c2[:3, :3]
        p_b = T_base_c2[:3, 3]
        if not (np.all(np.isfinite(R_b)) and np.all(np.isfinite(p_b))):
            continue
        quat = tuple(round(float(v), 5) for v in Rotation.from_matrix(R_b).as_quat())
        z_appr = tuple(round(float(v), 5) for v in R_b[:, 2])
        y_close = tuple(round(float(v), 5) for v in R_b[:, 1])
        w_m = float(open_arr[i]) if open_arr is not None else float(default_width_m)
        if not math.isfinite(w_m) or w_m <= 0.0:
            w_m = float(default_width_m)
        cp_b: Optional[Tuple[float, float, float]] = None
        if cp_arr is not None:
            cp_v = T_bc[:3, :3] @ cp_arr[i] + T_bc[:3, 3]
            if np.all(np.isfinite(cp_v)):
                cp_b = (round(float(cp_v[0]), 5), round(float(cp_v[1]), 5), round(float(cp_v[2]), 5))
        sc = float(scores_arr[i])
        if not math.isfinite(sc):
            continue
        out.append(
            CgnRawGrasp(
                grasp_center_m=(round(float(p_b[0]), 5), round(float(p_b[1]), 5), round(float(p_b[2]), 5)),
                quat_xyzw=quat,
                approach_axis=z_appr,
                closing_axis=y_close,
                width_m=round(w_m, 4),
                open_width_m=round(_rg2_open_width_m(w_m, max_open_m=max_open_m), 4),
                model_score=round(sc, 4),
                contact_pt_m=cp_b,
            )
        )
    out.sort(key=lambda g: g.model_score, reverse=True)
    return out


# ---------------------------------------------------------------------------
# 지연 import 백엔드 (GPU 환경 전용 contact_graspnet_pytorch + CPU mock)
# ---------------------------------------------------------------------------

def _depth_mask_to_point_cloud_cam(
    depth_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    mask_2d: Optional[np.ndarray],
    z_range_m: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """정렬 깊이맵과 마스크를 카메라 optical 좌표계 3D 점군으로 역투영한다."""
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    dm = np.asarray(depth_m, dtype=np.float64)
    z_lo, z_hi = float(z_range_m[0]), float(z_range_m[1])
    valid = np.isfinite(dm) & (dm > z_lo) & (dm < z_hi)
    ys, xs = np.where(valid)
    z = dm[ys, xs]
    pc_full = np.column_stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z])
    if mask_2d is None:
        return pc_full, np.empty((0, 3), dtype=np.float64)
    m = np.asarray(mask_2d)
    if m.shape[:2] != dm.shape[:2]:
        return pc_full, np.empty((0, 3), dtype=np.float64)
    seg_vals = m[ys, xs]
    pc_obj = pc_full[seg_vals > 127]
    return pc_full, pc_obj


class ContactGraspNetBackend:
    """`contact_graspnet_pytorch` 지연 로드 어댑터 (`mock_mode=True` 시 CPU 합성 후보 생성).

    주의: Core 계층에서 `sys.path`를 조작하거나 패키지를 자동 설치하지 않는다.
    GPU PC 환경에 `contact_graspnet_pytorch`와 체크포인트가 미리 설치되어 있어야 한다.
    """

    def __init__(self, config: Optional[CgnConfig] = None) -> None:
        self.config = config or CgnConfig()
        self._estimator: Any = None
        self._global_cfg: Any = None
        self._loaded_key: Optional[Tuple[str, str]] = None

    @property
    def model_name(self) -> str:
        return "contact_graspnet_mock" if self.config.mock_mode else "contact_graspnet"

    def _ensure_loaded(self) -> None:
        cfg = self.config
        if cfg.mock_mode:
            return
        key = (str(cfg.checkpoint_dir), str(cfg.device))
        if self._estimator is not None and self._loaded_key == key:
            return
        if not cfg.checkpoint_dir:
            raise RuntimeError(
                "Contact-GraspNet 체크포인트 경로(`cgn_checkpoint_dir`)가 비어 있습니다."
            )
        try:
            from contact_graspnet_pytorch import config_utils  # type: ignore[import-not-found]
            from contact_graspnet_pytorch.contact_grasp_estimator import GraspEstimator  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "contact_graspnet_pytorch가 설치되어 있지 않습니다. "
                "GPU PC 환경에서 src/cobot2_perception/requirements-cgn.txt를 참고해 설치하세요."
            ) from exc
        global_cfg = config_utils.load_config(cfg.checkpoint_dir, batch_size=cfg.forward_passes)
        estimator = GraspEstimator(global_cfg)
        estimator.build_network()
        estimator.load_weights(cfg.checkpoint_dir)
        self._global_cfg = global_cfg
        self._estimator = estimator
        self._loaded_key = key

    def _predict_mock(
        self,
        pc_obj_cam: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: Tuple[float, float, float, float],
        z_range_m: Tuple[float, float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """CPU 전용 파이프라인 검증용 결정론적 Panda 포맷 후보 생성."""
        if pc_obj_cam.shape[0] < 8:
            return (
                np.empty((0, 4, 4), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0, 3), dtype=np.float64),
            )
        p_lo = np.percentile(pc_obj_cam, 2.0, axis=0)
        p_hi = np.percentile(pc_obj_cam, 98.0, axis=0)
        c_cam = 0.5 * (p_lo + p_hi)
        span = np.maximum(p_hi - p_lo, 0.025)
        w_est = float(np.clip(min(span[0], span[1]), 0.020, 0.080))
        d_off = float(self.config.panda_grasp_depth_m)

        # 카메라 +Z 정면(1위), +25° 기울임(2위), 반대/측면(3위) Panda 포즈 합성
        specs = [
            (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), 0.82),
            (np.array([0.38, 0.0, 0.925]), np.array([0.925, 0.0, -0.38]), 0.68),
            (np.array([-0.42, 0.25, 0.87]), np.array([0.0, 1.0, -0.28]), 0.55),
        ]
        grasps, scores, openings, cps = [], [], [], []
        for z_a, x_o, sc in specs:
            z_a = z_a / np.linalg.norm(z_a)
            x_o = x_o - float(np.dot(x_o, z_a)) * z_a
            x_o /= np.linalg.norm(x_o)
            y_o = np.cross(z_a, x_o)
            T = np.eye(4, dtype=np.float64)
            T[:3, 0] = x_o
            T[:3, 1] = y_o
            T[:3, 2] = z_a
            T[:3, 3] = c_cam - d_off * z_a
            grasps.append(T)
            scores.append(sc)
            openings.append(w_est)
            cps.append(c_cam)
        return (
            np.asarray(grasps, dtype=np.float64),
            np.asarray(scores, dtype=np.float64),
            np.asarray(openings, dtype=np.float64),
            np.asarray(cps, dtype=np.float64),
        )

    def predict(
        self,
        *,
        depth_m: np.ndarray,
        intrinsics: Tuple[float, float, float, float],
        target_mask: np.ndarray,
        T_base_cam: np.ndarray,
        seg_id: int = 1,
    ) -> Tuple[List[CgnRawGrasp], float]:
        """정렬 깊이맵·마스크에서 `base_link` 정규 `CgnRawGrasp` 목록과 추론 시간(ms)을 반환한다."""
        cfg = self.config
        t0 = time.perf_counter()
        if cfg.mock_mode:
            _, pc_obj = _depth_mask_to_point_cloud_cam(depth_m, intrinsics, target_mask, cfg.z_range_m)
            grasps_cam, scores, openings, cps = self._predict_mock(pc_obj, depth_m, intrinsics, cfg.z_range_m)
        else:
            self._ensure_loaded()
            fx, fy, cx, cy = (float(v) for v in intrinsics)
            cam_K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
            segmap = np.where(np.asarray(target_mask) > 127, int(seg_id), 0).astype(np.int32)
            depth_f32 = np.asarray(depth_m, dtype=np.float32)
            pc_full, pc_segments, _ = self._estimator.extract_point_clouds(
                depth_f32,
                cam_K,
                segmap=segmap,
                rgb=None,
                skip_border_objects=False,
                z_range=cfg.z_range_m,
            )
            if int(seg_id) not in pc_segments or pc_segments[int(seg_id)].shape[0] < 8:
                return [], (time.perf_counter() - t0) * 1000.0
            pred_grasps_cam, pred_scores, contact_pts, gripper_openings = self._estimator.predict_scene_grasps(
                pc_full,
                pc_segments=pc_segments,
                local_regions=bool(cfg.local_regions),
                filter_grasps=True,
                forward_passes=int(cfg.forward_passes),
            )
            key = int(seg_id)
            grasps_cam = pred_grasps_cam.get(key, np.empty((0, 4, 4)))
            scores = pred_scores.get(key, np.empty((0,)))
            openings = gripper_openings.get(key, None) if isinstance(gripper_openings, dict) else None
            cps = contact_pts.get(key, None) if isinstance(contact_pts, dict) else None

        infer_ms = (time.perf_counter() - t0) * 1000.0
        cands = convert_cam_grasps_to_base(
            grasps_cam,
            scores,
            openings,
            T_base_cam,
            contact_pts_cam=cps,
            panda_grasp_depth_m=cfg.panda_grasp_depth_m,
            max_open_m=cfg.max_width_m,
        )
        return cands, infer_ms


# ---------------------------------------------------------------------------
# 공통 후처리 필터 (`raw` vs `filtered`) 및 GraspEstimate 어댑터
# ---------------------------------------------------------------------------

def select_cgn_grasp(
    candidates_base: Sequence[CgnRawGrasp],
    *,
    target_pts_base: Optional[np.ndarray] = None,
    scene_pts_base: Optional[np.ndarray] = None,
    depth_visibility: Optional[Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]] = None,
    self_filter: Optional[UrdfMeshSelfFilter] = None,
    ik_checker: Optional[Callable[[np.ndarray, Tuple[float, float, float, float]], bool]] = None,
    config: Optional[CgnConfig] = None,
    model_name: str = "contact_graspnet",
    inference_ms: float = 0.0,
) -> CgnSelection:
    """변환 완료된 Contact-GraspNet 후보 목록을 `raw` 또는 `filtered` 모드로 선정한다."""
    cfg = config or CgnConfig()
    mode = (cfg.filter_mode or "filtered").strip().lower()
    ordered = sorted(candidates_base, key=lambda g: g.model_score, reverse=True)
    if not ordered:
        return CgnSelection(
            best=None,
            total_predicted=0,
            passed_count=0,
            rejected_reasons={"no_model_candidates": 1},
            filter_mode=mode,
            model_name=model_name,
            inference_ms=inference_ms,
            error_reason="Contact-GraspNet이 유효한 파지 후보를 반환하지 않았습니다.",
        )

    if mode == "raw":
        k = max(1, int(cfg.max_candidates_out))
        return CgnSelection(
            best=ordered[0],
            top_candidates=ordered[:k],
            total_predicted=len(ordered),
            passed_count=len(ordered),
            rejected_reasons={},
            filter_mode="raw",
            model_name=model_name,
            inference_ms=inference_ms,
        )

    # filtered: gpg_6dof와 동일한 폭·리치·STL 충돌·깊이맵 자유공간 게이트 재사용
    gpg_cfg = Gpg6DConfig()
    sf = _get_self_filter(self_filter) if cfg.enable_stl_collision else None
    sc_ds = np.empty((0, 3), dtype=np.float64)
    scene_tree: Optional[cKDTree] = None
    scene_planes = []
    if scene_pts_base is not None:
        sc_raw = np.asarray(scene_pts_base, dtype=np.float64).reshape(-1, 3)
        sc_raw = sc_raw[np.all(np.isfinite(sc_raw), axis=1)]
        if sc_raw.shape[0] > 0:
            sc_ds = _voxel_downsample(sc_raw, gpg_cfg.voxel_size_m)
            scene_tree = cKDTree(sc_ds)
            if target_pts_base is not None and np.asarray(target_pts_base).size >= 12:
                tp = np.asarray(target_pts_base, dtype=np.float64).reshape(-1, 3)
                obj_c = 0.5 * (np.percentile(tp, 2.0, axis=0) + np.percentile(tp, 98.0, axis=0))
                scene_planes = extract_scene_planes(
                    sc_ds,
                    obj_c,
                    max_planes=gpg_cfg.plane_max_count,
                    inlier_dist_m=gpg_cfg.plane_inlier_dist_m,
                    min_inliers=gpg_cfg.plane_min_inliers,
                    min_ratio=gpg_cfg.plane_min_ratio,
                )
    tgt_check = (
        np.asarray(target_pts_base, dtype=np.float64).reshape(-1, 3)
        if target_pts_base is not None and np.asarray(target_pts_base).size > 0
        else np.empty((0, 3), dtype=np.float64)
    )
    depth_vis_cb = None
    if cfg.enable_free_space_gate and depth_visibility is not None:
        try:
            dm_v, intr_v, T_bc_v = depth_visibility
            depth_vis_cb = (
                np.asarray(dm_v, dtype=np.float64),
                tuple(float(v) for v in intr_v),
                np.linalg.inv(np.asarray(T_bc_v, dtype=np.float64)),
            )
        except Exception:
            depth_vis_cb = None

    passed: List[CgnRawGrasp] = []
    rejected: Dict[str, int] = {}
    for g in ordered:
        if g.width_m < float(cfg.min_width_m) or g.width_m > float(cfg.max_width_m):
            rejected["width_out_of_range"] = rejected.get("width_out_of_range", 0) + 1
            continue
        p = np.asarray(g.grasp_center_m, dtype=np.float64)
        z_a = np.asarray(g.approach_axis, dtype=np.float64)
        R_g = Rotation.from_quat(g.quat_xyzw).as_matrix()

        tip_z = _tip_z_for_width(sf, g.open_width_m) if sf is not None else 0.0
        min_dist: Optional[float] = None
        if sf is not None and cfg.enable_stl_collision:
            stl_err, tip_z, min_dist = _check_scene_stl_collision(
                sf, p, R_g, g.open_width_m, sc_ds, scene_tree, scene_planes, tgt_check, gpg_cfg
            )
            if stl_err is not None:
                rejected[stl_err] = rejected.get(stl_err, 0) + 1
                continue

        if depth_vis_cb is not None:
            fs_err = _check_approach_free_space(p, z_a, depth_vis_cb[0], depth_vis_cb[1], depth_vis_cb[2], gpg_cfg)
            if fs_err is not None:
                rejected[fs_err] = rejected.get(fs_err, 0) + 1
                continue

        if ik_checker is not None and not bool(ik_checker(p, g.quat_xyzw)):
            rejected["ik_unreachable"] = rejected.get("ik_unreachable", 0) + 1
            continue

        passed.append(
            CgnRawGrasp(
                grasp_center_m=g.grasp_center_m,
                quat_xyzw=g.quat_xyzw,
                approach_axis=g.approach_axis,
                closing_axis=g.closing_axis,
                width_m=g.width_m,
                open_width_m=g.open_width_m,
                model_score=g.model_score,
                contact_pt_m=g.contact_pt_m,
                tip_z_m=round(float(tip_z), 5),
                min_scene_dist_m=None if min_dist is None else round(float(min_dist), 5),
            )
        )

    if not passed:
        top_r = max(rejected.items(), key=lambda kv: kv[1])[0] if rejected else "unknown"
        return CgnSelection(
            best=None,
            total_predicted=len(ordered),
            passed_count=0,
            rejected_reasons=rejected,
            filter_mode="filtered",
            model_name=model_name,
            inference_ms=inference_ms,
            error_reason=f"필터를 통과한 Contact-GraspNet 후보 없음 (주요 기각: {top_r})",
        )

    k = max(1, int(cfg.max_candidates_out))
    return CgnSelection(
        best=passed[0],
        top_candidates=passed[:k],
        total_predicted=len(ordered),
        passed_count=len(passed),
        rejected_reasons=rejected,
        filter_mode="filtered",
        model_name=model_name,
        inference_ms=inference_ms,
    )


def estimate_grasp_cgn(
    *,
    backend: ContactGraspNetBackend,
    depth_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    target_mask: np.ndarray,
    T_base_cam: np.ndarray,
    target_pts_base: np.ndarray,
    scene_pts_base: Optional[np.ndarray] = None,
    self_filter: Optional[UrdfMeshSelfFilter] = None,
    ik_checker: Optional[Callable[[np.ndarray, Tuple[float, float, float, float]], bool]] = None,
    label: str = "object",
    source: str = "contact_graspnet",
    floor_z_m: float = 0.099,
) -> Tuple[GraspEstimate, CgnSelection]:
    """Contact-GraspNet 추론 → 공통 필터 → 정식 `GraspEstimate` 변환 단일 어댑터."""
    cfg = backend.config
    try:
        cands, infer_ms = backend.predict(
            depth_m=depth_m,
            intrinsics=intrinsics,
            target_mask=target_mask,
            T_base_cam=T_base_cam,
        )
    except Exception as exc:
        sel = CgnSelection(
            best=None,
            filter_mode=cfg.filter_mode,
            model_name=backend.model_name,
            error_reason=str(exc),
        )
        return (
            GraspEstimate(
                grasp_ok=False,
                reason=str(exc),
                name=label,
                source=source,
                frame_id="base_link",
                stamp_s=time.time(),
            ),
            sel,
        )

    sel = select_cgn_grasp(
        cands,
        target_pts_base=target_pts_base,
        scene_pts_base=scene_pts_base,
        depth_visibility=(depth_m, intrinsics, T_base_cam),
        self_filter=self_filter,
        ik_checker=ik_checker,
        config=cfg,
        model_name=backend.model_name,
        inference_ms=infer_ms,
    )
    if sel.best is None:
        return (
            GraspEstimate(
                grasp_ok=False,
                reason=sel.error_reason or "유효한 Contact-GraspNet 파지 후보가 없습니다.",
                name=label,
                source=source,
                frame_id="base_link",
                stamp_s=time.time(),
            ),
            sel,
        )

    pts = np.asarray(target_pts_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    b = sel.best
    z_top_m = max(float(b.grasp_center_m[2]), float(np.percentile(pts[:, 2], 99.0))) if pts.shape[0] >= 4 else float(b.grasp_center_m[2])
    height_m = max(0.002, z_top_m - float(floor_z_m))
    est = GraspEstimate(
        grasp_ok=True,
        reason="",
        name=label,
        source=f"{source}:{sel.model_name}:{sel.filter_mode}",
        frame_id="base_link",
        stamp_s=time.time(),
        position_m=(
            round(float(b.grasp_center_m[0]), 5),
            round(float(b.grasp_center_m[1]), 5),
            round(z_top_m, 5),
        ),
        quat_xyzw=b.quat_xyzw,
        width_m=round(float(b.width_m), 4),
        height_m=round(height_m, 4),
        clearance_width_m=0.0,
        side_obstacle_m=0.0,
        grasp_z_override_m=round(float(b.grasp_center_m[2]), 5),
        score=round(float(b.model_score) * 100.0, 2) if b.model_score <= 1.0 else round(float(b.model_score), 2),
        collision_verified=(sel.filter_mode == "filtered" and cfg.enable_stl_collision),
        open_width_m=round(float(b.open_width_m), 4),
    )
    return est, sel
