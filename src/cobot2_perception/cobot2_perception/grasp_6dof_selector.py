"""순수 Python 기반 6-DoF 다중 후보 파지 선택기 (`rclpy`·`torch` 비의존).

4-DoF 상방 수직 파지(`grasp_selector.py`)의 `distanceTransform` 다중 내부 앵커와
`±10 mm` 국소 단면 폭 측정 원리를 3D TCP 로컬 프레임 `[x_orth, y_close, z_appr]`로
일반화하며, 실제 OnRobot RG2 7-링크 URDF STL 볼록껍질(`urdf_self_filter.py`)을 이용해
지지면 및 인접 장애물 충돌(파지 + 50 mm 사전 접근 포즈)을 사전 차단한다.

지원 샘플링 전략 (`Grasp6DConfig.sampling_mode`):
  - `"camera_cone"` (방식 B, 기본): 카메라→물체 시선 벡터 `v_ray`를 중심축으로
    정오각 동심 링(`22°`, `44°`) 및 수직 보너스 축 샘플링 (물체 후면 사각지대 제외).
  - `"world_z_cone"` (방식 A): 베이스 수직(`-Z`) 기준 고정 원뿔(`0°/20°/38° × 4방위`).
  - `"hybrid"`: `camera_cone` + `world_z_cone` 합집합 후 각도 중복(`<= dedup_angle_deg`) 제거.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .grasp_selector import (
    AntipodalConfig,
    _extract_interior_anchors,
    _local_connected_piece,
    compute_plane_candidate_scores,
    evaluate_plane_cross_section,
)
from .grasp_types import build_topdown_grasp_quat
from .urdf_self_filter import (
    UrdfMeshSelfFilter,
    compute_rg2_link_transforms,
)


_RG2_NON_FINGER_LINKS: Tuple[str, ...] = (
    "rg2_base_link",
    "rg2_left_outer_knuckle",
    "rg2_right_outer_knuckle",
    "rg2_left_inner_knuckle",
    "rg2_right_inner_knuckle",
)


@dataclass(frozen=True)
class Grasp6DConfig:
    """6-DoF 다중 후보 샘플링·충돌 필터·점수화 및 NBV/RL 훅 설정."""

    sampling_mode: str = "camera_cone"  # "camera_cone" | "world_z_cone" | "hybrid"
    # 방식 B: 카메라-물체 시선 원뿔 샘플링
    camera_cone_tilts_deg: Tuple[float, ...] = (0.0, 22.0, 44.0)
    camera_cone_ring_counts: Tuple[int, ...] = (1, 5, 5)
    include_topdown_bonus: bool = False  # pure camera_cone 기본값 False; 수직 보완은 hybrid 모드 사용
    max_world_approach_z: float = -0.08  # cos(94.6°); 아래에서 위로 치솟는 역접근 차단
    # 방식 A: 월드 -Z 기준 고정 원뿔 샘플링
    world_tilts_deg: Tuple[float, ...] = (0.0, 20.0, 38.0)
    world_azimuths_deg: Tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
    dedup_angle_deg: float = 10.0
    # 앵커 & 롤 후보 (기존 4-DoF와 동일하게 ridge 6개 + 15~30° 롤 탐색)
    max_anchors: int = 6
    anchor_spacing_m: float = 0.018
    grid_res_m: float = 0.002
    edge_margin_m: float = 0.015
    roll_angles_deg: Tuple[float, ...] = (-60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
    # TCP-로컬 단면 & 치수 조건
    strip_half_m: float = 0.010
    piece_gap_m: float = 0.008
    min_width_m: float = 0.005
    max_width_m: float = 0.094
    max_wall_tilt_deg: float = 30.0  # 기존 4-DoF 5슬라이스 벽 기울기 상한과 동일
    depth_slice_half_m: float = 0.022
    min_grip_dist_m: float = 0.008  # 끝단 스침 파지(4.7 mm 등) 배제용 최소 패드 진입 깊이
    max_grip_dist_m: float = 0.045
    default_grip_depth_m: float = 0.032
    min_floor_gap_m: float = 0.010
    # URDF 7-링크 STL 충돌 검사 (단계적 Ablation 스위치)
    support_clearance_m: float = 0.004
    floor_obs_margin_m: float = 0.006
    obstacle_padding_m: float = 0.004
    approach_check_dist_m: float = 0.050
    max_obs_radius_m: float = 0.28
    obs_voxel_m: float = 0.004
    enable_palm_object_check: bool = True
    palm_collision_min_pts: int = 2
    enable_corridor_check: bool = False  # 6-DoF는 실제 RG2 7-링크 STL 충돌 검사를 단일 진실 원본으로 사용 (4-DoF 근사 회랑 박스 중복 제거)
    # 점수 가중치: 기존 4-DoF 100점 코어 재사용 + 6-DoF 점진 확장 가점(방향 정렬·깊이 안정화)
    w_center: float = 30.0
    w_side: float = 30.0
    w_clearance: float = 20.0  # 기존 4-DoF w_corridor 동일
    w_compact: float = 10.0    # 통과 후보 내 상대 최소폭 직교 절단 선호
    w_edge: float = 10.0       # 기존 4-DoF 끝단 안쪽 여유 동일
    w_upright: float = 8.0     # 6-DoF 시선/접근 방향 정렬 가점 (기존 코어를 덮어쓰지 않는 수준)
    w_depth: float = 6.0       # 안정 파지 깊이(18~36 mm) 가점 (얕은 모서리 스침 감점)
    click_affinity_bonus: float = 8.0
    ai_weight: float = 0.0
    # NBV 트리거 및 Phase 4 확률 샘플링 훅
    nbv_score_threshold: float = 60.0
    sample_mode: str = "argmax"  # "argmax" | "softmax"
    softmax_temperature: float = 10.0
    rng_seed: Optional[int] = None


@dataclass
class Grasp6DCandidate:
    """단일 6-DoF 파지 후보의 기하 정보·충돌 여유·점수 분해 결과."""

    anchor_kind: str
    sampling_source: str
    anchor_m: Tuple[float, float, float]
    grasp_center_m: Tuple[float, float, float]
    quat_xyzw: Tuple[float, float, float, float]
    approach_axis: Tuple[float, float, float]
    closing_axis: Tuple[float, float, float]
    width_m: float
    open_width_m: float
    clearance_width_m: float
    grip_dist_m: float
    tip_z_m: float
    min_mesh_z_m: float
    support_margin_m: float
    min_obstacle_dist_m: float
    tilt_deg: float
    cam_angle_deg: float
    roll_deg: float
    score: float
    parts: Dict[str, float] = field(default_factory=dict)


@dataclass
class Grasp6DSelection:
    """6-DoF 다중 후보 선택 결과 및 NBV/기각 진단 요약."""

    best: Optional[Grasp6DCandidate]
    sampling_mode: str
    needs_nbv: bool
    nbv_reason: str
    total_evaluated: int
    passed_count: int
    rejected_reasons: Dict[str, int]
    top_candidates: List[Grasp6DCandidate] = field(default_factory=list)
    candidate_probs: List[float] = field(default_factory=list)


def _normalize(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    if n < 1e-9 or not np.isfinite(n):
        return None
    return v / n


def _voxel_downsample(pts: np.ndarray, voxel_m: float) -> np.ndarray:
    """STL 충돌 검사의 속도를 유지하면서 물리 형상을 보존하기 위한 3D 복셀 다운샘플링."""
    if pts.shape[0] <= 250 or voxel_m <= 0.0:
        return pts
    keys = np.floor(pts / float(voxel_m)).astype(np.int64)
    _, unique_idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(unique_idx)]


def _get_self_filter(self_filter: Optional[UrdfMeshSelfFilter]) -> Optional[UrdfMeshSelfFilter]:
    """전달된 URDF 7-링크 필터가 없으면 패키지 STL에서 로드한다."""
    if self_filter is not None:
        return self_filter
    try:
        return UrdfMeshSelfFilter.from_rg2_urdf(default_padding_m=0.004)
    except Exception:
        return None


def _tip_z_for_width(self_filter: Optional[UrdfMeshSelfFilter], width_m: float) -> float:
    """`rg2_base_link` 기준 손가락 끝 중점 Z 오프셋 [m] (4-bar 기구학 반영)."""
    w = max(0.0, min(0.110, float(width_m)))
    if self_filter is not None:
        tfs = compute_rg2_link_transforms(np.eye(4, dtype=np.float64), width_m=w)
        tips = self_filter.fingertip_points_base(tfs)
        if tips is not None:
            return float(0.5 * (tips[0][2] + tips[1][2]))
    # URDF 해석 불가 환경 폴백: 20 mm~80 mm 실측 선형 보간 근사
    return float(0.233 - 0.18 * max(0.0, w - 0.02))


def _dedup_directions(
    raw_dirs: Sequence[Tuple[str, np.ndarray]],
    dedup_angle_deg: float,
) -> List[Tuple[str, np.ndarray]]:
    """접근 벡터 간 사잇각이 `dedup_angle_deg` 이하인 중복 방향을 제거한다."""
    cos_thresh = math.cos(math.radians(max(0.0, float(dedup_angle_deg))))
    kept: List[Tuple[str, np.ndarray]] = []
    for src, vec in raw_dirs:
        u = _normalize(np.asarray(vec, dtype=np.float64))
        if u is None:
            continue
        if any(float(np.dot(u, prev)) >= cos_thresh for _, prev in kept):
            continue
        kept.append((src, u))
    return kept


def _compute_anchor_interior_scores(
    xy: np.ndarray,
    anchors: Sequence[Tuple[str, np.ndarray]],
    grid_res_m: float,
) -> List[float]:
    """2D 점군 점유 마스크에 Euclidean Distance Transform을 적용해 각 앵커의 내부 중심도(0..1)를 계산한다."""
    if xy.shape[0] < 4 or grid_res_m <= 0.0:
        return [0.8 for _ in anchors]
    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())
    pad = 4
    gx = np.floor((xy[:, 0] - x_min) / grid_res_m).astype(np.int32) + pad
    gy = np.floor((xy[:, 1] - y_min) / grid_res_m).astype(np.int32) + pad
    w = max(16, int(math.ceil((x_max - x_min) / grid_res_m)) + 2 * pad + 2)
    h = max(16, int(math.ceil((y_max - y_min) / grid_res_m)) + 2 * pad + 2)
    occ = np.zeros((h, w), dtype=bool)
    occ[np.clip(gy, 0, h - 1), np.clip(gx, 0, w - 1)] = True
    occ = binary_closing(occ, structure=np.ones((3, 3), dtype=bool), iterations=1)
    dt = distance_transform_edt(occ)
    dt_max = float(dt.max())
    if dt_max <= 1e-6:
        return [0.8 for _ in anchors]
    ratios: List[float] = []
    for _, a_xy in anchors:
        ix = int(np.clip(round((float(a_xy[0]) - x_min) / grid_res_m) + pad, 0, w - 1))
        iy = int(np.clip(round((float(a_xy[1]) - y_min) / grid_res_m) + pad, 0, h - 1))
        ratios.append(float(np.clip(dt[iy, ix] / dt_max, 0.25, 1.0)))
    return ratios


def _build_view_plane_basis(cam_ray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """접근 단위 벡터(`cam_ray`/`z_appr`)에 직교하는 TCP 2D 관측 평면 기저 `(u_v, v_v, z_v)`를 반환한다.

    `z_appr = (0, 0, -1)`(상방 수직 4-DoF 특수 케이스)일 때는 `u_v = +X`, `v_v = +Y`가 되어
    월드 XY 평면과 완전히 일치(`4-DoF ⊂ 6-DoF`)한다.
    """
    z_v = _normalize(np.asarray(cam_ray, dtype=np.float64))
    if z_v is None:
        z_v = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    if float(abs(z_v[2])) > 0.995:
        u_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return u_v, v_v, z_v
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_v = _normalize(np.cross(up_ref, z_v))
    assert u_v is not None
    v_v = _normalize(np.cross(z_v, u_v))
    assert v_v is not None
    return u_v, v_v, z_v


def _extract_view_frame_anchors(
    pts: np.ndarray,
    obj_center: np.ndarray,
    cam_ray: np.ndarray,
    cfg: Grasp6DConfig,
    *,
    click_xyz_m: Optional[Tuple[float, float, float]] = None,
    pin_click_center: bool = False,
) -> Tuple[List[Tuple[str, np.ndarray]], List[float]]:
    """카메라 시선 평면(`(u_v, v_v)`)에서 EDT 내부 앵커를 뽑아 실제 3D 표면 점으로 역투영한다.

    단일 시점 점군의 비균일 밀도(병 뚜껑 밀집·곡면 몸통 성김)로 인해 고정 2 mm 격자에서
    몸통 내부에 구멍이 뚫리는 편향을 막기 위해, 국소 2D 최근접 점 간격에 맞춰 격자 해상도를
    적응 조정하고 `binary_closing + binary_fill_holes`로 실루엣을 복원한 뒤 EDT를 계산한다.
    """
    u_v, v_v, z_v = _build_view_plane_basis(cam_ray)
    rel = pts - obj_center[None, :]
    pts_2d = np.column_stack([rel @ u_v, rel @ v_v])
    click_2d: Optional[Tuple[float, float]] = None
    if click_xyz_m is not None:
        cr = np.asarray(click_xyz_m, dtype=np.float64).reshape(3) - obj_center
        click_2d = (float(np.dot(cr, u_v)), float(np.dot(cr, v_v)))

    # 점군 밀도(75분위 최근접 거리)에 적응한 격자 해상도 (2 mm ~ 8 mm)
    eff_res = float(cfg.grid_res_m)
    if pts_2d.shape[0] >= 12:
        sample = pts_2d[:: max(1, pts_2d.shape[0] // 400)]
        dists, _ = cKDTree(sample).query(sample, k=2)
        if dists.ndim == 2 and dists.shape[1] >= 2:
            nn_q75 = float(np.percentile(dists[:, 1], 75.0))
            if np.isfinite(nn_q75) and nn_q75 > 0.0:
                eff_res = float(np.clip(max(cfg.grid_res_m, nn_q75 * 1.15), cfg.grid_res_m, 0.008))

    if pin_click_center and click_2d is not None:
        anchors_2d: List[Tuple[str, np.ndarray]] = [("click_pin", np.array(click_2d, dtype=np.float64))]
        dt_norms = [1.0]
    else:
        heart = np.mean(pts_2d, axis=0)
        min_uv = np.min(pts_2d, axis=0) - 0.008
        max_uv = np.max(pts_2d, axis=0) + 0.008
        gw = max(8, int(math.ceil((max_uv[0] - min_uv[0]) / eff_res)) + 3)
        gh = max(8, int(math.ceil((max_uv[1] - min_uv[1]) / eff_res)) + 3)
        occ = np.zeros((gh, gw), dtype=bool)
        ix = np.clip(np.round((pts_2d[:, 0] - min_uv[0]) / eff_res).astype(np.int32), 0, gw - 1)
        iy = np.clip(np.round((pts_2d[:, 1] - min_uv[1]) / eff_res).astype(np.int32), 0, gh - 1)
        occ[iy, ix] = True
        occ = binary_fill_holes(binary_closing(occ, structure=np.ones((3, 3), dtype=bool), iterations=2))
        dt_map = distance_transform_edt(occ) * eff_res
        ys, xs = np.nonzero(occ)
        anchors_2d = []
        dt_norms = []
        if ys.size > 0:
            wu = min_uv[0] + xs * eff_res
            wv = min_uv[1] + ys * eff_res
            d_vals = dt_map[ys, xs]
            d_max = float(d_vals.max())
            d_heart = np.hypot(wu - heart[0], wv - heart[1])
            best_i = int(np.argmax(d_vals - 0.15 * d_heart))
            anchors_2d.append(("dt_center", np.array([wu[best_i], wv[best_i]], dtype=np.float64)))
            if click_2d is not None:
                c_uv = np.array(click_2d, dtype=np.float64)
                if float(np.min(np.linalg.norm(pts_2d - c_uv[None, :], axis=1))) <= 0.015:
                    anchors_2d.append(("click", c_uv))
            ridge_idx = np.nonzero(d_vals >= max(0.004, 0.50 * d_max))[0]
            if ridge_idx.size > 0:
                order = ridge_idx[np.argsort(-(d_vals[ridge_idx] - 0.05 * d_heart[ridge_idx]))]
                chosen_pts = [p for _, p in anchors_2d]
                for idx in order:
                    if len(anchors_2d) >= max(1, int(cfg.max_anchors)):
                        break
                    cand = np.array([wu[idx], wv[idx]], dtype=np.float64)
                    if all(float(np.linalg.norm(cand - q)) >= cfg.anchor_spacing_m for q in chosen_pts):
                        anchors_2d.append((f"ridge_{len(anchors_2d)}", cand))
                        chosen_pts.append(cand)
            if not anchors_2d:
                anchors_2d = [("median", np.median(pts_2d, axis=0))]
            anchors_2d = anchors_2d[: max(1, int(cfg.max_anchors))]
            if d_max > 1e-6:
                for _, a_uv in anchors_2d:
                    aix = int(np.clip(round((float(a_uv[0]) - min_uv[0]) / eff_res), 0, gw - 1))
                    aiy = int(np.clip(round((float(a_uv[1]) - min_uv[1]) / eff_res), 0, gh - 1))
                    dt_norms.append(float(np.clip(dt_map[aiy, aix] / d_max, 0.25, 1.0)))
            else:
                dt_norms = [0.8 for _ in anchors_2d]
        else:
            anchors_2d = [("median", np.median(pts_2d, axis=0))]
            dt_norms = [0.8]

    depths = rel @ z_v
    anchors_3d: List[Tuple[str, np.ndarray]] = []
    for a_kind, a_uv in anchors_2d:
        d_uv = np.linalg.norm(pts_2d - a_uv[None, :], axis=1)
        near_m = d_uv <= 0.022
        if int(np.count_nonzero(near_m)) >= 4:
            d_surf = float(np.percentile(depths[near_m], 25.0))
            p_3d = obj_center + float(a_uv[0]) * u_v + float(a_uv[1]) * v_v + d_surf * z_v
        else:
            p_3d = pts[int(np.argmin(d_uv))].copy()
        anchors_3d.append((a_kind, p_3d))
    return anchors_3d, dt_norms


def generate_approach_directions(
    obj_center_base: np.ndarray,
    camera_pos_base: Optional[Sequence[float]],
    cfg: Grasp6DConfig,
) -> Tuple[List[Tuple[str, np.ndarray]], np.ndarray]:
    """설정된 `sampling_mode`에 따라 단위 접근 벡터(`base_link`) 목록과 시선 축을 생성한다."""
    mode = (cfg.sampling_mode or "camera_cone").strip().lower()
    if mode not in ("camera_cone", "world_z_cone", "hybrid"):
        raise ValueError(f"지원하지 않는 sampling_mode: {cfg.sampling_mode!r}")

    topdown = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    cam_ray = topdown.copy()
    if camera_pos_base is not None:
        cam_p = np.asarray(camera_pos_base, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(cam_p)):
            ray = _normalize(np.asarray(obj_center_base, dtype=np.float64).reshape(3) - cam_p)
            if ray is not None and float(np.linalg.norm(obj_center_base - cam_p)) > 0.05:
                cam_ray = ray

    world_dirs: List[Tuple[str, np.ndarray]] = []
    for tilt_deg in cfg.world_tilts_deg:
        t_rad = math.radians(float(tilt_deg))
        if abs(tilt_deg) <= 1e-6:
            world_dirs.append(("world_z_cone", topdown.copy()))
            continue
        for az_deg in cfg.world_azimuths_deg:
            a_rad = math.radians(float(az_deg))
            d = np.array(
                [math.sin(t_rad) * math.cos(a_rad), math.sin(t_rad) * math.sin(a_rad), -math.cos(t_rad)],
                dtype=np.float64,
            )
            if float(d[2]) <= cfg.max_world_approach_z:
                world_dirs.append(("world_z_cone", d))

    cam_dirs: List[Tuple[str, np.ndarray]] = []
    # 중심 시선 축(0°)과 수직 보너스(-Z)를 외곽 링보다 먼저 배치해 정측면/수직 접근이 인접 링 샘플에 의해 탈락되지 않게 한다.
    if float(cam_ray[2]) <= cfg.max_world_approach_z:
        cam_dirs.append(("camera_cone", cam_ray.copy()))
    if cfg.include_topdown_bonus:
        cam_dirs.append(("topdown_bonus", topdown.copy()))
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(cam_ray, up_ref))) > 0.98:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_t = _normalize(np.cross(up_ref, cam_ray))
    v_t = _normalize(np.cross(cam_ray, u_t)) if u_t is not None else None
    if u_t is not None and v_t is not None:
        for ring_idx, (beta_deg, count) in enumerate(zip(cfg.camera_cone_tilts_deg, cfg.camera_cone_ring_counts)):
            beta_rad = math.radians(float(beta_deg))
            n_pts = max(1, int(count))
            if abs(beta_deg) <= 1e-6 or n_pts == 1:
                continue
            # 외곽 링은 반위상(pi / n) 오프셋으로 내곽 링과 균일하게 엇갈리게 배치한다.
            phase = (math.pi / float(n_pts)) if ring_idx >= 2 else 0.0
            for k in range(n_pts):
                phi = (2.0 * math.pi * float(k) / float(n_pts)) + phase
                d = math.cos(beta_rad) * cam_ray + math.sin(beta_rad) * (
                    math.cos(phi) * u_t + math.sin(phi) * v_t
                )
                d_unit = _normalize(d)
                if d_unit is not None and float(d_unit[2]) <= cfg.max_world_approach_z:
                    cam_dirs.append(("camera_cone", d_unit))
    if not cam_dirs:
        cam_dirs.append(("topdown_bonus", topdown.copy()))

    if mode == "world_z_cone":
        return _dedup_directions(world_dirs, cfg.dedup_angle_deg), cam_ray
    if mode == "camera_cone":
        return _dedup_directions(cam_dirs, cfg.dedup_angle_deg), cam_ray
    # hybrid: 관측 가능한 camera_cone 우선 후 world_z_cone 보완
    return _dedup_directions(cam_dirs + world_dirs, cfg.dedup_angle_deg), cam_ray


def _build_roll_frame(approach_axis: np.ndarray, roll_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """단위 접근 벡터(`+Z_tool`)에 수직인 기준 프레임에서 `roll_deg`만큼 회전한 `(x_orth, y_close)` 반환."""
    z_ax = approach_axis / max(1e-9, float(np.linalg.norm(approach_axis)))
    # Top-down(`-Z`)일 때 roll=0°가 +Y_orth, +X_close가 되어 `build_topdown_grasp_quat(yaw)`와 일치하도록 기준 설정
    if float(abs(z_ax[2])) > 0.995:
        x_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        y_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        # 접근축 수평 성분과 수직인 수평선을 기본 닫힘축(`y_ref`)으로 잡아 손가락이 바닥에 나란하도록 시작
        y_raw = np.cross(world_up, z_ax)
        y_ref = _normalize(y_raw)
        if y_ref is None:
            y_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_ref = _normalize(np.cross(y_ref, z_ax))
        assert x_ref is not None
    rad = math.radians(float(roll_deg))
    c, s = math.cos(rad), math.sin(rad)
    # z_ax 주위 오른손 회전: y_close(roll) = c*y_ref + s*x_ref (topdown에서 roll==yaw)
    y_close = _normalize(c * y_ref + s * (-x_ref)) if float(abs(z_ax[2])) > 0.995 else _normalize(c * y_ref + s * x_ref)
    if float(abs(z_ax[2])) > 0.995:
        # topdown: x_orth = y_close x (-Z) => [-sin, cos, 0] == build_topdown_grasp_quat(roll)
        y_close = np.array([c, s, 0.0], dtype=np.float64)
    assert y_close is not None
    x_orth = _normalize(np.cross(y_close, z_ax))
    assert x_orth is not None
    return x_orth, y_close


def _estimate_local_minor_roll(
    pts_obj: np.ndarray,
    anchor_pt: np.ndarray,
    approach_axis: np.ndarray,
) -> Optional[float]:
    """접근축 수직 평면 투영 점군에서 국소 최소 분산 방향에 정렬되는 `roll_deg`를 추정한다."""
    d_vec = pts_obj - anchor_pt[None, :]
    d_appr = d_vec @ approach_axis
    r_perp = np.linalg.norm(d_vec - d_appr[:, None] * approach_axis[None, :], axis=1)
    local = d_vec[r_perp <= 0.032]
    if local.shape[0] < 10:
        return None
    x0, y0 = _build_roll_frame(approach_axis, 0.0)
    proj_2d = np.column_stack([local @ y0, local @ x0])
    cov = np.cov(proj_2d.T)
    if cov.shape != (2, 2):
        return None
    eigvals, eigvecs = np.linalg.eigh(cov)
    if float(eigvals[1]) <= float(eigvals[0]) * 1.15:
        return None
    v_minor = eigvecs[:, 0]  # 최소 분산(=물체 얇은 폭) 방향 -> 닫힘축(y_close) 목표
    return float(math.degrees(math.atan2(float(v_minor[1]), float(v_minor[0]))))


def _compute_anchor_grasp_center(
    pts_obj: np.ndarray,
    anchor_xy: np.ndarray,
    approach_axis: np.ndarray,
    support_z_m: float,
    cfg: Grasp6DConfig,
    *,
    anchor_3d: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """3D 앵커(또는 월드 XY 앵커)와 접근축 교점으로부터 물리적 파지 중심(`p_grasp`)을 계산한다.

    `anchor_3d`가 주어지면(카메라 시선 평면 기반 6-DoF) 상면 고정 분기를 쓰지 않고,
    단일 시점 후면 가림을 보정하기 위해 접근축 직교 단면 폭(`0.5 * est_span`)과 관측 깊이(`obs_depth`)를
    결합해 물체 중심선에 가깝게 삽입 깊이를 산출한다.
    """
    if anchor_3d is not None:
        p_anchor_3d = np.asarray(anchor_3d, dtype=np.float64).reshape(3)
        near = pts_obj[np.linalg.norm(pts_obj - p_anchor_3d[None, :], axis=1) <= 0.030]
        if near.shape[0] < 5:
            near = pts_obj
        h_local = max(0.005, float(np.percentile(near[:, 2], 90.0)) - float(support_z_m))
    else:
        d_xy = np.hypot(pts_obj[:, 0] - anchor_xy[0], pts_obj[:, 1] - anchor_xy[1])
        near = pts_obj[d_xy <= 0.025]
        if near.shape[0] < 5:
            near = pts_obj
        z_local_top = float(np.percentile(near[:, 2], 90.0))
        z_obs_lo = float(np.percentile(near[:, 2], 15.0))
        h_local = max(0.005, z_local_top - float(support_z_m))
        if float(-approach_axis[2]) >= 0.70:
            z_ref = max(float(support_z_m) + 0.5 * h_local, z_local_top - 0.006)
        else:
            z_mid_geo = float(support_z_m) + 0.5 * h_local
            z_floor_clamp = max(float(support_z_m) + min(0.014, 0.5 * h_local), z_obs_lo)
            z_ref = float(np.clip(z_mid_geo, z_floor_clamp, max(z_floor_clamp, z_local_top - 0.006)))
        p_anchor_3d = np.array([float(anchor_xy[0]), float(anchor_xy[1]), z_ref], dtype=np.float64)

    rel = pts_obj - p_anchor_3d[None, :]
    d_appr_all = rel @ approach_axis
    r_perp = np.linalg.norm(rel - d_appr_all[:, None] * approach_axis[None, :], axis=1)
    ray_mask = r_perp <= 0.025
    if int(np.count_nonzero(ray_mask)) < 5:
        ray_mask = r_perp <= 0.045
    if int(np.count_nonzero(ray_mask)) < 4:
        return None

    d_ray = d_appr_all[ray_mask]
    d_entry = float(np.percentile(d_ray, 8.0))
    d_far = float(np.percentile(d_ray, 92.0))
    p_entry = p_anchor_3d + d_entry * approach_axis
    obs_depth = max(0.006, d_far - d_entry)

    # 단일 시점 후면 가림 보정: 시선 직교 단면 폭이 얇은 앞면 깊이보다 크면 원통 반지름 근사(0.5 * span) 반영
    est_depth = obs_depth
    if anchor_3d is not None:
        u_d, v_d, _ = _build_view_plane_basis(approach_axis)
        band_mask = (d_appr_all >= d_entry - 0.005) & (d_appr_all <= d_entry + float(cfg.max_grip_dist_m))
        band_rel = rel[band_mask]
        if band_rel.shape[0] >= 8:
            pu = band_rel @ u_d
            pv = band_rel @ v_d
            span_u = float(np.percentile(pu, 95.0) - np.percentile(pu, 5.0))
            span_v = float(np.percentile(pv, 95.0) - np.percentile(pv, 5.0))
            min_span = min(span_u, span_v)
            if 0.012 <= min_span <= float(cfg.max_width_m):
                est_depth = max(est_depth, min_span)

    target_insert = min(
        float(cfg.default_grip_depth_m),
        float(cfg.max_grip_dist_m),
        max(0.010, 0.55 * est_depth if anchor_3d is not None else 0.65 * max(obs_depth, 0.5 * h_local)),
    )
    if float(approach_axis[2]) < -0.05:
        floor_safe_z = float(support_z_m) + min(float(cfg.min_floor_gap_m), 0.45 * h_local)
        max_down = (float(p_entry[2]) - floor_safe_z) / max(1e-4, float(-approach_axis[2]))
        if max_down < 0.004:
            max_down = max(
                0.004,
                (float(p_entry[2]) - (float(support_z_m) + 0.005)) / max(1e-4, float(-approach_axis[2])),
            )
        insert = min(target_insert, max(0.004, max_down))
    else:
        insert = target_insert

    p_grasp = p_entry + insert * approach_axis
    return p_anchor_3d, p_grasp


def _check_stl_safety_and_clearance(
    self_filter: Optional[UrdfMeshSelfFilter],
    p_grasp: np.ndarray,
    R_grasp: np.ndarray,
    width_m: float,
    open_width_m: float,
    support_z_m: float,
    obs_pts: np.ndarray,
    obs_tree: Optional[cKDTree],
    obj_check_pts: np.ndarray,
    cfg: Grasp6DConfig,
) -> Tuple[Optional[str], float, float, float]:
    """RG2 7-링크 URDF STL 기준 지지면 충돌·장애물 충돌·사전접근 충돌·여유거리를 검사한다."""
    z_appr = R_grasp[:, 2]
    tip_z_closed = _tip_z_for_width(self_filter, width_m)
    tip_z_open = _tip_z_for_width(self_filter, open_width_m)

    T_closed = np.eye(4, dtype=np.float64)
    T_closed[:3, :3] = R_grasp
    T_closed[:3, 3] = p_grasp - tip_z_closed * z_appr

    T_open = np.eye(4, dtype=np.float64)
    T_open[:3, :3] = R_grasp
    T_open[:3, 3] = p_grasp - tip_z_open * z_appr

    T_pre = np.eye(4, dtype=np.float64)
    T_pre[:3, :3] = R_grasp
    T_pre[:3, 3] = (p_grasp - float(cfg.approach_check_dist_m) * z_appr) - tip_z_open * z_appr

    tfs_closed = compute_rg2_link_transforms(T_closed, width_m=width_m)
    tfs_open = compute_rg2_link_transforms(T_open, width_m=open_width_m)
    tfs_pre = compute_rg2_link_transforms(T_pre, width_m=open_width_m)

    if self_filter is None:
        # URDF STL 미존재 환경 폴백: 손가락 끝 보수 근사
        min_mesh_z = float(p_grasp[2] - 0.002 - 0.5 * open_width_m * math.sqrt(max(0.0, 1.0 - float(R_grasp[2, 1]) ** 2)))
        if min_mesh_z < float(support_z_m) - float(cfg.support_clearance_m):
            return "support_collision", tip_z_closed, min_mesh_z, 0.0
        return None, tip_z_closed, min_mesh_z, 0.05

    # 1) 7-링크 전체 메쉬 최저 Z로 지지면(바닥/박스 윗면) 침범 검사
    min_mesh_z = float("inf")
    mesh_verts_open: List[np.ndarray] = []
    for tfs_variant, collect_verts in ((tfs_closed, False), (tfs_open, True), (tfs_pre, False)):
        meshes = self_filter.get_world_meshes(tfs_variant, padding_m=0.0)
        for v, _ in meshes.values():
            z_min = float(v[:, 2].min())
            if z_min < min_mesh_z:
                min_mesh_z = z_min
            if collect_verts:
                mesh_verts_open.append(v)

    if min_mesh_z < float(support_z_m) - float(cfg.support_clearance_m):
        return "support_collision", tip_z_closed, min_mesh_z, 0.0

    # 2) 파지 포즈 및 50 mm 사전 접근 포즈에서 인접 장애물 점군 대 STL 볼록껍질 충돌 검사
    #    (그리퍼 외곽을 여유 있게 감싸는 로컬 바운딩 박스로 원거리 점을 먼저 제거해 정확도 손실 없이 고속화)
    if obs_pts.shape[0] > 0:
        p_loc_g = (obs_pts - p_grasp[None, :]) @ R_grasp
        in_grp_box = (
            (np.abs(p_loc_g[:, 0]) <= 0.110)
            & (np.abs(p_loc_g[:, 1]) <= 0.125)
            & (p_loc_g[:, 2] >= -(tip_z_open + float(cfg.approach_check_dist_m) + 0.030))
            & (p_loc_g[:, 2] <= 0.035)
        )
        obs_near = obs_pts[in_grp_box]
        if obs_near.shape[0] > 0:
            hit_open, _ = self_filter.filter_points_base(
                obs_near, tfs_open, padding_m=float(cfg.obstacle_padding_m)
            )
            if bool(np.any(hit_open)):
                return "obstacle_collision_grasp", tip_z_closed, min_mesh_z, 0.0

            hit_pre, _ = self_filter.filter_points_base(
                obs_near, tfs_pre, padding_m=float(cfg.obstacle_padding_m)
            )
            if bool(np.any(hit_pre)):
                return "obstacle_collision_pregrasp", tip_z_closed, min_mesh_z, 0.0

    # 3) 손바닥/너클(`_RG2_NON_FINGER_LINKS`)이 대상 물체 자체에 부딪히는지 검사 (옵션/임계점 설정 가능)
    if cfg.enable_palm_object_check and obj_check_pts.shape[0] > 0:
        non_finger_tfs = {k: v for k, v in tfs_open.items() if k in _RG2_NON_FINGER_LINKS}
        hit_palm, _ = self_filter.filter_points_base(obj_check_pts, non_finger_tfs, padding_m=0.002)
        if int(np.count_nonzero(hit_palm)) >= max(1, int(cfg.palm_collision_min_pts)):
            return "palm_object_collision", tip_z_closed, min_mesh_z, 0.0

    # 4) 최소 인접 장애물 이격 거리 추정 (cKDTree 고속 질의)
    if obs_tree is None or not mesh_verts_open:
        min_obs_dist = 0.08
    else:
        all_v = np.vstack(mesh_verts_open)
        if all_v.shape[0] > 400:
            all_v = all_v[:: max(1, all_v.shape[0] // 400)]
        dists, _ = obs_tree.query(all_v, k=1)
        min_obs_dist = float(dists.min()) if dists.size > 0 else 0.08

    return None, tip_z_closed, min_mesh_z, min_obs_dist


def _compute_tcp_corridor_width(
    obs_pts: np.ndarray,
    p_grasp: np.ndarray,
    R_grasp: np.ndarray,
    y_lo: float,
    y_hi: float,
) -> float:
    """TCP 로컬 좌표에서 손가락 개방 구간 내 좌우 인접 장애물 회랑 폭 [m]를 측정한다."""
    if obs_pts.shape[0] == 0:
        return 0.0
    p_obs = (obs_pts - p_grasp[None, :]) @ R_grasp
    # 손가락 팁 인접 접촉 구간([-28 mm, +10 mm])만 측면 회랑 폭으로 측정하고, 그 상부 간섭은 7-링크 STL 충돌 검사로 판정한다.
    in_corridor = (np.abs(p_obs[:, 0]) <= 0.015) & (p_obs[:, 2] >= -0.028) & (p_obs[:, 2] <= 0.010)
    if not bool(np.any(in_corridor)):
        return 0.0
    y_obs = p_obs[in_corridor, 1]
    left = y_obs[y_obs < y_lo - 0.002]
    right = y_obs[y_obs > y_hi + 0.002]
    d_left = float(abs(left.max())) if left.size > 0 else 0.12
    d_right = float(abs(right.min())) if right.size > 0 else 0.12
    return float(2.0 * min(d_left, d_right))


def _prepare_target_and_obstacles(
    pts_obj_base: np.ndarray,
    neighbor_roi_base: Optional[np.ndarray],
    support_z_m: float,
    cfg: Grasp6DConfig,
) -> Tuple[np.ndarray, np.ndarray, Optional[cKDTree], np.ndarray]:
    """저고도 스테레오-블리드 스커트 제거, 균일 다운샘플링 및 장애물 KD-트리 구성을 수행한다."""
    pts = np.asarray(pts_obj_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < 12:
        empty = np.empty((0, 3), dtype=np.float64)
        return pts, empty, None, empty

    z_top_est = float(np.percentile(pts[:, 2], 92.0))
    h_est = max(0.005, z_top_est - float(support_z_m))
    body_z_cut = float(support_z_m) + min(0.012, max(0.006, 0.25 * h_est))
    body_pts = pts[pts[:, 2] >= body_z_cut]
    if body_pts.shape[0] >= 25:
        pts = body_pts
    if pts.shape[0] > 1500:
        pts = pts[:: max(1, pts.shape[0] // 1500)]

    obj_center = np.median(pts, axis=0)
    obs_pts = np.empty((0, 3), dtype=np.float64)
    obs_tree: Optional[cKDTree] = None
    if neighbor_roi_base is not None:
        nb = np.asarray(neighbor_roi_base, dtype=np.float64).reshape(-1, 3)
        nb = nb[np.all(np.isfinite(nb), axis=1)]
        if nb.shape[0] > 0:
            near_nb = nb[
                (nb[:, 2] >= float(support_z_m) + float(cfg.floor_obs_margin_m))
                & (np.linalg.norm(nb - obj_center[None, :], axis=1) <= float(cfg.max_obs_radius_m))
            ]
            obs_pts = _voxel_downsample(near_nb, cfg.obs_voxel_m)
            if obs_pts.shape[0] > 0:
                obs_tree = cKDTree(obs_pts)

    return pts, obs_pts, obs_tree, _voxel_downsample(pts, cfg.obs_voxel_m)


def _evaluate_candidate_pose(
    pts: np.ndarray,
    *,
    a_kind: str,
    anchor_dt_norm: float,
    dir_src: str,
    z_appr: np.ndarray,
    p_anchor_3d: np.ndarray,
    p_grasp_base: np.ndarray,
    roll_deg: float,
    tilt_deg: float,
    cam_angle_deg: float,
    support_z_m: float,
    obs_pts: np.ndarray,
    obs_tree: Optional[cKDTree],
    obj_check_pts: np.ndarray,
    sf: Optional[UrdfMeshSelfFilter],
    open_width_fn: Optional[Callable[..., Tuple[float, bool]]],
    ik_checker_fn: Optional[Callable[[np.ndarray, Tuple[float, float, float, float]], bool]],
    click_xy_m: Optional[Tuple[float, float]],
    click_xyz_m: Optional[Tuple[float, float, float]],
    mode: str,
    cfg: Grasp6DConfig,
) -> Tuple[Optional[dict], Optional[str]]:
    """단일 `(앵커, 방향, 롤)` 조합에 대해 TCP 2D 평면에서 4-DoF 공통 단면 평가 + 3D STL 충돌 검사를 수행한다.

    최종 점수는 통과 후보 전체의 상대 최소폭(`min_w_seen`)이 확정된 뒤 `_finalize_selection()`에서
    `compute_plane_candidate_scores()`(기존 4-DoF 100점 코어) + 6-DoF 방향/깊이 가점으로 산출한다.
    """
    x_orth, y_close = _build_roll_frame(z_appr, roll_deg)
    R_grasp = np.column_stack([x_orth, y_close, z_appr])
    quat = tuple(float(v) for v in Rotation.from_matrix(R_grasp).as_quat())

    # 1) 접근축(z_appr) 직교 TCP 2D 평면 기저 구성 및 파지 슬랩 투영 (z_appr=-Z이면 월드 XY 항등)
    u_v, v_v, _ = _build_view_plane_basis(z_appr)
    p_tcp = (pts - p_grasp_base[None, :]) @ R_grasp
    in_slab = (p_tcp[:, 2] >= -float(cfg.max_grip_dist_m)) & (p_tcp[:, 2] <= 0.012)
    if int(np.count_nonzero(in_slab)) < 6:
        return None, "no_strip_points"
    slab_pts = pts[in_slab]

    # 전체 물체 기준 2D 평면 질량중심(heart)과 반경(reach) — 기존 4-DoF와 동일 정의
    rel_all = pts - p_grasp_base[None, :]
    pts_all_2d = np.column_stack([rel_all @ u_v, rel_all @ v_v])
    heart_2d = np.mean(pts_all_2d, axis=0)
    reach_m = max(float(np.percentile(np.linalg.norm(pts_all_2d - heart_2d[None, :], axis=1), 95.0)), 0.010)

    rel_slab = slab_pts - p_grasp_base[None, :]
    slab_2d = np.column_stack([rel_slab @ u_v, rel_slab @ v_v])
    anchor_2d = np.zeros(2, dtype=np.float64)
    u_close_2d = np.array([float(np.dot(y_close, u_v)), float(np.dot(y_close, v_v))], dtype=np.float64)
    u_orth_2d = np.array([float(np.dot(x_orth, u_v)), float(np.dot(x_orth, v_v))], dtype=np.float64)
    cn = float(np.linalg.norm(u_close_2d))
    on = float(np.linalg.norm(u_orth_2d))
    if cn < 1e-6 or on < 1e-6:
        return None, "degenerate_frame"
    u_close_2d /= cn
    u_orth_2d /= on

    plane_cfg = AntipodalConfig(
        grid_res_m=cfg.grid_res_m,
        strip_half_m=cfg.strip_half_m,
        piece_gap_m=cfg.piece_gap_m,
        min_width_m=cfg.min_width_m,
        max_width_m=cfg.max_width_m,
        max_tilt_deg=cfg.max_wall_tilt_deg,
        edge_margin_m=cfg.edge_margin_m,
        w_center=cfg.w_center,
        w_side=cfg.w_side,
        w_corridor=cfg.w_clearance,
        w_compact=cfg.w_compact,
        w_edge=cfg.w_edge,
        click_affinity_bonus=cfg.click_affinity_bonus,
    )

    sec, sec_err = evaluate_plane_cross_section(
        slab_2d, anchor_2d, u_close_2d, u_orth_2d, cfg=plane_cfg
    )
    if sec is None:
        return None, sec_err or "width_out_of_range"

    width_m = float(sec["eff_w"])
    local_w = float(sec["local_w"])
    y_mid = float(np.clip(sec["mid_shift"], -0.015, 0.015))
    p_grasp = p_grasp_base + y_mid * y_close
    p_tcp_c = (pts - p_grasp[None, :]) @ R_grasp
    y_lo_c = -0.5 * width_m
    y_hi_c = 0.5 * width_m

    in_jaw = (
        (np.abs(p_tcp_c[:, 0]) <= float(cfg.strip_half_m))
        & (p_tcp_c[:, 1] >= y_lo_c - 0.003)
        & (p_tcp_c[:, 1] <= y_hi_c + 0.003)
        & (p_tcp_c[:, 2] >= -(float(cfg.max_grip_dist_m) + 0.015))
        & (p_tcp_c[:, 2] <= 0.012)
    )
    if int(np.count_nonzero(in_jaw)) < 6:
        return None, "no_jaw_contact"

    grip_dist_m = float(max(0.0, -np.percentile(p_tcp_c[in_jaw, 2], 10.0)))
    if grip_dist_m < float(cfg.min_grip_dist_m) or grip_dist_m > float(cfg.max_grip_dist_m):
        return None, "grip_dist_out_of_range"

    if cfg.enable_corridor_check:
        clearance_w_m = _compute_tcp_corridor_width(obs_pts, p_grasp, R_grasp, y_lo_c, y_hi_c)
        if open_width_fn is not None:
            open_w_m, corridor_blocked = open_width_fn(width_m, clearance_width_m=clearance_w_m)
        else:
            req_min = width_m + 0.008
            desired = max(0.025, width_m + 0.022)
            w_cap = min(0.095, clearance_w_m - 0.018) if clearance_w_m > 0.0 else 0.095
            corridor_blocked = w_cap < req_min
            open_w_m = max(0.0, min(max(desired, req_min), w_cap))
        if corridor_blocked:
            return None, "corridor_blocked"
    else:
        clearance_w_m = 0.0
        if open_width_fn is not None:
            open_w_m, _ = open_width_fn(width_m, clearance_width_m=0.0)
        else:
            open_w_m = max(width_m + 0.008, min(0.095, max(0.025, width_m + 0.022)))

    stl_err, tip_z_m, min_mesh_z, min_obs_dist = _check_stl_safety_and_clearance(
        sf, p_grasp, R_grasp, width_m, open_w_m, support_z_m, obs_pts, obs_tree, obj_check_pts, cfg
    )
    if stl_err is not None:
        return None, stl_err

    if ik_checker_fn is not None and not bool(ik_checker_fn(p_grasp, quat)):
        return None, "ik_unreachable"

    # center_2d / click_2d도 동일한 p_grasp_base 원점의 TCP 2D 평면 좌표로 보관
    center_2d = sec["center_2d"]
    click_2d: Optional[np.ndarray] = None
    if click_xyz_m is not None:
        cr = np.asarray(click_xyz_m, dtype=np.float64).reshape(3) - p_grasp_base
        click_2d = np.array([float(np.dot(cr, u_v)), float(np.dot(cr, v_v))], dtype=np.float64)
    elif click_xy_m is not None:
        cr = np.array([float(click_xy_m[0]), float(click_xy_m[1]), float(p_grasp_base[2])]) - p_grasp_base
        click_2d = np.array([float(np.dot(cr, u_v)), float(np.dot(cr, v_v))], dtype=np.float64)

    return {
        "anchor_kind": a_kind,
        "sampling_source": dir_src,
        "anchor_m": (round(float(p_anchor_3d[0]), 5), round(float(p_anchor_3d[1]), 5), round(float(p_anchor_3d[2]), 5)),
        "grasp_center_m": (round(float(p_grasp[0]), 5), round(float(p_grasp[1]), 5), round(float(p_grasp[2]), 5)),
        "quat_xyzw": tuple(round(v, 5) for v in quat),
        "approach_axis": tuple(round(float(v), 5) for v in z_appr),
        "closing_axis": tuple(round(float(v), 5) for v in y_close),
        "width_m": round(width_m, 4),
        "local_w": local_w,
        "open_width_m": round(float(open_w_m), 4),
        "clearance_width_m": round(float(clearance_w_m), 4),
        "grip_dist_m": round(grip_dist_m, 4),
        "tip_z_m": round(tip_z_m, 5),
        "min_mesh_z_m": round(min_mesh_z, 5),
        "support_margin_m": round(float(min_mesh_z - support_z_m), 5),
        "min_obstacle_dist_m": round(min_obs_dist, 5),
        "tilt_deg": round(tilt_deg, 1),
        "cam_angle_deg": round(cam_angle_deg, 1),
        "roll_deg": round(float(roll_deg), 1),
        "wall_tilt_deg": float(sec["wall_tilt_deg"]),
        "edge_clear": float(sec["edge_clear"]),
        "center_2d": center_2d,
        "heart_2d": heart_2d,
        "reach_m": reach_m,
        "u_orth_2d": u_orth_2d,
        "click_2d": click_2d,
        "plane_cfg": plane_cfg,
        "mode": mode,
        "min_floor_gap_ok": min_mesh_z >= support_z_m - cfg.support_clearance_m,
    }, None


def _finalize_selection(
    passed_raw: List[dict],
    rejected: Dict[str, int],
    total_eval: int,
    mode: str,
    cfg: Grasp6DConfig,
    *,
    ai_quality_fn: Optional[Callable[[Grasp6DCandidate], float]] = None,
    pin_click_center: bool = False,
) -> Grasp6DSelection:
    """통과 후보들을 4-DoF 공통 채점식(`compute_plane_candidate_scores`) + 6-DoF 방향/깊이 가점으로 점수화·정렬한다."""
    passed: List[Grasp6DCandidate] = []
    if passed_raw:
        min_w_seen = min(r["local_w"] for r in passed_raw)
        max_w_seen = max(r["local_w"] for r in passed_raw)
        w_span = max(max_w_seen - min_w_seen, 0.008)

        for r in passed_raw:
            parts = compute_plane_candidate_scores(
                r["center_2d"],
                r["heart_2d"],
                r["reach_m"],
                r["u_orth_2d"],
                wall_tilt_deg=r["wall_tilt_deg"],
                local_w=r["local_w"],
                min_w_seen=min_w_seen,
                w_span=w_span,
                edge_clear=r["edge_clear"],
                clearance_m=r["clearance_width_m"],
                width_m=r["width_m"],
                cfg=r["plane_cfg"],
                click_2d=r["click_2d"],
                pin_click_center=pin_click_center,
            )

            # 6-DoF 점진 확장 가점 1: 시선/접근 방향 정렬 (소폭 가점으로 4-DoF 중심·평행·끝단 기준 보존)
            if float(cfg.w_upright) > 0.0:
                if mode == "world_z_cone":
                    align_f = max(0.0, math.cos(math.radians(r["tilt_deg"])))
                elif mode == "camera_cone":
                    align_f = max(0.0, math.cos(math.radians(r["cam_angle_deg"])))
                else:
                    align_f = 0.80 * max(0.0, math.cos(math.radians(r["cam_angle_deg"]))) + 0.20 * max(
                        0.0, math.cos(math.radians(r["tilt_deg"]))
                    )
                parts["upright"] = round(float(cfg.w_upright) * align_f, 2)

            # 6-DoF 점진 확장 가점 2: 안정 파지 깊이(18~36 mm 만점, 8~18 mm 선형 감점)
            if float(cfg.w_depth) > 0.0:
                gd = float(r["grip_dist_m"])
                if 0.018 <= gd <= 0.036:
                    depth_f = 1.0
                elif gd < 0.018:
                    depth_f = max(0.0, (gd - float(cfg.min_grip_dist_m)) / max(1e-4, 0.018 - float(cfg.min_grip_dist_m)))
                else:
                    depth_f = max(0.4, 1.0 - (gd - 0.036) / 0.025)
                parts["depth"] = round(float(cfg.w_depth) * depth_f, 2)

            rule_score = round(sum(parts.values()), 2)
            cand = Grasp6DCandidate(
                anchor_kind=r["anchor_kind"],
                sampling_source=r["sampling_source"],
                anchor_m=r["anchor_m"],
                grasp_center_m=r["grasp_center_m"],
                quat_xyzw=r["quat_xyzw"],
                approach_axis=r["approach_axis"],
                closing_axis=r["closing_axis"],
                width_m=r["width_m"],
                open_width_m=r["open_width_m"],
                clearance_width_m=r["clearance_width_m"],
                grip_dist_m=r["grip_dist_m"],
                tip_z_m=r["tip_z_m"],
                min_mesh_z_m=r["min_mesh_z_m"],
                support_margin_m=r["support_margin_m"],
                min_obstacle_dist_m=r["min_obstacle_dist_m"],
                tilt_deg=r["tilt_deg"],
                cam_angle_deg=r["cam_angle_deg"],
                roll_deg=r["roll_deg"],
                score=rule_score,
                parts=parts,
            )
            if ai_quality_fn is not None and float(cfg.ai_weight) > 0.0:
                q_ai = float(np.clip(ai_quality_fn(cand), 0.0, 1.0)) * 100.0
                w_ai = float(np.clip(cfg.ai_weight, 0.0, 1.0))
                cand.parts["ai"] = round(q_ai, 2)
                cand.score = round((1.0 - w_ai) * rule_score + w_ai * q_ai, 2)
            passed.append(cand)

    passed.sort(key=lambda c: c.score, reverse=True)
    top_k = passed[:10]
    probs: List[float] = []
    chosen: Optional[Grasp6DCandidate] = None

    if passed:
        scores_arr = np.array([c.score for c in top_k], dtype=np.float64)
        temp = max(1e-3, float(cfg.softmax_temperature))
        exp_s = np.exp((scores_arr - float(scores_arr.max())) / temp)
        probs_arr = exp_s / max(1e-12, float(exp_s.sum()))
        probs = [round(float(p), 5) for p in probs_arr]
        if (cfg.sample_mode or "argmax").strip().lower() == "softmax":
            chosen = top_k[int(np.random.default_rng(cfg.rng_seed).choice(len(top_k), p=probs_arr))]
        else:
            chosen = passed[0]

    if chosen is None:
        top_reason = max(rejected.items(), key=lambda kv: kv[1])[0] if rejected else "unknown"
        needs_nbv = True
        nbv_reason = f"모든 6-DoF 후보가 기각됨 (주요 사유: {top_reason})"
    elif float(chosen.score) < float(cfg.nbv_score_threshold):
        needs_nbv = True
        nbv_reason = f"최고 점수 {chosen.score:.1f} < 임계값 {cfg.nbv_score_threshold:.1f}"
    else:
        needs_nbv = False
        nbv_reason = ""

    return Grasp6DSelection(
        best=chosen,
        sampling_mode=mode,
        needs_nbv=needs_nbv,
        nbv_reason=nbv_reason,
        total_evaluated=total_eval,
        passed_count=len(passed),
        rejected_reasons=rejected,
        top_candidates=top_k,
        candidate_probs=probs,
    )


def select_best_grasp_6dof(
    pts_obj_base: np.ndarray,
    *,
    support_z_m: float,
    camera_pos_base: Optional[Sequence[float]] = None,
    neighbor_roi_base: Optional[np.ndarray] = None,
    click_xy_m: Optional[Tuple[float, float]] = None,
    click_xyz_m: Optional[Tuple[float, float, float]] = None,
    pin_click_center: bool = False,
    self_filter: Optional[UrdfMeshSelfFilter] = None,
    open_width_fn: Optional[Callable[..., Tuple[float, bool]]] = None,
    ik_checker_fn: Optional[Callable[[np.ndarray, Tuple[float, float, float, float]], bool]] = None,
    ai_quality_fn: Optional[Callable[[Grasp6DCandidate], float]] = None,
    config: Optional[Grasp6DConfig] = None,
) -> Grasp6DSelection:
    """대상 물체 점군과 지지면·주변 점군으로부터 6-DoF 파지 후보들을 생성·충돌 검증·점수화한다."""
    cfg = config or Grasp6DConfig()
    mode = (cfg.sampling_mode or "camera_cone").strip().lower()
    pts, obs_pts, obs_tree, obj_check_pts = _prepare_target_and_obstacles(
        pts_obj_base, neighbor_roi_base, support_z_m, cfg
    )
    if pts.shape[0] < 12:
        return Grasp6DSelection(
            best=None,
            sampling_mode=mode,
            needs_nbv=True,
            nbv_reason="유효한 3D 물체 점군이 부족합니다 (< 12 pts).",
            total_evaluated=0,
            passed_count=0,
            rejected_reasons={"too_few_points": 1},
        )

    sf = _get_self_filter(self_filter)
    obj_center = np.median(pts, axis=0)
    directions, cam_ray = generate_approach_directions(obj_center, camera_pos_base, cfg)
    has_cam = camera_pos_base is not None and np.all(np.isfinite(np.asarray(camera_pos_base, dtype=np.float64)))
    use_view_frame = (mode in ("camera_cone", "hybrid")) and has_cam

    anchor_entries: List[Tuple[str, np.ndarray, Optional[np.ndarray]]] = []
    if use_view_frame:
        eff_click_3d = click_xyz_m
        if eff_click_3d is None and click_xy_m is not None:
            d_cxy = np.hypot(pts[:, 0] - float(click_xy_m[0]), pts[:, 1] - float(click_xy_m[1]))
            nearest = pts[int(np.argmin(d_cxy))]
            eff_click_3d = (float(nearest[0]), float(nearest[1]), float(nearest[2]))
        a3d_list, anchor_dt_ratios = _extract_view_frame_anchors(
            pts, obj_center, cam_ray, cfg, click_xyz_m=eff_click_3d, pin_click_center=pin_click_center
        )
        anchor_entries = [(k, p3[:2], p3) for k, p3 in a3d_list]
    else:
        antipodal_cfg = AntipodalConfig(
            grid_res_m=cfg.grid_res_m,
            edge_margin_m=cfg.edge_margin_m,
            max_interior_anchors=cfg.max_anchors,
            anchor_spacing_m=cfg.anchor_spacing_m,
        )
        anchors, _, _ = _extract_interior_anchors(
            pts[:, :2], cfg=antipodal_cfg, click_xy_m=click_xy_m, pin_click_center=pin_click_center
        )
        if not anchors:
            anchors = [("median", obj_center[:2].copy())]
        anchors = anchors[: max(1, int(cfg.max_anchors))]
        anchor_dt_ratios = _compute_anchor_interior_scores(pts[:, :2], anchors, cfg.grid_res_m)
        anchor_entries = [(k, a_xy, None) for k, a_xy in anchors]

    rejected: Dict[str, int] = {}
    passed: List[Grasp6DCandidate] = []
    total_eval = 0

    for (a_kind, a_xy, a_3d), anchor_dt_norm in zip(anchor_entries, anchor_dt_ratios):
        for dir_src, z_appr in directions:
            geom = _compute_anchor_grasp_center(pts, a_xy, z_appr, support_z_m, cfg, anchor_3d=a_3d)
            if geom is None:
                total_eval += 1
                rejected["no_ray_surface"] = rejected.get("no_ray_surface", 0) + 1
                continue
            p_anchor_3d, p_grasp_base = geom

            rolls: List[float] = list(cfg.roll_angles_deg)
            minor_roll = _estimate_local_minor_roll(pts, p_anchor_3d, z_appr)
            if minor_roll is not None and all(abs(((minor_roll - r + 90.0) % 180.0) - 90.0) > 6.0 for r in rolls):
                rolls.append(minor_roll)

            tilt_deg = float(math.degrees(math.acos(float(np.clip(-z_appr[2], -1.0, 1.0)))))
            cam_angle_deg = (
                float(math.degrees(math.acos(float(np.clip(np.dot(z_appr, cam_ray), -1.0, 1.0)))))
                if has_cam
                else tilt_deg
            )

            for roll_deg in rolls:
                total_eval += 1
                cand, err = _evaluate_candidate_pose(
                    pts,
                    a_kind=a_kind,
                    anchor_dt_norm=anchor_dt_norm,
                    dir_src=dir_src,
                    z_appr=z_appr,
                    p_anchor_3d=p_anchor_3d,
                    p_grasp_base=p_grasp_base,
                    roll_deg=roll_deg,
                    tilt_deg=tilt_deg,
                    cam_angle_deg=cam_angle_deg,
                    support_z_m=support_z_m,
                    obs_pts=obs_pts,
                    obs_tree=obs_tree,
                    obj_check_pts=obj_check_pts,
                    sf=sf,
                    open_width_fn=open_width_fn,
                    ik_checker_fn=ik_checker_fn,
                    click_xy_m=click_xy_m,
                    click_xyz_m=click_xyz_m if use_view_frame else None,
                    mode=mode,
                    cfg=cfg,
                )
                if cand is not None:
                    passed.append(cand)
                elif err is not None:
                    rejected[err] = rejected.get(err, 0) + 1

    return _finalize_selection(
        passed,
        rejected,
        total_eval,
        mode,
        cfg,
        ai_quality_fn=ai_quality_fn,
        pin_click_center=pin_click_center,
    )
