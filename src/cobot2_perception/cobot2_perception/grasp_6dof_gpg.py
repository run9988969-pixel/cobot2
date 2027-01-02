"""클린시트 순수 Python 6-DoF 파지 코어 (`GPG / Darboux + 3D Antipodal + RG2 STL`).

설계 원칙 (`docs/clean_6dof_core_design.md`):
  - 4-DoF / 탁상 전제(`floor_z_m`, `support_z_m`, `body_z_cut`, `above_2d`, `3D CC`,
    `2-Zone self-halo`, `corridor_blocked`, `w_clearance`, `heart_2d`, `is_topdown`)를
    일절 포함하지 않는다.
  - `rclpy`, `torch`, `grasp_selector`, `grasp_geometry`에 비의존한다.
  - 입력 좌표계(`base_link` 등)에 대해 완전히 `SE(3)` 불변이다: `(target_cloud, scene_cloud, camera_pos)`를
    임의의 강체 변환으로 회전·평행이동하면 산출된 파지 포즈도 동일하게 변환된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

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
_RG2_FINGER_LINKS: Tuple[str, ...] = (
    "rg2_left_inner_finger",
    "rg2_right_inner_finger",
)


@dataclass(frozen=True)
class Gpg6DConfig:
    """순수 6-DoF GPG/Darboux + 3D Antipodal + RG2 7-링크 STL 충돌 설정."""

    # Stage 1: 복셀 다운샘플링 & 법선/Darboux 추정
    voxel_size_m: float = 0.004
    normal_knn: int = 18
    num_samples: int = 14
    max_target_eval_pts: int = 1800
    # Stage 2: 후보 생성 (순수 GPG/Darboux 법선 -n) + STL 물리 패드 기반 적응형 깊이 탐색
    use_view_ray_candidate: bool = False
    view_ray_dedup_deg: float = 15.0
    roll_angles_deg: Tuple[float, ...] = (-60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
    depth_mode: str = "stl_bounded_center"  # "stl_bounded_center" | "fixed"
    insert_depths_m: Tuple[float, ...] = (0.026,)  # depth_mode=="fixed" 전용 (A/B 비교용)
    ray_radius_m: float = 0.022
    depth_backoff_m: float = 0.002
    depth_search_iters: int = 6
    # Stage 3: 3D 접촉 체적 & Antipodal 마찰 원뿔
    jaw_half_x_m: float = 0.012
    jaw_back_z_m: float = 0.032
    jaw_front_z_m: float = 0.012
    min_jaw_points: int = 8
    min_width_m: float = 0.005
    max_width_m: float = 0.094
    min_grip_dist_m: float = 0.008
    max_grip_dist_m: float = 0.030  # RG2 실측 평행 패드 길이(29.8 mm) 이하로 자동 추가 클램핑
    jaw_contact_band_m: float = 0.009
    min_side_points: int = 3
    friction_angle_deg: float = 36.9  # Gazebo conservative rg2_pad_mu=0.75 기준: atan(0.75) ≈ 36.87°
    side_normal_max_approach_cos: float = 0.85  # |n·z_appr| >= 0.85인 상면/전면 점은 측면 법선 판정에서 제외
    allow_single_side_occlusion: bool = True
    # Stage 4: RG2 7-링크 URDF STL 단일 충돌 검사 (`scene_cloud` + RANSAC 관측 평면 보강)
    scene_voxel_m: float = 0.004
    max_scene_radius_m: float = 0.30
    obstacle_padding_m: float = 0.004
    approach_check_dist_m: float = 0.050
    enable_palm_object_check: bool = True
    palm_collision_min_pts: int = 3
    enable_scene_planes: bool = True
    plane_max_count: int = 2
    plane_inlier_dist_m: float = 0.004
    plane_min_inliers: int = 40
    plane_min_ratio: float = 0.16
    plane_clearance_m: float = 0.003
    plane_bounds_pad_m: float = 0.060
    plane_ransac_iters: int = 120
    # Stage 4b: 깊이맵 기반 가시 자유공간 통과/탈락 게이트 (view_align 가점이 아닌 물리 관측 검증)
    enable_free_space_gate: bool = True
    free_space_min_dist_m: float = 0.015
    free_space_max_dist_m: float = 0.100
    free_space_samples: int = 10
    free_space_depth_tol_m: float = 0.010
    # Stage 5: 물리 게이트 통과 후 순위 기준 (3D 무게중심 근접도 1순위, view_align 제거)
    w_antipodal: float = 15.0
    w_depth: float = 15.0
    w_center: float = 50.0
    w_clearance: float = 20.0
    w_view_align: float = 0.0
    clearance_sat_m: float = 0.025
    # NBV 트리거 기준
    nbv_score_threshold: float = 55.0


@dataclass
class Gpg6DCandidate:
    """단일 순수 6-DoF 파지 후보의 SE(3) 포즈·접촉 품질·점수 분해."""

    seed_m: Tuple[float, float, float]
    source: str  # "normal" | "view_ray"
    grasp_center_m: Tuple[float, float, float]
    quat_xyzw: Tuple[float, float, float, float]
    approach_axis: Tuple[float, float, float]
    closing_axis: Tuple[float, float, float]
    width_m: float
    open_width_m: float
    grip_dist_m: float
    tip_z_m: float
    antipodal_mode: str  # "full_both" | "observed_single_side" | "span_fallback"
    antipodal_angle_l_deg: Optional[float]
    antipodal_angle_r_deg: Optional[float]
    min_scene_dist_m: float
    roll_deg: float
    score: float
    parts: Dict[str, float] = field(default_factory=dict)
    # 내부 유효 깊이 진단 정보 (관측·시각화·squeeze-out 판정용)
    insert_depth_m: float = 0.0
    d_valid_min_m: float = 0.0
    d_valid_max_m: float = 0.0
    d_max_limiter: str = ""
    reaches_center: bool = True
    dist_to_centroid_m: float = 0.0


@dataclass
class Gpg6DSelection:
    """순수 6-DoF 선택 결과 및 기각 통계."""

    best: Optional[Gpg6DCandidate]
    needs_nbv: bool
    nbv_reason: str
    total_evaluated: int
    passed_count: int
    rejected_reasons: Dict[str, int]
    top_candidates: List[Gpg6DCandidate] = field(default_factory=list)


def _normalize(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    if n < 1e-9 or not np.isfinite(n):
        return None
    return v / n


def _voxel_downsample(pts: np.ndarray, voxel_m: float) -> np.ndarray:
    if pts.shape[0] <= 120 or voxel_m <= 0.0:
        return pts
    keys = np.floor(pts / float(voxel_m)).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)]


def _farthest_point_sampling(pts: np.ndarray, k: int) -> np.ndarray:
    """결정론적 FPS(Farthest Point Sampling): 첫 시드는 무게중심에서 가장 가까운 표면점."""
    n = pts.shape[0]
    if n <= k:
        return np.arange(n, dtype=np.int64)
    center = np.mean(pts, axis=0)
    first = int(np.argmin(np.sum((pts - center[None, :]) ** 2, axis=1)))
    chosen = np.empty(k, dtype=np.int64)
    chosen[0] = first
    d_min = np.sum((pts - pts[first][None, :]) ** 2, axis=1)
    for i in range(1, k):
        nxt = int(np.argmax(d_min))
        chosen[i] = nxt
        d_new = np.sum((pts - pts[nxt][None, :]) ** 2, axis=1)
        d_min = np.minimum(d_min, d_new)
    return chosen


def estimate_normals_and_darboux(
    pts: np.ndarray,
    *,
    knn: int = 18,
    camera_pos: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """각 점의 외향 단위 법선 `n` 및 주곡률 접선 `(t1, t2)`를 PCA 고유분해로 추정한다.

    `camera_pos`가 주어지면 `(camera_pos - p_i) · n_i >= 0`으로 부호를 통일한다.
    `camera_pos`가 없으면 물체 무게중심 바깥쪽(`(p_i - c_obj) · n_i >= 0`)으로 정렬한다(SE(3) 불변).
    """
    n_pts = pts.shape[0]
    normals = np.zeros((n_pts, 3), dtype=np.float64)
    t1s = np.zeros((n_pts, 3), dtype=np.float64)
    t2s = np.zeros((n_pts, 3), dtype=np.float64)
    if n_pts < 4:
        normals[:, 2] = 1.0
        t1s[:, 0] = 1.0
        t2s[:, 1] = 1.0
        return normals, t1s, t2s

    k_eff = min(max(5, int(knn)), n_pts)
    tree = cKDTree(pts)
    _, nn_idx = tree.query(pts, k=k_eff)
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]
    centroid = np.mean(pts, axis=0)

    # NumPy 배치 공분산 + 배치 고유분해 (기존 Python 루프 + np.cross 1,500회 제거, 수식 동일)
    nbrs = pts[nn_idx]  # (N, k, 3)
    mu = np.mean(nbrs, axis=1, keepdims=True)
    q = nbrs - mu
    cov = np.einsum("nki,nkj->nij", q, q) / float(k_eff)
    _, vecs = np.linalg.eigh(cov)  # (N, 3, 3), 오름차순 고유값
    normals = vecs[:, :, 0]
    ref_dirs = (camera_pos[None, :] - pts) if camera_pos is not None else (pts - centroid[None, :])
    flip = np.einsum("ni,ni->n", normals, ref_dirs) < 0.0
    normals[flip] = -normals[flip]
    t1s = vecs[:, :, 1]
    t2s = np.cross(normals, t1s)
    t2_norm = np.linalg.norm(t2s, axis=1, keepdims=True)
    valid_t2 = t2_norm[:, 0] > 1e-9
    t2s[valid_t2] /= t2_norm[valid_t2]
    return normals, t1s, t2s


_DEFAULT_SF_CACHE: Optional[UrdfMeshSelfFilter] = None
_DEFAULT_SF_TRIED: bool = False


def _get_self_filter(self_filter: Optional[UrdfMeshSelfFilter]) -> Optional[UrdfMeshSelfFilter]:
    """요청마다 STL 파싱·ConvexHull을 재구축하지 않도록 기본 URDF 필터를 1회 지연 캐시한다."""
    global _DEFAULT_SF_CACHE, _DEFAULT_SF_TRIED
    if self_filter is not None:
        return self_filter
    if _DEFAULT_SF_TRIED:
        return _DEFAULT_SF_CACHE
    _DEFAULT_SF_TRIED = True
    try:
        _DEFAULT_SF_CACHE = UrdfMeshSelfFilter.from_rg2_urdf(default_padding_m=0.004)
    except Exception:
        _DEFAULT_SF_CACHE = None
    return _DEFAULT_SF_CACHE


_TIP_Z_CACHE: Dict[Tuple[int, int], float] = {}


def _tip_z_for_width(sf: Optional[UrdfMeshSelfFilter], width_m: float) -> float:
    w = max(0.0, min(0.110, float(width_m)))
    key = (id(sf) if sf is not None else 0, int(round(w * 2000.0)))  # 0.5 mm 양자화 캐시
    cached = _TIP_Z_CACHE.get(key)
    if cached is not None:
        return cached
    if sf is not None:
        tfs = compute_rg2_link_transforms(np.eye(4, dtype=np.float64), width_m=w)
        tips = sf.fingertip_points_base(tfs)
        if tips is not None:
            val = float(0.5 * (tips[0][2] + tips[1][2]))
            _TIP_Z_CACHE[key] = val
            return val
    val = float(0.233 - 0.18 * max(0.0, w - 0.02))
    _TIP_Z_CACHE[key] = val
    return val


def measure_rg2_flat_pad_depth_m(
    sf: Optional[UrdfMeshSelfFilter],
    *,
    ref_width_m: float = 0.040,
    flat_tol_m: float = 0.0015,
) -> float:
    """실제 RG2 URDF collision STL에서 평행 클램핑 패드 길이와 inner_knuckle 간격을 실측한다.

    `onrobot_rg_description` STL 실측 기준(폭 20~95 mm 전 구간 불변):
      - 평행 패드 길이: ~29.8 mm
      - inner_knuckle 끝단 거리: ~31.4~31.5 mm
    """
    if sf is None:
        return 0.0298
    try:
        tfs = compute_rg2_link_transforms(np.eye(4, dtype=np.float64), width_m=float(ref_width_m))
        meshes = sf.get_world_meshes(tfs, padding_m=0.0)
        lf = meshes.get("rg2_left_inner_finger", (np.empty((0, 3)), None))[0]
        rf = meshes.get("rg2_right_inner_finger", (np.empty((0, 3)), None))[0]
        if lf.shape[0] == 0 or rf.shape[0] == 0:
            return 0.0298
        tip_z = 0.5 * (float(lf[:, 2].max()) + float(rf[:, 2].max()))
        near_tip = lf[lf[:, 2] >= tip_z - 0.010]
        if near_tip.shape[0] == 0:
            return 0.0298
        inner_y = float(np.max(near_tip[:, 1])) if float(np.mean(lf[:, 1])) < 0.0 else float(np.min(near_tip[:, 1]))
        flat_mask = np.abs(lf[:, 1] - inner_y) <= float(flat_tol_m)
        pad_len = float(tip_z - float(lf[flat_mask, 2].min())) if bool(np.any(flat_mask)) else 0.0298
        ik_list = [
            meshes[k][0]
            for k in ("rg2_left_inner_knuckle", "rg2_right_inner_knuckle")
            if k in meshes and meshes[k][0].shape[0] > 0
        ]
        if ik_list:
            ik_max_z = float(np.vstack(ik_list)[:, 2].max())
            pad_len = min(pad_len, max(0.015, tip_z - ik_max_z))
        return float(np.clip(pad_len, 0.015, 0.045))
    except Exception:
        return 0.0298


def _build_local_axes(z_appr: np.ndarray, ref_tangent: np.ndarray, roll_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """접근축 `z_appr`와 Darboux 접선 `ref_tangent`만으로 오른손 `(x_orth, y_close)` 구성 (월드 Z 비의존)."""
    y0 = ref_tangent - float(np.dot(ref_tangent, z_appr)) * z_appr
    y0_u = _normalize(y0)
    if y0_u is None:
        # `ref_tangent`가 `z_appr`과 평행할 때만 최소 성분 축으로 직교 기저 생성
        axis = np.zeros(3, dtype=np.float64)
        axis[int(np.argmin(np.abs(z_appr)))] = 1.0
        y0_u = _normalize(np.cross(axis, z_appr))
        assert y0_u is not None
    x0_u = _normalize(np.cross(y0_u, z_appr))
    assert x0_u is not None
    rad = math.radians(float(roll_deg))
    c, s = math.cos(rad), math.sin(rad)
    y_close = _normalize(c * y0_u + s * x0_u)
    assert y_close is not None
    x_orth = _normalize(np.cross(y_close, z_appr))
    assert x_orth is not None
    return x_orth, y_close


@dataclass(frozen=True)
class ScenePlane:
    """`scene_cloud`에서 RANSAC으로 추출한 임의 방향 유한 평면 (수평·경사·벽 공통, SE(3) 불변)."""

    normal: np.ndarray
    point: np.ndarray
    u_axis: np.ndarray
    v_axis: np.ndarray
    u_bounds: Tuple[float, float]
    v_bounds: Tuple[float, float]
    inlier_count: int


def extract_scene_planes(
    scene_pts: np.ndarray,
    obj_center: np.ndarray,
    *,
    max_planes: int = 2,
    inlier_dist_m: float = 0.004,
    min_inliers: int = 40,
    min_ratio: float = 0.16,
    iters: int = 120,
    seed: int = 0,
) -> List[ScenePlane]:
    """`scene_cloud`에서 우세한 임의 방향 평면들을 결정론적 RANSAC으로 추출한다."""
    rem = np.asarray(scene_pts, dtype=np.float64).reshape(-1, 3)
    if rem.shape[0] < max(12, int(min_inliers)):
        return []
    rng = np.random.default_rng(int(seed))
    planes: List[ScenePlane] = []
    min_needed_base = max(int(min_inliers), int(round(float(min_ratio) * rem.shape[0])))

    for _ in range(max(1, int(max_planes))):
        if rem.shape[0] < min_needed_base:
            break
        n_rem = rem.shape[0]
        eval_pts = rem if n_rem <= 1500 else rem[:: max(1, n_rem // 1500)]
        n_ev = eval_pts.shape[0]
        min_ev = max(12, int(round(float(min_needed_base) * (float(n_ev) / float(n_rem)))))
        best_count = 0
        best_normal: Optional[np.ndarray] = None
        best_p0: Optional[np.ndarray] = None

        for _ in range(max(20, int(iters))):
            idx = rng.choice(n_ev, size=3, replace=False)
            p0, p1, p2 = eval_pts[idx[0]], eval_pts[idx[1]], eval_pts[idx[2]]
            n_raw = np.cross(p1 - p0, p2 - p0)
            n_len = float(np.linalg.norm(n_raw))
            if n_len < 1e-6:
                continue
            n_u = n_raw / n_len
            cnt = int(np.count_nonzero(np.abs((eval_pts - p0[None, :]) @ n_u) <= float(inlier_dist_m)))
            if cnt > best_count:
                best_count = cnt
                best_normal = n_u
                best_p0 = p0

        if best_normal is None or best_p0 is None or best_count < min_ev:
            break

        in_mask = np.abs((rem - best_p0[None, :]) @ best_normal) <= float(inlier_dist_m)
        inl = rem[in_mask]
        if inl.shape[0] < min_needed_base:
            break

        p_mean = np.mean(inl, axis=0)
        q = inl - p_mean[None, :]
        _, vecs = np.linalg.eigh((q.T @ q) / float(inl.shape[0]))
        n_fit = vecs[:, 0]
        if float(np.dot(obj_center - p_mean, n_fit)) < 0.0:
            n_fit = -n_fit
        if abs(float(np.dot(obj_center - p_mean, n_fit))) < 0.002:
            rem = rem[~in_mask]
            continue

        u_ax = vecs[:, 1]
        v_ax = np.cross(n_fit, u_ax)
        vn = float(np.linalg.norm(v_ax))
        if vn > 1e-9:
            v_ax /= vn
        pu = q @ u_ax
        pv = q @ v_ax
        planes.append(
            ScenePlane(
                normal=n_fit,
                point=p_mean,
                u_axis=u_ax,
                v_axis=v_ax,
                u_bounds=(float(np.percentile(pu, 1.0)), float(np.percentile(pu, 99.0))),
                v_bounds=(float(np.percentile(pv, 1.0)), float(np.percentile(pv, 99.0))),
                inlier_count=int(inl.shape[0]),
            )
        )
        rem = rem[~in_mask]
    return planes


def _check_planes_collision(
    verts_world: np.ndarray,
    planes: Sequence[ScenePlane],
    *,
    clearance_m: float = 0.003,
    bounds_pad_m: float = 0.060,
) -> bool:
    """유한 평면 경계 내부의 RG2 꼭짓점이 평면 반대측(`signed_d < -clearance_m`)을 침범하면 True."""
    if verts_world.shape[0] == 0 or not planes:
        return False
    pad = float(bounds_pad_m)
    thr = -float(clearance_m)
    for pl in planes:
        rel = verts_world - pl.point[None, :]
        pen = (rel @ pl.normal) < thr
        if not bool(np.any(pen)):
            continue
        rp = rel[pen]
        pu = rp @ pl.u_axis
        pv = rp @ pl.v_axis
        in_u = (pu >= pl.u_bounds[0] - pad) & (pu <= pl.u_bounds[1] + pad)
        in_v = (pv >= pl.v_bounds[0] - pad) & (pv <= pl.v_bounds[1] + pad)
        if bool(np.any(in_u & in_v)):
            return True
    return False


def _check_scene_stl_collision(
    sf: Optional[UrdfMeshSelfFilter],
    p_grasp: np.ndarray,
    R_grasp: np.ndarray,
    open_width_m: float,
    scene_pts: np.ndarray,
    scene_tree: Optional[cKDTree],
    scene_planes: Sequence[ScenePlane],
    target_check_pts: np.ndarray,
    cfg: Gpg6DConfig,
) -> Tuple[Optional[str], float, float]:
    """`scene_cloud` 전체(바닥·박스·벽·옆 물체) + RANSAC 관측 평면과 `RG2 7-링크 URDF STL` 단일 충돌 검사."""
    z_appr = R_grasp[:, 2]
    tip_z_open = _tip_z_for_width(sf, open_width_m)
    if sf is None:
        return None, tip_z_open, 0.05

    T_open = np.eye(4, dtype=np.float64)
    T_open[:3, :3] = R_grasp
    T_open[:3, 3] = p_grasp - tip_z_open * z_appr

    T_pre = np.eye(4, dtype=np.float64)
    T_pre[:3, :3] = R_grasp
    T_pre[:3, 3] = (p_grasp - float(cfg.approach_check_dist_m) * z_appr) - tip_z_open * z_appr

    tfs_open = compute_rg2_link_transforms(T_open, width_m=open_width_m)
    tfs_pre = compute_rg2_link_transforms(T_pre, width_m=open_width_m)

    meshes_open = sf.get_world_meshes(tfs_open, padding_m=0.0) if (scene_planes or scene_tree is not None) else {}
    if scene_planes:
        verts_open_all = np.vstack([v for v, _ in meshes_open.values()]) if meshes_open else np.empty((0, 3))
        if _check_planes_collision(
            verts_open_all,
            scene_planes,
            clearance_m=cfg.plane_clearance_m,
            bounds_pad_m=cfg.plane_bounds_pad_m,
        ):
            return "plane_collision_grasp", tip_z_open, 0.0
        meshes_pre = sf.get_world_meshes(tfs_pre, padding_m=0.0)
        verts_pre_all = np.vstack([v for v, _ in meshes_pre.values()]) if meshes_pre else np.empty((0, 3))
        if _check_planes_collision(
            verts_pre_all,
            scene_planes,
            clearance_m=cfg.plane_clearance_m,
            bounds_pad_m=cfg.plane_bounds_pad_m,
        ):
            return "plane_collision_pregrasp", tip_z_open, 0.0

    if scene_pts.shape[0] > 0:
        p_loc = (scene_pts - p_grasp[None, :]) @ R_grasp
        in_box = (
            (np.abs(p_loc[:, 0]) <= 0.110)
            & (np.abs(p_loc[:, 1]) <= 0.125)
            & (p_loc[:, 2] >= -(tip_z_open + float(cfg.approach_check_dist_m) + 0.030))
            & (p_loc[:, 2] <= 0.035)
        )
        scene_near = scene_pts[in_box]
        if scene_near.shape[0] > 0:
            if sf.has_hit_base(scene_near, tfs_open, padding_m=float(cfg.obstacle_padding_m), min_hits=1):
                return "scene_collision_grasp", tip_z_open, 0.0

            if sf.has_hit_base(scene_near, tfs_pre, padding_m=float(cfg.obstacle_padding_m), min_hits=1):
                return "scene_collision_pregrasp", tip_z_open, 0.0

    if cfg.enable_palm_object_check and target_check_pts.shape[0] > 0:
        min_pts = max(1, int(cfg.palm_collision_min_pts))
        non_finger_tfs = {k: v for k, v in tfs_open.items() if k in _RG2_NON_FINGER_LINKS}
        if sf.has_hit_base(target_check_pts, non_finger_tfs, padding_m=0.002, min_hits=min_pts):
            return "palm_object_collision", tip_z_open, 0.0
        # 열린 양쪽 손가락 날(2-링크 실제 STL)이 대상 물체 자체를 관통하는 가짜 절단 차단
        finger_tfs = {k: v for k, v in tfs_open.items() if k in _RG2_FINGER_LINKS}
        if sf.has_hit_base(target_check_pts, finger_tfs, padding_m=0.0, min_hits=min_pts):
            return "finger_object_collision", tip_z_open, 0.0

    min_scene_dist = 0.08
    if scene_tree is not None and meshes_open:
        all_v = np.vstack([v for v, _ in meshes_open.values()])
        if all_v.shape[0] > 320:
            all_v = all_v[:: max(1, all_v.shape[0] // 320)]
        dists, _ = scene_tree.query(all_v, k=1)
        if dists.size > 0:
            min_scene_dist = float(dists.min())
    return None, tip_z_open, min_scene_dist


def _jaw_slice_at_depth(
    pts: np.ndarray,
    p_grasp_init: np.ndarray,
    R_grasp: np.ndarray,
    y_close: np.ndarray,
    cfg: Gpg6DConfig,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float, Optional[str]]:
    """단일 삽입 깊이에서 조(jaw) 단면의 접촉점 마스크·중심 오프셋·파지 폭을 계산한다."""
    p_tcp = (pts - p_grasp_init[None, :]) @ R_grasp
    in_jaw = (
        (np.abs(p_tcp[:, 0]) <= float(cfg.jaw_half_x_m))
        & (np.abs(p_tcp[:, 1]) <= 0.5 * float(cfg.max_width_m))
        & (p_tcp[:, 2] >= -float(cfg.jaw_back_z_m))
        & (p_tcp[:, 2] <= float(cfg.jaw_front_z_m))
    )
    if int(np.count_nonzero(in_jaw)) < int(cfg.min_jaw_points):
        return None, None, 0.0, "no_jaw_contact"
    ys = np.sort(p_tcp[in_jaw, 1])
    k = ys.size
    y_lo = float(ys[int(0.03 * (k - 1))])
    y_hi = float(ys[int(0.97 * (k - 1))])
    width_m = y_hi - y_lo
    if width_m < float(cfg.min_width_m) or width_m > float(cfg.max_width_m):
        return None, None, width_m, "width_out_of_range"
    mid_y = 0.5 * (y_lo + y_hi)
    p_grasp = p_grasp_init + mid_y * y_close
    return in_jaw, p_tcp[in_jaw], width_m, None if p_grasp is not None else "no_jaw_contact"


def _probe_depth_collision(
    pts: np.ndarray,
    p_entry: np.ndarray,
    insert_m: float,
    z_appr: np.ndarray,
    R_grasp: np.ndarray,
    y_close: np.ndarray,
    scene_pts: np.ndarray,
    scene_tree: Optional[cKDTree],
    scene_planes: Sequence[ScenePlane],
    target_check_pts: np.ndarray,
    sf: Optional[UrdfMeshSelfFilter],
    cfg: Gpg6DConfig,
) -> Tuple[Optional[str], float]:
    """특정 삽입 깊이 `insert_m`에서 충돌 여부와 폭 `width_m`만 경량 판정한다."""
    p_init = p_entry + float(insert_m) * z_appr
    in_jaw, p_jaw, width_m, err = _jaw_slice_at_depth(pts, p_init, R_grasp, y_close, cfg)
    if err is not None or in_jaw is None or p_jaw is None:
        return err or "no_jaw_contact", width_m
    ys = np.sort(p_jaw[:, 1])
    k = ys.size
    mid_y = 0.5 * (float(ys[int(0.03 * (k - 1))]) + float(ys[int(0.97 * (k - 1))]))
    p_grasp = p_init + mid_y * y_close
    open_width_m = max(width_m + 0.008, min(0.095, max(0.025, width_m + 0.022)))
    stl_err, _, _ = _check_scene_stl_collision(
        sf,
        p_grasp,
        R_grasp,
        open_width_m,
        scene_pts,
        None,  # 이진 탐색 중 거리 트리 질의 생략 (최종 채점 1회만 수행)
        scene_planes,
        target_check_pts,
        cfg,
    )
    return stl_err, width_m


def find_valid_depth_window(
    pts: np.ndarray,
    p_entry: np.ndarray,
    z_appr: np.ndarray,
    x_orth: np.ndarray,
    y_close: np.ndarray,
    scene_pts: np.ndarray,
    scene_planes: Sequence[ScenePlane],
    target_check_pts: np.ndarray,
    sf: Optional[UrdfMeshSelfFilter],
    cfg: Gpg6DConfig,
    *,
    pad_depth_m: float,
) -> Tuple[bool, float, float, float, float, str, Optional[str]]:
    """RG2 실측 평행 패드 한계 안에서 `Push-until-collision` 상한 `d_max`와 중심 정렬 `d_star`를 구한다.

    반환: `(ok, d_star, d_min, d_max_safe, width_at_max, limiter_reason, fail_reason)`
    """
    R_grasp = np.column_stack([x_orth, y_close, z_appr])
    d_min = float(cfg.min_grip_dist_m)
    d_pad = min(float(cfg.max_grip_dist_m), float(pad_depth_m))
    if d_pad <= d_min:
        return False, d_min, d_min, d_pad, 0.0, "pad_limit", "grip_dist_out_of_range"

    # 1) 하한(d_min) 즉시 검증 — 바닥에 붙은 얇은 물체는 여기서 조기 탈락
    err_lo, w_lo = _probe_depth_collision(
        pts, p_entry, d_min, z_appr, R_grasp, y_close,
        scene_pts, None, scene_planes, target_check_pts, sf, cfg,
    )
    if err_lo is not None:
        return False, d_min, d_min, d_min, w_lo, err_lo, err_lo

    # 2) 평행 패드 끝(d_pad)이 무충돌이면 이진 탐색 없이 즉시 상한 확정
    err_hi, w_hi = _probe_depth_collision(
        pts, p_entry, d_pad, z_appr, R_grasp, y_close,
        scene_pts, None, scene_planes, target_check_pts, sf, cfg,
    )
    if err_hi is None:
        d_max_safe = d_pad
        limiter = "pad_limit"
        w_ref = w_hi
    else:
        lo, hi = d_min, d_pad
        w_ref = w_lo
        limiter = err_hi
        for _ in range(max(3, int(cfg.depth_search_iters))):
            mid = 0.5 * (lo + hi)
            err_m, w_m = _probe_depth_collision(
                pts, p_entry, mid, z_appr, R_grasp, y_close,
                scene_pts, None, scene_planes, target_check_pts, sf, cfg,
            )
            if err_m is None:
                lo = mid
                w_ref = w_m
            else:
                hi = mid
                limiter = err_m
        # 실제 충돌로 멈춘 경우에만 안전 여유(backoff)를 빼서 얇은 물체·평면 간섭 방지
        d_max_safe = max(d_min, lo - float(cfg.depth_backoff_m))

    # 3) 헛물림·squeeze-out 동시 방지: 중심선(W/2)을 유효 구간 [d_min, d_max_safe]로 클램핑
    d_star = float(np.clip(0.5 * w_ref, d_min, d_max_safe))
    return True, d_star, d_min, d_max_safe, w_ref, limiter, None


def _check_approach_free_space(
    p_grasp: np.ndarray,
    z_appr: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    T_cam_base: np.ndarray,
    cfg: Gpg6DConfig,
) -> Optional[str]:
    """접근 경로(`p_grasp - t*z_appr`)가 카메라가 관측한 자유공간(깊이맵 앞쪽)인지 검증한다.

    - 관측된 표면보다 뒤쪽(`z_cam > depth + tol`)이면 `"occluded_approach"` 반환.
    - 카메라 시야 밖 또는 깊이 결측 영역이면 `"unobserved_approach"` 반환.
    - 모든 샘플이 깊이맵 앞쪽(알려진 빈 공간)이면 `None` 반환.
    """
    fx, fy, cx, cy = [float(x) for x in intrinsics]
    h, w = depth_m.shape[:2]
    n_s = max(3, int(cfg.free_space_samples))
    ts = np.linspace(float(cfg.free_space_min_dist_m), float(cfg.free_space_max_dist_m), n_s)
    pts_b = p_grasp[None, :] - ts[:, None] * z_appr[None, :]
    pts_c = pts_b @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
    z_cs = pts_c[:, 2]
    if bool(np.any(z_cs <= 0.02)):
        return "unobserved_approach"
    us = np.rint(pts_c[:, 0] * fx / z_cs + cx).astype(np.int64)
    vs = np.rint(pts_c[:, 1] * fy / z_cs + cy).astype(np.int64)
    tol = float(cfg.free_space_depth_tol_m)
    for u, v, zc in zip(us, vs, z_cs):
        if not (0 <= u < w and 0 <= v < h):
            return "unobserved_approach"
        dm_v = float(depth_m[v, u])
        if not math.isfinite(dm_v) or dm_v < 0.08:
            return "unobserved_approach"
        if float(zc) > dm_v + tol:
            return "occluded_approach"
    return None


def _evaluate_gpg_candidate(
    pts: np.ndarray,
    normals: np.ndarray,
    obj_center: np.ndarray,
    *,
    seed_pt: np.ndarray,
    dir_src: str,
    z_appr: np.ndarray,
    p_grasp_init: np.ndarray,
    x_orth: np.ndarray,
    y_close: np.ndarray,
    roll_deg: float,
    cam_ray: Optional[np.ndarray],
    scene_pts: np.ndarray,
    scene_tree: Optional[cKDTree],
    scene_planes: Sequence[ScenePlane],
    target_check_pts: np.ndarray,
    sf: Optional[UrdfMeshSelfFilter],
    ik_checker: Optional[Callable[[np.ndarray, Tuple[float, float, float, float]], bool]],
    cfg: Gpg6DConfig,
    insert_depth_m: float = 0.0,
    d_valid_min_m: float = 0.0,
    d_valid_max_m: float = 0.0,
    d_max_limiter: str = "",
    pad_depth_m: float = 0.0298,
    skip_stl_check: bool = False,
    depth_vis_cb: Optional[Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]] = None,
) -> Tuple[Optional[Gpg6DCandidate], Optional[str]]:
    """단일 3D 후보 포즈에 대해 접촉 폭·Antipodal 마찰 원뿔·RG2 STL 단일 충돌·100점 채점을 수행."""
    R_grasp = np.column_stack([x_orth, y_close, z_appr])
    p_tcp = (pts - p_grasp_init[None, :]) @ R_grasp

    in_jaw = (
        (np.abs(p_tcp[:, 0]) <= float(cfg.jaw_half_x_m))
        & (np.abs(p_tcp[:, 1]) <= 0.5 * float(cfg.max_width_m))
        & (p_tcp[:, 2] >= -float(cfg.jaw_back_z_m))
        & (p_tcp[:, 2] <= float(cfg.jaw_front_z_m))
    )
    n_jaw = int(np.count_nonzero(in_jaw))
    if n_jaw < int(cfg.min_jaw_points):
        return None, "no_jaw_contact"

    ys = np.sort(p_tcp[in_jaw, 1])
    k = ys.size
    y_lo = float(ys[int(0.03 * (k - 1))])
    y_hi = float(ys[int(0.97 * (k - 1))])
    width_m = y_hi - y_lo
    if width_m < float(cfg.min_width_m) or width_m > float(cfg.max_width_m):
        return None, "width_out_of_range"

    mid_y = 0.5 * (y_lo + y_hi)
    p_grasp = p_grasp_init + mid_y * y_close
    y_c = p_tcp[in_jaw, 1] - mid_y
    z_c = p_tcp[in_jaw, 2]
    n_jaw_world = normals[in_jaw]

    grip_dist_m = float(max(0.0, -np.percentile(z_c, 10.0)))
    d_pad_eff = min(float(cfg.max_grip_dist_m), float(pad_depth_m))
    # 실측 패드 길이 대비 2mm 측정 노이즈 여유만 허용 (뒤쪽 벌어진 공동 진입 차단)
    if grip_dist_m < float(cfg.min_grip_dist_m) or grip_dist_m > d_pad_eff + 0.004:
        return None, "grip_dist_out_of_range"

    # Stage 3: 양측 패드 근방 접촉점 법선 기반 Antipodal 마찰 원뿔 검사
    # 1) 접근축과 거의 평행한 상면/전면 점(`|n·z_appr| >= side_normal_max_approach_cos`)은 측면 판정에서 제외한다.
    # 2) 외향 표면 법선 `n`의 부호를 유지해 좌측(`-y_close`)·우측(`+y_close`) 방향과 비교한다.
    #    (패드가 물체 안쪽으로 누르는 힘 `-n`과 `±y_close` 비교와 수학적으로 동일)
    # 3) 극소수 노이즈/곡면 정렬점 편법을 막기 위해 접촉 구간 법선 정렬도의 중앙값(50% 다수결)으로 판정한다.
    # 4) 양측 모두 측면 법선 근거가 부족한 무근거 `span_fallback`은 허용하지 않는다.
    hw = 0.5 * width_m
    band = float(cfg.jaw_contact_band_m)
    is_side_wall = np.abs(n_jaw_world @ z_appr) < float(cfg.side_normal_max_approach_cos)
    m_l = (y_c >= -hw - 0.002) & (y_c <= -hw + band) & is_side_wall
    m_r = (y_c >= hw - band) & (y_c <= hw + 0.002) & is_side_wall
    cnt_l = int(np.count_nonzero(m_l))
    cnt_r = int(np.count_nonzero(m_r))
    cos_fric = math.cos(math.radians(float(cfg.friction_angle_deg)))
    k_req = max(1, int(cfg.min_side_points))

    cl_eff: Optional[float] = None
    cr_eff: Optional[float] = None
    ang_l: Optional[float] = None
    ang_r: Optional[float] = None
    if cnt_l >= k_req:
        # 좌측 패드(-hw): 외향 법선은 -y_close 방향이어야 함 -> -(n · y_close) > 0
        cl_eff = float(np.clip(np.median(-(n_jaw_world[m_l] @ y_close)), -1.0, 1.0))
        ang_l = math.degrees(math.acos(cl_eff))
    if cnt_r >= k_req:
        # 우측 패드(+hw): 외향 법선은 +y_close 방향이어야 함 -> +(n · y_close) > 0
        cr_eff = float(np.clip(np.median(n_jaw_world[m_r] @ y_close), -1.0, 1.0))
        ang_r = math.degrees(math.acos(cr_eff))

    if cl_eff is not None and cr_eff is not None:
        if cl_eff < 0.0 or cr_eff < 0.0:
            return None, "wrong_sign_normal"
        if cl_eff < cos_fric or cr_eff < cos_fric:
            return None, "friction_cone_fail"
        antipodal_mode = "full_both"
        anti_factor = 0.5 * (cl_eff + cr_eff)
    elif cfg.allow_single_side_occlusion and (cl_eff is not None or cr_eff is not None):
        co = cl_eff if cl_eff is not None else cr_eff
        assert co is not None
        if co < 0.0:
            return None, "wrong_sign_normal"
        if co < cos_fric:
            return None, "friction_cone_fail"
        antipodal_mode = "observed_single_side"
        anti_factor = 0.55 * co
    elif cl_eff is None and cr_eff is None:
        return None, "no_side_normal_contact"
    else:
        return None, "friction_cone_fail"

    # Stage 4: RG2 7-링크 URDF STL 단일 충돌 검사 (find_valid_depth_window에서 d_max와 동일 깊이로 이미 검증된 경우 중복 스킵)
    open_width_m = max(width_m + 0.008, min(0.095, max(0.025, width_m + 0.022)))
    if skip_stl_check and sf is not None:
        tip_z_m = _tip_z_for_width(sf, open_width_m)
        min_scene_dist = 0.08
        if scene_tree is not None:
            T_open = np.eye(4, dtype=np.float64)
            T_open[:3, :3] = R_grasp
            T_open[:3, 3] = p_grasp - tip_z_m * z_appr
            tfs_open = compute_rg2_link_transforms(T_open, width_m=open_width_m)
            meshes_open = sf.get_world_meshes(tfs_open, padding_m=0.0)
            if meshes_open:
                all_v = np.vstack([v for v, _ in meshes_open.values()])
                if all_v.shape[0] > 320:
                    all_v = all_v[:: max(1, all_v.shape[0] // 320)]
                dists, _ = scene_tree.query(all_v, k=1)
                if dists.size > 0:
                    min_scene_dist = float(dists.min())
    else:
        stl_err, tip_z_m, min_scene_dist = _check_scene_stl_collision(
            sf, p_grasp, R_grasp, open_width_m, scene_pts, scene_tree, scene_planes, target_check_pts, cfg
        )
        if stl_err is not None:
            return None, stl_err

    # Stage 4b: 깊이맵 기반 가시 자유공간 통과/탈락 게이트 (미관측/가려진 뒷면 진입 차단)
    if cfg.enable_free_space_gate and depth_vis_cb is not None:
        fs_err = _check_approach_free_space(p_grasp, z_appr, depth_vis_cb[0], depth_vis_cb[1], depth_vis_cb[2], cfg)
        if fs_err is not None:
            return None, fs_err

    quat = tuple(float(v) for v in Rotation.from_matrix(R_grasp).as_quat())
    if ik_checker is not None and not bool(ik_checker(p_grasp, quat)):
        return None, "ik_unreachable"

    # Stage 5: 100점 정규화 점수화 (4-DoF 항목 0개, 물리 패드·중심선 기준)
    eff_d = insert_depth_m if insert_depth_m > 0.0 else grip_dist_m
    center_target = 0.5 * width_m
    reaches_center = bool(eff_d >= 0.45 * width_m)
    if center_target <= d_pad_eff:
        # 얇은 물체/캔(W/2 <= 패드 길이): 중심선(W/2) 부근일수록 만점 (과도한 깊이·얕은 집기 모두 감점)
        depth_f = float(np.clip(1.0 - abs(eff_d - center_target) / max(0.010, d_pad_eff), 0.3, 1.0))
    else:
        # 굵은 물체(W/2 > 패드 길이): 최대 유효 패드 깊이까지 진입할수록 만점
        depth_f = float(np.clip(eff_d / max(1e-4, d_pad_eff), 0.0, 1.0))

    # 3D 물체 무게중심(centroid) 거리 기반 1순위 평가 (들 때 회전 모멘트 최소화, 가장자리 편향 방지)
    dist_3d = float(np.linalg.norm(p_grasp - obj_center))
    obj_rad = max(0.025, float(np.percentile(np.linalg.norm(pts - obj_center[None, :], axis=1), 90.0)))
    center_f = max(0.0, 1.0 - dist_3d / obj_rad)

    clearance_f = float(np.clip(min_scene_dist / max(1e-4, float(cfg.clearance_sat_m)), 0.0, 1.0))
    view_f = max(0.0, float(np.dot(z_appr, cam_ray))) if (cam_ray is not None and cfg.w_view_align > 0.0) else 0.0

    parts = {
        "antipodal": round(float(cfg.w_antipodal) * anti_factor, 2),
        "depth": round(float(cfg.w_depth) * depth_f, 2),
        "center": round(float(cfg.w_center) * center_f, 2),
        "clearance": round(float(cfg.w_clearance) * clearance_f, 2),
        "view_align": round(float(cfg.w_view_align) * view_f, 2),
    }
    score = round(sum(parts.values()), 2)

    return Gpg6DCandidate(
        seed_m=(round(float(seed_pt[0]), 5), round(float(seed_pt[1]), 5), round(float(seed_pt[2]), 5)),
        source=dir_src,
        grasp_center_m=(round(float(p_grasp[0]), 5), round(float(p_grasp[1]), 5), round(float(p_grasp[2]), 5)),
        quat_xyzw=tuple(round(v, 5) for v in quat),
        approach_axis=(round(float(z_appr[0]), 5), round(float(z_appr[1]), 5), round(float(z_appr[2]), 5)),
        closing_axis=(round(float(y_close[0]), 5), round(float(y_close[1]), 5), round(float(y_close[2]), 5)),
        width_m=round(width_m, 4),
        open_width_m=round(open_width_m, 4),
        grip_dist_m=round(grip_dist_m, 4),
        tip_z_m=round(tip_z_m, 5),
        antipodal_mode=antipodal_mode,
        antipodal_angle_l_deg=None if ang_l is None else round(ang_l, 1),
        antipodal_angle_r_deg=None if ang_r is None else round(ang_r, 1),
        min_scene_dist_m=round(min_scene_dist, 5),
        roll_deg=round(float(roll_deg), 1),
        score=score,
        parts=parts,
        insert_depth_m=round(float(eff_d), 4),
        d_valid_min_m=round(float(d_valid_min_m), 4),
        d_valid_max_m=round(float(d_valid_max_m), 4),
        d_max_limiter=str(d_max_limiter),
        reaches_center=reaches_center,
        dist_to_centroid_m=round(dist_3d, 5),
    ), None


def select_grasps_gpg_6dof(
    target_cloud: np.ndarray,
    scene_cloud: Optional[np.ndarray] = None,
    *,
    camera_pos: Optional[Sequence[float]] = None,
    depth_visibility: Optional[Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]] = None,
    self_filter: Optional[UrdfMeshSelfFilter] = None,
    ik_checker: Optional[Callable[[np.ndarray, Tuple[float, float, float, float]], bool]] = None,
    config: Optional[Gpg6DConfig] = None,
) -> Gpg6DSelection:
    """대상 물체 점군과 주변 환경 점군만으로 순수 `SE(3)` 6-DoF 파지를 산출한다."""
    cfg = config or Gpg6DConfig()
    pts_raw = np.asarray(target_cloud, dtype=np.float64).reshape(-1, 3)
    pts_raw = pts_raw[np.all(np.isfinite(pts_raw), axis=1)]
    if pts_raw.shape[0] < 12:
        return Gpg6DSelection(
            best=None,
            needs_nbv=True,
            nbv_reason="유효한 3D 물체 점군이 부족합니다 (< 12 pts).",
            total_evaluated=0,
            passed_count=0,
            rejected_reasons={"too_few_points": 1},
        )

    pts = _voxel_downsample(pts_raw, cfg.voxel_size_m)
    if pts.shape[0] > int(cfg.max_target_eval_pts):
        pts = pts[:: max(1, pts.shape[0] // int(cfg.max_target_eval_pts))]
    # 단일 시점 점군의 앞면 밀도 쏠림을 완화하기 위해 p2-p98 경계 박스 중심을 사용한다.
    p_lo = np.percentile(pts, 2.0, axis=0)
    p_hi = np.percentile(pts, 98.0, axis=0)
    obj_center = 0.5 * (p_lo + p_hi)

    cam_p: Optional[np.ndarray] = None
    cam_ray: Optional[np.ndarray] = None
    if camera_pos is not None:
        cp = np.asarray(camera_pos, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(cp)) and float(np.linalg.norm(obj_center - cp)) > 0.03:
            cam_p = cp
            cam_ray = _normalize(obj_center - cp)

    normals, t1s, _ = estimate_normals_and_darboux(pts, knn=cfg.normal_knn, camera_pos=cam_p)
    seed_idx = _farthest_point_sampling(pts, int(cfg.num_samples))

    scene_pts = np.empty((0, 3), dtype=np.float64)
    scene_tree: Optional[cKDTree] = None
    scene_planes: List[ScenePlane] = []
    if scene_cloud is not None:
        sc = np.asarray(scene_cloud, dtype=np.float64).reshape(-1, 3)
        sc = sc[np.all(np.isfinite(sc), axis=1)]
        if sc.shape[0] > 0:
            near_sc = sc[np.linalg.norm(sc - obj_center[None, :], axis=1) <= float(cfg.max_scene_radius_m)]
            scene_pts = _voxel_downsample(near_sc, cfg.scene_voxel_m)
            if scene_pts.shape[0] > 0:
                scene_tree = cKDTree(scene_pts)
                if cfg.enable_scene_planes:
                    scene_planes = extract_scene_planes(
                        scene_pts,
                        obj_center,
                        max_planes=cfg.plane_max_count,
                        inlier_dist_m=cfg.plane_inlier_dist_m,
                        min_inliers=cfg.plane_min_inliers,
                        min_ratio=cfg.plane_min_ratio,
                        iters=cfg.plane_ransac_iters,
                    )

    sf = _get_self_filter(self_filter)
    pad_depth_m = measure_rg2_flat_pad_depth_m(sf)
    depth_vis_cb: Optional[Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]] = None
    if cfg.enable_free_space_gate and depth_visibility is not None:
        try:
            dm_v, intr_v, T_bc_v = depth_visibility
            T_cb_v = np.linalg.inv(np.asarray(T_bc_v, dtype=np.float64))
            depth_vis_cb = (np.asarray(dm_v, dtype=np.float64), tuple(float(x) for x in intr_v), T_cb_v)
        except Exception:
            depth_vis_cb = None
    rejected: Dict[str, int] = {}
    passed: List[Gpg6DCandidate] = []
    total_eval = 0
    dedup_cos = math.cos(math.radians(float(cfg.view_ray_dedup_deg)))

    for si in seed_idx:
        p_s = pts[int(si)]
        n_s = normals[int(si)]
        t1_s = t1s[int(si)]
        dirs: List[Tuple[str, np.ndarray]] = [("normal", -n_s)]
        if cfg.use_view_ray_candidate and cam_p is not None:
            vr = _normalize(p_s - cam_p)
            if vr is not None and float(np.dot(vr, -n_s)) < dedup_cos:
                dirs.append(("view_ray", vr))

        for dir_src, z_appr in dirs:
            rel = pts - p_s[None, :]
            d_appr = rel @ z_appr
            r_perp = np.linalg.norm(rel - d_appr[:, None] * z_appr[None, :], axis=1)
            in_ray = r_perp <= float(cfg.ray_radius_m)
            if int(np.count_nonzero(in_ray)) < 4:
                total_eval += 1
                rejected["no_ray_surface"] = rejected.get("no_ray_surface", 0) + 1
                continue
            d_ray = d_appr[in_ray]
            d_entry = float(np.percentile(d_ray, 5.0))
            p_entry = p_s + d_entry * z_appr

            for roll_deg in cfg.roll_angles_deg:
                x_orth, y_close = _build_local_axes(z_appr, t1_s, roll_deg)
                if cfg.depth_mode == "fixed":
                    for insert_m in cfg.insert_depths_m:
                        total_eval += 1
                        p_grasp_init = p_entry + float(insert_m) * z_appr
                        cand, err = _evaluate_gpg_candidate(
                            pts, normals, obj_center,
                            seed_pt=p_s, dir_src=dir_src, z_appr=z_appr,
                            p_grasp_init=p_grasp_init, x_orth=x_orth, y_close=y_close,
                            roll_deg=roll_deg, cam_ray=cam_ray,
                            scene_pts=scene_pts, scene_tree=scene_tree,
                            scene_planes=scene_planes, target_check_pts=pts,
                            sf=sf, ik_checker=ik_checker, cfg=cfg,
                            insert_depth_m=float(insert_m),
                            d_valid_min_m=float(cfg.min_grip_dist_m),
                            d_valid_max_m=min(float(cfg.max_grip_dist_m), pad_depth_m),
                            d_max_limiter="fixed",
                            pad_depth_m=pad_depth_m,
                        )
                        if cand is not None:
                            passed.append(cand)
                        elif err is not None:
                            rejected[err] = rejected.get(err, 0) + 1
                    continue

                total_eval += 1
                ok_d, d_star, d_min, d_max_safe, _, limiter, fail_err = find_valid_depth_window(
                    pts, p_entry, z_appr, x_orth, y_close,
                    scene_pts, scene_planes, pts, sf, cfg,
                    pad_depth_m=pad_depth_m,
                )
                if not ok_d:
                    r_key = fail_err or "grip_dist_out_of_range"
                    rejected[r_key] = rejected.get(r_key, 0) + 1
                    continue
                p_grasp_init = p_entry + d_star * z_appr
                # d_star가 방금 무충돌 검증된 d_max_safe와 같고 백오프 없는 pad_limit이면 중복 STL 생략
                can_skip_stl = (limiter == "pad_limit" and abs(d_star - d_max_safe) < 1e-6)
                cand, err = _evaluate_gpg_candidate(
                    pts, normals, obj_center,
                    seed_pt=p_s, dir_src=dir_src, z_appr=z_appr,
                    p_grasp_init=p_grasp_init, x_orth=x_orth, y_close=y_close,
                    roll_deg=roll_deg, cam_ray=cam_ray,
                    scene_pts=scene_pts, scene_tree=scene_tree,
                    scene_planes=scene_planes, target_check_pts=pts,
                    sf=sf, ik_checker=ik_checker, cfg=cfg,
                    insert_depth_m=d_star,
                    d_valid_min_m=d_min,
                    d_valid_max_m=d_max_safe,
                    d_max_limiter=limiter,
                    pad_depth_m=pad_depth_m,
                    skip_stl_check=can_skip_stl,
                    depth_vis_cb=depth_vis_cb,
                )
                if cand is not None:
                    passed.append(cand)
                elif err is not None:
                    rejected[err] = rejected.get(err, 0) + 1

    # 충돌·자유공간·마찰 원뿔·리치 게이트를 모두 통과한 후보들 내에서
    # 양면 관측 확인(full_both) 등급을 단일면 관측(observed_single_side)보다 우선 정렬한다.
    passed.sort(key=lambda c: (c.antipodal_mode == "full_both", c.score), reverse=True)
    top_k = passed[:10]
    chosen = passed[0] if passed else None
    if chosen is None:
        top_reason = max(rejected.items(), key=lambda kv: kv[1])[0] if rejected else "unknown"
        return Gpg6DSelection(
            best=None,
            needs_nbv=True,
            nbv_reason=f"유효한 순수 6-DoF 파지 후보 없음 (주요 기각: {top_reason})",
            total_evaluated=total_eval,
            passed_count=0,
            rejected_reasons=rejected,
        )

    needs_nbv = chosen.score < float(cfg.nbv_score_threshold)
    nbv_reason = f"최고 점수({chosen.score:.1f}) < 임계값({cfg.nbv_score_threshold:.1f})" if needs_nbv else ""
    return Gpg6DSelection(
        best=chosen,
        needs_nbv=needs_nbv,
        nbv_reason=nbv_reason,
        total_evaluated=total_eval,
        passed_count=len(passed),
        rejected_reasons=rejected,
        top_candidates=top_k,
    )
