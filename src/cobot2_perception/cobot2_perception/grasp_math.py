"""Pure-Python 6-DoF RGB-D grasp geometry, corridor clearance, and 2-step pre-grasp refinement.

All internal quantities follow REP-103 SI units: meters [m], radians [rad] (degrees explicitly suffixed `_deg`),
and quaternions `[qx, qy, qz, qw]`. Zero ROS runtime dependency in core math functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_selector import AntipodalSelection, select_best_grasp_local_antipodal
from .pca_2d import Pca2DConfig, build_topdown_rotation, estimate_grasp_2d_pca, normalize_pi_yaw

DEFAULT_APPROACH_DIST_M = 0.12
DEFAULT_MAX_OPEN_M = 0.095
DEFAULT_MIN_OPEN_M = 0.025


@dataclass
class GraspEstimate:
    """Canonical 6-DoF grasp representation (SI meters + quaternion in `base_link`).

    Orientation convention (`quat_xyzw` -> `R_base_grasp`):
      +Z = approach direction (pointing along finger tips toward the object)
      +Y = closing axis (line connecting left and right finger pads)
      +X = Y x Z
    """

    grasp_ok: bool = False
    reason: str = ""
    name: str = "object"
    source: str = "rgbd_pca2d"
    frame_id: str = "base_link"
    stamp_s: float = field(default_factory=time.time)
    position_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # object top/reference XYZ in base_link [m]
    quat_xyzw: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)  # top-down yaw=0 default
    approach_distance_m: float = DEFAULT_APPROACH_DIST_M
    width_m: float = 0.0
    height_m: float = 0.0
    clearance_width_m: float = 0.0  # <= 0 means unconstrained within max gripper opening
    side_obstacle_m: float = 0.0
    grasp_z_override_m: Optional[float] = None
    score: float = 0.0
    recommended_force_n: float = 0.0

    @property
    def rotation_matrix(self) -> np.ndarray:
        return Rotation.from_quat(list(self.quat_xyzw)).as_matrix()

    @property
    def approach_axis(self) -> np.ndarray:
        return self.rotation_matrix[:, 2]

    @property
    def closing_axis(self) -> np.ndarray:
        return self.rotation_matrix[:, 1]

    @property
    def yaw_deg(self) -> float:
        return yaw_deg_from_quat(self.quat_xyzw)


@dataclass
class RefineDiagnostics:
    """Internal Python-level telemetry from 2-step close-range refinement for visualization & Before/After archives."""

    filter_method: str                                 # "urdf_mesh" | "z_slice"
    pts_roi_all_base: np.ndarray                       # (M, 3) all ROI points above floor
    removed_self_base: np.ndarray                      # (R, 3) points masked out by self-filter
    target_obj_base: np.ndarray                        # (T, 3) preserved target object points
    neighbor_obs_base: np.ndarray                      # (N, 3) neighbor obstacle points
    z_upper_excl_m: float                              # reference Z-slice threshold (for visual comparison)
    floor_z_m: float
    padding_m: float
    per_link_removed: Dict[str, int] = field(default_factory=dict)
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)


@dataclass
class RefineOutcome:
    success: bool
    error_code: str = ""
    message: str = ""
    refined: Optional[GraspEstimate] = None
    center_shift_m: float = 0.0
    yaw_shift_deg: float = 0.0
    width_delta_m: float = 0.0
    recommended_open_width_m: float = 0.0
    diagnostics: Optional[RefineDiagnostics] = None


def build_topdown_grasp_quat(yaw_deg: float) -> Tuple[float, float, float, float]:
    """Return quaternion `[qx, qy, qz, qw]` for a top-down grasp with closing axis at `yaw_deg` in `base_link` XY."""
    R = build_topdown_rotation(math.radians(float(yaw_deg)), convention="doosan_z")
    q = Rotation.from_matrix(R).as_quat()
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def build_6dof_grasp_quat(
    tilt_deg: float,
    azimuth_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Build 6-DoF grasp quaternion `[qx, qy, qz, qw]` in `base_link` (`+Z` = approach, `+Y` = finger closing).

    - `tilt_deg = 0`   -> pure vertical top-down grasp (`approach = [0, 0, -1]`, `roll_deg` = closing yaw).
    - `tilt_deg = 90`  -> horizontal side grasp approaching along `[cos(azimuth), sin(azimuth), 0]`,
                          with `roll_deg = 0` keeping fingers horizontal (parallel to tabletop).
    """
    tilt_c = max(0.0, min(90.0, float(tilt_deg)))
    if tilt_c < 1e-3:
        return build_topdown_grasp_quat(float(roll_deg))
    tr = math.radians(tilt_c)
    ar = math.radians(float(azimuth_deg))
    z_appr = np.array(
        [math.sin(tr) * math.cos(ar), math.sin(tr) * math.sin(ar), -math.cos(tr)],
        dtype=np.float64,
    )
    z_appr /= max(1e-9, float(np.linalg.norm(z_appr)))
    # Base horizontal finger-closing direction perpendicular to approach (keeps jaws level with table at roll=0)
    y_horiz = np.array([-math.sin(ar), math.cos(ar), 0.0], dtype=np.float64)
    x_orth = np.cross(y_horiz, z_appr)
    x_orth /= max(1e-9, float(np.linalg.norm(x_orth)))
    y_horiz = np.cross(z_appr, x_orth)
    R0 = np.column_stack([x_orth, y_horiz, z_appr])
    if abs(float(roll_deg)) > 1e-4:
        R_spin = Rotation.from_rotvec(math.radians(float(roll_deg)) * z_appr).as_matrix()
        R0 = R_spin @ R0
    q = Rotation.from_matrix(R0).as_quat()
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def decompose_6dof_grasp_quat(quat_xyzw: Sequence[float]) -> Tuple[float, float, float]:
    """Inverse of `build_6dof_grasp_quat`: returns `(tilt_deg, azimuth_deg, roll_deg)`."""
    R = Rotation.from_quat([float(v) for v in quat_xyzw]).as_matrix()
    z_appr = R[:, 2]
    cos_t = max(-1.0, min(1.0, -float(z_appr[2])))
    tilt_deg = math.degrees(math.acos(cos_t))
    if tilt_deg < 1.0:
        return 0.0, 0.0, yaw_deg_from_quat(quat_xyzw)
    azimuth_deg = math.degrees(math.atan2(float(z_appr[1]), float(z_appr[0])))
    ar = math.radians(azimuth_deg)
    y_ref = np.array([-math.sin(ar), math.cos(ar), 0.0], dtype=np.float64)
    x_ref = np.cross(y_ref, z_appr)
    x_ref /= max(1e-9, float(np.linalg.norm(x_ref)))
    y_cur = R[:, 1]
    roll_deg = math.degrees(math.atan2(float(-np.dot(y_cur, x_ref)), float(np.dot(y_cur, y_ref))))
    roll_deg = ((roll_deg + 90.0) % 180.0) - 90.0
    return round(tilt_deg, 1), round(azimuth_deg, 1), round(roll_deg, 1)


def segment_3d_depth_connected_components(
    above_2d: np.ndarray,
    pts_base_grid: np.ndarray,
    *,
    edge_jump_m: float = 0.014,
) -> Tuple[int, np.ndarray]:
    """3D depth-discontinuity-aware connected components on a 2D foreground mask (`(H, W)`).

    Unlike 2D `cv2.connectedComponents(above_2d)` which merges foreground & background objects whose 2D silhouettes
    overlap (e.g. a foreground cup partially occluding a taller/wider switch panel behind it), this builds a
    4-connected pixel graph keeping edges ONLY where adjacent pixels are within `edge_jump_m` (default 14 mm)
    in 3D Euclidean space (`base_link`), preserving 100% of boundary pixels without occlusion bleed.

    Returns `(num_labels, cc_map)` with `0` = background and `1..num_labels-1` = 3D-continuous components.
    """
    mask = np.asarray(above_2d, dtype=bool)
    h, w = mask.shape[:2]
    cc_map = np.zeros((h, w), dtype=np.int32)
    ys, xs = np.nonzero(mask)
    n_valid = int(ys.size)
    if n_valid == 0:
        return 1, cc_map

    if edge_jump_m <= 0.0:
        import cv2

        return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    idx_grid = np.full((h, w), -1, dtype=np.int32)
    idx_grid[ys, xs] = np.arange(n_valid, dtype=np.int32)
    jump_sq = float(edge_jump_m) ** 2

    # Horizontal 4-neighbors
    h_both = mask[:, :-1] & mask[:, 1:]
    dh = pts_base_grid[:, 1:, :] - pts_base_grid[:, :-1, :]
    h_ok = h_both & (np.einsum("ijk,ijk->ij", dh, dh) <= jump_sq)
    uh = idx_grid[:, :-1][h_ok]
    vh = idx_grid[:, 1:][h_ok]

    # Vertical 4-neighbors
    v_both = mask[:-1, :] & mask[1:, :]
    dv = pts_base_grid[1:, :, :] - pts_base_grid[:-1, :, :]
    v_ok = v_both & (np.einsum("ijk,ijk->ij", dv, dv) <= jump_sq)
    uv = idx_grid[:-1, :][v_ok]
    vv = idx_grid[1:, :][v_ok]

    rows = np.concatenate([uh, vh, uv, vv])
    cols = np.concatenate([vh, uh, vv, uv])
    data = np.ones(rows.size, dtype=np.uint8)
    adj = coo_matrix((data, (rows, cols)), shape=(n_valid, n_valid))
    n_comp, labels_1d = connected_components(adj, directed=False, return_labels=True)
    cc_map[ys, xs] = labels_1d.astype(np.int32) + 1
    return int(n_comp) + 1, cc_map


# 근접 재관측(stride=2)에서 물체로 인정하는 최소 점 수. 바닥 깊이 잡음 조각은 보통 이보다 작습니다.
REFINE_MIN_COMPONENT_PTS = 60


def select_target_component(
    cc_map: np.ndarray,
    num_labels: int,
    roi_mask: np.ndarray,
    pts_base_grid: np.ndarray,
    center_xy: np.ndarray,
    *,
    near_radius_m: float = 0.02,
) -> Tuple[int, int]:
    """`(선택한 라벨, 가장 큰 덩어리의 점 수)`를 반환합니다. 고를 덩어리가 없으면 라벨은 0입니다.

    처음 지정한 위치 둘레에 점이 가장 많은 덩어리를 고릅니다. 중앙값 거리로 고르면 끝을 클릭한 긴 물체가
    클릭 근처의 작은 잡음 조각에 밀립니다. 둘레에 아무것도 없으면 중앙값이 가장 가까운 덩어리를 씁니다.
    """
    labels = np.where(roi_mask, cc_map, 0)
    sizes = np.bincount(labels.ravel(), minlength=max(1, num_labels))
    sizes[0] = 0
    big = np.flatnonzero(sizes >= REFINE_MIN_COMPONENT_PTS)
    largest = int(sizes.max())
    if big.size == 0:
        return 0, largest
    r = np.hypot(pts_base_grid[..., 0] - center_xy[0], pts_base_grid[..., 1] - center_xy[1])
    near = np.bincount(labels[r <= near_radius_m].ravel(), minlength=sizes.size)[big]
    if near.max() > 0:
        return int(big[int(np.argmax(near))]), largest
    dists = [float(np.linalg.norm(np.median(pts_base_grid[labels == b][:, :2], axis=0) - center_xy)) for b in big]
    return int(big[int(np.argmin(dists))]), largest


def yaw_deg_from_quat(quat_xyzw: Sequence[float]) -> float:
    """Extract normalized parallel-jaw closing-axis yaw in [-90, 90] deg from grasp quaternion."""
    R = Rotation.from_quat([float(x) for x in quat_xyzw]).as_matrix()
    close_xy = R[:2, 1]
    if float(np.linalg.norm(close_xy)) < 1e-6:
        return 0.0
    return round(math.degrees(normalize_pi_yaw(math.atan2(float(close_xy[1]), float(close_xy[0])))), 2)


def depth_image_to_meters(depth_img: np.ndarray) -> np.ndarray:
    """Convert `16UC1` (mm, RealSense) or `32FC1` (m, Gazebo) depth image to float64 meters."""
    arr = np.asarray(depth_img)
    if arr.dtype == np.uint16:
        out = arr.astype(np.float64) * 0.001
        out[arr == 0] = np.nan
        return out
    out = arr.astype(np.float64)
    out[~np.isfinite(out) | (out <= 0.0)] = np.nan
    return out


def pointcloud2_xyz_to_numpy(msg) -> np.ndarray:
    """Vectorized `(N, 3)` float64 XYZ extraction from `sensor_msgs/msg/PointCloud2` (no Python per-point loop)."""
    n_pts = int(msg.width) * int(msg.height)
    if n_pts == 0 or not msg.data:
        return np.empty((0, 3), dtype=np.float64)
    offsets = {f.name: int(f.offset) for f in msg.fields}
    if not {"x", "y", "z"}.issubset(offsets):
        return np.empty((0, 3), dtype=np.float64)
    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [endian + "f4", endian + "f4", endian + "f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": int(msg.point_step),
        }
    )
    structured = np.frombuffer(msg.data, dtype=dtype, count=n_pts)
    pts = np.column_stack([structured["x"], structured["y"], structured["z"]]).astype(np.float64, copy=False)
    valid = np.all(np.isfinite(pts), axis=1)
    return pts[valid]


def backproject_pixel_to_base(
    depth_m: np.ndarray,
    u: int,
    v: int,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
    *,
    patch_radius: int = 2,
    min_depth_m: float = 0.12,
    max_depth_m: float = 2.5,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Backproject a pixel `(u, v)` using a 5x5 median depth patch into `(p_cam_m, p_base_m)`."""
    h, w = depth_m.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return None
    fx, fy, cx, cy = intrinsics
    if fx <= 0.0 or fy <= 0.0:
        return None
    patch = depth_m[
        max(0, v - patch_radius):min(h, v + patch_radius + 1),
        max(0, u - patch_radius):min(w, u + patch_radius + 1),
    ]
    valid = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]
    if valid.size == 0:
        return None
    z_m = float(np.median(valid))
    p_cam = np.array([(u - cx) * z_m / fx, (v - cy) * z_m / fy, z_m], dtype=np.float64)
    p_base = (np.asarray(T_base_cam, dtype=np.float64) @ np.append(p_cam, 1.0))[:3]
    return p_cam, p_base


def compute_drag_grasp_base(
    depth_m: np.ndarray,
    u1: int,
    v1: int,
    u2: int,
    v2: int,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
) -> Optional[Tuple[Tuple[float, float], float, float]]:
    """Convert two-finger image drag `(u1,v1)->(u2,v2)` into `(center_xy_m, yaw_deg, span_m)` in `base_link`."""
    if math.hypot(u2 - u1, v2 - v1) < 6.0:
        return None
    p1 = backproject_pixel_to_base(depth_m, u1, v1, intrinsics, T_base_cam)
    p2 = backproject_pixel_to_base(depth_m, u2, v2, intrinsics, T_base_cam)
    if p1 is None and p2 is None:
        return None
    fx, fy, cx, cy = intrinsics
    T = np.asarray(T_base_cam, dtype=np.float64)
    if p1 is not None:
        p1_cam, p1_base = p1
        z_ref = float(p1_cam[2])
    else:
        assert p2 is not None
        z_ref = float(p2[0][2])
        p1_cam = np.array([(u1 - cx) * z_ref / fx, (v1 - cy) * z_ref / fy, z_ref], dtype=np.float64)
        p1_base = (T @ np.append(p1_cam, 1.0))[:3]

    if p2 is not None and abs(float(p2[0][2]) - z_ref) <= 0.12:
        p2_base = p2[1]
    else:
        p2_cam = np.array([(u2 - cx) * z_ref / fx, (v2 - cy) * z_ref / fy, z_ref], dtype=np.float64)
        p2_base = (T @ np.append(p2_cam, 1.0))[:3]

    dxy = p2_base[:2] - p1_base[:2]
    dist_m = float(np.linalg.norm(dxy))
    if dist_m < 1e-4:
        return None
    mid_xy = (0.5 * float(p1_base[0] + p2_base[0]), 0.5 * float(p1_base[1] + p2_base[1]))
    yaw_deg = round(math.degrees(normalize_pi_yaw(math.atan2(float(dxy[1]), float(dxy[0])))), 1)
    span_m = round(max(0.008, min(0.094, dist_m)), 4)
    return mid_xy, yaw_deg, span_m


def compute_corridor_clearance_m(
    all_roi_base: Optional[np.ndarray],
    pts_obj_base: np.ndarray,
    center_xy_m: np.ndarray,
    width_m: float,
    yaw_deg: float,
    floor_z_m: float,
    *,
    z_top_m: Optional[float] = None,
    pad_orth_half_m: float = 0.018,
    search_half_m: float = 0.075,
) -> Tuple[float, float]:
    """Measure symmetric obstacle-free opening corridor along `±u_close` and side obstacle height.

    Returns:
      (clearance_width_m, side_obstacle_m)
      - `clearance_width_m == 0.0` indicates no obstacles detected inside `±search_half_m` (unconstrained).
      - `clearance_width_m > 0.0` is `2 * min(d_pos, d_neg)` between center and nearest corridor obstacle.
      - `side_obstacle_m` is obstacle height above `floor_z_m` inside the immediate finger entry pocket.
    """
    if all_roi_base is None or all_roi_base.shape[0] == 0:
        return 0.0, 0.0

    yaw = math.radians(float(yaw_deg))
    u_close = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
    u_orth = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)

    rel_obj = pts_obj_base[:, :2] - center_xy_m[None, :]
    obj_half_close = (
        float(np.percentile(np.abs(rel_obj @ u_close), 98.0))
        if rel_obj.shape[0] >= 5
        else width_m * 0.5
    )
    half_clear = max(width_m * 0.5, obj_half_close)

    z_cap = (z_top_m + 0.045) if z_top_m is not None else (floor_z_m + 0.25)
    z_mask = (all_roi_base[:, 2] > floor_z_m + 0.008) & (all_roi_base[:, 2] <= z_cap)
    cand = all_roi_base[z_mask]
    if cand.shape[0] == 0:
        return 0.0, 0.0

    rel_all = cand[:, :2] - center_xy_m[None, :]
    p_close = rel_all @ u_close
    p_orth = np.abs(rel_all @ u_orth)
    in_strip = (p_orth <= pad_orth_half_m) & (np.abs(p_close) > half_clear + 0.006) & (np.abs(p_close) <= search_half_m)
    strip_pts = cand[in_strip]
    strip_pc = p_close[in_strip]

    pos_pc = strip_pc[strip_pc > 0.0]
    neg_pc = -strip_pc[strip_pc < 0.0]

    # 실기 고해상도(1280x720) 구형 물체의 얇은 경계 링/플라잉 픽셀 오탐 방지:
    # 최소 점 개수(>=12)와 닫힘 축 방향 실물 두께(p95 - p05 >= 4mm)를 함께 요구
    def _valid_side_dist(arr: np.ndarray) -> float:
        if arr.size < 12:
            return float("inf")
        p05, p95 = np.percentile(arr, [5.0, 95.0])
        if float(p95 - p05) < 0.004:
            return float("inf")
        return float(p05)

    d_pos = _valid_side_dist(pos_pc)
    d_neg = _valid_side_dist(neg_pc)
    d_min = min(d_pos, d_neg)
    clearance_width_m = round(2.0 * d_min, 4) if math.isfinite(d_min) else 0.0

    # Immediate finger-entry pocket obstacle height (legacy diagnostic + safety check)
    pocket_mask = (np.abs(strip_pc) >= half_clear + 0.010) & (np.abs(strip_pc) <= half_clear + 0.032)
    pocket_pts = strip_pts[pocket_mask]
    if pocket_pts.shape[0] >= 12:
        side_h = max(0.0, float(np.percentile(pocket_pts[:, 2], 85.0)) - floor_z_m)
    else:
        side_h = 0.0
    return clearance_width_m, round(side_h, 4)


def compute_minimal_open_width_m(
    width_m: float,
    clearance_width_m: float = 0.0,
    *,
    margin_per_side_m: float = 0.011,
    min_margin_per_side_m: float = 0.004,
    pad_thickness_per_side_m: float = 0.009,
    min_open_m: float = DEFAULT_MIN_OPEN_M,
    max_open_m: float = DEFAULT_MAX_OPEN_M,
) -> Tuple[float, bool]:
    """Compute minimal safe pre-grasp opening width clamped by neighbor corridor clearance.

    Formula:
      W_desired = W_obj + 2 * margin_per_side_m
      W_cap     = min(max_open_m, clearance_width_m - 2 * pad_thickness_per_side_m)  if clearance_width_m > 0
                  else max_open_m
      blocked   = W_cap < (W_obj + 2 * min_margin_per_side_m)
      W_open    = clamp(W_desired, max(min_open_m, W_obj + 2 * min_margin_per_side_m), W_cap)
    """
    w = max(0.005, float(width_m))
    required_min = w + 2.0 * float(min_margin_per_side_m)
    desired = max(float(min_open_m), w + 2.0 * float(margin_per_side_m))

    if clearance_width_m > 0.0:
        w_cap = min(float(max_open_m), float(clearance_width_m) - 2.0 * float(pad_thickness_per_side_m))
    else:
        w_cap = float(max_open_m)

    if w_cap < required_min:
        return round(max(0.0, w_cap), 4), True
    w_open = min(max(desired, required_min), w_cap)
    return round(w_open, 4), False


def estimate_grasp_from_cloud_base(
    pts_base: np.ndarray,
    *,
    floor_z_m: float = 0.099,
    label: str = "object",
    source: str = "universal_seg_tools+pca2d",
    score: float = 80.0,
    all_roi_base: Optional[np.ndarray] = None,
    override_yaw_deg: Optional[float] = None,
    override_width_m: Optional[float] = None,
    override_center_xy_m: Optional[Tuple[float, float]] = None,
    override_grasp_z_m: Optional[float] = None,
    override_quat_xyzw: Optional[Sequence[float]] = None,
    approach_distance_m: float = DEFAULT_APPROACH_DIST_M,
    grasp_algorithm: str = "local_antipodal",
    click_xy_m: Optional[Tuple[float, float]] = None,
    pin_click_center: bool = False,
    selection_out: Optional[List[AntipodalSelection]] = None,
) -> GraspEstimate:
    """Estimate a canonical 6-DoF `GraspEstimate` from a `base_link` object point cloud `(N, 3)` [m].

    `grasp_algorithm`:
      - `"local_antipodal"` (default): multi-anchor interior sampling + ±10 mm local cross-section width
        + parallel-side antipodal & unobstructed corridor yaw scoring.
      - `"pca_2d"`: legacy global 2D PCA minor-axis estimator (baseline / A-B comparison).
    """
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < 8:
        return GraspEstimate(
            grasp_ok=False,
            reason="유효한 3D 물체 점군이 부족합니다 (< 8 pts).",
            name=label,
            source=source,
        )

    above_floor = pts[pts[:, 2] >= floor_z_m + 0.002]
    if above_floor.shape[0] >= 8:
        pts = above_floor

    z_top_m = float(np.percentile(pts[:, 2], 92.0))
    height_m = max(0.002, z_top_m - floor_z_m)
    center_xy_m = np.median(pts[:, :2], axis=0)
    yaw_deg = 0.0
    width_m = float(np.ptp(pts[:, 0]))
    clearance_m: Optional[float] = None
    side_obs_m: Optional[float] = None
    used_antipodal = False

    alg = (grasp_algorithm or "local_antipodal").strip().lower()
    if alg == "local_antipodal" and pts.shape[0] >= 12 and override_quat_xyzw is None:
        sel_click = override_center_xy_m if override_center_xy_m is not None else click_xy_m
        sel_pin = bool(pin_click_center or (override_center_xy_m is not None))
        sel = select_best_grasp_local_antipodal(
            pts,
            neighbor_roi_base=all_roi_base,
            floor_z_m=floor_z_m,
            z_top_m=z_top_m,
            corridor_fn=compute_corridor_clearance_m,
            open_width_fn=compute_minimal_open_width_m,
            click_xy_m=sel_click,
            pin_click_center=sel_pin,
            override_yaw_deg=override_yaw_deg,
            override_width_m=override_width_m,
        )
        if selection_out is not None:
            selection_out.append(sel)
        if sel.best is not None:
            b = sel.best
            center_xy_m = np.array(b.center_xy_m, dtype=np.float64)
            yaw_deg = float(b.yaw_deg)
            width_m = float(b.width_m)
            clearance_m = float(b.clearance_width_m)
            side_obs_m = float(b.side_obstacle_m)
            score = float(b.score)
            used_antipodal = True

    if not used_antipodal:
        if pts.shape[0] >= 25:
            pca_cfg = Pca2DConfig(
                floor_z_m=floor_z_m,
                floor_point_margin_m=0.003,
                min_valid_points=20,
                max_gripper_open_m=DEFAULT_MAX_OPEN_M,
                width_occlusion_scale=1.12,
                tool_convention="doosan_z",
            )
            res = estimate_grasp_2d_pca(pts, cfg=pca_cfg)
            if res is not None:
                center_xy_m = res.pos_m[:2]
                yaw_deg = float(res.yaw_deg)
                yaw_r = math.radians(yaw_deg)
                u_close = np.array([math.cos(yaw_r), math.sin(yaw_r)], dtype=np.float64)
                proj_c = (pts[:, :2] - center_xy_m[None, :]) @ u_close
                span_96_m = float(np.percentile(proj_c, 98.0) - np.percentile(proj_c, 2.0))
                width_m = max(0.006, float(res.width_minor_m), min(DEFAULT_MAX_OPEN_M, span_96_m))
                z_top_m = max(z_top_m, float(res.z_surface_m))
                height_m = max(0.002, z_top_m - floor_z_m)
        else:
            width_m = max(0.006, min(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))))

    manual_used = False
    if override_center_xy_m is not None:
        center_xy_m = np.array([float(override_center_xy_m[0]), float(override_center_xy_m[1])], dtype=np.float64)
        manual_used = True
    if override_yaw_deg is not None:
        yaw_deg = float(math.degrees(normalize_pi_yaw(math.radians(float(override_yaw_deg)))))
        if not used_antipodal and override_width_m is None:
            yaw_r = math.radians(yaw_deg)
            u_close = np.array([math.cos(yaw_r), math.sin(yaw_r)], dtype=np.float64)
            proj_c = (pts[:, :2] - center_xy_m[None, :]) @ u_close
            if proj_c.size >= 8:
                span_manual = float(np.percentile(proj_c, 98.0) - np.percentile(proj_c, 2.0))
                width_m = max(0.006, min(0.094, span_manual))
        manual_used = True
    if override_width_m is not None:
        width_m = max(0.006, min(0.094, float(override_width_m)))
        manual_used = True
    if override_quat_xyzw is not None and len(override_quat_xyzw) == 4:
        quat = tuple(float(v) for v in override_quat_xyzw)
        yaw_deg = yaw_deg_from_quat(quat)
        manual_used = True
    else:
        quat = build_topdown_grasp_quat(yaw_deg)
    if manual_used and not source.startswith("manual"):
        source = f"manual_drag({source})"

    if clearance_m is None or side_obs_m is None or manual_used:
        clearance_m, side_obs_m = compute_corridor_clearance_m(
            all_roi_base,
            pts,
            center_xy_m,
            width_m,
            yaw_deg,
            floor_z_m,
            z_top_m=z_top_m,
        )
    return GraspEstimate(
        grasp_ok=True,
        reason="",
        name=label,
        source=source,
        frame_id="base_link",
        stamp_s=time.time(),
        position_m=(round(float(center_xy_m[0]), 5), round(float(center_xy_m[1]), 5), round(float(z_top_m), 5)),
        quat_xyzw=quat,
        approach_distance_m=float(approach_distance_m),
        width_m=round(float(width_m), 4),
        height_m=round(float(height_m), 4),
        clearance_width_m=clearance_m,
        side_obstacle_m=side_obs_m,
        grasp_z_override_m=None if override_grasp_z_m is None else round(float(override_grasp_z_m), 5),
        score=round(float(score), 1),
    )


def estimate_grasp_from_rgbd_click(
    depth_m: np.ndarray,
    u: int,
    v: int,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
    *,
    floor_z_m: float = 0.099,
    label: str = "object",
    roi_radius_px: int = 160,
    cluster_radius_m: float = 0.095,
    min_depth_m: float = 0.12,
    max_depth_m: float = 2.5,
    override_yaw_deg: Optional[float] = None,
    override_width_m: Optional[float] = None,
    override_center_xy_m: Optional[Tuple[float, float]] = None,
    override_grasp_z_m: Optional[float] = None,
    override_quat_xyzw: Optional[Sequence[float]] = None,
    pin_click_center: bool = False,
    depth_edge_jump_m: float = 0.014,
    grasp_algorithm: str = "local_antipodal",
    return_debug: bool = False,
):
    """Estimate `GraspEstimate` from a clicked pixel `(u, v)` using 3D depth-edge-aware connected components + PCA."""
    def _wrap_ret(est_val: GraspEstimate, dbg_override: Optional[Dict[str, Any]] = None):
        if not return_debug:
            return est_val
        base_dbg = {
            "p_seed_base": np.zeros(3, dtype=np.float64),
            "pts_obj": np.empty((0, 3), dtype=np.float64),
            "neighbor_pts": np.empty((0, 3), dtype=np.float64),
            "roi_bounds_px": (0, 0, 0, 0),
            "cc_map": np.zeros((1, 1), dtype=np.int32),
            "seed_lbl": 0,
            "depth_edge_jump_m": float(depth_edge_jump_m),
            "cc_ms": 0.0,
        }
        if dbg_override:
            base_dbg.update(dbg_override)
        return est_val, base_dbg

    bp = backproject_pixel_to_base(
        depth_m, u, v, intrinsics, T_base_cam, min_depth_m=min_depth_m, max_depth_m=max_depth_m
    )
    if bp is None:
        return _wrap_ret(
            GraspEstimate(
                grasp_ok=False,
                reason=f"클릭 픽셀({u},{v})의 유효 깊이 값이 없습니다.",
                name=label,
                source="rgbd_click_pca2d",
            )
        )
    p_seed_cam, p_seed_base = bp
    h, w = depth_m.shape[:2]
    fx, fy, cx, cy = intrinsics
    u0, u1 = max(0, u - roi_radius_px), min(w, u + roi_radius_px + 1)
    v0, v1 = max(0, v - roi_radius_px), min(h, v + roi_radius_px + 1)
    sub_d = depth_m[v0:v1, u0:u1]
    uu, vv = np.meshgrid(np.arange(u0, u1, dtype=np.float64), np.arange(v0, v1, dtype=np.float64))
    valid_2d = np.isfinite(sub_d) & (sub_d >= min_depth_m) & (sub_d <= max_depth_m)
    if not np.any(valid_2d):
        return _wrap_ret(
            GraspEstimate(grasp_ok=False, reason="ROI 내 유효 깊이 점군이 없습니다.", name=label, source="rgbd_click_pca2d"),
            {"p_seed_base": p_seed_base, "roi_bounds_px": (u0, v0, u1, v1)},
        )

    z_grid = np.where(valid_2d, sub_d, 0.0)
    x_cam = (uu - cx) * z_grid / fx
    y_cam = (vv - cy) * z_grid / fy
    pts_cam_grid = np.stack([x_cam, y_cam, z_grid], axis=-1)
    R = np.asarray(T_base_cam[:3, :3], dtype=np.float64)
    t = np.asarray(T_base_cam[:3, 3], dtype=np.float64)
    pts_base_grid = pts_cam_grid @ R.T + t
    pts_base_all = pts_base_grid[valid_2d]

    seed_z = float(p_seed_base[2])
    if seed_z < floor_z_m + 0.008:
        return _wrap_ret(
            GraspEstimate(
                grasp_ok=True,
                reason="surface_click",
                name=label,
                source="rgbd_click_surface",
                position_m=(round(float(p_seed_base[0]), 5), round(float(p_seed_base[1]), 5), round(seed_z, 5)),
                quat_xyzw=build_topdown_grasp_quat(override_yaw_deg or 0.0),
                width_m=override_width_m or 0.030,
                height_m=max(0.005, round(seed_z - floor_z_m, 4)),
                grasp_z_override_m=override_grasp_z_m,
                score=70.0,
            ),
            {"p_seed_base": p_seed_base, "neighbor_pts": pts_base_all, "roi_bounds_px": (u0, v0, u1, v1)},
        )

    above_2d = valid_2d & (pts_base_grid[:, :, 2] >= floor_z_m + 0.004)
    pts_obj = np.empty((0, 3), dtype=np.float64)
    neighbor_roi_base = pts_base_all
    t_cc0 = time.perf_counter()
    cc_map = np.zeros(above_2d.shape[:2], dtype=np.int32)
    seed_lbl = 0
    try:
        num_labels, cc_map = segment_3d_depth_connected_components(
            above_2d, pts_base_grid, edge_jump_m=float(depth_edge_jump_m)
        )
        lu, lv = u - u0, v - v0
        seed_lbl = int(cc_map[lv, lu]) if (0 <= lv < cc_map.shape[0] and 0 <= lu < cc_map.shape[1]) else 0
        if seed_lbl == 0:
            patch_cc = cc_map[max(0, lv - 4):lv + 5, max(0, lu - 4):lu + 5]
            nz = patch_cc[patch_cc > 0]
            if nz.size > 0:
                seed_lbl = int(np.bincount(nz).argmax())
        if seed_lbl > 0 and num_labels > 1:
            seed_mask = cc_map == seed_lbl
            comp_pts = pts_base_grid[seed_mask]
            dist_xy = np.linalg.norm(comp_pts[:, :2] - p_seed_base[:2], axis=1)
            pts_obj = comp_pts[dist_xy <= max(cluster_radius_m, 0.13)]
            # 구형·곡면 물체(오렌지·사과 등)의 급경사 테두리에서 14mm 깊이 단차로 떨어져 나온
            # 얇은 자가-실루엣 링 및 D435i 시차 그림자(NaN) 너머의 바닥 스테레오 블리드 파편을
            # 인접 장애물(neighbor_roi_base)에서 제외:
            #   1) inner_halo (~3.0 mm): 급경사 자체 테두리 링 (높이 무관)
            #   2) bleed_halo (~5.5 mm): 시차 그림자 너머 바닥 근처 낮은 블리드 (z_p90 <= floor + 26 mm)
            #      -> 타깃 바로 옆(4~5 mm)에 서 있는 키 큰 실제 장애물은 높이 상한으로 보존
            other_mask = above_2d & (~seed_mask)
            try:
                import cv2

                px_per_m = fx / max(0.15, float(p_seed_cam[2]))
                inner_halo_r = int(np.clip(round(0.0030 * px_per_m), 3, 10))
                bleed_halo_r = int(np.clip(round(0.0055 * px_per_m), inner_halo_r + 2, 16))
                min_comp_px = 35 if w >= 1000 else 15
                k_inner = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * inner_halo_r + 1, 2 * inner_halo_r + 1)
                )
                k_bleed = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * bleed_halo_r + 1, 2 * bleed_halo_r + 1)
                )
                seed_inner_halo = cv2.dilate(seed_mask.astype(np.uint8), k_inner) > 0
                seed_bleed_halo = cv2.dilate(seed_mask.astype(np.uint8), k_bleed) > 0
                bleed_z_cap_m = float(floor_z_m) + 0.026
                clean_other = np.zeros_like(other_mask, dtype=bool)
                other_lbls = np.unique(cc_map[other_mask])
                for ol in other_lbls:
                    if ol <= 0 or ol == seed_lbl:
                        continue
                    om = cc_map == ol
                    cnt = int(np.count_nonzero(om))
                    if cnt < min_comp_px:
                        continue
                    # 1) 3 mm 밀착 자가-테두리 링 제거
                    if (np.count_nonzero(om & seed_inner_halo) / float(cnt)) >= 0.85:
                        continue
                    # 2) 5.5 mm 시차 그림자 너머의 낮은 스테레오 블리드(<= 26 mm) 제거
                    if (np.count_nonzero(om & seed_bleed_halo) / float(cnt)) >= 0.85:
                        om_z_p90 = float(np.percentile(pts_base_grid[om, 2], 90.0))
                        if om_z_p90 <= bleed_z_cap_m:
                            continue
                    clean_other |= om
                neighbor_roi_base = pts_base_grid[clean_other]
            except Exception:
                neighbor_roi_base = pts_base_grid[other_mask]
    except Exception:
        pts_obj = np.empty((0, 3), dtype=np.float64)
    t_cc_ms = (time.perf_counter() - t_cc0) * 1000.0

    if pts_obj.shape[0] < 12:
        dist_xy = np.linalg.norm(pts_base_all[:, :2] - p_seed_base[:2], axis=1)
        obj_mask = (
            (pts_base_all[:, 2] >= floor_z_m + 0.004)
            & (dist_xy <= cluster_radius_m)
            & (np.abs(pts_base_all[:, 2] - seed_z) <= 0.05)
        )
        pts_obj = pts_base_all[obj_mask]
        neighbor_roi_base = pts_base_all[~obj_mask]

    eff_center_xy = (
        override_center_xy_m
        if override_center_xy_m is not None
        else ((float(p_seed_base[0]), float(p_seed_base[1])) if pin_click_center else None)
    )
    alg = (grasp_algorithm or "local_antipodal").strip().lower()
    src_tag = (
        ("rgbd_click_3d_cc_antipodal" if depth_edge_jump_m > 0.0 else "rgbd_click_2d_cc_antipodal")
        if alg == "local_antipodal"
        else ("rgbd_click_3d_cc_pca" if depth_edge_jump_m > 0.0 else "rgbd_click_2d_cc_pca")
    )
    sel_holder: List[AntipodalSelection] = []
    est = estimate_grasp_from_cloud_base(
        pts_obj,
        floor_z_m=floor_z_m,
        label=label,
        source=src_tag,
        score=82.0,
        all_roi_base=neighbor_roi_base,
        override_yaw_deg=override_yaw_deg,
        override_width_m=override_width_m,
        override_center_xy_m=eff_center_xy,
        override_grasp_z_m=override_grasp_z_m,
        override_quat_xyzw=override_quat_xyzw,
        grasp_algorithm=alg,
        click_xy_m=(float(p_seed_base[0]), float(p_seed_base[1])),
        pin_click_center=bool(pin_click_center),
        selection_out=sel_holder,
    )
    if return_debug:
        return est, {
            "p_seed_base": p_seed_base,
            "pts_obj": pts_obj,
            "neighbor_pts": neighbor_roi_base,
            "roi_bounds_px": (u0, v0, u1, v1),
            "cc_map": cc_map,
            "seed_lbl": seed_lbl,
            "antipodal_selection": sel_holder[0] if sel_holder else None,
            "depth_edge_jump_m": float(depth_edge_jump_m),
            "cc_ms": round(t_cc_ms, 3),
        }
    return est


def refine_grasp_from_close_rgbd(
    depth_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
    initial: GraspEstimate,
    *,
    floor_z_m: float = 0.099,
    roi_radius_m: float = 0.085,
    max_drift_m: float = 0.065,
    margin_per_side_m: float = 0.011,
    stride: int = 2,
    min_depth_m: float = 0.12,
    max_depth_m: float = 1.5,
    self_filter=None,
    link_transforms_base: Optional[Dict[str, np.ndarray]] = None,
    self_filter_padding_m: float = 0.008,
    collect_diagnostics: bool = False,
) -> RefineOutcome:
    """2-Step Closed-Loop (`Pre-grasp Look-again`): re-center grasp and measure corridor clearance up close.

    Self-filter modes:
      - Canonical (`self_filter` + `link_transforms_base` provided): masks out exact inflated URDF collision STL
        convex hulls of all 7 RG2 links via live `tf2` poses — ZERO object height clipping and full 6-DoF support.
      - Legacy fallback (`self_filter=None`): `base_link` Z-slice (`z <= init_z_top + 0.045 m`) kept for Before/After
        ablation benchmarking and environments without RG2 link TF frames.
    """
    t_total0 = time.perf_counter()
    if not initial.grasp_ok:
        return RefineOutcome(success=False, error_code="INVALID_INITIAL", message="초기 GraspTarget이 유효하지 않습니다.")

    h, w = depth_m.shape[:2]
    fx, fy, cx, cy = intrinsics
    if fx <= 0.0 or fy <= 0.0:
        return RefineOutcome(success=False, error_code="NO_CAMERA_INFO", message="카메라 내부 파라미터가 유효하지 않습니다.")

    t_bp0 = time.perf_counter()
    s = max(1, int(stride))
    sub_d = depth_m[::s, ::s]
    vv, uu = np.mgrid[0:h:s, 0:w:s]
    valid_2d = np.isfinite(sub_d) & (sub_d >= min_depth_m) & (sub_d <= max_depth_m)
    if not np.any(valid_2d):
        return RefineOutcome(success=False, error_code="TARGET_LOST", message="근접 프레임에 유효 깊이 데이터가 없습니다.")

    z_grid = np.where(valid_2d, sub_d, 0.0)
    pts_cam_grid = np.stack([(uu - cx) * z_grid / fx, (vv - cy) * z_grid / fy, z_grid], axis=-1)
    R_bc = np.asarray(T_base_cam[:3, :3], dtype=np.float64)
    t_bc = np.asarray(T_base_cam[:3, 3], dtype=np.float64)
    pts_base_grid = pts_cam_grid @ R_bc.T + t_bc
    t_bp_ms = (time.perf_counter() - t_bp0) * 1000.0

    init_pos = np.asarray(initial.position_m, dtype=np.float64)
    init_z_top = max(float(init_pos[2]), floor_z_m + max(initial.height_m, 0.02))
    z_upper_excl = init_z_top + 0.045
    z_lower_floor = floor_z_m + 0.004

    dx_grid = pts_base_grid[:, :, 0] - init_pos[0]
    dy_grid = pts_base_grid[:, :, 1] - init_pos[1]
    r_grid = np.hypot(dx_grid, dy_grid)

    base_roi_2d = valid_2d & (pts_base_grid[:, :, 2] >= z_lower_floor) & (r_grid <= roi_radius_m + 0.075)
    roi_pts_all = pts_base_grid[base_roi_2d]

    t_sf0 = time.perf_counter()
    per_link_removed: Dict[str, int] = {}
    removed_self_2d = np.zeros_like(base_roi_2d, dtype=bool)
    use_urdf = (self_filter is not None) and bool(link_transforms_base)
    filter_method = "urdf_mesh" if use_urdf else "z_slice"

    if use_urdf:
        if roi_pts_all.shape[0] > 0:
            is_robot, per_link_removed = self_filter.filter_points_base(
                roi_pts_all, link_transforms_base, padding_m=self_filter_padding_m
            )
            removed_self_2d[base_roi_2d] = is_robot
    else:
        removed_self_2d = base_roi_2d & (pts_base_grid[:, :, 2] > z_upper_excl)
    t_sf_ms = (time.perf_counter() - t_sf0) * 1000.0

    context_mask = base_roi_2d & (~removed_self_2d)
    removed_self_pts = pts_base_grid[removed_self_2d]
    neighbor_roi_base = np.empty((0, 3), dtype=np.float64)

    t_cl0 = time.perf_counter()
    largest_part = 0
    obj_cand_2d = context_mask & (r_grid <= roi_radius_m)
    pts_obj = np.empty((0, 3), dtype=np.float64)
    try:
        # stride=2 subsampled grid -> scale edge_jump proportionally (max 22 mm)
        eff_jump_m = min(0.025, 0.014 * max(1, s))
        num_labels, cc_map = segment_3d_depth_connected_components(
            context_mask, pts_base_grid, edge_jump_m=eff_jump_m
        )
        best_lbl, largest_part = select_target_component(
            cc_map, num_labels, obj_cand_2d, pts_base_grid, init_pos[:2]
        )
        if best_lbl > 0:
            pts_obj = pts_base_grid[(cc_map == best_lbl) & obj_cand_2d]
            neighbor_roi_base = pts_base_grid[context_mask & (cc_map != best_lbl)]
    except Exception:
        pts_obj = pts_base_grid[obj_cand_2d]
        neighbor_roi_base = pts_base_grid[context_mask & ~obj_cand_2d]
    t_cl_ms = (time.perf_counter() - t_cl0) * 1000.0

    def _make_diag(t_pca_ms: float) -> Optional[RefineDiagnostics]:
        if not collect_diagnostics:
            return None
        return RefineDiagnostics(
            filter_method=filter_method,
            pts_roi_all_base=roi_pts_all,
            removed_self_base=removed_self_pts,
            target_obj_base=pts_obj,
            neighbor_obs_base=neighbor_roi_base,
            z_upper_excl_m=z_upper_excl,
            floor_z_m=floor_z_m,
            padding_m=float(self_filter_padding_m),
            per_link_removed=dict(per_link_removed),
            stage_timings_ms={
                "backproject_ms": round(t_bp_ms, 3),
                "self_filter_ms": round(t_sf_ms, 3),
                "cluster_ms": round(t_cl_ms, 3),
                "pca_ms": round(t_pca_ms, 3),
                "total_ms": round((time.perf_counter() - t_total0) * 1000.0, 3),
            },
        )

    if pts_obj.shape[0] < REFINE_MIN_COMPONENT_PTS:
        near = r_grid <= roi_radius_m
        return RefineOutcome(
            success=False,
            error_code="TARGET_LOST",
            message=(
                f"Pre-grasp 근접 시야에서 물체를 찾지 못했습니다 (가장 큰 덩어리 {largest_part}점 < "
                f"{REFINE_MIN_COMPONENT_PTS}점, 유효 깊이 {int(np.sum(valid_2d & near))}점, "
                f"바닥 위 {int(np.sum(base_roi_2d & near))}점, "
                f"그리퍼로 제외 {int(np.sum(removed_self_2d & near))}점)."
            ),
            diagnostics=_make_diag(0.0),
        )

    t_pca0 = time.perf_counter()
    is_manual = str(initial.source).startswith("manual")
    init_yaw_deg = initial.yaw_deg
    is_tilted_6dof = abs(float(initial.approach_axis[2])) < 0.98
    est = estimate_grasp_from_cloud_base(
        pts_obj,
        floor_z_m=floor_z_m,
        label=initial.name,
        source=f"refined_{filter_method}({initial.source})",
        score=max(initial.score, 90.0),
        all_roi_base=neighbor_roi_base,
        override_yaw_deg=init_yaw_deg if is_manual else None,
        override_width_m=initial.width_m if is_manual else None,
        override_grasp_z_m=initial.grasp_z_override_m,
        approach_distance_m=initial.approach_distance_m,
        grasp_algorithm="pca_2d" if is_tilted_6dof else "local_antipodal",
        click_xy_m=(float(init_pos[0]), float(init_pos[1])),
    )
    t_pca_ms = (time.perf_counter() - t_pca0) * 1000.0
    if not est.grasp_ok:
        return RefineOutcome(
            success=False, error_code="TARGET_LOST", message=est.reason, diagnostics=_make_diag(t_pca_ms)
        )

    init_appr = initial.approach_axis
    if abs(float(init_appr[2])) < 0.98:
        est.quat_xyzw = initial.quat_xyzw

    est.recommended_force_n = initial.recommended_force_n

    shift_xy = float(np.linalg.norm(np.asarray(est.position_m[:2]) - init_pos[:2]))
    shift_3d = float(np.linalg.norm(np.asarray(est.position_m) - init_pos))
    if shift_xy > float(max_drift_m):
        return RefineOutcome(
            success=False,
            error_code="DRIFT_EXCEEDED",
            message=f"근접 재관측 중심 편차({shift_xy * 1000.0:.1f} mm)가 허용 한계({max_drift_m * 1000.0:.1f} mm)를 초과했습니다.",
            refined=est,
            center_shift_m=shift_3d,
            diagnostics=_make_diag(t_pca_ms),
        )

    yaw_diff = math.degrees(normalize_pi_yaw(math.radians(est.yaw_deg - init_yaw_deg)))
    width_delta = float(est.width_m - initial.width_m)

    rec_open_m, blocked = compute_minimal_open_width_m(
        est.width_m,
        est.clearance_width_m,
        margin_per_side_m=margin_per_side_m,
    )
    if blocked:
        return RefineOutcome(
            success=False,
            error_code="OBSTACLE_BLOCKED",
            message=(
                f"손가락 진입 회랑 여유({est.clearance_width_m * 1000.0:.1f} mm)가 "
                f"물체 폭({est.width_m * 1000.0:.1f} mm)보다 좁아 안전 개방이 불가합니다."
            ),
            refined=est,
            center_shift_m=shift_3d,
            yaw_shift_deg=round(yaw_diff, 2),
            width_delta_m=round(width_delta, 4),
            recommended_open_width_m=rec_open_m,
            diagnostics=_make_diag(t_pca_ms),
        )

    return RefineOutcome(
        success=True,
        error_code="",
        message=(
            f"근접 재관측 완료 [{filter_method}]: Δxy={shift_xy * 1000.0:.1f}mm, Δyaw={yaw_diff:+.1f}°, "
            f"W={est.width_m * 1000.0:.1f}mm → 최소 개방 {rec_open_m * 1000.0:.1f}mm"
            + (f" (회랑 여유 {est.clearance_width_m * 1000.0:.1f}mm)" if est.clearance_width_m > 0 else "")
        ),
        refined=est,
        center_shift_m=round(shift_3d, 5),
        yaw_shift_deg=round(yaw_diff, 2),
        width_delta_m=round(width_delta, 4),
        recommended_open_width_m=rec_open_m,
        diagnostics=_make_diag(t_pca_ms),
    )


def refine_grasp_from_points_base(
    pts_all_base: np.ndarray,
    initial: GraspEstimate,
    *,
    floor_z_m: float = 0.099,
    roi_radius_m: float = 0.085,
    max_drift_m: float = 0.065,
    margin_per_side_m: float = 0.011,
    self_filter=None,
    link_transforms_base: Optional[Dict[str, np.ndarray]] = None,
    self_filter_padding_m: float = 0.008,
    collect_diagnostics: bool = True,
) -> RefineOutcome:
    """Pure 3D pointcloud refinement entry point (supports arbitrary 6-DoF side/tilted benchmarks & multi-view clouds)."""
    t_total0 = time.perf_counter()
    pts = np.asarray(pts_all_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    init_pos = np.asarray(initial.position_m, dtype=np.float64)
    init_z_top = max(float(init_pos[2]), floor_z_m + max(initial.height_m, 0.02))
    z_upper_excl = init_z_top + 0.045
    z_lower_floor = floor_z_m + 0.004

    r_xy = np.hypot(pts[:, 0] - init_pos[0], pts[:, 1] - init_pos[1])
    roi_mask = (pts[:, 2] >= z_lower_floor) & (r_xy <= roi_radius_m + 0.075)
    roi_pts = pts[roi_mask]

    t_sf0 = time.perf_counter()
    per_link_removed: Dict[str, int] = {}
    use_urdf = (self_filter is not None) and bool(link_transforms_base)
    filter_method = "urdf_mesh" if use_urdf else "z_slice"
    if use_urdf:
        removed_mask, per_link_removed = self_filter.filter_points_base(
            roi_pts, link_transforms_base, padding_m=self_filter_padding_m
        )
    else:
        removed_mask = roi_pts[:, 2] > z_upper_excl
    t_sf_ms = (time.perf_counter() - t_sf0) * 1000.0

    kept = roi_pts[~removed_mask]
    removed_pts = roi_pts[removed_mask]
    r_kept = np.hypot(kept[:, 0] - init_pos[0], kept[:, 1] - init_pos[1])
    pts_obj = kept[r_kept <= roi_radius_m]
    neighbor_pts = kept[r_kept > roi_radius_m]

    t_pca0 = time.perf_counter()
    is_tilted_6dof = abs(float(initial.approach_axis[2])) < 0.98
    est = estimate_grasp_from_cloud_base(
        pts_obj,
        floor_z_m=floor_z_m,
        label=initial.name,
        source=f"refined_{filter_method}({initial.source})",
        score=max(initial.score, 90.0),
        all_roi_base=neighbor_pts,
        approach_distance_m=initial.approach_distance_m,
        grasp_algorithm="pca_2d" if is_tilted_6dof else "local_antipodal",
        click_xy_m=(float(init_pos[0]), float(init_pos[1])),
    )
    t_pca_ms = (time.perf_counter() - t_pca0) * 1000.0

    diag = (
        RefineDiagnostics(
            filter_method=filter_method,
            pts_roi_all_base=roi_pts,
            removed_self_base=removed_pts,
            target_obj_base=pts_obj,
            neighbor_obs_base=neighbor_pts,
            z_upper_excl_m=z_upper_excl,
            floor_z_m=floor_z_m,
            padding_m=float(self_filter_padding_m),
            per_link_removed=dict(per_link_removed),
            stage_timings_ms={
                "self_filter_ms": round(t_sf_ms, 3),
                "pca_ms": round(t_pca_ms, 3),
                "total_ms": round((time.perf_counter() - t_total0) * 1000.0, 3),
            },
        )
        if collect_diagnostics
        else None
    )
    if not est.grasp_ok:
        return RefineOutcome(success=False, error_code="TARGET_LOST", message=est.reason, diagnostics=diag)
    if abs(float(initial.approach_axis[2])) < 0.98:
        est.quat_xyzw = initial.quat_xyzw
    shift_xy = float(np.linalg.norm(np.asarray(est.position_m[:2]) - init_pos[:2]))
    shift_3d = float(np.linalg.norm(np.asarray(est.position_m) - init_pos))
    yaw_diff = math.degrees(normalize_pi_yaw(math.radians(est.yaw_deg - initial.yaw_deg)))
    rec_open_m, blocked = compute_minimal_open_width_m(est.width_m, est.clearance_width_m, margin_per_side_m=margin_per_side_m)
    if shift_xy > float(max_drift_m):
        return RefineOutcome(
            success=False, error_code="DRIFT_EXCEEDED", message=f"Δxy={shift_xy*1000:.1f}mm > {max_drift_m*1000:.1f}mm",
            refined=est, center_shift_m=shift_3d, yaw_shift_deg=round(yaw_diff, 2),
            width_delta_m=round(est.width_m - initial.width_m, 4), recommended_open_width_m=rec_open_m, diagnostics=diag,
        )
    return RefineOutcome(
        success=not blocked,
        error_code="OBSTACLE_BLOCKED" if blocked else "",
        message=f"[{filter_method}] Δxy={shift_xy*1000:.1f}mm, W={est.width_m*1000:.1f}mm → open={rec_open_m*1000:.1f}mm",
        refined=est,
        center_shift_m=round(shift_3d, 5),
        yaw_shift_deg=round(yaw_diff, 2),
        width_delta_m=round(est.width_m - initial.width_m, 4),
        recommended_open_width_m=rec_open_m,
        diagnostics=diag,
    )


def _project_base_to_px(
    p_base_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    T_cam_base: np.ndarray,
) -> Optional[Tuple[int, int]]:
    fx, fy, cx, cy = intrinsics
    p_cam = (T_cam_base @ np.append(p_base_m, 1.0))[:3]
    if p_cam[2] <= 0.05:
        return None
    return int(round(fx * p_cam[0] / p_cam[2] + cx)), int(round(fy * p_cam[1] / p_cam[2] + cy))


def render_grasp_overlay(
    rgb: np.ndarray,
    primary: Optional[GraspEstimate],
    *,
    intrinsics: Optional[Tuple[float, float, float, float]] = None,
    T_base_cam: Optional[np.ndarray] = None,
    secondary: Optional[GraspEstimate] = None,
    click_uv: Optional[Tuple[int, int]] = None,
    drag_uv: Optional[Tuple[int, int]] = None,
    open_width_m: Optional[float] = None,
    fingertips_base: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    image_age_s: float = 0.0,
) -> np.ndarray:
    """Draw 6-DoF grasp center, closing axis, RG2 finger pads, and minimal pre-open span onto RGB image.

    `fingertips_base` draws the live measured finger tips (orange), `image_age_s` flags a frozen camera stream.
    """
    import cv2

    vis = rgb.copy()
    T_cam_base = np.linalg.inv(T_base_cam) if T_base_cam is not None else None

    if click_uv is not None:
        cv2.circle(vis, click_uv, 5, (255, 230, 40), 2)
    if click_uv is not None and drag_uv is not None:
        cv2.arrowedLine(vis, click_uv, drag_uv, (255, 190, 0), 2, tipLength=0.22)

    if primary is not None and primary.grasp_ok and intrinsics is not None and T_cam_base is not None:
        c_top_m = np.asarray(primary.position_m, dtype=np.float64)
        c_m = c_top_m.copy()
        if primary.grasp_z_override_m is not None:
            c_m[2] = float(primary.grasp_z_override_m)
        c_px = _project_base_to_px(c_m, intrinsics, T_cam_base)
        c_top_px = _project_base_to_px(c_top_m, intrinsics, T_cam_base)
        u_close = primary.closing_axis
        u_appr = primary.approach_axis
        u_orth = primary.rotation_matrix[:, 0]
        half_w = max(0.012, float(primary.width_m) * 0.5)
        pad_half = 0.014

        # 6-DoF approach direction arrow (pre-grasp -> grasp point)
        p_pre = _project_base_to_px(c_m - u_appr * 0.085, intrinsics, T_cam_base)
        if p_pre is not None and c_px is not None and math.hypot(p_pre[0] - c_px[0], p_pre[1] - c_px[1]) >= 4.0:
            cv2.arrowedLine(vis, p_pre, c_px, (255, 140, 240), 2, tipLength=0.25)
        if c_top_px is not None and c_px is not None and primary.grasp_z_override_m is not None:
            cv2.line(vis, c_top_px, c_px, (255, 215, 70), 1)
            cv2.circle(vis, c_top_px, 3, (255, 215, 70), -1)

        # Object span (green)
        p_l = _project_base_to_px(c_m - u_close * half_w, intrinsics, T_cam_base)
        p_r = _project_base_to_px(c_m + u_close * half_w, intrinsics, T_cam_base)
        if p_l is not None and p_r is not None:
            cv2.line(vis, p_l, p_r, (0, 240, 120), 3)
            for sign in (-1.0, 1.0):
                jaw_c = c_m + sign * u_close * half_w
                j1 = _project_base_to_px(jaw_c - u_orth * pad_half, intrinsics, T_cam_base)
                j2 = _project_base_to_px(jaw_c + u_orth * pad_half, intrinsics, T_cam_base)
                if j1 is not None and j2 is not None:
                    cv2.line(vis, j1, j2, (0, 255, 200), 4)

        # Minimal pre-grasp open span (cyan dashed-like outer markers)
        eff_open = open_width_m
        if eff_open is None:
            eff_open, _ = compute_minimal_open_width_m(primary.width_m, primary.clearance_width_m)
        half_o = max(half_w + 0.004, float(eff_open) * 0.5)
        for sign in (-1.0, 1.0):
            o_c = c_m + sign * u_close * half_o
            o1 = _project_base_to_px(o_c - u_orth * pad_half, intrinsics, T_cam_base)
            o2 = _project_base_to_px(o_c + u_orth * pad_half, intrinsics, T_cam_base)
            if o1 is not None and o2 is not None:
                cv2.line(vis, o1, o2, (80, 200, 255), 2)

        if c_px is not None:
            cv2.drawMarker(vis, c_px, (255, 60, 60), cv2.MARKER_CROSS, 18, 2)
            label_ko = (
                f"{primary.name} | 폭={primary.width_m * 1000:.0f}mm  "
                f"최소 개방={eff_open * 1000:.0f}mm  회전(Yaw)={primary.yaw_deg:+.0f}°"
            )
            drew_ko = False
            try:
                from pathlib import Path
                from PIL import Image as PilImage, ImageDraw, ImageFont

                font = None
                for fp, idx in (
                    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1),
                    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 1),
                    ("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 0),
                    ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 0),
                ):
                    if Path(fp).is_file():
                        font = ImageFont.truetype(fp, 17, index=idx)
                        break
                if font is not None:
                    pil_img = PilImage.fromarray(vis)
                    draw = ImageDraw.Draw(pil_img)
                    bbox = draw.textbbox((0, 0), label_ko, font=font)
                    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    draw.rectangle([8, 8, 22 + tw, 20 + th], fill=(12, 18, 26), outline=(40, 235, 130), width=1)
                    draw.text((15, 11), label_ko, fill=(70, 255, 155), font=font)
                    vis = np.asarray(pil_img)
                    drew_ko = True
            except Exception:
                drew_ko = False
            if not drew_ko:
                label_ascii = (
                    f"{primary.name} | W={primary.width_m * 1000:.0f}mm  "
                    f"open={eff_open * 1000:.0f}mm  yaw={primary.yaw_deg:+.0f}deg"
                )
                (tw, th), _ = cv2.getTextSize(label_ascii, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
                cv2.rectangle(vis, (8, 8), (18 + tw, 18 + th + 6), (12, 18, 26), -1)
                cv2.rectangle(vis, (8, 8), (18 + tw, 18 + th + 6), (40, 235, 130), 1)
                cv2.putText(vis, label_ascii, (13, 14 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 255, 150), 1, cv2.LINE_AA)

    if secondary is not None and secondary.grasp_ok and intrinsics is not None and T_cam_base is not None:
        s_m = np.asarray(secondary.position_m, dtype=np.float64)
        s_px = _project_base_to_px(s_m, intrinsics, T_cam_base)
        if s_px is not None:
            cv2.drawMarker(vis, s_px, (60, 180, 255), cv2.MARKER_DIAMOND, 20, 2)
            cv2.putText(
                vis, f"DEST {secondary.name}", (max(8, s_px[0] - 40), min(vis.shape[0] - 10, s_px[1] + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 200, 255), 2,
            )

    if fingertips_base is not None and intrinsics is not None and T_cam_base is not None:
        px = [_project_base_to_px(np.asarray(p, dtype=np.float64), intrinsics, T_cam_base) for p in fingertips_base]
        if px[0] is not None and px[1] is not None:
            cv2.line(vis, px[0], px[1], (255, 150, 30), 1, cv2.LINE_AA)
            for p in px:
                cv2.circle(vis, p, 7, (255, 150, 30), 2, cv2.LINE_AA)
            mid = ((px[0][0] + px[1][0]) // 2, (px[0][1] + px[1][1]) // 2)
            cv2.drawMarker(vis, mid, (255, 150, 30), cv2.MARKER_TILTED_CROSS, 14, 2)

    if image_age_s > 0.7:
        h_img, w_img = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (w_img - 1, h_img - 1), (230, 30, 30), 6)
        cv2.putText(
            vis, f"CAMERA FROZEN {image_age_s:.1f}s", (14, h_img - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 30, 30), 2, cv2.LINE_AA,
        )
    return vis


def estimate_to_ros_msg(est: GraspEstimate, stamp_msg=None):
    """Convert `GraspEstimate` to `cobot2_msgs.msg.GraspTarget`."""
    from cobot2_msgs.msg import GraspTarget

    msg = GraspTarget()
    msg.header.frame_id = est.frame_id or "base_link"
    if stamp_msg is not None:
        msg.header.stamp = stamp_msg
    msg.grasp_ok = bool(est.grasp_ok)
    msg.reason = str(est.reason)
    msg.name = str(est.name)
    msg.source = str(est.source)
    msg.grasp_pose.header.frame_id = est.frame_id or "base_link"
    if stamp_msg is not None:
        msg.grasp_pose.header.stamp = stamp_msg
    msg.grasp_pose.pose.position.x = float(est.position_m[0])
    msg.grasp_pose.pose.position.y = float(est.position_m[1])
    msg.grasp_pose.pose.position.z = float(est.position_m[2])
    msg.grasp_pose.pose.orientation.x = float(est.quat_xyzw[0])
    msg.grasp_pose.pose.orientation.y = float(est.quat_xyzw[1])
    msg.grasp_pose.pose.orientation.z = float(est.quat_xyzw[2])
    msg.grasp_pose.pose.orientation.w = float(est.quat_xyzw[3])
    msg.approach_distance_m = float(est.approach_distance_m)
    msg.width_m = float(est.width_m)
    msg.height_m = float(est.height_m)
    msg.clearance_width_m = float(est.clearance_width_m)
    msg.side_obstacle_m = float(est.side_obstacle_m)
    msg.has_grasp_z_override = est.grasp_z_override_m is not None
    msg.grasp_z_override_m = float(est.grasp_z_override_m) if est.grasp_z_override_m is not None else 0.0
    msg.score = float(est.score)
    msg.recommended_force_n = float(est.recommended_force_n)
    return msg


def estimate_from_ros_msg(msg) -> GraspEstimate:
    """Convert `cobot2_msgs.msg.GraspTarget` to `GraspEstimate`."""
    p = msg.grasp_pose.pose.position
    q = msg.grasp_pose.pose.orientation
    q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    quat = (q.x / q_norm, q.y / q_norm, q.z / q_norm, q.w / q_norm) if q_norm > 1e-6 else build_topdown_grasp_quat(0.0)
    return GraspEstimate(
        grasp_ok=bool(msg.grasp_ok),
        reason=str(msg.reason),
        name=str(msg.name),
        source=str(msg.source),
        frame_id=str(msg.grasp_pose.header.frame_id or msg.header.frame_id or "base_link"),
        position_m=(float(p.x), float(p.y), float(p.z)),
        quat_xyzw=quat,
        approach_distance_m=float(msg.approach_distance_m) if msg.approach_distance_m > 0.0 else DEFAULT_APPROACH_DIST_M,
        width_m=float(msg.width_m),
        height_m=float(msg.height_m),
        clearance_width_m=float(msg.clearance_width_m),
        side_obstacle_m=float(msg.side_obstacle_m),
        grasp_z_override_m=float(msg.grasp_z_override_m) if bool(msg.has_grasp_z_override) else None,
        score=float(msg.score),
        recommended_force_n=float(msg.recommended_force_n),
    )
