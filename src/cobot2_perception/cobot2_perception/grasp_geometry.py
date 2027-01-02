"""3D 깊이 단차 분리, 픽셀 역투영, 드래그 파지, 회랑 간극 및 RGB-D/점군 파지 추정."""

from __future__ import annotations

import math
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_6dof_gpg import (
    Gpg6DConfig,
    Gpg6DSelection,
    select_grasps_gpg_6dof,
)
from .grasp_6dof_selector import (
    Grasp6DCandidate,
    Grasp6DConfig,
    Grasp6DSelection,
    select_best_grasp_6dof,
)
from .grasp_selector import AntipodalSelection, select_best_grasp_local_antipodal
from .grasp_types import (
    DEFAULT_APPROACH_DIST_M,
    DEFAULT_MAX_OPEN_M,
    DEFAULT_MIN_OPEN_M,
    GraspEstimate,
    build_topdown_grasp_quat,
    yaw_deg_from_quat,
)
from .pca_2d import Pca2DConfig, estimate_grasp_2d_pca, normalize_pi_yaw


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


def decode_compressed_depth_to_meters(raw_bytes: bytes, fmt: str = "") -> Optional[np.ndarray]:
    """ROS 2 `compressedDepth` (`16UC1` 및 `32FC1` 역양자화) 바이트를 float64 미터 배열로 디코딩한다.

    `compressed_depth_image_transport` 규약:
      - 선두 12바이트: `<iff` (`compressionFormat` 0=INV_DEPTH, `depthQuantA`, `depthQuantB`)
      - `32FC1; compressedDepth`: 16-bit PNG 값 `q > 0`에 대해 `z = depthQuantA / (q - depthQuantB)`
      - `16UC1; compressedDepth`: 16-bit PNG 값(mm)에 대해 `z = q * 0.001`
    """
    import cv2

    if not raw_bytes:
        return None
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    fmt_l = str(fmt or "").lower()
    is_comp_depth = "compresseddepth" in fmt_l
    is_32fc1 = "32fc1" in fmt_l

    if is_comp_depth and buf.size > 12:
        raw = cv2.imdecode(buf[12:], cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None
        if is_32fc1 and raw.dtype == np.uint16:
            comp_fmt, qa, qb = struct.unpack("<iff", raw_bytes[:12])
            if comp_fmt == 0 and math.isfinite(qa) and math.isfinite(qb) and abs(qa) > 1e-9:
                out = np.full(raw.shape, np.nan, dtype=np.float64)
                valid = raw > 0
                if np.any(valid):
                    denom = raw[valid].astype(np.float64) - float(qb)
                    safe = np.abs(denom) > 1e-9
                    z_vals = np.full(denom.shape, np.nan, dtype=np.float64)
                    z_vals[safe] = float(qa) / denom[safe]
                    z_vals[~np.isfinite(z_vals) | (z_vals <= 0.0)] = np.nan
                    out[valid] = z_vals
                return out
        return depth_image_to_meters(raw)

    raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if raw is None and buf.size > 12:
        raw = cv2.imdecode(buf[12:], cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    return depth_image_to_meters(raw)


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


def estimate_local_support_z_m(
    all_roi_base: Optional[np.ndarray],
    obj_pts_base: np.ndarray,
    fallback_floor_z_m: float,
    *,
    ring_inner_m: float = 0.015,
    ring_outer_m: float = 0.065,
    bin_m: float = 0.006,
    min_points: int = 24,
    min_peak_fraction: float = 0.20,
    elevation_margin_m: float = 0.012,
) -> float:
    """물체 주변 XY 링의 Z 히스토그램 최빈 평면으로 로컬 지지면 높이(`support_z_m`)를 추정합니다.

    박스·받침대 위에 놓인 물체에서 바닥(`fallback_floor_z_m`) 대신 실제 지지면을 찾아
    높이 `H` 과대 추정을 막습니다. 반투명 뚜껑이나 가장자리에서 낮은 깊이 노이즈가 섞여도
    `p20`처럼 아래로 끌려가지 않도록 최빈 평면(`bin_m` 간격)의 중앙값을 사용합니다.
    충분한 링 점군이나 우세한 상승 평면이 없으면 `fallback_floor_z_m`을 반환합니다.
    """
    fallback = float(fallback_floor_z_m)
    if all_roi_base is None:
        return fallback
    roi = np.asarray(all_roi_base, dtype=np.float64).reshape(-1, 3)
    obj = np.asarray(obj_pts_base, dtype=np.float64).reshape(-1, 3)
    roi = roi[np.all(np.isfinite(roi), axis=1)]
    obj = obj[np.all(np.isfinite(obj), axis=1)]
    if roi.shape[0] < min_points or obj.shape[0] < 8:
        return fallback

    obj_z_top = float(np.percentile(obj[:, 2], 92.0))
    z_lo = fallback - 0.010
    z_hi = obj_z_top - 0.010
    if z_hi <= z_lo + bin_m:
        return fallback

    xy_min = np.min(obj[:, :2], axis=0)
    xy_max = np.max(obj[:, :2], axis=0)
    dx = np.maximum(0.0, np.maximum(xy_min[0] - roi[:, 0], roi[:, 0] - xy_max[0]))
    dy = np.maximum(0.0, np.maximum(xy_min[1] - roi[:, 1], roi[:, 1] - xy_max[1]))
    d_box = np.hypot(dx, dy)
    ring_mask = (
        (d_box >= float(ring_inner_m))
        & (d_box <= float(ring_outer_m))
        & (roi[:, 2] >= z_lo)
        & (roi[:, 2] <= z_hi)
    )
    z_ring = roi[ring_mask, 2]
    if z_ring.size < min_points:
        return fallback

    bins = np.arange(z_lo, z_hi + bin_m, bin_m)
    if bins.size < 2:
        return fallback
    hist, edges = np.histogram(z_ring, bins=bins)
    if hist.size == 0 or int(hist.max()) < max(min_points // 2, 1):
        return fallback

    peak_i = int(np.argmax(hist))
    lo_b = float(edges[max(0, peak_i - 1)])
    hi_b = float(edges[min(len(edges) - 1, peak_i + 2)])
    in_peak = z_ring[(z_ring >= lo_b) & (z_ring <= hi_b)]
    if in_peak.size == 0:
        return fallback

    support_z = float(np.median(in_peak))
    if support_z <= fallback + float(elevation_margin_m):
        return fallback
    if (float(in_peak.size) / float(z_ring.size)) < float(min_peak_fraction):
        return fallback
    return round(support_z, 5)


def make_wrist_reach_checker(
    *,
    shoulder_z_m: float,
    max_reach_m: float,
    flange_plus_tcp_m: float,
    pre_grasp_offset_m: float = 0.120,
    min_margin_m: float = 0.050,
    shoulder_xy_m: Tuple[float, float] = (0.0, 0.0),
) -> Callable[[np.ndarray, Tuple[float, float, float, float]], bool]:
    """로봇 팔 손목 중심 최대 도달 거리 기반의 순수 기구학 필터 콜백을 생성한다.

    모든 기구학 치수(어깨 높이·최대 팔 길이·플랜지~TCP 오프셋)는 호출자(노드/설정)에서 주입하며,
    `grasp` 및 `pre_grasp` 두 지점의 손목 중심이 `max_reach_m - min_margin_m` 이내인지 검사한다.
    """
    shoulder = np.array([float(shoulder_xy_m[0]), float(shoulder_xy_m[1]), float(shoulder_z_m)], dtype=np.float64)
    limit_m = float(max_reach_m) - float(min_margin_m)
    wc_off = float(flange_plus_tcp_m)
    pre_off = float(pre_grasp_offset_m)

    def _check(p_grasp: np.ndarray, quat_xyzw: Tuple[float, float, float, float]) -> bool:
        p = np.asarray(p_grasp, dtype=np.float64).reshape(3)
        z_appr = Rotation.from_quat(quat_xyzw).as_matrix()[:, 2]
        p_pre = p - pre_off * z_appr
        wc_g = p - wc_off * z_appr
        wc_pre = p_pre - wc_off * z_appr
        return (
            float(np.linalg.norm(wc_g - shoulder)) <= limit_m
            and float(np.linalg.norm(wc_pre - shoulder)) <= limit_m
        )

    return _check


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
    click_xyz_m: Optional[Tuple[float, float, float]] = None,
    pin_click_center: bool = False,
    selection_out: Optional[List[AntipodalSelection]] = None,
    camera_pos_base: Optional[Sequence[float]] = None,
    depth_visibility: Optional[Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]] = None,
    config_6d: Optional[Grasp6DConfig] = None,
    selection_6d_out: Optional[List[Grasp6DSelection]] = None,
    gpg_selection_out: Optional[List[Gpg6DSelection]] = None,
    ik_checker: Optional[Callable[[np.ndarray, Tuple[float, float, float, float]], bool]] = None,
) -> GraspEstimate:
    """Estimate a canonical 6-DoF `GraspEstimate` from a `base_link` object point cloud `(N, 3)` [m].

    `grasp_algorithm`:
      - `"local_antipodal"` (default): 4-DoF multi-anchor interior sampling + ±10 mm local cross-section width.
      - `"local_antipodal_6dof"` (옵트인): TCP 로컬 `[x_orth, y_close, z_appr]` 6-DoF 다중 후보 + URDF 7-링크 STL 충돌 검증.
        (`"local_antipodal_6dof_world"` / `"local_antipodal_6dof_hybrid"` 별칭 및 `config_6d` 지원)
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

    support_z_m = estimate_local_support_z_m(all_roi_base, pts, floor_z_m)
    above_floor = pts[pts[:, 2] >= support_z_m + 0.002]
    if above_floor.shape[0] >= 8:
        pts = above_floor

    z_top_m = float(np.percentile(pts[:, 2], 92.0))
    height_m = max(0.002, z_top_m - support_z_m)
    center_xy_m = np.median(pts[:, :2], axis=0)
    yaw_deg = 0.0
    width_m = float(np.ptp(pts[:, 0]))
    clearance_m: Optional[float] = None
    side_obs_m: Optional[float] = None
    used_antipodal = False
    used_6dof = False
    collision_verified = False
    open_width_6d_m = 0.0
    quat_6d: Optional[Tuple[float, float, float, float]] = None
    grasp_z_6d_m: Optional[float] = None

    alg = (grasp_algorithm or "local_antipodal").strip().lower()
    if alg == "gpg_6dof" and pts.shape[0] >= 12 and override_quat_xyzw is None:
        # 클린시트 순수 6-DoF 코어: floor_z_m/support_z_m 등 4-DoF 탁상 전제를 일절 전달하지 않음
        sel_gpg: Gpg6DSelection = select_grasps_gpg_6dof(
            pts,
            all_roi_base,
            camera_pos=camera_pos_base,
            depth_visibility=depth_visibility,
            ik_checker=ik_checker,
            config=Gpg6DConfig(),
        )
        if gpg_selection_out is not None:
            gpg_selection_out.append(sel_gpg)
        if sel_gpg.best is None:
            return GraspEstimate(
                grasp_ok=False,
                reason=sel_gpg.nbv_reason or "유효한 순수 6-DoF(gpg_6dof) 파지 후보가 없습니다(NBV 재관측 필요).",
                name=label,
                source=source,
                frame_id="base_link",
                stamp_s=time.time(),
                height_m=round(float(height_m), 4),
                width_m=round(float(width_m), 4),
                score=0.0,
            )
        bg = sel_gpg.best
        center_xy_m = np.array([bg.grasp_center_m[0], bg.grasp_center_m[1]], dtype=np.float64)
        grasp_z_6d_m = float(bg.grasp_center_m[2])
        quat_6d = bg.quat_xyzw
        yaw_deg = yaw_deg_from_quat(quat_6d)
        width_m = float(bg.width_m)
        # gpg_6dof는 7-링크 RG2 STL ↔ scene_cloud 단일 충돌 검사를 이미 통과했으므로
        # 임시 clearance_m 보정 없이 정식 계약 필드(collision_verified, open_width_m)로 전달한다.
        clearance_m = 0.0
        side_obs_m = 0.0
        collision_verified = True
        open_width_6d_m = float(bg.open_width_m)
        score = float(bg.score)
        used_antipodal = True
        used_6dof = True
    elif alg.startswith("local_antipodal_6dof") and pts.shape[0] >= 12 and override_quat_xyzw is None:
        sel_click = override_center_xy_m if override_center_xy_m is not None else click_xy_m
        sel_pin = bool(pin_click_center or (override_center_xy_m is not None))
        if config_6d is not None:
            eff_cfg6d = config_6d
        elif alg.endswith("_world"):
            eff_cfg6d = Grasp6DConfig(sampling_mode="world_z_cone")
        elif alg.endswith("_hybrid"):
            eff_cfg6d = Grasp6DConfig(sampling_mode="hybrid")
        else:
            eff_cfg6d = Grasp6DConfig(sampling_mode="camera_cone")
        sel6d = select_best_grasp_6dof(
            pts,
            support_z_m=support_z_m,
            camera_pos_base=camera_pos_base,
            neighbor_roi_base=all_roi_base,
            click_xy_m=sel_click,
            click_xyz_m=click_xyz_m if override_center_xy_m is None else None,
            pin_click_center=sel_pin,
            open_width_fn=compute_minimal_open_width_m,
            config=eff_cfg6d,
        )
        if selection_6d_out is not None:
            selection_6d_out.append(sel6d)
        if sel6d.best is None:
            return GraspEstimate(
                grasp_ok=False,
                reason=sel6d.nbv_reason or "유효한 6-DoF 파지 후보가 없습니다(NBV 재관측 필요).",
                name=label,
                source=source,
                frame_id="base_link",
                stamp_s=time.time(),
                height_m=round(float(height_m), 4),
                width_m=round(float(width_m), 4),
                score=0.0,
            )
        b6 = sel6d.best
        center_xy_m = np.array([b6.grasp_center_m[0], b6.grasp_center_m[1]], dtype=np.float64)
        grasp_z_6d_m = float(b6.grasp_center_m[2])
        quat_6d = b6.quat_xyzw
        yaw_deg = yaw_deg_from_quat(quat_6d)
        width_m = float(b6.width_m)
        clearance_m = float(b6.clearance_width_m)
        side_obs_m = 0.0
        score = float(b6.score)
        used_antipodal = True
        used_6dof = True
    elif alg == "local_antipodal" and pts.shape[0] >= 12 and override_quat_xyzw is None:
        sel_click = override_center_xy_m if override_center_xy_m is not None else click_xy_m
        sel_pin = bool(pin_click_center or (override_center_xy_m is not None))
        sel = select_best_grasp_local_antipodal(
            pts,
            neighbor_roi_base=all_roi_base,
            floor_z_m=support_z_m,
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
                floor_z_m=support_z_m,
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
                height_m = max(0.002, z_top_m - support_z_m)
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
    elif quat_6d is not None and not manual_used:
        quat = quat_6d
    else:
        quat = build_topdown_grasp_quat(yaw_deg)
    if manual_used and not source.startswith("manual"):
        source = f"manual_drag({source})"

    if not collision_verified and (clearance_m is None or side_obs_m is None or manual_used):
        clearance_m, side_obs_m = compute_corridor_clearance_m(
            all_roi_base,
            pts,
            center_xy_m,
            width_m,
            yaw_deg,
            support_z_m,
            z_top_m=z_top_m,
        )
    elif collision_verified and manual_used:
        collision_verified = False
        open_width_6d_m = 0.0
        clearance_m, side_obs_m = compute_corridor_clearance_m(
            all_roi_base,
            pts,
            center_xy_m,
            width_m,
            yaw_deg,
            support_z_m,
            z_top_m=z_top_m,
        )
    eff_grasp_z_override = (
        override_grasp_z_m
        if override_grasp_z_m is not None
        else (grasp_z_6d_m if (used_6dof and not manual_used) else None)
    )
    # 2단 원통(몸통+꼭지)에서 6-DoF Zg가 Z상면(p92)보다 높게 역전 표시되지 않도록 6-DoF는 p99 상단 높이로 정합
    z_top_display_m = float(np.percentile(pts[:, 2], 99.0)) if used_6dof else z_top_m
    height_display_m = max(0.002, z_top_display_m - support_z_m) if used_6dof else height_m
    return GraspEstimate(
        grasp_ok=True,
        reason="",
        name=label,
        source=source,
        frame_id="base_link",
        stamp_s=time.time(),
        position_m=(round(float(center_xy_m[0]), 5), round(float(center_xy_m[1]), 5), round(float(z_top_display_m), 5)),
        quat_xyzw=quat,
        approach_distance_m=float(approach_distance_m),
        width_m=round(float(width_m), 4),
        height_m=round(float(height_display_m), 4),
        clearance_width_m=clearance_m,
        side_obstacle_m=side_obs_m,
        grasp_z_override_m=None if eff_grasp_z_override is None else round(float(eff_grasp_z_override), 5),
        score=round(float(score), 1),
        collision_verified=bool(collision_verified),
        open_width_m=round(float(open_width_6d_m), 4),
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
    config_6d: Optional[Grasp6DConfig] = None,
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
    if alg == "gpg_6dof":
        src_tag = "rgbd_click_3d_cc_gpg6dof" if depth_edge_jump_m > 0.0 else "rgbd_click_2d_cc_gpg6dof"
    elif alg.startswith("local_antipodal_6dof"):
        src_tag = "rgbd_click_3d_cc_6dof" if depth_edge_jump_m > 0.0 else "rgbd_click_2d_cc_6dof"
    elif alg == "local_antipodal":
        src_tag = "rgbd_click_3d_cc_antipodal" if depth_edge_jump_m > 0.0 else "rgbd_click_2d_cc_antipodal"
    else:
        src_tag = "rgbd_click_3d_cc_pca" if depth_edge_jump_m > 0.0 else "rgbd_click_2d_cc_pca"
    cam_pos_base = tuple(float(x) for x in np.asarray(T_base_cam, dtype=np.float64)[:3, 3])
    sel_holder: List[AntipodalSelection] = []
    sel6d_holder: List[Grasp6DSelection] = []
    gpg_holder: List[Gpg6DSelection] = []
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
        click_xyz_m=(float(p_seed_base[0]), float(p_seed_base[1]), float(p_seed_base[2])),
        pin_click_center=bool(pin_click_center),
        selection_out=sel_holder,
        camera_pos_base=cam_pos_base,
        depth_visibility=(depth_m, intrinsics, T_base_cam) if alg == "gpg_6dof" else None,
        config_6d=config_6d,
        selection_6d_out=sel6d_holder,
        gpg_selection_out=gpg_holder,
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
            "selection_6d": sel6d_holder[0] if sel6d_holder else None,
            "camera_pos_base": cam_pos_base,
            "depth_edge_jump_m": float(depth_edge_jump_m),
            "cc_ms": round(t_cc_ms, 3),
        }
    return est
