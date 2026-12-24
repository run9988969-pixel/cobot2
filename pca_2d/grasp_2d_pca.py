"""Standalone 2D PCA top-down grasp estimator extracted from echo_trash.

Source references in echo_trash:
  - vision_pick/grasp_pose_estimator.py (compute_world_xy_pca, circular_mean_pi_yaw,
    build_topdown_2fgp20_rotation, estimate_grasp_single_frame, fuse_multiframe_estimates)
  - nodes/arm_ros_interface.py (estimate_grasp_pose_from_cloud)
  - vision_pick/config.py (EstimatorConfig defaults)

Coordinate frame & units:
  - Input point cloud `pts_base`: (N, 3) float64 in a gravity-aligned robot/world frame
    where +Z points UP (e.g. M0609 base_link).
  - Lengths are SI meters [m], angles are radians [rad] (deg fields explicitly end with `_deg`).

Gripper axis convention (`tool_convention`):
  - "doosan_z": +Z_tcp = approach (world [0, 0, -1]), +Y_tcp = closing axis (default for RG2/M0609).
  - "2fgp20_x": +X_tcp = approach (world [0, 0, -1]), +Y_tcp = closing axis (echo_trash 2FGP20 Housing).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Pca2DConfig:
    """Algorithm tuning parameters (SI units: m, rad).

    Defaults reflect general tabletop RG2 usage; see README.md for echo_trash 2FGP20 values.
    """

    floor_z_m: float = 0.0                 # Table/floor height in base frame [m]
    floor_point_margin_m: float = 0.015    # Cut points within this height above floor [m]
    iqr_k: float = 1.5                     # Z-axis IQR outlier multiplier
    min_iqr_m: float = 0.010               # Floor for IQR so flat planes still reject spikes [m]
    z_surface_percentile: float = 75.0     # Upper surface height percentile [%]
    d_insert_m: float = 0.040              # Descent depth below estimated top surface [m]
    finger_floor_clearance_m: float = 0.020  # Minimum TCP height above floor [m]
    min_valid_points: int = 30             # Minimum points required to estimate a pose
    max_gripper_open_m: float = 0.095      # RG2 safe max opening (echo_trash 2FGP20: 0.330 m)
    width_occlusion_scale: float = 1.00    # Single-view occlusion scale (echo_trash: 1.12)
    use_min_area_rect_center: bool = True  # Use cv2.minAreaRect center if cv2 is available
    max_pos_std_m: float = 0.015           # Multi-frame stability gate per axis [m]
    tool_convention: str = "doosan_z"      # "doosan_z" or "2fgp20_x"


@dataclass
class Pca2DResult:
    """Output of single-frame or multi-frame 2D PCA grasp estimation."""

    pos_m: np.ndarray               # (3,) float64 [x, y, z] grasp TCP target in base frame [m]
    yaw_rad: float                  # Minor-axis (closing direction) angle in [-pi/2, pi/2] [rad]
    width_minor_m: float            # Estimated closing width along minor axis [m]
    length_major_m: float           # Estimated length along major axis [m]
    z_surface_m: float              # Estimated top surface height [m]
    R_tcp: np.ndarray               # (3, 3) float64 top-down rotation matrix
    T_tcp: np.ndarray               # (4, 4) float64 homogeneous pose matrix
    num_valid_pts: int              # Number of points used after filtering
    within_gripper: bool            # True if width_minor_m <= max_gripper_open_m
    std_pos_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    is_stable: bool = True          # Multi-frame position std <= max_pos_std_m

    @property
    def yaw_deg(self) -> float:
        return float(math.degrees(self.yaw_rad))


def normalize_pi_yaw(yaw_rad: float) -> float:
    """Normalize a symmetric parallel-jaw angle to [-pi/2, pi/2]."""
    return float((float(yaw_rad) + 0.5 * math.pi) % math.pi - 0.5 * math.pi)


def circular_mean_pi_yaw(yaws_rad: Sequence[float]) -> float:
    """Compute pi-periodic circular mean: 0.5 * atan2(mean(sin(2y)), mean(cos(2y))).

    Doubling the angle maps +90 deg and -90 deg (identical grasps for a symmetric
    two-finger gripper) onto the same point on the unit circle so averaging never wraps badly.
    """
    arr = np.asarray(yaws_rad, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("yaws_rad must not be empty")
    s = float(np.mean(np.sin(2.0 * arr)))
    c = float(np.mean(np.cos(2.0 * arr)))
    return normalize_pi_yaw(0.5 * math.atan2(s, c))


def filter_floor_and_iqr(pts_base: np.ndarray, cfg: Pca2DConfig) -> np.ndarray:
    """Remove near-floor noise and Z-axis IQR outliers from a (N, 3) point cloud."""
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if pts.shape[0] < cfg.min_valid_points:
        return pts

    # 1) Floor cut (falls back to original if too few points remain)
    z_floor_cut = cfg.floor_z_m + cfg.floor_point_margin_m
    above = pts[pts[:, 2] >= z_floor_cut]
    if above.shape[0] >= cfg.min_valid_points:
        pts = above

    # 2) Z-axis IQR outlier filter with min_iqr_m floor for flat/quantized surfaces
    if cfg.iqr_k > 0.0 and pts.shape[0] >= cfg.min_valid_points:
        z = pts[:, 2]
        q1, q3 = np.percentile(z, [25.0, 75.0])
        iqr = max(float(q3 - q1), float(cfg.min_iqr_m))
        keep = (z >= float(q1) - cfg.iqr_k * iqr) & (z <= float(q3) + cfg.iqr_k * iqr)
        if int(np.sum(keep)) >= cfg.min_valid_points:
            pts = pts[keep]

    return pts


def compute_world_xy_pca(pts_base: np.ndarray) -> Tuple[float, float, float]:
    """Project points onto the XY plane and run 2D PCA via covariance eigh.

    Returns:
        (yaw_rad, width_minor_m, length_major_m)
        - yaw_rad: direction of the minor eigenvector (shortest span = gripper closing axis),
          normalized to [-pi/2, pi/2].
        - width_minor_m: 5th-95th percentile span along the minor axis [m].
        - length_major_m: 5th-95th percentile span along the major axis [m].
    """
    xy = np.asarray(pts_base, dtype=np.float64)[:, :2]
    if xy.shape[0] < 2:
        raise ValueError(f"Need at least 2 points for 2D PCA, got {xy.shape[0]}")

    center = np.mean(xy, axis=0)
    centered = xy - center
    cov = np.cov(centered.T)
    # eigh returns eigenvalues in ascending order: index 0 = minor axis, index 1 = major axis.
    _, eigvecs = np.linalg.eigh(cov)
    v_minor = eigvecs[:, 0]
    v_major = eigvecs[:, 1]

    yaw_rad = normalize_pi_yaw(math.atan2(float(v_minor[1]), float(v_minor[0])))

    proj_minor = centered @ v_minor
    proj_major = centered @ v_major
    width_minor = float(np.percentile(proj_minor, 95.0) - np.percentile(proj_minor, 5.0))
    length_major = float(np.percentile(proj_major, 95.0) - np.percentile(proj_major, 5.0))
    return yaw_rad, width_minor, length_major


def build_topdown_rotation(yaw_rad: float, convention: str = "doosan_z") -> np.ndarray:
    """Build a right-handed 3x3 top-down grasp rotation matrix.

    Conventions:
      - "doosan_z": +Z_tcp = [0, 0, -1] (down), +Y_tcp = closing axis, +X_tcp = Y x Z.
      - "2fgp20_x": +X_tcp = [0, 0, -1] (down), +Y_tcp = closing axis, +Z_tcp = X x Y.
    """
    close_ax = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=np.float64)
    close_ax /= max(float(np.linalg.norm(close_ax)), 1e-12)
    down_ax = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    if convention == "doosan_z":
        z_ax = down_ax
        y_ax = close_ax
        x_ax = np.cross(y_ax, z_ax)
        return np.column_stack([x_ax, y_ax, z_ax])
    if convention == "2fgp20_x":
        x_ax = down_ax
        y_ax = close_ax
        z_ax = np.cross(x_ax, y_ax)
        return np.column_stack([x_ax, y_ax, z_ax])

    raise ValueError(f'Unknown tool_convention="{convention}" (use "doosan_z" or "2fgp20_x")')


def _estimate_xy_center(pts_obj: np.ndarray, use_min_area_rect: bool) -> Tuple[float, float]:
    """Compute XY center using minAreaRect (reduces side-view bias) or median fallback."""
    if use_min_area_rect and pts_obj.shape[0] >= 10:
        try:
            import cv2

            xy_mm = (pts_obj[:, :2] * 1000.0).astype(np.float32)  # mm scale improves float32 stability
            rect = cv2.minAreaRect(xy_mm)
            return float(rect[0][0]) / 1000.0, float(rect[0][1]) / 1000.0
        except ImportError:
            pass
    return float(np.median(pts_obj[:, 0])), float(np.median(pts_obj[:, 1]))


def estimate_grasp_2d_pca(
    pts_base: np.ndarray,
    cfg: Optional[Pca2DConfig] = None,
) -> Optional[Pca2DResult]:
    """Run single-frame 2D PCA grasp estimation on a base-frame (N, 3) point cloud."""
    c = cfg or Pca2DConfig()
    pts_obj = filter_floor_and_iqr(pts_base, c)
    if pts_obj.shape[0] < c.min_valid_points:
        return None

    cx, cy = _estimate_xy_center(pts_obj, c.use_min_area_rect_center)
    z_surface = float(np.percentile(pts_obj[:, 2], c.z_surface_percentile))
    z_grasp = max(z_surface - c.d_insert_m, c.floor_z_m + c.finger_floor_clearance_m)
    pos = np.array([cx, cy, z_grasp], dtype=np.float64)

    yaw_rad, width_minor, length_major = compute_world_xy_pca(pts_obj)
    width_scaled = float(width_minor * c.width_occlusion_scale)
    R_tcp = build_topdown_rotation(yaw_rad, convention=c.tool_convention)

    T_tcp = np.eye(4, dtype=np.float64)
    T_tcp[:3, :3] = R_tcp
    T_tcp[:3, 3] = pos

    return Pca2DResult(
        pos_m=pos,
        yaw_rad=yaw_rad,
        width_minor_m=width_scaled,
        length_major_m=length_major,
        z_surface_m=z_surface,
        R_tcp=R_tcp,
        T_tcp=T_tcp,
        num_valid_pts=int(pts_obj.shape[0]),
        within_gripper=bool(width_scaled <= c.max_gripper_open_m),
    )


def fuse_multiframe_pca(
    results: Sequence[Pca2DResult],
    cfg: Optional[Pca2DConfig] = None,
) -> Optional[Pca2DResult]:
    """Fuse N static observations via axis-wise median position and pi-periodic circular mean yaw."""
    if not results:
        return None
    c = cfg or Pca2DConfig()

    positions = np.stack([r.pos_m for r in results], axis=0)
    pos_med = np.median(positions, axis=0)
    pos_std = np.std(positions, axis=0)
    is_stable = bool(np.max(pos_std) <= c.max_pos_std_m)

    yaw_final = circular_mean_pi_yaw([r.yaw_rad for r in results])
    R_tcp = build_topdown_rotation(yaw_final, convention=c.tool_convention)

    T_tcp = np.eye(4, dtype=np.float64)
    T_tcp[:3, :3] = R_tcp
    T_tcp[:3, 3] = pos_med

    width_med = float(np.median([r.width_minor_m for r in results]))
    return Pca2DResult(
        pos_m=pos_med,
        yaw_rad=yaw_final,
        width_minor_m=width_med,
        length_major_m=float(np.median([r.length_major_m for r in results])),
        z_surface_m=float(np.median([r.z_surface_m for r in results])),
        R_tcp=R_tcp,
        T_tcp=T_tcp,
        num_valid_pts=int(np.median([r.num_valid_pts for r in results])),
        within_gripper=bool(width_med <= c.max_gripper_open_m),
        std_pos_m=pos_std,
        is_stable=is_stable,
    )


def _self_test() -> None:
    """Quick deterministic verification on a rotated synthetic rectangle + outlier spikes."""
    rng = np.random.default_rng(7)
    # Long axis = 30 deg (0.20 m), so expected closing (minor) axis = -60 deg (0.06 m).
    true_long_deg = 30.0
    true_close_deg = -60.0
    true_center = np.array([0.40, -0.10, 0.16])

    n = 400
    u = rng.uniform(-0.10, 0.10, size=n)   # major axis span = 0.20 m
    v = rng.uniform(-0.03, 0.03, size=n)   # minor axis span = 0.06 m
    z = rng.normal(0.20, 0.004, size=n)
    theta = math.radians(true_long_deg)
    x = true_center[0] + u * math.cos(theta) - v * math.sin(theta)
    y = true_center[1] + u * math.sin(theta) + v * math.cos(theta)
    pts = np.column_stack([x, y, z])

    # Inject floor noise and high Z outlier spikes.
    floor_pts = np.column_stack([rng.uniform(0.3, 0.5, 40), rng.uniform(-0.2, 0.0, 40), np.full(40, 0.005)])
    spike_pts = np.column_stack([rng.uniform(0.3, 0.5, 20), rng.uniform(-0.2, 0.0, 20), np.full(20, 0.80)])
    noisy_pts = np.vstack([pts, floor_pts, spike_pts])

    cfg = Pca2DConfig(floor_z_m=0.0, d_insert_m=0.04, max_gripper_open_m=0.095, tool_convention="doosan_z")
    res = estimate_grasp_2d_pca(noisy_pts, cfg)
    assert res is not None, "Single-frame estimation returned None"
    assert abs(res.pos_m[0] - true_center[0]) < 0.01
    assert abs(res.pos_m[1] - true_center[1]) < 0.01
    assert abs(res.pos_m[2] - true_center[2]) < 0.01
    assert abs(res.yaw_deg - true_close_deg) < 5.0, f"got {res.yaw_deg:.1f} deg"
    assert abs(res.width_minor_m - 0.06) < 0.01
    assert res.within_gripper is True
    assert abs(np.linalg.det(res.R_tcp) - 1.0) < 1e-6

    # Verify pi-periodic wrap-around fusion (+89 deg and -89 deg -> ~90/-90 deg, NOT 0 deg!).
    wrapped_yaw = math.degrees(circular_mean_pi_yaw([math.radians(89.0), math.radians(-89.0)]))
    assert abs(abs(wrapped_yaw) - 90.0) < 1e-6, f"wrap failed: {wrapped_yaw}"

    fused = fuse_multiframe_pca([res, res, res], cfg)
    assert fused is not None and fused.is_stable

    print(
        f"SELF-TEST OK | center=({res.pos_m[0]:.3f}, {res.pos_m[1]:.3f}, {res.pos_m[2]:.3f}) m "
        f"| closing_yaw={res.yaw_deg:.1f} deg (exp {true_close_deg:.1f}) "
        f"| width={res.width_minor_m*1000:.1f} mm | length={res.length_major_m*1000:.1f} mm "
        f"| pts={res.num_valid_pts} | det(R)={np.linalg.det(res.R_tcp):.3f}"
    )


if __name__ == "__main__":
    _self_test()
