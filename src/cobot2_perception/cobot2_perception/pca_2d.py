"""Standalone 2D PCA top-down grasp estimator (REP-103 SI units: m, rad).

Coordinate frame & gripper convention:
  - Input point cloud `pts_base`: (N, 3) float64 in gravity-aligned `base_link` (+Z UP).
  - Canonical RG2 grasp frame (`tool_convention="doosan_z"`):
      +Z = approach direction ([0, 0, -1] for top-down)
      +Y = closing axis (line connecting left and right gripper pads)
      +X = Y x Z
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Pca2DConfig:
    floor_z_m: float = 0.0
    floor_point_margin_m: float = 0.015
    iqr_k: float = 1.5
    min_iqr_m: float = 0.010
    z_surface_percentile: float = 75.0
    d_insert_m: float = 0.040
    finger_floor_clearance_m: float = 0.020
    min_valid_points: int = 30
    max_gripper_open_m: float = 0.095
    width_occlusion_scale: float = 1.00
    use_min_area_rect_center: bool = True
    max_pos_std_m: float = 0.015
    tool_convention: str = "doosan_z"


@dataclass
class Pca2DResult:
    pos_m: np.ndarray
    yaw_rad: float
    width_minor_m: float
    length_major_m: float
    z_surface_m: float
    R_tcp: np.ndarray
    T_tcp: np.ndarray
    num_valid_pts: int
    within_gripper: bool
    std_pos_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    is_stable: bool = True

    @property
    def yaw_deg(self) -> float:
        return float(math.degrees(self.yaw_rad))


def normalize_pi_yaw(yaw_rad: float) -> float:
    """Normalize a symmetric parallel-jaw angle to [-pi/2, pi/2]."""
    return float((float(yaw_rad) + 0.5 * math.pi) % math.pi - 0.5 * math.pi)


def circular_mean_pi_yaw(yaws_rad: Sequence[float]) -> float:
    arr = np.asarray(yaws_rad, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("yaws_rad must not be empty")
    return normalize_pi_yaw(0.5 * math.atan2(float(np.mean(np.sin(2.0 * arr))), float(np.mean(np.cos(2.0 * arr)))))


def filter_floor_and_iqr(pts_base: np.ndarray, cfg: Pca2DConfig) -> np.ndarray:
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < cfg.min_valid_points:
        return pts

    above = pts[pts[:, 2] >= cfg.floor_z_m + cfg.floor_point_margin_m]
    if above.shape[0] >= cfg.min_valid_points:
        pts = above

    if cfg.iqr_k > 0.0 and pts.shape[0] >= cfg.min_valid_points:
        z = pts[:, 2]
        q1, q3 = np.percentile(z, [25.0, 75.0])
        iqr = max(float(q3 - q1), float(cfg.min_iqr_m))
        keep = (z >= float(q1) - cfg.iqr_k * iqr) & (z <= float(q3) + cfg.iqr_k * iqr)
        if int(np.sum(keep)) >= cfg.min_valid_points:
            pts = pts[keep]
    return pts


def compute_world_xy_pca(pts_base: np.ndarray) -> Tuple[float, float, float]:
    xy = np.asarray(pts_base, dtype=np.float64)[:, :2]
    if xy.shape[0] < 2:
        return 0.0, 0.0, 0.0
    centered = xy - np.mean(xy, axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    minor_vec = eigvecs[:, 0]
    major_vec = eigvecs[:, 1]
    yaw_rad = normalize_pi_yaw(math.atan2(float(minor_vec[1]), float(minor_vec[0])))
    proj_minor = centered @ minor_vec
    proj_major = centered @ major_vec
    width_minor = float(np.percentile(proj_minor, 95.0) - np.percentile(proj_minor, 5.0))
    length_major = float(np.percentile(proj_major, 95.0) - np.percentile(proj_major, 5.0))
    return yaw_rad, max(0.0, width_minor), max(0.0, length_major)


def build_topdown_rotation(yaw_rad: float, convention: str = "doosan_z") -> np.ndarray:
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    close_ax = np.array([c, s, 0.0], dtype=np.float64)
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
    raise ValueError(f'Unknown tool_convention="{convention}"')


def _estimate_xy_center(pts_obj: np.ndarray, use_min_area_rect: bool) -> Tuple[float, float]:
    if use_min_area_rect and pts_obj.shape[0] >= 10:
        try:
            import cv2

            xy_mm = (pts_obj[:, :2] * 1000.0).astype(np.float32)
            rect = cv2.minAreaRect(xy_mm)
            return float(rect[0][0]) / 1000.0, float(rect[0][1]) / 1000.0
        except ImportError:
            pass
    return float(np.median(pts_obj[:, 0])), float(np.median(pts_obj[:, 1]))


def estimate_grasp_2d_pca(
    pts_base: np.ndarray,
    cfg: Optional[Pca2DConfig] = None,
) -> Optional[Pca2DResult]:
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
