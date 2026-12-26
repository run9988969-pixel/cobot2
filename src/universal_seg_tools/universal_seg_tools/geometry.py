"""Layer 1: ROS-agnostic 3D geometry utilities for mask + aligned depth back-projection.

Coordinate frame & units:
  - Camera optical frame: +X right, +Y down, +Z forward (SI meters [m]).
  - Input depth maps are 2D float32 arrays in meters (NaN / <=0 treated as invalid).
  - Input masks are 2D bool arrays aligned 1:1 with the depth image.

Design principles:
  - Zero ROS imports (rclpy / sensor_msgs / vision_msgs) so this module can be reused
    and unit-tested directly from pure Python, Isaac Sim tools, or offline scripts.
  - Project-agnostic: no hardcoded robot geometry, gripper offsets, or class names.

Pipeline (mask_depth_to_points_3d):
  1. Optional mask erosion to drop boundary flying pixels (falls back if too small).
  2. Valid depth range gating (finite and min_depth_m <= z <= max_depth_m).
  3. Pinhole back-projection using CameraIntrinsics (fx, fy, cx, cy).
  4. Optional Z-axis IQR outlier removal.
  5. Optional voxel-grid centroid downsampling.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pure Python pinhole camera intrinsics extracted from CameraInfo.k."""

    fx: float  # Horizontal focal length [px] (K[0])
    fy: float  # Vertical focal length [px] (K[4])
    cx: float  # Principal point X [px] (K[2])
    cy: float  # Principal point Y [px] (K[5])
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError(f'Focal lengths must be positive, got fx={self.fx}, fy={self.fy}')


@dataclass(frozen=True)
class DetectionMeta:
    """ROS-agnostic summary of a 2D detection linked to label_map via instance_id."""

    instance_id: int
    label: str
    score: float
    center_xy: Tuple[float, float]
    size_xy: Tuple[float, float]


@dataclass
class Object3D:
    """Reconstructed 3D object in the camera optical frame [m]."""

    instance_id: int
    label: str
    score: float
    points_xyz: np.ndarray  # (M, 3) float32
    center_xyz: np.ndarray  # (3,) float32 median center (robust to edge outliers)
    size_xyz: np.ndarray    # (3,) float32 axis-aligned extent (percentile-based)


def erode_mask(
    mask: np.ndarray,
    erode_px: int = 3,
    min_pixels: int = 30,
) -> np.ndarray:
    """Shrink a binary mask inward to remove mixed foreground/background depth pixels.

    Falls back to the original mask if erosion leaves fewer than min_pixels so small
    or thin objects are not erased completely.
    """
    mask_bool = np.asarray(mask, dtype=bool)
    radius = int(erode_px)
    if radius <= 0 or not np.any(mask_bool):
        return mask_bool

    ksize = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    eroded = cv2.erode(mask_bool.astype(np.uint8), kernel, iterations=1) > 0
    if int(eroded.sum()) < max(0, int(min_pixels)):
        return mask_bool
    return eroded


def iqr_filter_points(
    points_xyz: np.ndarray,
    iqr_k: float = 1.5,
    min_points: int = 20,
    min_iqr_m: float = 0.01,
) -> np.ndarray:
    """Remove Z-axis depth outliers outside [Q1 - k*IQR, Q3 + k*IQR].

    Floors IQR at min_iqr_m so flat/quantized surfaces (where Q1 == Q3) still reject
    distant flying-pixel spikes without discarding valid millimeter-level jitter.
    Keeps the unfiltered input if removing outliers would leave fewer than min_points.
    """
    pts = np.asarray(points_xyz, dtype=np.float32)
    if pts.shape[0] < max(4, int(min_points)) or iqr_k <= 0.0:
        return pts

    z = pts[:, 2]
    q1, q3 = np.percentile(z, [25.0, 75.0])
    # Floor IQR to handle flat/quantized planes where Q1 == Q3.
    iqr = max(float(q3 - q1), float(min_iqr_m))

    lo = float(q1) - float(iqr_k) * iqr
    hi = float(q3) + float(iqr_k) * iqr
    keep = (z >= lo) & (z <= hi)
    if int(keep.sum()) < max(1, int(min_points)):
        return pts
    return pts[keep]


def voxel_downsample(points_xyz: np.ndarray, voxel_size_m: float = 0.01) -> np.ndarray:
    """Downsample a (N, 3) point cloud by averaging points that fall in the same voxel."""
    pts = np.asarray(points_xyz, dtype=np.float32)
    v = float(voxel_size_m)
    if pts.shape[0] == 0 or v <= 0.0:
        return pts.reshape((-1, 3))

    coords = np.floor(pts / v).astype(np.int64)
    _, inverse, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    # Accumulate per-voxel sums to compute smooth centroids for downstream PCA / surface fitting.
    sums = np.zeros((counts.shape[0], 3), dtype=np.float64)
    np.add.at(sums, inverse, pts)
    centroids = sums / counts[:, None]
    return centroids.astype(np.float32)


def mask_depth_to_points_3d(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    erode_px: int = 3,
    min_depth_m: float = 0.1,
    max_depth_m: float = 5.0,
    iqr_k: float = 1.5,
    voxel_size_m: float = 0.01,
    min_points: int = 20,
) -> np.ndarray:
    """Back-project a 2D boolean mask and aligned depth map [m] into (M, 3) optical-frame points."""
    mask_bool = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth_m, dtype=np.float32)
    if mask_bool.ndim != 2 or depth.ndim != 2:
        raise ValueError(f'Expected 2D mask and depth arrays, got {mask_bool.shape} and {depth.shape}')
    if mask_bool.shape != depth.shape:
        raise ValueError(
            f'Aligned mask/depth shape mismatch: mask={mask_bool.shape}, depth={depth.shape}'
        )

    clean_mask = erode_mask(mask_bool, erode_px=erode_px, min_pixels=min_points)
    valid = (
        clean_mask
        & np.isfinite(depth)
        & (depth >= float(min_depth_m))
        & (depth <= float(max_depth_m))
    )
    vs, us = np.nonzero(valid)
    if vs.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    z = depth[vs, us]
    x = (us.astype(np.float32) - np.float32(intrinsics.cx)) * z / np.float32(intrinsics.fx)
    y = (vs.astype(np.float32) - np.float32(intrinsics.cy)) * z / np.float32(intrinsics.fy)
    pts = np.column_stack((x, y, z)).astype(np.float32)

    pts = iqr_filter_points(pts, iqr_k=iqr_k, min_points=min_points)
    if voxel_size_m > 0.0:
        pts = voxel_downsample(pts, voxel_size_m=voxel_size_m)
    return pts


def build_object_3d(
    instance_id: int,
    label: str,
    score: float,
    points_xyz: np.ndarray,
    extent_percentiles: Tuple[float, float] = (5.0, 95.0),
) -> Optional[Object3D]:
    """Summarize a reconstructed (M, 3) point cloud into an Object3D using robust statistics."""
    pts = np.asarray(points_xyz, dtype=np.float32).reshape((-1, 3))
    if pts.shape[0] == 0:
        return None

    center = np.median(pts, axis=0).astype(np.float32)
    p_lo, p_hi = np.percentile(pts, [extent_percentiles[0], extent_percentiles[1]], axis=0)
    size = np.maximum(0.0, p_hi - p_lo).astype(np.float32)
    return Object3D(
        instance_id=int(instance_id),
        label=str(label) if label else 'object',
        score=float(score),
        points_xyz=pts,
        center_xyz=center,
        size_xyz=size,
    )


def select_target_id(
    detections: Sequence[DetectionMeta],
    label_map: np.ndarray,
    mode: str = 'highest_score',
    target_class: str = '',
    point_uv: Optional[Tuple[float, float]] = None,
) -> Optional[int]:
    """Choose a single target instance_id from detections/label_map.

    Supported modes:
      - 'highest_score': highest confidence detection overall.
      - 'class_name':    highest confidence detection matching target_class (case-insensitive).
      - 'center':        detection whose 2D bbox center is closest to the image center.
      - 'point_uv':      instance_id directly under pixel (u, v) in label_map (for gaze/click).
    """
    active_mode = (mode or 'highest_score').strip().lower()
    h, w = int(label_map.shape[0]), int(label_map.shape[1])

    if active_mode == 'point_uv':
        if point_uv is None:
            return None
        u = int(round(float(point_uv[0])))
        v = int(round(float(point_uv[1])))
        if u < 0 or u >= w or v < 0 or v >= h:
            return None
        val = int(label_map[v, u])
        return val if val > 0 else None

    if not detections:
        return None

    if active_mode == 'highest_score':
        best = max(detections, key=lambda d: d.score)
        return best.instance_id if best.instance_id > 0 else None

    if active_mode == 'class_name':
        wanted = target_class.strip().lower()
        if not wanted:
            return None
        matches = [d for d in detections if d.label.strip().lower() == wanted]
        if not matches:
            return None
        best = max(matches, key=lambda d: d.score)
        return best.instance_id if best.instance_id > 0 else None

    if active_mode == 'center':
        cx, cy = w * 0.5, h * 0.5
        best = min(
            detections,
            key=lambda d: (d.center_xy[0] - cx) ** 2 + (d.center_xy[1] - cy) ** 2,
        )
        return best.instance_id if best.instance_id > 0 else None

    raise ValueError(
        f'Unsupported target_select_mode="{mode}". '
        'Expected one of: highest_score, class_name, center, point_uv.'
    )
