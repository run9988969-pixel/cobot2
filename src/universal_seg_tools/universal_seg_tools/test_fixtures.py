"""Layer 1: Reusable synthetic RGB-D fixtures for unit tests, benchmarks, and docs.

Design principles:
  - Zero ROS imports: works from pytest, standalone scripts, or other workspaces.
  - Deterministic (seeded RNG) so before/after filter comparisons are reproducible.
  - Includes realistic failure modes (boundary flying pixels, NaN/0 holes, spike outliers)
    so 3D back-projection and grasp planners can be validated against known ground truth.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from universal_seg_tools.geometry import CameraIntrinsics, DetectionMeta


@dataclass
class SyntheticRGBDScene:
    """Self-contained synthetic RGB-D test scene with ground-truth object geometry."""

    image_bgr: np.ndarray        # (H, W, 3) uint8
    mask: np.ndarray             # (H, W) bool (foreground object, includes boundary pixels)
    depth_m: np.ndarray          # (H, W) float32 [m] (NaN encodes missing depth)
    intrinsics: CameraIntrinsics
    gt_depth_m: float            # Expected foreground plane depth [m]
    gt_width_m: float            # Expected object width along X [m]
    gt_height_m: float           # Expected object height along Y [m]


def make_synthetic_rgbd_box(
    width: int = 640,
    height: int = 480,
    fx: float = 550.0,
    fy: float = 550.0,
    object_depth_m: float = 1.0,
    background_depth_m: float = 2.4,
    box_px: Tuple[int, int, int, int] = (220, 160, 420, 320),
    noise_std_m: float = 0.004,
    spike_count: int = 40,
    hole_count: int = 60,
    seed: int = 42,
) -> SyntheticRGBDScene:
    """Create a deterministic synthetic RGB-D scene of a flat fronto-parallel box.

    Injects:
      - Background wall behind the object
      - 2-px boundary flying pixels mixing object/background depth
      - Gaussian surface jitter (noise_std_m)
      - Random missing-depth holes (NaN) and far spike outliers
    """
    rng = np.random.default_rng(seed)
    x1, y1, x2, y2 = box_px
    intr = CameraIntrinsics(fx=fx, fy=fy, cx=width * 0.5, cy=height * 0.5, width=width, height=height)

    image_bgr = np.full((height, width, 3), (70, 74, 80), dtype=np.uint8)
    # Soft background texture so the visual report looks readable.
    image_bgr[::40, :, :] = (82, 86, 92)
    image_bgr[:, ::40, :] = (82, 86, 92)
    image_bgr[y1:y2, x1:x2] = (75, 165, 225)

    depth_m = np.full((height, width), float(background_depth_m), dtype=np.float32)
    depth_m[y1:y2, x1:x2] = float(object_depth_m)

    mask = np.zeros((height, width), dtype=bool)
    mask[y1:y2, x1:x2] = True

    # Add realistic Gaussian sensor jitter on the object surface.
    if noise_std_m > 0.0:
        jitter = rng.normal(0.0, float(noise_std_m), size=(y2 - y1, x2 - x1)).astype(np.float32)
        depth_m[y1:y2, x1:x2] += jitter

    # Simulate boundary flying pixels (mixed foreground/background depth along mask rim).
    rim = np.zeros_like(mask)
    rim[y1 : y1 + 2, x1:x2] = True
    rim[y2 - 2 : y2, x1:x2] = True
    rim[y1:y2, x1 : x1 + 2] = True
    rim[y1:y2, x2 - 2 : x2] = True
    rim_ys, rim_xs = np.nonzero(rim)
    depth_m[rim_ys, rim_xs] = rng.uniform(
        object_depth_m + 0.35, background_depth_m, size=rim_ys.size
    ).astype(np.float32)

    # Inject interior holes (NaN) and far depth spikes for filter verification.
    in_ys, in_xs = np.nonzero(mask & (~rim))
    total_in = in_ys.size
    if hole_count > 0 and total_in > 0:
        idx = rng.choice(total_in, size=min(int(hole_count), total_in), replace=False)
        depth_m[in_ys[idx], in_xs[idx]] = np.nan
    if spike_count > 0 and total_in > 0:
        idx = rng.choice(total_in, size=min(int(spike_count), total_in), replace=False)
        depth_m[in_ys[idx], in_xs[idx]] = rng.uniform(1.8, 3.2, size=idx.size).astype(np.float32)

    gt_width_m = float((x2 - x1) * object_depth_m / fx)
    gt_height_m = float((y2 - y1) * object_depth_m / fy)
    return SyntheticRGBDScene(
        image_bgr=image_bgr,
        mask=mask,
        depth_m=depth_m,
        intrinsics=intr,
        gt_depth_m=float(object_depth_m),
        gt_width_m=gt_width_m,
        gt_height_m=gt_height_m,
    )


def make_synthetic_label_map_and_dets(
    height: int = 100,
    width: int = 100,
):
    """Return a deterministic multi-object (label_map, detections) pair for selector tests."""
    label_map = np.zeros((height, width), dtype=np.uint16)
    label_map[5:25, 5:25] = 1
    label_map[35:65, 35:65] = 2
    label_map[70:92, 70:92] = 3
    dets = [
        DetectionMeta(instance_id=1, label='box', score=0.95, center_xy=(15.0, 15.0), size_xy=(20.0, 20.0)),
        DetectionMeta(instance_id=2, label='cup', score=0.70, center_xy=(50.0, 50.0), size_xy=(30.0, 30.0)),
        DetectionMeta(instance_id=3, label='cup', score=0.85, center_xy=(81.0, 81.0), size_xy=(22.0, 22.0)),
    ]
    return label_map, dets
