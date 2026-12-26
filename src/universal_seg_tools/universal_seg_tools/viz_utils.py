"""Layer 1: Reusable visualization and report helpers for 2D masks, depth, and 3D clouds.

Design principles:
  - Zero ROS imports: usable from unit tests, offline analysis scripts, and other repos.
  - matplotlib is imported lazily with the non-interactive 'Agg' backend so PNG reports
    can be generated headlessly without breaking environments that lack matplotlib.
"""

import os
from typing import Optional

import cv2
import numpy as np

from universal_seg_tools.geometry import build_object_3d


def render_depth_colormap(
    depth_m: np.ndarray,
    min_depth_m: float = 0.2,
    max_depth_m: float = 4.0,
) -> np.ndarray:
    """Render a float32 depth map [m] as a BGR TURBO preview (near=warm, far=cool, invalid=black)."""
    depth = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.0)
    span = max(1e-3, float(max_depth_m) - float(min_depth_m))
    norm = np.zeros(depth.shape, dtype=np.uint8)
    clipped = np.clip((float(max_depth_m) - depth[valid]) / span, 0.0, 1.0)
    norm[valid] = np.round(clipped * 255.0).astype(np.uint8)

    colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def draw_mask_comparison(
    image_bgr: np.ndarray,
    raw_mask: np.ndarray,
    eroded_mask: np.ndarray,
    alpha: float = 0.25,
) -> np.ndarray:
    """Overlay raw mask contour (orange) and eroded mask contour (green) onto image_bgr."""
    canvas = image_bgr.copy()
    raw_bool = np.asarray(raw_mask, dtype=bool)
    ero_bool = np.asarray(eroded_mask, dtype=bool)

    tint = canvas.copy()
    tint[ero_bool] = (60, 210, 60)
    cv2.addWeighted(tint, float(alpha), canvas, 1.0 - float(alpha), 0.0, dst=canvas)

    raw_cnts, _ = cv2.findContours(raw_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ero_cnts, _ = cv2.findContours(ero_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, raw_cnts, -1, (0, 140, 255), 2)
    cv2.drawContours(canvas, ero_cnts, -1, (0, 230, 0), 2)

    cv2.putText(canvas, 'orange: raw mask', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, 'green: eroded mask', (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 0), 2, cv2.LINE_AA)
    return canvas


def _subsample_for_plot(points_xyz: np.ndarray, max_points: int = 4000, seed: int = 0) -> np.ndarray:
    pts = np.asarray(points_xyz, dtype=np.float32).reshape((-1, 3))
    if pts.shape[0] <= max_points:
        return pts
    rng = np.random.default_rng(seed)
    idx = rng.choice(pts.shape[0], size=max_points, replace=False)
    return pts[idx]


def save_backprojection_report(
    out_path: str,
    image_bgr: np.ndarray,
    raw_mask: np.ndarray,
    eroded_mask: np.ndarray,
    depth_m: np.ndarray,
    raw_pts: np.ndarray,
    clean_pts: np.ndarray,
    voxel_pts: Optional[np.ndarray] = None,
    title: str = 'Mask + Depth Back-projection Report',
    min_depth_m: float = 0.2,
    max_depth_m: float = 3.5,
    max_plot_points: int = 4000,
) -> str:
    """Save a 2x2 diagnostic PNG comparing mask erosion, depth, raw 3D, and filtered 3D clouds."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    resolved = os.path.expanduser(out_path)
    parent = os.path.dirname(resolved)
    if parent:
        os.makedirs(parent, exist_ok=True)

    mask_vis = cv2.cvtColor(draw_mask_comparison(image_bgr, raw_mask, eroded_mask), cv2.COLOR_BGR2RGB)
    depth_vis = cv2.cvtColor(
        render_depth_colormap(depth_m, min_depth_m=min_depth_m, max_depth_m=max_depth_m),
        cv2.COLOR_BGR2RGB,
    )

    final_pts = clean_pts if voxel_pts is None else voxel_pts
    raw_plot = _subsample_for_plot(raw_pts, max_points=max_plot_points, seed=1)
    fin_plot = _subsample_for_plot(final_pts, max_points=max_plot_points, seed=2)

    obj = build_object_3d(1, 'target', 1.0, final_pts)
    if obj is not None:
        stats_line = (
            f'center=({obj.center_xyz[0]:.3f}, {obj.center_xyz[1]:.3f}, {obj.center_xyz[2]:.3f}) m  |  '
            f'size=({obj.size_xyz[0]:.3f}, {obj.size_xyz[1]:.3f}, {obj.size_xyz[2]:.3f}) m'
        )
    else:
        stats_line = 'no valid points'

    fig = plt.figure(figsize=(12, 9), dpi=120)
    fig.suptitle(f'{title}\n{stats_line}', fontsize=12, fontweight='bold')

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(mask_vis)
    ax1.set_title(f'RGB + Mask Erosion (raw={int(raw_mask.sum())}px -> eroded={int(eroded_mask.sum())}px)')
    ax1.axis('off')

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(depth_vis)
    ax2.set_title(f'Depth Colormap [{min_depth_m:.1f}, {max_depth_m:.1f}] m (black=invalid)')
    ax2.axis('off')

    ax3 = fig.add_subplot(2, 2, 3, projection='3d')
    if raw_plot.shape[0] > 0:
        ax3.scatter(raw_plot[:, 0], raw_plot[:, 2], -raw_plot[:, 1], c=raw_plot[:, 2], cmap='turbo', s=2, alpha=0.7)
    ax3.set_title(f'Raw Back-projection ({raw_pts.shape[0]} pts)')
    ax3.set_xlabel('X [m]')
    ax3.set_ylabel('Z [m] (depth)')
    ax3.set_zlabel('-Y [m] (up)')
    ax3.view_init(elev=22, azim=-55)

    ax4 = fig.add_subplot(2, 2, 4, projection='3d')
    if fin_plot.shape[0] > 0:
        ax4.scatter(fin_plot[:, 0], fin_plot[:, 2], -fin_plot[:, 1], c=fin_plot[:, 2], cmap='viridis', s=4, alpha=0.85)
    if obj is not None:
        ax4.scatter(
            [obj.center_xyz[0]], [obj.center_xyz[2]], [-obj.center_xyz[1]],
            c='red', s=60, marker='x', linewidths=2, label='median center',
        )
        ax4.legend(loc='upper right', fontsize=8)
    ratio = (100.0 * final_pts.shape[0] / raw_pts.shape[0]) if raw_pts.shape[0] > 0 else 0.0
    label_stage = 'IQR + Voxel' if voxel_pts is not None else 'IQR Filtered'
    ax4.set_title(f'{label_stage} ({final_pts.shape[0]} pts, {ratio:.1f}% kept)')
    ax4.set_xlabel('X [m]')
    ax4.set_ylabel('Z [m] (depth)')
    ax4.set_zlabel('-Y [m] (up)')
    ax4.view_init(elev=22, azim=-55)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(resolved, bbox_inches='tight')
    plt.close(fig)
    return resolved
