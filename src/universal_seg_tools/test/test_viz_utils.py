"""Unit tests for reusable test_fixtures and viz_utils helpers."""

import os

import cv2
import numpy as np
import pytest

from universal_seg_tools.geometry import (
    erode_mask,
    mask_depth_to_points_3d,
    select_target_id,
)
from universal_seg_tools.test_fixtures import (
    make_synthetic_label_map_and_dets,
    make_synthetic_rgbd_box,
)
from universal_seg_tools.viz_utils import (
    draw_mask_comparison,
    render_depth_colormap,
    save_backprojection_report,
)


def test_synthetic_rgbd_box_geometry_and_filters():
    scene = make_synthetic_rgbd_box()
    pts_clean = mask_depth_to_points_3d(
        scene.mask,
        scene.depth_m,
        scene.intrinsics,
        erode_px=3,
        min_depth_m=0.1,
        max_depth_m=5.0,
        iqr_k=1.5,
        voxel_size_m=0.01,
    )
    assert pts_clean.shape[0] > 50
    np.testing.assert_allclose(np.median(pts_clean[:, 2]), scene.gt_depth_m, atol=0.01)

    label_map, dets = make_synthetic_label_map_and_dets()
    assert select_target_id(dets, label_map, mode='point_uv', point_uv=(50, 50)) == 2


def test_depth_colormap_and_mask_comparison():
    scene = make_synthetic_rgbd_box()
    cmap = render_depth_colormap(scene.depth_m, min_depth_m=0.5, max_depth_m=3.0)
    assert cmap.shape == scene.image_bgr.shape
    assert cmap.dtype == np.uint8
    # NaN holes should render black (0, 0, 0).
    nan_mask = ~np.isfinite(scene.depth_m)
    assert np.any(nan_mask)
    assert np.all(cmap[nan_mask] == 0)

    eroded = erode_mask(scene.mask, erode_px=3)
    vis = draw_mask_comparison(scene.image_bgr, scene.mask, eroded)
    assert vis.shape == scene.image_bgr.shape
    assert not np.array_equal(vis, scene.image_bgr)


def test_save_backprojection_report(tmp_path):
    pytest.importorskip('matplotlib')
    scene = make_synthetic_rgbd_box()
    eroded = erode_mask(scene.mask, erode_px=3)
    raw_pts = mask_depth_to_points_3d(
        scene.mask, scene.depth_m, scene.intrinsics, erode_px=0, iqr_k=0.0, voxel_size_m=0.0
    )
    iqr_pts = mask_depth_to_points_3d(
        scene.mask, scene.depth_m, scene.intrinsics, erode_px=3, iqr_k=1.5, voxel_size_m=0.0
    )
    voxel_pts = mask_depth_to_points_3d(
        scene.mask, scene.depth_m, scene.intrinsics, erode_px=3, iqr_k=1.5, voxel_size_m=0.01
    )
    out = save_backprojection_report(
        str(tmp_path / 'report.png'),
        scene.image_bgr,
        scene.mask,
        eroded,
        scene.depth_m,
        raw_pts,
        iqr_pts,
        voxel_pts,
        title='Synthetic Box Filter Check',
    )
    assert os.path.isfile(out)
    img = cv2.imread(out)
    assert img is not None and img.shape[0] > 400 and img.shape[1] > 400
