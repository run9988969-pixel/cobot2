"""Unit tests for universal_seg_tools Stage 2 geometry and ROS message helpers."""

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from sensor_msgs.msg import CameraInfo
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from universal_seg_tools.geometry import (
    CameraIntrinsics,
    DetectionMeta,
    build_object_3d,
    erode_mask,
    iqr_filter_points,
    mask_depth_to_points_3d,
    select_target_id,
    voxel_downsample,
)
from universal_seg_tools.ros_utils import (
    array_to_image_msg,
    camera_info_to_intrinsics,
    depth_msg_to_meters,
    detections_msg_to_meta,
    label_map_msg_to_array,
    objects3d_to_detections3d_msg,
    points_to_pointcloud2,
)


def _sample_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)


def test_camera_intrinsics_rejects_non_positive_focal():
    with pytest.raises(ValueError):
        CameraIntrinsics(fx=0.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)


def test_erode_mask_and_fallback():
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:30] = True
    eroded = erode_mask(mask, erode_px=2, min_pixels=10)
    assert eroded.sum() < mask.sum()
    assert eroded[20, 20]
    assert not eroded[10, 10]

    # Tiny mask smaller than min_pixels after erosion should fall back to original mask.
    tiny = np.zeros((20, 20), dtype=bool)
    tiny[8:12, 8:12] = True  # 16 pixels
    kept = erode_mask(tiny, erode_px=3, min_pixels=10)
    assert np.array_equal(kept, tiny)


def test_pinhole_backprojection_exact_coordinates():
    intr = _sample_intrinsics()
    depth = np.full((480, 640), 2.0, dtype=np.float32)
    mask = np.zeros((480, 640), dtype=bool)
    mask[240, 320] = True  # optical center -> (0, 0, 2)
    mask[240, 420] = True  # u - cx = +100 -> X = 100 * 2 / 500 = +0.4
    mask[140, 320] = True  # v - cy = -100 -> Y = -100 * 2 / 500 = -0.4

    pts = mask_depth_to_points_3d(
        mask, depth, intr, erode_px=0, iqr_k=0.0, voxel_size_m=0.0, min_points=1
    )
    assert pts.shape == (3, 3)
    expected = np.array(
        [[0.0, -0.4, 2.0], [0.0, 0.0, 2.0], [0.4, 0.0, 2.0]], dtype=np.float32
    )
    np.testing.assert_allclose(pts, expected, atol=1e-5)


def test_mask_depth_filters_range_and_iqr_and_voxels():
    intr = _sample_intrinsics()
    depth = np.full((480, 640), 1.0, dtype=np.float32)
    mask = np.zeros((480, 640), dtype=bool)
    mask[200:240, 300:340] = True
    # Inject out-of-range and spike depth outliers inside the mask.
    depth[210, 310] = 0.0
    depth[210, 311] = np.nan
    depth[210, 312] = 9.0
    depth[215:217, 315:317] = 2.5  # in range [0.1, 5.0] but clear IQR outlier

    pts = mask_depth_to_points_3d(
        mask, depth, intr, erode_px=2, min_depth_m=0.1, max_depth_m=5.0, iqr_k=1.5, voxel_size_m=0.01
    )
    assert pts.shape[0] > 0
    assert np.allclose(pts[:, 2], 1.0, atol=1e-4)

    # Check voxel centroid averaging explicitly.
    raw = np.array([[0.001, 0.001, 1.0], [0.009, 0.009, 1.0], [0.050, 0.050, 2.0]], dtype=np.float32)
    down = voxel_downsample(raw, voxel_size_m=0.01)
    assert down.shape == (2, 3)
    np.testing.assert_allclose(down[0], [0.005, 0.005, 1.0], atol=1e-5)

    # IQR keeps original when filtering would drop below min_points.
    small_pts = np.array([[0, 0, 1.0], [0, 0, 1.01], [0, 0, 1.02], [0, 0, 5.0]], dtype=np.float32)
    kept = iqr_filter_points(small_pts, iqr_k=1.5, min_points=4)
    assert kept.shape == small_pts.shape


def test_mask_depth_rejects_shape_mismatch():
    intr = _sample_intrinsics()
    with pytest.raises(ValueError):
        mask_depth_to_points_3d(np.zeros((10, 10), dtype=bool), np.ones((12, 10), dtype=np.float32), intr)


def test_select_target_id_modes():
    label_map = np.zeros((100, 100), dtype=np.uint16)
    label_map[20:40, 20:40] = 2
    dets = [
        DetectionMeta(instance_id=1, label='box', score=0.95, center_xy=(10.0, 10.0), size_xy=(10.0, 10.0)),
        DetectionMeta(instance_id=2, label='cup', score=0.70, center_xy=(48.0, 52.0), size_xy=(20.0, 20.0)),
        DetectionMeta(instance_id=3, label='cup', score=0.85, center_xy=(85.0, 85.0), size_xy=(12.0, 12.0)),
    ]
    assert select_target_id(dets, label_map, mode='highest_score') == 1
    assert select_target_id(dets, label_map, mode='class_name', target_class='CUP') == 3
    assert select_target_id(dets, label_map, mode='class_name', target_class='bottle') is None
    assert select_target_id(dets, label_map, mode='center') == 2
    assert select_target_id(dets, label_map, mode='point_uv', point_uv=(30.0, 30.0)) == 2
    assert select_target_id(dets, label_map, mode='point_uv', point_uv=(5.0, 5.0)) is None
    assert select_target_id(dets, label_map, mode='point_uv', point_uv=(200.0, 10.0)) is None
    with pytest.raises(ValueError):
        select_target_id(dets, label_map, mode='unknown_mode')


def test_ros_depth_label_camerainfo_and_3d_outputs():
    stamp = Time(sec=5, nanosec=123)

    # 16UC1 depth (mm -> m, 0 -> NaN)
    depth_mm = np.array([[0, 1000], [2500, 500]], dtype=np.uint16)
    depth_msg = array_to_image_msg(depth_mm, stamp, 'cam_opt', encoding='16UC1')
    depth_m = depth_msg_to_meters(depth_msg)
    assert np.isnan(depth_m[0, 0])
    np.testing.assert_allclose(depth_m[0, 1], 1.0, atol=1e-5)
    np.testing.assert_allclose(depth_m[1, 0], 2.5, atol=1e-5)

    # 32FC1 depth (<=0 -> NaN)
    depth_f = np.array([[-0.5, 1.25], [0.0, 3.0]], dtype=np.float32)
    depth_f_msg = array_to_image_msg(depth_f, stamp, 'cam_opt', encoding='32FC1')
    decoded_f = depth_msg_to_meters(depth_f_msg)
    assert np.isnan(decoded_f[0, 0]) and np.isnan(decoded_f[1, 0])
    np.testing.assert_allclose(decoded_f[0, 1], 1.25, atol=1e-5)

    # label_map roundtrip
    lbl = np.array([[0, 1], [42, 65535]], dtype=np.uint16)
    lbl_msg = array_to_image_msg(lbl, stamp, 'cam_opt', encoding='16UC1')
    assert np.array_equal(label_map_msg_to_array(lbl_msg), lbl)

    # CameraInfo -> CameraIntrinsics
    info = CameraInfo()
    info.width = 640
    info.height = 480
    info.k = [600.0, 0.0, 319.5, 0.0, 601.0, 239.5, 0.0, 0.0, 1.0]
    intr = camera_info_to_intrinsics(info)
    assert intr.fx == 600.0 and intr.fy == 601.0 and intr.cx == 319.5 and intr.cy == 239.5

    # Detection2DArray -> DetectionMeta
    det_arr = Detection2DArray()
    d = Detection2D()
    d.id = '7'
    d.bbox.center.position.x = 120.0
    d.bbox.center.position.y = 80.0
    d.bbox.size_x = 40.0
    d.bbox.size_y = 30.0
    hyp = ObjectHypothesisWithPose()
    hyp.hypothesis.class_id = 'mug'
    hyp.hypothesis.score = 0.88
    d.results.append(hyp)
    det_arr.detections.append(d)
    metas = detections_msg_to_meta(det_arr)
    assert len(metas) == 1 and metas[0].instance_id == 7 and metas[0].label == 'mug'

    # PointCloud2 & Detection3DArray roundtrip
    pts = np.array([[0.1, 0.2, 1.0], [0.3, 0.4, 1.2]], dtype=np.float32)
    pc_msg = points_to_pointcloud2(pts, stamp, 'cam_opt')
    assert pc_msg.width == 2 and pc_msg.height == 1 and pc_msg.point_step == 12
    unpacked = np.frombuffer(pc_msg.data, dtype=np.float32).reshape((2, 3))
    np.testing.assert_allclose(unpacked, pts, atol=1e-6)

    obj = build_object_3d(7, 'mug', 0.88, pts)
    assert obj is not None
    dets3d = objects3d_to_detections3d_msg([obj], stamp, 'cam_opt')
    assert len(dets3d.detections) == 1
    det3 = dets3d.detections[0]
    assert det3.id == '7'
    assert det3.results[0].hypothesis.class_id == 'mug'
    assert det3.bbox.center.orientation.w == 1.0
    assert det3.bbox.center.position.z == pytest.approx(1.1)
