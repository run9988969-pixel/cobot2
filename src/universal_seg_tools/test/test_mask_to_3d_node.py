"""Unit and end-to-end synthetic topic tests for mask_to_3d_node."""

import time

from builtin_interfaces.msg import Time
from geometry_msgs.msg import PointStamped
import numpy as np
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from vision_msgs.msg import Detection2D, Detection2DArray, Detection3DArray, ObjectHypothesisWithPose

from universal_seg_tools.mask_to_3d_node import MaskTo3DNode, find_nearest_depth, stamp_to_ns
from universal_seg_tools.ros_utils import array_to_image_msg
from universal_seg_tools.test_fixtures import make_synthetic_rgbd_box


def _make_dummy_depth_msg(sec: int, nanosec: int = 0) -> Image:
    msg = Image()
    msg.header.stamp = Time(sec=sec, nanosec=nanosec)
    return msg


def test_find_nearest_depth_helper():
    buf = [
        (stamp_to_ns(Time(sec=10, nanosec=0)), _make_dummy_depth_msg(10, 0)),
        (stamp_to_ns(Time(sec=10, nanosec=60_000_000)), _make_dummy_depth_msg(10, 60_000_000)),
        (stamp_to_ns(Time(sec=10, nanosec=250_000_000)), _make_dummy_depth_msg(10, 250_000_000)),
    ]
    # Exact / nearest within 100 ms window
    msg, dt_ms = find_nearest_depth(stamp_to_ns(Time(sec=10, nanosec=50_000_000)), buf, 100_000_000)
    assert msg is not None and msg.header.stamp.nanosec == 60_000_000
    assert dt_ms == pytest.approx(10.0)

    # Too far from any buffered frame
    miss, miss_dt_ms = find_nearest_depth(stamp_to_ns(Time(sec=11, nanosec=0)), buf, 100_000_000)
    assert miss is None
    assert miss_dt_ms == pytest.approx(750.0)

    # Empty buffer
    empty_msg, empty_dt = find_nearest_depth(0, [], 100_000_000)
    assert empty_msg is None and empty_dt is None


def _make_cam_info(intr, stamp, frame_id='cam_opt') -> CameraInfo:
    info = CameraInfo()
    info.header.stamp = stamp
    info.header.frame_id = frame_id
    info.width = intr.width
    info.height = intr.height
    info.k = [intr.fx, 0.0, intr.cx, 0.0, intr.fy, intr.cy, 0.0, 0.0, 1.0]
    return info


def _make_det_msg(stamp, frame_id, inst_id, label, score, cx, cy, sx=100.0, sy=100.0) -> Detection2D:
    d = Detection2D()
    d.header.stamp = stamp
    d.header.frame_id = frame_id
    d.id = str(inst_id)
    d.bbox.center.position.x = float(cx)
    d.bbox.center.position.y = float(cy)
    d.bbox.size_x = float(sx)
    d.bbox.size_y = float(sy)
    hyp = ObjectHypothesisWithPose()
    hyp.hypothesis.class_id = label
    hyp.hypothesis.score = float(score)
    d.results.append(hyp)
    return d


def test_mask_to_3d_node_end_to_end_and_point_uv():
    rclpy.init()
    node = rclpy.create_node('test_m3d_driver')
    target = MaskTo3DNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(target)

    received = {'clouds': [], 'dets3d': []}
    node.create_subscription(
        PointCloud2, '/seg/target_cloud', lambda m: received['clouds'].append(m), qos_profile_sensor_data
    )
    node.create_subscription(
        Detection3DArray, '/seg/detections_3d', lambda m: received['dets3d'].append(m), qos_profile_sensor_data
    )

    pub_lbl = node.create_publisher(Image, '/seg/label_map', qos_profile_sensor_data)
    pub_det = node.create_publisher(Detection2DArray, '/seg/detections', qos_profile_sensor_data)
    pub_depth = node.create_publisher(Image, '/depth/image_rect_raw', qos_profile_sensor_data)
    pub_info = node.create_publisher(CameraInfo, '/depth/camera_info', qos_profile_sensor_data)
    pub_uv = node.create_publisher(PointStamped, '/seg/target_uv', qos_profile_sensor_data)

    def _spin_until(cond, timeout_s=3.0):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            executor.spin_once(timeout_sec=0.05)
            if cond():
                return True
        return False

    try:
        assert _spin_until(
            lambda: (
                pub_info.get_subscription_count() >= 1
                and pub_depth.get_subscription_count() >= 1
                and pub_lbl.get_subscription_count() >= 1
                and pub_det.get_subscription_count() >= 1
                and pub_uv.get_subscription_count() >= 1
            )
        )

        scene = make_synthetic_rgbd_box()
        depth_mm = np.where(np.isfinite(scene.depth_m), np.round(scene.depth_m * 1000.0), 0.0).astype(np.uint16)
        label_map = np.zeros_like(scene.mask, dtype=np.uint16)
        label_map[scene.mask] = 2

        stamp1 = Time(sec=100, nanosec=0)
        pub_info.publish(_make_cam_info(scene.intrinsics, stamp1))
        pub_depth.publish(array_to_image_msg(depth_mm, stamp1, 'cam_opt', encoding='16UC1'))
        assert _spin_until(lambda: target._intrinsics is not None and len(target._depth_buffer) == 1)

        # Publish detections BEFORE label_map to verify arrival-order independence.
        det_arr = Detection2DArray()
        det_arr.header.stamp = stamp1
        det_arr.header.frame_id = 'cam_opt'
        det_arr.detections.append(_make_det_msg(stamp1, 'cam_opt', 2, 'cup', 0.91, 320, 240))
        pub_det.publish(det_arr)
        executor.spin_once(timeout_sec=0.05)
        pub_lbl.publish(array_to_image_msg(label_map, stamp1, 'cam_opt', encoding='16UC1'))

        assert _spin_until(lambda: len(received['clouds']) == 1 and len(received['dets3d']) == 1)
        cloud_msg = received['clouds'][0]
        pts = np.frombuffer(cloud_msg.data, dtype=np.float32).reshape((-1, 3))
        assert cloud_msg.header.frame_id == 'cam_opt'
        assert pts.shape[0] > 100
        np.testing.assert_allclose(np.median(pts[:, 2]), scene.gt_depth_m, atol=0.01)

        det3d_msg = received['dets3d'][0]
        assert len(det3d_msg.detections) == 1
        assert det3d_msg.detections[0].id == '2'
        assert det3d_msg.detections[0].results[0].hypothesis.class_id == 'cup'
        np.testing.assert_allclose(det3d_msg.detections[0].bbox.center.position.z, scene.gt_depth_m, atol=0.01)

        # Switch to point_uv mode pointing at background -> no new cloud published.
        target.target_select_mode = 'point_uv'
        uv = PointStamped()
        uv.point.x = 10.0
        uv.point.y = 10.0
        pub_uv.publish(uv)
        assert _spin_until(lambda: target._target_uv == (10.0, 10.0))

        stamp2 = Time(sec=101, nanosec=0)
        pub_depth.publish(array_to_image_msg(depth_mm, stamp2, 'cam_opt', encoding='16UC1'))
        assert _spin_until(lambda: len(target._depth_buffer) == 2)
        det_arr.header.stamp = stamp2
        pub_det.publish(det_arr)
        pub_lbl.publish(array_to_image_msg(label_map, stamp2, 'cam_opt', encoding='16UC1'))
        assert _spin_until(lambda: len(received['dets3d']) == 2)
        assert len(received['clouds']) == 1

        # Point at foreground object -> new cloud published!
        uv.point.x = 320.0
        uv.point.y = 240.0
        pub_uv.publish(uv)
        assert _spin_until(lambda: target._target_uv == (320.0, 240.0))

        stamp3 = Time(sec=102, nanosec=0)
        pub_depth.publish(array_to_image_msg(depth_mm, stamp3, 'cam_opt', encoding='16UC1'))
        assert _spin_until(lambda: len(target._depth_buffer) == 3)
        det_arr.header.stamp = stamp3
        pub_det.publish(det_arr)
        pub_lbl.publish(array_to_image_msg(label_map, stamp3, 'cam_opt', encoding='16UC1'))
        assert _spin_until(lambda: len(received['clouds']) == 2)

        # Unaligned depth shape mismatch must be ignored safely without crashing.
        stamp4 = Time(sec=103, nanosec=0)
        bad_depth = np.full((120, 160), 1000, dtype=np.uint16)
        pub_depth.publish(array_to_image_msg(bad_depth, stamp4, 'cam_opt', encoding='16UC1'))
        assert _spin_until(lambda: len(target._depth_buffer) == 4)
        det_arr.header.stamp = stamp4
        pub_det.publish(det_arr)
        pub_lbl.publish(array_to_image_msg(label_map, stamp4, 'cam_opt', encoding='16UC1'))
        for _ in range(5):
            executor.spin_once(timeout_sec=0.05)
        assert len(received['clouds']) == 2
        assert len(received['dets3d']) == 3
    finally:
        executor.shutdown()
        target.destroy_node()
        node.destroy_node()
        rclpy.shutdown()
