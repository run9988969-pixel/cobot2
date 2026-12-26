"""Layer 2: Thin ROS 2 node converting 2D segmentation outputs + aligned depth into 3D clouds.

Responsibility & data flow:
  - Pairs `seg/label_map` (16UC1) and `seg/detections` (Detection2DArray) by exact
    timestamp (both are emitted with the input RGB stamp by `seg_node`).
  - Matches each completed pair against a bounded ring buffer of numeric aligned
    depth frames (`depth/image_rect_raw`, 16UC1 mm or 32FC1 m — NOT a color heatmap)
    using nearest-timestamp matching within `max_depth_dt_s`, emitting throttled
    warnings instead of silently dropping frames like a 3-way ApproximateTimeSynchronizer.
  - Caches the latest `depth/camera_info` independently so minor CameraInfo stamp
    jitter never stalls the pipeline.
  - Optionally reads `seg/target_uv` (PointStamped) for `point_uv` mode so gaze/click
    selection plugs straight into `label_map[v, u]` without changing downstream code.

Relative topics (remap in launch or separate via namespace):
  - Sub: seg/label_map          (sensor_msgs/Image, 16UC1)
  - Sub: seg/detections         (vision_msgs/Detection2DArray)
  - Sub: depth/image_rect_raw   (sensor_msgs/Image, 16UC1 or 32FC1, aligned to RGB)
  - Sub: depth/camera_info      (sensor_msgs/CameraInfo, latest cached)
  - Sub: seg/target_uv          (geometry_msgs/PointStamped, optional for point_uv mode)
  - Pub: seg/target_cloud       (sensor_msgs/PointCloud2, x/y/z optical frame [m])
  - Pub: seg/detections_3d      (vision_msgs/Detection3DArray, optical frame [m])

Design principles:
  - Uses `qos_profile_sensor_data` (BEST_EFFORT) by default, which connects cleanly to
    both RELIABLE publishers (e.g. RealSense) and BEST_EFFORT publishers (stereo / sim).
  - Zero cv_bridge dependency: reuses pure NumPy helpers from `ros_utils.py`.
"""

from collections import OrderedDict, deque
import threading
from typing import Deque, Optional, Sequence, Tuple

from geometry_msgs.msg import PointStamped
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from vision_msgs.msg import Detection2DArray, Detection3DArray

from universal_seg_tools.geometry import (
    CameraIntrinsics,
    build_object_3d,
    mask_depth_to_points_3d,
    select_target_id,
)
from universal_seg_tools.ros_utils import (
    camera_info_to_intrinsics,
    depth_msg_to_meters,
    detections_msg_to_meta,
    label_map_msg_to_array,
    objects3d_to_detections3d_msg,
    points_to_pointcloud2,
)


def stamp_to_ns(stamp) -> int:
    """Convert a builtin_interfaces/Time stamp to integer nanoseconds."""
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def find_nearest_depth(
    target_ns: int,
    depth_buffer: Sequence[Tuple[int, Image]],
    max_dt_ns: int,
) -> Tuple[Optional[Image], Optional[float]]:
    """Return the depth message closest to target_ns if within max_dt_ns.

    Returns (matched_msg_or_None, best_dt_ms_or_None) so callers can emit diagnostic
    warnings with the actual timestamp delta when no frame matches.
    """
    if not depth_buffer:
        return None, None

    best_msg: Optional[Image] = None
    best_dt_ns: Optional[int] = None
    for depth_ns, msg in depth_buffer:
        dt_ns = abs(int(depth_ns) - int(target_ns))
        if best_dt_ns is None or dt_ns < best_dt_ns:
            best_dt_ns = dt_ns
            best_msg = msg

    if best_dt_ns is None:
        return None, None
    best_dt_ms = best_dt_ns / 1_000_000.0
    if best_dt_ns <= max(0, int(max_dt_ns)):
        return best_msg, best_dt_ms
    return None, best_dt_ms


def _insert_bounded(cache: OrderedDict, key: int, value, max_size: int) -> None:
    """Insert into an OrderedDict and evict oldest entries beyond max_size."""
    cache[key] = value
    cache.move_to_end(key)
    limit = max(1, int(max_size))
    while len(cache) > limit:
        cache.popitem(last=False)


class MaskTo3DNode(Node):
    """Reconstructs target PointCloud2 and Detection3DArray from seg outputs + aligned depth."""

    def __init__(self):
        super().__init__('mask_to_3d_node')

        self.declare_parameter('max_depth_dt_s', 0.10)
        self.declare_parameter('depth_buffer_size', 15)
        self.declare_parameter('pending_max_size', 10)
        self.declare_parameter('erode_px', 3)
        self.declare_parameter('min_depth_m', 0.15)
        self.declare_parameter('max_depth_m', 4.0)
        self.declare_parameter('iqr_k', 1.5)
        self.declare_parameter('voxel_size_m', 0.01)
        self.declare_parameter('min_points', 20)
        self.declare_parameter('target_select_mode', 'highest_score')
        self.declare_parameter('target_class', '')
        self.declare_parameter('publish_detections_3d', True)
        self.declare_parameter('max_objects_3d', 20)
        self.declare_parameter('publish_empty_cloud', False)
        self.declare_parameter('use_sensor_qos', True)
        self.declare_parameter('fallback_frame_id', 'camera_color_optical_frame')

        self.max_depth_dt_s = max(0.0, float(self.get_parameter('max_depth_dt_s').value))
        self.max_depth_dt_ns = int(round(self.max_depth_dt_s * 1_000_000_000))
        depth_buffer_size = max(1, int(self.get_parameter('depth_buffer_size').value))
        self.pending_max_size = max(1, int(self.get_parameter('pending_max_size').value))

        self.erode_px = int(self.get_parameter('erode_px').value)
        self.min_depth_m = float(self.get_parameter('min_depth_m').value)
        self.max_depth_m = float(self.get_parameter('max_depth_m').value)
        self.iqr_k = float(self.get_parameter('iqr_k').value)
        self.voxel_size_m = float(self.get_parameter('voxel_size_m').value)
        self.min_points = int(self.get_parameter('min_points').value)

        self.target_select_mode = str(self.get_parameter('target_select_mode').value).strip().lower()
        if self.target_select_mode not in ('highest_score', 'class_name', 'center', 'point_uv'):
            raise ValueError(
                f'target_select_mode must be highest_score/class_name/center/point_uv, '
                f'got "{self.target_select_mode}"'
            )
        self.target_class = str(self.get_parameter('target_class').value).strip()
        self.publish_detections_3d = bool(self.get_parameter('publish_detections_3d').value)
        self.max_objects_3d = max(0, int(self.get_parameter('max_objects_3d').value))
        self.publish_empty_cloud = bool(self.get_parameter('publish_empty_cloud').value)
        use_sensor_qos = bool(self.get_parameter('use_sensor_qos').value)
        self.fallback_frame_id = str(self.get_parameter('fallback_frame_id').value).strip()

        self._lock = threading.Lock()
        self._intrinsics: Optional[CameraIntrinsics] = None
        self._target_uv: Optional[Tuple[float, float]] = None
        self._pending_labels: OrderedDict[int, Image] = OrderedDict()
        self._pending_dets: OrderedDict[int, Detection2DArray] = OrderedDict()
        self._depth_buffer: Deque[Tuple[int, Image]] = deque(maxlen=depth_buffer_size)

        qos = qos_profile_sensor_data if use_sensor_qos else QoSProfile(depth=10)

        self.cloud_pub = self.create_publisher(PointCloud2, 'seg/target_cloud', qos)
        self.det3d_pub = (
            self.create_publisher(Detection3DArray, 'seg/detections_3d', qos)
            if self.publish_detections_3d
            else None
        )

        self.create_subscription(Image, 'seg/label_map', self._on_label_map, qos)
        self.create_subscription(Detection2DArray, 'seg/detections', self._on_detections, qos)
        self.create_subscription(Image, 'depth/image_rect_raw', self._on_depth, qos)
        self.create_subscription(CameraInfo, 'depth/camera_info', self._on_camera_info, qos)
        self.create_subscription(PointStamped, 'seg/target_uv', self._on_target_uv, qos)

        self.get_logger().info(
            f'MaskTo3DNode started | mode={self.target_select_mode} '
            f'| class="{self.target_class}" | depth=[{self.min_depth_m:.2f}, {self.max_depth_m:.2f}] m '
            f'| erode={self.erode_px}px | voxel={self.voxel_size_m:.3f}m '
            f'| max_dt={self.max_depth_dt_s * 1000:.0f}ms | buf={depth_buffer_size} '
            f'| det3d={"ON" if self.publish_detections_3d else "OFF"}'
        )

    def _on_camera_info(self, msg: CameraInfo) -> None:
        try:
            intr = camera_info_to_intrinsics(msg)
        except ValueError as exc:
            self.get_logger().warning(f'Ignoring invalid CameraInfo: {exc}', throttle_duration_sec=5.0)
            return
        with self._lock:
            self._intrinsics = intr

    def _on_target_uv(self, msg: PointStamped) -> None:
        with self._lock:
            self._target_uv = (float(msg.point.x), float(msg.point.y))

    def _on_depth(self, msg: Image) -> None:
        ts_ns = stamp_to_ns(msg.header.stamp)
        with self._lock:
            self._depth_buffer.append((ts_ns, msg))

    def _on_label_map(self, msg: Image) -> None:
        ts_ns = stamp_to_ns(msg.header.stamp)
        det_msg: Optional[Detection2DArray] = None
        with self._lock:
            det_msg = self._pending_dets.pop(ts_ns, None)
            if det_msg is None:
                _insert_bounded(self._pending_labels, ts_ns, msg, self.pending_max_size)
                return
        self._process_pair(ts_ns, msg, det_msg)

    def _on_detections(self, msg: Detection2DArray) -> None:
        ts_ns = stamp_to_ns(msg.header.stamp)
        label_msg: Optional[Image] = None
        with self._lock:
            label_msg = self._pending_labels.pop(ts_ns, None)
            if label_msg is None:
                _insert_bounded(self._pending_dets, ts_ns, msg, self.pending_max_size)
                return
        self._process_pair(ts_ns, label_msg, msg)

    def _process_pair(self, seg_ns: int, label_msg: Image, det_msg: Detection2DArray) -> None:
        with self._lock:
            intrinsics = self._intrinsics
            target_uv = self._target_uv
            depth_snapshot = tuple(self._depth_buffer)

        if intrinsics is None:
            self.get_logger().warning(
                'Waiting for depth/camera_info before reconstructing 3D clouds.',
                throttle_duration_sec=5.0,
            )
            return

        depth_msg, best_dt_ms = find_nearest_depth(seg_ns, depth_snapshot, self.max_depth_dt_ns)
        if depth_msg is None:
            if best_dt_ms is None:
                self.get_logger().warning(
                    'Depth buffer is empty; waiting for depth/image_rect_raw.',
                    throttle_duration_sec=5.0,
                )
            else:
                self.get_logger().warning(
                    f'No depth frame within max_depth_dt_s={self.max_depth_dt_s * 1000:.1f} ms '
                    f'(closest dt={best_dt_ms:.1f} ms).',
                    throttle_duration_sec=2.0,
                )
            return

        try:
            label_map = label_map_msg_to_array(label_msg)
            depth_m = depth_msg_to_meters(depth_msg)
        except ValueError as exc:
            self.get_logger().error(f'Failed to decode label_map/depth: {exc}', throttle_duration_sec=5.0)
            return

        if label_map.shape != depth_m.shape:
            self.get_logger().error(
                f'Unaligned input shapes: label_map={label_map.shape} vs depth={depth_m.shape}. '
                'Remap depth/image_rect_raw to an RGB-aligned depth topic (e.g. aligned_depth_to_color).',
                throttle_duration_sec=3.0,
            )
            return

        metas = detections_msg_to_meta(det_msg)
        stamp = depth_msg.header.stamp
        frame_id = depth_msg.header.frame_id or label_msg.header.frame_id or self.fallback_frame_id

        target_id = select_target_id(
            metas,
            label_map,
            mode=self.target_select_mode,
            target_class=self.target_class,
            point_uv=target_uv,
        )

        # Keep a single-target cache so we do not back-project the same mask twice.
        cached_pts = {}

        def _reconstruct(inst_id: int) -> np.ndarray:
            if inst_id not in cached_pts:
                mask = label_map == np.uint16(inst_id)
                cached_pts[inst_id] = mask_depth_to_points_3d(
                    mask=mask,
                    depth_m=depth_m,
                    intrinsics=intrinsics,
                    erode_px=self.erode_px,
                    min_depth_m=self.min_depth_m,
                    max_depth_m=self.max_depth_m,
                    iqr_k=self.iqr_k,
                    voxel_size_m=self.voxel_size_m,
                    min_points=self.min_points,
                )
            return cached_pts[inst_id]

        if target_id is not None:
            target_pts = _reconstruct(target_id)
            if target_pts.shape[0] > 0 or self.publish_empty_cloud:
                self.cloud_pub.publish(points_to_pointcloud2(target_pts, stamp, frame_id))
        elif self.publish_empty_cloud:
            self.cloud_pub.publish(points_to_pointcloud2(np.empty((0, 3), dtype=np.float32), stamp, frame_id))

        if self.det3d_pub is not None:
            # Sort by descending score so max_objects_3d keeps the highest-confidence detections.
            ranked = sorted(metas, key=lambda m: m.score, reverse=True)
            if self.max_objects_3d > 0:
                ranked = ranked[: self.max_objects_3d]
            else:
                ranked = []

            objects_3d = []
            for meta in ranked:
                if meta.instance_id <= 0:
                    continue
                pts = _reconstruct(meta.instance_id)
                obj = build_object_3d(meta.instance_id, meta.label, meta.score, pts)
                if obj is not None:
                    objects_3d.append(obj)
            self.det3d_pub.publish(objects3d_to_detections3d_msg(objects_3d, stamp, frame_id))


def main(args=None):
    rclpy.init(args=args)
    node = MaskTo3DNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
