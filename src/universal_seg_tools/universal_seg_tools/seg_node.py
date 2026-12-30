"""Thin ROS 2 instance segmentation node (Layer 2) supporting 'topic' and 'file' input modes."""

import threading
import time
from typing import Optional, Tuple

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import CompressedImage, Image
from vision_msgs.msg import Detection2DArray

from universal_seg_tools.backends import create_backend
from universal_seg_tools.image_utils import (
    build_label_map,
    load_image_bgr,
    render_overlay,
    resize_preview_width,
)
from universal_seg_tools.ros_utils import (
    array_to_image_msg,
    compressed_image_msg_to_bgr,
    image_msg_to_bgr,
    instances_to_detections_msg,
)


class SegNode(Node):
    """Runs a pluggable segmentation backend and publishes standard ROS 2 outputs.

    Relative topics (remap in launch or run with namespace):
      - Input  (topic mode): image (sensor_msgs/Image or sensor_msgs/CompressedImage)
      - Output: seg/label_map    (sensor_msgs/Image, 16UC1; 0=background, 1..N=instance_id)
      - Output: seg/detections   (vision_msgs/Detection2DArray; det.id == label_map value)
      - Output: seg/overlay      (sensor_msgs/Image, bgr8; optional via publish_overlay)
    """

    def __init__(self):
        super().__init__('seg_node')

        self.declare_parameter('input_mode', 'topic')
        self.declare_parameter('image_transport', 'raw')
        self.declare_parameter('image_path', '')
        self.declare_parameter('file_publish_rate_hz', 1.0)
        self.declare_parameter('backend', 'fastsam')
        self.declare_parameter('model_path', '')
        self.declare_parameter('model_cache_dir', '')
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('conf', 0.35)
        self.declare_parameter('iou', 0.7)
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('retina_masks', True)
        self.declare_parameter('classes', '')
        self.declare_parameter('min_area_px', 100)
        self.declare_parameter('max_instances', 100)
        self.declare_parameter('publish_overlay', True)
        self.declare_parameter('overlay_alpha', 0.45)
        self.declare_parameter('overlay_preview_width', 0)
        self.declare_parameter('use_sensor_qos', True)
        self.declare_parameter('frame_id', 'camera_optical_frame')

        self.input_mode = str(self.get_parameter('input_mode').value).strip().lower()
        if self.input_mode not in ('topic', 'file'):
            raise ValueError(f'input_mode must be "topic" or "file", got "{self.input_mode}"')

        self.image_transport = str(self.get_parameter('image_transport').value).strip().lower()
        if self.image_transport not in ('raw', 'compressed'):
            raise ValueError(
                f'image_transport must be "raw" or "compressed", got "{self.image_transport}"'
            )

        self.image_path = str(self.get_parameter('image_path').value).strip()
        self.file_publish_rate_hz = max(0.0, float(self.get_parameter('file_publish_rate_hz').value))
        backend_name = str(self.get_parameter('backend').value).strip().lower()
        model_path = str(self.get_parameter('model_path').value).strip()
        model_cache_dir = str(self.get_parameter('model_cache_dir').value).strip()
        device = str(self.get_parameter('device').value).strip()
        conf = float(self.get_parameter('conf').value)
        iou = float(self.get_parameter('iou').value)
        imgsz = int(self.get_parameter('imgsz').value)
        retina_masks = bool(self.get_parameter('retina_masks').value)
        classes = str(self.get_parameter('classes').value)
        min_area_px = int(self.get_parameter('min_area_px').value)
        max_instances = int(self.get_parameter('max_instances').value)
        self.publish_overlay = bool(self.get_parameter('publish_overlay').value)
        self.overlay_alpha = float(self.get_parameter('overlay_alpha').value)
        self.overlay_preview_width = int(self.get_parameter('overlay_preview_width').value)
        use_sensor_qos = bool(self.get_parameter('use_sensor_qos').value)
        self.frame_id = str(self.get_parameter('frame_id').value).strip()

        self.backend = create_backend(
            backend_name,
            model_path=model_path,
            cache_dir=model_cache_dir or None,
            device=device,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            retina_masks=retina_masks,
            min_area_px=min_area_px,
            max_instances=max_instances,
            classes=classes,
        )

        if self.input_mode == 'file':
            pub_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
        else:
            pub_qos = qos_profile_sensor_data if use_sensor_qos else QoSProfile(depth=10)

        self.label_pub = self.create_publisher(Image, 'seg/label_map', pub_qos)
        self.det_pub = self.create_publisher(Detection2DArray, 'seg/detections', pub_qos)
        self.overlay_pub = (
            self.create_publisher(Image, 'seg/overlay', pub_qos)
            if self.publish_overlay
            else None
        )

        # Worker thread + single-slot pending buffer prevents backlog lag during CPU inference.
        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_msg = None
        self._worker_thread: Optional[threading.Thread] = None
        self._cached_file_result: Optional[Tuple[np.ndarray, list, Optional[np.ndarray]]] = None
        self._file_timer = None
        self._file_init_timer = None

        self.get_logger().info(
            f'SegNode started | mode={self.input_mode} | transport={self.image_transport} | '
            f'backend={backend_name} | '
            f'model={getattr(self.backend, "model_path", model_path)} | device={device} | '
            f'conf={conf:.2f} | imgsz={imgsz} | classes="{classes.strip()}" | '
            f'overlay={"ON" if self.publish_overlay else "OFF"}'
        )

        if self.input_mode == 'topic':
            sub_qos = qos_profile_sensor_data if use_sensor_qos else QoSProfile(depth=10)
            self._worker_thread = threading.Thread(target=self._topic_worker, daemon=True)
            self._worker_thread.start()
            msg_type = CompressedImage if self.image_transport == 'compressed' else Image
            self.create_subscription(msg_type, 'image', self._on_image, sub_qos)
        else:
            if not self.image_path:
                raise ValueError('image_path must be set when input_mode == "file"')
            self._file_init_timer = self.create_timer(0.05, self._on_file_init)

    def _on_image(self, msg) -> None:
        with self._lock:
            self._pending_msg = msg
        self._wake_event.set()

    def _topic_worker(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.1)
            if self._stop_event.is_set():
                break
            self._wake_event.clear()

            with self._lock:
                msg = self._pending_msg
                self._pending_msg = None
            if msg is None:
                continue

            try:
                if isinstance(msg, CompressedImage):
                    image_bgr = compressed_image_msg_to_bgr(msg)
                else:
                    image_bgr = image_msg_to_bgr(msg)
                t0 = time.perf_counter()
                instances = self.backend.predict(image_bgr)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                label_map = build_label_map(instances, image_bgr.shape[:2])
                overlay = self._make_overlay(image_bgr, instances)
            except Exception as exc:
                self.get_logger().error(f'Segmentation failed: {exc}', throttle_duration_sec=5.0)
                continue

            self._publish_outputs(
                stamp=msg.header.stamp,
                frame_id=msg.header.frame_id or self.frame_id,
                label_map=label_map,
                instances=instances,
                overlay=overlay,
            )
            self.get_logger().info(
                f'Segmented {len(instances)} instance(s) in {elapsed_ms:.1f} ms',
                throttle_duration_sec=2.0,
            )

    def _on_file_init(self) -> None:
        if self._file_init_timer is not None:
            self._file_init_timer.cancel()
            self._file_init_timer = None

        image_bgr = load_image_bgr(self.image_path)
        t0 = time.perf_counter()
        instances = self.backend.predict(image_bgr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        label_map = build_label_map(instances, image_bgr.shape[:2])
        overlay = self._make_overlay(image_bgr, instances)

        self._cached_file_result = (label_map, instances, overlay)
        self._publish_cached_file()

        summary = ', '.join(f'#{i.instance_id}:{i.label}({i.score:.2f})' for i in instances[:10])
        if len(instances) > 10:
            summary += f', ... (+{len(instances) - 10})'
        self.get_logger().info(
            f'File mode complete: {len(instances)} instance(s) in {elapsed_ms:.1f} ms '
            f'| {self.image_path} | [{summary}]'
        )

        if self.file_publish_rate_hz > 0.0:
            self._file_timer = self.create_timer(1.0 / self.file_publish_rate_hz, self._publish_cached_file)

    def _publish_cached_file(self) -> None:
        if self._cached_file_result is None:
            return
        label_map, instances, overlay = self._cached_file_result
        self._publish_outputs(
            stamp=self.get_clock().now().to_msg(),
            frame_id=self.frame_id,
            label_map=label_map,
            instances=instances,
            overlay=overlay,
        )

    def _make_overlay(self, image_bgr: np.ndarray, instances) -> Optional[np.ndarray]:
        if not self.publish_overlay:
            return None
        overlay = render_overlay(image_bgr, instances, alpha=self.overlay_alpha)
        return resize_preview_width(overlay, self.overlay_preview_width)

    def _publish_outputs(self, stamp, frame_id: str, label_map: np.ndarray, instances, overlay: Optional[np.ndarray]) -> None:
        self.label_pub.publish(array_to_image_msg(label_map, stamp, frame_id, encoding='16UC1'))
        self.det_pub.publish(instances_to_detections_msg(instances, stamp, frame_id))
        if self.overlay_pub is not None and overlay is not None:
            self.overlay_pub.publish(array_to_image_msg(overlay, stamp, frame_id, encoding='bgr8'))

    def destroy_node(self):
        self._stop_event.set()
        self._wake_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SegNode()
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
