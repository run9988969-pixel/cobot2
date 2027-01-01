#!/usr/bin/env python3
"""Gazebo Harmonic 네이티브 `segmentation` 센서(`labels_map`) 기반 정식 `SegmentAtPixel` Action 서버.

아키텍처 정합성:
  - 실기 원격 세그멘테이션 서버(YOLO+SAM 2)와 동일한 `/cobot2/segment_at_pixel` 계약을 제공한다.
  - `grasp_estimator_node`·`gpg_6dof`·`cobot2_hmi`를 수정하지 않고, `enable_seg_gt:=true`일 때만 기동된다.
  - 물체 치수·포즈를 파이썬에 중복 정의하지 않고, Gazebo 렌더러가 출력한 `labels_map`을 단일 진실 소스로 사용한다.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Dict, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
import yaml

from cobot2_msgs.action import SegmentAtPixel


def _load_label_map(config_path: str) -> Dict[int, str]:
    p = Path(config_path) if config_path else (Path(get_package_share_directory("cobot2_sim")) / "config" / "seg_labels.yaml")
    if not p.is_file():
        return {}
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    raw = data.get("labels") or {}
    return {int(k): str(v) for k, v in raw.items()}


def _decode_labels_rgb(msg: Image) -> Optional[np.ndarray]:
    """`labels_map` Image 메시지를 `(H, W, 3)` uint8 RGB 배열로 디코딩한다 (R=semantic label, G/B=instance ID)."""
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0 or len(msg.data) == 0:
        return None
    enc = (msg.encoding or "").strip().lower()
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    step = int(msg.step) if int(msg.step) > 0 else 0
    if enc in ("rgb8", "bgr8"):
        row_stride = step if step >= w * 3 else w * 3
        if raw.size < h * row_stride:
            return None
        arr = raw[: h * row_stride].reshape(h, row_stride)[:, : w * 3].reshape(h, w, 3)
        return arr[:, :, ::-1].copy() if enc == "bgr8" else arr.copy()
    if enc in ("rgba8", "bgra8"):
        row_stride = step if step >= w * 4 else w * 4
        if raw.size < h * row_stride:
            return None
        arr = raw[: h * row_stride].reshape(h, row_stride)[:, : w * 4].reshape(h, w, 4)[:, :, :3]
        return arr[:, :, ::-1].copy() if enc == "bgra8" else arr.copy()
    if enc in ("mono8", "8uc1"):
        row_stride = step if step >= w else w
        if raw.size < h * row_stride:
            return None
        mono = raw[: h * row_stride].reshape(h, row_stride)[:, :w]
        return np.stack([mono, np.zeros_like(mono), np.zeros_like(mono)], axis=-1)
    return None


def _decode_depth_m(msg: Image) -> Optional[np.ndarray]:
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0 or len(msg.data) == 0:
        return None
    enc = (msg.encoding or "").strip().lower()
    if enc == "32fc1":
        arr = np.frombuffer(msg.data, dtype=np.float32)
        if arr.size < h * w:
            return None
        return arr[: h * w].reshape(h, w).copy()
    if enc in ("16uc1", "mono16"):
        arr = np.frombuffer(msg.data, dtype=np.uint16)
        if arr.size < h * w:
            return None
        return arr[: h * w].reshape(h, w).astype(np.float32) * 0.001
    return None


def _make_pointcloud2(pts_xyz: np.ndarray, header) -> PointCloud2:
    pts = np.asarray(pts_xyz, dtype=np.float32).reshape(-1, 3)
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg


def _make_mono8_mask(mask_bool: np.ndarray, header) -> Image:
    m = (mask_bool.astype(np.uint8) * 255)
    msg = Image()
    msg.header = header
    msg.height = int(m.shape[0])
    msg.width = int(m.shape[1])
    msg.encoding = "mono8"
    msg.is_bigendian = 0
    msg.step = int(m.shape[1])
    msg.data = m.tobytes()
    return msg


class GzSegGtNode(Node):
    """Gazebo `labels_map`을 구독해 `/cobot2/segment_at_pixel` Action 요청에 픽셀 GT 마스크를 반환."""

    def __init__(self) -> None:
        super().__init__("gz_seg_gt_node")
        self.declare_parameter("labels_topic", "/camera/segmentation/labels_map")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("action_name", "/cobot2/segment_at_pixel")
        self.declare_parameter("labels_config", "")
        self.declare_parameter("mask_noise_px", 0)  # >0: 팽창, <0: 침식 (보수적 Sim-to-Real 경계 오차 시험용)
        self.declare_parameter("min_depth_m", 0.08)
        self.declare_parameter("max_depth_m", 3.5)

        labels_topic = str(self.get_parameter("labels_topic").value)
        depth_topic = str(self.get_parameter("depth_topic").value)
        info_topic = str(self.get_parameter("camera_info_topic").value)
        action_name = str(self.get_parameter("action_name").value)
        labels_cfg = str(self.get_parameter("labels_config").value)
        self.label_names = _load_label_map(labels_cfg)

        self._lock = threading.Lock()
        self._latest_labels: Optional[Image] = None
        self._latest_depth: Optional[Image] = None
        self._latest_info: Optional[CameraInfo] = None

        sub_cb = MutuallyExclusiveCallbackGroup()
        act_cb = MutuallyExclusiveCallbackGroup()
        sensor_qos = qos_profile_sensor_data
        self.create_subscription(Image, labels_topic, self._on_labels, sensor_qos, callback_group=sub_cb)
        self.create_subscription(Image, depth_topic, self._on_depth, sensor_qos, callback_group=sub_cb)
        self.create_subscription(CameraInfo, info_topic, self._on_info, QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT), callback_group=sub_cb)

        self._server = ActionServer(
            self,
            SegmentAtPixel,
            action_name,
            execute_callback=self._execute_cb,
            goal_callback=self._goal_cb,
            cancel_callback=self._cancel_cb,
            callback_group=act_cb,
        )
        self.get_logger().info(
            f"gz_seg_gt_node ready | action={action_name} labels={labels_topic} classes={len(self.label_names)}"
        )

    def _on_labels(self, msg: Image) -> None:
        with self._lock:
            self._latest_labels = msg

    def _on_depth(self, msg: Image) -> None:
        with self._lock:
            self._latest_depth = msg

    def _on_info(self, msg: CameraInfo) -> None:
        with self._lock:
            self._latest_info = msg

    def _goal_cb(self, _goal_req) -> GoalResponse:
        return GoalResponse.ACCEPT

    def _cancel_cb(self, _goal_handle) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _pick_target_key(self, labels_rgb: np.ndarray, u: int, v: int) -> Optional[np.ndarray]:
        h, w = labels_rgb.shape[:2]
        uc = int(np.clip(u, 0, w - 1))
        vc = int(np.clip(v, 0, h - 1))
        key = labels_rgb[vc, uc]
        # gz-sensors8(Harmonic) labels_map은 RGB 디코딩 후 key[2]가 시맨틱 라벨 ID(10..50), key[0]가 인스턴스 카운터
        if int(key[2]) > 0:
            return key.copy()
        # 클릭 지점이 배경/경계면이면 5x5 근방에서 가장 가까운 라벨 픽셀(key[2] > 0) 선택
        r = 3
        u0, u1 = max(0, uc - r), min(w, uc + r + 1)
        v0, v1 = max(0, vc - r), min(h, vc + r + 1)
        patch = labels_rgb[v0:v1, u0:u1]
        fg_y, fg_x = np.nonzero(patch[:, :, 2] > 0)
        if fg_y.size == 0:
            return None
        d2 = (fg_y + v0 - vc) ** 2 + (fg_x + u0 - uc) ** 2
        best = int(np.argmin(d2))
        return patch[int(fg_y[best]), int(fg_x[best])].copy()

    def _execute_cb(self, goal_handle):
        t0 = time.monotonic()
        req = goal_handle.request
        res = SegmentAtPixel.Result()
        fb = SegmentAtPixel.Feedback()
        fb.stage = "SEGMENTING"
        fb.elapsed_s = 0.0
        goal_handle.publish_feedback(fb)

        with self._lock:
            labels_msg = self._latest_labels
            depth_msg = req.depth if (req.depth.width > 0 and len(req.depth.data) > 0) else self._latest_depth
            info_msg = req.camera_info if (req.camera_info.width > 0 and len(req.camera_info.k) == 9) else self._latest_info

        if labels_msg is None or depth_msg is None or info_msg is None:
            res.success = False
            res.error_code = "NO_FRAME"
            res.message = "labels_map / depth / camera_info 프레임이 아직 수신되지 않았습니다."
            goal_handle.abort()
            return res

        labels_rgb = _decode_labels_rgb(labels_msg)
        depth_m = _decode_depth_m(depth_msg)
        if labels_rgb is None or depth_m is None:
            res.success = False
            res.error_code = "NO_FRAME"
            res.message = f"영상 디코딩 실패 (labels={labels_msg.encoding}, depth={depth_msg.encoding})"
            goal_handle.abort()
            return res

        h, w = labels_rgb.shape[:2]
        if depth_m.shape[:2] != (h, w):
            depth_m = cv2.resize(depth_m, (w, h), interpolation=cv2.INTER_NEAREST)

        key = self._pick_target_key(labels_rgb, int(req.u), int(req.v))
        if key is None:
            res.success = False
            res.error_code = "TARGET_NOT_FOUND"
            res.message = f"클릭 ({req.u}, {req.v})에 라벨링된 물체가 없습니다 (배경)."
            goal_handle.abort()
            return res

        mask = np.all(labels_rgb == key[None, None, :], axis=2)
        noise_px = int(self.get_parameter("mask_noise_px").value)
        if noise_px != 0:
            k = max(3, 2 * abs(noise_px) + 1)
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            u8 = mask.astype(np.uint8)
            u8 = cv2.dilate(u8, ker) if noise_px > 0 else cv2.erode(u8, ker)
            mask = u8 > 0

        if int(np.count_nonzero(mask)) < 12:
            res.success = False
            res.error_code = "TARGET_NOT_FOUND"
            res.message = "추출된 마스크 픽셀이 너무 적습니다 (< 12 px)."
            goal_handle.abort()
            return res

        fb.stage = "BACKPROJECTING"
        fb.elapsed_s = float(time.monotonic() - t0)
        goal_handle.publish_feedback(fb)

        min_d = float(self.get_parameter("min_depth_m").value)
        max_d = float(self.get_parameter("max_depth_m").value)
        valid = mask & np.isfinite(depth_m) & (depth_m >= min_d) & (depth_m <= max_d)
        vs, us = np.nonzero(valid)
        if us.size < 8:
            res.success = False
            res.error_code = "TARGET_NOT_FOUND"
            res.message = "마스크 내 유효 깊이 점이 부족합니다 (< 8 pts)."
            goal_handle.abort()
            return res

        fx, cx, fy, cy = float(info_msg.k[0]), float(info_msg.k[2]), float(info_msg.k[4]), float(info_msg.k[5])
        zz = depth_m[vs, us].astype(np.float32)
        xx = (us.astype(np.float32) - cx) * zz / max(1e-6, fx)
        yy = (vs.astype(np.float32) - cy) * zz / max(1e-6, fy)
        pts_opt = np.column_stack([xx, yy, zz])

        sem_id = int(key[2])
        label_name = self.label_names.get(sem_id, f"gz_obj_{sem_id}")
        out_header = depth_msg.header if depth_msg.header.frame_id else labels_msg.header

        res.success = True
        res.error_code = ""
        res.message = f"GT instance ({int(key[0])},{int(key[1])},{int(key[2])}) {int(us.size)} pts"
        res.label = label_name
        res.score = 1.0
        res.mask = _make_mono8_mask(mask, out_header)
        res.target_cloud = _make_pointcloud2(pts_opt, out_header)
        self.get_logger().info(
            f"[SEG_GT] ({req.u},{req.v}) -> {label_name} key=({int(key[0])},{int(key[1])},{int(key[2])}) "
            f"px={int(np.count_nonzero(mask))} pts={int(us.size)} t={(time.monotonic()-t0)*1000:.1f}ms"
        )
        goal_handle.succeed()
        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GzSegGtNode()
    exe = MultiThreadedExecutor(num_threads=2)
    exe.add_node(node)
    try:
        exe.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
