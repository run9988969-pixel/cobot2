"""단발성 원격 세그멘테이션 정식 ROS 2 Action 서버 노드 (`/cobot2/segment_at_pixel`, `/cobot2/segment_all`).

설계 원칙:
  - Goal ID 기반 1:1 요청-응답, Cancel, 단계별 Feedback(`ENCODING -> SEGMENTING -> BACKPROJECTING`) 지원.
  - Goal의 `rgb.data`가 있으면 요청 시점 스냅샷을 1:1 그대로 분할하고,
    비어 있을 때(예: CLI 수동 호출)만 서버가 구독 중인 최신 동기 RGB-D 캐시를 사용합니다.
  - 추론 백엔드(`mock` / `sam2` / `yoloe`)는 순수 Python 모듈 `segment_backends.py`로 분리합니다.
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField

from cobot2_msgs.action import SegmentAll, SegmentAtPixel

from .segment_backends import (
    SegmentRequest,
    backproject_mask_to_cloud_xyz,
    create_segment_backend,
)


def _decode_rgb_image(msg: Image) -> np.ndarray:
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    enc = msg.encoding.lower()
    if enc == "rgb8":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if enc == "bgr8":
        return arr.copy()
    return arr[:, :, :3].copy()


def _decode_depth_m(msg: Image) -> np.ndarray:
    enc = msg.encoding.lower()
    if enc in ("16uc1", "mono16"):
        return np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32) * 1e-3
    if enc == "32fc1":
        return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
    raise ValueError(f"지원하지 않는 depth 인코딩: {msg.encoding}")


def _intrinsics_from_info(info: CameraInfo) -> Optional[Tuple[float, float, float, float]]:
    if info.k[0] <= 1e-6 or info.k[4] <= 1e-6:
        return None
    return (float(info.k[0]), float(info.k[4]), float(info.k[2]), float(info.k[5]))


def _xyz_to_pointcloud2(pts_xyz: np.ndarray, header) -> PointCloud2:
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(pts_xyz.shape[0])
    msg.is_dense = True
    msg.is_bigendian = False
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.data = pts_xyz.astype(np.float32, copy=False).tobytes()
    return msg


def _mask_to_mono8_msg(mask_u8: np.ndarray, header) -> Image:
    msg = Image()
    msg.header = header
    msg.height = int(mask_u8.shape[0])
    msg.width = int(mask_u8.shape[1])
    msg.encoding = "mono8"
    msg.is_bigendian = 0
    msg.step = msg.width
    msg.data = mask_u8.astype(np.uint8, copy=False).tobytes()
    return msg


class SegmentActionServerNode(Node):
    """단발성 원격 세그멘테이션 정식 Action 서버."""

    def __init__(self, *, parameter_overrides=None) -> None:
        super().__init__("segment_action_server_node", parameter_overrides=parameter_overrides)

        self.declare_parameter("backend", "mock")
        self.declare_parameter("model_path", "")
        self.declare_parameter("device", "cuda:0")
        self.declare_parameter("conf", 0.25)
        self.declare_parameter("mock_delay_s", 0.0)
        self.declare_parameter("action_name", "/cobot2/segment_at_pixel")
        self.declare_parameter("all_action_name", "/cobot2/segment_all")
        # 2PC Wi-Fi 환경에서 무압축 카메라 상시 유입으로 Action RTT가 폭증하지 않도록 기본 비활성(스냅샷 전용)
        self.declare_parameter("subscribe_latest_topics", False)
        self.declare_parameter("rgb_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("erode_px", 2)
        self.declare_parameter("min_depth_m", 0.12)
        self.declare_parameter("max_depth_m", 3.5)

        backend_name = str(self.get_parameter("backend").value)
        model_path = str(self.get_parameter("model_path").value)
        device = str(self.get_parameter("device").value)
        conf = float(self.get_parameter("conf").value)
        mock_delay_s = float(self.get_parameter("mock_delay_s").value)
        action_name = str(self.get_parameter("action_name").value)
        all_action_name = str(self.get_parameter("all_action_name").value)

        self._erode_px = max(0, int(self.get_parameter("erode_px").value))
        self._min_depth_m = float(self.get_parameter("min_depth_m").value)
        self._max_depth_m = float(self.get_parameter("max_depth_m").value)

        self._backend = create_segment_backend(
            backend_name,
            model_path=model_path,
            device=device,
            conf=conf,
            mock_delay_s=mock_delay_s,
        )

        self._lock = threading.Lock()
        self._latest_rgb: Optional[Image] = None
        self._latest_depth: Optional[Image] = None
        self._latest_info: Optional[CameraInfo] = None

        self._cb_sub = MutuallyExclusiveCallbackGroup()
        # Action execute_callback 실행 중에도 cancel_callback이 즉시 처리되도록 ReentrantCallbackGroup 사용
        self._cb_act = ReentrantCallbackGroup()
        # 추론 백엔드(GPU 등)는 동시 실행 경합을 막기 위해 직렬화하되 취소 콜백은 차단하지 않음
        self._infer_lock = threading.Lock()

        self._subscribe_latest = bool(self.get_parameter("subscribe_latest_topics").value)
        if self._subscribe_latest:
            self.create_subscription(
                Image, str(self.get_parameter("rgb_topic").value), self._on_rgb, qos_profile_sensor_data, callback_group=self._cb_sub
            )
            self.create_subscription(
                Image, str(self.get_parameter("depth_topic").value), self._on_depth, qos_profile_sensor_data, callback_group=self._cb_sub
            )
            self.create_subscription(
                CameraInfo, str(self.get_parameter("camera_info_topic").value), self._on_info, qos_profile_sensor_data, callback_group=self._cb_sub
            )

        self._server = ActionServer(
            self,
            SegmentAtPixel,
            action_name,
            execute_callback=self._execute_cb,
            goal_callback=self._goal_cb,
            cancel_callback=self._cancel_cb,
            callback_group=self._cb_act,
        )
        self._all_server = ActionServer(
            self,
            SegmentAll,
            all_action_name,
            execute_callback=self._execute_all_cb,
            goal_callback=self._goal_cb,
            cancel_callback=self._cancel_cb,
            callback_group=self._cb_act,
        )
        self.get_logger().info(
            f"SegmentActionServerNode ready | action={action_name}, {all_action_name} | backend={backend_name} "
            f"| device={device} | latest_sub={'ON' if self._subscribe_latest else 'OFF (스냅샷 전용)'}"
        )

    def _on_rgb(self, msg: Image) -> None:
        with self._lock:
            self._latest_rgb = msg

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

    def _execute_cb(self, goal_handle) -> SegmentAtPixel.Result:
        t0 = time.monotonic()
        req = goal_handle.request
        res = SegmentAtPixel.Result()
        fb = SegmentAtPixel.Feedback()

        def _publish_fb(stage: str) -> None:
            fb.stage = stage
            fb.elapsed_s = float(time.monotonic() - t0)
            goal_handle.publish_feedback(fb)

        _publish_fb("ENCODING")
        if req.rgb.data:
            rgb_msg = req.rgb
            depth_msg = req.depth if req.depth.data else None
            info_msg = req.camera_info if req.camera_info.k[0] > 1e-6 else None
        else:
            # Goal에 스냅샷이 비어 있을 때만 서버 최신 동기 캐시 사용
            with self._lock:
                rgb_msg = self._latest_rgb
                depth_msg = self._latest_depth
                info_msg = self._latest_info

        if rgb_msg is None or not rgb_msg.data:
            res.success = False
            res.error_code = "NO_FRAME"
            res.message = "사용 가능한 RGB 영상이 없습니다."
            goal_handle.abort()
            return res

        if goal_handle.is_cancel_requested:
            res.success = False
            res.error_code = "CANCELED"
            res.message = "인코딩 단계에서 취소되었습니다."
            goal_handle.canceled()
            return res

        try:
            rgb_bgr = _decode_rgb_image(rgb_msg)
            depth_m = _decode_depth_m(depth_msg) if depth_msg is not None and depth_msg.data else None
            intr = _intrinsics_from_info(info_msg) if info_msg is not None else None
        except Exception as exc:
            res.success = False
            res.error_code = "BACKEND_ERROR"
            res.message = f"영상 디코딩 실패: {exc}"
            goal_handle.abort()
            return res

        _publish_fb("SEGMENTING")
        # 취소 요청이 이미 들어왔다면 추론 락 대기 없이 즉시 종료
        while not self._infer_lock.acquire(timeout=0.05):
            if goal_handle.is_cancel_requested:
                res.success = False
                res.error_code = "CANCELED"
                res.message = "추론 대기 중 요청이 취소되었습니다."
                goal_handle.canceled()
                return res
        try:
            if goal_handle.is_cancel_requested:
                res.success = False
                res.error_code = "CANCELED"
                res.message = "추론 시작 전 요청이 취소되었습니다."
                goal_handle.canceled()
                return res
            out = self._backend.segment(
                SegmentRequest(
                    rgb_bgr=rgb_bgr,
                    u=int(req.u),
                    v=int(req.v),
                    mode=str(req.mode or "point_prompt").strip().lower(),
                    class_hint=str(req.class_hint or ""),
                ),
                is_canceled=lambda: bool(goal_handle.is_cancel_requested),
            )
        except Exception as exc:
            res.success = False
            res.error_code = "BACKEND_ERROR"
            res.message = f"세그멘테이션 백엔드 오류: {exc}"
            goal_handle.abort()
            return res
        finally:
            self._infer_lock.release()

        if goal_handle.is_cancel_requested or out.error_code == "CANCELED":
            res.success = False
            res.error_code = "CANCELED"
            res.message = out.message or "요청이 취소되었습니다."
            goal_handle.canceled()
            return res

        if not out.success:
            res.success = False
            res.error_code = out.error_code or "TARGET_NOT_FOUND"
            res.message = out.message
            goal_handle.abort()
            return res

        _publish_fb("BACKPROJECTING")
        out_header = rgb_msg.header
        res.mask = _mask_to_mono8_msg(out.mask, out_header)
        if depth_m is not None and intr is not None:
            pts_xyz = backproject_mask_to_cloud_xyz(
                out.mask,
                depth_m,
                intr,
                erode_px=self._erode_px,
                min_depth_m=self._min_depth_m,
                max_depth_m=self._max_depth_m,
            )
            res.target_cloud = _xyz_to_pointcloud2(pts_xyz, out_header)
        else:
            res.target_cloud = _xyz_to_pointcloud2(np.zeros((0, 3), dtype=np.float32), out_header)

        res.success = True
        res.error_code = ""
        res.label = out.label
        res.score = float(out.score)
        res.message = out.message
        goal_handle.succeed()
        return res

    def _execute_all_cb(self, goal_handle) -> SegmentAll.Result:
        """사진 한 장의 물체 후보를 모두 나누기. 추론은 segment_at_pixel과 같은 락으로 차례대로 처리한다."""
        t0 = time.monotonic()
        rgb_msg = goal_handle.request.rgb
        res = SegmentAll.Result()

        def _publish_fb(stage: str) -> None:
            goal_handle.publish_feedback(SegmentAll.Feedback(stage=stage, elapsed_s=float(time.monotonic() - t0)))

        def _fail(code: str, message: str) -> SegmentAll.Result:
            res.success, res.error_code, res.message = False, code, message
            goal_handle.canceled() if code == "CANCELED" else goal_handle.abort()
            return res

        _publish_fb("ENCODING")
        if not rgb_msg.data:
            return _fail("NO_FRAME", "Goal에 RGB 스냅샷이 없습니다.")
        try:
            rgb_bgr = _decode_rgb_image(rgb_msg)
        except Exception as exc:
            return _fail("BACKEND_ERROR", f"영상 디코딩 실패: {exc}")

        _publish_fb("SEGMENTING")
        while not self._infer_lock.acquire(timeout=0.05):
            if goal_handle.is_cancel_requested:
                return _fail("CANCELED", "추론 대기 중 요청이 취소되었습니다.")
        try:
            masks = [] if goal_handle.is_cancel_requested else self._backend.segment_all(
                rgb_bgr, is_canceled=lambda: bool(goal_handle.is_cancel_requested)
            )
        except Exception as exc:
            return _fail("BACKEND_ERROR", f"세그멘테이션 백엔드 오류: {exc}")
        finally:
            self._infer_lock.release()

        if goal_handle.is_cancel_requested:
            return _fail("CANCELED", "요청이 취소되었습니다.")
        if not masks:
            return _fail("TARGET_NOT_FOUND", "나눌 수 있는 물체를 찾지 못했습니다.")
        for mask in masks:
            png = CompressedImage(header=rgb_msg.header, format="mono8; png compressed mono8")
            png.data = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
            res.masks.append(png)
        res.success = True
        res.message = f"조각 {len(masks)}개"
        goal_handle.succeed()
        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SegmentActionServerNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
