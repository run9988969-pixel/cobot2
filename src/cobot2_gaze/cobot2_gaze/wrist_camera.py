"""손목 카메라의 사진, 깊이와 그때의 로봇 위치를 함께 받는 ROS 부분. 구독만 하고 로봇에 명령하지 않는다."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, CompressedImage
import tf2_ros

from .wrist_photo import WristPhoto

BASE, TOOL = "base_link", "tool0"
STILL_NS = 300_000_000          # 사진을 찍기 전 이만큼 팔이 멈춰 있어야 한다
LATE_NS = 200_000_000           # 로봇 위치가 사진보다 이만큼 늦으면 끊긴 것으로 본다
STOPPED_S = 1.0
WHY = [("no camera", "로봇 카메라가 꺼져 있습니다"), ("camera", "로봇 카메라 영상이 멈췄습니다"),
       ("robot pose", "로봇 위치를 받지 못하고 있습니다. 브링업을 확인하세요"), ("arm is moving", "로봇이 움직이는 중입니다. 멈춘 뒤 다시 하세요")]
DEPTHS = 5                      # 깊이는 잡음이 많아 여러 장의 중간값을 쓴다


class NoPicture(RuntimeError):
    """지금은 사진을 쓸 수 없다. 글은 이유."""


def in_words(why):
    return next((k for w, k in WHY if w in why), why)


def stamp_ns(msg) -> int:
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def decode(msg, skip=0, flag=cv2.IMREAD_COLOR):
    img = cv2.imdecode(np.frombuffer(bytes(msg.data)[skip:], np.uint8), flag)
    if img is None:
        raise NoPicture("camera picture is broken")
    return img


def decode_depth(msg):
    return decode(msg, 12, cv2.IMREAD_UNCHANGED)        # compressedDepth: PNG 앞에 12바이트 머리글이 있다


class WristCamera:
    def __init__(self, node, T_tool0_camera, *, pictures=True):
        """pictures=False면 카메라 정보와 로봇 위치만 받는다."""
        self.node, self.mount = node, np.asarray(T_tool0_camera, float)
        self.color, self.info, self.depths = None, None, deque(maxlen=DEPTHS)
        self.buffer = tf2_ros.Buffer(node=node)
        self.listener = tf2_ros.TransformListener(self.buffer, node)
        names = {k: node.declare_parameter(k, v).value for k, v in dict(
            color_topic="/camera/color/image_raw/compressed", depth_topic="/camera/aligned_depth_to_color/image_raw/compressedDepth",
            camera_info_topic="/camera/aligned_depth_to_color/camera_info").items()}
        node.create_subscription(CameraInfo, names["camera_info_topic"], lambda m: setattr(self, "info", m), qos_profile_sensor_data)
        if pictures:
            node.create_subscription(CompressedImage, names["color_topic"], lambda m: setattr(self, "color", m), qos_profile_sensor_data)
            node.create_subscription(CompressedImage, names["depth_topic"], lambda m: self.depths.append(m), qos_profile_sensor_data)

    def fresh(self, msg, what):
        if msg is None:
            raise NoPicture(f"no camera {what} yet")
        if self.node.get_clock().now().nanoseconds - stamp_ns(msg) > STOPPED_S * 1e9:
            raise NoPicture(f"camera {what} stopped")
        return msg

    def _tool0(self, t_ns):
        tr = self.buffer.lookup_transform(BASE, TOOL, Time(nanoseconds=int(t_ns))).transform
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w]).as_matrix()
        T[:3, 3] = [1000 * tr.translation.x, 1000 * tr.translation.y, 1000 * tr.translation.z]
        return T

    def pose(self, t_ns, before_ns=STILL_NS):
        """(그때 카메라의 위치 4x4, 그 전 before_ns 동안 팔이 움직였는지)"""
        try:
            newest = self.buffer.get_latest_common_time(BASE, TOOL).nanoseconds
            if t_ns - newest > LATE_NS:
                raise NoPicture("robot pose stopped")
            at = min(t_ns, newest)
            A, B = self._tool0(at), self._tool0(at - before_ns)
        except tf2_ros.TransformException as e:
            raise NoPicture(f"no robot pose: {str(e)[:90]}") from e
        D = np.linalg.inv(A) @ B
        turn = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
        return A @ self.mount, bool(np.linalg.norm(D[:3, 3]) > 1.0 or turn > 0.15)

    def tool0(self):
        """지금 손목(tool0)의 위치 4x4"""
        try:
            newest = self.buffer.get_latest_common_time(BASE, TOOL).nanoseconds
            if self.node.get_clock().now().nanoseconds - newest > LATE_NS + 300_000_000:
                raise NoPicture("robot pose stopped")
            return self._tool0(newest)
        except tf2_ros.TransformException as e:
            raise NoPicture(f"no robot pose: {str(e)[:90]}") from e

    def intrinsics(self):
        return np.array(self.fresh(self.info, "info").k).reshape(3, 3)

    def glance(self):
        """(지금 화면, 카메라의 위치 4x4). 팔이 움직이고 있어도 된다."""
        color = self.fresh(self.color, "picture")
        return decode(color), self.pose(stamp_ns(color))[0]

    def depth_now(self):
        """(가장 새 깊이, K, 그때 카메라의 위치). 팔이 움직이는 동안 길을 살필 때 쓴다."""
        last = self.fresh(self.depths[-1] if self.depths else None, "depth")
        return decode_depth(last), self.intrinsics(), self.pose(stamp_ns(last))[0]

    def photo(self) -> WristPhoto:
        """팔이 멈춘 지금 자리의 사진."""
        color, last = self.fresh(self.color, "picture"), self.fresh(self.depths[-1] if self.depths else None, "depth")
        t = stamp_ns(last)
        used = [d for d in list(self.depths) if 0 <= t - stamp_ns(d) < 10**9]
        first = min(stamp_ns(color), *(stamp_ns(d) for d in used))
        T, moving = self.pose(max(t, stamp_ns(color)), STILL_NS + max(t, stamp_ns(color)) - first)
        if moving:
            raise NoPicture("arm is moving")
        image, stack = decode(color), np.stack([decode_depth(d) for d in used]).astype(np.float32)
        if stack.shape[1:] != image.shape[:2]:
            raise NoPicture("depth and picture differ in size")
        stack[stack == 0] = np.nan
        known = np.isfinite(stack).any(axis=0)
        depth = np.zeros(image.shape[:2], np.float32)
        depth[known] = np.nanmedian(stack[:, known], axis=0)
        return WristPhoto(image, depth, self.intrinsics(), T, stamp_ns(color) / 1e9)
