"""웹캠을 쓰는 노드의 화면과 키보드. 창을 띄우지 않고, 앱(`gaze_app`)에 보여 줄 것을 보내고 앱이 누른 키를 받는다.

앱이 사라지면 로봇을 멈추고 끝낸다. "로봇 정지"는 받는 즉시 처리하지만 비상정지를 대신하지 않는다.
"""

from __future__ import annotations

import queue
import time

from cobot2_msgs.msg import GazeInput, GazeView
import cv2
from geometry_msgs.msg import Point, Vector3
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

VIEW, PICTURE, INPUT = "/cobot2/gaze_view", "/cobot2/gaze_picture/compressed", "/cobot2/gaze_input"
WEBCAM = "/cobot2/gaze_webcam/compressed"       # 얼굴이 나온다. 받는 앱이 있을 때만 보내고 저장하지 않는다
WEBCAM_S = 0.1                  # 웹캠 그림은 1초에 10장이면 된다
ARROWS = ("left", "up", "right", "down")
OLD_S = 0.5                     # 바쁠 때 눌린 키를 나중에 쓰지 않는다. 로봇이 뒤늦게 움직이지 않게
LOST_S = 2.0                    # 앱의 소식이 이만큼 끊기면 끝낸다
FIRST_S = 20.0                  # 앱의 첫 소식은 이만큼 기다린다
REACH_S = 3.0                   # 첫 그림을 보내기 전에 앱이 들을 준비가 되기를 이만큼 기다린다
LIVE_KEYS = (32, 27, ord("c"), ord("C"), ord("q"), ord("Q"))    # 실시간 화면에서 듣는 키


class AppScreen:
    """실시간 화면은 숫자(GazeView)를 보내 앱이 그리고, 질문과 안내는 그림으로 보낸다."""

    def __init__(self, node, robot=None, live=lambda: False):
        """robot: 앱이 멈출 수 있는 RobotLook. live(): 실시간 화면인지 (정해진 키만 듣는다)"""
        self.node, self.robot, self.live, self.inputs, self.clicks = node, robot, live, queue.Queue(), {}
        self.start, self.heard, self.lost, self.reached = time.monotonic(), None, False, False
        self.view = node.create_publisher(GazeView, VIEW, 5)
        self.picture = node.create_publisher(CompressedImage, PICTURE, 5)
        self.face, self.face_t = node.create_publisher(CompressedImage, WEBCAM, qos_profile_sensor_data), 0.0
        node.create_subscription(GazeInput, INPUT, self._got, 20)
        node.create_timer(0.2, self._watch)

    # ------------------------------------------------- 받는 스레드에서 ---
    def _stop(self):
        while not self.inputs.empty():                  # 멈추기 전에 누른 키가 다시 움직이지 않게
            self.inputs.get()
        if self.robot is not None:
            self.robot.stop()

    def _got(self, m):
        self.heard = time.monotonic()
        moving = self.robot is not None and self.robot.state == "moving"
        if m.kind == GazeInput.STOP or m.kind == GazeInput.KEY and moving:
            self._stop()
        elif m.kind != GazeInput.ALIVE:
            self.inputs.put((time.monotonic(), m))

    def _watch(self):
        now = time.monotonic()
        if not self.lost and (now - self.start > FIRST_S if self.heard is None else now - self.heard > LOST_S):
            self.lost = True
            self.node.get_logger().warning("앱이 사라져 멈추고 끝냅니다")
            self._stop()

    # ------------------------------------------------- 화면 스레드에서 ---
    def open(self, name, click=None):
        """name 그림에서 누른 곳을 click(x, y)로 받는다."""
        self.clicks[name] = click

    def close(self, name):
        self.clicks.pop(name, None)

    def show(self, name, picture):
        """그림 한 장. 웹캠 사진은 여기로 보내지 않는다(얼굴). webcam()만 쓴다."""
        end = time.monotonic() + REACH_S
        while not self.reached and time.monotonic() < end:
            self.reached = self.picture.get_subscription_count() > 0
            time.sleep(0.02)
        self.reached = True
        m = CompressedImage(format="jpeg")
        m.header.stamp, m.header.frame_id = self.node.get_clock().now().to_msg(), name
        m.data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        self.picture.publish(m)

    def webcam(self, draw):
        """웹캠 그림 한 장. draw(): 그림. 앱이 보고 있을 때만 그려서 보낸다."""
        now = time.monotonic()
        if now - self.face_t < WEBCAM_S or not self.face.get_subscription_count():
            return
        self.face_t = now
        m = CompressedImage(format="jpeg")
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.data = cv2.imencode(".jpg", draw(), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        self.face.publish(m)

    def tell(self, *, eye=None, way=None, spot=None, target=None, text=("", "info"), sure=None, asking=False):
        """실시간 화면 한 장. 길이는 mm로 받는다. spot: (종류, 위치), text: (글, 종류), sure: 확정한 위치, asking: 대답을 기다린다"""
        r = self.robot
        m = GazeView(face=eye is not None, text=text[0], level=text[1], asking=asking, target_id="" if target is None else str(target))
        m.header.stamp, m.header.frame_id = self.node.get_clock().now().to_msg(), "base_link"
        if eye is not None:
            m.eye_m, m.direction = metres(eye), Vector3(x=float(way[0]), y=float(way[1]), z=float(way[2]))
        if spot is not None:
            m.surface, m.hit_m = spot[0], metres(spot[1])
        if r is not None:
            m.robot, m.away = r.state if r.ready() else "starting", bool(r.away)
        if sure is not None:
            m.confirmed, m.confirmed_m = True, metres(sure)
        self.view.publish(m)

    def key(self, ms):
        if self.lost:
            raise KeyboardInterrupt
        try:
            t, m = self.inputs.get(timeout=max(ms, 1) / 1000)
        except queue.Empty:
            return -1, None
        if time.monotonic() - t > OLD_S:
            return -1, None
        live = self.live()
        if m.kind == GazeInput.CLICK:
            if self.clicks.get(m.picture):
                self.clicks[m.picture](m.x, m.y)
        elif m.kind == GazeInput.ARROW and not live and m.direction in ARROWS:
            return 0, m.direction
        elif m.kind == GazeInput.KEY and (not live or m.key in LIVE_KEYS):
            return m.key, None
        return -1, None


def metres(p):
    return Point(x=p[0] / 1000.0, y=p[1] / 1000.0, z=p[2] / 1000.0)
