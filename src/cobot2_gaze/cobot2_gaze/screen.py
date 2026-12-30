"""시선 노드의 화면과 키보드. 자기 창(WindowScreen)을 쓰거나, 앱(`gaze_app`)에 보여 줄 것을 보내고 키를 받는다(AppScreen).

앱은 다른 프로그램이다. 앱이 사라지면 로봇을 멈추고 끝낸다. "로봇 정지"는 받는 즉시 처리하지만 비상정지를 대신하지 않는다.
"""

from __future__ import annotations

import queue
import time

from cobot2_msgs.msg import GazeInput, GazeView
import cv2
from geometry_msgs.msg import Point, Vector3
from sensor_msgs.msg import CompressedImage

VIEW, PICTURE, INPUT = "/cobot2/gaze_view", "/cobot2/gaze_picture/compressed", "/cobot2/gaze_input"
ARROWS = {65361: "left", 65362: "up", 65363: "right", 65364: "down"}
OLD_S = 0.5                     # 바쁠 때 눌린 키를 나중에 쓰지 않는다. 로봇이 뒤늦게 움직이지 않게
LOST_S = 2.0                    # 앱의 소식이 이만큼 끊기면 끝낸다
FIRST_S = 20.0                  # 앱의 첫 소식은 이만큼 기다린다
LIVE_KEYS = (32, 27, ord("c"), ord("C"), ord("q"), ord("Q"))    # 앱의 실시간 화면에서 듣는 키. 조절 키는 잘못 누르기 쉬워 받지 않는다


def read_key(ms):
    """(누른 글자의 번호 또는 -1, 방향키 이름 또는 None). NumLock 같은 표시는 뺀다."""
    key = cv2.waitKeyEx(ms)
    if key == -1:
        return -1, None
    arrow = ARROWS.get(key & 0xFFFF)
    return (key & 0xFFFF if arrow else key & 0xFF), arrow


class WindowScreen:
    """OpenCV 창"""

    def open(self, name, title, size=None, click=None):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        if size:
            cv2.resizeWindow(name, *size)
        cv2.setWindowTitle(name, title)
        if click:
            cv2.setMouseCallback(name, lambda e, x, y, *_: click(x, y) if e == cv2.EVENT_LBUTTONDOWN else None)

    def close(self, name):
        cv2.destroyWindow(name)

    def show(self, name, picture):
        cv2.imshow(name, picture)

    def key(self, ms):
        return read_key(ms)


class AppScreen:
    """앱과 토픽으로 잇는다. 실시간 화면은 그림 대신 숫자(GazeView)를 보내고 앱이 그린다."""

    def __init__(self, node):
        self.node, self.inputs, self.clicks = node, queue.Queue(), {}
        self.start, self.heard, self.lost = time.monotonic(), None, False
        self.view = node.create_publisher(GazeView, VIEW, 5)
        self.picture = node.create_publisher(CompressedImage, PICTURE, 5)
        node.create_subscription(GazeInput, INPUT, self._got, 20)
        node.create_timer(0.2, self._watch)

    # ------------------------------------------------- 받는 스레드에서 ---
    def _stop(self):
        while not self.inputs.empty():                  # 멈추기 전에 누른 키가 다시 움직이지 않게
            self.inputs.get()
        if self.node.robot is not None:
            self.node.robot.stop()

    def _got(self, m):
        self.heard = time.monotonic()
        moving = self.node.robot is not None and self.node.robot.state == "moving"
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
    def open(self, name, title, size=None, click=None):
        self.clicks[name] = click

    def close(self, name):
        self.clicks.pop(name, None)

    def show(self, name, picture):
        """picture가 None이면 실시간 화면이고, 이미 tell()로 보냈다."""
        if picture is None:
            return
        m = CompressedImage(format="jpeg")
        m.header.stamp, m.header.frame_id = self.node.get_clock().now().to_msg(), name
        m.data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        self.picture.publish(m)

    def tell(self, *, eye=None, way=None, spot=None, target=None, text=("", "info"), sure=None):
        """실시간 화면 한 장. 길이는 mm로 받는다. spot: (종류, 위치), text: (글, 종류), sure: 확정한 위치"""
        r = self.node.robot
        m = GazeView(face=eye is not None, text=text[0], level=text[1], target_id="" if target is None else str(target))
        m.header.stamp, m.header.frame_id = self.node.get_clock().now().to_msg(), "base_link"
        m.asking = self.node.flow is not None and self.node.flow.phase in ("near", "stopped", "end")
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
        node = self.node
        live = node.question is None and node.lens is None and node.flow is None
        if m.kind == GazeInput.CLICK:
            if self.clicks.get(m.picture):
                self.clicks[m.picture](m.x, m.y)
        elif m.kind == GazeInput.ARROW and not live and m.direction in ARROWS.values():
            return 0, m.direction
        elif m.kind == GazeInput.KEY and (not live or m.key in LIVE_KEYS):
            return m.key, None
        return -1, None


def metres(p):
    return Point(x=p[0] / 1000.0, y=p[1] / 1000.0, z=p[2] / 1000.0)
