"""캘리브레이션 창과 ROS를 잇는 부분: `scan_node`에 일을 시키고, 로봇 카메라 화면을 받는다. 로봇에 직접 명령하지 않는다."""

from __future__ import annotations

import threading
import time

from cobot2_msgs.action import RunScan
from cobot2_msgs.msg import GazeRequest
from PyQt5 import QtCore
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

ACTION, FACE_VIEW, REQUEST = "/cobot2/run_scan", "/cobot2/scan_view/compressed", "/cobot2/gaze_request"
OLD_S = 2.0                     # 이보다 오래된 부탁은 버린다
SETUP = {GazeRequest.SETUP_MAP: "map", GazeRequest.SETUP_GAZE: "eyes", GazeRequest.SETUP_SKIP: "no"}
PERIOD = 0.1                    # 로봇 카메라 화면은 1초에 10장이면 된다


class ScanLink(QtCore.QObject):
    """신호는 모두 창의 스레드에서 받는다."""

    feedback, ended = QtCore.pyqtSignal(object), QtCore.pyqtSignal(object)     # RunScan.Feedback, RunScan.Result (None = 받지 않음)
    camera, face, said = QtCore.pyqtSignal(bytes), QtCore.pyqtSignal(bytes), QtCore.pyqtSignal(str)
    asked_live, asked_setup = QtCore.pyqtSignal(), QtCore.pyqtSignal(str)      # asked_setup: map, eyes, no

    def __init__(self, name="gaze_app", **kwargs):
        super().__init__()
        self.node = Node(name, **kwargs)
        self.client = ActionClient(self.node, RunScan, ACTION)
        self.node.create_subscription(CompressedImage, FACE_VIEW, lambda m: self.face.emit(bytes(m.data)), 1)
        self.node.create_subscription(GazeRequest, REQUEST, self._on_request, 10)
        self.topic = self.node.declare_parameter("color_topic", "/camera/color/image_raw/compressed").value
        self.watchers, self.sub, self.last, self.handle, self.cancelled = set(), None, 0.0, None, False
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except ExternalShutdownException:
            pass

    # ------------------------------------------------------------ 상태 ---
    def scan_ready(self):
        return self.client.server_is_ready()

    def camera_on(self):
        return self.node.count_publishers(self.topic) > 0

    def running(self, names):
        """names 중 켜져 있는 노드"""
        on = set(self.node.get_node_names())
        return [n for n in names if n in on]

    def watch_camera(self, on, who="calibration"):
        """who: 보는 곳. 한 곳이라도 보고 있으면 받는다."""
        (self.watchers.add if on else self.watchers.discard)(who)
        on = bool(self.watchers)
        if on and self.sub is None:
            self.sub = self.node.create_subscription(CompressedImage, self.topic, self._on_camera, qos_profile_sensor_data)
        elif not on and self.sub is not None:
            sub, self.sub = self.sub, None
            self.node.destroy_subscription(sub)

    def _on_camera(self, m):
        if time.monotonic() - self.last >= PERIOD:
            self.last = time.monotonic()
            self.camera.emit(bytes(m.data))

    def _on_request(self, m):
        """"헬로 로키"와, 먼저 설정할 것이 있는지 물은 데 대한 답. 다른 요청은 시선 화면이 받는다."""
        if abs(time.time() - m.header.stamp.sec - m.header.stamp.nanosec / 1e9) >= OLD_S:
            return
        if m.action == GazeRequest.OPEN:
            self.asked_live.emit()
        elif m.action in SETUP:
            self.asked_setup.emit(SETUP[m.action])

    # -------------------------------------------------------------- 일 ---
    def send(self, job, **more):
        self.handle, self.cancelled = None, False
        goal = RunScan.Goal(job=job, **more)
        self.said.emit(f"\n요청: {['검사', '스캔', '시작 자세로', '웹캠 위치 다시 계산', '전선 기억', '맵 넓히기 검사', '찍으며 맵 넓히기'][job]} {', '.join(goal.parts)}{goal.session}")
        self.client.send_goal_async(goal, feedback_callback=lambda m: self.feedback.emit(m.feedback)).add_done_callback(self._sent)

    def _sent(self, future):
        handle = future.result()
        if not handle.accepted:
            self.ended.emit(None)
            return
        self.handle = handle
        if self.cancelled:                              # 받아들여지기 전에 정지를 눌렀다
            handle.cancel_goal_async()
        handle.get_result_async().add_done_callback(lambda f: self.ended.emit(f.result().result))

    def cancel(self):
        self.cancelled = True
        if self.handle is not None:
            self.handle.cancel_goal_async()

    def close(self):
        self.executor.shutdown()
        self.thread.join(timeout=2.0)
        self.node.destroy_node()
