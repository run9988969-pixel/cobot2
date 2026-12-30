"""말로 하는 요청(`/cobot2/gaze_request`)을 받고 지금 상태(`/cobot2/gaze_status`)를 알린다.

말을 알아듣고 묻는 일은 음성 노드가 한다. 여기서는 요청을 화면 쪽에 넘기고, 멈추라는 요청만 받는 즉시 처리한다.
"""

from __future__ import annotations

from collections import deque
import queue
import time

from cobot2_msgs.msg import GazeRequest, GazeStatus

REQUEST, STATUS = "/cobot2/gaze_request", "/cobot2/gaze_status"
OLD_S = 2.0                     # 이보다 오래된 요청은 버린다. 로봇이 뒤늦게 움직이지 않게
BACK_S = 8.0                    # 문장을 알아듣는 데 몇 초가 걸리므로 시선을 이만큼 기억한다
SPAN = (-0.5, 0.4)              # 말하기 시작한 때를 중심으로 쓰는 시선 (초)
EVERY_S = 0.5


class VoiceLink:
    def __init__(self, node, stop):
        """stop(): 로봇 멈추기. 화면이 무엇을 하든 받는 스레드에서 바로 부른다."""
        self.node, self.stop = node, stop
        self.stops = 0
        self.requests, self.past = queue.Queue(), deque()
        self.want, self.homing = None, False        # (시각, 시선): 기다리는 자세로 돌아온 뒤 볼 곳. homing: 돌아가라고 말했다
        self.result_id, self.result = 0, ""
        self.told, self.t = None, 0.0
        self.pub = node.create_publisher(GazeStatus, STATUS, 10)
        node.create_subscription(GazeRequest, REQUEST, self._got, 10)

    def _got(self, m):
        old = abs(time.time() - seconds(m.header.stamp)) > OLD_S
        if m.action == GazeRequest.STOP:
            if old:
                self.node.get_logger().warning("멈추라는 말이 늦게 왔습니다. 그래도 멈춥니다")
            self.stops += 1
            while not self.requests.empty():
                self.requests.get()
            self.stop()
        elif m.action == GazeRequest.OPEN:
            pass                                        # 이미 켜져 있다
        elif old:
            self.node.get_logger().warning("오래된 음성 요청을 버렸습니다. 두 컴퓨터의 시계가 다르면 늘 버려집니다")
        else:
            self.requests.put((time.time(), m))

    def take(self):
        """가장 먼저 온 요청, 없으면 None"""
        while not self.requests.empty():
            t, m = self.requests.get()
            if time.time() - t < OLD_S:
                return m
        return None

    def forget(self):
        """멈춘 뒤에는 앞서 말한 것을 이어서 하지 않는다."""
        self.want, self.homing = None, False

    def seen(self, look, way):
        self.past.append((look, way))
        while look.t - self.past[0][0].t > BACK_S:
            self.past.popleft()

    def looks_at(self, heard):
        t = seconds(heard)
        return [x for x in self.past if SPAN[0] <= x[0].t - t <= SPAN[1]]

    def finished(self, result):
        self.result_id, self.result = self.result_id + 1, result

    def report(self, stage, number=0, count=0, problem="", note=""):
        d = dict(stage=stage, number=number, count=count, problem=problem, note=note, result_id=self.result_id, result=self.result)
        if d == self.told and time.time() - self.t < EVERY_S:
            return
        self.told, self.t = d, time.time()
        m = GazeStatus(**d)
        m.header.stamp = self.node.get_clock().now().to_msg()
        self.pub.publish(m)


def seconds(t):
    return t.sec + t.nanosec / 1e9
