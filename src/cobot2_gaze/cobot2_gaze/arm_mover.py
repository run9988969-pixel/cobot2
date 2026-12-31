"""로봇 이동을 `cobot2_control`의 작업 실행기에 부탁하는 ROS 부분. 로봇 제어기에는 직접 명령하지 않는다.

이동은 `/cobot2/manual_move`(관절 이동은 move_joints, 직선 이동은 jog), 정지는 `/cobot2/emergency_stop`과 이동 취소로 한다.
"""

from __future__ import annotations

import time

from cobot2_msgs.action import ManualMove
from cobot2_msgs.msg import ArmTelemetry
import numpy as np
from rclpy.action import ActionClient
from std_srvs.srv import Trigger

from .look_plan import Refused

TELEMETRY = "/cobot2/telemetry"
OLD_S = 1.0                     # 상태 보고가 이만큼 끊기면 작업 실행기가 멈춘 것으로 본다
ACCEPT_S, STOP_S = 3.0, 5.0
REPEAT_S = 0.2                  # 정지가 확인될 때까지 이 간격으로 다시 보낸다
ARRIVED_DEG, SETTLE_S = 1.0, 1.5
LINE_DEG = 3.0                  # 직선 이동은 위치로 가므로 계산한 관절 각도와 조금 다르다


class Stopped(Refused):
    """움직이다가 멈췄다."""


class ArmMover:
    def __init__(self, node):
        self.node, self.last = node, None               # last: (받은 시각, ArmTelemetry)
        node.create_subscription(ArmTelemetry, TELEMETRY, lambda m: setattr(self, "last", (time.monotonic(), m)), 10)
        self.client = ActionClient(node, ManualMove, "/cobot2/manual_move")
        self.stopper = node.create_client(Trigger, "/cobot2/emergency_stop")

    def _telemetry(self):
        last = self.last
        if last is None or time.monotonic() - last[0] > OLD_S:
            raise Refused("작업 실행기(cobot2_task_executor)가 꺼져 있거나 응답하지 않습니다")
        return last[1]

    def joints(self):
        return [float(v) for v in self._telemetry().joint_positions_deg]

    def check_free(self):
        """지금 우리가 움직여도 되는지. 안 되면 Refused"""
        m = self._telemetry()
        if self.node.count_publishers(TELEMETRY) > 1:
            raise Refused("작업 실행기가 두 개 켜져 있습니다. 하나만 남기세요")
        if m.busy:
            raise Refused("다른 작업(HMI 등)이 로봇을 쓰는 중입니다. 끝난 뒤 다시 하세요")
        if m.holding_object:
            raise Refused("그리퍼가 물건을 잡고 있습니다. 내려놓은 뒤 다시 하세요")

    def move(self, joints, speed, stop):
        """관절 이동. 도착할 때까지 기다린다. stop()은 멈춰야 할 이유(없으면 "")이고, 이유가 생기면 로봇을 세우고 Stopped"""
        swing = float(np.abs(np.subtract(joints, self.joints())).max())
        goal = ManualMove.Goal(command_type="move_joints", target_joints_deg=[float(v) for v in joints], joint_speed_deg_s=float(speed), force_guard=True)
        self._send(goal, swing / speed, stop)
        self._settle(joints, ARRIVED_DEG)

    def slide(self, move, joints, speed, stop):
        """지금 자리에서 손의 방향은 그대로 두고 move(mm)만큼 직선 이동. joints: 도착할 관절 각도, speed: mm/s. 나머지는 move()와 같다."""
        goal = ManualMove.Goal(command_type="jog", frame_id="base_link", delta_xyz_m=[float(v) / 1000 for v in move], speed_m_s=float(speed) / 1000, force_guard=True)
        self._send(goal, float(np.linalg.norm(move)) / speed, stop)
        self._settle(joints, LINE_DEG)

    def _send(self, goal, seconds, stop):
        self.check_free()
        if not self.client.server_is_ready():
            raise Refused("작업 실행기가 이동을 받지 않습니다 (/cobot2/manual_move)")
        if stop():
            raise Stopped(stop())
        sent = self.client.send_goal_async(goal)
        self._wait(sent, ACCEPT_S, stop, sent)
        if not sent.result().accepted:
            raise Refused("다른 작업(HMI 등)이 로봇을 쓰는 중입니다. 끝난 뒤 다시 하세요")
        result = sent.result().get_result_async()
        self._wait(result, seconds * 2 + 20, stop, sent, result)
        r = result.result().result
        if not r.success:
            if r.error_code == "BUSY":
                raise Refused("다른 작업(HMI 등)이 로봇을 쓰는 중입니다. 끝난 뒤 다시 하세요")
            raise Stopped(f"작업 실행기가 이동을 끝냈습니다: {r.message or r.error_code}")

    def _settle(self, joints, most):
        """상태 보고는 이동이 끝난 것보다 조금 늦다. 끝난 뒤의 보고를 보고 도착을 확인한다."""
        done = time.monotonic()
        while True:
            m, late = self._telemetry(), time.monotonic() - done > SETTLE_S
            left = float(np.abs(np.subtract(joints, m.joint_positions_deg)).max())
            if left <= most and (late or self.last[0] > done + 0.1 and not m.busy):
                return
            if late:
                raise Stopped(f"목표까지 {left:.1f}도 남기고 멈췄습니다")
            time.sleep(0.02)

    def _freed(self):
        """멈춘 뒤의 상태 보고가 올 때까지 잠깐 기다린다. 안 그러면 바로 다시 움직일 때 "쓰는 중"으로 잘못 거절한다."""
        done = time.monotonic()
        while time.monotonic() - done < SETTLE_S and not (self.last[0] > done and not self.last[1].busy):
            time.sleep(0.01)

    def _wait(self, future, seconds, stop, sent, result=None):
        """끝날 때까지 기다린다. 멈추라고 하거나 오래 걸리거나 상태 보고가 끊기면 로봇을 세운다."""
        end = time.monotonic() + seconds
        while not future.done():
            why = stop() or ("이동이 너무 오래 걸려 멈췄습니다" if time.monotonic() > end else "")
            try:
                self._telemetry()
            except Refused as e:
                why = why or str(e)
            if why:
                self._halt(sent, result)
                raise Stopped(why)
            time.sleep(0.02)

    def _halt(self, sent, result):
        """정지는 한 번으로 부족하다. 실행기가 이동을 시작하기 직전이면 지워지므로, 이동이 끝났다고 할 때까지 되풀이한다."""
        end, cancelled = time.monotonic() + STOP_S, False
        while time.monotonic() < end:
            if self.stopper.service_is_ready():
                self.stopper.call_async(Trigger.Request())
            if sent.done():
                if not sent.result().accepted:
                    return
                result = result or sent.result().get_result_async()
                if not cancelled:
                    sent.result().cancel_goal_async()
                    cancelled = True
            again = time.monotonic() + REPEAT_S
            while time.monotonic() < again:
                if result is not None and result.done():
                    self._freed()
                    return
                time.sleep(0.01)
        raise Stopped("정지를 확인하지 못했습니다. 비상정지를 누르세요!")
