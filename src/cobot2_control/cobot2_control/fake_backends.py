"""ROS 없이 `TaskExecutor`를 단위 검증하기 위한 경량 Fake 백엔드 및 자가 테스트."""

from __future__ import annotations

import math
import threading
import time
from typing import Callable, List, Optional

import numpy as np

from .backends import GripFeedback
from .executor import TaskExecutor
from .m0609_arm import ArmCanceled
from .rg2_gripper import MAX_WIDTH_MM
from .task_types import (
    ExecutionEvent,
    GraspTarget,
    TaskCommand,
    TaskStatus,
    load_zone_config,
)


class _FakeArmBackend:
    """ROS 없이 `TaskExecutor` 단위 검증을 위한 결정적 경량 Arm 백엔드."""

    def __init__(self, *, reachable_radius_mm: Optional[float] = None) -> None:
        self.pose = [400.0, 0.0, 320.0, 0.0, 180.0, 0.0]
        self.joints = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
        self.force = np.zeros(3, dtype=np.float64)
        self.robot_state = 1
        self.moving = False
        self.stop_calls = 0
        self.reachable_radius_mm = reachable_radius_mm
        self._target_pose: Optional[List[float]] = None
        self._target_joints: Optional[List[float]] = None
        self._speed = 80.0
        self.on_tick: Optional[Callable[[], None]] = None

    def spin_once(self, timeout_sec: float = 0.02) -> None:
        dt = min(0.05, max(0.01, timeout_sec))
        if self._target_pose is not None:
            dx = [self._target_pose[i] - self.pose[i] for i in range(3)]
            dist = math.hypot(dx[0], dx[1], dx[2])
            step = self._speed * dt * 4.0  # 빠른 오프라인 검증용
            if dist <= step or dist < 1e-6:
                self.pose = list(self._target_pose)
                self._target_pose = None
                self.robot_state = 1
            else:
                s = step / dist
                for i in range(3):
                    self.pose[i] += dx[i] * s
                for i in range(3, 6):
                    self.pose[i] += (self._target_pose[i] - self.pose[i]) * min(1.0, s * 2.0)
                self.robot_state = 2
        elif self._target_joints is not None:
            dj = [self._target_joints[i] - self.joints[i] for i in range(6)]
            md = max(abs(v) for v in dj)
            step = self._speed * dt * 4.0
            if md <= step or md < 1e-6:
                self.joints = list(self._target_joints)
                self._target_joints = None
                self.robot_state = 1
            else:
                s = step / md
                for i in range(6):
                    self.joints[i] += dj[i] * s
                self.robot_state = 2
        if self.on_tick is not None:
            self.on_tick()
        time.sleep(0.002)

    def get_pose(self, ref: int = 0, timeout: float = 3.0) -> List[float]:
        return list(self.pose)

    def get_joints(self, timeout: float = 3.0) -> List[float]:
        return list(self.joints)

    def get_tool_force(self, ref: int = 0, timeout: float = 3.0) -> np.ndarray:
        return self.force.copy()

    def get_robot_state(self, timeout: float = 3.0) -> int:
        return self.robot_state

    def is_motion_busy(self) -> bool:
        return self._target_pose is not None

    def is_joint_motion_busy(self) -> bool:
        return self._target_joints is not None

    def send_move_line(self, target, vel, acc=None, *, rot_vel=20.0, rot_acc=20.0, ref=0, mode=0) -> None:
        self._target_pose = [float(v) for v in target[:6]]
        self._target_joints = None
        self._speed = max(5.0, float(vel))
        self.robot_state = 2
        self.moving = True

    def send_move_joint(self, target_j6, vel=30.0, acc=None, *, mode=0) -> None:
        self._target_joints = [float(v) for v in target_j6[:6]]
        self._target_pose = None
        self._speed = max(5.0, float(vel))
        self.robot_state = 2
        self.moving = True

    def stop(self, stop_mode: int = 2, timeout: float = 3.0) -> None:
        self._target_pose = None
        self._target_joints = None
        self.robot_state = 1
        self.moving = False
        self.stop_calls += 1

    def check_ready(self, **kwargs) -> dict:
        return {"tcp": "GripperDA_v2", "mode": 1, "state": 1}

    def check_pose_reachable(self, pose_mm_deg, *, ref: int = 0, **kwargs):
        if self.reachable_radius_mm is not None:
            r = math.hypot(float(pose_mm_deg[0]), float(pose_mm_deg[1]))
            if r > float(self.reachable_radius_mm):
                return False, f"mock_radius_exceeded(r={r:.1f}>{self.reachable_radius_mm:.1f})"
        return True, "mock_ok"


class _FakeGripperBackend:
    """ROS 없이 `TaskExecutor` 단위 검증을 위한 경량 RG2 백엔드."""

    def __init__(self, virtual_object_mm: Optional[float] = 45.0) -> None:
        self.width_mm: float = MAX_WIDTH_MM
        self.holding: bool = False
        self.virtual_object_mm = virtual_object_mm
        self.last_force_n: float = 15.0
        self.cancel_calls: int = 0
        self.on_move: Optional[Callable[[float], None]] = None

    def move_to_width(self, width_mm, force_n=15.0, *, wait=True, cancel_event=None, timeout=8.0) -> GripFeedback:
        if self.on_move is not None:
            self.on_move(float(width_mm))
        if cancel_event is not None and cancel_event.is_set():
            self.cancel_calls += 1
            raise ArmCanceled("그리퍼 취소")
        self.last_force_n = float(force_n)
        target_w = float(width_mm)
        # 물체는 파지(완전 닫힘) 때만 손가락 사이에 있습니다. 공중 이동용 좁힘(transit_narrow) 때는 비어 있습니다.
        if self.virtual_object_mm is not None and target_w <= 5.0 and target_w < self.virtual_object_mm <= self.width_mm:
            self.width_mm = self.virtual_object_mm
            self.holding = True
            return GripFeedback(self.width_mm, True, False, True, effort_n=self.last_force_n, source="fake")
        self.width_mm = target_w
        self.holding = False
        return GripFeedback(self.width_mm, False, True, False, effort_n=self.last_force_n, source="fake")

    def cancel(self) -> None:
        self.cancel_calls += 1

    def get_width_mm(self) -> Optional[float]:
        return self.width_mm

    def is_holding(self) -> bool:
        return self.holding


def _self_test() -> None:
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=50.0)
    executor = TaskExecutor(arm, grip, zone_config=cfg)

    # 1) HANDOVER + confirm 시그널 + cup keep_level 자동 적용 검증
    confirm = threading.Event()
    cup = GraspTarget(
        name="cup", base_mm=[380.0, 50.0, 180.0], height_mm=90.0, width_mm=60.0, angle_deg=10.0
    )

    def _fire_confirm_on_deliver(ev: ExecutionEvent) -> None:
        if ev.event == "await_handover_release":
            confirm.set()

    executor.event_callback = _fire_confirm_on_deliver
    res = executor.run(
        TaskCommand(task_id="st-1", action="HANDOVER", target=cup, raw_utterance="컵 가져다 줘"),
        confirm_event=confirm,
    )
    assert res.status == TaskStatus.SUCCEEDED and not res.holding_object, res
    # cup → keep_level=True 적용되어 handover_transport의 ry가 180.0 유지
    transport = [s for s in res.step_history if s.label == "handover_transport"][0]
    assert math.isclose(transport.command_summary["resolved_goal_pose"][4], 180.0), transport
    assert math.isclose(grip.last_force_n, 12.0), grip.last_force_n

    # 2) Wave 2 미구현 태스크 NOT_IMPLEMENTED 반환 검증
    res_ni = executor.run(TaskCommand(task_id="st-2", action="POUR_TILT"))
    assert res_ni.status == TaskStatus.NOT_IMPLEMENTED and res_ni.error_code == "NOT_IMPLEMENTED"

    print("robot_tasks.py pure self-test OK (HANDOVER keep_level/confirm + NOT_IMPLEMENTED)")
