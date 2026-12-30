"""팔·그리퍼·녹화기 프로토콜 및 OnRobot RG2 ROS 2 어댑터."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np

from .m0609_arm import ArmCanceled
from .rg2_gripper import GripperError, joint_rad_to_width_mm, width_mm_to_joint_rad


class ArmBackend(Protocol):
    moving: bool

    def spin_once(self, timeout_sec: float = 0.02) -> None: ...
    def get_pose(self, ref: int = 0, timeout: float = 3.0) -> List[float]: ...
    def get_joints(self, timeout: float = 3.0) -> List[float]: ...
    def get_tool_force(self, ref: int = 0, timeout: float = 3.0) -> np.ndarray: ...
    def get_robot_state(self, timeout: float = 3.0) -> int: ...
    def is_motion_busy(self) -> bool: ...
    def is_joint_motion_busy(self) -> bool: ...
    def send_move_line(
        self,
        target: Sequence[float],
        vel: float,
        acc: Optional[float] = None,
        *,
        rot_vel: float = 20.0,
        rot_acc: float = 20.0,
        ref: int = 0,
        mode: int = 0,
    ) -> None: ...
    def send_move_joint(
        self,
        target_j6: Sequence[float],
        vel: float = 30.0,
        acc: Optional[float] = None,
        *,
        mode: int = 0,
    ) -> None: ...
    def stop(self, stop_mode: int = 2, timeout: float = 3.0) -> None: ...
    def check_ready(self, **kwargs) -> dict: ...


@dataclass
class GripFeedback:
    width_mm: Optional[float]
    grip_detected: bool
    reached_goal: bool
    stalled: bool
    canceled: bool = False
    effort_n: float = 0.0
    source: str = "unknown"


class GripperBackend(Protocol):
    def move_to_width(
        self,
        width_mm: float,
        force_n: float = 15.0,
        *,
        wait: bool = True,
        cancel_event: Optional[threading.Event] = None,
        timeout: float = 8.0,
    ) -> GripFeedback: ...
    def cancel(self) -> None: ...
    def get_width_mm(self) -> Optional[float]: ...
    def is_holding(self) -> bool: ...


class EpisodeRecorderProtocol(Protocol):
    def record_episode_context(self, context: Dict[str, Any]) -> None: ...
    def record_primitive_cmd(self, cmd: Dict[str, Any]) -> None: ...
    def record_task_event(self, event: Dict[str, Any]) -> None: ...


class RG2ActionAdapter:
    """`onrobot-ros2` fork(`/onrobot/gripper_cmd` 액션 + `/onrobot/status` 토픽) 어댑터."""

    def __init__(
        self,
        node,
        *,
        action_name: str = "/onrobot/gripper_cmd",
        status_topic: str = "/onrobot/status",
        spin_fn: Optional[Callable[[float], None]] = None,
        callback_group=None,
    ):
        import rclpy
        from rclpy.action import ActionClient
        from control_msgs.action import GripperCommand
        from onrobot_rg_msgs.msg import OnRobotRGInput

        self._rclpy = rclpy
        self._GripperCommand = GripperCommand
        self.node = node
        self._spin_fn = spin_fn
        self._lock = threading.Lock()
        self._last_width_mm: Optional[float] = None
        self._last_grip: bool = False
        self._last_busy: bool = False
        self._active_gh = None

        kwargs = {"callback_group": callback_group} if callback_group is not None else {}
        self._action_client = ActionClient(node, GripperCommand, action_name, **kwargs)
        self._status_sub = node.create_subscription(
            OnRobotRGInput, status_topic, self._on_status, 10, **kwargs
        )

    def _spin_once(self, dt: float = 0.02) -> None:
        if self._spin_fn is not None:
            self._spin_fn(dt)
        else:
            self._rclpy.spin_once(self.node, timeout_sec=dt)

    def _on_status(self, msg) -> None:
        gsta = int(msg.gsta)
        with self._lock:
            self._last_width_mm = int(msg.gwdf) / 10.0
            self._last_busy = bool(gsta & 1)
            self._last_grip = bool(gsta & 2)

    def wait_for_server(self, timeout_sec: float = 1.0) -> bool:
        return bool(self._action_client.wait_for_server(timeout_sec=timeout_sec))

    def move_to_width(
        self,
        width_mm: float,
        force_n: float = 15.0,
        *,
        wait: bool = True,
        cancel_event: Optional[threading.Event] = None,
        timeout: float = 8.0,
    ) -> GripFeedback:
        if not self._action_client.wait_for_server(timeout_sec=min(3.0, timeout)):
            raise GripperError("RG2 GripperCommand 액션 서버에 연결할 수 없습니다.")

        goal = self._GripperCommand.Goal()
        # 실물 RG2 0 mm(+0.8497 rad)까지 완전 닫힘 허용 (Gazebo 브리지는 자체적으로 URDF 한계 클램프)
        goal.command.position = width_mm_to_joint_rad(width_mm, clamp_to_urdf=False)
        goal.command.max_effort = float(force_n)

        goal_fut = self._action_client.send_goal_async(goal)
        deadline = time.monotonic() + timeout
        while not goal_fut.done():
            self._spin_once(0.02)
            if time.monotonic() > deadline:
                raise GripperError("RG2 액션 목표 수락 시간이 초과되었습니다.")

        gh = goal_fut.result()
        if gh is None or not gh.accepted:
            raise GripperError("RG2 액션 목표가 거절되었습니다.")

        with self._lock:
            self._active_gh = gh

        if not wait:
            return GripFeedback(
                width_mm=self.get_width_mm(),
                grip_detected=self.is_holding(),
                reached_goal=False,
                stalled=False,
                effort_n=float(force_n),
                source="rg2_action",
            )

        res_fut = gh.get_result_async()
        cancel_sent = False
        try:
            while not res_fut.done():
                self._spin_once(0.02)
                if cancel_event is not None and cancel_event.is_set() and not cancel_sent:
                    gh.cancel_goal_async()
                    cancel_sent = True
                if time.monotonic() > deadline:
                    gh.cancel_goal_async()
                    raise GripperError(f"RG2 액션 완료 시간이 초과되었습니다 ({timeout:.1f}s).")
            wrapped = res_fut.result()
        finally:
            with self._lock:
                self._active_gh = None

        if wrapped is None:
            raise GripperError("RG2 액션 결과가 비어 있습니다.")

        res = wrapped.result
        w_mm = joint_rad_to_width_mm(float(res.position))
        # STATUS_CANCELED == 5 in action_msgs/GoalStatus
        canceled = int(wrapped.status) == 5
        stalled = bool(res.stalled)
        reached = bool(res.reached_goal)
        # /onrobot/status의 최신 GRIP 비트와 액션 결과 stalled 모두 반영
        with self._lock:
            grip_bit = self._last_grip
        grip_detected = bool(stalled or grip_bit)
        if canceled:
            raise ArmCanceled("그리퍼 동작이 사용자 요청으로 취소되었습니다.")
        return GripFeedback(
            width_mm=w_mm,
            grip_detected=grip_detected,
            reached_goal=reached,
            stalled=stalled,
            canceled=False,
            effort_n=float(res.effort),
            source="rg2_action",
        )

    def cancel(self) -> None:
        with self._lock:
            gh = self._active_gh
        if gh is not None:
            gh.cancel_goal_async()

    def get_width_mm(self) -> Optional[float]:
        with self._lock:
            return self._last_width_mm

    def is_holding(self) -> bool:
        with self._lock:
            return self._last_grip


class RG2LegacyAdapter:
    """무수정 `rg2_gripper.RG2Gripper`(`SetCommand` + `/onrobot_joint_states`) 호환 어댑터."""

    def __init__(self, rg2_gripper, *, virtual_assume_grasp: bool = False):
        self.gripper = rg2_gripper
        # virtual 전용(기본 False): gripper_virtual_node는 물리 물체가 없어 닫기 시 폭이 0 mm까지
        # 내려가므로 RViz 3D 경로 리허설을 위해서만 명시적으로 파지 성공을 가정할 수 있습니다.
        self._virtual_assume_grasp = bool(virtual_assume_grasp)
        self._virtual_holding = False

    def move_to_width(
        self,
        width_mm: float,
        force_n: float = 15.0,
        *,
        wait: bool = True,
        cancel_event: Optional[threading.Event] = None,
        timeout: float = 8.0,
    ) -> GripFeedback:
        if cancel_event is not None and cancel_event.is_set():
            raise ArmCanceled("그리퍼 동작 시작 전 사용자 취소 요청이 감지되었습니다.")
        w_mm = self.gripper.move_to_width(width_mm, wait=wait, timeout=timeout)
        if self._virtual_assume_grasp:
            if float(width_mm) <= 5.0:
                self._virtual_holding = True
                return GripFeedback(
                    width_mm=w_mm,
                    grip_detected=True,
                    reached_goal=False,
                    stalled=True,
                    effort_n=float(force_n),
                    source="rg2_legacy_virtual",
                )
            self._virtual_holding = False
            return GripFeedback(
                width_mm=w_mm,
                grip_detected=False,
                reached_goal=True,
                stalled=False,
                effort_n=float(force_n),
                source="rg2_legacy_virtual",
            )
        holding = self.gripper.is_holding()
        reached = w_mm is not None and abs(w_mm - float(width_mm)) <= 4.0
        return GripFeedback(
            width_mm=w_mm,
            grip_detected=holding,
            reached_goal=reached,
            stalled=holding and not reached,
            effort_n=float(force_n),
            source="rg2_legacy_service",
        )

    def cancel(self) -> None:
        pass

    def get_width_mm(self) -> Optional[float]:
        return self.gripper.get_width_mm()

    def is_holding(self) -> bool:
        if self._virtual_assume_grasp:
            return self._virtual_holding
        return bool(self.gripper.is_holding())


def create_rg2_adapter(
    node,
    *,
    action_name: str = "/onrobot/gripper_cmd",
    status_topic: str = "/onrobot/status",
    spin_fn: Optional[Callable[[float], None]] = None,
    callback_group=None,
    probe_timeout_s: float = 1.0,
    virtual_assume_grasp: bool = False,
) -> GripperBackend:
    """`/onrobot/gripper_cmd` 액션 서버가 있으면 fork 어댑터, 없으면 레거시 래퍼 자동 선택."""
    action_adapter = RG2ActionAdapter(
        node,
        action_name=action_name,
        status_topic=status_topic,
        spin_fn=spin_fn,
        callback_group=callback_group,
    )
    if action_adapter.wait_for_server(timeout_sec=probe_timeout_s):
        return action_adapter
    from .rg2_gripper import RG2Gripper

    legacy = RG2Gripper(node, spin_fn=spin_fn)
    return RG2LegacyAdapter(legacy, virtual_assume_grasp=virtual_assume_grasp)
