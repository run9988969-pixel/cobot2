"""통일 2-원자 액추에이터 프리미티브 (`ArmStep`, `GripStep`, Generator, Termination)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .m0609_arm import joint_gap, pose_gap
from .task_types import Constraints, ControllerType, StopFlags


class TrajectoryGenerator(ABC):
    """`ArmStep` 목표 생성기 인터페이스 (추후 `MoveItBackend`, `ServoPolicy` 확장 슬롯)."""

    @abstractmethod
    def describe(self) -> dict:
        ...


@dataclass(frozen=True)
class TargetPose(TrajectoryGenerator):
    """6D 태스크 공간 목표 포즈 `[x, y, z, rx, ry, rz]` (mm, ZYZ deg)."""

    pose_mm: Tuple[float, float, float, float, float, float]
    ref: int = 0
    relative: bool = False
    vel_mm_s: Optional[float] = None
    rot_vel_deg_s: float = 20.0

    def __init__(
        self,
        pose_mm: Sequence[float],
        *,
        ref: int = 0,
        relative: bool = False,
        vel_mm_s: Optional[float] = None,
        rot_vel_deg_s: float = 20.0,
    ):
        if len(pose_mm) != 6:
            raise ValueError(f"Expected 6D pose, got length {len(pose_mm)}")
        object.__setattr__(self, "pose_mm", tuple(float(v) for v in pose_mm))
        object.__setattr__(self, "ref", int(ref))
        object.__setattr__(self, "relative", bool(relative))
        object.__setattr__(self, "vel_mm_s", None if vel_mm_s is None else float(vel_mm_s))
        object.__setattr__(self, "rot_vel_deg_s", float(rot_vel_deg_s))

    def describe(self) -> dict:
        return {
            "type": "TargetPose",
            "pose_mm": list(self.pose_mm),
            "ref": self.ref,
            "relative": self.relative,
            "vel_mm_s": self.vel_mm_s,
            "rot_vel_deg_s": self.rot_vel_deg_s,
        }


@dataclass(frozen=True)
class TargetJoints(TrajectoryGenerator):
    """6축 관절 공간 목표 각도 `[j1..j6]` (deg)."""

    joints_deg: Tuple[float, float, float, float, float, float]
    relative: bool = False
    vel_deg_s: Optional[float] = None

    def __init__(
        self,
        joints_deg: Sequence[float],
        *,
        relative: bool = False,
        vel_deg_s: Optional[float] = None,
    ):
        if len(joints_deg) != 6:
            raise ValueError(f"Expected 6 joint values, got length {len(joints_deg)}")
        object.__setattr__(self, "joints_deg", tuple(float(v) for v in joints_deg))
        object.__setattr__(self, "relative", bool(relative))
        object.__setattr__(self, "vel_deg_s", None if vel_deg_s is None else float(vel_deg_s))

    def describe(self) -> dict:
        return {
            "type": "TargetJoints",
            "joints_deg": list(self.joints_deg),
            "relative": self.relative,
            "vel_deg_s": self.vel_deg_s,
        }


@dataclass(frozen=True)
class HoldCurrent(TrajectoryGenerator):
    """현재 자세 유지 (변위 0 — 외력 당김·외부 시그널 감시 등)."""

    def describe(self) -> dict:
        return {"type": "HoldCurrent"}


@dataclass
class StepObservation:
    """`ArmStep` 감시 루프의 매 틱 관측 스냅샷."""

    now_s: float
    elapsed_s: float
    quiet_s: float
    pose: Optional[List[float]]
    goal_pose: Optional[List[float]]
    joints: Optional[List[float]]
    goal_joints: Optional[List[float]]
    force: np.ndarray
    base_force: np.ndarray
    busy: bool
    robot_state: int


class Termination(ABC):
    """`ArmStep` 정상 완료 조건 인터페이스."""

    flag: StopFlags = StopFlags.NONE

    def reset(self) -> None:
        pass

    @abstractmethod
    def check(self, obs: StepObservation) -> Optional[str]:
        """조건 충족 시 사유 문자열 반환, 미충족 시 `None`."""
        ...

    def evaluate(self, obs: StepObservation) -> Tuple[StopFlags, List[str]]:
        """충족된 `StopFlags` 비트와 사유 목록을 반환합니다 (동시 다중 조건 수집용)."""
        reason = self.check(obs)
        if reason is None:
            return StopFlags.NONE, []
        return self.flag, [reason]

    @abstractmethod
    def describe(self) -> dict:
        ...


@dataclass
class ReachPose(Termination):
    """6D 태스크 포즈(위치+회전 전체) 또는 6축 관절 목표 도달 조건."""

    pos_tol_mm: float = 2.0
    rot_tol_deg: float = 2.0
    joint_tol_deg: float = 1.5
    settle_s: float = 0.25
    min_wait_s: float = 0.15
    flag: StopFlags = field(default=StopFlags.REACHED, init=False, repr=False)

    def check(self, obs: StepObservation) -> Optional[str]:
        if obs.busy or obs.quiet_s < self.settle_s or obs.elapsed_s < self.min_wait_s:
            return None
        if obs.goal_pose is not None and obs.pose is not None:
            d_mm, a_deg = pose_gap(obs.pose, obs.goal_pose)
            if d_mm <= self.pos_tol_mm and a_deg <= self.rot_tol_deg:
                return f"ReachPose(d={d_mm:.2f}mm, r={a_deg:.2f}deg)"
            return None
        if obs.goal_joints is not None and obs.joints is not None:
            j_deg = joint_gap(obs.joints, obs.goal_joints)
            if j_deg <= self.joint_tol_deg:
                return f"ReachJoints(j={j_deg:.2f}deg)"
            return None
        return None

    def describe(self) -> dict:
        return {
            "type": "ReachPose",
            "pos_tol_mm": self.pos_tol_mm,
            "rot_tol_deg": self.rot_tol_deg,
            "joint_tol_deg": self.joint_tol_deg,
            "settle_s": self.settle_s,
            "min_wait_s": self.min_wait_s,
        }


_AXIS_VECTORS: Dict[str, Tuple[np.ndarray, bool]] = {
    "+x": (np.array([1.0, 0.0, 0.0]), False),
    "-x": (np.array([-1.0, 0.0, 0.0]), False),
    "+y": (np.array([0.0, 1.0, 0.0]), False),
    "-y": (np.array([0.0, -1.0, 0.0]), False),
    "+z": (np.array([0.0, 0.0, 1.0]), False),
    "-z": (np.array([0.0, 0.0, -1.0]), False),
    "x": (np.array([1.0, 0.0, 0.0]), True),   # 축 양방향 절대값 |ΔFx|
    "y": (np.array([0.0, 1.0, 0.0]), True),   # 축 양방향 절대값 |ΔFy|
    "z": (np.array([0.0, 0.0, 1.0]), True),   # 축 양방향 절대값 |ΔFz|
}


class ForceExceed(Termination):
    """축·임의 3D 벡터 방향 또는 노름 기준 외력 변화량 정상 종료 조건.

    `axis_or_vec` 규약:
      - `"norm"`: 3축 변화량 L2 노름 `||ΔF||_2 >= threshold_n`
      - `"+x" | "-x" | "+y" | "-y" | "+z" | "-z"`: 해당 방향 투영 `dot(ΔF, û) >= threshold_n`
      - `"x" | "y" | "z"`: 해당 축 절대값 `|ΔF_axis| >= threshold_n` (반력 부호 무관 축 접촉 감지)
      - `(vx, vy, vz)` 3D 벡터: 정규화 단위벡터 `û` 방향 투영 `dot(ΔF, û) >= threshold_n`
    """

    flag: StopFlags = StopFlags.FORCE_TRIGGER

    def __init__(
        self,
        axis_or_vec: Union[str, Sequence[float]] = "norm",
        threshold_n: float = 8.0,
        *,
        sustained_s: float = 0.0,
    ):
        self.threshold_n = float(threshold_n)
        if self.threshold_n <= 0.0:
            raise ValueError(f"threshold_n must be positive, got {threshold_n}")
        self.sustained_s = max(0.0, float(sustained_s))
        self._since_s: Optional[float] = None

        if isinstance(axis_or_vec, str):
            key = axis_or_vec.strip().lower()
            self._spec_str = key
            if key == "norm":
                self._unit_vec: Optional[np.ndarray] = None
                self._abs_axis = False
            elif key in _AXIS_VECTORS:
                self._unit_vec, self._abs_axis = _AXIS_VECTORS[key]
            else:
                raise ValueError(
                    f"Unsupported axis_or_vec={axis_or_vec!r}. "
                    "Use 'norm', '±x/y/z', 'x/y/z', or a 3D vector."
                )
        else:
            vec = np.asarray(list(axis_or_vec), dtype=np.float64)
            if vec.shape != (3,):
                raise ValueError(f"3D vector expected, got shape {vec.shape}")
            norm = float(np.linalg.norm(vec))
            if norm < 1e-9:
                raise ValueError("ForceExceed direction vector cannot be zero")
            self._unit_vec = vec / norm
            self._abs_axis = False
            self._spec_str = f"vec({vec[0]:.2f},{vec[1]:.2f},{vec[2]:.2f})"

    def reset(self) -> None:
        self._since_s = None

    def measure(self, cur_force: np.ndarray, base_force: np.ndarray) -> float:
        delta = np.asarray(cur_force[:3], dtype=np.float64) - np.asarray(
            base_force[:3], dtype=np.float64
        )
        if self._unit_vec is None:
            return float(np.linalg.norm(delta))
        proj = float(np.dot(delta, self._unit_vec))
        return abs(proj) if self._abs_axis else proj

    def check(self, obs: StepObservation) -> Optional[str]:
        val = self.measure(obs.force, obs.base_force)
        if val >= self.threshold_n:
            if self._since_s is None:
                self._since_s = obs.now_s
            if (obs.now_s - self._since_s) >= self.sustained_s:
                return f"ForceExceed({self._spec_str}={val:.2f}N>={self.threshold_n:.2f}N)"
        else:
            self._since_s = None
        return None

    def describe(self) -> dict:
        return {
            "type": "ForceExceed",
            "axis_or_vec": self._spec_str,
            "threshold_n": self.threshold_n,
            "sustained_s": self.sustained_s,
        }


class ExternalSignal(Termination):
    """음성 확인·UI 버튼 등 상위 HRI 이벤트를 추상화한 외부 정상 종료 조건."""

    flag: StopFlags = StopFlags.EXTERNAL_SIGNAL

    def __init__(
        self,
        signal: Union[threading.Event, Callable[[], bool]],
        name: str = "external_confirm",
    ):
        self._signal = signal
        self.name = str(name)

    def check(self, obs: StepObservation) -> Optional[str]:
        fired = self._signal.is_set() if isinstance(self._signal, threading.Event) else bool(self._signal())
        return f"ExternalSignal({self.name})" if fired else None

    def describe(self) -> dict:
        return {"type": "ExternalSignal", "name": self.name}


class Timeout(Termination):
    """지정 시간 경과 시 종료 조건 (예: `HoldCurrent` 대기 상한)."""

    flag: StopFlags = StopFlags.TERM_TIMEOUT

    def __init__(self, seconds: float):
        self.seconds = max(0.0, float(seconds))

    def check(self, obs: StepObservation) -> Optional[str]:
        if obs.elapsed_s >= self.seconds:
            return f"Timeout({self.seconds:.2f}s)"
        return None

    def describe(self) -> dict:
        return {"type": "Timeout", "seconds": self.seconds}


class AnyOf(Termination):
    """복수 종료 조건 중 하나라도 충족되면 정상 종료 (같은 틱에 동시 충족된 모든 비트 누적)."""

    def __init__(self, *conditions: Termination):
        if not conditions:
            raise ValueError("AnyOf requires at least one Termination condition")
        self.conditions = tuple(conditions)

    def reset(self) -> None:
        for cond in self.conditions:
            cond.reset()

    def evaluate(self, obs: StepObservation) -> Tuple[StopFlags, List[str]]:
        flags = StopFlags.NONE
        reasons: List[str] = []
        for cond in self.conditions:
            f, rs = cond.evaluate(obs)
            if f != StopFlags.NONE or rs:
                flags |= f
                reasons.extend(rs)
        return flags, reasons

    def check(self, obs: StepObservation) -> Optional[str]:
        _, reasons = self.evaluate(obs)
        return " | ".join(reasons) if reasons else None

    def describe(self) -> dict:
        return {"type": "AnyOf", "conditions": [c.describe() for c in self.conditions]}


class AllOf(Termination):
    """복수 종료 조건이 모두 충족되면 정상 종료 (모든 하위 비트 합집합 반환)."""

    def __init__(self, *conditions: Termination):
        if not conditions:
            raise ValueError("AllOf requires at least one Termination condition")
        self.conditions = tuple(conditions)

    def reset(self) -> None:
        for cond in self.conditions:
            cond.reset()

    def evaluate(self, obs: StepObservation) -> Tuple[StopFlags, List[str]]:
        flags = StopFlags.NONE
        reasons: List[str] = []
        for cond in self.conditions:
            f, rs = cond.evaluate(obs)
            if f == StopFlags.NONE and not rs:
                return StopFlags.NONE, []
            flags |= f
            reasons.extend(rs)
        return flags, ["AllOf(" + " & ".join(reasons) + ")"]

    def check(self, obs: StepObservation) -> Optional[str]:
        _, reasons = self.evaluate(obs)
        return reasons[0] if reasons else None

    def describe(self) -> dict:
        return {"type": "AllOf", "conditions": [c.describe() for c in self.conditions]}


@dataclass
class ArmStep:
    """통일 팔 프리미티브: `Generator + Controller + Termination + Constraints`."""

    generator: TrajectoryGenerator
    termination: Termination = field(default_factory=ReachPose)
    controller: ControllerType = ControllerType.POSITION
    constraints: Constraints = field(default_factory=Constraints)
    label: str = ""
    timeout_s: Optional[float] = None
    poll_dt_s: float = 0.03

    def describe(self) -> dict:
        return {
            "step_type": "ArmStep",
            "label": self.label,
            "generator": self.generator.describe(),
            "controller": self.controller.value,
            "termination": self.termination.describe(),
            "constraints": self.constraints.to_dict(),
            "timeout_s": self.timeout_s,
        }


@dataclass
class GripStep:
    """통일 그리퍼 프리미티브: 목표 폭 · 힘 · 사후 파지 검증(`expect_object`)."""

    width_mm: float
    force_n: float = 15.0
    expect_object: Optional[bool] = None
    min_grip_width_mm: float = 0.0
    timeout_s: float = 8.0
    label: str = ""

    def describe(self) -> dict:
        return {
            "step_type": "GripStep",
            "label": self.label,
            "width_mm": float(self.width_mm),
            "force_n": float(self.force_n),
            "expect_object": self.expect_object,
            "min_grip_width_mm": float(self.min_grip_width_mm),
            "timeout_s": float(self.timeout_s),
        }
