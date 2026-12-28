"""보조공학 로봇팔 Wave 1 Task 실행기 (`ArmStep` + `GripStep` + `SkillRegistry`).

설계 기준:
  - `docs/robot_task_design.md`: 액추에이터 기준 2-원자 통일 모델 (`ArmStep` + `GripStep`)
  - `docs/package_structure.md`: 파트 간 데이터 계약 (`GraspTarget`, `TaskCommand`, `TaskResult`)

핵심 특징:
  1. 모든 팔 동작(이동 · 자세 유지 · 외력 감시 · 외부 시그널 대기)을 단일 `ArmStep` 모델
     (`Generator + Controller + Termination + Constraints`)로 통일합니다.
  2. 정상 종료(`Termination.ForceExceed`)와 비상 정지(`Constraints.safety_max_force_n`)를
     엄격히 분리합니다. 안전 상한 검사는 매 틱 최우선으로 평가됩니다.
  3. 어느 단계에서든 취소/오류 발생 시 즉시 `arm.stop()`을 호출하고 `fail_hold=True`
     기본 정책으로 그리퍼를 열지 않고 파지 상태를 유지합니다.
  4. 핵심 모델·기하·레시피는 ROS 비의존 순수 파이썬으로 동작하며, 실기/Mock 연동 시
     `M0609Arm`과 `RG2ActionAdapter`/`RG2LegacyAdapter`를 주입해 사용합니다.

순수 단위 검증 (ROS 불필요):
  python3 robot_tasks.py --self-test
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum, IntFlag
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, Union

import numpy as np
import yaml

from .m0609_arm import (
    ArmCanceled,
    ArmError,
    ArmForceExceeded,
    ROBOT_STATE_NAMES,
    force_delta_norm,
    grasp_quat_to_doosan_zyz,
    joint_gap,
    pose_gap,
    pose_matrix,
)
from .rg2_gripper import MAX_WIDTH_MM, GripperError, joint_rad_to_width_mm, width_mm_to_joint_rad
from scipy.spatial.transform import Rotation


def _resolve_default_zones_path() -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory

        cand = Path(get_package_share_directory("cobot2_control")) / "config" / "zones.yaml"
        if cand.is_file():
            return cand
    except Exception:
        pass
    pkg_local = Path(__file__).resolve().parents[1] / "config" / "zones.yaml"
    if pkg_local.is_file():
        return pkg_local
    return Path(__file__).resolve().parents[3] / "config" / "zones.yaml"


DEFAULT_ZONES_PATH = _resolve_default_zones_path()


# ---------------------------------------------------------------------------
# 상태 · 단계 · 오류 코드 열거형
# ---------------------------------------------------------------------------

class TaskPhase(str, Enum):
    PRECHECK = "PRECHECK"
    APPROACH = "APPROACH"
    DESCEND = "DESCEND"
    GRASP = "GRASP"
    LIFT = "LIFT"
    TRANSPORT = "TRANSPORT"
    DELIVER = "DELIVER"
    RELEASE = "RELEASE"
    RETREAT = "RETREAT"
    RECOVER = "RECOVER"


class TaskStatus(str, Enum):
    SUCCEEDED = "SUCCEEDED"
    CANCELED = "CANCELED"
    FAILED = "FAILED"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"


class ControllerType(str, Enum):
    POSITION = "POSITION"           # 1차: amovel / amovej (sync_type=1)
    COMPLIANCE = "COMPLIANCE"       # 2차 예약: TaskComplianceCtrl / SetDesiredForce
    SERVO_STREAM = "SERVO_STREAM"   # 2·3차 예약: servol_stream / speedl_stream


class StopFlags(IntFlag):
    """단일 제어 틱에서 동시 발생할 수 있는 모든 종료·이상 원인을 누적하는 비트마스크."""

    NONE = 0
    # 정상 종료 비트 (Normal termination bits: 0..7)
    REACHED = 1 << 0           # ReachPose / ReachJoints 목표 도달
    FORCE_TRIGGER = 1 << 1     # ForceExceed 정상 접촉·당김 감지
    EXTERNAL_SIGNAL = 1 << 2   # ExternalSignal 외부 확인 시그널
    TERM_TIMEOUT = 1 << 3      # Termination.Timeout 대기 시간 만료

    # 이상 / 중단 비트 (Fault / abort bits: 8..15)
    CANCELED = 1 << 8          # 사용자 cancel_event 중단
    SAFETY_FORCE = 1 << 9      # Constraints.safety_max_force_n 초과 (비상 정지)
    ROBOT_FAULT = 1 << 10      # 제어기 비정상 상태 (state not in (1, 2))
    SHORT_STOP = 1 << 11       # 목표 미도달 조기 정지
    STEP_TIMEOUT = 1 << 12     # ArmStep 안전 시간 초과


NORMAL_STOP_MASK = (
    StopFlags.REACHED
    | StopFlags.FORCE_TRIGGER
    | StopFlags.EXTERNAL_SIGNAL
    | StopFlags.TERM_TIMEOUT
)
FAULT_STOP_MASK = (
    StopFlags.CANCELED
    | StopFlags.SAFETY_FORCE
    | StopFlags.ROBOT_FAULT
    | StopFlags.SHORT_STOP
    | StopFlags.STEP_TIMEOUT
)

# 관찰 자세와 Pre-grasp 재관측 사이에 허용하는 물체 높이 차이 (실기 정상 실행에서는 1 mm 안팎)
REFINE_MAX_HEIGHT_CHANGE_MM = 40.0
# 재관측에서 물체를 못 찾았을 때 같은 자세에서 다시 재는 횟수
REFINE_LOST_RETRIES = 2

_STOP_FLAG_ORDER: Tuple[StopFlags, ...] = (
    StopFlags.REACHED,
    StopFlags.FORCE_TRIGGER,
    StopFlags.EXTERNAL_SIGNAL,
    StopFlags.TERM_TIMEOUT,
    StopFlags.CANCELED,
    StopFlags.SAFETY_FORCE,
    StopFlags.ROBOT_FAULT,
    StopFlags.SHORT_STOP,
    StopFlags.STEP_TIMEOUT,
)


def stop_flags_to_names(flags: StopFlags) -> List[str]:
    """켜진 개별 `StopFlags` 비트 이름 목록을 결정적 순서로 반환합니다."""
    return [bit.name for bit in _STOP_FLAG_ORDER if (flags & bit) and bit.name]


@dataclass(frozen=True)
class StopDecision:
    """수집된 `StopFlags` 비트마스크에 대한 단일 판정·행동 결정 결과."""

    flags: StopFlags
    flag_names: List[str]
    is_fault: bool
    should_stop_arm: bool
    exception_kind: str        # "" | "ArmError" | "ArmForceExceeded" | "ArmCanceled"
    error_code: str            # "" | "ARM_ERROR" | "FORCE_EXCEEDED" | "CANCELED"
    message: str
    terminated_by: str


def resolve_stop_decision(
    flags: StopFlags,
    reasons: Sequence[str],
    *,
    is_hold: bool,
    step_label: str,
    robot_state: int = 1,
    delta_norm: float = 0.0,
    safety_limit: float = 0.0,
    short_stop_detail: str = "",
    limit_s: float = 0.0,
) -> StopDecision:
    """누적된 `StopFlags` 전체를 받아 정상 완료 vs 비상/중단 행동을 단일 지점에서 결정합니다.

    불변식:
      - `FAULT_STOP_MASK` 비트가 하나라도 켜져 있으면 정상 종료 비트와 동시 발생했더라도
        무조건 `is_fault=True` 및 `should_stop_arm=True`로 안전 분기합니다.
      - 이상 비트 간 주 예외 대표 선택은 하드웨어 안전 심각도 순
        (`ROBOT_FAULT > SAFETY_FORCE > CANCELED > SHORT_STOP > STEP_TIMEOUT`)을 따르되,
        동시에 켜진 모든 비트는 `flag_names`로 빠짐없이 보존합니다.
    """
    names = stop_flags_to_names(flags)
    tag = f" [flags={'|'.join(names)}]" if len(names) > 1 else ""

    if flags & FAULT_STOP_MASK:
        if flags & StopFlags.ROBOT_FAULT:
            sname = ROBOT_STATE_NAMES.get(robot_state, str(robot_state))
            return StopDecision(
                flags=flags,
                flag_names=names,
                is_fault=True,
                should_stop_arm=True,
                exception_kind="ArmError",
                error_code="ARM_ERROR",
                message=f"로봇이 비정상 상태입니다 (state={robot_state}/{sname}).{tag}",
                terminated_by="",
            )
        if flags & StopFlags.SAFETY_FORCE:
            return StopDecision(
                flags=flags,
                flag_names=names,
                is_fault=True,
                should_stop_arm=True,
                exception_kind="ArmForceExceeded",
                error_code="FORCE_EXCEEDED",
                message=(
                    f"안전 외력 상한 초과로 비상 정지했습니다 "
                    f"({delta_norm:.1f} N > {safety_limit:.1f} N).{tag}"
                ),
                terminated_by="",
            )
        if flags & StopFlags.CANCELED:
            return StopDecision(
                flags=flags,
                flag_names=names,
                is_fault=True,
                should_stop_arm=True,
                exception_kind="ArmCanceled",
                error_code="CANCELED",
                message=f"ArmStep({step_label}) 실행 중 사용자 취소 요청이 접수되었습니다.{tag}",
                terminated_by="",
            )
        if flags & StopFlags.SHORT_STOP:
            return StopDecision(
                flags=flags,
                flag_names=names,
                is_fault=True,
                should_stop_arm=True,
                exception_kind="ArmError",
                error_code="ARM_ERROR",
                message=(
                    short_stop_detail
                    or f"ArmStep({step_label})이 목표에 도달하지 못한 채 멈췄습니다."
                ) + tag,
                terminated_by="",
            )
        return StopDecision(
            flags=flags,
            flag_names=names,
            is_fault=True,
            should_stop_arm=True,
            exception_kind="ArmError",
            error_code="ARM_ERROR",
            message=f"ArmStep({step_label}) 실행 시간이 초과되었습니다 ({limit_s:.1f} s).{tag}",
            terminated_by="",
        )

    # 정상 종료 비트만 켜진 경우 (`NORMAL_STOP_MASK`)
    should_stop = (not is_hold) and (flags != StopFlags.REACHED)
    term_str = " | ".join(reasons) if reasons else "|".join(names)
    return StopDecision(
        flags=flags,
        flag_names=names,
        is_fault=False,
        should_stop_arm=should_stop,
        exception_kind="",
        error_code="",
        message="",
        terminated_by=term_str,
    )


class TaskExecutionError(RuntimeError):
    """명시적 `error_code`와 복구 힌트를 포함하는 태스크 실행 예외."""

    def __init__(self, error_code: str, message: str, *, recovery_hint: str = ""):
        self.error_code = str(error_code)
        self.recovery_hint = str(recovery_hint)
        super().__init__(message)


class GraspMissedError(TaskExecutionError):
    """`GripStep(expect_object=True)` 사후 조건 위반 (빈손 파지)."""

    def __init__(self, message: str = "물체를 잡지 못했습니다 (grip_detected=False)."):
        super().__init__(
            "GRASP_MISSED",
            message,
            recovery_hint="그리퍼를 열고 안전 높이로 상승한 뒤 타깃 위치를 재확인하세요.",
        )


# ---------------------------------------------------------------------------
# 작업 공간 · 구역 설정 (`config/zones.yaml`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WorkspaceBounds:
    area_x_mm: Tuple[float, float] = (200.0, 650.0)
    area_y_mm: Tuple[float, float] = (-350.0, 350.0)
    min_z_mm: float = 95.0
    max_z_mm: float = 700.0

    def contains_xyz(self, x_mm: float, y_mm: float, z_mm: float) -> bool:
        return (
            self.area_x_mm[0] <= float(x_mm) <= self.area_x_mm[1]
            and self.area_y_mm[0] <= float(y_mm) <= self.area_y_mm[1]
            and self.min_z_mm <= float(z_mm) <= self.max_z_mm
        )

    def contains_xy(self, x_mm: float, y_mm: float) -> bool:
        return (
            self.area_x_mm[0] <= float(x_mm) <= self.area_x_mm[1]
            and self.area_y_mm[0] <= float(y_mm) <= self.area_y_mm[1]
        )

    def to_dict(self) -> dict:
        return {
            "area_x_mm": list(self.area_x_mm),
            "area_y_mm": list(self.area_y_mm),
            "min_z_mm": self.min_z_mm,
            "max_z_mm": self.max_z_mm,
        }


@dataclass
class ZoneConfig:
    floor_z_mm: float = 99.0
    floor_gap_mm: float = 8.0
    grip_depth_mm: float = 75.0
    max_grasp_width_mm: float = 95.0
    min_object_height_mm: float = 15.0
    bounds: WorkspaceBounds = field(default_factory=WorkspaceBounds)
    lookout_joints_deg: List[float] = field(default_factory=lambda: [0.0, 0.0, 90.0, 0.0, 90.0, 0.0])
    default_tcp_name: str = "GripperDA_v2"
    hand_eye_path: str = ""
    defaults: Dict[str, Any] = field(default_factory=dict)
    zones: Dict[str, List[float]] = field(default_factory=dict)
    tidy_slots: List[List[float]] = field(default_factory=list)
    config_path: Optional[Path] = None

    def resolve_hand_eye_path(self) -> Optional[Path]:
        env_path = os.environ.get("COBOT2_HAND_EYE_PATH", "").strip()
        if env_path:
            return Path(env_path).expanduser()
        if not self.hand_eye_path:
            return None
        p = Path(self.hand_eye_path).expanduser()
        if not p.is_absolute() and self.config_path is not None:
            p = self.config_path.resolve().parent.parent / p
        return p


def load_zone_config(path: Optional[Union[str, Path]] = None) -> ZoneConfig:
    """`cobot2_control` 표준 `zones.yaml`을 `ament_index` 또는 명시적 경로에서 로드합니다."""
    cfg_path = Path(path) if path is not None else _resolve_default_zones_path()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"zones 설정 파일을 찾을 수 없습니다: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    ws = raw.get("workspace", {})
    cal = raw.get("calibration", {})
    defaults = dict(raw.get("defaults", {}))
    zones_raw = raw.get("zones", {})

    ax = ws.get("area_x_mm", [200.0, 650.0])
    ay = ws.get("area_y_mm", [-350.0, 350.0])
    bounds = WorkspaceBounds(
        area_x_mm=(float(ax[0]), float(ax[1])),
        area_y_mm=(float(ay[0]), float(ay[1])),
        min_z_mm=float(ws.get("min_z_mm", 95.0)),
        max_z_mm=float(ws.get("max_z_mm", 700.0)),
    )

    zones: Dict[str, List[float]] = {}
    tidy_slots: List[List[float]] = []
    for name, spec in zones_raw.items():
        if not isinstance(spec, dict):
            continue
        if "base_pose_mm" in spec and spec["base_pose_mm"] is not None:
            zones[name] = [float(v) for v in spec["base_pose_mm"]]
        if name == "tidy_tray" and "slots_base_pose_mm" in spec:
            tidy_slots = [[float(v) for v in pose] for pose in spec["slots_base_pose_mm"]]

    return ZoneConfig(
        floor_z_mm=float(ws.get("floor_z_mm", 99.0)),
        floor_gap_mm=float(ws.get("floor_gap_mm", 8.0)),
        grip_depth_mm=float(ws.get("grip_depth_mm", 75.0)),
        max_grasp_width_mm=float(ws.get("max_grasp_width_mm", 95.0)),
        min_object_height_mm=float(ws.get("min_object_height_mm", 15.0)),
        bounds=bounds,
        lookout_joints_deg=[float(v) for v in ws.get("lookout_joints_deg", [0.0, 0.0, 90.0, 0.0, 90.0, 0.0])],
        default_tcp_name=str(ws.get("default_tcp_name", "GripperDA_v2")),
        hand_eye_path=str(cal.get("hand_eye_path", "")),
        defaults=defaults,
        zones=zones,
        tidy_slots=tidy_slots,
        config_path=cfg_path.resolve(),
    )


# ---------------------------------------------------------------------------
# 제약 조건 (`Constraints`) & 라벨 기본 룰 테이블
# ---------------------------------------------------------------------------

@dataclass
class Constraints:
    keep_level: bool = False
    approach_clearance_mm: float = 120.0
    transit_gripper_width_mm: float = 20.0
    finger_margin_per_side_mm: float = 11.0
    enable_closed_loop_refine: bool = True
    refine_roi_radius_mm: float = 85.0
    refine_max_drift_mm: float = 65.0
    # 하강 중 연속 추적 (기본 OFF): 물체 상면 위 `track_lock_above_top_mm`까지 XY를 계속 재측정·보정
    enable_descent_tracking: bool = False
    track_lock_above_top_mm: float = 40.0
    track_max_correction_mm: float = 20.0
    track_lost_timeout_s: float = 1.5
    lift_mm: float = 100.0
    delivery_yaw_offset_deg: float = 0.0
    travel_speed_mm_s: float = 40.0
    descend_speed_mm_s: float = 15.0
    joint_speed_deg_s: float = 30.0
    grip_force_n: float = 15.0
    touch_force_n: float = 8.0
    pull_threshold_n: float = 4.0
    handover_timeout_s: float = 15.0
    safety_max_force_n: float = 20.0
    grip_depth_mm: Optional[float] = None
    fail_hold: bool = True
    max_retries: int = 0
    workspace_bounds: Optional[WorkspaceBounds] = None

    def to_dict(self) -> dict:
        return {
            "keep_level": self.keep_level,
            "approach_clearance_mm": self.approach_clearance_mm,
            "transit_gripper_width_mm": self.transit_gripper_width_mm,
            "finger_margin_per_side_mm": self.finger_margin_per_side_mm,
            "enable_closed_loop_refine": self.enable_closed_loop_refine,
            "refine_roi_radius_mm": self.refine_roi_radius_mm,
            "refine_max_drift_mm": self.refine_max_drift_mm,
            "enable_descent_tracking": self.enable_descent_tracking,
            "track_lock_above_top_mm": self.track_lock_above_top_mm,
            "track_max_correction_mm": self.track_max_correction_mm,
            "track_lost_timeout_s": self.track_lost_timeout_s,
            "lift_mm": self.lift_mm,
            "delivery_yaw_offset_deg": self.delivery_yaw_offset_deg,
            "travel_speed_mm_s": self.travel_speed_mm_s,
            "descend_speed_mm_s": self.descend_speed_mm_s,
            "joint_speed_deg_s": self.joint_speed_deg_s,
            "grip_force_n": self.grip_force_n,
            "touch_force_n": self.touch_force_n,
            "pull_threshold_n": self.pull_threshold_n,
            "handover_timeout_s": self.handover_timeout_s,
            "safety_max_force_n": self.safety_max_force_n,
            "grip_depth_mm": self.grip_depth_mm,
            "fail_hold": self.fail_hold,
            "max_retries": self.max_retries,
            "workspace_bounds": (
                self.workspace_bounds.to_dict() if self.workspace_bounds is not None else None
            ),
        }

    def copy_with(self, **kwargs) -> "Constraints":
        return replace(self, **kwargs)


LABEL_CONSTRAINT_RULES: Dict[str, Dict[str, Any]] = {
    "cup": {"keep_level": True, "travel_speed_mm_s": 25.0, "grip_force_n": 12.0},
    "mug": {"keep_level": True, "travel_speed_mm_s": 25.0, "grip_force_n": 14.0},
    "glass": {"keep_level": True, "travel_speed_mm_s": 20.0, "grip_force_n": 10.0, "touch_force_n": 6.0},
    "bowl": {"keep_level": True, "travel_speed_mm_s": 25.0, "grip_force_n": 12.0},
    "bottle": {"keep_level": True, "travel_speed_mm_s": 30.0, "grip_force_n": 15.0},
    "medicine": {"keep_level": True, "travel_speed_mm_s": 25.0, "grip_force_n": 12.0},
    "can": {"keep_level": True, "travel_speed_mm_s": 30.0, "grip_force_n": 12.0},
    "tissue": {"grip_force_n": 8.0, "touch_force_n": 5.0},
    "sponge": {"grip_force_n": 8.0, "touch_force_n": 5.0},
    "snack": {"grip_force_n": 8.0, "touch_force_n": 5.0},
    "paper": {"grip_force_n": 8.0, "touch_force_n": 5.0},
    "card": {"grip_force_n": 10.0, "touch_force_n": 5.0, "descend_speed_mm_s": 12.0},
    "phone": {"grip_force_n": 10.0, "descend_speed_mm_s": 10.0, "touch_force_n": 6.0},
    "remote": {"grip_force_n": 10.0, "descend_speed_mm_s": 12.0, "touch_force_n": 6.0},
    "glasses": {"grip_force_n": 8.0, "descend_speed_mm_s": 10.0, "touch_force_n": 5.0},
    "spoon": {"grip_force_n": 12.0, "descend_speed_mm_s": 12.0},
    "tool": {"grip_force_n": 14.0, "descend_speed_mm_s": 15.0},
    "button": {"descend_speed_mm_s": 10.0, "touch_force_n": 6.0},
    "switch": {"descend_speed_mm_s": 10.0, "touch_force_n": 6.0},
}


def resolve_constraints(
    *,
    label: str = "",
    zone_config: Optional[ZoneConfig] = None,
    recommended_force_n: Optional[float] = None,
    overrides: Optional[Union[Constraints, Dict[str, Any]]] = None,
) -> Constraints:
    """우선순위: zones.yaml defaults → 라벨 룰 → GraspTarget 추천 힘 → Command 오버라이드."""
    merged: Dict[str, Any] = {}
    bounds = zone_config.bounds if zone_config is not None else WorkspaceBounds()
    if zone_config is not None:
        merged.update(zone_config.defaults)

    norm_label = label.strip().lower()
    if norm_label in LABEL_CONSTRAINT_RULES:
        merged.update(LABEL_CONSTRAINT_RULES[norm_label])
    else:
        for key, rule in LABEL_CONSTRAINT_RULES.items():
            if key and key in norm_label:
                merged.update(rule)
                break

    if recommended_force_n is not None and float(recommended_force_n) > 0.0:
        merged["grip_force_n"] = float(recommended_force_n)

    if isinstance(overrides, Constraints):
        return overrides.copy_with(
            workspace_bounds=overrides.workspace_bounds or bounds,
        )
    if isinstance(overrides, dict):
        for k, v in overrides.items():
            if v is not None and k != "workspace_bounds":
                merged[k] = v

    valid_keys = {
        "keep_level",
        "approach_clearance_mm",
        "transit_gripper_width_mm",
        "finger_margin_per_side_mm",
        "enable_closed_loop_refine",
        "refine_roi_radius_mm",
        "refine_max_drift_mm",
        "enable_descent_tracking",
        "track_lock_above_top_mm",
        "track_max_correction_mm",
        "track_lost_timeout_s",
        "lift_mm",
        "delivery_yaw_offset_deg",
        "travel_speed_mm_s",
        "descend_speed_mm_s",
        "joint_speed_deg_s",
        "grip_force_n",
        "touch_force_n",
        "pull_threshold_n",
        "handover_timeout_s",
        "safety_max_force_n",
        "grip_depth_mm",
        "fail_hold",
        "max_retries",
    }
    filtered = {k: v for k, v in merged.items() if k in valid_keys}
    filtered["workspace_bounds"] = bounds
    return Constraints(**filtered)


# ---------------------------------------------------------------------------
# 파트 간 데이터 계약 (`GraspTarget`, `TaskCommand`, `TaskResult`, `ExecutionEvent`)
# ---------------------------------------------------------------------------

@dataclass
class GraspTarget:
    """Part 2 → Part 3 6-DoF 파지 대상 계약 (내부 계산 mm/quat, ROS 메시지 SI 변환 지원)."""

    grasp_ok: bool = True
    reason: str = ""
    name: str = "object"
    stamp: float = 0.0
    frame_id: str = "base_link"
    camera_mm: Optional[List[float]] = None
    base_mm: Optional[List[float]] = None
    quat_xyzw: Optional[List[float]] = None       # 6-DoF RG2 grasp quat (+Z=approach, +Y=closing)
    approach_distance_mm: float = 120.0
    height_mm: float = 60.0
    width_mm: float = 50.0
    angle_deg: float = 0.0
    clearance_width_mm: float = 0.0               # <=0 means unconstrained corridor
    side_mm: float = 0.0
    score: float = 0.0
    source: str = ""
    recommended_force_n: Optional[float] = None
    grasp_z_mm: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GraspTarget":
        cam = data.get("camera_mm")
        base = data.get("base_mm")
        quat = data.get("quat_xyzw")
        rec_f = data.get("recommended_force_n")
        gz = data.get("grasp_z_mm")
        return cls(
            grasp_ok=bool(data.get("grasp_ok", True)),
            reason=str(data.get("reason", "")),
            name=str(data.get("name", "object")),
            stamp=float(data.get("stamp", 0.0)),
            frame_id=str(data.get("frame_id", "base_link")),
            camera_mm=[float(v) for v in cam[:3]] if cam is not None else None,
            base_mm=[float(v) for v in base[:3]] if base is not None else None,
            quat_xyzw=[float(v) for v in quat[:4]] if quat is not None else None,
            approach_distance_mm=float(data.get("approach_distance_mm", 120.0)),
            height_mm=float(data.get("height_mm", 60.0)),
            width_mm=float(data.get("width_mm", 50.0)),
            angle_deg=float(data.get("angle_deg", 0.0)),
            clearance_width_mm=float(data.get("clearance_width_mm", 0.0)),
            side_mm=float(data.get("side_mm", 0.0)),
            score=float(data.get("score", 0.0)),
            source=str(data.get("from", data.get("source", ""))),
            recommended_force_n=None if rec_f is None else float(rec_f),
            grasp_z_mm=None if gz is None else float(gz),
        )

    def to_dict(self) -> dict:
        return {
            "grasp_ok": self.grasp_ok,
            "reason": self.reason,
            "name": self.name,
            "stamp": self.stamp,
            "frame_id": self.frame_id,
            "camera_mm": list(self.camera_mm) if self.camera_mm is not None else None,
            "base_mm": list(self.base_mm) if self.base_mm is not None else None,
            "quat_xyzw": list(self.quat_xyzw) if self.quat_xyzw is not None else None,
            "approach_distance_mm": self.approach_distance_mm,
            "height_mm": self.height_mm,
            "width_mm": self.width_mm,
            "angle_deg": self.angle_deg,
            "clearance_width_mm": self.clearance_width_mm,
            "side_mm": self.side_mm,
            "score": self.score,
            "from": self.source,
            "recommended_force_n": self.recommended_force_n,
            "grasp_z_mm": self.grasp_z_mm,
        }


@dataclass
class RefineResult:
    """2-Step Closed-Loop (`Pre-grasp Look-again`) 서비스 응답 결과."""

    success: bool
    error_code: str = ""
    message: str = ""
    refined_target: Optional[GraspTarget] = None
    center_shift_mm: float = 0.0
    yaw_shift_deg: float = 0.0
    width_delta_mm: float = 0.0
    recommended_open_width_mm: float = 0.0


@dataclass
class DestinationSpec:
    zone: Optional[str] = None
    base_pose_mm: Optional[List[float]] = None
    slot_index: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "DestinationSpec":
        if not data:
            return cls()
        pose = data.get("base_pose_mm")
        return cls(
            zone=data.get("zone"),
            base_pose_mm=[float(v) for v in pose[:6]] if pose is not None else None,
            slot_index=data.get("slot_index"),
        )

    def to_dict(self) -> dict:
        return {
            "zone": self.zone,
            "base_pose_mm": list(self.base_pose_mm) if self.base_pose_mm is not None else None,
            "slot_index": self.slot_index,
        }


@dataclass
class ExecutionJitter:
    """실행 시점 궤적 다양화 / DART 복구 궤적 수집용 파라미터 (기본 비활성)."""

    enabled: bool = False
    approach_clearance_delta_mm: float = 0.0   # 예: 20.0 → ±20 mm 범위 균등 변형
    dart_offset_xy_mm: float = 0.0             # 예: 15.0 → 접근 시 의도적 XY 오프셋 후 중심으로 보정
    seed: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "approach_clearance_delta_mm": self.approach_clearance_delta_mm,
            "dart_offset_xy_mm": self.dart_offset_xy_mm,
            "seed": self.seed,
        }


@dataclass
class TaskCommand:
    """Part 4 → Part 3 태스크 실행 명령 계약."""

    task_id: str
    action: str
    target: Optional[GraspTarget] = None
    secondary_target: Optional[GraspTarget] = None
    destination: DestinationSpec = field(default_factory=DestinationSpec)
    constraints: Optional[Union[Constraints, Dict[str, Any]]] = None
    grip_force_n: Optional[float] = None
    speed_mm_s: Optional[float] = None
    release_mode: str = "hybrid"       # hybrid | force_pull | confirm | immediate
    raw_utterance: str = ""
    dialogue_history: List[str] = field(default_factory=list)
    gaze_context: Dict[str, Any] = field(default_factory=dict)
    execution_jitter: ExecutionJitter = field(default_factory=ExecutionJitter)
    environment: str = "real"          # real | virtual | mock | isaac_sim

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskCommand":
        tgt = data.get("target")
        sec = data.get("secondary_target")
        jit = data.get("execution_jitter") or {}
        return cls(
            task_id=str(data.get("task_id", f"task-{int(time.time())}")),
            action=str(data["action"]).strip().upper(),
            target=GraspTarget.from_dict(tgt) if isinstance(tgt, dict) else tgt,
            secondary_target=GraspTarget.from_dict(sec) if isinstance(sec, dict) else sec,
            destination=DestinationSpec.from_dict(data.get("destination")),
            constraints=data.get("constraints"),
            grip_force_n=None if data.get("grip_force_n") is None else float(data["grip_force_n"]),
            speed_mm_s=None if data.get("speed_mm_s") is None else float(data["speed_mm_s"]),
            release_mode=str(data.get("release_mode", "hybrid")).strip().lower(),
            raw_utterance=str(data.get("raw_utterance", "")),
            dialogue_history=list(data.get("dialogue_history", [])),
            gaze_context=dict(data.get("gaze_context", {})),
            execution_jitter=(
                jit if isinstance(jit, ExecutionJitter) else ExecutionJitter(
                    enabled=bool(jit.get("enabled", False)),
                    approach_clearance_delta_mm=float(jit.get("approach_clearance_delta_mm", 0.0)),
                    dart_offset_xy_mm=float(jit.get("dart_offset_xy_mm", 0.0)),
                    seed=jit.get("seed"),
                )
            ),
            environment=str(data.get("environment", "real")),
        )

    def to_dict(self) -> dict:
        c_dict = (
            self.constraints.to_dict()
            if isinstance(self.constraints, Constraints)
            else (dict(self.constraints) if isinstance(self.constraints, dict) else None)
        )
        return {
            "task_id": self.task_id,
            "action": self.action,
            "target": self.target.to_dict() if self.target is not None else None,
            "secondary_target": (
                self.secondary_target.to_dict() if self.secondary_target is not None else None
            ),
            "destination": self.destination.to_dict(),
            "constraints": c_dict,
            "grip_force_n": self.grip_force_n,
            "speed_mm_s": self.speed_mm_s,
            "release_mode": self.release_mode,
            "raw_utterance": self.raw_utterance,
            "dialogue_history": list(self.dialogue_history),
            "gaze_context": dict(self.gaze_context),
            "execution_jitter": self.execution_jitter.to_dict(),
            "environment": self.environment,
        }


@dataclass
class ExecutionEvent:
    timestamp: float
    task_id: str
    action: str
    phase: TaskPhase
    event: str
    holding_object: bool
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "task_id": self.task_id,
            "action": self.action,
            "phase": self.phase.value,
            "event": self.event,
            "holding_object": self.holding_object,
            "detail": dict(self.detail),
        }


@dataclass
class StepOutcome:
    step_type: str                     # "ArmStep" | "GripStep"
    label: str
    terminated_by: str
    duration_s: float
    final_pose: Optional[List[float]] = None
    final_joints: Optional[List[float]] = None
    final_width_mm: Optional[float] = None
    grip_detected: Optional[bool] = None
    max_force_delta_n: float = 0.0
    stop_flags: StopFlags = StopFlags.NONE
    stop_flag_names: List[str] = field(default_factory=list)
    command_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "step_type": self.step_type,
            "label": self.label,
            "terminated_by": self.terminated_by,
            "duration_s": round(self.duration_s, 4),
            "final_pose": list(self.final_pose) if self.final_pose is not None else None,
            "final_joints": list(self.final_joints) if self.final_joints is not None else None,
            "final_width_mm": self.final_width_mm,
            "grip_detected": self.grip_detected,
            "max_force_delta_n": round(self.max_force_delta_n, 3),
            "stop_flags": int(self.stop_flags),
            "stop_flag_names": list(self.stop_flag_names),
            "command_summary": dict(self.command_summary),
        }


@dataclass
class TaskResult:
    """Part 3 → Part 4 / UI / HMI 태스크 실행 최종 결과."""

    task_id: str
    action: str
    status: TaskStatus
    phase: TaskPhase
    holding_object: bool
    error_code: str = ""
    message: str = ""
    recovery_hint: str = ""
    duration_s: float = 0.0
    stop_flags: List[str] = field(default_factory=list)
    step_history: List[StepOutcome] = field(default_factory=list)
    bag_path: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "action": self.action,
            "status": self.status.value,
            "phase": self.phase.value,
            "holding_object": self.holding_object,
            "error_code": self.error_code,
            "message": self.message,
            "recovery_hint": self.recovery_hint,
            "duration_s": round(self.duration_s, 4),
            "stop_flags": list(self.stop_flags),
            "step_history": [s.to_dict() for s in self.step_history],
            "bag_path": self.bag_path,
        }


# ---------------------------------------------------------------------------
# 통일 2-원자 프리미티브 (`ArmStep` + `GripStep`)
# ---------------------------------------------------------------------------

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
    tracker: Optional["DescentTracker"] = None

    def describe(self) -> dict:
        return {
            "step_type": "ArmStep",
            "label": self.label,
            "generator": self.generator.describe(),
            "controller": self.controller.value,
            "termination": self.termination.describe(),
            "constraints": self.constraints.to_dict(),
            "timeout_s": self.timeout_s,
            "tracked": self.tracker is not None,
        }


class _BackgroundCall:
    """블로킹 호출 하나를 별도 스레드에서 실행하고 완료·예외를 확인합니다."""

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        self._exc: Optional[BaseException] = None
        self._done = threading.Event()

        def _run() -> None:
            try:
                fn(*args, **kwargs)
            except Exception as exc:
                self._exc = exc
            finally:
                self._done.set()

        threading.Thread(target=_run, name="arm_override_cmd", daemon=True).start()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float) -> bool:
        return self._done.wait(timeout)

    def raise_if_failed(self) -> None:
        if self._done.is_set() and self._exc is not None:
            raise self._exc


class DescentTracker:
    """하강 중 카메라 재측정으로 XY 목표를 계속 고치는 추적기.

    1) 추적 구간: 목표를 `상면 + lock_above_top` 높이로 두고, 별도 스레드의 재측정 결과로 XY를 갱신합니다.
    2) 고정 구간: 그 높이에서 XY를 확정하고 수직으로 파지 높이까지 내려갑니다.
       (카메라 최소 거리 안쪽 + 손가락이 물체 옆으로 들어가는 구간이라 옆으로 움직이지 않습니다.)

    기준은 항상 하강 직전 타깃이므로 누적 보정량은 `max_correction_mm`를 넘지 않습니다.
    각 이동 목표가 유한하므로 노드가 죽어도 로봇은 마지막 목표(추적 중에는 물체 위)에서 멈춥니다.
    """

    WINDOW = 3
    MAX_SPREAD_MM = 5.0        # 연속 측정 3개가 이보다 흩어지면 사용하지 않음
    DEADBAND_MM = 1.5          # 이보다 작은 변화는 명령하지 않음
    MIN_COMMAND_PERIOD_S = 0.3
    SAMPLE_PERIOD_S = 0.1
    MAX_DRIFT_REJECTS = 3
    LOCK_Z_TOL_MM = 6.0        # 고정 높이에 이만큼 가까워지면 멈추지 않고 최종 하강으로 이어감
    LOCK_XY_TOL_MM = 1.5

    def __init__(
        self,
        measure: Callable[[], "RefineResult"],
        target: "GraspTarget",
        grip_pose: Sequence[float],
        lock_z_mm: float,
        *,
        max_correction_mm: float = 20.0,
        lost_timeout_s: float = 1.5,
        on_update: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> None:
        if target.base_mm is None:
            raise ValueError("DescentTracker에는 base_mm 타깃이 필요합니다.")
        self._measure = measure
        self._ref_xy = np.asarray(target.base_mm[:2], dtype=np.float64)
        self._grip_pose = [float(v) for v in grip_pose]
        self._lock_z = float(lock_z_mm)
        self._max_corr = float(max_correction_mm)
        self._lost_timeout = float(lost_timeout_s)
        self._on_update = on_update
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: Deque[np.ndarray] = deque(maxlen=self.WINDOW)
        self._last_good_t = 0.0
        self._last_error = ""
        self._drift_rejects = 0
        self._last_cmd_t = 0.0
        self.good_count = 0
        self.locked = False
        self.offset_xy = np.zeros(2, dtype=np.float64)
        self.initial_pose = self._grip_pose[:2] + [self._lock_z] + self._grip_pose[3:]

    def start(self) -> None:
        self._last_good_t = time.monotonic()
        self._thread = threading.Thread(target=self._measure_loop, name="descent_tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _measure_loop(self) -> None:
        while not self._stop.is_set():
            try:
                res = self._measure()
            except Exception as exc:
                res = RefineResult(success=False, error_code="SERVICE_ERROR", message=str(exc))
            if self._stop.is_set():
                return
            self.add_measurement(res, time.monotonic())
            self._stop.wait(self.SAMPLE_PERIOD_S)

    def add_measurement(self, res: "RefineResult", now: float) -> None:
        tgt = res.refined_target
        with self._lock:
            if not res.success or tgt is None or tgt.base_mm is None:
                self._last_error = res.error_code or "NO_TARGET"
                if res.error_code == "DRIFT_EXCEEDED":
                    self._drift_rejects += 1
                return
            off = np.asarray(tgt.base_mm[:2], dtype=np.float64) - self._ref_xy
            if not np.all(np.isfinite(off)):
                self._last_error = "INVALID_MEASUREMENT"
                return
            if float(np.linalg.norm(off)) > self._max_corr:
                self._last_error = "DRIFT_EXCEEDED"
                self._drift_rejects += 1
                return
            self._drift_rejects = 0
            self._samples.append(off)
            self._last_good_t = now
            self.good_count += 1

    def _filtered_offset(self) -> Optional[np.ndarray]:
        if len(self._samples) < self.WINDOW:
            return None
        arr = np.asarray(self._samples)
        med = np.median(arr, axis=0)
        if float(np.max(np.linalg.norm(arr - med, axis=1))) > self.MAX_SPREAD_MM:
            return None
        return med

    def _goal(self, z_mm: float) -> List[float]:
        return [
            self._grip_pose[0] + float(self.offset_xy[0]),
            self._grip_pose[1] + float(self.offset_xy[1]),
            float(z_mm),
        ] + self._grip_pose[3:]

    def update(self, pose: Sequence[float], now: float) -> Optional[List[float]]:
        """현재 포즈를 받아 새 이동 목표가 필요하면 반환합니다. 추적 실패 시 예외를 냅니다."""
        if self.locked:
            return None
        height_txt = f"고정 높이까지 {float(pose[2]) - self._lock_z:.0f} mm 남음"
        with self._lock:
            rejects, err = self._drift_rejects, self._last_error
            lost_s = now - self._last_good_t
            filt = self._filtered_offset()
        if rejects >= self.MAX_DRIFT_REJECTS:
            raise TaskExecutionError(
                "TRACK_DRIFT_EXCEEDED",
                f"하강 중 측정한 물체 위치가 허용 보정량({self._max_corr:.0f} mm)을 연속으로 넘어 멈췄습니다 ({height_txt}).",
            )
        if lost_s > self._lost_timeout:
            raise TaskExecutionError(
                "TRACK_LOST",
                f"하강 중 {lost_s:.1f}초 동안 물체를 측정하지 못해 멈췄습니다 (원인={err or '응답 없음'}, {height_txt}).",
            )

        if (
            filt is not None
            and now - self._last_cmd_t >= self.MIN_COMMAND_PERIOD_S
            and float(np.linalg.norm(filt - self.offset_xy)) > self.DEADBAND_MM
        ):
            self.offset_xy = filt
            self._last_cmd_t = now
            self._notify("descent_track_update", pose)
            return self._goal(self._lock_z)

        goal = self._goal(self._lock_z)
        near_xy = math.hypot(pose[0] - goal[0], pose[1] - goal[1]) <= self.LOCK_XY_TOL_MM
        near_z = float(pose[2]) - self._lock_z <= self.LOCK_Z_TOL_MM
        # 유효 측정이 한 번도 확정되지 않았으면 고정 높이에서 기다립니다 (계속 없으면 위 TRACK_LOST).
        if near_xy and near_z and filt is not None:
            self.locked = True
            self._stop.set()
            self._notify("descent_track_locked", pose)
            return self._goal(self._grip_pose[2])
        return None

    def _notify(self, event: str, pose: Sequence[float]) -> None:
        if self._on_update is not None:
            self._on_update(
                event,
                {
                    "offset_x_mm": round(float(self.offset_xy[0]), 1),
                    "offset_y_mm": round(float(self.offset_xy[1]), 1),
                    "tcp_z_mm": round(float(pose[2]), 1),
                    "measurements": self.good_count,
                },
            )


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


# ---------------------------------------------------------------------------
# 백엔드 프로토콜 & 녹화기 프로토콜 & RG2 어댑터
# ---------------------------------------------------------------------------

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
        override: bool = False,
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
    try:
        from cobot2_control.rg2_gripper import RG2Gripper

        legacy = RG2Gripper(node, spin_fn=spin_fn)
        legacy.wait_ready(timeout=probe_timeout_s, wait_joint_state=False)
        return RG2LegacyAdapter(legacy, virtual_assume_grasp=virtual_assume_grasp)
    except (ImportError, GripperError):
        # 브링업보다 먼저 켜져도 노드가 죽지 않게 하고, 브링업이 뜨면 그대로 연결됩니다.
        node.get_logger().error(
            f"그리퍼({action_name})를 찾지 못했습니다. m0609_rg2_bringup이 켜져 있는지 확인하세요. "
            "브링업이 켜지기 전까지 태스크는 실패합니다."
        )
        return action_adapter


# ---------------------------------------------------------------------------
# 정리 트레이 슬롯 관리자 (`TIDY`)
# ---------------------------------------------------------------------------

class TidySlotManager:
    """정리 트레이(`tidy_tray`) 슬롯 점유 상태를 관리합니다."""

    def __init__(self, slots: Sequence[Sequence[float]]):
        self._slots: List[List[float]] = [[float(v) for v in s[:6]] for s in slots]
        self._occupied: List[Optional[str]] = [None] * len(self._slots)

    @property
    def capacity(self) -> int:
        return len(self._slots)

    def available_indices(self) -> List[int]:
        return [i for i, occ in enumerate(self._occupied) if occ is None]

    def acquire(self, item_name: str = "object", slot_index: Optional[int] = None) -> Tuple[int, List[float]]:
        if not self._slots:
            raise TaskExecutionError(
                "NO_TIDY_SLOTS",
                "config/zones.yaml에 tidy_tray 슬롯이 정의되어 있지 않습니다.",
            )
        if slot_index is not None:
            idx = int(slot_index)
            if not (0 <= idx < len(self._slots)):
                raise TaskExecutionError(
                    "INVALID_SLOT", f"유효하지 않은 정리 슬롯 인덱스입니다: {idx}"
                )
            if self._occupied[idx] is not None:
                raise TaskExecutionError(
                    "SLOT_OCCUPIED",
                    f"정리 슬롯 {idx}번은 이미 '{self._occupied[idx]}'(으)로 차 있습니다.",
                )
            return idx, list(self._slots[idx])

        for idx, occ in enumerate(self._occupied):
            if occ is None:
                return idx, list(self._slots[idx])
        raise TaskExecutionError(
            "TRAY_FULL",
            "정리 트레이의 모든 슬롯이 가득 찼습니다.",
            recovery_hint="트레이를 비우거나 슬롯 상태를 초기화하세요.",
        )

    def mark_occupied(self, idx: int, item_name: str) -> None:
        if 0 <= idx < len(self._occupied):
            self._occupied[idx] = str(item_name)

    def release(self, idx: int) -> None:
        if 0 <= idx < len(self._occupied):
            self._occupied[idx] = None

    def reset(self) -> None:
        self._occupied = [None] * len(self._slots)

    def snapshot(self) -> List[Optional[str]]:
        return list(self._occupied)


# ---------------------------------------------------------------------------
# 기하 / 계획 계산 헬퍼 (순수 파이썬)
# ---------------------------------------------------------------------------

def apply_keep_level_pose(
    target_pose: Sequence[float],
    cur_pose: Sequence[float],
    delivery_yaw_offset_deg: float = 0.0,
) -> List[float]:
    """`keep_level=True`일 때 툴 Z축이 베이스 수직 아래(`ry=180 deg`)를 유지하도록 클램프.

    불변식: 두산 ZYZ 오일러 `[rx, ry, rz]`에서 `ry=180.0`이면 회전 행렬의 `(2,2)` 성분이
    `cos(180°)=-1`이 되어 툴이 기울지 않고 수직 아래를 향합니다.
    """
    out = [float(v) for v in target_pose[:6]]
    out[3] = float(cur_pose[3])
    out[4] = 180.0
    out[5] = float(cur_pose[5]) + float(delivery_yaw_offset_deg)
    return out


def compute_minimal_open_width_mm(
    width_mm: float,
    clearance_width_mm: float = 0.0,
    *,
    margin_per_side_mm: float = 11.0,
    min_margin_per_side_mm: float = 4.0,
    pad_thickness_per_side_mm: float = 9.0,
    min_open_mm: float = 25.0,
    max_open_mm: float = MAX_WIDTH_MM,
) -> Tuple[float, bool]:
    """Compute minimal safe pre-grasp opening width [mm], clamped by neighbor corridor clearance.

    Returns `(open_width_mm, corridor_blocked)`.
    """
    w = max(5.0, float(width_mm))
    req_min = w + 2.0 * float(min_margin_per_side_mm)
    desired = max(float(min_open_mm), w + 2.0 * float(margin_per_side_mm))
    if clearance_width_mm > 0.0:
        w_cap = min(float(max_open_mm), float(clearance_width_mm) - 2.0 * float(pad_thickness_per_side_mm))
    else:
        w_cap = float(max_open_mm)
    if w_cap < req_min:
        return round(max(0.0, w_cap), 1), True
    return round(min(max(desired, req_min), w_cap), 1), False


def compute_pick_plan(
    target: GraspTarget,
    cur_pose: Sequence[float],
    zone_config: ZoneConfig,
    constraints: Constraints,
    *,
    hand_eye_matrix: Optional[np.ndarray] = None,
    jitter: Optional[ExecutionJitter] = None,
    verify_table_z: bool = False,
) -> Dict[str, Any]:
    """`GraspTarget`으로부터 안전 검증된 파지 웨이포인트 계획을 산출합니다."""
    if not target.grasp_ok:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"파지 불가 타깃입니다: {target.reason or 'grasp_ok=False'}",
        )

    if target.base_mm is not None:
        spot = np.asarray(target.base_mm[:3], dtype=np.float64)
    elif target.camera_mm is not None:
        if hand_eye_matrix is None:
            raise TaskExecutionError(
                "CALIBRATION_MISSING",
                "camera_mm만 주어졌으나 Hand-Eye 행렬(T_gripper2camera.npy)을 찾을 수 없습니다.",
            )
        tool = pose_matrix(cur_pose)
        spot = (tool @ hand_eye_matrix @ np.append(target.camera_mm[:3], 1.0))[:3]
    else:
        raise TaskExecutionError(
            "INVALID_TARGET",
            "GraspTarget에 base_mm 또는 camera_mm 좌표가 필요합니다.",
        )

    height = float(target.height_mm)
    width = float(target.width_mm)
    side_mm = float(target.side_mm)
    floor_z = float(zone_config.floor_z_mm)

    if verify_table_z:
        table_z = float(spot[2]) - height
        longer = floor_z - table_z
        if not (-15.0 < longer < 70.0):
            raise TaskExecutionError(
                "FLOOR_Z_MISMATCH",
                f"FLOOR_Z({floor_z:.1f})가 카메라 기준 작업대 높이({table_z:.1f})와 크게 다릅니다.",
            )

    if height < zone_config.min_object_height_mm:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"물체가 너무 낮아 안전 파지가 어렵습니다 (height={height:.1f} mm < {zone_config.min_object_height_mm:.1f} mm).",
        )
    if not (5.0 < width < zone_config.max_grasp_width_mm):
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"파지 가능한 폭 범위를 벗어났습니다 (width={width:.1f} mm, 허용 5~{zone_config.max_grasp_width_mm:.1f} mm).",
        )

    eff_grip_depth = (
        float(constraints.grip_depth_mm)
        if constraints.grip_depth_mm is not None
        else float(zone_config.grip_depth_mm)
    )
    if target.grasp_z_mm is not None:
        tip_above_table = max(float(target.grasp_z_mm) - floor_z, zone_config.floor_gap_mm)
    else:
        tip_above_table = max(height - eff_grip_depth, zone_config.floor_gap_mm)
    if side_mm > tip_above_table - 3.0 and side_mm > 5.0:
        raise TaskExecutionError(
            "OBSTACLE_BLOCKED",
            f"손가락 진입 경로에 인접 장애물이 감지되었습니다 (side_mm={side_mm:.1f} mm).",
        )

    bounds = constraints.workspace_bounds or zone_config.bounds
    x, y = float(spot[0]), float(spot[1])
    grip_z = max(floor_z + tip_above_table, bounds.min_z_mm)

    # 실행 시점 다양화(Jitter / DART 복구 궤적): 사후 노이즈 대신 실제 실행 웨이포인트에 적용
    clearance = float(constraints.approach_clearance_mm)
    dart_dx = 0.0
    dart_dy = 0.0
    if jitter is not None and jitter.enabled:
        rng = random.Random(jitter.seed)
        if jitter.approach_clearance_delta_mm > 0.0:
            clearance = max(
                30.0,
                clearance + rng.uniform(-jitter.approach_clearance_delta_mm, jitter.approach_clearance_delta_mm),
            )
        if jitter.dart_offset_xy_mm > 0.0:
            dart_dx = rng.uniform(-jitter.dart_offset_xy_mm, jitter.dart_offset_xy_mm)
            dart_dy = rng.uniform(-jitter.dart_offset_xy_mm, jitter.dart_offset_xy_mm)

    above_z = min(floor_z + height + clearance, bounds.max_z_mm)
    lift_z = min(max(grip_z + float(constraints.lift_mm), above_z), bounds.max_z_mm)
    travel_z = min(max(float(cur_pose[2]), above_z), bounds.max_z_mm)

    if not bounds.contains_xyz(x, y, grip_z):
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"파지 목표 좌표가 작업 영역 밖입니다: X={x:.1f}, Y={y:.1f}, Z={grip_z:.1f}",
        )

    # 6-DoF 파지 회전 행렬 (+Z = approach, +Y = closing) -> 절대 Doosan ZYZ 변환
    if target.quat_xyzw is not None and len(target.quat_xyzw) == 4:
        quat = [float(v) for v in target.quat_xyzw]
        R_grasp = Rotation.from_quat(quat).as_matrix()
    else:
        yr = math.radians(float(target.angle_deg))
        y_ax = np.array([math.cos(yr), math.sin(yr), 0.0], dtype=np.float64)
        z_ax = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        x_ax = np.cross(y_ax, z_ax)
        R_grasp = np.column_stack([x_ax, y_ax, z_ax])
        quat = [float(v) for v in Rotation.from_matrix(R_grasp).as_quat()]

    turn = grasp_quat_to_doosan_zyz(quat, cur_pose[3:6], symmetric_jaw=True)
    approach_axis = R_grasp[:, 2]

    # 6-DoF pre-grasp = p_grasp - approach_dist * approach_axis
    grip_xyz = np.array([x, y, grip_z], dtype=np.float64)
    eff_appr_dist = max(clearance, float(target.approach_distance_mm))
    pre_xyz = grip_xyz - eff_appr_dist * approach_axis
    # 수직 상방 접근일 때는 물체 상면 + clearance 이상을 보장해 손가락 끝 충돌 방지
    if float(approach_axis[2]) < -0.7:
        pre_xyz[2] = max(float(pre_xyz[2]), floor_z + height + min(clearance, 100.0))
    pre_xyz[0] = max(bounds.area_x_mm[0] + 5.0, min(bounds.area_x_mm[1] - 5.0, float(pre_xyz[0])))
    pre_xyz[1] = max(bounds.area_y_mm[0] + 5.0, min(bounds.area_y_mm[1] - 5.0, float(pre_xyz[1])))
    pre_xyz[2] = max(bounds.min_z_mm, min(bounds.max_z_mm, float(pre_xyz[2])))
    above_z = float(pre_xyz[2])
    travel_z = min(max(float(cur_pose[2]), above_z), bounds.max_z_mm)

    # DART 오프셋 경유점이 작업 영역 안에 들어올 때만 활성화
    dart_pose = None
    if (abs(dart_dx) > 1e-3 or abs(dart_dy) > 1e-3) and bounds.contains_xyz(pre_xyz[0] + dart_dx, pre_xyz[1] + dart_dy, above_z):
        dart_pose = [float(pre_xyz[0]) + dart_dx, float(pre_xyz[1]) + dart_dy, above_z] + turn

    # Pre-grasp 최소 안전 벌림 폭 (장애물 회랑 clearance_width_mm 클램핑)
    open_width, corridor_blocked = compute_minimal_open_width_mm(
        width,
        float(target.clearance_width_mm),
        margin_per_side_mm=float(constraints.finger_margin_per_side_mm),
        max_open_mm=min(MAX_WIDTH_MM, float(zone_config.max_grasp_width_mm)),
    )
    if corridor_blocked:
        raise TaskExecutionError(
            "OBSTACLE_BLOCKED",
            f"인접 장애물 회랑({target.clearance_width_mm:.1f} mm)이 물체 폭({width:.1f} mm) 대비 좁아 개방 불가합니다.",
        )

    return {
        "spot_mm": [x, y, float(spot[2])],
        "tip_above_table_mm": tip_above_table,
        "approach_axis": [float(v) for v in approach_axis],
        "up": [float(cur_pose[0]), float(cur_pose[1]), travel_z, float(cur_pose[3]), float(cur_pose[4]), float(cur_pose[5])],
        "over": [float(pre_xyz[0]), float(pre_xyz[1]), travel_z] + turn,
        "dart_above": dart_pose,
        "above": [float(pre_xyz[0]), float(pre_xyz[1]), float(pre_xyz[2])] + turn,
        "grip": [x, y, grip_z] + turn,
        "lift": [x, y, lift_z] + turn,
        "open_width_mm": open_width,
        "transit_width_mm": float(constraints.transit_gripper_width_mm),
    }


def compute_place_on_object_pose(
    held_target: GraspTarget,
    secondary_target: GraspTarget,
    cur_pose: Sequence[float],
    zone_config: ZoneConfig,
    constraints: Constraints,
    *,
    tip_above_table_mm: float,
    hand_eye_matrix: Optional[np.ndarray] = None,
) -> List[float]:
    """2차 대상 물체 상면 위에 들고 있는 물체를 올려놓기 위한 6D 목표 포즈 계산."""
    if not secondary_target.grasp_ok:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"2차 배치 대상이 유효하지 않습니다: {secondary_target.reason or 'grasp_ok=False'}",
        )
    if secondary_target.base_mm is not None:
        spot = np.asarray(secondary_target.base_mm[:3], dtype=np.float64)
    elif secondary_target.camera_mm is not None:
        if hand_eye_matrix is None:
            raise TaskExecutionError(
                "CALIBRATION_MISSING",
                "secondary_target에 camera_mm만 주어졌으나 Hand-Eye 행렬이 없습니다.",
            )
        tool = pose_matrix(cur_pose)
        spot = (tool @ hand_eye_matrix @ np.append(secondary_target.camera_mm[:3], 1.0))[:3]
    else:
        raise TaskExecutionError(
            "INVALID_TARGET",
            "secondary_target에 base_mm 또는 camera_mm 좌표가 필요합니다.",
        )

    bounds = constraints.workspace_bounds or zone_config.bounds
    z_top = float(zone_config.floor_z_mm) + float(secondary_target.height_mm)
    # 불변식: 파지 시 물체 바닥은 TCP보다 `tip_above_table_mm` 아래에 위치하므로
    #        2차 물체 상면 `z_top`에 바닥이 닿을 때 TCP Z = z_top + tip_above_table_mm
    z_place = max(
        z_top + max(float(tip_above_table_mm), float(zone_config.floor_gap_mm)),
        bounds.min_z_mm,
    )
    if not bounds.contains_xyz(float(spot[0]), float(spot[1]), z_place):
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"2차 물체 상면 배치 좌표가 작업 영역 밖입니다: X={spot[0]:.1f}, Y={spot[1]:.1f}, Z={z_place:.1f}",
        )
    return [
        float(spot[0]),
        float(spot[1]),
        z_place,
        float(cur_pose[3]),
        180.0,
        float(cur_pose[5]) + float(constraints.delivery_yaw_offset_deg),
    ]


# ---------------------------------------------------------------------------
# SkillRegistry & Wave 1~3 카탈로그
# ---------------------------------------------------------------------------

SkillHandler = Callable[["TaskExecutor", TaskCommand, "_RunContext"], str]


class SkillRegistry:
    """넓은 태스크 카탈로그를 미리 등록하고 Wave 1~3을 단계적으로 채우는 레지스트리."""

    def __init__(self) -> None:
        self._handlers: Dict[str, Optional[SkillHandler]] = {}
        self._meta: Dict[str, Dict[str, Any]] = {}
        self._aliases: Dict[str, str] = {}

    def register(
        self,
        action: str,
        handler: Optional[SkillHandler],
        *,
        wave: int,
        description: str = "",
        aliases: Sequence[str] = (),
    ) -> None:
        key = action.strip().upper()
        self._handlers[key] = handler
        self._meta[key] = {
            "action": key,
            "wave": int(wave),
            "implemented": handler is not None,
            "description": description,
            "aliases": [a.strip().upper() for a in aliases],
        }
        for alias in aliases:
            self._aliases[alias.strip().upper()] = key

    def resolve_name(self, action: str) -> str:
        key = action.strip().upper()
        return self._aliases.get(key, key)

    def get(self, action: str) -> Tuple[str, Optional[SkillHandler], bool]:
        """`(canonical_name, handler_or_none, exists_in_catalog)` 반환."""
        canonical = self.resolve_name(action)
        if canonical not in self._handlers:
            return canonical, None, False
        return canonical, self._handlers[canonical], True

    def list_skills(self) -> List[Dict[str, Any]]:
        return [dict(v) for v in self._meta.values()]


@dataclass
class _RunContext:
    task_id: str
    action: str
    constraints: Constraints
    cancel_event: Optional[threading.Event]
    confirm_event: Optional[threading.Event]
    recorder: Optional[EpisodeRecorderProtocol]
    phase: TaskPhase = TaskPhase.PRECHECK
    holding_object: bool = False
    step_history: List[StepOutcome] = field(default_factory=list)
    tip_above_table_mm: float = 8.0


# ---------------------------------------------------------------------------
# TaskExecutor (`ArmStep` / `GripStep` 단일 실행 엔진 + Fail-Hold 안전 복구)
# ---------------------------------------------------------------------------

class TaskExecutor:
    """`ArmStep` + `GripStep` 기반 Wave 1 로봇팔 태스크 실행기."""

    def __init__(
        self,
        arm: ArmBackend,
        gripper: GripperBackend,
        *,
        zone_config: Optional[ZoneConfig] = None,
        registry: Optional[SkillRegistry] = None,
        event_callback: Optional[Callable[[ExecutionEvent], None]] = None,
        hand_eye_matrix: Optional[np.ndarray] = None,
        grasp_refiner: Optional[Callable[[GraspTarget, Constraints], RefineResult]] = None,
    ):
        self.arm = arm
        self.gripper = gripper
        self.zone_config = zone_config if zone_config is not None else load_zone_config()
        self.registry = registry if registry is not None else build_default_registry()
        self.event_callback = event_callback
        self._hand_eye_matrix = hand_eye_matrix
        self._grasp_refiner = grasp_refiner
        self.tidy_slots = TidySlotManager(self.zone_config.tidy_slots)
        self._holding_object: bool = False

    @property
    def holding_object(self) -> bool:
        return self._holding_object

    def _load_hand_eye(self) -> Optional[np.ndarray]:
        if self._hand_eye_matrix is not None:
            return self._hand_eye_matrix
        p = self.zone_config.resolve_hand_eye_path()
        if p is not None and p.is_file():
            self._hand_eye_matrix = np.load(p)
            return self._hand_eye_matrix
        return None

    def _emit_event(
        self,
        ctx: _RunContext,
        phase: TaskPhase,
        event: str,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        ctx.phase = phase
        ev = ExecutionEvent(
            timestamp=time.time(),
            task_id=ctx.task_id,
            action=ctx.action,
            phase=phase,
            event=event,
            holding_object=ctx.holding_object,
            detail=detail or {},
        )
        if self.event_callback is not None:
            self.event_callback(ev)
        if ctx.recorder is not None:
            ctx.recorder.record_task_event(ev.to_dict())

    def _log_info(self, line: str) -> None:
        """노드 로그 파일에 한 줄 남깁니다. 기록 실패가 동작이나 안전 감시를 막지 않습니다."""
        try:
            self.arm.node.get_logger().info(line)
        except Exception:
            pass

    def _log_force_trace(
        self, label: str, base_force: np.ndarray, trace: Sequence[Tuple[float, Optional[float], np.ndarray, float]]
    ) -> None:
        """스텝 동안의 외력 변화를 한 줄로 남깁니다. 항목: 경과초/Z(mm)/[Fx,Fy,Fz]/기준 대비 변화량(N)."""
        try:
            rows = " ".join(
                f"{t:.2f}s/{'-' if z is None else format(z, '.0f')}/"
                f"[{f[0]:.1f},{f[1]:.1f},{f[2]:.1f}]/{d:.1f}"
                for t, z, f, d in trace
            )
            b = base_force
            self._log_info(f"[Force {label}] base=[{b[0]:.1f},{b[1]:.1f},{b[2]:.1f}] {rows}")
        except Exception:
            pass

    def _safe_stop_arm(self) -> None:
        try:
            self.arm.stop(stop_mode=2, timeout=2.0)
        except Exception:
            self.arm.moving = False

    # ----- 통일 프리미티브 실행: ArmStep -----

    def execute_arm_step(
        self,
        step: ArmStep,
        *,
        cancel_event: Optional[threading.Event] = None,
        recorder: Optional[EpisodeRecorderProtocol] = None,
    ) -> StepOutcome:
        """단일 `ArmStep(Generator + Controller + Termination + Constraints)` 실행 루프."""
        if step.controller != ControllerType.POSITION:
            raise TaskExecutionError(
                "NOT_IMPLEMENTED",
                f"ControllerType.{step.controller.value}는 2·3차 확장 예약 항목입니다.",
            )

        constraints = step.constraints
        bounds = constraints.workspace_bounds or self.zone_config.bounds
        step.termination.reset()

        start_pose: Optional[List[float]] = None
        goal_pose: Optional[List[float]] = None
        start_joints: Optional[List[float]] = None
        goal_joints: Optional[List[float]] = None
        cmd_summary = step.describe()
        ref = 0

        if isinstance(step.generator, TargetPose):
            ref = step.generator.ref
            start_pose = self.arm.get_pose(ref=ref)
            raw_goal = (
                [start_pose[i] + step.generator.pose_mm[i] for i in range(6)]
                if step.generator.relative
                else list(step.generator.pose_mm)
            )
            if constraints.keep_level:
                raw_goal = apply_keep_level_pose(
                    raw_goal, start_pose, delivery_yaw_offset_deg=0.0
                )
            if ref == 0 and not bounds.contains_xyz(raw_goal[0], raw_goal[1], raw_goal[2]):
                raise TaskExecutionError(
                    "OUT_OF_WORKSPACE",
                    f"ArmStep({step.label}) 목표가 작업 영역 밖입니다: "
                    f"({raw_goal[0]:.1f}, {raw_goal[1]:.1f}, {raw_goal[2]:.1f})",
                )
            goal_pose = raw_goal
            vel = step.generator.vel_mm_s or constraints.travel_speed_mm_s
            far_mm = math.dist(start_pose[:3], goal_pose[:3])
            default_limit = far_mm / max(1.0, vel) * 2.5 + 15.0
            cmd_summary["resolved_goal_pose"] = list(goal_pose)
            cmd_summary["resolved_vel_mm_s"] = vel
        elif isinstance(step.generator, TargetJoints):
            start_joints = self.arm.get_joints()
            goal_joints = (
                [start_joints[i] + step.generator.joints_deg[i] for i in range(6)]
                if step.generator.relative
                else list(step.generator.joints_deg)
            )
            vel_j = step.generator.vel_deg_s or constraints.joint_speed_deg_s
            max_deg = joint_gap(start_joints, goal_joints)
            default_limit = max_deg / max(1.0, vel_j) * 2.5 + 15.0
            cmd_summary["resolved_goal_joints"] = list(goal_joints)
            cmd_summary["resolved_vel_deg_s"] = vel_j
        elif isinstance(step.generator, HoldCurrent):
            start_pose = self.arm.get_pose(ref=0)
            default_limit = max(1.0, float(constraints.handover_timeout_s) + 5.0)
        else:
            raise TaskExecutionError(
                "NOT_IMPLEMENTED",
                f"지원하지 않는 Generator입니다: {type(step.generator).__name__}",
            )

        if recorder is not None:
            recorder.record_primitive_cmd(cmd_summary)

        base_force = np.asarray(self.arm.get_tool_force(ref=ref), dtype=np.float64)
        safety_limit = float(constraints.safety_max_force_n)
        limit_s = float(step.timeout_s) if step.timeout_s is not None else default_limit
        max_delta_seen = 0.0

        # 명령 송출 (`HoldCurrent`는 변위 0 유지이므로 이동 명령 생략)
        if isinstance(step.generator, TargetPose):
            assert goal_pose is not None
            assert start_pose is not None
            d_start, a_start = pose_gap(start_pose, goal_pose)
            if d_start < 1.0 and a_start < 1.0 and isinstance(step.termination, ReachPose):
                return StepOutcome(
                    step_type="ArmStep",
                    label=step.label,
                    terminated_by=f"AlreadyAtGoal(d={d_start:.2f}mm, r={a_start:.2f}deg)",
                    duration_s=0.0,
                    final_pose=list(start_pose),
                    max_force_delta_n=0.0,
                    stop_flags=StopFlags.REACHED,
                    stop_flag_names=["REACHED"],
                    command_summary=cmd_summary,
                )
            vel = step.generator.vel_mm_s or constraints.travel_speed_mm_s
            acc = max(vel, min(vel * 2.5, 80.0))
            try:
                self.arm.send_move_line(
                    goal_pose,
                    vel,
                    acc,
                    rot_vel=step.generator.rot_vel_deg_s,
                    rot_acc=max(step.generator.rot_vel_deg_s, min(step.generator.rot_vel_deg_s * 2.0, 60.0)),
                    ref=ref,
                    mode=0,
                )
            except ArmError as exc:
                raise ArmError(
                    f"[{step.label}] {exc} | start={[round(v, 1) for v in start_pose]} -> goal={[round(v, 1) for v in goal_pose]}"
                ) from exc
        elif isinstance(step.generator, TargetJoints):
            assert goal_joints is not None
            vel_j = step.generator.vel_deg_s or constraints.joint_speed_deg_s
            acc_j = max(vel_j, min(vel_j * 2.0, 60.0))
            self.arm.send_move_joint(goal_joints, vel_j, acc_j, mode=0)

        begin = quiet_since = time.monotonic()
        deadline = begin + limit_s
        last_pose = start_pose
        last_joints = start_joints
        is_hold = isinstance(step.generator, HoldCurrent)
        motion_started = False
        force_trace: List[Tuple[float, Optional[float], np.ndarray, float]] = []
        last_sample: Optional[Tuple[float, Optional[float], np.ndarray, float]] = None
        override_cmd: Optional[_BackgroundCall] = None
        if step.tracker is not None:
            step.tracker.start()

        try:
            while True:
                self.arm.spin_once(step.poll_dt_s)
                now = time.monotonic()

                # --- 1단계: 단일 틱 내 모든 종료·이상 조건을 단락 없이 StopFlags 비트마스크로 수집 ---
                flags = StopFlags.NONE
                reasons: List[str] = []

                if cancel_event is not None and cancel_event.is_set():
                    flags |= StopFlags.CANCELED

                state = self.arm.get_robot_state()
                if state not in (1, 2):
                    flags |= StopFlags.ROBOT_FAULT

                cur_force = np.asarray(self.arm.get_tool_force(ref=ref), dtype=np.float64)
                delta_norm = force_delta_norm(cur_force, base_force)
                if delta_norm > max_delta_seen:
                    max_delta_seen = delta_norm
                if hasattr(self.arm, "update_force_delta"):
                    self.arm.update_force_delta(delta_norm)
                if safety_limit > 0.0 and delta_norm > safety_limit:
                    flags |= StopFlags.SAFETY_FORCE

                here_pose: Optional[List[float]] = None
                here_joints: Optional[List[float]] = None
                busy = False
                if isinstance(step.generator, TargetPose):
                    here_pose = self.arm.get_pose(ref=ref)
                    busy = bool(self.arm.is_motion_busy() or (state == 2))
                    d_step, r_step = pose_gap(here_pose, last_pose or here_pose)
                    if busy or d_step > 0.2 or r_step > 0.2:
                        motion_started = True
                        quiet_since = now
                        last_pose = here_pose
                elif isinstance(step.generator, TargetJoints):
                    here_joints = self.arm.get_joints()
                    busy = bool(self.arm.is_joint_motion_busy() or (state == 2))
                    if busy or joint_gap(here_joints, last_joints or here_joints) > 0.15:
                        motion_started = True
                        quiet_since = now
                        last_joints = here_joints
                else:
                    here_pose = self.arm.get_pose(ref=0)

                last_sample = (now - begin, here_pose[2] if here_pose else None, cur_force, delta_norm)
                if not force_trace or last_sample[0] - force_trace[-1][0] >= 0.25:
                    force_trace.append(last_sample)

                if override_cmd is not None:
                    override_cmd.raise_if_failed()
                    if override_cmd.done:
                        override_cmd = None
                    quiet_since = now

                if (
                    step.tracker is not None
                    and override_cmd is None
                    and here_pose is not None
                    and not (flags & FAULT_STOP_MASK)
                ):
                    new_goal = step.tracker.update(here_pose, now)
                    if new_goal is not None and cancel_event is not None and cancel_event.is_set():
                        new_goal = None  # 취소 직후에는 새 이동을 보내지 않음 (다음 틱에서 정지 처리)
                    if new_goal is not None:
                        if not bounds.contains_xyz(new_goal[0], new_goal[1], new_goal[2]):
                            raise TaskExecutionError(
                                "OUT_OF_WORKSPACE",
                                f"ArmStep({step.label}) 보정 목표가 작업 영역 밖입니다: "
                                f"({new_goal[0]:.1f}, {new_goal[1]:.1f}, {new_goal[2]:.1f})",
                            )
                        # 제어기는 새 목표를 받아들이는 데 0.5초 이상 걸릴 수 있습니다(가상 제어기 실측 약 0.56초).
                        # 그동안에도 외력·취소 감시가 계속 돌도록 별도 스레드에서 보냅니다.
                        override_cmd = _BackgroundCall(
                            self.arm.send_move_line,
                            list(new_goal),
                            vel,
                            acc,
                            rot_vel=step.generator.rot_vel_deg_s,
                            rot_acc=max(
                                step.generator.rot_vel_deg_s, min(step.generator.rot_vel_deg_s * 2.0, 60.0)
                            ),
                            ref=ref,
                            mode=0,
                            override=True,
                        )
                        goal_pose = new_goal
                        cmd_summary["resolved_goal_pose"] = list(new_goal)
                        quiet_since = now
                        motion_started = False
                        busy = True
                        deadline = now + math.dist(here_pose[:3], new_goal[:3]) / max(1.0, vel) * 2.5 + 15.0

                obs = StepObservation(
                    now_s=now,
                    elapsed_s=now - begin,
                    quiet_s=now - quiet_since,
                    pose=here_pose,
                    goal_pose=goal_pose,
                    joints=here_joints,
                    goal_joints=goal_joints,
                    force=cur_force,
                    base_force=base_force,
                    busy=busy,
                    robot_state=state,
                )

                term_flags, term_reasons = step.termination.evaluate(obs)
                if step.tracker is not None and not step.tracker.locked:
                    # 추적 구간의 중간 목표 도달은 하강 완료가 아닙니다.
                    term_flags &= ~StopFlags.REACHED
                    term_reasons = []
                    if goal_pose is not None and here_pose is not None:
                        if math.dist(here_pose[:3], goal_pose[:3]) <= 2.0:
                            quiet_since = now  # 고정 높이에서 측정을 기다리는 중 (TRACK_LOST가 상한)
                flags |= term_flags
                reasons.extend(term_reasons)

                short_stop_detail = ""
                short_quiet_s = 0.65 if motion_started else 1.20
                short_begin_s = 0.45 if motion_started else 1.20
                if (
                    not is_hold
                    and not (flags & StopFlags.REACHED)
                    and not busy
                    and (now - quiet_since >= short_quiet_s)
                    and (now - begin >= short_begin_s)
                ):
                    flags |= StopFlags.SHORT_STOP
                    if goal_pose is not None and here_pose is not None:
                        left_mm, left_deg = pose_gap(here_pose, goal_pose)
                        short_stop_detail = (
                            f"ArmStep({step.label})이 목표까지 {left_mm:.1f} mm, {left_deg:.1f}도 남기고 멈췄습니다."
                        )
                    elif goal_joints is not None and here_joints is not None:
                        left_deg = joint_gap(here_joints, goal_joints)
                        short_stop_detail = (
                            f"ArmStep({step.label})이 목표 관절각까지 {left_deg:.1f}도 남기고 멈췄습니다."
                        )

                if now > deadline:
                    flags |= StopFlags.STEP_TIMEOUT

                # --- 2단계: 수집된 비트마스크 전체를 단일 정책 함수로 판정·분기 ---
                if flags != StopFlags.NONE:
                    decision = resolve_stop_decision(
                        flags,
                        reasons,
                        is_hold=is_hold,
                        step_label=step.label,
                        robot_state=state,
                        delta_norm=delta_norm,
                        safety_limit=safety_limit,
                        short_stop_detail=short_stop_detail,
                        limit_s=limit_s,
                    )
                    if decision.should_stop_arm:
                        self._safe_stop_arm()
                        if override_cmd is not None:
                            # 정지와 엇갈려 늦게 접수된 새 목표로 다시 움직이지 않도록 한 번 더 정지
                            override_cmd.wait(3.0)
                            self._safe_stop_arm()
                    self.arm.moving = False

                    if decision.is_fault:
                        if decision.exception_kind == "ArmForceExceeded":
                            exc: Exception = ArmForceExceeded(
                                delta_norm, safety_limit, decision.message
                            )
                        elif decision.exception_kind == "ArmCanceled":
                            exc = ArmCanceled(decision.message)
                        else:
                            exc = ArmError(decision.message)
                        setattr(exc, "stop_flags", decision.flags)
                        setattr(exc, "stop_flag_names", list(decision.flag_names))
                        raise exc

                    return StepOutcome(
                        step_type="ArmStep",
                        label=step.label,
                        terminated_by=decision.terminated_by,
                        duration_s=now - begin,
                        final_pose=here_pose,
                        final_joints=here_joints,
                        max_force_delta_n=max_delta_seen,
                        stop_flags=decision.flags,
                        stop_flag_names=list(decision.flag_names),
                        command_summary=cmd_summary,
                    )
        except (TaskExecutionError, ArmError):
            if step.tracker is not None:
                self._safe_stop_arm()
                if override_cmd is not None:
                    override_cmd.wait(3.0)
                    self._safe_stop_arm()
            raise
        finally:
            if step.tracker is not None:
                step.tracker.stop()
            self.arm.moving = False
            if last_sample is not None and (not force_trace or force_trace[-1] is not last_sample):
                force_trace.append(last_sample)
            self._log_force_trace(step.label, base_force, force_trace)

    # ----- 통일 프리미티브 실행: GripStep -----

    def execute_grip_step(
        self,
        step: GripStep,
        *,
        cancel_event: Optional[threading.Event] = None,
        recorder: Optional[EpisodeRecorderProtocol] = None,
    ) -> StepOutcome:
        """단일 `GripStep(width_mm, force_n, expect_object)` 실행 + 사후 조건 검증."""
        cmd_summary = step.describe()
        if recorder is not None:
            recorder.record_primitive_cmd(cmd_summary)

        begin = time.monotonic()
        fb = self.gripper.move_to_width(
            step.width_mm,
            step.force_n,
            wait=True,
            cancel_event=cancel_event,
            timeout=step.timeout_s,
        )
        duration = time.monotonic() - begin
        self._log_info(
            f"[Grip {step.label}] 목표 폭={step.width_mm:.1f}mm, 실제 폭={fb.width_mm}mm, "
            f"파지 감지={fb.grip_detected}, 걸린 시간={duration:.2f}s"
        )

        if step.expect_object is True:
            closed_empty = (
                step.min_grip_width_mm > 0.0
                and fb.width_mm is not None
                and float(fb.width_mm) <= float(step.min_grip_width_mm)
            )
            if (not fb.grip_detected) or closed_empty:
                reason = (
                    f"최소 파지 폭 이하로 닫혀 빈손/미끄러짐으로 판정 "
                    f"(width={fb.width_mm:.1f} <= {step.min_grip_width_mm:.1f} mm)"
                    if closed_empty and fb.grip_detected
                    else f"물체가 감지되지 않았습니다 (width={fb.width_mm}, force={step.force_n:.1f} N)"
                )
                raise GraspMissedError(f"GripStep({step.label}) 완료 후 {reason}.")

        return StepOutcome(
            step_type="GripStep",
            label=step.label,
            terminated_by="GripStalled" if fb.stalled else "GripReached",
            duration_s=duration,
            final_width_mm=fb.width_mm,
            grip_detected=fb.grip_detected,
            command_summary=cmd_summary,
        )

    # ----- 공통 파지 서브루틴 (`pick`) -----

    def _execute_pick(self, command: TaskCommand, ctx: _RunContext) -> Dict[str, Any]:
        if command.target is None:
            raise TaskExecutionError("INVALID_TARGET", f"{ctx.action} 태스크에는 target이 필요합니다.")

        self._emit_event(ctx, TaskPhase.PRECHECK, "plan_pick", {"target": command.target.name})
        cur_pose = self.arm.get_pose(ref=0)
        bounds = ctx.constraints.workspace_bounds or self.zone_config.bounds

        # 기동 직후 upright home([0,0,0,0,0,0] → XY=(0, 6), Z≈1050 mm)처럼 작업 영역 밖에서
        # 시작하면 수직 pick_up이 OUT_OF_WORKSPACE로 즉시 실패하고 특이점 위험도 있으므로,
        # 먼저 관절 공간으로 관찰 자세(lookout_joints_deg)에 안전하게 진입한 뒤 계획을 세웁니다.
        if (
            not bounds.contains_xy(cur_pose[0], cur_pose[1])
            or float(cur_pose[2]) > bounds.max_z_mm
        ):
            self._emit_event(
                ctx,
                TaskPhase.APPROACH,
                "unfold_to_lookout",
                {"from_pose": [round(float(v), 1) for v in cur_pose[:3]]},
            )
            ctx.step_history.append(
                self.execute_arm_step(
                    ArmStep(
                        generator=TargetJoints(
                            self.zone_config.lookout_joints_deg,
                            vel_deg_s=ctx.constraints.joint_speed_deg_s,
                        ),
                        termination=ReachPose(),
                        constraints=ctx.constraints,
                        label="pick_unfold_lookout",
                    ),
                    cancel_event=ctx.cancel_event,
                    recorder=ctx.recorder,
                )
            )
            cur_pose = self.arm.get_pose(ref=0)

        plan = compute_pick_plan(
            command.target,
            cur_pose,
            self.zone_config,
            ctx.constraints,
            hand_eye_matrix=self._load_hand_eye(),
            jitter=command.execution_jitter,
        )
        ctx.tip_above_table_mm = float(plan["tip_above_table_mm"])

        # 1) 좁은 그리퍼 폭으로 Transit 준비 (넓게 벌린 채 이동 금지 -> 스윕 볼륨 최소화)
        transit_w = float(plan["transit_width_mm"])
        cur_grip_w = None
        try:
            cur_grip_w = self.gripper.get_width_mm()
        except Exception:
            cur_grip_w = None
        if cur_grip_w is None or float(cur_grip_w) > transit_w + 5.0:
            self._emit_event(ctx, TaskPhase.APPROACH, "narrow_gripper_transit", {"width_mm": transit_w})
            narrow = self.execute_grip_step(
                GripStep(
                    width_mm=transit_w,
                    force_n=ctx.constraints.grip_force_n,
                    expect_object=None,
                    label="transit_narrow",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
            ctx.step_history.append(narrow)
            self._reject_if_gripper_occupied(ctx, narrow, transit_w, cur_grip_w)

        # 2) 좁은 폭 상태로 6-DoF Pre-grasp까지 이동 (pick_up -> pick_over -> [DART] -> pick_above)
        self._emit_event(ctx, TaskPhase.APPROACH, "move_to_pre_grasp", {"spot_mm": plan["spot_mm"]})
        travel_c = ctx.constraints.copy_with(keep_level=False)
        for lbl, pose in (
            ("pick_up", plan["up"]),
            ("pick_over", plan["over"]),
            *([] if plan["dart_above"] is None else [("pick_dart_offset", plan["dart_above"])]),
            ("pick_above", plan["above"]),
        ):
            ctx.step_history.append(
                self.execute_arm_step(
                    ArmStep(
                        generator=TargetPose(pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                        termination=ReachPose(),
                        constraints=travel_c,
                        label=lbl,
                    ),
                    cancel_event=ctx.cancel_event,
                    recorder=ctx.recorder,
                )
            )

        # 3) 2-Step Closed-Loop (`Pre-grasp Look-again`): 근접 RGB-D 재관측 + 재중심화 + 최소 개방 폭 산출
        if ctx.constraints.enable_closed_loop_refine and self._grasp_refiner is not None:
            # 손목 카메라 진동 안정화 대기 (취소 즉시 반응)
            if ctx.cancel_event is not None and ctx.cancel_event.wait(0.15):
                raise ArmCanceled("Pre-grasp 재관측 대기 중 취소되었습니다.")
            elif ctx.cancel_event is None:
                time.sleep(0.15)
            self._emit_event(ctx, TaskPhase.APPROACH, "pre_grasp_refine_start")
            ref = self._grasp_refiner(command.target, ctx.constraints)
            for _ in range(REFINE_LOST_RETRIES):
                # 한 프레임의 깊이가 비었을 수 있으므로, 멈춘 자세에서 새 프레임으로 다시 잽니다.
                if ref.success or ref.error_code != "TARGET_LOST":
                    break
                if ctx.cancel_event is not None and ctx.cancel_event.is_set():
                    raise ArmCanceled("Pre-grasp 재관측 중 취소되었습니다.")
                self._emit_event(ctx, TaskPhase.APPROACH, "pre_grasp_refine_retry", {"message": ref.message})
                ref = self._grasp_refiner(command.target, ctx.constraints)
            if not ref.success:
                if ref.error_code in ("DRIFT_EXCEEDED", "OBSTACLE_BLOCKED", "TARGET_LOST"):
                    raise TaskExecutionError(ref.error_code, ref.message)
                self._emit_event(
                    ctx,
                    TaskPhase.APPROACH,
                    "pre_grasp_refine_fallback",
                    {"error_code": ref.error_code, "message": ref.message},
                )
            elif ref.refined_target is not None:
                cur_pre_pose = self.arm.get_pose(ref=0)
                first_width_mm = float(command.target.width_mm)
                height_change_mm = float(ref.refined_target.height_mm) - float(command.target.height_mm)
                if abs(height_change_mm) > REFINE_MAX_HEIGHT_CHANGE_MM:
                    raise TaskExecutionError(
                        "REFINE_IMPLAUSIBLE",
                        f"재관측한 물체 높이가 처음과 너무 다릅니다 "
                        f"({float(command.target.height_mm):.0f} -> {float(ref.refined_target.height_mm):.0f} mm). "
                        "그리퍼에 물체가 남아 있거나 다른 물체가 가리는지 확인한 뒤 다시 클릭하세요.",
                    )
                command.target = ref.refined_target
                plan = compute_pick_plan(
                    command.target,
                    cur_pre_pose,
                    self.zone_config,
                    ctx.constraints,
                    hand_eye_matrix=self._load_hand_eye(),
                    jitter=None,
                )
                if ref.recommended_open_width_mm > 0.0:
                    plan["open_width_mm"] = float(ref.recommended_open_width_mm)
                if float(command.target.clearance_width_mm) <= 0.0:
                    # 근접 화면에서는 물체 일부만 보여 폭이 작게 나올 수 있습니다. 옆에 장애물이 없으면
                    # 처음 잰 폭도 들어갈 만큼 벌려 손가락이 물체 위를 누르지 않게 합니다.
                    first_open_mm, _ = compute_minimal_open_width_mm(
                        first_width_mm,
                        margin_per_side_mm=float(ctx.constraints.finger_margin_per_side_mm),
                        max_open_mm=min(MAX_WIDTH_MM, float(self.zone_config.max_grasp_width_mm)),
                    )
                    plan["open_width_mm"] = max(float(plan["open_width_mm"]), first_open_mm)
                ctx.tip_above_table_mm = float(plan["tip_above_table_mm"])
                self._emit_event(
                    ctx,
                    TaskPhase.APPROACH,
                    "pre_grasp_refined",
                    {
                        "center_shift_mm": round(ref.center_shift_mm, 1),
                        "yaw_shift_deg": round(ref.yaw_shift_deg, 1),
                        "width_mm": round(command.target.width_mm, 1),
                        "open_width_mm": round(plan["open_width_mm"], 1),
                        "clearance_width_mm": round(command.target.clearance_width_mm, 1),
                    },
                )
                d_pre, a_pre = pose_gap(cur_pre_pose, plan["above"])
                if d_pre > 2.5 or a_pre > 2.0:
                    ctx.step_history.append(
                        self.execute_arm_step(
                            ArmStep(
                                generator=TargetPose(
                                    plan["above"],
                                    vel_mm_s=min(25.0, ctx.constraints.travel_speed_mm_s),
                                ),
                                termination=ReachPose(),
                                constraints=travel_c,
                                label="pick_recenter",
                            ),
                            cancel_event=ctx.cancel_event,
                            recorder=ctx.recorder,
                        )
                    )

        # 4) Pre-grasp 도착 후에만 필요한 최소 폭만큼 개방 (Open ONLY at Pre-grasp)
        self._emit_event(
            ctx,
            TaskPhase.APPROACH,
            "pre_open_gripper",
            {"open_width_mm": round(float(plan["open_width_mm"]), 1)},
        )
        ctx.step_history.append(
            self.execute_grip_step(
                GripStep(
                    width_mm=plan["open_width_mm"],
                    force_n=ctx.constraints.grip_force_n,
                    expect_object=None,
                    label="pre_open",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )

        # 5) 6-DoF 단거리 최종 접근 하강 (저속 + 비상 외력 감시)
        tracker = self._make_descent_tracker(command.target, plan, ctx)
        self._emit_event(ctx, TaskPhase.DESCEND, "descend_to_grasp", {"tracking": tracker is not None})
        ctx.step_history.append(
            self.execute_arm_step(
                ArmStep(
                    generator=TargetPose(
                        plan["grip"] if tracker is None else tracker.initial_pose,
                        vel_mm_s=ctx.constraints.descend_speed_mm_s,
                    ),
                    termination=ReachPose(),
                    constraints=travel_c,
                    label="pick_descend",
                    tracker=tracker,
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )

        if tracker is not None:
            # 이후 후퇴·들어올리기도 보정된 XY 기준으로 수직 이동
            dx, dy = float(tracker.offset_xy[0]), float(tracker.offset_xy[1])
            for key in ("above", "grip", "lift"):
                plan[key] = [plan[key][0] + dx, plan[key][1] + dy] + list(plan[key][2:])
            plan["spot_mm"] = [plan["spot_mm"][0] + dx, plan["spot_mm"][1] + dy, plan["spot_mm"][2]]

        # 파지 (`expect_object=True`, 실기 RG2 빈손 닫힘 1.0~1.5mm 오탐 방지를 위해 최소 폭 병행 검사)
        t_lbl = (command.target.name or "").strip().lower()
        thin_object = any(k in t_lbl for k in ("paper", "card", "sandpaper", "ruler", "tissue")) or (
            float(command.target.width_mm) <= 6.0 or float(command.target.height_mm) <= 6.0
        )
        min_grip_w_mm = 0.0 if thin_object else 4.0
        self._emit_event(
            ctx,
            TaskPhase.GRASP,
            "close_gripper",
            {"force_n": ctx.constraints.grip_force_n, "min_grip_width_mm": min_grip_w_mm},
        )
        try:
            ctx.step_history.append(
                self.execute_grip_step(
                    GripStep(
                        width_mm=0.0,
                        force_n=ctx.constraints.grip_force_n,
                        expect_object=True,
                        min_grip_width_mm=min_grip_w_mm,
                        label="pick_grasp",
                    ),
                    cancel_event=ctx.cancel_event,
                    recorder=ctx.recorder,
                )
            )
        except GraspMissedError:
            # 빈손 확정: 그리퍼 열고 안전 높이 복귀
            ctx.holding_object = False
            self._holding_object = False
            try:
                self.execute_grip_step(
                    GripStep(width_mm=MAX_WIDTH_MM, force_n=ctx.constraints.grip_force_n, label="missed_reopen"),
                    recorder=ctx.recorder,
                )
                self.execute_arm_step(
                    ArmStep(
                        generator=TargetPose(plan["above"], vel_mm_s=ctx.constraints.descend_speed_mm_s),
                        termination=ReachPose(),
                        constraints=travel_c,
                        label="missed_retreat",
                    ),
                    recorder=ctx.recorder,
                )
            except Exception:
                pass
            raise

        ctx.holding_object = True
        self._holding_object = True

        # 들어올리기 (컵 등 keep_level 반영)
        self._emit_event(ctx, TaskPhase.LIFT, "lift_object")
        ctx.step_history.append(
            self.execute_arm_step(
                ArmStep(
                    generator=TargetPose(plan["lift"], vel_mm_s=ctx.constraints.travel_speed_mm_s),
                    termination=ReachPose(),
                    constraints=ctx.constraints,
                    label="pick_lift",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )
        return plan

    def _reject_if_gripper_occupied(
        self, ctx: _RunContext, narrow: StepOutcome, transit_w: float, width_before_mm: Optional[float]
    ) -> None:
        """이동 폭까지 닫히지 않으면 손가락 사이에 물체가 있는 것이므로 새 파지를 시작하지 않습니다.

        그대로 진행하면 쥔 물체가 손목 카메라에 새 물체로 잡혀 파지·배치 높이가 모두 틀어집니다.
        """
        got = narrow.final_width_mm
        if got is None or not narrow.grip_detected or float(got) <= transit_w + 5.0:
            return
        if width_before_mm is not None and float(width_before_mm) > float(got) + 2.0:
            # 방금 닫으면서 문 물체이므로 닫기 전 폭으로 되돌립니다.
            self.execute_grip_step(
                GripStep(
                    width_mm=float(width_before_mm),
                    force_n=ctx.constraints.grip_force_n,
                    expect_object=None,
                    label="transit_undo",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        else:
            ctx.holding_object = True
            self._holding_object = True
        raise TaskExecutionError(
            "GRIPPER_OCCUPIED",
            f"손가락 사이에 이미 물체가 있습니다 (폭 {float(got):.1f} mm). "
            "수동 조그로 그리퍼를 위로 빼거나 물체를 치운 뒤 다시 클릭하고 실행하세요.",
        )

    def _make_descent_tracker(
        self, target: GraspTarget, plan: Dict[str, Any], ctx: _RunContext
    ) -> Optional[DescentTracker]:
        """연속 추적이 켜져 있고 수직 접근일 때만 추적기를 만듭니다."""
        c = ctx.constraints
        if not c.enable_descent_tracking:
            return None
        reason = ""
        lock_z = float(self.zone_config.floor_z_mm) + float(target.height_mm) + float(c.track_lock_above_top_mm)
        if self._grasp_refiner is None:
            reason = "재측정 서비스 없음"
        elif target.base_mm is None:
            reason = "base 좌표 없음"
        elif float(plan["approach_axis"][2]) > -0.98:
            reason = "기울어진 접근"
        elif lock_z >= float(plan["above"][2]) - 10.0:
            reason = "추적할 하강 구간이 10 mm 미만"
        elif lock_z <= float(plan["grip"][2]):
            reason = "고정 높이가 파지 높이보다 낮음"
        if reason:
            self._emit_event(ctx, TaskPhase.DESCEND, "descent_track_skipped", {"reason": reason})
            return None

        refiner = self._grasp_refiner
        track_c = c.copy_with(refine_max_drift_mm=float(c.track_max_correction_mm))
        reference = replace(target)

        def _measure() -> RefineResult:
            res = refiner(reference, track_c)
            if res.refined_target is not None and res.refined_target.source.startswith("refined_z_slice"):
                # 손가락 제거 필터(URDF)가 꺼진 측정은 열린 손가락을 물체로 볼 수 있어 하강 중에는 쓰지 않음
                return RefineResult(
                    success=False,
                    error_code="SELF_FILTER_UNAVAILABLE",
                    message="그리퍼 링크 TF가 없어 손가락을 제거하지 못했습니다.",
                )
            return res

        return DescentTracker(
            _measure,
            reference,
            plan["grip"],
            lock_z,
            max_correction_mm=float(c.track_max_correction_mm),
            lost_timeout_s=float(c.track_lost_timeout_s),
            on_update=lambda event, data: self._emit_event(ctx, TaskPhase.DESCEND, event, data),
        )

    def _resolve_destination_pose(
        self, dest: DestinationSpec, default_zone: str
    ) -> List[float]:
        if dest.base_pose_mm is not None:
            if len(dest.base_pose_mm) != 6:
                raise TaskExecutionError("INVALID_DESTINATION", "destination.base_pose_mm는 6D 좌표여야 합니다.")
            return list(dest.base_pose_mm)
        zone_name = dest.zone or default_zone
        if zone_name not in self.zone_config.zones:
            raise TaskExecutionError(
                "UNKNOWN_ZONE",
                f"알 수 없는 구역명입니다: '{zone_name}' (등록 구역: {sorted(self.zone_config.zones)})",
            )
        return list(self.zone_config.zones[zone_name])

    def _execute_place_at_pose(
        self,
        dest_pose: List[float],
        ctx: _RunContext,
        *,
        step_prefix: str = "place",
    ) -> StepOutcome:
        """물체를 들고 있는 상태에서 지정 6D 포즈로 이동 → 소프트 터치 하강 → 해제 → 상승."""
        bounds = ctx.constraints.workspace_bounds or self.zone_config.bounds
        # 카메라 우클릭으로 빈 작업대 바닥(예: D435i Z=-0.1~3.6mm)을 지정한 경우,
        # 파지 시 바닥 이격 높이(floor_z_mm + tip_above_table_mm) 및 min_z_mm 이상으로 안전 보정
        safe_floor_z = max(
            float(self.zone_config.floor_z_mm)
            + max(float(ctx.tip_above_table_mm), float(self.zone_config.floor_gap_mm)),
            float(bounds.min_z_mm),
        )
        place_pose = list(dest_pose)
        if place_pose[2] < safe_floor_z:
            place_pose[2] = safe_floor_z
        if not bounds.contains_xyz(place_pose[0], place_pose[1], place_pose[2]):
            raise TaskExecutionError(
                "OUT_OF_WORKSPACE",
                f"배치 목적지가 작업 영역 밖입니다: ({place_pose[0]:.1f}, {place_pose[1]:.1f}, {place_pose[2]:.1f})",
            )

        above_z = min(place_pose[2] + float(ctx.constraints.approach_clearance_mm), bounds.max_z_mm)
        above_pose = [place_pose[0], place_pose[1], above_z, place_pose[3], place_pose[4], place_pose[5]]

        # 1) 상공 이동
        self._emit_event(ctx, TaskPhase.TRANSPORT, f"{step_prefix}_transport", {"above_pose": above_pose})
        ctx.step_history.append(
            self.execute_arm_step(
                ArmStep(
                    generator=TargetPose(above_pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                    termination=ReachPose(),
                    constraints=ctx.constraints,
                    label=f"{step_prefix}_above",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )

        # 2) 소프트 터치 복합 종료 하강 (`ReachPose` OR `ForceExceed("z", touch_force_n)`)
        #    참고: 실기 제어기 반력 부호에 무관하게 Z축 접촉을 안전 감지하기 위해 축 절대값 `"z"` 사용
        self._emit_event(ctx, TaskPhase.DELIVER, f"{step_prefix}_descend_soft_touch")
        descend_outcome = self.execute_arm_step(
            ArmStep(
                generator=TargetPose(place_pose, vel_mm_s=ctx.constraints.descend_speed_mm_s),
                termination=AnyOf(
                    ReachPose(),
                    ForceExceed("z", ctx.constraints.touch_force_n),
                ),
                constraints=ctx.constraints,
                label=f"{step_prefix}_descend",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
        ctx.step_history.append(descend_outcome)

        # 3) 그리퍼 해제
        self._emit_event(
            ctx,
            TaskPhase.RELEASE,
            f"{step_prefix}_release",
            {"descend_terminated_by": descend_outcome.terminated_by},
        )
        ctx.step_history.append(
            self.execute_grip_step(
                GripStep(
                    width_mm=MAX_WIDTH_MM,
                    force_n=ctx.constraints.grip_force_n,
                    expect_object=None,
                    label=f"{step_prefix}_open",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )
        ctx.holding_object = False
        self._holding_object = False

        # 4) 수직 안전 후퇴
        self._emit_event(ctx, TaskPhase.RETREAT, f"{step_prefix}_retreat")
        retreat_c = ctx.constraints.copy_with(keep_level=False)
        ctx.step_history.append(
            self.execute_arm_step(
                ArmStep(
                    generator=TargetPose(above_pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                    termination=ReachPose(),
                    constraints=retreat_c,
                    label=f"{step_prefix}_retreat",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )
        return descend_outcome

    # ----- 메인 태스크 실행 진입점 -----

    def run(
        self,
        command: TaskCommand,
        *,
        cancel_event: Optional[threading.Event] = None,
        confirm_event: Optional[threading.Event] = None,
        recorder: Optional[EpisodeRecorderProtocol] = None,
        check_ready: bool = False,
        bag_path: Optional[str] = None,
    ) -> TaskResult:
        """`TaskCommand`를 실행하고 항상 구조화된 `TaskResult`를 반환합니다."""
        started = time.monotonic()
        canonical_action, handler, exists = self.registry.get(command.action)

        overrides: Dict[str, Any] = {}
        if isinstance(command.constraints, Constraints):
            resolved_constraints = command.constraints.copy_with(
                workspace_bounds=command.constraints.workspace_bounds or self.zone_config.bounds
            )
        else:
            if isinstance(command.constraints, dict):
                overrides.update(command.constraints)
            if command.grip_force_n is not None:
                overrides["grip_force_n"] = command.grip_force_n
            if command.speed_mm_s is not None:
                overrides["travel_speed_mm_s"] = command.speed_mm_s
            resolved_constraints = resolve_constraints(
                label=command.target.name if command.target is not None else "",
                zone_config=self.zone_config,
                recommended_force_n=(
                    command.target.recommended_force_n if command.target is not None else None
                ),
                overrides=overrides,
            )

        ctx = _RunContext(
            task_id=command.task_id,
            action=canonical_action,
            constraints=resolved_constraints,
            cancel_event=cancel_event,
            confirm_event=confirm_event,
            recorder=recorder,
            holding_object=self._holding_object,
        )

        # 에피소드 맥락 기록 (VLM/IL 학습용 원본 발화 · 시선 · 타깃 · 제약 보존)
        if recorder is not None:
            recorder.record_episode_context(
                {
                    "task_id": command.task_id,
                    "action": canonical_action,
                    "raw_utterance": command.raw_utterance,
                    "dialogue_history": list(command.dialogue_history),
                    "gaze_context": dict(command.gaze_context),
                    "target": command.target.to_dict() if command.target is not None else None,
                    "secondary_target": (
                        command.secondary_target.to_dict()
                        if command.secondary_target is not None
                        else None
                    ),
                    "destination": command.destination.to_dict(),
                    "constraints": resolved_constraints.to_dict(),
                    "release_mode": command.release_mode,
                    "execution_jitter": command.execution_jitter.to_dict(),
                    "environment": command.environment,
                }
            )

        if not exists or handler is None:
            status = TaskStatus.NOT_IMPLEMENTED if exists else TaskStatus.FAILED
            err = "NOT_IMPLEMENTED" if exists else "UNKNOWN_ACTION"
            msg = (
                f"'{canonical_action}' 태스크는 카탈로그에 예약되어 있으나 아직 미구현입니다."
                if exists
                else f"등록되지 않은 태스크입니다: '{command.action}'"
            )
            self._emit_event(ctx, TaskPhase.PRECHECK, "task_rejected", {"error_code": err})
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=status,
                phase=TaskPhase.PRECHECK,
                holding_object=ctx.holding_object,
                error_code=err,
                message=msg,
                duration_s=time.monotonic() - started,
                bag_path=bag_path,
            )

        try:
            if check_ready:
                self._emit_event(ctx, TaskPhase.PRECHECK, "check_ready")
                try:
                    self.arm.check_ready(expected_tcp=self.zone_config.default_tcp_name)
                except ArmError as exc:
                    raise TaskExecutionError("NOT_READY", str(exc)) from exc

            self._emit_event(ctx, TaskPhase.PRECHECK, "task_start")
            done_msg = handler(self, command, ctx)
            self._emit_event(ctx, ctx.phase, "task_succeeded", {"message": done_msg})
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.SUCCEEDED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="",
                message=done_msg,
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

        except ArmCanceled as exc:
            # Fail-Hold 불변식: 중단 시 팔은 이미 정지, 그리퍼는 열지 않고 파지 상태 유지!
            flag_names = list(getattr(exc, "stop_flag_names", ["CANCELED"]))
            hint = self._build_recovery_hint(ctx.phase, ctx.holding_object, "CANCELED")
            self._emit_event(
                ctx,
                ctx.phase,
                "task_canceled",
                {
                    "error_code": "CANCELED",
                    "fail_hold": ctx.holding_object,
                    "stop_flags": flag_names,
                    "message": str(exc),
                },
            )
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.CANCELED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="CANCELED",
                message=str(exc),
                recovery_hint=hint,
                duration_s=time.monotonic() - started,
                stop_flags=flag_names,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

        except ArmForceExceeded as exc:
            flag_names = list(getattr(exc, "stop_flag_names", ["SAFETY_FORCE"]))
            hint = self._build_recovery_hint(ctx.phase, ctx.holding_object, "FORCE_EXCEEDED")
            self._emit_event(
                ctx,
                ctx.phase,
                "task_failed",
                {
                    "error_code": "FORCE_EXCEEDED",
                    "delta_n": exc.delta_n,
                    "limit_n": exc.limit_n,
                    "stop_flags": flag_names,
                },
            )
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.FAILED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="FORCE_EXCEEDED",
                message=str(exc),
                recovery_hint=hint,
                duration_s=time.monotonic() - started,
                stop_flags=flag_names,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

        except TaskExecutionError as exc:
            flag_names = list(getattr(exc, "stop_flag_names", []))
            hint = exc.recovery_hint or self._build_recovery_hint(
                ctx.phase, ctx.holding_object, exc.error_code
            )
            self._emit_event(
                ctx,
                ctx.phase,
                "task_failed",
                {"error_code": exc.error_code, "stop_flags": flag_names, "message": str(exc)},
            )
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.FAILED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code=exc.error_code,
                message=str(exc),
                recovery_hint=hint,
                duration_s=time.monotonic() - started,
                stop_flags=flag_names,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

        except GripperError as exc:
            hint = self._build_recovery_hint(ctx.phase, ctx.holding_object, "GRIPPER_ERROR")
            self._emit_event(
                ctx, ctx.phase, "task_failed", {"error_code": "GRIPPER_ERROR", "message": str(exc)}
            )
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.FAILED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="GRIPPER_ERROR",
                message=str(exc),
                recovery_hint=hint,
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

        except ArmError as exc:
            flag_names = list(getattr(exc, "stop_flag_names", []))
            hint = self._build_recovery_hint(ctx.phase, ctx.holding_object, "ARM_ERROR")
            self._emit_event(
                ctx,
                ctx.phase,
                "task_failed",
                {"error_code": "ARM_ERROR", "stop_flags": flag_names, "message": str(exc)},
            )
            return TaskResult(
                task_id=command.task_id,
                action=canonical_action,
                status=TaskStatus.FAILED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="ARM_ERROR",
                message=str(exc),
                recovery_hint=hint,
                duration_s=time.monotonic() - started,
                stop_flags=flag_names,
                step_history=ctx.step_history,
                bag_path=bag_path,
            )

    @staticmethod
    def _build_recovery_hint(phase: TaskPhase, holding_object: bool, error_code: str) -> str:
        if holding_object:
            return (
                f"[Fail-Hold] {phase.value} 단계에서 중단({error_code})되어 물체를 계속 잡고 있습니다. "
                "사용자 확인 후 recover_place_down()(안전 구역 배치) 또는 recover_release()(현재 위치 해제)를 호출하세요."
            )
        return (
            f"{phase.value} 단계에서 중단({error_code})되었습니다. "
            "주변 안전 확인 후 RETURN_LOOKOUT으로 관찰 자세에 복귀하세요."
        )

    # ----- Fail-Hold 복구 헬퍼 (사용자 확인 후 호출) -----

    def recover_release(
        self,
        *,
        task_id: str = "recover-release",
        cancel_event: Optional[threading.Event] = None,
        recorder: Optional[EpisodeRecorderProtocol] = None,
    ) -> TaskResult:
        """Fail-Hold 상태에서 사용자 확인을 받아 현재 위치에서 그리퍼를 엽니다."""
        started = time.monotonic()
        constraints = resolve_constraints(zone_config=self.zone_config)
        ctx = _RunContext(
            task_id=task_id,
            action="RECOVER_RELEASE",
            constraints=constraints,
            cancel_event=cancel_event,
            confirm_event=None,
            recorder=recorder,
            phase=TaskPhase.RECOVER,
            holding_object=self._holding_object,
        )
        try:
            self._emit_event(ctx, TaskPhase.RECOVER, "recover_release_start")
            ctx.step_history.append(
                self.execute_grip_step(
                    GripStep(width_mm=MAX_WIDTH_MM, force_n=constraints.grip_force_n, label="recover_open"),
                    cancel_event=cancel_event,
                    recorder=recorder,
                )
            )
            ctx.holding_object = False
            self._holding_object = False
            self._emit_event(ctx, TaskPhase.RECOVER, "recover_release_done")
            return TaskResult(
                task_id=task_id,
                action="RECOVER_RELEASE",
                status=TaskStatus.SUCCEEDED,
                phase=TaskPhase.RECOVER,
                holding_object=False,
                message="현재 위치에서 안전하게 그리퍼를 열었습니다.",
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
            )
        except Exception as exc:
            return TaskResult(
                task_id=task_id,
                action="RECOVER_RELEASE",
                status=TaskStatus.FAILED,
                phase=TaskPhase.RECOVER,
                holding_object=ctx.holding_object,
                error_code="RECOVER_ERROR",
                message=str(exc),
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
            )

    def recover_place_down(
        self,
        *,
        zone: str = "safe_drop",
        task_id: str = "recover-place-down",
        constraints: Optional[Constraints] = None,
        cancel_event: Optional[threading.Event] = None,
        recorder: Optional[EpisodeRecorderProtocol] = None,
    ) -> TaskResult:
        """Fail-Hold 상태에서 들고 있는 물체를 안전 구역(`safe_drop`)에 내려놓습니다."""
        started = time.monotonic()
        eff_constraints = (
            constraints if constraints is not None else resolve_constraints(zone_config=self.zone_config)
        )
        ctx = _RunContext(
            task_id=task_id,
            action="RECOVER_PLACE_DOWN",
            constraints=eff_constraints,
            cancel_event=cancel_event,
            confirm_event=None,
            recorder=recorder,
            phase=TaskPhase.RECOVER,
            holding_object=self._holding_object,
        )
        try:
            dest_pose = self._resolve_destination_pose(DestinationSpec(zone=zone), "safe_drop")
            self._emit_event(ctx, TaskPhase.RECOVER, "recover_place_down_start", {"zone": zone})
            self._execute_place_at_pose(dest_pose, ctx, step_prefix="recover")
            self._emit_event(ctx, TaskPhase.RECOVER, "recover_place_down_done")
            return TaskResult(
                task_id=task_id,
                action="RECOVER_PLACE_DOWN",
                status=TaskStatus.SUCCEEDED,
                phase=TaskPhase.RETREAT,
                holding_object=False,
                message=f"안전 구역('{zone}')에 물체를 내려놓고 복귀했습니다.",
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
            )
        except Exception as exc:
            return TaskResult(
                task_id=task_id,
                action="RECOVER_PLACE_DOWN",
                status=TaskStatus.FAILED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="RECOVER_ERROR",
                message=str(exc),
                recovery_hint=self._build_recovery_hint(ctx.phase, ctx.holding_object, "RECOVER_ERROR"),
                duration_s=time.monotonic() - started,
                step_history=ctx.step_history,
            )


# ---------------------------------------------------------------------------
# Wave 1 태스크 레시피 구현
# ---------------------------------------------------------------------------

def _skill_handover(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`HANDOVER`: pick → 전달 구역 이동 → 하이브리드 HoldCurrent(당김 OR 확인) → 해제 → 후퇴."""
    executor._execute_pick(command, ctx)

    dest_pose = executor._resolve_destination_pose(command.destination, "user_handover")
    if ctx.constraints.keep_level:
        cur = executor.arm.get_pose(ref=0)
        dest_pose = apply_keep_level_pose(
            dest_pose, cur, delivery_yaw_offset_deg=ctx.constraints.delivery_yaw_offset_deg
        )

    executor._emit_event(ctx, TaskPhase.TRANSPORT, "move_to_handover", {"dest_pose": dest_pose})
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(dest_pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                termination=ReachPose(),
                constraints=ctx.constraints,
                label="handover_transport",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )

    # 하이브리드 해제 대기 (`ArmStep(HoldCurrent, ...)`)
    mode = command.release_mode
    executor._emit_event(ctx, TaskPhase.DELIVER, "await_handover_release", {"release_mode": mode})
    release_reason = "immediate"

    if mode != "immediate":
        terms: List[Termination] = []
        if mode in ("hybrid", "force_pull"):
            terms.append(ForceExceed("norm", ctx.constraints.pull_threshold_n))
        if mode in ("hybrid", "confirm") and ctx.confirm_event is not None:
            terms.append(ExternalSignal(ctx.confirm_event, name="user_confirm"))
        if mode == "confirm" and ctx.confirm_event is None:
            raise TaskExecutionError(
                "MISSING_CONFIRM_SIGNAL",
                "release_mode='confirm'이지만 confirm_event가 제공되지 않았습니다.",
            )
        terms.append(Timeout(ctx.constraints.handover_timeout_s))

        hold_outcome = executor.execute_arm_step(
            ArmStep(
                generator=HoldCurrent(),
                termination=AnyOf(*terms),
                constraints=ctx.constraints,
                label="handover_hold_wait",
                timeout_s=ctx.constraints.handover_timeout_s + 2.0,
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
        ctx.step_history.append(hold_outcome)
        release_reason = hold_outcome.terminated_by

        # 불변식: 수령 트리거(당김/확인) 없이 타임아웃만 켜졌다면 절대 물체를 놓지 않고 Fail-Hold!
        got_release_trigger = bool(
            hold_outcome.stop_flags & (StopFlags.FORCE_TRIGGER | StopFlags.EXTERNAL_SIGNAL)
        )
        if (hold_outcome.stop_flags & StopFlags.TERM_TIMEOUT) and not got_release_trigger:
            err = TaskExecutionError(
                "HANDOVER_TIMEOUT",
                f"핸드오버 수령 대기 시간이 초과되었습니다 ({ctx.constraints.handover_timeout_s:.1f} s).",
                recovery_hint=(
                    "[Fail-Hold] 물체를 계속 잡고 있습니다. "
                    "다시 전달을 시도하거나 안전 구역에 내려놓으세요."
                ),
            )
            setattr(err, "stop_flags", hold_outcome.stop_flags)
            setattr(err, "stop_flag_names", list(hold_outcome.stop_flag_names))
            raise err

    # 그리퍼 해제
    executor._emit_event(ctx, TaskPhase.RELEASE, "handover_release", {"trigger": release_reason})
    ctx.step_history.append(
        executor.execute_grip_step(
            GripStep(
                width_mm=MAX_WIDTH_MM,
                force_n=ctx.constraints.grip_force_n,
                expect_object=None,
                label="handover_open",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )
    ctx.holding_object = False
    executor._holding_object = False

    # 안전 후퇴 (사용자 방향에서 약간 뒤·위로 물러남)
    executor._emit_event(ctx, TaskPhase.RETREAT, "handover_retreat")
    bounds = ctx.constraints.workspace_bounds or executor.zone_config.bounds
    cur = executor.arm.get_pose(ref=0)
    retreat_pose = [
        max(bounds.area_x_mm[0] + 10.0, cur[0] - 60.0),
        cur[1],
        min(bounds.max_z_mm, cur[2] + 40.0),
        cur[3],
        cur[4],
        cur[5],
    ]
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(retreat_pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                termination=ReachPose(),
                constraints=ctx.constraints.copy_with(keep_level=False),
                label="handover_retreat",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )
    return f"물체 전달 완료 (해제 트리거: {release_reason})"


def _skill_place_at(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`PLACE_AT`: pick → 목적지 상공 → 소프트 터치 하강 → 해제 → 상승."""
    executor._execute_pick(command, ctx)
    dest_pose = executor._resolve_destination_pose(command.destination, "place_default")
    descend = executor._execute_place_at_pose(dest_pose, ctx, step_prefix="place_at")
    return f"지정 위치 배치 완료 (하강 종료: {descend.terminated_by})"


def _skill_place_on_object(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`PLACE_ON_OBJECT` (`PLACE_ON`): pick → 2차 대상 물체 상면 정렬 → 소프트 터치 하강 → 해제 → 상승."""
    if command.secondary_target is None:
        # 2차 대상 없이 destination만 주어진 경우 PLACE_AT로 위임 가능
        if command.destination.zone is not None or command.destination.base_pose_mm is not None:
            return _skill_place_at(executor, command, ctx)
        raise TaskExecutionError(
            "INVALID_TARGET",
            "PLACE_ON_OBJECT에는 2차 배치 대상(secondary_target) 또는 destination이 필요합니다.",
        )

    executor._execute_pick(command, ctx)
    cur = executor.arm.get_pose(ref=0)
    assert command.target is not None
    on_top_pose = compute_place_on_object_pose(
        command.target,
        command.secondary_target,
        cur,
        executor.zone_config,
        ctx.constraints,
        tip_above_table_mm=ctx.tip_above_table_mm,
        hand_eye_matrix=executor._load_hand_eye(),
    )
    descend = executor._execute_place_at_pose(on_top_pose, ctx, step_prefix="place_on")
    return (
        f"'{command.secondary_target.name}' 위에 '{command.target.name}' 배치 완료 "
        f"(하강 종료: {descend.terminated_by})"
    )


def _skill_tidy(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`TIDY` (Wave 1 단건): 정리 트레이 빈 슬롯 할당 → pick → PLACE_AT → 슬롯 점유 갱신."""
    item_name = command.target.name if command.target is not None else "object"
    slot_idx, slot_pose = executor.tidy_slots.acquire(
        item_name=item_name, slot_index=command.destination.slot_index
    )
    executor._execute_pick(command, ctx)
    descend = executor._execute_place_at_pose(slot_pose, ctx, step_prefix=f"tidy_slot{slot_idx}")
    executor.tidy_slots.mark_occupied(slot_idx, item_name)
    return f"정리 트레이 슬롯 #{slot_idx} 배치 완료 (하강 종료: {descend.terminated_by})"


def _skill_return_lookout(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`RETURN_LOOKOUT`: 관찰 자세(`lookout_joints_deg`)로 관절 복귀."""
    executor._emit_event(ctx, TaskPhase.RETREAT, "move_to_lookout")
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetJoints(
                    executor.zone_config.lookout_joints_deg,
                    vel_deg_s=ctx.constraints.joint_speed_deg_s,
                ),
                termination=ReachPose(),
                constraints=ctx.constraints,
                label="return_lookout",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )
    return "관찰 자세(lookout) 복귀 완료"


def _resolve_target_spot_mm(
    executor: TaskExecutor, target: GraspTarget, cur_pose: Sequence[float]
) -> np.ndarray:
    """`GraspTarget`의 3D 중심 좌표(`base_link` 기준 mm)를 해석합니다 (`base_mm` 또는 `camera_mm`+Hand-Eye)."""
    if not target.grasp_ok:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"조작 불가 타깃입니다: {target.reason or 'grasp_ok=False'}",
        )
    if target.base_mm is not None:
        return np.asarray(target.base_mm[:3], dtype=np.float64)
    if target.camera_mm is not None:
        he = executor._load_hand_eye()
        if he is None:
            raise TaskExecutionError(
                "CALIBRATION_MISSING",
                "camera_mm만 주어졌으나 Hand-Eye 행렬(T_gripper2camera.npy)이 없습니다.",
            )
        return (pose_matrix(cur_pose) @ he @ np.append(target.camera_mm[:3], 1.0))[:3]
    raise TaskExecutionError("INVALID_TARGET", "target에 base_mm 또는 camera_mm가 필요합니다.")


def _ensure_in_workspace(executor: TaskExecutor, ctx: _RunContext) -> List[float]:
    """작업 영역 밖(upright home 등)이면 lookout으로 안전 전개한 뒤 현재 포즈를 반환합니다."""
    cur_pose = executor.arm.get_pose(ref=0)
    bounds = ctx.constraints.workspace_bounds or executor.zone_config.bounds
    if not bounds.contains_xy(cur_pose[0], cur_pose[1]) or float(cur_pose[2]) > bounds.max_z_mm:
        executor._emit_event(
            ctx,
            TaskPhase.APPROACH,
            "unfold_to_lookout",
            {"from_pose": [round(float(v), 1) for v in cur_pose[:3]]},
        )
        ctx.step_history.append(
            executor.execute_arm_step(
                ArmStep(
                    generator=TargetJoints(
                        executor.zone_config.lookout_joints_deg,
                        vel_deg_s=ctx.constraints.joint_speed_deg_s,
                    ),
                    termination=ReachPose(),
                    constraints=ctx.constraints,
                    label="unfold_lookout",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )
        cur_pose = executor.arm.get_pose(ref=0)
    return cur_pose


def _skill_press(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`PRESS` (Wave 2): 그리퍼 빈손 닫기(`expect_object=False`) → 버튼 상공 → 외력/깊이 하강 누르기 → 복귀."""
    if command.target is None:
        raise TaskExecutionError("INVALID_TARGET", "PRESS 태스크에는 버튼/스위치 target이 필요합니다.")

    executor._emit_event(ctx, TaskPhase.PRECHECK, "plan_press", {"target": command.target.name})
    cur_pose = _ensure_in_workspace(executor, ctx)
    spot = _resolve_target_spot_mm(executor, command.target, cur_pose)

    bounds = ctx.constraints.workspace_bounds or executor.zone_config.bounds
    x, y = float(spot[0]), float(spot[1])
    # 버튼 상면 Z = spot[2] (없으면 floor_z + height_mm)
    z_top = max(float(spot[2]), float(executor.zone_config.floor_z_mm) + float(command.target.height_mm))
    press_depth_mm = 12.0
    z_press = max(z_top - press_depth_mm, bounds.min_z_mm)
    z_above = min(z_top + float(ctx.constraints.approach_clearance_mm), bounds.max_z_mm)

    if not bounds.contains_xyz(x, y, z_press):
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"PRESS 대상 좌표가 작업 영역 밖입니다: X={x:.1f}, Y={y:.1f}, Z={z_press:.1f}",
        )

    ori = [float(cur_pose[3]), 180.0, float(cur_pose[5])]
    above_pose = [x, y, z_above] + ori
    press_pose = [x, y, z_press] + ori
    c_move = ctx.constraints.copy_with(keep_level=False)

    # 1) 빈손으로 그리퍼 닫아 누르기 자세 준비 (`expect_object=False`!)
    executor._emit_event(ctx, TaskPhase.APPROACH, "press_prepare_finger")
    ctx.step_history.append(
        executor.execute_grip_step(
            GripStep(
                width_mm=0.0,
                force_n=ctx.constraints.grip_force_n,
                expect_object=False,
                label="press_close_finger",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )

    # 2) 버튼 상공 접근
    executor._emit_event(ctx, TaskPhase.APPROACH, "press_approach", {"spot_mm": [x, y, z_top]})
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(above_pose, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                termination=ReachPose(),
                constraints=c_move,
                label="press_above",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )

    # 3) 저속 하강 누르기 (`ReachPose` OR `ForceExceed("z", touch_force_n)`)
    executor._emit_event(ctx, TaskPhase.DELIVER, "press_down")
    press_out = executor.execute_arm_step(
        ArmStep(
            generator=TargetPose(press_pose, vel_mm_s=ctx.constraints.descend_speed_mm_s),
            termination=AnyOf(ReachPose(), ForceExceed("z", ctx.constraints.touch_force_n)),
            constraints=c_move,
            label="press_descend",
        ),
        cancel_event=ctx.cancel_event,
        recorder=ctx.recorder,
    )
    ctx.step_history.append(press_out)

    # 외력 정지(ForceExceed) 직후 감속이 완전히 끝나기 전에 상승 명령을 덮어쓰면
    # 관성 잔여로 버튼 바닥(하드 스톱)을 재충돌하므로, 정지 안정화를 먼저 기다립니다.
    if press_out.stop_flags & StopFlags.FORCE_TRIGGER:
        t_settle_end = time.monotonic() + 0.50
        t_min_end = time.monotonic() + 0.18
        while time.monotonic() < t_settle_end:
            executor.arm.spin_once(0.03)
            if time.monotonic() >= t_min_end and not executor.arm.is_motion_busy():
                break

    # 4) 안전 상승 복귀 (접촉 직후 급반전 충격 방지: 저속 후퇴)
    executor._emit_event(ctx, TaskPhase.RETREAT, "press_retreat")
    retreat_vel = min(float(ctx.constraints.travel_speed_mm_s), 25.0)
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(above_pose, vel_mm_s=retreat_vel),
                termination=ReachPose(),
                constraints=c_move,
                label="press_retreat",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )
    return f"'{command.target.name}' 버튼 누르기 완료 (종료: {press_out.terminated_by})"


def _skill_push_slide(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`PUSH_SLIDE` (Wave 2): 그리퍼 빈손 닫기 → 물체 뒤편 측면 접근 → 목적지로 밀기 → 상승 복귀."""
    if command.target is None:
        raise TaskExecutionError("INVALID_TARGET", "PUSH_SLIDE 태스크에는 대상 target이 필요합니다.")

    executor._emit_event(ctx, TaskPhase.PRECHECK, "plan_push_slide", {"target": command.target.name})
    cur_pose = _ensure_in_workspace(executor, ctx)
    spot = _resolve_target_spot_mm(executor, command.target, cur_pose)

    bounds = ctx.constraints.workspace_bounds or executor.zone_config.bounds
    tx, ty = float(spot[0]), float(spot[1])

    # 목적지 결정: destination 지정 시 해당 XY, 미지정 시 +X 방향으로 120 mm 밀기
    if command.destination.base_pose_mm is not None:
        dx_goal, dy_goal = float(command.destination.base_pose_mm[0]), float(command.destination.base_pose_mm[1])
    elif command.destination.zone is not None:
        zpose = executor._resolve_destination_pose(command.destination, "place_default")
        dx_goal, dy_goal = float(zpose[0]), float(zpose[1])
    else:
        dx_goal = min(bounds.area_x_mm[1] - 20.0, tx + 120.0)
        dy_goal = ty

    vec = np.array([dx_goal - tx, dy_goal - ty], dtype=np.float64)
    dist = float(np.linalg.norm(vec))
    # 물체 중심이 목적지(dx_goal, dy_goal)에 멈추도록 진행 반대 방향으로 (반폭 + 패드 반두께) 보정
    contact_offset_mm = float(command.target.width_mm) * 0.5 + 9.0
    if dist < max(10.0, contact_offset_mm + 5.0):
        raise TaskExecutionError(
            "INVALID_DESTINATION",
            f"PUSH_SLIDE 이동 거리({dist:.1f} mm)가 물체 접촉 오프셋({contact_offset_mm:.1f} mm)보다 짧습니다.",
        )
    u = vec / dist

    backoff_mm = max(45.0, float(command.target.width_mm) * 0.5 + 25.0)
    sx = tx - float(u[0]) * backoff_mm
    sy = ty - float(u[1]) * backoff_mm
    ex = dx_goal - float(u[0]) * contact_offset_mm
    ey = dy_goal - float(u[1]) * contact_offset_mm
    z_push = max(
        float(executor.zone_config.floor_z_mm)
        + max(float(command.target.height_mm) * 0.5, float(executor.zone_config.floor_gap_mm)),
        bounds.min_z_mm,
    )
    z_above = min(z_push + float(ctx.constraints.approach_clearance_mm), bounds.max_z_mm)

    if not bounds.contains_xyz(sx, sy, z_push) or not bounds.contains_xyz(ex, ey, z_push):
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"PUSH_SLIDE 시작({sx:.1f},{sy:.1f}) 또는 목표({ex:.1f},{ey:.1f})가 작업 영역 밖입니다.",
        )

    # 닫힌 두 손가락의 넓은 앞면이 진행 방향 u를 정면으로 밀도록 닫힘축(+Y)을 u에 수직 정렬
    y_ax = np.array([-float(u[1]), float(u[0]), 0.0], dtype=np.float64)
    z_ax = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    x_ax = np.cross(y_ax, z_ax)
    push_quat = Rotation.from_matrix(np.column_stack([x_ax, y_ax, z_ax])).as_quat()
    ori = grasp_quat_to_doosan_zyz(push_quat, cur_zyz_deg=cur_pose[3:6], symmetric_jaw=True)
    start_above = [sx, sy, z_above] + ori
    start_low = [sx, sy, z_push] + ori
    end_low = [ex, ey, z_push] + ori
    end_above = [ex, ey, z_above] + ori
    c_move = ctx.constraints.copy_with(keep_level=False)

    # 1) 빈손 닫기 (`expect_object=False`)
    executor._emit_event(ctx, TaskPhase.APPROACH, "push_prepare_finger")
    ctx.step_history.append(
        executor.execute_grip_step(
            GripStep(
                width_mm=0.0,
                force_n=ctx.constraints.grip_force_n,
                expect_object=False,
                label="push_close_finger",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )

    # 2) 물체 뒤편 상공 접근 → 하강
    executor._emit_event(ctx, TaskPhase.APPROACH, "push_approach", {"start_xy": [sx, sy]})
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(start_above, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                termination=ReachPose(),
                constraints=c_move,
                label="push_start_above",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )
    executor._emit_event(ctx, TaskPhase.DESCEND, "push_descend")
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(start_low, vel_mm_s=ctx.constraints.descend_speed_mm_s),
                termination=ReachPose(),
                constraints=c_move,
                label="push_descend",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )

    # 3) 수평 밀기 (`ReachPose` OR 저항 외력 한계)
    executor._emit_event(
        ctx,
        TaskPhase.DELIVER,
        "push_slide",
        {"goal_xy": [dx_goal, dy_goal], "tcp_end_xy": [round(ex, 1), round(ey, 1)], "contact_offset_mm": round(contact_offset_mm, 1)},
    )
    push_limit = min(float(ctx.constraints.safety_max_force_n) * 0.75, max(12.0, float(ctx.constraints.touch_force_n) * 1.5))
    push_out = executor.execute_arm_step(
        ArmStep(
            generator=TargetPose(end_low, vel_mm_s=ctx.constraints.descend_speed_mm_s),
            termination=AnyOf(ReachPose(), ForceExceed("norm", push_limit)),
            constraints=c_move,
            label="push_slide_move",
        ),
        cancel_event=ctx.cancel_event,
        recorder=ctx.recorder,
    )
    ctx.step_history.append(push_out)

    # 4) 안전 상승 후퇴
    executor._emit_event(ctx, TaskPhase.RETREAT, "push_retreat")
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(end_above, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                termination=ReachPose(),
                constraints=c_move,
                label="push_retreat",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )
    return f"'{command.target.name}' 밀기 완료 (종료: {push_out.terminated_by})"


def build_default_registry() -> SkillRegistry:
    """Wave 1·2 구현 + Wave 3 예약 카탈로그가 등록된 기본 `SkillRegistry`."""
    reg = SkillRegistry()
    # Wave 1 (1차 구현)
    reg.register("HANDOVER", _skill_handover, wave=1, description="물체를 파지해 사용자에게 하이브리드 전달")
    reg.register("PLACE_AT", _skill_place_at, wave=1, description="지정 구역/좌표에 소프트 터치 배치")
    reg.register(
        "PLACE_ON_OBJECT",
        _skill_place_on_object,
        wave=1,
        description="2차 대상 물체 상면에 소프트 터치 올려놓기",
        aliases=("PLACE_ON",),
    )
    reg.register("TIDY", _skill_tidy, wave=1, description="정리 트레이 빈 슬롯에 순차 정리")
    reg.register("RETURN_LOOKOUT", _skill_return_lookout, wave=1, description="관찰 자세 복귀")

    # Wave 2 (비파지/준접촉 스킬)
    reg.register("PUSH_SLIDE", _skill_push_slide, wave=2, description="얇거나 파지 불가한 물체 밀기/끌어오기")
    reg.register("PRESS", _skill_press, wave=2, description="버튼·스위치 외력 기반 누르기")
    reg.register("POUR_TILT", None, wave=2, description="파지 후 기울여 따르기")

    # Wave 3 (학습 정책 교체 예약)
    reg.register("INSERT", None, wave=3, description="접촉 정밀 삽입 (IL / Residual RL)")
    return reg


# ---------------------------------------------------------------------------
# 순수 파이썬 내장 자가 검증 (`python3 robot_tasks.py --self-test`)
# ---------------------------------------------------------------------------

class _FakeArmBackend:
    """ROS 없이 `TaskExecutor` 단위 검증을 위한 결정적 경량 Arm 백엔드."""

    def __init__(self) -> None:
        self.pose = [400.0, 0.0, 320.0, 0.0, 180.0, 0.0]
        self.joints = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
        self.force = np.zeros(3, dtype=np.float64)
        self.robot_state = 1
        self.moving = False
        self.stop_calls = 0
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

    def send_move_line(self, target, vel, acc=None, *, rot_vel=20.0, rot_acc=20.0, ref=0, mode=0, override=False) -> None:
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
        # 물체는 파지(완전 닫힘) 때만 손가락 사이에 있습니다. 이동용으로 좁힐 때는 비어 있습니다.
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


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        print("사용법: python3 robot_tasks.py --self-test")
