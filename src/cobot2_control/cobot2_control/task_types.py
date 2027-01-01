"""Wave 1~3 태스크 상태·오류·제약·구역 설정·데이터 계약 타입 정의."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum, IntFlag
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import yaml

from .m0609_arm import ROBOT_STATE_NAMES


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

    def describe_violation(self, x_mm: float, y_mm: float, z_mm: float) -> str:
        """작업 영역 위반 축과 허용 범위를 문자열로 반환합니다(정상 시 빈 문자열)."""
        parts: List[str] = []
        fx, fy, fz = float(x_mm), float(y_mm), float(z_mm)
        if not (self.area_x_mm[0] <= fx <= self.area_x_mm[1]):
            parts.append(f"X={fx:.1f} not in [{self.area_x_mm[0]:.1f}, {self.area_x_mm[1]:.1f}]")
        if not (self.area_y_mm[0] <= fy <= self.area_y_mm[1]):
            parts.append(f"Y={fy:.1f} not in [{self.area_y_mm[0]:.1f}, {self.area_y_mm[1]:.1f}]")
        if not (self.min_z_mm <= fz <= self.max_z_mm):
            parts.append(f"Z={fz:.1f} not in [{self.min_z_mm:.1f}, {self.max_z_mm:.1f}]")
        return ", ".join(parts)

    def to_dict(self) -> dict:
        return {
            "area_x_mm": list(self.area_x_mm),
            "area_y_mm": list(self.area_y_mm),
            "min_z_mm": self.min_z_mm,
            "max_z_mm": self.max_z_mm,
        }


@dataclass
class RobotGuardConfig:
    """하드웨어·드라이버 보정 및 MoveIt 전환 전 임시 IK/자가충돌 가드 설정 (외부화 단일 원본).

    각 필드의 만료/재측정 조건은 `zones.yaml` 및 `docs/6dof_issue_tracker.md` 참조.
    """

    ik_j3_limit_deg: float = 138.0
    ik_other_joint_limit_deg: float = 358.0
    ik_joint_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 2.5, 1.5, 2.5)
    ikin_tcp_consistency_tol_mm: float = 35.0
    min_grip_width_mm: float = 4.0
    press_clearance_fallbacks_mm: Tuple[float, ...] = (65.0, 50.0)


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
    robot_guards: RobotGuardConfig = field(default_factory=RobotGuardConfig)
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

    rg_raw = raw.get("robot_guards", {}) or {}
    weights_raw = rg_raw.get("ik_joint_weights", [1.0, 1.0, 1.0, 2.5, 1.5, 2.5])
    if len(weights_raw) != 6:
        raise ValueError(f"robot_guards.ik_joint_weights는 길이 6이어야 합니다: {weights_raw}")
    robot_guards = RobotGuardConfig(
        ik_j3_limit_deg=float(rg_raw.get("ik_j3_limit_deg", 138.0)),
        ik_other_joint_limit_deg=float(rg_raw.get("ik_other_joint_limit_deg", 358.0)),
        ik_joint_weights=tuple(float(v) for v in weights_raw),
        ikin_tcp_consistency_tol_mm=float(rg_raw.get("ikin_tcp_consistency_tol_mm", 35.0)),
        min_grip_width_mm=float(rg_raw.get("min_grip_width_mm", 4.0)),
        press_clearance_fallbacks_mm=tuple(float(v) for v in rg_raw.get("press_clearance_fallbacks_mm", [65.0, 50.0])),
    )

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
        robot_guards=robot_guards,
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
        # 불변식: 수동 필드 열거 시 신규 필드(enable_closed_loop_refine 등)가 기본값으로 초기화되는
        # 회귀를 방지하기 위해 dataclasses.replace()로 전 필드를 보존한다.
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
    collision_verified: bool = False
    open_width_mm: float = 0.0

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
            collision_verified=bool(data.get("collision_verified", False)),
            open_width_mm=float(data.get("open_width_mm", 0.0)),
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
            "collision_verified": self.collision_verified,
            "open_width_mm": self.open_width_mm,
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
