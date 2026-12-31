"""보조공학 로봇팔 Wave 1 Task 실행기 호환 Facade (`ArmStep` + `GripStep` + `SkillRegistry`).

내부 구현은 역할별 하위 모듈로 분리되어 있으며, 기존 `cobot2_control.robot_tasks` import 경로를
100% 유지하기 위해 모든 공개/호환 심볼을 그대로 재노출합니다:
  - `task_types.py`: 상태·오류·제약·구역 설정·데이터 계약
  - `primitives.py`: `ArmStep`, `GripStep`, `TrajectoryGenerator`, `Termination`
  - `backends.py`: `ArmBackend`, `GripperBackend`, `RG2ActionAdapter`, `RG2LegacyAdapter`
  - `planners.py`: `TidySlotManager`, 파지/배치 경로 플래너
  - `executor.py`: `SkillRegistry`, `_RunContext`, `TaskExecutor`
  - `skills.py`: Wave 1~2 스킬 레시피 및 `build_default_registry`
  - `fake_backends.py`: 오프라인 단위 검증용 Fake 백엔드 및 `_self_test`

순수 단위 검증 (ROS 불필요):
  python3 -m cobot2_control.robot_tasks --self-test
"""

from __future__ import annotations

import sys

from .backends import (
    ArmBackend,
    EpisodeRecorderProtocol,
    GripFeedback,
    GripperBackend,
    RG2ActionAdapter,
    RG2LegacyAdapter,
    create_rg2_adapter,
)
from .executor import (
    SkillHandler,
    SkillRegistry,
    TaskExecutor,
    _RunContext,
)
from .fake_backends import (
    _FakeArmBackend,
    _FakeGripperBackend,
    _self_test,
)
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
from .planners import (
    TidySlotManager,
    apply_keep_level_pose,
    compute_minimal_open_width_mm,
    compute_pick_plan,
    compute_place_on_object_pose,
)
from .primitives import (
    AllOf,
    AnyOf,
    ArmStep,
    ExternalSignal,
    ForceExceed,
    GripStep,
    HoldCurrent,
    ReachPose,
    StepObservation,
    TargetJoints,
    TargetPose,
    Termination,
    Timeout,
    TrajectoryGenerator,
    _AXIS_VECTORS,
)
from .rg2_gripper import (
    MAX_WIDTH_MM,
    GripperError,
    joint_rad_to_width_mm,
    width_mm_to_joint_rad,
)
from .skills import (
    _ensure_in_workspace,
    _resolve_target_spot_mm,
    _skill_handover,
    _skill_pick_hold,
    _skill_place_at,
    _skill_place_held,
    _skill_place_on_object,
    _skill_press,
    _skill_push_slide,
    _skill_return_lookout,
    _skill_tidy,
    build_default_registry,
)
from .task_types import (
    DEFAULT_ZONES_PATH,
    FAULT_STOP_MASK,
    LABEL_CONSTRAINT_RULES,
    NORMAL_STOP_MASK,
    Constraints,
    ControllerType,
    DestinationSpec,
    ExecutionEvent,
    ExecutionJitter,
    GraspMissedError,
    GraspTarget,
    RefineResult,
    StepOutcome,
    StopDecision,
    StopFlags,
    TaskCommand,
    TaskExecutionError,
    TaskPhase,
    TaskResult,
    TaskStatus,
    WorkspaceBounds,
    ZoneConfig,
    _STOP_FLAG_ORDER,
    _resolve_default_zones_path,
    load_zone_config,
    resolve_constraints,
    resolve_stop_decision,
    stop_flags_to_names,
)

if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        print("사용법: python3 -m cobot2_control.robot_tasks --self-test")
