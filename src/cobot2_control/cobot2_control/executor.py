"""`SkillRegistry` 및 `ArmStep`/`GripStep` 기반 `TaskExecutor` 실행 엔진."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .backends import ArmBackend, EpisodeRecorderProtocol, GripperBackend
from .m0609_arm import (
    ROBOT_STATE_NAMES,
    ArmCanceled,
    ArmError,
    ArmForceExceeded,
    force_delta_norm,
    joint_gap,
    pose_gap,
    verify_ik_tcp_consistency,
)
from .planners import (
    TidySlotManager,
    apply_keep_level_pose,
    compute_minimal_open_width_mm,
    compute_pick_plan,
    compute_place_plan,
)
from .primitives import (
    AnyOf,
    ArmStep,
    ForceExceed,
    GripStep,
    HoldCurrent,
    ReachPose,
    StepObservation,
    TargetJoints,
    TargetPose,
)
from .rg2_gripper import MAX_WIDTH_MM, GripperError
from .task_types import (
    Constraints,
    ControllerType,
    DestinationSpec,
    ExecutionEvent,
    GraspMissedError,
    GraspTarget,
    RefineResult,
    StepOutcome,
    StopFlags,
    TaskCommand,
    TaskExecutionError,
    TaskPhase,
    TaskResult,
    TaskStatus,
    ZoneConfig,
    load_zone_config,
    resolve_constraints,
    resolve_stop_decision,
)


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
    pick_is_topdown: bool = True
    pick_ori_zyz: Optional[List[float]] = None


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
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        self.arm = arm
        self.gripper = gripper
        self.zone_config = zone_config if zone_config is not None else load_zone_config()
        configure_guards = getattr(self.arm, "configure_ik_guards", None)
        if callable(configure_guards):
            rg = self.zone_config.robot_guards
            configure_guards(
                j3_limit_deg=rg.ik_j3_limit_deg,
                other_joint_limit_deg=rg.ik_other_joint_limit_deg,
                joint_weights=rg.ik_joint_weights,
                fk_consistency_tol_mm=rg.ikin_tcp_consistency_tol_mm,
            )
        if registry is None:
            from .skills import build_default_registry

            registry = build_default_registry()
        self.registry = registry
        self.event_callback = event_callback
        self.log_callback = log_callback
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

    def _log_arm_step_end(
        self,
        step: ArmStep,
        *,
        ref: int,
        start_pose: Optional[Sequence[float]],
        goal_pose: Optional[Sequence[float]],
        final_pose: Optional[Sequence[float]],
        start_joints: Optional[Sequence[float]],
        goal_joints: Optional[Sequence[float]],
        final_joints: Optional[Sequence[float]],
        duration_s: float,
        terminated_by: str,
    ) -> None:
        """정상 종료된 `ArmStep`의 시작/목표/종료 좌표를 한 줄로 기록한다 (동작 불변)."""
        if self.log_callback is None:
            return
        try:
            def _fmt(vals: Optional[Sequence[float]]) -> str:
                if vals is None:
                    return "None"
                return "[" + ", ".join(f"{float(v):.1f}" for v in vals) + "]"

            if isinstance(step.generator, TargetPose):
                err_mm = float("nan")
                err_deg = float("nan")
                if final_pose is not None and goal_pose is not None:
                    err_mm, err_deg = pose_gap(final_pose, goal_pose)
                line = (
                    f"[ARM_STEP_END] label={step.label} by={terminated_by} ref={ref} "
                    f"dur={duration_s:.2f}s start={_fmt(start_pose)} "
                    f"cur={_fmt(final_pose)} goal={_fmt(goal_pose)} "
                    f"err_mm={err_mm:.1f} err_deg={err_deg:.1f}"
                )
            elif isinstance(step.generator, TargetJoints):
                err_deg = float("nan")
                if final_joints is not None and goal_joints is not None:
                    err_deg = joint_gap(final_joints, goal_joints)
                pose_after = final_pose
                if pose_after is None:
                    try:
                        pose_after = self.arm.get_pose(ref=0)
                    except Exception:
                        pose_after = None
                line = (
                    f"[ARM_STEP_END] label={step.label} by={terminated_by} "
                    f"dur={duration_s:.2f}s start_j={_fmt(start_joints)} "
                    f"cur_j={_fmt(final_joints)} goal_j={_fmt(goal_joints)} "
                    f"err_deg={err_deg:.1f} cur_pose={_fmt(pose_after)}"
                )
            else:
                line = (
                    f"[ARM_STEP_END] label={step.label} by={terminated_by} "
                    f"dur={duration_s:.2f}s cur={_fmt(final_pose)}"
                )
            self.log_callback(line)
        except Exception:
            pass

    def _safe_release_width_mm(self, margin_mm: float = 30.0) -> float:
        """현재 실측 파지 폭 기준으로 안전 해제 개방 폭을 산출합니다 (측정 불가 시 MAX_WIDTH_MM)."""
        try:
            cur_w = self.gripper.get_width_mm()
        except Exception:
            cur_w = None
        if cur_w is not None and float(cur_w) > 0.5:
            return min(float(MAX_WIDTH_MM), float(cur_w) + float(margin_mm))
        return float(MAX_WIDTH_MM)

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
                viol = bounds.describe_violation(raw_goal[0], raw_goal[1], raw_goal[2])
                raise TaskExecutionError(
                    "OUT_OF_WORKSPACE",
                    f"ArmStep({step.label}) 목표가 작업 영역 밖입니다: "
                    f"({raw_goal[0]:.1f}, {raw_goal[1]:.1f}, {raw_goal[2]:.1f}) mm ({viol})",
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
                terminated_by = f"AlreadyAtGoal(d={d_start:.2f}mm, r={a_start:.2f}deg)"
                self._log_arm_step_end(
                    step,
                    ref=ref,
                    start_pose=start_pose,
                    goal_pose=goal_pose,
                    final_pose=start_pose,
                    start_joints=None,
                    goal_joints=None,
                    final_joints=None,
                    duration_s=0.0,
                    terminated_by=terminated_by,
                )
                return StepOutcome(
                    step_type="ArmStep",
                    label=step.label,
                    terminated_by=terminated_by,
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
        track_jog_mid = (
            step.label == "manual_jog"
            and isinstance(step.generator, TargetPose)
            and start_pose is not None
            and goal_pose is not None
        )
        start_gap_mm, start_gap_deg = pose_gap(start_pose, goal_pose) if track_jog_mid else (0.0, 0.0)
        jog_mid_logged = False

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
                    if track_jog_mid and not jog_mid_logged and start_pose is not None:
                        d_from_s, r_from_s = pose_gap(here_pose, start_pose)
                        if (start_gap_deg >= 2.0 and r_from_s >= 0.4 * start_gap_deg) or (
                            start_gap_mm >= 4.0 and d_from_s >= 0.4 * start_gap_mm
                        ):
                            cmd_summary["jog_mid_zyz"] = [float(v) for v in here_pose[3:6]]
                            jog_mid_logged = True
                elif isinstance(step.generator, TargetJoints):
                    here_joints = self.arm.get_joints()
                    busy = bool(self.arm.is_joint_motion_busy() or (state == 2))
                    if busy or joint_gap(here_joints, last_joints or here_joints) > 0.15:
                        motion_started = True
                        quiet_since = now
                        last_joints = here_joints
                else:
                    here_pose = self.arm.get_pose(ref=0)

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
                    state_name = ROBOT_STATE_NAMES.get(int(state), str(state))
                    if goal_pose is not None and here_pose is not None:
                        left_mm, left_deg = pose_gap(here_pose, goal_pose)
                        diag_parts = [
                            f"state={state}/{state_name}",
                            f"motion_started={motion_started}",
                            f"elapsed={now - begin:.2f}s",
                            f"max_dF={max_delta_seen:.1f}N",
                            f"cur={[round(float(v), 1) for v in here_pose]}",
                            f"goal={[round(float(v), 1) for v in goal_pose]}",
                        ]
                        if ref == 0:
                            viol = bounds.describe_violation(goal_pose[0], goal_pose[1], goal_pose[2])
                            diag_parts.append(f"bounds={viol or 'ok'}")
                        solve_ik = getattr(self.arm, "solve_ik_deg", None)
                        if callable(solve_ik):
                            try:
                                cur_j_diag = self.arm.get_joints()
                            except Exception:
                                cur_j_diag = None
                            try:
                                _, ik_diag = solve_ik(
                                    goal_pose,
                                    ref=ref,
                                    ref_joints_deg=cur_j_diag,
                                    sol_space_candidates=tuple(range(8)),
                                )
                                diag_parts.append(f"ik={ik_diag}")
                            except Exception as ik_exc:
                                diag_parts.append(f"ik_diag_err={type(ik_exc).__name__}")
                        short_stop_detail = (
                            f"ArmStep({step.label})이 목표까지 {left_mm:.1f} mm, {left_deg:.1f}도 남기고 멈췄습니다. "
                            f"[{' | '.join(diag_parts)}]"
                        )
                    elif goal_joints is not None and here_joints is not None:
                        left_deg = joint_gap(here_joints, goal_joints)
                        short_stop_detail = (
                            f"ArmStep({step.label})이 목표 관절각까지 {left_deg:.1f}도 남기고 멈췄습니다. "
                            f"[state={state}/{state_name} | motion_started={motion_started} | "
                            f"elapsed={now - begin:.2f}s | max_dF={max_delta_seen:.1f}N | "
                            f"cur_j={[round(float(v), 1) for v in here_joints]} | "
                            f"goal_j={[round(float(v), 1) for v in goal_joints]}]"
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

                    duration_s = now - begin
                    self._log_arm_step_end(
                        step,
                        ref=ref,
                        start_pose=start_pose,
                        goal_pose=goal_pose,
                        final_pose=here_pose,
                        start_joints=start_joints,
                        goal_joints=goal_joints,
                        final_joints=here_joints,
                        duration_s=duration_s,
                        terminated_by=decision.terminated_by,
                    )
                    return StepOutcome(
                        step_type="ArmStep",
                        label=step.label,
                        terminated_by=decision.terminated_by,
                        duration_s=duration_s,
                        final_pose=here_pose,
                        final_joints=here_joints,
                        max_force_delta_n=max_delta_seen,
                        stop_flags=decision.flags,
                        stop_flag_names=list(decision.flag_names),
                        command_summary=cmd_summary,
                    )
        finally:
            self.arm.moving = False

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
        ctx.pick_is_topdown = bool(plan.get("is_topdown", True))
        ctx.pick_ori_zyz = [float(v) for v in plan["grip"][3:6]]

        # 0) APPROACH 이동 전 IK 도달 가능성 사전 확인 (0 mm 이동 상태에서 UNREACHABLE_POSE 차단)
        ik_checker = getattr(self.arm, "check_pose_reachable", None)
        if callable(ik_checker):
            for lbl, pose in (("pick_above", plan["above"]), ("pick_grip", plan["grip"])):
                ok_ik, ik_reason = ik_checker(pose, ref=0)
                if not ok_ik:
                    raise TaskExecutionError(
                        "UNREACHABLE_POSE",
                        f"{lbl} 목표 포즈에 도달할 수 없습니다 ({ik_reason}) | "
                        f"xyz={[round(float(v), 1) for v in pose[:3]]}",
                    )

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

        # 2) 좁은 폭 상태로 6-DoF Pre-grasp까지 이동
        #    - 수직 접근(`is_topdown=True`): 기존 pick_up -> pick_over -> [DART] -> pick_above
        #    - 비수직 6-DoF(`is_topdown=False`): MoveJ 해공간 사전 정렬(PRESS와 동일 패턴) 우선 적용
        self._emit_event(
            ctx,
            TaskPhase.APPROACH,
            "move_to_pre_grasp",
            {"spot_mm": plan["spot_mm"], "is_topdown": bool(plan.get("is_topdown", True))},
        )
        travel_c = ctx.constraints.copy_with(keep_level=False)
        moved_above_by_movej = False
        if not bool(plan.get("is_topdown", True)):
            solve_ik = getattr(self.arm, "solve_ik_deg", None)
            if callable(solve_ik):
                try:
                    ref_j = self.arm.get_joints()
                except Exception:
                    ref_j = None
                ik_j, ik_msg = solve_ik(
                    plan["above"],
                    ref_joints_deg=ref_j,
                    sol_space_candidates=tuple(range(8)),
                )
                if ik_j is not None:
                    use_movej, err_mm = verify_ik_tcp_consistency(
                        self.arm,
                        ik_j,
                        plan["above"],
                        tol_mm=float(self.zone_config.robot_guards.ikin_tcp_consistency_tol_mm),
                    )
                    if not use_movej and err_mm is not None:
                        self._emit_event(
                            ctx,
                            TaskPhase.APPROACH,
                            "pick_pre_align_skip_ikin_tcp_mismatch",
                            {"err_mm": round(err_mm, 1), "ik": ik_msg},
                        )
                    if use_movej:
                        self._emit_event(
                            ctx,
                            TaskPhase.APPROACH,
                            "pick_pre_align_movej",
                            {"ik": ik_msg, "ik_j": [round(float(v), 1) for v in ik_j]},
                        )
                        ctx.step_history.append(
                            self.execute_arm_step(
                                ArmStep(
                                    generator=TargetJoints(
                                        ik_j,
                                        vel_deg_s=ctx.constraints.joint_speed_deg_s,
                                    ),
                                    termination=ReachPose(),
                                    constraints=travel_c,
                                    label="pick_pre_align",
                                ),
                                cancel_event=ctx.cancel_event,
                                recorder=ctx.recorder,
                            )
                        )
                        moved_above_by_movej = True
        if not moved_above_by_movej:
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
        # NOTE(backlog): D435i 근거리(<28 cm) 깊이 오차로 실기는 기본 OFF 유지.
        #   - REFINE_IMPLAUSIBLE 확장 검토(실기 테스트 후 적용): 높이 급증(가림/잔여 물체)은 차단 또는 상승 재확인,
        #     깊이 결손으로 인한 높이/폭 급감은 초기 Lookout 관측값 폴백 또는 유효 거리(>=30~35 cm) 밖 재관측.
        #   - TARGET_LOST 확장 검토: 제자리 재촬영 대신 RGB 2D 객체 추적·정렬 또는 유효 거리 밖 재관측 적용.
        if ctx.constraints.enable_closed_loop_refine and self._grasp_refiner is not None:
            # 손목 카메라 진동 안정화 대기 (취소 즉시 반응)
            if ctx.cancel_event is not None and ctx.cancel_event.wait(0.15):
                raise ArmCanceled("Pre-grasp 재관측 대기 중 취소되었습니다.")
            elif ctx.cancel_event is None:
                time.sleep(0.15)
            self._emit_event(ctx, TaskPhase.APPROACH, "pre_grasp_refine_start")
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
                    # 근접 시야에서는 구형·고곡률 물체 일부만 보여 폭이 과소 추정될 수 있으므로,
                    # 인접 장애물 회랑 제약이 없으면 초기 측정 폭까지 포괄하도록 개방 폭 하한을 보장합니다.
                    first_open_mm, _ = compute_minimal_open_width_mm(
                        first_width_mm,
                        margin_per_side_mm=float(ctx.constraints.finger_margin_per_side_mm),
                        max_open_mm=min(MAX_WIDTH_MM, float(self.zone_config.max_grasp_width_mm)),
                    )
                    plan["open_width_mm"] = max(float(plan["open_width_mm"]), first_open_mm)
                ctx.tip_above_table_mm = float(plan["tip_above_table_mm"])
                ctx.pick_is_topdown = bool(plan.get("is_topdown", True))
                ctx.pick_ori_zyz = [float(v) for v in plan["grip"][3:6]]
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
        self._emit_event(ctx, TaskPhase.DESCEND, "descend_to_grasp")
        ctx.step_history.append(
            self.execute_arm_step(
                ArmStep(
                    generator=TargetPose(plan["grip"], vel_mm_s=ctx.constraints.descend_speed_mm_s),
                    termination=ReachPose(),
                    constraints=travel_c,
                    label="pick_descend",
                ),
                cancel_event=ctx.cancel_event,
                recorder=ctx.recorder,
            )
        )

        # 파지 (`expect_object=True`, 실기 RG2 빈손 닫힘 1.0~1.5mm 오탐 방지를 위해 최소 폭 병행 검사)
        t_lbl = (command.target.name or "").strip().lower()
        thin_object = any(k in t_lbl for k in ("paper", "card", "sandpaper", "ruler", "tissue")) or (
            float(command.target.width_mm) <= 6.0 or float(command.target.height_mm) <= 6.0
        )
        min_grip_w_mm = 0.0 if thin_object else float(self.zone_config.robot_guards.min_grip_width_mm)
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

        # 비수직 6-DoF 파지 시 먼저 `-approach_axis` 직선 인출(pull-out)로 장애물에서 빠져나온 뒤 수직 상승
        if plan.get("pull_out") is not None:
            pull_out_vel = min(float(ctx.constraints.travel_speed_mm_s), 35.0)
            self._emit_event(
                ctx,
                TaskPhase.LIFT,
                "pull_out_object",
                {"pull_out_mm": [round(float(v), 1) for v in plan["pull_out"][:3]]},
            )
            ctx.step_history.append(
                self.execute_arm_step(
                    ArmStep(
                        generator=TargetPose(plan["pull_out"], vel_mm_s=pull_out_vel),
                        termination=ReachPose(),
                        constraints=travel_c,
                        label="pick_pull_out",
                    ),
                    cancel_event=ctx.cancel_event,
                    recorder=ctx.recorder,
                )
            )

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

    def _reject_if_gripper_occupied(
        self,
        ctx: _RunContext,
        narrow: StepOutcome,
        transit_w: float,
        width_before_mm: Optional[float],
    ) -> None:
        """이동용 닫힘 폭까지 닫히지 않으면 실물 그리퍼에 이미 물체가 있으므로 새 파지를 차단합니다.

        - 방금 닫으면서 문 물체(`width_before > got + 2 mm`)는 닫기 전 폭으로 재개방 후 중단.
        - 원래부터 물고 있던 물체는 공중 낙하를 막기 위해 열지 않고 `holding_object=True`로 동기화 후 중단.
        """
        got = narrow.final_width_mm
        if got is None or not narrow.grip_detected or float(got) <= transit_w + 5.0:
            return
        if width_before_mm is not None and float(width_before_mm) > float(got) + 2.0:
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
            f"손가락 사이에 이미 물체가 있습니다 (실측 폭 {float(got):.1f} mm). "
            "그리퍼 상태를 확인·정리한 뒤 다시 실행하세요.",
        )

    def _execute_place_at_pose(
        self,
        dest_pose: List[float],
        ctx: _RunContext,
        *,
        step_prefix: str = "place",
    ) -> StepOutcome:
        """물체를 들고 있는 상태에서 6-DoF 자세 계약(`T_obj_tcp`)을 유지하며 이동 → 소프트 터치 하강 → 해제 → 인출/후퇴."""
        cur_pose = self.arm.get_pose(ref=0)
        place_plan = compute_place_plan(
            dest_pose,
            cur_pose,
            self.zone_config,
            ctx.constraints,
            tip_above_table_mm=float(ctx.tip_above_table_mm),
            pick_is_topdown=bool(ctx.pick_is_topdown),
            pick_ori_zyz=ctx.pick_ori_zyz,
        )
        above_pose = place_plan["above"]
        place_pose = place_plan["place"]

        # 1) 상공 이동 (비수직 파지 물체는 기울기를 유지하며 수직 상공으로 이동)
        self._emit_event(
            ctx,
            TaskPhase.TRANSPORT,
            f"{step_prefix}_transport",
            {"above_pose": above_pose, "is_topdown": bool(place_plan["is_topdown"])},
        )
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
        release_w = self._safe_release_width_mm(margin_mm=30.0)
        self._emit_event(
            ctx,
            TaskPhase.RELEASE,
            f"{step_prefix}_release",
            {"descend_terminated_by": descend_outcome.terminated_by, "release_width_mm": round(release_w, 1)},
        )
        ctx.step_history.append(
            self.execute_grip_step(
                GripStep(
                    width_mm=release_w,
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

        # 4) 안전 후퇴 (비수직 6-DoF 배치 시 먼저 `-approach_axis`로 손을 빼내 놓인 물체 전도를 방지)
        retreat_c = ctx.constraints.copy_with(keep_level=False)
        if place_plan.get("pull_out") is not None:
            pull_out_vel = min(float(ctx.constraints.travel_speed_mm_s), 35.0)
            self._emit_event(
                ctx,
                TaskPhase.RETREAT,
                f"{step_prefix}_pull_out",
                {"pull_out_mm": [round(float(v), 1) for v in place_plan["pull_out"][:3]]},
            )
            ctx.step_history.append(
                self.execute_arm_step(
                    ArmStep(
                        generator=TargetPose(place_plan["pull_out"], vel_mm_s=pull_out_vel),
                        termination=ReachPose(),
                        constraints=retreat_c,
                        label=f"{step_prefix}_pull_out",
                    ),
                    cancel_event=ctx.cancel_event,
                    recorder=ctx.recorder,
                )
            )
        self._emit_event(ctx, TaskPhase.RETREAT, f"{step_prefix}_retreat")
        ctx.step_history.append(
            self.execute_arm_step(
                ArmStep(
                    generator=TargetPose(place_plan["retreat"], vel_mm_s=ctx.constraints.travel_speed_mm_s),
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
            recover_w = self._safe_release_width_mm(margin_mm=35.0)
            ctx.step_history.append(
                self.execute_grip_step(
                    GripStep(width_mm=recover_w, force_n=constraints.grip_force_n, label="recover_open"),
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
        except ArmCanceled as exc:
            self._emit_event(
                ctx,
                ctx.phase,
                "task_canceled",
                {"error_code": "CANCELED", "fail_hold": ctx.holding_object, "message": str(exc)},
            )
            return TaskResult(
                task_id=task_id,
                action="RECOVER_RELEASE",
                status=TaskStatus.CANCELED,
                phase=TaskPhase.RECOVER,
                holding_object=ctx.holding_object,
                error_code="CANCELED",
                message=str(exc),
                stop_flags=["CANCELED"],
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
        except ArmCanceled as exc:
            self._emit_event(
                ctx,
                ctx.phase,
                "task_canceled",
                {"error_code": "CANCELED", "fail_hold": ctx.holding_object, "message": str(exc)},
            )
            return TaskResult(
                task_id=task_id,
                action="RECOVER_PLACE_DOWN",
                status=TaskStatus.CANCELED,
                phase=ctx.phase,
                holding_object=ctx.holding_object,
                error_code="CANCELED",
                message=str(exc),
                recovery_hint=self._build_recovery_hint(ctx.phase, ctx.holding_object, "CANCELED"),
                stop_flags=["CANCELED"],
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
