"""Wave 1~2 태스크 스킬 레시피 구현 및 기본 `SkillRegistry` 빌더."""

from __future__ import annotations

import time
from typing import List, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .executor import HELD_WIDTH_SLACK_MM, SkillRegistry, TaskExecutor, _RunContext
from .m0609_arm import grasp_quat_to_doosan_zyz, pose_matrix
from .planners import apply_keep_level_pose, compute_place_on_object_pose
from .primitives import (
    AnyOf,
    ArmStep,
    ExternalSignal,
    ForceExceed,
    GripStep,
    HoldCurrent,
    ReachPose,
    TargetJoints,
    TargetPose,
    Termination,
    Timeout,
)
from .rg2_gripper import MAX_WIDTH_MM
from .task_types import (
    GraspTarget,
    StopFlags,
    TaskCommand,
    TaskExecutionError,
    TaskPhase,
)

HELD_ORIGIN = "origin"          # PLACE_HELD의 목적지: 집었던 자리
TABLE_SLACK_MM = 30.0           # 고른 점이 작업대보다 이만큼 높으면 다른 물건 위로 본다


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


def _skill_pick_hold(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`PICK_HOLD`: pick → 들어 올린 채로 끝. 어디에 놓을지는 다음 태스크(`PLACE_HELD`)가 정합니다."""
    executor._execute_pick(command, ctx)
    return "물체를 집어 들고 있습니다"


def _skill_place_held(executor: TaskExecutor, command: TaskCommand, ctx: _RunContext) -> str:
    """`PLACE_HELD`: `PICK_HOLD`로 들고 있는 물체를 내려놓기.

    목적지는 `origin`(집었던 자리), 구역 이름, 작업대 위의 한 점(`base_pose_mm`의 xyz) 중 하나입니다.
    점이면 방향은 잡은 그대로 쓰고, 높이는 잡은 높이로 계산합니다.
    갈 수 없는 곳은 움직이기 전에 `PLACE_REJECTED`로 거절하므로, 들고 있는 채로 다른 곳을 고를 수 있습니다.
    """
    held = executor.held
    if held is None:
        raise TaskExecutionError("NOT_HOLDING", "PICK_HOLD로 들고 있는 물체가 없습니다.")
    width = executor.gripper.get_width_mm()
    if held.width_mm is not None and width is not None and float(width) < held.width_mm - HELD_WIDTH_SLACK_MM:
        raise TaskExecutionError(
            "OBJECT_LOST",
            f"들고 있던 물체를 놓친 것 같습니다 (폭 {held.width_mm:.1f} → {float(width):.1f} mm). 그리퍼를 확인하세요.",
        )

    dest, floor_z = command.destination, float(executor.zone_config.floor_z_mm)
    ctx.tip_above_table_mm = held.tip_above_support_mm
    if dest.base_pose_mm is not None:
        x, y, z = (float(v) for v in dest.base_pose_mm[:3])
        if z > floor_z + TABLE_SLACK_MM:
            raise TaskExecutionError("PLACE_REJECTED", f"작업대 위가 아닌 곳에는 내려놓지 않습니다 (Z={z:.1f} mm).")
        pose = [x, y, floor_z + held.tip_above_support_mm] + held.grip_pose_mm[3:]
    elif dest.zone == HELD_ORIGIN:
        pose = list(held.grip_pose_mm)
    elif dest.zone:
        try:
            pose = executor._resolve_destination_pose(dest, dest.zone)
        except TaskExecutionError as exc:
            raise TaskExecutionError("PLACE_REJECTED", str(exc)) from exc
    else:
        raise TaskExecutionError("PLACE_REJECTED", "PLACE_HELD에는 내려놓을 곳(destination)이 필요합니다.")

    bounds = ctx.constraints.workspace_bounds or executor.zone_config.bounds
    above_z = min(pose[2] + float(ctx.constraints.approach_clearance_mm), bounds.max_z_mm)
    # 지금 높이로 먼저 옆으로 간다. 비스듬히 내려가면 들고 있는 물체가 다른 물건에 닿을 수 있다
    over = [pose[0], pose[1], min(max(float(executor.arm.get_pose(ref=0)[2]), above_z), bounds.max_z_mm)] + list(pose[3:])
    reachable = getattr(executor.arm, "check_pose_reachable", None)
    for label, goal in (("over", over), ("above", [pose[0], pose[1], above_z] + list(pose[3:])), ("place", pose)):
        if not bounds.contains_xyz(goal[0], goal[1], max(goal[2], bounds.min_z_mm)):
            raise TaskExecutionError("PLACE_REJECTED", f"작업 영역 밖입니다: X={goal[0]:.1f}, Y={goal[1]:.1f}")
        good, why = reachable(goal, ref=0) if callable(reachable) else (True, "")
        if not good:
            raise TaskExecutionError("PLACE_REJECTED", f"팔이 닿지 않는 곳입니다 ({label}: {why})")

    executor._emit_event(ctx, TaskPhase.TRANSPORT, "place_held_over", {"pose": over})
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(over, vel_mm_s=ctx.constraints.travel_speed_mm_s),
                termination=ReachPose(),
                constraints=ctx.constraints,
                label="place_held_over",
            ),
            cancel_event=ctx.cancel_event,
            recorder=ctx.recorder,
        )
    )
    descend = executor._execute_place_at_pose(pose, ctx, step_prefix="place_held")
    return f"들고 있던 물체를 내려놓았습니다 (하강 종료: {descend.terminated_by})"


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
    reg.register("PICK_HOLD", _skill_pick_hold, wave=1, description="물체를 집어 든 채로 기다리기")
    reg.register("PLACE_HELD", _skill_place_held, wave=1, description="들고 있는 물체를 고른 곳에 내려놓기")
    reg.register("RETURN_LOOKOUT", _skill_return_lookout, wave=1, description="관찰 자세 복귀")

    # Wave 2 (비파지/준접촉 스킬)
    reg.register("PUSH_SLIDE", _skill_push_slide, wave=2, description="얇거나 파지 불가한 물체 밀기/끌어오기")
    reg.register("PRESS", _skill_press, wave=2, description="버튼·스위치 외력 기반 누르기")
    reg.register("POUR_TILT", None, wave=2, description="파지 후 기울여 따르기")

    # Wave 3 (학습 정책 교체 예약)
    reg.register("INSERT", None, wave=3, description="접촉 정밀 삽입 (IL / Residual RL)")
    return reg
