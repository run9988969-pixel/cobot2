"""Wave 1~2 태스크 스킬 레시피 구현 및 기본 `SkillRegistry` 빌더."""

from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .executor import SkillRegistry, TaskExecutor, _RunContext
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
    press_depth_mm = 12.0
    clearance = float(ctx.constraints.approach_clearance_mm)
    x, y = float(spot[0]), float(spot[1])
    is_topdown_press = True
    pre_pose: Optional[List[float]] = None
    # 6-DoF 쿼터니언이 주어지면 접근축(`+Z_tool`)을 따라 벽면·경사면 버튼도 동일 경로로 누릅니다.
    if command.target.quat_xyzw is not None and len(command.target.quat_xyzw) == 4:
        quat = [float(v) for v in command.target.quat_xyzw]
        R_press = Rotation.from_quat(quat).as_matrix()
        appr = np.asarray(R_press[:, 2], dtype=np.float64)
        appr /= max(float(np.linalg.norm(appr)), 1e-12)
        is_topdown_press = abs(float(appr[2])) >= 0.98
        is_topdown_press = abs(float(appr[2])) >= 0.98
        if is_topdown_press:
            ori = grasp_quat_to_doosan_zyz(quat, cur_pose[3:6], symmetric_jaw=False)
        else:
            # 비수직 버튼 누르기는 접근축(+Z_tool)만 정렬하면 되므로 현재 TCP 자세(R_cur)에서
            # 최소 회전(Rodrigues)으로 정렬합니다. R_cur은 이미 Doosan TCP(link_6) 프레임이므로
            # R_LINK6_TO_RG2 보정이 포함된 grasp_quat_to_doosan_zyz를 거치면 매번 +90°가 누적됩니다.
            R_cur = pose_matrix(cur_pose)[:3, :3]
            z_cur = R_cur[:, 2]
            cross_v = np.cross(z_cur, appr)
            sin_a = float(np.linalg.norm(cross_v))
            cos_a = float(np.clip(np.dot(z_cur, appr), -1.0, 1.0))
            if sin_a < 1e-6:
                R_min = R_cur if cos_a > 0.0 else (Rotation.from_rotvec(math.pi * R_cur[:, 0]).as_matrix() @ R_cur)
            else:
                axis = cross_v / sin_a
                angle = math.atan2(sin_a, cos_a)
                R_min = Rotation.from_rotvec(axis * angle).as_matrix() @ R_cur
            ori = [float(v) for v in Rotation.from_matrix(R_min).as_euler("ZYZ", degrees=True)]
        z_surface = (
            max(float(spot[2]), float(executor.zone_config.floor_z_mm) + float(command.target.height_mm))
            if is_topdown_press
            else float(spot[2])
        )
        p_surf = np.array([x, y, z_surface], dtype=np.float64)
        p_above = p_surf - clearance * appr
        p_press = p_surf + press_depth_mm * appr
        p_above[2] = float(np.clip(p_above[2], bounds.min_z_mm, bounds.max_z_mm))
        if is_topdown_press:
            p_press[2] = max(float(p_press[2]), bounds.min_z_mm)
        else:
            pre_pose = [float(p_above[0]), float(p_above[1]), float(p_above[2])] + ori
        above_pose = [float(p_above[0]), float(p_above[1]), float(p_above[2])] + ori
        press_pose = [float(p_press[0]), float(p_press[1]), float(p_press[2])] + ori
        force_spec = "z" if is_topdown_press else "norm"
        z_top = z_surface
    else:
        z_top = max(float(spot[2]), float(executor.zone_config.floor_z_mm) + float(command.target.height_mm))
        z_press = max(z_top - press_depth_mm, bounds.min_z_mm)
        z_above = min(z_top + clearance, bounds.max_z_mm)
        ori = [float(cur_pose[3]), 180.0, float(cur_pose[5])]
        above_pose = [x, y, z_above] + ori
        press_pose = [x, y, z_press] + ori
        force_spec = "z"

    if not bounds.contains_xyz(press_pose[0], press_pose[1], press_pose[2]):
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"PRESS 대상 좌표가 작업 영역 밖입니다: X={press_pose[0]:.1f}, Y={press_pose[1]:.1f}, Z={press_pose[2]:.1f}",
        )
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

    # 2) 버튼 사전 정렬(비수직 시 MoveJ — ikin이 현재 TCP 기준으로 일치할 때만 사용) 및 접근
    executor._emit_event(ctx, TaskPhase.APPROACH, "press_approach", {"spot_mm": [x, y, z_top]})
    moved_above_by_movej = False
    if not is_topdown_press and pre_pose is not None:
        solve_ik = getattr(executor.arm, "solve_ik_deg", None)
        if callable(solve_ik):
            try:
                ref_j = executor.arm.get_joints()
            except Exception:
                ref_j = None
            # J3 한계(±150°)로 default clearance 지점이 접히면 더 앞쪽(버튼에서 65/50 mm) 후보도 탐색합니다.
            ik_j = None
            ik_msg = ""
            chosen_above = above_pose
            for clr_cand in (clearance, 65.0, 50.0):
                p_cand = p_surf - float(clr_cand) * appr
                p_cand[2] = float(np.clip(p_cand[2], bounds.min_z_mm, bounds.max_z_mm))
                cand_pose = [float(p_cand[0]), float(p_cand[1]), float(p_cand[2])] + ori
                ik_j, ik_msg = solve_ik(
                    cand_pose,
                    ref_joints_deg=ref_j,
                    sol_space_candidates=tuple(range(8)),
                )
                if ik_j is not None:
                    chosen_above = cand_pose
                    break
            pre_pose = chosen_above
            above_pose = chosen_above
            # DRCF 버전에 따라 /motion/ikin이 활성 TCP 대신 플랜지(Z=0) 기준 해를 반환할 수 있으므로
            # get_pose/fkin 일관성 검증으로 222 mm 오프셋 돌진을 차단합니다.
            if ik_j is not None:
                use_movej = True
                verify_fk = getattr(executor.arm, "forward_kinematics_mm", None)
                if callable(verify_fk):
                    fk_pose = verify_fk(ik_j)
                    if fk_pose is not None:
                        err_mm = math.dist(fk_pose[:3], pre_pose[:3])
                        if err_mm > 35.0:
                            use_movej = False
                            executor._emit_event(
                                ctx,
                                TaskPhase.APPROACH,
                                "press_pre_align_skip_ikin_tcp_mismatch",
                                {"err_mm": round(err_mm, 1), "ik": ik_msg},
                            )
                if use_movej:
                    executor._emit_event(
                        ctx,
                        TaskPhase.APPROACH,
                        "press_pre_align_movej",
                        {"ik": ik_msg, "ik_j": [round(float(v), 1) for v in ik_j]},
                    )
                    ctx.step_history.append(
                        executor.execute_arm_step(
                            ArmStep(
                                generator=TargetJoints(ik_j, vel_deg_s=ctx.constraints.joint_speed_deg_s),
                                termination=ReachPose(),
                                constraints=c_move,
                                label="press_pre_align",
                            ),
                            cancel_event=ctx.cancel_event,
                            recorder=ctx.recorder,
                        )
                    )
                    moved_above_by_movej = True

    if not moved_above_by_movej:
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

    # 3) 저속 접근 누르기 (`ReachPose` OR `ForceExceed(force_spec, touch_force_n)`)
    executor._emit_event(ctx, TaskPhase.DELIVER, "press_down")
    press_vel = min(float(ctx.constraints.descend_speed_mm_s), 10.0)
    press_out = executor.execute_arm_step(
        ArmStep(
            generator=TargetPose(press_pose, vel_mm_s=press_vel),
            termination=AnyOf(ReachPose(), ForceExceed(force_spec, ctx.constraints.touch_force_n)),
            constraints=c_move,
            label="press_descend",
        ),
        cancel_event=ctx.cancel_event,
        recorder=ctx.recorder,
    )
    ctx.step_history.append(press_out)

    # 외력 정지(ForceExceed) 직후 감속이 완전히 끝나기 전에 상승 명령을 덮어쓰면
    # 관성 잔여로 버튼 바닥(하드 스톱)을 재충돌하므로, 정지 안정화를 먼저 기다립니다.
    retreat_vel = min(float(ctx.constraints.travel_speed_mm_s), 25.0)
    if press_out.stop_flags & StopFlags.FORCE_TRIGGER:
        t_settle_end = time.monotonic() + 0.50
        t_min_end = time.monotonic() + 0.18
        while time.monotonic() < t_settle_end:
            executor.arm.spin_once(0.03)
            if time.monotonic() >= t_min_end and not executor.arm.is_motion_busy():
                break
        # 감속 관성으로 하드 스톱에 눌려 있는 상태에서는 반대 방향 후퇴 시작 시
        # 잔여력 해소(100+ -> 0 N) 변화량이 SAFETY_FORCE로 오발동하므로,
        # 접촉 해제용 짧은 직진 후퇴(8 mm)만 안전 힘 가드를 분리하고 본 후퇴에서는 즉시 복원합니다.
        try:
            cur_after = executor.arm.get_pose(ref=0)
            R_after = pose_matrix(cur_after)[:3, :3]
            p_rel = np.asarray(cur_after[:3], dtype=np.float64) - 8.0 * R_after[:, 2]
            release_pose = [float(p_rel[0]), float(p_rel[1]), float(p_rel[2])] + list(cur_after[3:6])
            c_release = c_move.copy_with(safety_max_force_n=0.0)
            ctx.step_history.append(
                executor.execute_arm_step(
                    ArmStep(
                        generator=TargetPose(release_pose, vel_mm_s=min(retreat_vel, 12.0)),
                        termination=ReachPose(),
                        constraints=c_release,
                        label="press_release",
                        timeout_s=2.5,
                    ),
                    cancel_event=ctx.cancel_event,
                    recorder=ctx.recorder,
                )
            )
        except Exception:
            pass

    # 4) 안전 상승 복귀 (접촉 직후 급반전 충격 방지: 저속 후퇴, SAFETY_FORCE 전면 활성)
    executor._emit_event(ctx, TaskPhase.RETREAT, "press_retreat")
    ctx.step_history.append(
        executor.execute_arm_step(
            ArmStep(
                generator=TargetPose(above_pose, vel_mm_s=retreat_vel),
                termination=ReachPose(pos_tol_mm=15.0),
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
