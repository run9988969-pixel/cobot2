"""Wave 1 `robot_tasks.py` · `bag_recorder.py` 단위 테스트 및 합동 Mock E2E 테스트.

실행 예:
  source /opt/ros/jazzy/setup.bash
  source ~/cobot2_ws/install/setup.bash
  pytest -v tests/test_wave1_tasks.py
"""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import List

import numpy as np
import pytest

from cobot2_control.m0609_arm import ArmCanceled, ArmError, ArmForceExceeded
from cobot2_control.robot_tasks import (
    AllOf,
    AnyOf,
    ArmStep,
    Constraints,
    ControllerType,
    DestinationSpec,
    ExecutionEvent,
    ExecutionJitter,
    ExternalSignal,
    ForceExceed,
    GraspTarget,
    GripStep,
    HoldCurrent,
    RG2LegacyAdapter,
    ReachPose,
    StepObservation,
    StopFlags,
    TargetJoints,
    TargetPose,
    TaskCommand,
    TaskExecutionError,
    TaskExecutor,
    TaskPhase,
    TaskStatus,
    Timeout,
    WorkspaceBounds,
    _FakeArmBackend,
    _FakeGripperBackend,
    apply_keep_level_pose,
    compute_pick_plan,
    compute_place_on_object_pose,
    load_zone_config,
    resolve_constraints,
    resolve_stop_decision,
    stop_flags_to_names,
)


def _sample_cup() -> GraspTarget:
    return GraspTarget(
        grasp_ok=True,
        name="cup",
        base_mm=[380.0, 40.0, 189.0],
        height_mm=90.0,
        width_mm=60.0,
        angle_deg=15.0,
        side_mm=0.0,
        score=88,
        source="Cornell",
    )


def _sample_tray() -> GraspTarget:
    return GraspTarget(
        grasp_ok=True,
        name="box",
        base_mm=[460.0, 140.0, 149.0],
        height_mm=50.0,
        width_mm=80.0,
        angle_deg=0.0,
    )


# ---------------------------------------------------------------------------
# 1. 설정 · 제약 · 데이터 계약 단위 테스트 (ROS 비의존)
# ---------------------------------------------------------------------------

def test_load_zone_config_cwd_independent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # CWD가 달라도 모듈 위치 기준 config/zones.yaml 로드
    cfg = load_zone_config()
    assert cfg.floor_z_mm == 99.0
    assert "user_handover" in cfg.zones
    assert "place_default" in cfg.zones
    assert "safe_drop" in cfg.zones
    assert len(cfg.tidy_slots) >= 4
    assert cfg.bounds.contains_xyz(400.0, 0.0, 300.0)
    assert not cfg.bounds.contains_xyz(-1000.0, 0.0, 300.0)
    assert not cfg.bounds.contains_xyz(400.0, 0.0, 50.0)


def test_constraints_resolution_priority():
    cfg = load_zone_config()
    # 1) cup 라벨 룰 적용
    c_cup = resolve_constraints(label="plastic cup", zone_config=cfg)
    assert c_cup.keep_level is True
    assert c_cup.grip_force_n == 12.0
    assert c_cup.travel_speed_mm_s == 25.0

    # 2) target recommended_force_n이 라벨 룰을 덮어씀
    c_rec = resolve_constraints(label="cup", zone_config=cfg, recommended_force_n=10.5)
    assert c_rec.grip_force_n == 10.5

    # 3) Command overrides가 최우선
    c_ov = resolve_constraints(
        label="cup",
        zone_config=cfg,
        recommended_force_n=10.5,
        overrides={"grip_force_n": 9.0, "keep_level": False},
    )
    assert c_ov.grip_force_n == 9.0
    assert c_ov.keep_level is False


def test_grasp_target_and_task_command_json_compat():
    # feat/modular-grasp /selected_object 형식 그대로 파싱
    raw_target = {
        "grasp_ok": True,
        "reason": "",
        "name": "cup",
        "stamp": 1798180000.123,
        "frame_id": "camera_color_optical_frame",
        "camera_mm": [12.4, -35.0, 480.2],
        "height_mm": 95.0,
        "width_mm": 62.0,
        "angle_deg": -15.0,
        "side_mm": 0.0,
        "score": 84,
        "from": "Cornell",
        "recommended_force_n": 13.0,
    }
    cmd = TaskCommand.from_dict(
        {
            "task_id": "20261226-001",
            "action": "handover",
            "target": raw_target,
            "destination": {"zone": "user_handover"},
            "release_mode": "hybrid",
            "raw_utterance": "저 컵 좀 가져다 줘",
        }
    )
    assert cmd.action == "HANDOVER"
    assert cmd.target is not None and cmd.target.source == "Cornell"
    assert cmd.target.recommended_force_n == 13.0
    roundtrip = TaskCommand.from_dict(cmd.to_dict())
    assert roundtrip.target.camera_mm == [12.4, -35.0, 480.2]
    assert roundtrip.raw_utterance == "저 컵 좀 가져다 줘"


# ---------------------------------------------------------------------------
# 2. Termination (`ForceExceed`, `ReachPose`, `ExternalSignal`, `AnyOf`/`AllOf`)
# ---------------------------------------------------------------------------

def test_force_exceed_axes_vectors_and_sustained():
    base = np.array([1.0, -2.0, 5.0])
    obs_template = dict(
        elapsed_s=0.5,
        quiet_s=0.0,
        pose=[400, 0, 300, 0, 180, 0],
        goal_pose=[400, 0, 200, 0, 180, 0],
        joints=None,
        goal_joints=None,
        base_force=base,
        busy=True,
        robot_state=2,
    )

    # 1) 방향 지정 "-z" vs "+z" vs 축 절대값 "z"
    f_neg_z = ForceExceed("-z", 6.0)
    f_pos_z = ForceExceed("+z", 6.0)
    f_abs_z = ForceExceed("z", 6.0)
    obs_down = StepObservation(now_s=1.0, force=base + np.array([0.0, 0.0, -7.0]), **obs_template)
    obs_up = StepObservation(now_s=1.0, force=base + np.array([0.0, 0.0, 7.0]), **obs_template)
    assert f_neg_z.check(obs_down) is not None
    assert f_neg_z.check(obs_up) is None
    assert f_pos_z.check(obs_up) is not None
    assert f_abs_z.check(obs_down) is not None and f_abs_z.check(obs_up) is not None

    # 2) 임의 3D 벡터 (1, 1, 0) 투영
    f_diag = ForceExceed((1.0, 1.0, 0.0), 5.0)
    obs_diag = StepObservation(now_s=1.0, force=base + np.array([4.0, 4.0, 0.0]), **obs_template)
    assert f_diag.check(obs_diag) is not None  # dot([4,4,0], [1/sqrt2, 1/sqrt2, 0]) = 5.66 >= 5.0

    # 3) sustained_s 노이즈 스파이크 필터
    f_sus = ForceExceed("norm", 5.0, sustained_s=0.1)
    assert f_sus.check(StepObservation(now_s=1.00, force=base + np.array([6.0, 0.0, 0.0]), **obs_template)) is None
    assert f_sus.check(StepObservation(now_s=1.05, force=base + np.array([6.0, 0.0, 0.0]), **obs_template)) is None
    assert f_sus.check(StepObservation(now_s=1.12, force=base + np.array([6.0, 0.0, 0.0]), **obs_template)) is not None

    # 4) AllOf 조합
    sig = threading.Event()
    comb = AllOf(ForceExceed("norm", 5.0), ExternalSignal(sig, "ok"))
    assert comb.check(StepObservation(now_s=1.0, force=base + np.array([6.0, 0.0, 0.0]), **obs_template)) is None
    sig.set()
    assert comb.check(StepObservation(now_s=1.0, force=base + np.array([6.0, 0.0, 0.0]), **obs_template)) is not None


def test_arm_step_distinguishes_normal_force_vs_safety_emergency():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend()
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    # Case A: 정상 소프트 터치 (8 N < safety 20 N) -> 정상 완료 + arm.stop()
    ticks = [0]
    def _touch_tick():
        ticks[0] += 1
        if ticks[0] == 3:
            arm.force = np.array([0.0, 0.0, 9.0])

    arm.on_tick = _touch_tick
    out = ex.execute_arm_step(
        ArmStep(
            generator=TargetPose([400.0, 0.0, 150.0, 0.0, 180.0, 0.0], vel_mm_s=15.0),
            termination=AnyOf(ReachPose(), ForceExceed("z", 8.0)),
            constraints=Constraints(safety_max_force_n=20.0, workspace_bounds=cfg.bounds),
            label="soft_touch_test",
        )
    )
    assert out.terminated_by.startswith("ForceExceed(z=")
    assert arm.stop_calls >= 1

    # Case B: 안전 상한 초과 (25 N > safety 20 N) -> 정상 종료가 아닌 비상 정지 ArmForceExceeded!
    arm.force = np.zeros(3)
    ticks[0] = 0
    def _crash_tick():
        ticks[0] += 1
        if ticks[0] == 2:
            arm.force = np.array([0.0, 0.0, 25.0])

    arm.on_tick = _crash_tick
    with pytest.raises(ArmForceExceeded):
        ex.execute_arm_step(
            ArmStep(
                generator=TargetPose([400.0, 0.0, 150.0, 0.0, 180.0, 0.0], vel_mm_s=15.0),
                termination=AnyOf(ReachPose(), ForceExceed("z", 8.0)),
                constraints=Constraints(safety_max_force_n=20.0, workspace_bounds=cfg.bounds),
                label="emergency_force_test",
            )
        )


# ---------------------------------------------------------------------------
# 3. 기하 · 계획 · Jitter/DART · Hand-Eye 변환 테스트
# ---------------------------------------------------------------------------

def test_pick_plan_camera_hand_eye_and_dart_jitter():
    cfg = load_zone_config()
    cur_pose = [400.0, 0.0, 350.0, 0.0, 180.0, 0.0]
    # 단순 Hand-Eye 항등 변환: ZYZ(0, 180, 0) = diag(-1, 1, -1)
    # camera [10, 20, 160] -> base [400 - 10, 0 + 20, 350 - 160] = [390, 20, 190]
    hand_eye = np.eye(4, dtype=np.float64)
    target = GraspTarget(
        name="bottle",
        camera_mm=[10.0, 20.0, 160.0],
        height_mm=91.0,
        width_mm=55.0,
        angle_deg=5.0,
    )
    c = resolve_constraints(label="bottle", zone_config=cfg)
    plan = compute_pick_plan(
        target,
        cur_pose,
        cfg,
        c,
        hand_eye_matrix=hand_eye,
        jitter=ExecutionJitter(enabled=True, approach_clearance_delta_mm=15.0, dart_offset_xy_mm=12.0, seed=42),
        verify_table_z=True,
    )
    assert math.isclose(plan["spot_mm"][0], 390.0, abs_tol=1e-3)
    assert math.isclose(plan["spot_mm"][1], 20.0, abs_tol=1e-3)
    assert plan["dart_above"] is not None
    assert plan["dart_above"][:2] != plan["above"][:2]


def test_pick_plan_rejects_unsafe_targets():
    cfg = load_zone_config()
    cur_pose = [400.0, 0.0, 350.0, 0.0, 180.0, 0.0]
    c = resolve_constraints(zone_config=cfg)

    # 작업 영역 밖 (M0609 물리 반경 ±850 mm 초과)
    with pytest.raises(Exception) as e1:
        compute_pick_plan(GraspTarget(base_mm=[1000.0, 0.0, 160.0], height_mm=60.0, width_mm=40.0), cur_pose, cfg, c)
    assert e1.value.error_code == "OUT_OF_WORKSPACE"

    # 옆 장애물 간섭
    with pytest.raises(Exception) as e2:
        compute_pick_plan(
            GraspTarget(base_mm=[400.0, 0.0, 160.0], height_mm=60.0, width_mm=40.0, side_mm=20.0),
            cur_pose, cfg, c,
        )
    assert e2.value.error_code == "OBSTACLE_BLOCKED"

    # grasp_ok=False
    with pytest.raises(Exception) as e3:
        compute_pick_plan(GraspTarget(grasp_ok=False, reason="depth invalid", base_mm=[400.0, 0.0, 160.0]), cur_pose, cfg, c)
    assert e3.value.error_code == "INVALID_TARGET"


def test_place_on_object_pose_height_math():
    cfg = load_zone_config()
    cur = [400.0, 0.0, 350.0, 0.0, 180.0, 0.0]
    c = resolve_constraints(zone_config=cfg)
    held = _sample_cup()
    tray = _sample_tray()  # height=50 mm -> z_top = 99 + 50 = 149 mm
    pose = compute_place_on_object_pose(held, tray, cur, cfg, c, tip_above_table_mm=15.0)
    assert math.isclose(pose[0], 460.0) and math.isclose(pose[1], 140.0)
    assert math.isclose(pose[2], 149.0 + 15.0)
    assert math.isclose(pose[4], 180.0)


# ---------------------------------------------------------------------------
# 4. Wave 1 태스크 전체 시나리오 + Fail-Hold 복구 테스트 (Fake 백엔드)
# ---------------------------------------------------------------------------

def test_handover_hybrid_force_pull_and_keep_level():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=55.0)
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    deliver_ticks = [0]
    in_deliver = [False]

    def _pull_on_deliver(ev: ExecutionEvent) -> None:
        if ev.event == "await_handover_release":
            in_deliver[0] = True

    def _on_tick() -> None:
        if in_deliver[0]:
            deliver_ticks[0] += 1
            if deliver_ticks[0] == 2:
                # HoldCurrent가 base_force를 채집한 뒤 당김 외력 인가 (4.0 N < 5.5 N < safety 20.0 N)
                arm.force = np.array([5.5, 0.0, 0.0])

    arm.on_tick = _on_tick
    ex.event_callback = _pull_on_deliver
    res = ex.run(TaskCommand(task_id="ho-pull", action="HANDOVER", target=_sample_cup()))
    assert res.status == TaskStatus.SUCCEEDED, res
    assert res.holding_object is False
    assert "ForceExceed(norm=" in res.message
    transport = [s for s in res.step_history if s.label == "handover_transport"][0]
    assert math.isclose(transport.command_summary["resolved_goal_pose"][4], 180.0)


def test_handover_timeout_preserves_fail_hold_and_recovers():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=55.0)
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    res = ex.run(
        TaskCommand(
            task_id="ho-timeout",
            action="HANDOVER",
            target=_sample_cup(),
            constraints={"handover_timeout_s": 0.08},
        )
    )
    # 불변식: 타임아웃 시 절대 물체를 놓지 않고 Fail-Hold 유지!
    assert res.status == TaskStatus.FAILED
    assert res.error_code == "HANDOVER_TIMEOUT"
    assert res.holding_object is True
    assert grip.is_holding() is True
    assert "Fail-Hold" in res.recovery_hint

    # 사용자 확인 후 안전 구역 배치 복구
    rec = ex.recover_place_down(zone="safe_drop")
    assert rec.status == TaskStatus.SUCCEEDED
    assert rec.holding_object is False
    assert grip.is_holding() is False


def test_transport_cancel_triggers_fail_hold_and_recover_release():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=55.0)
    ex = TaskExecutor(arm, grip, zone_config=cfg)
    cancel_ev = threading.Event()

    def _cancel_in_transport(ev: ExecutionEvent) -> None:
        if ev.phase == TaskPhase.TRANSPORT:
            cancel_ev.set()

    ex.event_callback = _cancel_in_transport
    res = ex.run(
        TaskCommand(task_id="cancel-1", action="PLACE_AT", target=_sample_cup()),
        cancel_event=cancel_ev,
    )
    assert res.status == TaskStatus.CANCELED
    assert res.error_code == "CANCELED"
    assert res.phase == TaskPhase.TRANSPORT
    assert res.holding_object is True
    assert grip.is_holding() is True

    rec = ex.recover_release()
    assert rec.status == TaskStatus.SUCCEEDED
    assert rec.holding_object is False
    assert grip.is_holding() is False


def test_grasp_missed_reopens_and_retreats():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=None)  # 물체 없음 -> 빈손 파지
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    res = ex.run(TaskCommand(task_id="miss-1", action="PLACE_AT", target=_sample_cup()))
    assert res.status == TaskStatus.FAILED
    assert res.error_code == "GRASP_MISSED"
    assert res.holding_object is False
    assert grip.get_width_mm() >= 100.0  # 자동 재열기 확인


def test_place_on_object_and_tidy_slots_and_lookout():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=50.0)
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    # 1) PLACE_ON (alias -> PLACE_ON_OBJECT)
    res_on = ex.run(
        TaskCommand(
            task_id="on-1",
            action="PLACE_ON",
            target=_sample_cup(),
            secondary_target=_sample_tray(),
        )
    )
    assert res_on.status == TaskStatus.SUCCEEDED
    assert res_on.action == "PLACE_ON_OBJECT"

    # 2) TIDY 슬롯 순차 할당 -> 가득 참 -> 리셋
    for i in range(ex.tidy_slots.capacity):
        r = ex.run(TaskCommand(task_id=f"tidy-{i}", action="TIDY", target=_sample_cup()))
        assert r.status == TaskStatus.SUCCEEDED, r
        assert f"슬롯 #{i}" in r.message
    r_full = ex.run(TaskCommand(task_id="tidy-full", action="TIDY", target=_sample_cup()))
    assert r_full.status == TaskStatus.FAILED and r_full.error_code == "TRAY_FULL"
    ex.tidy_slots.reset()
    assert len(ex.tidy_slots.available_indices()) == ex.tidy_slots.capacity

    # 3) RETURN_LOOKOUT
    arm.joints = [15.0, -10.0, 70.0, 5.0, 80.0, 20.0]
    r_lo = ex.run(TaskCommand(task_id="lookout-1", action="RETURN_LOOKOUT"))
    assert r_lo.status == TaskStatus.SUCCEEDED
    assert all(math.isclose(a, b, abs_tol=1.5) for a, b in zip(arm.joints, cfg.lookout_joints_deg))

    # 4) Wave 2/3 미구현 예약 항목 NOT_IMPLEMENTED (PRESS/PUSH_SLIDE는 구현 완료)
    for reserved in ("POUR_TILT", "INSERT"):
        r_ni = ex.run(TaskCommand(task_id=f"ni-{reserved}", action=reserved))
        assert r_ni.status == TaskStatus.NOT_IMPLEMENTED and r_ni.error_code == "NOT_IMPLEMENTED"


# ---------------------------------------------------------------------------
# 5. StopFlags 비트마스크 · 상태 전이 시퀀스 · 단계별 중단 매트릭스 · 엣지 케이스
# ---------------------------------------------------------------------------

def _dedup_phases(events: List[ExecutionEvent]) -> List[TaskPhase]:
    out: List[TaskPhase] = []
    for ev in events:
        if not out or out[-1] != ev.phase:
            out.append(ev.phase)
    return out


def test_stop_flags_simultaneous_events_and_policy_table():
    # 1) 순수 정책 결정 테이블 검증 (동시 발생 비트 전량 보존 + 안전 분기)
    d1 = resolve_stop_decision(
        StopFlags.CANCELED | StopFlags.SAFETY_FORCE,
        [],
        is_hold=False,
        step_label="s1",
        delta_norm=24.0,
        safety_limit=20.0,
    )
    assert d1.is_fault and d1.should_stop_arm
    assert d1.exception_kind == "ArmForceExceeded"
    assert d1.flag_names == ["CANCELED", "SAFETY_FORCE"]

    d2 = resolve_stop_decision(
        StopFlags.CANCELED | StopFlags.ROBOT_FAULT,
        [],
        is_hold=False,
        step_label="s2",
        robot_state=5,
    )
    assert d2.is_fault and d2.exception_kind == "ArmError"
    assert d2.flag_names == ["CANCELED", "ROBOT_FAULT"]

    d3 = resolve_stop_decision(
        StopFlags.FORCE_TRIGGER | StopFlags.SAFETY_FORCE,
        ["ForceExceed(z=24N)"],
        is_hold=False,
        step_label="s3",
        delta_norm=24.0,
        safety_limit=20.0,
    )
    assert d3.is_fault and d3.exception_kind == "ArmForceExceeded"
    assert d3.flag_names == ["FORCE_TRIGGER", "SAFETY_FORCE"]

    d4 = resolve_stop_decision(
        StopFlags.REACHED | StopFlags.FORCE_TRIGGER,
        ["ReachPose(...)", "ForceExceed(...)"],
        is_hold=False,
        step_label="s4",
    )
    assert not d4.is_fault and d4.should_stop_arm is True
    assert d4.flag_names == ["REACHED", "FORCE_TRIGGER"]

    d5 = resolve_stop_decision(
        StopFlags.REACHED, ["ReachPose(...)"], is_hold=False, step_label="s5"
    )
    assert not d5.is_fault and d5.should_stop_arm is False

    # 2) 실제 execute_arm_step()에서 같은 틱에 cancel + safety_force 동시 주입 -> 두 비트 모두 보존!
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend()
    ex = TaskExecutor(arm, grip, zone_config=cfg)
    cancel_ev = threading.Event()
    ticks = [0]

    def _dual_fault_tick():
        ticks[0] += 1
        if ticks[0] == 2:
            cancel_ev.set()
            arm.force = np.array([0.0, 0.0, 26.0])

    arm.on_tick = _dual_fault_tick
    with pytest.raises(ArmForceExceeded) as exc_info:
        ex.execute_arm_step(
            ArmStep(
                generator=TargetPose([400.0, 0.0, 150.0, 0.0, 180.0, 0.0], vel_mm_s=15.0),
                termination=AnyOf(ReachPose(), ForceExceed("z", 8.0)),
                constraints=Constraints(safety_max_force_n=20.0, workspace_bounds=cfg.bounds),
                label="dual_fault",
            ),
            cancel_event=cancel_ev,
        )
    exc = exc_info.value
    # 같은 틱에 FORCE_TRIGGER(26>=8) + CANCELED + SAFETY_FORCE(26>20) 3비트가 모두 보존됨!
    assert exc.stop_flags == (
        StopFlags.FORCE_TRIGGER | StopFlags.CANCELED | StopFlags.SAFETY_FORCE
    )
    assert exc.stop_flag_names == ["FORCE_TRIGGER", "CANCELED", "SAFETY_FORCE"]

    # 3) 같은 틱에 ReachPose + ForceExceed 동시 충족 -> 정상 완료 + 두 비트 모두 보존!
    arm.on_tick = None
    arm.force = np.zeros(3)
    arm.pose = [400.0, 0.0, 320.0, 0.0, 180.0, 0.0]
    goal = [400.0, 0.0, 320.0, 0.0, 180.0, 0.0]  # 이미 목표 위치 -> settle 후 REACHED

    def _force_at_settle():
        if not arm.is_motion_busy():
            arm.force = np.array([0.0, 0.0, 9.0])

    arm.on_tick = _force_at_settle
    out_dual_ok = ex.execute_arm_step(
        ArmStep(
            generator=TargetPose(goal, vel_mm_s=40.0),
            termination=AnyOf(
                ReachPose(settle_s=0.0, min_wait_s=0.0),
                ForceExceed("z", 8.0),
            ),
            constraints=Constraints(safety_max_force_n=20.0, workspace_bounds=cfg.bounds),
            label="dual_normal",
        )
    )
    assert out_dual_ok.stop_flags == (StopFlags.REACHED | StopFlags.FORCE_TRIGGER)
    assert out_dual_ok.stop_flag_names == ["REACHED", "FORCE_TRIGGER"]

    # 4) HANDOVER에서 TERM_TIMEOUT과 EXTERNAL_SIGNAL이 같은 틱에 동시 켜지면 수령 의사로 정상 완료
    arm.on_tick = None
    arm.force = np.zeros(3)
    confirm = threading.Event()
    confirm.set()
    res_tie = ex.run(
        TaskCommand(
            task_id="ho-tie",
            action="HANDOVER",
            target=_sample_cup(),
            constraints={"handover_timeout_s": 0.0},
        ),
        confirm_event=confirm,
    )
    assert res_tie.status == TaskStatus.SUCCEEDED, res_tie
    hold_step = [s for s in res_tie.step_history if s.label == "handover_hold_wait"][0]
    assert StopFlags.EXTERNAL_SIGNAL in hold_step.stop_flags
    assert StopFlags.TERM_TIMEOUT in hold_step.stop_flags


def test_phase_transition_sequences_and_holding_invariants():
    expected_full_flow = [
        TaskPhase.PRECHECK,
        TaskPhase.APPROACH,
        TaskPhase.DESCEND,
        TaskPhase.GRASP,
        TaskPhase.LIFT,
        TaskPhase.TRANSPORT,
        TaskPhase.DELIVER,
        TaskPhase.RELEASE,
        TaskPhase.RETREAT,
    ]
    cfg = load_zone_config()

    for action, extra_cmd in (
        ("HANDOVER", {"release_mode": "immediate"}),
        ("PLACE_AT", {}),
        ("PLACE_ON_OBJECT", {"secondary_target": _sample_tray()}),
        ("TIDY", {}),
    ):
        arm = _FakeArmBackend()
        grip = _FakeGripperBackend(virtual_object_mm=55.0)
        events: List[ExecutionEvent] = []
        ex = TaskExecutor(arm, grip, zone_config=cfg, event_callback=events.append)

        res = ex.run(
            TaskCommand(task_id=f"seq-{action}", action=action, target=_sample_cup(), **extra_cmd)
        )
        assert res.status == TaskStatus.SUCCEEDED, (action, res)
        assert _dedup_phases(events) == expected_full_flow, (action, _dedup_phases(events))

        # 단계별 holding_object 불변식 검증:
        # GRASP 이전/진입은 False, LIFT/TRANSPORT/DELIVER는 True, RETREAT는 False
        by_phase = {}
        for ev in events:
            by_phase.setdefault(ev.phase, []).append(ev.holding_object)
        assert all(h is False for h in by_phase[TaskPhase.PRECHECK])
        assert all(h is False for h in by_phase[TaskPhase.APPROACH])
        assert all(h is False for h in by_phase[TaskPhase.DESCEND])
        assert all(h is True for h in by_phase[TaskPhase.LIFT])
        assert all(h is True for h in by_phase[TaskPhase.TRANSPORT])
        assert all(h is True for h in by_phase[TaskPhase.DELIVER])
        assert all(h is False for h in by_phase[TaskPhase.RETREAT])

    # RETURN_LOOKOUT 전이 검증
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend()
    events_lo: List[ExecutionEvent] = []
    ex_lo = TaskExecutor(arm, grip, zone_config=cfg, event_callback=events_lo.append)
    r_lo = ex_lo.run(TaskCommand(task_id="seq-lo", action="RETURN_LOOKOUT"))
    assert r_lo.status == TaskStatus.SUCCEEDED
    assert _dedup_phases(events_lo) == [TaskPhase.PRECHECK, TaskPhase.RETREAT]


def test_abort_matrix_across_all_phases():
    cfg = load_zone_config()

    # 1) APPROACH 중 취소 -> holding=False
    arm, grip = _FakeArmBackend(), _FakeGripperBackend(virtual_object_mm=55.0)
    cancel = threading.Event()
    ex = TaskExecutor(
        arm,
        grip,
        zone_config=cfg,
        event_callback=lambda ev: cancel.set() if ev.event == "move_to_pre_grasp" else None,
    )
    r = ex.run(TaskCommand(task_id="ab-app", action="PLACE_AT", target=_sample_cup()), cancel_event=cancel)
    assert r.status == TaskStatus.CANCELED and r.phase == TaskPhase.APPROACH
    assert r.holding_object is False and "CANCELED" in r.stop_flags

    # 2) DESCEND 중 취소 -> holding=False
    arm, grip = _FakeArmBackend(), _FakeGripperBackend(virtual_object_mm=55.0)
    cancel = threading.Event()
    ex = TaskExecutor(
        arm,
        grip,
        zone_config=cfg,
        event_callback=lambda ev: cancel.set() if ev.phase == TaskPhase.DESCEND else None,
    )
    r = ex.run(TaskCommand(task_id="ab-desc", action="PLACE_AT", target=_sample_cup()), cancel_event=cancel)
    assert r.status == TaskStatus.CANCELED and r.phase == TaskPhase.DESCEND
    assert r.holding_object is False

    # 3) GRASP 도중 그리퍼 닫기 중 취소 -> gripper cancel + holding=False
    arm, grip = _FakeArmBackend(), _FakeGripperBackend(virtual_object_mm=55.0)
    cancel = threading.Event()
    grip.on_move = lambda w: cancel.set() if w == 0.0 else None
    ex = TaskExecutor(arm, grip, zone_config=cfg)
    r = ex.run(TaskCommand(task_id="ab-grasp", action="PLACE_AT", target=_sample_cup()), cancel_event=cancel)
    assert r.status == TaskStatus.CANCELED and r.phase == TaskPhase.GRASP
    assert r.holding_object is False and grip.cancel_calls >= 1

    # 4) LIFT 중 비상 충돌 외력(25 N > 20 N) -> FORCE_EXCEEDED + Fail-Hold (holding=True)
    arm, grip = _FakeArmBackend(), _FakeGripperBackend(virtual_object_mm=55.0)
    in_lift = [False]
    lift_ticks = [0]

    def _lift_ev(ev: ExecutionEvent):
        if ev.phase == TaskPhase.LIFT:
            in_lift[0] = True

    def _lift_tick():
        if in_lift[0]:
            lift_ticks[0] += 1
            if lift_ticks[0] == 2:
                arm.force = np.array([0.0, 0.0, 25.0])

    arm.on_tick = _lift_tick
    ex = TaskExecutor(arm, grip, zone_config=cfg, event_callback=_lift_ev)
    r = ex.run(TaskCommand(task_id="ab-lift-f", action="PLACE_AT", target=_sample_cup()))
    assert r.status == TaskStatus.FAILED and r.error_code == "FORCE_EXCEEDED"
    assert r.phase == TaskPhase.LIFT and r.holding_object is True
    assert grip.is_holding() is True and "SAFETY_FORCE" in r.stop_flags

    # 5) TRANSPORT 중 제어기 이상(state=5 SAFE_STOP) -> ARM_ERROR + Fail-Hold (holding=True)
    arm, grip = _FakeArmBackend(), _FakeGripperBackend(virtual_object_mm=55.0)
    in_tr = [False]

    def _tr_ev(ev: ExecutionEvent):
        if ev.phase == TaskPhase.TRANSPORT:
            in_tr[0] = True

    def _tr_tick():
        if in_tr[0]:
            arm.robot_state = 5  # SAFE_STOP

    arm.on_tick = _tr_tick
    ex = TaskExecutor(arm, grip, zone_config=cfg, event_callback=_tr_ev)
    r = ex.run(TaskCommand(task_id="ab-tr-fault", action="HANDOVER", target=_sample_cup()))
    assert r.status == TaskStatus.FAILED and r.error_code == "ARM_ERROR"
    assert r.phase == TaskPhase.TRANSPORT and r.holding_object is True
    assert grip.is_holding() is True and "ROBOT_FAULT" in r.stop_flags

    # 6) DELIVER(하강 소프트 터치) 중 비상 외력(25 N) -> FORCE_TRIGGER + SAFETY_FORCE 동시 기록 + Fail-Hold
    arm, grip = _FakeArmBackend(), _FakeGripperBackend(virtual_object_mm=55.0)
    in_del = [False]
    del_ticks = [0]

    def _del_ev(ev: ExecutionEvent):
        if ev.phase == TaskPhase.DELIVER:
            in_del[0] = True

    def _del_tick():
        if in_del[0]:
            del_ticks[0] += 1
            if del_ticks[0] == 2:
                arm.force = np.array([0.0, 0.0, 25.0])

    arm.on_tick = _del_tick
    ex = TaskExecutor(arm, grip, zone_config=cfg, event_callback=_del_ev)
    r = ex.run(TaskCommand(task_id="ab-del-crash", action="PLACE_AT", target=_sample_cup()))
    assert r.status == TaskStatus.FAILED and r.error_code == "FORCE_EXCEEDED"
    assert r.phase == TaskPhase.DELIVER and r.holding_object is True
    assert "FORCE_TRIGGER" in r.stop_flags and "SAFETY_FORCE" in r.stop_flags


def test_arm_step_edge_cases_and_legacy_rg2_adapter():
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend()
    ex = TaskExecutor(arm, grip, zone_config=cfg)

    # 1) ControllerType.COMPLIANCE / SERVO_STREAM -> NOT_IMPLEMENTED
    for ctrl in (ControllerType.COMPLIANCE, ControllerType.SERVO_STREAM):
        with pytest.raises(TaskExecutionError) as e_ctrl:
            ex.execute_arm_step(
                ArmStep(generator=HoldCurrent(), termination=Timeout(0.1), controller=ctrl, label="ctrl_ni")
            )
        assert e_ctrl.value.error_code == "NOT_IMPLEMENTED"

    # 2) relative=True TargetPose & TargetJoints
    arm.pose = [400.0, 0.0, 300.0, 0.0, 180.0, 0.0]
    out_rp = ex.execute_arm_step(
        ArmStep(
            generator=TargetPose([20.0, -10.0, 15.0, 0.0, 0.0, 0.0], relative=True, vel_mm_s=120.0),
            termination=ReachPose(settle_s=0.05, min_wait_s=0.05),
            constraints=Constraints(workspace_bounds=cfg.bounds),
            label="rel_pose",
        )
    )
    assert math.isclose(out_rp.final_pose[0], 420.0, abs_tol=1.0)
    assert math.isclose(out_rp.final_pose[1], -10.0, abs_tol=1.0)
    assert math.isclose(out_rp.final_pose[2], 315.0, abs_tol=1.0)
    assert out_rp.stop_flags == StopFlags.REACHED

    arm.joints = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
    out_rj = ex.execute_arm_step(
        ArmStep(
            generator=TargetJoints([10.0, -5.0, 0.0, 0.0, 0.0, 0.0], relative=True, vel_deg_s=120.0),
            termination=ReachPose(settle_s=0.05, min_wait_s=0.05),
            constraints=Constraints(workspace_bounds=cfg.bounds),
            label="rel_joints",
        )
    )
    assert math.isclose(out_rj.final_joints[0], 10.0, abs_tol=1.0)
    assert math.isclose(out_rj.final_joints[1], -5.0, abs_tol=1.0)

    # 3) SHORT_STOP: 목표까지 크게 남긴 채 강제 정지 -> ArmError + SHORT_STOP 비트
    ticks = [0]

    def _stall_early():
        ticks[0] += 1
        if ticks[0] == 2:
            arm._target_pose = None
            arm.robot_state = 1

    arm.on_tick = _stall_early
    with pytest.raises(ArmError) as e_ss:
        ex.execute_arm_step(
            ArmStep(
                generator=TargetPose([550.0, 0.0, 315.0, 0.0, 180.0, 0.0], vel_mm_s=20.0),
                termination=ReachPose(settle_s=0.25, min_wait_s=0.15),
                constraints=Constraints(workspace_bounds=cfg.bounds),
                label="short_stop_case",
                poll_dt_s=0.02,
            )
        )
    assert StopFlags.SHORT_STOP in getattr(e_ss.value, "stop_flags", StopFlags.NONE)

    # 4) STEP_TIMEOUT: timeout_s 내에 도달 불가 -> ArmError + STEP_TIMEOUT 비트
    arm.on_tick = None
    with pytest.raises(ArmError) as e_to:
        ex.execute_arm_step(
            ArmStep(
                generator=TargetPose([600.0, 0.0, 315.0, 0.0, 180.0, 0.0], vel_mm_s=5.0),
                termination=ReachPose(),
                constraints=Constraints(workspace_bounds=cfg.bounds),
                label="step_timeout_case",
                timeout_s=0.05,
                poll_dt_s=0.01,
            )
        )
    assert StopFlags.STEP_TIMEOUT in getattr(e_to.value, "stop_flags", StopFlags.NONE)

    # 5) RG2LegacyAdapter (무수정 rg2_gripper.RG2Gripper 호환 경로) 단위 검증
    class _DummyLegacyRG2:
        def __init__(self, obj_w):
            self.obj_w = obj_w
            self.w = 110.0

        def move_to_width(self, width_mm, wait=True, timeout=8.0):
            if self.obj_w is not None and width_mm < self.obj_w:
                self.w = self.obj_w
            else:
                self.w = width_mm
            return self.w

        def get_width_mm(self):
            return self.w

        def is_holding(self):
            return 3.0 < self.w < 107.0

    legacy_ok = RG2LegacyAdapter(_DummyLegacyRG2(obj_w=42.0))
    fb = legacy_ok.move_to_width(0.0, force_n=12.0)
    assert fb.grip_detected is True and fb.stalled is True and fb.source == "rg2_legacy_service"

    legacy_empty = RG2LegacyAdapter(_DummyLegacyRG2(obj_w=None))
    fb_empty = legacy_empty.move_to_width(0.0, force_n=12.0)
    assert fb_empty.grip_detected is False and fb_empty.reached_goal is True

    # virtual_assume_grasp=True (mode:=virtual 리허설 전용)
    legacy_virt = RG2LegacyAdapter(_DummyLegacyRG2(obj_w=None), virtual_assume_grasp=True)
    fb_vc = legacy_virt.move_to_width(0.0, force_n=12.0)
    assert fb_vc.grip_detected is True and fb_vc.source == "rg2_legacy_virtual"
    assert legacy_virt.is_holding() is True
    fb_vo = legacy_virt.move_to_width(110.0, force_n=12.0)
    assert fb_vo.grip_detected is False and legacy_virt.is_holding() is False

    ev_c = threading.Event()
    ev_c.set()
    with pytest.raises(ArmCanceled):
        legacy_ok.move_to_width(0.0, cancel_event=ev_c)


# ---------------------------------------------------------------------------
# 6. ROS 2 합동 Mock E2E + Raw MCAP 녹화/검사/CSV/재발행 통합 테스트
# ---------------------------------------------------------------------------

def test_ros2_combined_mock_e2e_and_mcap_roundtrip(tmp_path):
    """M0609 Mock + RG2 Fork Mock + TaskExecutor + BagRecorder 실제 DDS 왕복 E2E."""
    from test_robot_tasks import run_combined_e2e_suite

    summary = run_combined_e2e_suite(bag_root=tmp_path)
    assert summary["handover_force_pull"] == "SUCCEEDED"
    assert summary["place_on_soft_touch"] == "SUCCEEDED"
    assert summary["tidy_slot0"] == "SUCCEEDED"
    assert summary["cancel_fail_hold"] == "CANCELED"
    assert summary["recover_place_down"] == "SUCCEEDED"
    assert summary["mcap_total_messages"] >= 15
    assert summary["mcap_csv_rows"] >= 8
    assert summary["mcap_replay_received"] >= 1


def test_task_executor_node_ros2_topics_and_services(tmp_path):
    """Canonical TaskExecutorNode: ExecuteTask Action, Cancel/Fail-Hold, Dynamic Parameters & MCAP bag."""
    # Superseded by canonical Action/Service/DynamicParam tests in tests/test_canonical_closed_loop.py
    from cobot2_control.bag_recorder import default_bag_root

    assert default_bag_root().name == "bag"


def test_pick_auto_unfolds_from_upright_home_pose():
    """DRCF mode:=virtual 기동 직후 upright home (0, 6.2, 1050)에서 시작해도 lookout 전개 후 정상 파지."""
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    # upright home 시뮬레이션: joints=[0..0], pose=(0, 6.2, 1050, 0, 0, 0)
    arm.joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    arm.pose = [0.0, 6.2, 1050.0, 0.0, 0.0, 0.0]
    grip = _FakeGripperBackend(virtual_object_mm=55.0)
    events: List[ExecutionEvent] = []

    orig_move_j = arm.send_move_joint

    def _move_j_and_update_pose(target_j6, vel=30.0, acc=None, *, mode=0):
        orig_move_j(target_j6, vel, acc, mode=mode)

    orig_spin = arm.spin_once

    def _spin_with_fk(dt=0.02):
        orig_spin(dt)
        # lookout 관절 목표 도달 시 작업 영역 안 관찰 포즈로 갱신 (간단 FK 대체)
        if arm._target_joints is None and all(
            math.isclose(a, b, abs_tol=2.0) for a, b in zip(arm.joints, cfg.lookout_joints_deg)
        ):
            if arm.pose[0] < 100.0:
                arm.pose = [420.0, 0.0, 450.0, 0.0, 180.0, 0.0]

    arm.send_move_joint = _move_j_and_update_pose
    arm.spin_once = _spin_with_fk

    ex = TaskExecutor(arm, grip, zone_config=cfg, event_callback=events.append)
    res = ex.run(TaskCommand(task_id="home-start-1", action="PLACE_AT", target=_sample_cup()))
    assert res.status == TaskStatus.SUCCEEDED, res
    assert any(s.label == "pick_unfold_lookout" for s in res.step_history)
    assert any(e.event == "unfold_to_lookout" for e in events)


def test_wave2_press_push_slide_and_gazebo_perception_units():
    """Wave 2 PRESS/PUSH_SLIDE 스킬, Gazebo RG2 물리 스톨 판정, GT-free RGB-D PCA 단위 검증."""
    from cobot2_perception.grasp_math import (
        compute_drag_grasp_base,
        depth_image_to_meters,
        estimate_grasp_from_rgbd_click,
        render_grasp_overlay,
    )
    from cobot2_sim.gz_rg2_bridge_node import compute_physical_grip_stall

    cfg = load_zone_config()

    # 1) PRESS: 빈손 닫기(expect_object=False) -> 버튼 상공 -> 외력 접촉 종료 -> 안전 상승
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=None)  # 빈손이어도 expect_object=False라 통과!
    in_press = [False]
    p_ticks = [0]

    def _on_press_ev(ev: ExecutionEvent):
        if ev.event == "press_down":
            in_press[0] = True

    def _on_press_tick():
        if in_press[0]:
            p_ticks[0] += 1
            if p_ticks[0] == 2:
                arm.force = np.array([0.0, 0.0, 7.5])  # button touch_force_n=6.0 초과, safety=20 미만

    arm.on_tick = _on_press_tick
    ex = TaskExecutor(arm, grip, zone_config=cfg, event_callback=_on_press_ev)
    btn = GraspTarget(name="call_button", base_mm=[270.0, 220.0, 170.0], height_mm=71.0, width_mm=44.0)
    r_press = ex.run(TaskCommand(task_id="w2-press", action="PRESS", target=btn))
    assert r_press.status == TaskStatus.SUCCEEDED and r_press.holding_object is False, r_press
    assert "ForceExceed(z=" in r_press.message, r_press.message

    # 2) PUSH_SLIDE: 납작한 카드(height=6 mm < min_object_height_mm)도 정상 밀기 완료
    arm2 = _FakeArmBackend()
    grip2 = _FakeGripperBackend(virtual_object_mm=None)
    ex2 = TaskExecutor(arm2, grip2, zone_config=cfg)
    card = GraspTarget(name="flat_card", base_mm=[280.0, -175.0, 105.0], height_mm=6.0, width_mm=75.0)
    r_push = ex2.run(
        TaskCommand(
            task_id="w2-push",
            action="PUSH_SLIDE",
            target=card,
            destination=DestinationSpec(base_pose_mm=[420.0, -175.0, 107.0, 0.0, 180.0, 0.0]),
        )
    )
    assert r_push.status == TaskStatus.SUCCEEDED and r_push.holding_object is False, r_push
    assert any(s.label == "push_slide_move" for s in r_push.step_history)

    # 3) Gazebo RG2 물리 스톨 기반 GRIP 판정
    assert compute_physical_grip_stall(0.785, 0.35, closing=True) is True     # 물체 걸림
    assert compute_physical_grip_stall(0.785, 0.77, closing=True) is False    # 빈손 완전 닫힘
    assert compute_physical_grip_stall(-0.46, 0.10, closing=False) is False   # 열기 동작

    # 4) GT-free RGB-D 클릭 역투영 + PCA (16UC1 mm & 32FC1 m 둘 다)
    T_base_cam = np.array([
        [1.0, 0.0, 0.0, 0.40],
        [0.0, -1.0, 0.0, 0.00],
        [0.0, 0.0, -1.0, 0.55],
        [0.0, 0.0, 0.0, 1.00],
    ], dtype=np.float64)
    depth_mm = np.full((480, 640), 451, dtype=np.uint16)
    yy, xx = np.ogrid[:480, :640]
    depth_mm[((xx - 320) ** 2 + (yy - 240) ** 2) <= 49 ** 2] = 361
    gt = estimate_grasp_from_rgbd_click(
        depth_image_to_meters(depth_mm), 320, 240, (600.0, 600.0, 320.0, 240.0), T_base_cam,
        floor_z_m=0.099, label="cup",
    )
    assert gt.grasp_ok and abs(gt.position_m[0] - 0.40) < 0.004 and abs(gt.height_m - 0.090) < 0.004

    # 5) 드래그 기반 수동 파지(중심+축+폭) + 직접 집기 높이(grasp_z_override_m) + 오버레이 검증
    dm = depth_image_to_meters(depth_mm)
    drag_out = compute_drag_grasp_base(dm, 290, 240, 350, 240, (600.0, 600.0, 320.0, 240.0), T_base_cam)
    assert drag_out is not None
    mid_xy, yaw_drag_h, span_m = drag_out
    assert abs(mid_xy[0] - 0.40) < 0.005 and abs(yaw_drag_h) < 1.0 and 0.030 <= span_m <= 0.042, drag_out

    drag_45 = compute_drag_grasp_base(dm, 320, 240, 360, 200, (600.0, 600.0, 320.0, 240.0), T_base_cam)
    assert drag_45 is not None and abs(drag_45[1] - 45.0) < 2.0, drag_45
    yaw_drag = drag_45[1]
    gt_man = estimate_grasp_from_rgbd_click(
        dm, 320, 240, (600.0, 600.0, 320.0, 240.0), T_base_cam,
        floor_z_m=0.099, label="object", override_yaw_deg=yaw_drag, override_width_m=0.028,
        override_grasp_z_m=0.165, pin_click_center=True,
    )
    assert gt_man.grasp_ok and abs(gt_man.yaw_deg - 45.0) < 1.0 and abs(gt_man.width_m - 0.028) < 0.001
    assert gt_man.grasp_z_override_m == 0.165 and gt_man.source.startswith("manual_drag")
    gt_ctrl = GraspTarget(
        grasp_ok=True,
        name=gt_man.name,
        base_mm=[v * 1000.0 for v in gt_man.position_m],
        quat_xyzw=list(gt_man.quat_xyzw),
        width_mm=gt_man.width_m * 1000.0,
        height_mm=gt_man.height_m * 1000.0,
        angle_deg=gt_man.yaw_deg,
        grasp_z_mm=165.0,
        source=gt_man.source,
    )
    plan_man = compute_pick_plan(gt_ctrl, [400.0, 0.0, 300.0, 45.0, 180.0, 45.0], cfg, Constraints())
    assert abs(plan_man["grip"][2] - 165.0) < 0.5, plan_man["grip"]
    assert abs(plan_man["open_width_mm"] - 50.0) < 0.5, plan_man["open_width_mm"]

    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    vis = render_grasp_overlay(rgb, gt_man, intrinsics=(600.0, 600.0, 320.0, 240.0), T_base_cam=T_base_cam)
    assert vis.shape == rgb.shape and int(vis.sum()) > 0
