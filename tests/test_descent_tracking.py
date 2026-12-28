"""하강 중 연속 추적(`DescentTracker`) 단위·모의 실행 테스트 (ROS 불필요)."""

from __future__ import annotations

from dataclasses import replace
import threading
import time

import numpy as np
import pytest

from cobot2_control.robot_tasks import (
    Constraints,
    GraspTarget,
    RefineResult,
    TaskCommand,
    TaskExecutor,
    TaskStatus,
    _FakeArmBackend,
    _FakeGripperBackend,
    load_zone_config,
    resolve_constraints,
)
from cobot2_perception.grasp_math import render_grasp_overlay


class _RecordingArm(_FakeArmBackend):
    def __init__(self) -> None:
        super().__init__()
        self.lines = []
        self.path = []

    def send_move_line(self, target, vel, acc=None, **kw) -> None:
        self.lines.append((list(target), bool(kw.get("override", False)), list(self.pose)))
        super().send_move_line(target, vel, acc, **kw)
        # 측정 스레드는 실제 시간으로 돌므로 하강은 약 45 mm/s(실제 시간)로, 나머지 이동은 빠르게 진행
        self._slow = float(vel) <= 15.0
        self._speed = 4.5 if self._slow else self._speed * 10.0

    def spin_once(self, timeout_sec: float = 0.02) -> None:
        super().spin_once(timeout_sec)
        if getattr(self, "_slow", False) and self._target_pose is not None:
            time.sleep(0.01)
        self.path.append(list(self.pose))


def _run(measure, *, tracking=True, on_event=None, cancel=None, **constraint_kw):
    zone = load_zone_config()
    arm = _RecordingArm()
    events = []

    def _cb(ev):
        events.append(ev)
        if on_event is not None:
            on_event(ev, arm)

    ex = TaskExecutor(arm, _FakeGripperBackend(50.0), zone_config=zone, event_callback=_cb, grasp_refiner=measure)
    target = GraspTarget(name="box", base_mm=[400.0, 0.0, 189.0], height_mm=90.0, width_mm=50.0, angle_deg=0.0)
    c = resolve_constraints(
        zone_config=zone,
        overrides={"enable_descent_tracking": tracking, "descend_speed_mm_s": 15.0, "track_lost_timeout_s": 0.5, **constraint_kw},
    )
    res = ex.run(TaskCommand(task_id="t", action="PLACE_AT", target=target, constraints=c), cancel_event=cancel)
    return res, arm, events, zone


def _measure_with_offset(offset_fn):
    calls = {"n": 0}

    def _m(initial, constraints):
        if constraints.refine_max_drift_mm > 30.0:  # 하강 전 1회 재관측
            return RefineResult(success=True, refined_target=replace(initial))
        calls["n"] += 1
        off = offset_fn(calls["n"])
        if isinstance(off, str):
            return RefineResult(success=False, error_code=off, message=off)
        b = initial.base_mm
        return RefineResult(success=True, refined_target=replace(initial, base_mm=[b[0] + off[0], b[1] + off[1], b[2]]))

    return _m


def _names(events):
    return [e.event for e in events]


def test_tracking_corrects_xy_then_descends_vertically():
    rng = np.random.default_rng(0)
    res, arm, events, zone = _run(_measure_with_offset(lambda n: np.array([9.0, -6.0]) + rng.normal(0, 0.5, 2)))
    assert res.status == TaskStatus.SUCCEEDED, res
    assert "descent_track_update" in _names(events) and "descent_track_locked" in _names(events)
    descend = [s for s in res.step_history if s.label == "pick_descend"][0]
    assert descend.final_pose[0] == pytest.approx(409.0, abs=2.0)
    assert descend.final_pose[1] == pytest.approx(-6.0, abs=2.0)

    # 고정 높이 아래에서는 옆으로 움직이지 않아야 함 (손가락이 물체를 밀지 않도록)
    top_z = zone.floor_z_mm + 90.0
    grip_z = descend.final_pose[2]
    i_end = max(i for i, p in enumerate(arm.path) if abs(p[2] - grip_z) < 0.5 and abs(p[0] - descend.final_pose[0]) < 0.1)
    i_start = max(i for i in range(i_end) if arm.path[i][2] > top_z + 30.0 and arm.path[i][2] < top_z + 40.0 and i < i_end) if any(
        top_z + 30.0 < p[2] < top_z + 40.0 for p in arm.path[:i_end]) else 0
    low = [p for p in arm.path[i_start:i_end] if p[2] < top_z + 30.0]
    assert low and np.ptp([p[0] for p in low]) < 2.0 and np.ptp([p[1] for p in low]) < 2.0

    # 추적 중 보낸 모든 목표는 물체 위(고정 높이)에서 끝나고, 최종 하강만 파지 높이로 감
    overrides = [t for t, ov, _ in arm.lines if ov]
    assert all(t[2] >= top_z + 39.0 for t in overrides[:-1])
    # 들어올리기도 보정된 XY에서 수직
    lift = [s for s in res.step_history if s.label == "pick_lift"][0]
    assert lift.final_pose[0] == pytest.approx(descend.final_pose[0], abs=0.5)


def test_tracking_off_keeps_original_single_move():
    res, arm, events, _ = _run(_measure_with_offset(lambda n: (9.0, 0.0)), tracking=False)
    assert res.status == TaskStatus.SUCCEEDED
    assert not any(ov for _, ov, _ in arm.lines)
    assert not any(n.startswith("descent_track") for n in _names(events))
    assert Constraints().enable_descent_tracking is False


@pytest.mark.parametrize(
    "offset, code",
    [("TARGET_LOST", "TRACK_LOST"), ((35.0, 0.0), "TRACK_DRIFT_EXCEEDED"), ("DRIFT_EXCEEDED", "TRACK_DRIFT_EXCEEDED")],
)
def test_tracking_failure_stops_above_object(offset, code):
    res, arm, _, zone = _run(_measure_with_offset(lambda n: offset))
    assert res.status == TaskStatus.FAILED and res.error_code == code, res
    assert arm.stop_calls >= 1
    assert arm.pose[2] >= zone.floor_z_mm + 90.0 + 39.0


def test_loss_midway_stops_and_single_outliers_are_ignored():
    res, arm, _, zone = _run(_measure_with_offset(lambda n: (3.0, 0.0) if n < 5 else "TARGET_LOST"))
    assert res.error_code == "TRACK_LOST" and arm.pose[2] >= zone.floor_z_mm + 90.0 + 39.0

    res, arm, _, _ = _run(_measure_with_offset(lambda n: (18.0, 0.0) if n % 6 == 0 else (4.0, 0.0)))
    assert res.status == TaskStatus.SUCCEEDED, res
    assert max(p[0] for p in arm.path if p[2] < 260.0 and abs(p[1]) < 5.0) < 408.0


def test_cancel_during_tracking_stops():
    cancel = threading.Event()

    def _on(ev, arm):
        if ev.event == "descent_track_update":
            cancel.set()

    res, arm, _, zone = _run(_measure_with_offset(lambda n: (8.0, 0.0)), on_event=_on, cancel=cancel)
    assert res.status == TaskStatus.CANCELED and arm.stop_calls >= 1
    assert arm.pose[2] >= zone.floor_z_mm + 90.0 + 39.0


def test_measurement_hang_is_treated_as_lost():
    gate = threading.Event()
    base = _measure_with_offset(lambda n: (0.0, 0.0))

    def _m(initial, constraints):
        if constraints.refine_max_drift_mm <= 30.0:
            gate.wait(10.0)
        return base(initial, constraints)

    res, arm, _, _ = _run(_m)
    gate.set()
    assert res.error_code == "TRACK_LOST" and arm.stop_calls >= 1


def test_copy_with_preserves_all_fields():
    c = Constraints(transit_gripper_width_mm=33.0, refine_max_drift_mm=12.0, enable_descent_tracking=True)
    d = c.copy_with(keep_level=True)
    assert (d.transit_gripper_width_mm, d.refine_max_drift_mm, d.enable_descent_tracking) == (33.0, 12.0, True)


def test_overlay_draws_fingertips_and_frozen_banner():
    T = np.array([[1, 0, 0, 0.4], [0, -1, 0, 0], [0, 0, -1, 0.5], [0, 0, 0, 1.0]])
    kw = dict(intrinsics=(600.0, 600.0, 320.0, 240.0), T_base_cam=T)
    rgb = np.zeros((480, 640, 3), np.uint8)
    tips = (np.array([0.37, 0.0, 0.2]), np.array([0.43, 0.0, 0.2]))
    assert not render_grasp_overlay(rgb, None, **kw).any()
    assert render_grasp_overlay(rgb, None, fingertips_base=tips, **kw)[230:250, 250:390].any()
    assert render_grasp_overlay(rgb, None, image_age_s=2.0, **kw)[0, 0].tolist() == [230, 30, 30]


class _SlowOverrideArm(_RecordingArm):
    """새 목표 접수에 0.6초 걸리는 제어기 (두산 가상 제어기 실측 약 0.56초)."""

    def send_move_line(self, target, vel, acc=None, **kw) -> None:
        if kw.get("override"):
            time.sleep(0.6)
        super().send_move_line(target, vel, acc, **kw)


def test_force_guard_keeps_running_while_override_is_being_accepted():
    zone = load_zone_config()
    arm = _SlowOverrideArm()
    t = {}

    def _cb(ev):
        if ev.event == "descent_track_update" and "sent" not in t:
            t["sent"] = time.monotonic()
            arm.force = np.array([0.0, 0.0, 60.0])

    orig_stop = arm.stop

    def _stop(*a, **k):
        t.setdefault("stop", time.monotonic())
        return orig_stop(*a, **k)

    arm.stop = _stop
    ex = TaskExecutor(
        arm, _FakeGripperBackend(50.0), zone_config=zone, event_callback=_cb,
        grasp_refiner=_measure_with_offset(lambda n: (8.0, 0.0)),
    )
    target = GraspTarget(name="box", base_mm=[400.0, 0.0, 189.0], height_mm=90.0, width_mm=50.0, angle_deg=0.0)
    c = resolve_constraints(zone_config=zone, overrides={"enable_descent_tracking": True, "descend_speed_mm_s": 15.0})
    res = ex.run(TaskCommand(task_id="t", action="PLACE_AT", target=target, constraints=c))
    assert res.error_code == "FORCE_EXCEEDED", res
    assert t["stop"] - t["sent"] < 0.3
    assert arm.stop_calls >= 2 and arm._target_pose is None  # 늦게 접수된 목표로 다시 움직이지 않음
