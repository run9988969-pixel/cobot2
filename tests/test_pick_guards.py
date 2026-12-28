"""재실행·재관측 오류로 공중에서 물체를 놓거나 좁게 벌려 누르던 실기 문제의 회귀 테스트."""
from dataclasses import replace

import pytest

from cobot2_control.robot_tasks import (
    Constraints,
    DestinationSpec,
    GraspTarget,
    RefineResult,
    TaskCommand,
    TaskExecutor,
    ZoneConfig,
    _FakeArmBackend,
    _FakeGripperBackend,
)


class ObjectGripper(_FakeGripperBackend):
    """손가락 사이의 폭 `obj_mm` 물체 때문에 그보다 좁게 닫히지 않는 그리퍼."""

    def __init__(self, width, obj_mm):
        super().__init__(None)
        self.width_mm = width
        self.obj_mm, self.sent = obj_mm, []

    def move_to_width(self, width_mm, force_n=15.0, **kw):
        self.sent.append(width_mm)
        fb = super().move_to_width(max(width_mm, self.obj_mm), force_n, **kw)
        return replace(fb, width_mm=max(width_mm, self.obj_mm), grip_detected=width_mm < self.obj_mm)


def _target(**kw):
    base = dict(name="object", base_mm=[346.5, -2.9, 68.5], width_mm=69.8, height_mm=64.9, angle_deg=0.0)
    return GraspTarget(**{**base, **kw})


def _run(gripper, refined):
    events = []
    ex = TaskExecutor(
        _FakeArmBackend(),
        gripper,
        zone_config=ZoneConfig(floor_z_mm=29.5, min_object_height_mm=15.0),
        event_callback=lambda e: events.append((e.event, dict(e.detail))),
        grasp_refiner=lambda t, c: RefineResult(
            success=True, refined_target=refined, recommended_open_width_mm=refined.width_mm + 22.0
        ),
    )
    res = ex.run(
        TaskCommand(
            task_id="t1",
            action="PLACE_AT",
            target=_target(),
            destination=DestinationSpec(base_pose_mm=[446.0, 158.0, 2.4, 0.0, 180.0, 0.0]),
            constraints=Constraints(enable_closed_loop_refine=True),
        )
    )
    return res, events


def test_occupied_gripper_is_rejected_and_reopened():
    grip = ObjectGripper(67.1, 64.2)
    res, events = _run(grip, _target())
    assert res.error_code == "GRIPPER_OCCUPIED"
    assert grip.sent == [20.0, 67.1]
    assert "move_to_pre_grasp" not in [e for e, _ in events]


def test_held_object_is_not_dropped():
    grip = ObjectGripper(64.2, 64.2)
    res, _ = _run(grip, _target())
    assert res.error_code == "GRIPPER_OCCUPIED"
    assert grip.sent == [20.0]


def test_implausible_refined_height_stops_before_descent():
    res, events = _run(_FakeGripperBackend(64.0), _target(height_mm=195.5, width_mm=25.9))
    assert res.error_code == "REFINE_IMPLAUSIBLE"
    assert "descend_to_grasp" not in [e for e, _ in events]


@pytest.mark.parametrize("corridor,expected", [(0.0, 91.8), (90.0, 67.1)])
def test_open_width_covers_first_measurement(corridor, expected):
    res, events = _run(
        _FakeGripperBackend(64.0), _target(width_mm=45.1, height_mm=65.6, clearance_width_mm=corridor)
    )
    assert not res.error_code, res.message
    assert dict(events)["pre_open_gripper"]["open_width_mm"] == pytest.approx(expected, abs=0.2)


@pytest.mark.parametrize("fails,ok", [(1, True), (9, False)])
def test_lost_target_is_measured_again_before_giving_up(fails, ok):
    calls = []

    def measure(t, c):
        calls.append(t)
        if len(calls) <= fails:
            return RefineResult(success=False, error_code="TARGET_LOST", message="lost")
        return RefineResult(success=True, refined_target=_target())

    res = TaskExecutor(
        _FakeArmBackend(),
        _FakeGripperBackend(64.0),
        zone_config=ZoneConfig(floor_z_mm=29.5, min_object_height_mm=15.0),
        grasp_refiner=measure,
    ).run(
        TaskCommand(
            task_id="t2",
            action="PLACE_AT",
            target=_target(),
            destination=DestinationSpec(base_pose_mm=[446.0, 158.0, 2.4, 0.0, 180.0, 0.0]),
            constraints=Constraints(enable_closed_loop_refine=True),
        )
    )
    assert res.error_code == ("" if ok else "TARGET_LOST")
    assert len(calls) == (2 if ok else 3)
