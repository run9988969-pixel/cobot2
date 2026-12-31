"""집어 들고 있기(`PICK_HOLD`)와 들고 있는 것 내려놓기(`PLACE_HELD`), 내려놓을 점 고르기의 검증. 실제 로봇에는 닿지 않는다."""

from __future__ import annotations

import numpy as np
import pytest

from cobot2_control.robot_tasks import (
    Constraints,
    DestinationSpec,
    GraspTarget,
    TaskCommand,
    TaskExecutor,
    ZoneConfig,
    _FakeArmBackend,
    _FakeGripperBackend,
)

FLOOR, TIP = 29.5, 8.0


@pytest.fixture
def ex():
    """물체를 집어 들고 있는 실행기. ex.reached는 팔이 지나간 목표들"""
    arm = _FakeArmBackend()
    ex = TaskExecutor(arm, _FakeGripperBackend(45.0), zone_config=ZoneConfig(
        floor_z_mm=FLOOR, min_object_height_mm=15.0, zones={"place_default": [420.0, 200.0, 95.0, 0.0, 180.0, 0.0]}))
    ex.reached, send = [], arm.send_move_line
    arm.send_move_line = lambda target, *a, **k: (ex.reached.append(list(target)), send(target, *a, **k))[1]
    target = GraspTarget(name="cup", base_mm=[350.0, -20.0, 64.5], width_mm=45.0, height_mm=60.0, angle_deg=30.0)
    ex.target = target
    res = run(ex, "PICK_HOLD", target=target)
    assert res.status.value == "SUCCEEDED" and res.holding_object and ex.gripper.holding, res
    assert res.phase.value == "LIFT" and ex.held.width_mm == 45.0
    ex.reached.clear()
    return ex


def run(ex, action, target=None, **dest):
    return ex.run(TaskCommand(task_id="t", action=action, target=target, destination=DestinationSpec(**dest), constraints=Constraints()))


def test_put_down_at_a_point_keeps_the_grasp(ex):
    grip, high = list(ex.held.grip_pose_mm), ex.arm.pose[2]
    res = run(ex, "PLACE_HELD", base_pose_mm=[450.0, 120.0, 3.0, 0.0, 180.0, 0.0])
    assert res.status.value == "SUCCEEDED" and not res.holding_object and not ex.gripper.holding and ex.held is None, res
    over, above, place = ex.reached[:3]
    assert over[:3] == [450.0, 120.0, high] and above[:2] == place[:2] == [450.0, 120.0]       # 먼저 옆으로, 그다음 아래로
    assert place[2] == pytest.approx(grip[2]) and place[3:] == pytest.approx(grip[3:])        # 집을 때와 같은 높이와 방향


def test_put_down_where_it_was_and_at_the_zone(ex):
    grip = list(ex.held.grip_pose_mm)
    assert run(ex, "PLACE_HELD", zone="origin").status.value == "SUCCEEDED"
    assert min(ex.reached, key=lambda p: p[2]) == pytest.approx(grip)
    assert run(ex, "PICK_HOLD", target=ex.target).holding_object
    ex.reached.clear()
    assert run(ex, "PLACE_HELD", zone="place_default").status.value == "SUCCEEDED"
    assert min(ex.reached, key=lambda p: p[2])[:3] == [420.0, 200.0, 95.0]


@pytest.mark.parametrize("dest", [dict(base_pose_mm=[450.0, 120.0, 140.0, 0, 180, 0]), dict(base_pose_mm=[3000.0, 0.0, 3.0, 0, 180, 0]), dict(base_pose_mm=[600.0, 500.0, 3.0, 0, 180, 0]),
                                  dict(zone="nowhere"), {}])
def test_bad_places_are_refused_before_moving(ex, dest):
    ex.arm.reachable_radius_mm = 700.0
    res = run(ex, "PLACE_HELD", **dest)
    assert res.error_code == "PLACE_REJECTED" and res.holding_object and ex.gripper.holding and not ex.reached, res
    assert run(ex, "PLACE_HELD", base_pose_mm=[450.0, 120.0, 3.0, 0, 180, 0]).status.value == "SUCCEEDED"      # 다른 곳을 고르면 된다


def test_nothing_else_starts_while_holding(ex):
    for action in ("PICK_HOLD", "HANDOVER", "PLACE_AT", "PRESS"):
        res = run(ex, action, target=ex.target)
        assert res.error_code == "HOLDING_OBJECT" and res.holding_object and ex.gripper.holding and not ex.reached
    res = run(ex, "RETURN_LOOKOUT")
    assert res.status.value == "SUCCEEDED" and res.holding_object and ex.gripper.holding


def test_lost_or_taken_objects(ex):
    ex.gripper.width_mm = 2.0                                          # 미끄러져 손가락이 더 닫혔다
    res = run(ex, "PLACE_HELD", zone="origin")
    assert res.error_code == "OBJECT_LOST" and not ex.reached
    ex.gripper.width_mm = 100.0                                        # 사람이 그리퍼를 열어 뺐다
    assert run(ex, "PLACE_HELD", zone="origin").error_code == "NOT_HOLDING" and not ex.holding_object


def test_stop_while_carrying_keeps_holding(ex):
    import threading
    stop, send = threading.Event(), ex.arm.send_move_line
    ex.arm.send_move_line = lambda *a, **k: (stop.set(), send(*a, **k))[1]
    res = ex.run(TaskCommand(task_id="t", action="PLACE_HELD", destination=DestinationSpec(zone="origin"), constraints=Constraints()), cancel_event=stop)
    assert res.status.value == "CANCELED" and res.holding_object and ex.gripper.holding


# ----------------------------------------------------------- 내려놓을 점 ---
BOX = (0.0, 700.0, -300.0, 400.0)
LOOKOUT = [0.0, -5.0, 80.0, 0.0, 105.0, 0.0]


def place(spot, boxes=(), box=BOX, eye=(500.0, -700.0, 650.0)):
    """그 점을 본 사람에게 묻는 질문. boxes: [(x, y, 반지름, 높이)]"""
    from cobot2_gaze.place_question import PlaceQuestion
    from cobot2_gaze.wrist_photo import WristPhoto
    from test_gaze_robot import H, K, seen_from, W
    depth, T = seen_from(LOOKOUT)
    v, u = np.mgrid[0:H, 0:W]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], -1) @ T[:3, :3].T
    for x, y, r, high in boxes:
        far = (high - T[2, 3]) / ray[..., 2]
        at = T[:3, 3] + ray * far[..., None]
        depth = np.where((far > 0) & (np.hypot(at[..., 0] - x, at[..., 1] - y) < r), far, depth)
    way = np.array([*spot, 0.0]) - eye
    return PlaceQuestion(WristPhoto(np.full((H, W, 3), 180, np.uint8), depth, K, T), np.array(eye), way / np.linalg.norm(way), {}, 0.0, 0.0, box)


def test_point_on_the_free_table():
    q = place((300.0, 80.0))
    assert q.state()["stage"] == "point" and q.state()["count"] == 1 and not q.problem
    assert np.allclose(q.found[0]["point"], [300.0, 80.0, 0.0], atol=2)
    q.hear("DIRECTION", 1.0, side="left")
    q.move("up")
    assert np.allclose(q.found[0]["point"], [270.0, 110.0, 0.0], atol=2)
    a, b = (q.view.seen(*q.photo.pixel(p)) for p in ([300.0, 80.0, 0.0], q.found[0]["point"]))
    assert b[0] < a[0] - 5 and b[1] < a[1] - 5                         # 화면에서도 왼쪽 위로
    from cobot2_gaze.question import HEAD
    q.click(a[0], a[1] + HEAD)
    assert np.allclose(q.found[0]["point"], [300.0, 80.0, 0.0], atol=3)
    q.key(32, 0.2)                                                     # 질문을 연 키가 답이 되지 않게
    assert not q.over
    q.hear("YES", 2.0)
    assert q.over and q.answer["kind"] == "place" and q.draw().shape[1] == q.view.img.shape[1]


@pytest.mark.parametrize("spot, more, why", [
    ((900.0, 80.0), {}, "out_of_view"), ((300.0, 600.0), {}, "out_of_view"), ((300.0, 80.0), dict(box=(400.0, 700.0, -300.0, 400.0)), "out_of_view"),
    ((300.0, 80.0), dict(boxes=[(340.0, 90.0, 30.0, 60.0)]), "not_free"), ((300.0, 80.0), dict(boxes=[(300.0, 80.0, 70.0, 220.0)]), "hidden"),
    ((300.0, 80.0), dict(boxes=[(300.0, 160.0, 40.0, -300.0)]), "edge")])
def test_points_that_cannot_be_used(spot, more, why):
    q = place(spot, **more)
    q.hear("YES", 2.0)
    q.key(32, 3.0)
    assert q.problem == why and q.state()["count"] == 0 and q.note and not q.over
    q.draw()
    q.hear("CANCEL", 3.0)
    assert q.over and q.answer is None


# ---------------------------------------------------------- 오케스트레이터 ---
def test_orchestrator_rules_while_holding():
    from cobot2_orchestrator.orchestrator_fsm import OrchestratorFSM, OrchestratorPhase, UtteranceAccumulator
    from cobot2_orchestrator.scene_cache import SceneCache
    from cobot2_orchestrator.voice_parser import parse_utterance
    fsm, cache, ids = OrchestratorFSM(), SceneCache(), iter(range(1, 99))

    def say(text, holding=True, now=10.0):
        acc, uid = UtteranceAccumulator(), next(ids)
        bundle = [acc.push(e) for e in parse_utterance(text, utterance_id=uid)][-1]
        return fsm.plan_from_utterance(bundle, cache, executor_busy=False, holding_object=holding, now_s=now)

    def end(status="SUCCEEDED", error="", holding=False):
        return fsm.handle_task_outcome(status=status, error_code=error, holding_object=holding, message="", now_s=11.0).next_state

    idle = OrchestratorPhase.WATCHING_IDLE
    assert say("원래 자리에 내려놔", holding=False)[1] == "NOT_HOLDING" and fsm.state == idle
    fsm.last_action = "PICK_HOLD"
    assert end(holding=True) == idle and fsm.held_on_purpose
    for text, why in (("이거 눌러줘", "HOLDING_OBJECT"), ("내려놔", "NO_DESTINATION"), ("본 곳에 내려놔", "NO_FRESH_PLACE")):
        assert say(text)[1] == why and fsm.state == idle               # 거절해도 다음 말을 받을 수 있다
    cache.update_place((0.4, 0.1, 0.0), rx_time_s=5.0)
    assert say("본 곳에 내려놔", now=60.0)[1] == "NO_FRESH_PLACE"       # 오래된 확인
    cache.update_place((0.4, 0.1, 0.0), rx_time_s=9.0)
    plan, _ = say("저기에 내려놔")
    assert plan.action == "PLACE_HELD" and plan.destination_point_m == (0.4, 0.1, 0.0) and plan.target is None and plan.follow_up_lookout
    assert end("FAILED", "PLACE_REJECTED", True) == idle and say("본 곳에 내려놔")[1] == "NO_FRESH_PLACE"       # 확인은 한 번만 쓴다
    plan, _ = say("원래 자리에 내려놔")
    assert plan.destination_zone == "origin" and plan.destination_point_m is None
    assert end("FAILED", "OBJECT_LOST", True) == OrchestratorPhase.NEED_OPERATOR
    fsm.reset_to_idle(now_s=12.0)
    assert say("정해진 자리에 내려놔")[0].destination_zone == "place_default"
    assert end() == idle and not fsm.held_on_purpose
    fsm.last_action = "HANDOVER"                                       # 이상이 생겨 들고 있는 것은 사람이 확인한다
    assert end("FAILED", "FORCE_EXCEEDED", True) == OrchestratorPhase.NEED_OPERATOR
    fsm.reset_to_idle(now_s=13.0)
    assert say("원래 자리에 내려놔")[1] == "HOLDING_OBJECT" and fsm.state == OrchestratorPhase.NEED_OPERATOR
