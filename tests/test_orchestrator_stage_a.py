"""Stage A orchestrator unit, boundary-contract, architecture-hygiene, and live ROS 2 E2E tests."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import threading
import time

import pytest

from cobot2_orchestrator.boundary_adapters import (
    parse_gaze_confirmed_json,
    parse_gaze_confirmed_pixel_json,
    parse_legacy_voice_keyword_json,
    parse_table_objects_json,
)
from cobot2_orchestrator.orchestrator_fsm import (
    OrchestratorFSM,
    OrchestratorPhase,
    UtteranceAccumulator,
)
from cobot2_orchestrator.scene_cache import SceneCache
from cobot2_orchestrator.voice_parser import (
    KIND_COMMAND,
    KIND_CONTROL,
    KIND_END,
    KIND_KEYWORD,
    KIND_OBJECT,
    parse_utterance,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ORCH_PKG_DIR = REPO_ROOT / "src" / "cobot2_orchestrator" / "cobot2_orchestrator"


# ---------------------------------------------------------------------------
# 1) Architecture & Layer-Isolation Static Guards
# ---------------------------------------------------------------------------

def _imported_roots(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_architecture_layer_separation_and_zero_shortcuts():
    """Verify pure Python modules have no rclpy, Core node has no json, and zero non-canonical IPC."""
    pure_modules = ("voice_parser.py", "boundary_adapters.py", "scene_cache.py", "orchestrator_fsm.py")
    for name in pure_modules:
        imports = _imported_roots(ORCH_PKG_DIR / name)
        assert "rclpy" not in imports, f"Pure module {name} must not import rclpy"
        if name != "boundary_adapters.py":
            assert "json" not in imports, f"Module {name} must not parse json directly"

    core_imports = _imported_roots(ORCH_PKG_DIR / "task_orchestrator_node.py")
    assert "json" not in core_imports, "task_orchestrator_node must use typed cobot2_msgs only"

    forbidden = ("/dev/shm", "subprocess", "/home/", "co_op_2_ws")
    for py_file in ORCH_PKG_DIR.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden shortcut '{token}' found in {py_file.name}"


# ---------------------------------------------------------------------------
# 2) Pure-Python Voice Parser Tests
# ---------------------------------------------------------------------------

def test_voice_parser_preserves_surface_order_and_handles_negation():
    events = parse_utterance("이거 가져다 줘", utterance_id=7, source="cli_service")
    assert [(e.seq, e.kind, e.is_deictic, e.canonical) for e in events] == [
        (0, KIND_OBJECT, True, "THIS"),
        (1, KIND_COMMAND, False, "HANDOVER"),
        (2, KIND_END, False, "END"),
    ]

    corrected = parse_utterance("해머 말고 드라이버를 저기 옮겨줘", utterance_id=8)
    assert [(e.kind, e.canonical) for e in corrected] == [
        (KIND_OBJECT, "screwdriver"),
        (KIND_KEYWORD, "place_default"),
        (KIND_COMMAND, "PLACE_AT"),
        (KIND_END, "END"),
    ]

    assert [e for e in parse_utterance("안 옮겨", utterance_id=9) if e.kind == KIND_COMMAND] == []
    assert [e for e in parse_utterance("옮겨 말고", utterance_id=10) if e.kind == KIND_COMMAND] == []

    stop_ev = parse_utterance("스톱", utterance_id=11)
    assert [(e.kind, e.canonical) for e in stop_ev] == [
        (KIND_CONTROL, "STOP_LISTEN"),
        (KIND_END, "END"),
    ]


# ---------------------------------------------------------------------------
# 3) Quarantined Boundary Adapters (Legacy JSON -> SI units & Bad Inputs)
# ---------------------------------------------------------------------------

def test_boundary_adapters_si_conversion_and_malformed_rejection():
    scene, err = parse_table_objects_json(
        json.dumps(
            {
                "t_ns": 1_700_000_000_000_000_000,
                "arm_moving": False,
                "seen": 0.92,
                "problem": None,
                "objects": [
                    {
                        "id": "1",
                        "label": "apple",
                        "x": 420.0,
                        "y": 50.0,
                        "height": 65.0,
                        "size": [72.0, 68.0],
                        "angle": 90.0,
                        "age_s": 0.5,
                        "stale": False,
                        "near_cable": False,
                        "at_edge": False,
                    }
                ],
            }
        ),
        now_s=10.0,
    )
    assert err == "" and scene is not None
    assert len(scene.objects) == 1
    obj = scene.objects[0]
    assert obj.position_m == pytest.approx((0.42, 0.05, 0.065), abs=1e-6)
    assert obj.width_m == pytest.approx(0.068, abs=1e-6)
    assert obj.length_m == pytest.approx(0.072, abs=1e-6)
    assert obj.yaw_rad == pytest.approx(math.pi / 2.0, abs=1e-6)

    # /gaze/confirmed (legacy point) and /gazed_object (base_mm)
    g1, err1 = parse_gaze_confirmed_json(
        json.dumps({"point": [400.0, -25.0, 60.0], "name": "cup", "t": 12.0}), now_s=12.0
    )
    assert err1 == "" and g1 is not None and g1.point_m == pytest.approx((0.40, -0.025, 0.06), abs=1e-6)

    g2, err2 = parse_gaze_confirmed_json(
        json.dumps({"selected": False, "base_mm": [400.0, 0.0, 50.0]}), now_s=12.0
    )
    assert g2 is None and err2 == "unselected"

    gp, errp = parse_gaze_confirmed_pixel_json(
        json.dumps({"point": [420.0, 50.0, 65.0], "u": 640, "v": 360, "width": 1280, "height": 720, "in_view": True}),
        now_s=12.0,
    )
    assert errp == "" and gp is not None and gp.has_pixel and gp.in_view and (gp.u, gp.v) == (640, 360)

    # Malformed / NaN inputs must be rejected cleanly.
    assert parse_table_objects_json("{bad json", now_s=1.0)[0] is None
    assert parse_gaze_confirmed_json(json.dumps({"point": [float("nan"), 0.0, 0.0]}), now_s=1.0)[0] is None
    kw_evs, kw_err = parse_legacy_voice_keyword_json(
        json.dumps({"objects": ["hammer"], "destinations": ["pos1"], "text": "해머 pos1"}),
        utterance_id=4,
    )
    assert kw_err == "" and [e.canonical for e in kw_evs] == ["hammer", "pos1", "END"]


# ---------------------------------------------------------------------------
# 4) Pure FSM Safety & Multi-Cycle Reset Verification
# ---------------------------------------------------------------------------

def test_orchestrator_fsm_retry_fail_hold_and_two_cycle_reset():
    cache = SceneCache(max_gaze_age_s=10.0, max_scene_age_s=10.0)
    gaze, _ = parse_gaze_confirmed_pixel_json(
        json.dumps({"point": [420.0, 50.0, 65.0], "u": 640, "v": 360, "in_view": True, "name": "apple"}),
        now_s=100.0,
    )
    cache.update_gaze(gaze, rx_time_s=100.0)

    acc = UtteranceAccumulator()
    fsm = OrchestratorFSM(max_grasp_missed_retries=1, enable_closed_loop_refine=False)

    # Cycle 1: "이거 가져다 줘" -> GRASP_MISSED (empty) retries once -> SUCCEEDED -> WATCHING_IDLE
    bundle = None
    for ev in parse_utterance("이거 가져다 줘", utterance_id=1):
        bundle = acc.push(ev)
    assert bundle is not None and bundle.has_deictic

    plan, err = fsm.plan_from_utterance(bundle, cache, executor_busy=False, holding_object=False, now_s=101.0)
    assert err == "" and plan is not None
    assert plan.action == "HANDOVER" and plan.enable_closed_loop_refine is False
    fsm.mark_executing(plan.task_id, now_s=101.1)

    d1 = fsm.handle_task_outcome(status="FAILED", error_code="GRASP_MISSED", holding_object=False, message="slip", now_s=102.0)
    assert d1.should_retry is True and d1.next_state == OrchestratorPhase.RETRY
    d2 = fsm.handle_task_outcome(status="SUCCEEDED", error_code="", holding_object=False, message="ok", now_s=105.0)
    assert d2.should_retry is False and d2.next_state == OrchestratorPhase.WATCHING_IDLE

    # Cycle 2: GRASP_MISSED while holding_object=True MUST NOT retry (Fail-Hold!)
    bundle2 = None
    for ev in parse_utterance("이거 옮겨줘", utterance_id=2):
        bundle2 = acc.push(ev)
    plan2, err2 = fsm.plan_from_utterance(bundle2, cache, executor_busy=False, holding_object=False, now_s=106.0)
    assert err2 == "" and plan2 is not None and plan2.action == "PLACE_AT"
    d3 = fsm.handle_task_outcome(status="FAILED", error_code="GRASP_MISSED", holding_object=True, message="held", now_s=107.0)
    assert d3.should_retry is False and d3.next_state == OrchestratorPhase.NEED_OPERATOR

    # Reset restores WATCHING_IDLE cleanly without state contamination.
    fsm.reset_to_idle(now_s=108.0)
    assert fsm.state == OrchestratorPhase.WATCHING_IDLE and fsm.retry_count == 0 and fsm.last_error_code == ""


# ---------------------------------------------------------------------------
# 5) Live ROS 2 Stage A End-to-End Test (3 Real Nodes + Mock Perception/Exec)
# ---------------------------------------------------------------------------

def test_live_ros2_stage_a_cli_service_to_execute_task_and_fail_hold():
    import rclpy
    from rclpy.action import ActionServer
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    from cobot2_msgs.action import ExecuteTask
    from cobot2_msgs.msg import OrchestratorState, VoiceEvent
    from cobot2_msgs.srv import EstimateGrasp, SubmitUtterance
    from cobot2_orchestrator.gaze_scene_adapter_node import GazeSceneAdapterNode
    from cobot2_orchestrator.task_orchestrator_node import TaskOrchestratorNode
    from cobot2_orchestrator.voice_gateway_node import VoiceGatewayNode

    rclpy.init()
    voice_node = VoiceGatewayNode()
    adapter_node = GazeSceneAdapterNode()
    orch_node = TaskOrchestratorNode()
    harness = Node("stage_a_test_harness")

    emitted_voice: list[VoiceEvent] = []
    orch_states: list[OrchestratorState] = []
    estimate_reqs: list[EstimateGrasp.Request] = []
    exec_goals: list[ExecuteTask.Goal] = []
    scripted_outcomes = [
        ("FAILED", "GRASP_MISSED", False, "empty close"),   # Cycle 1 attempt 1 -> retry
        ("SUCCEEDED", "", False, "handover ok"),            # Cycle 1 attempt 2 -> follow-up lookout
        ("SUCCEEDED", "", False, "lookout ok"),             # Cycle 1 follow-up lookout
        ("FAILED", "FORCE_EXCEEDED", True, "over force"),   # Cycle 2 -> immediate NEED_OPERATOR
    ]
    lock = threading.Lock()

    harness.create_subscription(VoiceEvent, "/voice/events", emitted_voice.append, 30)
    harness.create_subscription(OrchestratorState, "/cobot2/orchestrator_state", orch_states.append, 20)
    pub_table = harness.create_publisher(String, "/table/objects", 10)
    pub_gaze_px = harness.create_publisher(String, "/gaze/confirmed_pixel", 10)
    cli_submit = harness.create_client(SubmitUtterance, "/voice/submit_utterance")
    cli_reset = harness.create_client(Trigger, "/cobot2/orchestrator/reset")

    def _srv_est(req: EstimateGrasp.Request, res: EstimateGrasp.Response):
        with lock:
            estimate_reqs.append(req)
        res.success = True
        res.message = "mock estimate ok"
        res.target.header.frame_id = "base_link"
        res.target.grasp_ok = True
        res.target.name = req.label or "apple"
        res.target.source = "mock_click"
        res.target.grasp_pose.header.frame_id = "base_link"
        res.target.grasp_pose.pose.position.x = 0.42
        res.target.grasp_pose.pose.position.y = 0.05
        res.target.grasp_pose.pose.position.z = 0.065
        res.target.grasp_pose.pose.orientation.x = 1.0
        return res

    def _act_exec(gh):
        with lock:
            exec_goals.append(gh.request)
            idx = len(exec_goals) - 1
            status, err_code, holding, msg = scripted_outcomes[idx]
        res = ExecuteTask.Result()
        res.task_id = gh.request.goal.task_id
        res.status = status
        res.error_code = err_code
        res.holding_object = holding
        res.message = msg
        if status == "SUCCEEDED":
            gh.succeed()
        else:
            gh.abort()
        return res

    harness.create_service(EstimateGrasp, "/cobot2/estimate_grasp", _srv_est)
    act_srv = ActionServer(harness, ExecuteTask, "/cobot2/execute_task", execute_callback=_act_exec)

    ex = MultiThreadedExecutor(num_threads=8)
    for n in (voice_node, adapter_node, orch_node, harness):
        ex.add_node(n)
    spin_th = threading.Thread(target=ex.spin, daemon=True)
    spin_th.start()

    try:
        assert cli_submit.wait_for_service(timeout_sec=3.0)
        assert cli_reset.wait_for_service(timeout_sec=3.0)
        time.sleep(0.3)

        # Feed legacy JSON topics through the quarantined boundary adapter node.
        pub_table.publish(
            String(
                data=json.dumps(
                    {
                        "t_ns": int(time.time() * 1e9),
                        "arm_moving": False,
                        "seen": 0.95,
                        "objects": [{"id": "1", "label": "apple", "x": 420.0, "y": 50.0, "height": 65.0, "size": [70.0, 68.0], "angle": 0.0}],
                    }
                )
            )
        )
        pub_gaze_px.publish(
            String(
                data=json.dumps(
                    {
                        "point": [420.0, 50.0, 65.0],
                        "u": 640,
                        "v": 360,
                        "width": 1280,
                        "height": 720,
                        "in_view": True,
                        "arm_moving": False,
                        "name": "apple",
                    }
                )
            )
        )
        time.sleep(0.35)

        # Cycle 1: CLI input port -> internal parse -> /voice/events -> EstimateGrasp -> retry -> lookout
        req1 = SubmitUtterance.Request(text="이거 가져다 줘", source="cli_test")
        f1 = cli_submit.call_async(req1)
        t_end = time.monotonic() + 3.0
        while not f1.done() and time.monotonic() < t_end:
            time.sleep(0.02)
        r1 = f1.result()
        assert r1 is not None and r1.accepted is True and r1.event_count == 3
        assert "object(this):THIS -> command:HANDOVER -> end:END" == r1.summary

        t_end = time.monotonic() + 8.0
        while len(exec_goals) < 3 and time.monotonic() < t_end:
            time.sleep(0.05)
        assert len(exec_goals) == 3, f"Expected 3 goals (attempt1+retry+lookout), got {len(exec_goals)}"
        assert [g.goal.action for g in exec_goals[:3]] == ["HANDOVER", "HANDOVER", "RETURN_LOOKOUT"]
        assert exec_goals[0].goal.release_mode == "hybrid"
        assert exec_goals[0].goal.enable_closed_loop_refine is False
        assert exec_goals[0].goal.grip_force_n == 0.0
        assert estimate_reqs[0].mode == "click" and (estimate_reqs[0].u, estimate_reqs[0].v) == (640, 360)

        # Verify ordered /voice/events received over ROS 2 topic.
        u1_events = sorted([e for e in emitted_voice if e.utterance_id == r1.utterance_id], key=lambda e: e.seq)
        assert [(e.seq, e.kind, e.is_deictic, e.canonical) for e in u1_events] == [
            (0, KIND_OBJECT, True, "THIS"),
            (1, KIND_COMMAND, False, "HANDOVER"),
            (2, KIND_END, False, "END"),
        ]

        # Wait for IDLE after follow-up lookout, then Cycle 2 -> FORCE_EXCEEDED (holding=True) -> NEED_OPERATOR
        t_end = time.monotonic() + 3.0
        while orch_node._fsm.state != OrchestratorPhase.WATCHING_IDLE and time.monotonic() < t_end:
            time.sleep(0.05)
        assert orch_node._fsm.state == OrchestratorPhase.WATCHING_IDLE

        f2 = cli_submit.call_async(SubmitUtterance.Request(text="이거 옮겨줘", source="cli_test"))
        t_end = time.monotonic() + 3.0
        while not f2.done() and time.monotonic() < t_end:
            time.sleep(0.02)
        assert f2.result().accepted is True

        t_end = time.monotonic() + 6.0
        while orch_node._fsm.state != OrchestratorPhase.NEED_OPERATOR and time.monotonic() < t_end:
            time.sleep(0.05)
        assert orch_node._fsm.state == OrchestratorPhase.NEED_OPERATOR
        assert len(exec_goals) == 4 and exec_goals[3].goal.action == "PLACE_AT"
        assert orch_node._fsm.last_error_code == "FORCE_EXCEEDED"

        # Reset service returns orchestrator cleanly to WATCHING_IDLE.
        fr = cli_reset.call_async(Trigger.Request())
        t_end = time.monotonic() + 3.0
        while not fr.done() and time.monotonic() < t_end:
            time.sleep(0.02)
        assert fr.result().success is True
        assert orch_node._fsm.state == OrchestratorPhase.WATCHING_IDLE

        # Persist trace artifact under workspace runs/ (untracked).
        out_path = REPO_ROOT / "runs" / "orchestrator_stage_a_verify_20261229.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                    "source": "live ROS 2 (3 real Stage A nodes + mock perception/executor)",
                    "cycle1_submit_summary": r1.summary,
                    "voice_events_order": [(e.seq, e.kind, e.is_deictic, e.canonical, e.raw_text) for e in u1_events],
                    "estimate_grasp_calls": len(estimate_reqs),
                    "execute_task_actions": [g.goal.action for g in exec_goals],
                    "fsm_trace": [
                        {"from": t.from_state, "to": t.to_state, "reason": t.reason, "detail": t.detail}
                        for t in orch_node._fsm.trace
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    finally:
        act_srv.destroy()
        orch_node.shutdown_worker()
        ex.shutdown()
        spin_th.join(timeout=2.0)
        for n in (voice_node, adapter_node, orch_node, harness):
            n.destroy_node()
        rclpy.try_shutdown()
