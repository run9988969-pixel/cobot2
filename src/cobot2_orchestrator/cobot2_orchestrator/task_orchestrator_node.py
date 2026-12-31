"""Core Stage A ROS 2 task orchestrator node.

Architecture invariants:
  - Consumes ONLY typed `cobot2_msgs` topics/services/actions (zero `json` imports).
  - Never commands hardware directly; all motion delegates to `cobot2_control`
    via `/cobot2/execute_task` and `/cobot2/emergency_stop`.
  - Uses separate `MutuallyExclusiveCallbackGroup`s for subscriptions, action/service
    clients, and operator services, plus a single dedicated worker thread with
    `threading.Event` future waits (no `time.sleep` polling inside callbacks).
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Optional

import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger

from cobot2_msgs.action import ExecuteTask
from cobot2_msgs.msg import (
    ArmTelemetry,
    GazeSelection,
    GraspTarget,
    OrchestratorState,
    SceneState,
    VoiceEvent,
)
from cobot2_msgs.srv import EstimateGrasp

from .boundary_adapters import GazeSelectionData, SceneObjectData, SceneStateData
from .orchestrator_fsm import MissionPlan, OrchestratorFSM, UtteranceAccumulator
from .scene_cache import ResolvedTarget, SceneCache
from .voice_parser import ParsedVoiceEvent


def _wait_future(future, timeout_s: float):
    """Event-driven future wait (safe when called from the dedicated worker thread)."""
    done = threading.Event()
    future.add_done_callback(lambda _fut: done.set())
    if not done.wait(timeout=max(0.1, float(timeout_s))):
        return None
    return future.result()


class TaskOrchestratorNode(Node):
    """Stage A closed-loop orchestrator delegating perception and execution canonically."""

    def __init__(self) -> None:
        super().__init__("task_orchestrator_node")

        self.declare_parameter("enable_closed_loop_refine", False)
        self.declare_parameter("max_grasp_missed_retries", 1)
        self.declare_parameter("max_gaze_age_s", 30.0)
        self.declare_parameter("max_scene_age_s", 15.0)
        self.declare_parameter("auto_return_lookout", True)
        self.declare_parameter("default_destination_zone", "place_default")
        self.declare_parameter("default_release_mode", "hybrid")
        self.declare_parameter("grasp_service_timeout_s", 8.0)
        self.declare_parameter("task_timeout_s", 60.0)

        self._grasp_timeout_s = float(self.get_parameter("grasp_service_timeout_s").value)
        self._task_timeout_s = float(self.get_parameter("task_timeout_s").value)

        self._lock = threading.Lock()
        self._scene_cache = SceneCache(
            max_gaze_age_s=float(self.get_parameter("max_gaze_age_s").value),
            max_scene_age_s=float(self.get_parameter("max_scene_age_s").value),
        )
        self._acc = UtteranceAccumulator()
        self._fsm = OrchestratorFSM(
            max_grasp_missed_retries=int(self.get_parameter("max_grasp_missed_retries").value),
            enable_closed_loop_refine=bool(self.get_parameter("enable_closed_loop_refine").value),
            auto_return_lookout=bool(self.get_parameter("auto_return_lookout").value),
            default_destination_zone=str(self.get_parameter("default_destination_zone").value),
            default_release_mode=str(self.get_parameter("default_release_mode").value),
        )

        self._executor_busy: bool = False
        self._holding_object: bool = False
        self._stopping = threading.Event()
        self._mission_q: "queue.Queue[Optional[MissionPlan]]" = queue.Queue(maxsize=4)

        # Separated MutuallyExclusiveCallbackGroups (no single monolithic Reentrant group).
        self._cb_sub = MutuallyExclusiveCallbackGroup()
        self._cb_client = MutuallyExclusiveCallbackGroup()
        self._cb_srv = MutuallyExclusiveCallbackGroup()

        self._pub_state = self.create_publisher(OrchestratorState, "/cobot2/orchestrator_state", 10)
        self.create_subscription(VoiceEvent, "/voice/events", self._on_voice_event, 30, callback_group=self._cb_sub)
        self.create_subscription(SceneState, "/cobot2/scene_state", self._on_scene_state, 10, callback_group=self._cb_sub)
        self.create_subscription(GazeSelection, "/cobot2/gaze_selection", self._on_gaze_selection, 10, callback_group=self._cb_sub)
        self.create_subscription(ArmTelemetry, "/cobot2/telemetry", self._on_telemetry, 10, callback_group=self._cb_sub)

        self._cli_estimate = self.create_client(EstimateGrasp, "/cobot2/estimate_grasp", callback_group=self._cb_client)
        self._cli_estop = self.create_client(Trigger, "/cobot2/emergency_stop", callback_group=self._cb_client)
        self._act_task = ActionClient(self, ExecuteTask, "/cobot2/execute_task", callback_group=self._cb_client)

        self.create_service(Trigger, "/cobot2/orchestrator/reset", self._srv_reset, callback_group=self._cb_srv)
        self.create_timer(0.5, self._publish_state, callback_group=self._cb_sub)

        self._worker = threading.Thread(target=self._worker_loop, name="orchestrator_worker", daemon=True)
        self._worker.start()

        self.get_logger().info(
            "TaskOrchestratorNode (Stage A) ready | "
            f"2step={self._fsm.enable_closed_loop_refine} | retries={self._fsm.max_grasp_missed_retries} "
            f"| dest={self._fsm.default_destination_zone}"
        )

    def shutdown_worker(self) -> None:
        self._stopping.set()
        try:
            self._mission_q.put_nowait(None)
        except queue.Full:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

    # ---- Subscriptions (cb_sub) ----

    def _on_telemetry(self, msg: ArmTelemetry) -> None:
        with self._lock:
            self._executor_busy = bool(msg.busy)
            self._holding_object = bool(msg.holding_object)

    def _on_scene_state(self, msg: SceneState) -> None:
        now_s = time.monotonic()
        objs = tuple(
            SceneObjectData(
                obj_id=str(o.id),
                label=str(o.label),
                position_m=(float(o.position_m.x), float(o.position_m.y), float(o.position_m.z)),
                width_m=float(o.width_m),
                length_m=float(o.length_m),
                height_m=float(o.height_m),
                yaw_rad=float(o.yaw_rad),
                age_s=float(o.age_s),
                stale=bool(o.stale),
                near_cable=bool(o.near_cable),
                at_edge=bool(o.at_edge),
            )
            for o in msg.objects
        )
        data = SceneStateData(
            stamp_s=now_s,
            arm_moving=bool(msg.arm_moving),
            seen_ratio=float(msg.seen_ratio),
            source=str(msg.source),
            problem=str(msg.problem),
            objects=objs,
        )
        with self._lock:
            self._scene_cache.update_scene(data, rx_time_s=now_s)

    def _on_gaze_selection(self, msg: GazeSelection) -> None:
        now_s = time.monotonic()
        pt = (float(msg.point_m.x), float(msg.point_m.y), float(msg.point_m.z))
        if msg.role == "destination":
            if msg.confirmed:
                with self._lock:
                    self._scene_cache.update_place(pt, rx_time_s=now_s)
            return
        data = GazeSelectionData(
            stamp_s=now_s,
            confirmed=bool(msg.confirmed),
            object_id=str(msg.object_id),
            label=str(msg.label),
            source=str(msg.source),
            point_m=pt,
            has_pixel=bool(msg.has_pixel),
            u=int(msg.u),
            v=int(msg.v),
            image_width=int(msg.image_width),
            image_height=int(msg.image_height),
            in_view=bool(msg.in_view),
            arm_moving=bool(msg.arm_moving),
            problem=str(msg.problem),
        )
        with self._lock:
            self._scene_cache.update_gaze(data, rx_time_s=now_s)

    def _on_voice_event(self, msg: VoiceEvent) -> None:
        now_s = time.monotonic()
        ev = ParsedVoiceEvent(
            utterance_id=int(msg.utterance_id),
            seq=int(msg.seq),
            kind=int(msg.kind),
            is_deictic=bool(msg.is_deictic),
            role=str(msg.role),
            canonical=str(msg.canonical),
            raw_text=str(msg.raw_text),
            source=str(msg.source),
        )
        with self._lock:
            # Stage B ready hook: latch fresh gaze the moment a deictic token arrives.
            if ev.is_deictic:
                self._scene_cache.latch_current_gaze(now_s=now_s)
            bundle = self._acc.push(ev)
            if bundle is None:
                return
            plan, reason = self._fsm.plan_from_utterance(
                bundle,
                self._scene_cache,
                executor_busy=self._executor_busy,
                holding_object=self._holding_object,
                now_s=now_s,
            )

        self._publish_state()
        if plan is None:
            if reason not in ("CONTROL_ONLY", "NO_COMMAND"):
                self.get_logger().warning(f"Utterance #{bundle.utterance_id} rejected: {reason}")
            return

        try:
            self._mission_q.put_nowait(plan)
            self.get_logger().info(
                f"Queued mission {plan.task_id}: action={plan.action} dest={plan.destination_zone}"
            )
        except queue.Full:
            with self._lock:
                self._fsm.mark_precheck_failed("QUEUE_FULL", "Mission queue full.", now_s=time.monotonic())
            self._publish_state()

    # ---- Operator Service (cb_srv) ----

    def _srv_reset(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        with self._lock:
            self._acc.reset()
            self._scene_cache.clear_latch()
            self._fsm.reset_to_idle(now_s=time.monotonic(), reason="operator_reset")
        self._publish_state()
        res.success = True
        res.message = "Orchestrator reset to WATCHING_IDLE."
        return res

    # ---- Diagnostic State Publisher ----

    def _publish_state(self) -> None:
        now_s = time.monotonic()
        with self._lock:
            msg = OrchestratorState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "base_link"
            msg.state = self._fsm.state.value
            msg.active_task_id = self._fsm.active_task_id
            msg.active_utterance_id = int(self._fsm.active_utterance_id)
            msg.last_action = self._fsm.last_action
            msg.last_error_code = self._fsm.last_error_code
            msg.message = self._fsm.message
            msg.retry_count = int(self._fsm.retry_count)
            msg.scene_object_count = int(self._scene_cache.scene_object_count)
            msg.has_gaze_selection = bool(self._scene_cache.has_fresh_gaze(now_s=now_s))
            msg.executor_busy = bool(self._executor_busy)
            msg.holding_object = bool(self._holding_object)
        self._pub_state.publish(msg)

    # ---- Dedicated Worker Thread ----

    def _worker_loop(self) -> None:
        while not self._stopping.is_set():
            try:
                plan = self._mission_q.get(timeout=0.25)
            except queue.Empty:
                continue
            if plan is None or self._stopping.is_set():
                break
            self._run_mission(plan)

    def _run_mission(self, plan: MissionPlan) -> None:
        attempt = 0
        while not self._stopping.is_set():
            attempt += 1
            task_id = plan.task_id if attempt == 1 else f"{plan.task_id}_r{attempt - 1}"

            grasp_target: Optional[GraspTarget] = None
            if plan.action not in ("RETURN_LOOKOUT", "PLACE_HELD"):
                assert plan.target is not None
                grasp_target, err_code, err_msg = self._resolve_grasp_target(plan.target)
                if grasp_target is None:
                    with self._lock:
                        self._fsm.mark_precheck_failed(err_code, err_msg, now_s=time.monotonic())
                    self._publish_state()
                    return

            with self._lock:
                self._fsm.mark_executing(task_id, now_s=time.monotonic(), detail=f"attempt={attempt}")
            self._publish_state()

            status, error_code, holding, message = self._call_execute_task(plan, task_id, grasp_target)
            with self._lock:
                self._holding_object = bool(holding)
                if status == "SUCCEEDED" and not error_code and plan.follow_up_lookout:
                    # Keep state EXECUTING until follow-up lookout finishes so no competing command slips in.
                    self._fsm.mark_executing(f"{task_id}_lookout", now_s=time.monotonic(), detail="follow_up_lookout")
                    decision = None
                else:
                    decision = self._fsm.handle_task_outcome(
                        status=status,
                        error_code=error_code,
                        holding_object=holding,
                        message=message,
                        now_s=time.monotonic(),
                    )
            self._publish_state()

            if decision is None:
                lk_status, lk_err, lk_hold, lk_msg = self._send_follow_up_lookout(f"{task_id}_lookout")
                with self._lock:
                    self._holding_object = bool(lk_hold)
                    self._fsm.handle_task_outcome(
                        status=lk_status,
                        error_code=lk_err,
                        holding_object=lk_hold,
                        message=lk_msg,
                        now_s=time.monotonic(),
                    )
                self._publish_state()
                return

            if decision.should_retry:
                self.get_logger().warning(f"[{task_id}] {decision.message} — retrying mission.")
                continue
            return

    def _resolve_grasp_target(self, target: ResolvedTarget) -> tuple[Optional[GraspTarget], str, str]:
        if not self._cli_estimate.wait_for_service(timeout_sec=min(2.0, self._grasp_timeout_s)):
            return None, "PERCEPTION_UNAVAILABLE", "/cobot2/estimate_grasp service unavailable."

        req = EstimateGrasp.Request()
        req.role = "primary"
        req.label = target.label or "object"
        if target.has_pixel and target.in_view:
            req.mode = "click"
            req.u = int(target.u)
            req.v = int(target.v)
        elif target.point_m is not None:
            req.mode = "manual_target"
            req.has_manual_target = True
            mt = GraspTarget()
            mt.header.frame_id = "base_link"
            mt.grasp_ok = True
            mt.name = req.label
            mt.source = target.origin
            mt.grasp_pose.header.frame_id = "base_link"
            mt.grasp_pose.pose.position.x = float(target.point_m[0])
            mt.grasp_pose.pose.position.y = float(target.point_m[1])
            mt.grasp_pose.pose.position.z = float(target.point_m[2])
            mt.grasp_pose.pose.orientation.x = 1.0
            mt.grasp_pose.pose.orientation.w = 0.0
            req.manual_target = mt
        else:
            return None, "INVALID_TARGET", "Neither pixel nor 3D point available."

        fut = self._cli_estimate.call_async(req)
        resp = _wait_future(fut, timeout_s=self._grasp_timeout_s)
        if resp is None:
            return None, "ESTIMATE_TIMEOUT", "/cobot2/estimate_grasp timed out."
        if not resp.success:
            return None, "ESTIMATE_FAILED", str(resp.message or "EstimateGrasp failed.")
        return resp.target, "", ""

    def _call_execute_task(
        self, plan: MissionPlan, task_id: str, grasp_target: Optional[GraspTarget]
    ) -> tuple[str, str, bool, str]:
        if not self._act_task.wait_for_server(timeout_sec=2.0):
            return "FAILED", "EXECUTOR_UNAVAILABLE", self._holding_object, "/cobot2/execute_task unavailable."

        goal = ExecuteTask.Goal()
        spec = goal.goal
        spec.task_id = task_id
        spec.action = plan.action
        spec.release_mode = plan.release_mode
        spec.destination_zone = plan.destination_zone if plan.action in ("PLACE_AT", "PLACE_HELD") else ""
        if plan.destination_point_m is not None:
            spec.destination_zone, spec.has_destination_pose = "", True
            spec.destination_pose.header.frame_id = "base_link"
            p = spec.destination_pose.pose
            p.position.x, p.position.y, p.position.z = plan.destination_point_m
            p.orientation.x, p.orientation.w = 1.0, 0.0
        # Keep numeric fields <= 0 so task_executor_node Dynamic Parameters stay the single source of truth.
        spec.grip_force_n = 0.0
        spec.speed_m_s = 0.0
        spec.safety_max_force_n = 0.0
        spec.grip_depth_m = 0.0
        spec.enable_closed_loop_refine = bool(plan.enable_closed_loop_refine)
        if grasp_target is not None:
            spec.target = grasp_target

        send_fut = self._act_task.send_goal_async(goal)
        gh = _wait_future(send_fut, timeout_s=5.0)
        if gh is None:
            return "FAILED", "GOAL_SEND_TIMEOUT", self._holding_object, "ExecuteTask goal send timed out."
        if not gh.accepted:
            return "FAILED", "GOAL_REJECTED", self._holding_object, "ExecuteTask goal rejected."

        res_fut = gh.get_result_async()
        wrapped = _wait_future(res_fut, timeout_s=self._task_timeout_s)
        if wrapped is None:
            return "FAILED", "TASK_TIMEOUT", self._holding_object, "ExecuteTask result timed out."
        r = wrapped.result
        return str(r.status), str(r.error_code), bool(r.holding_object), str(r.message)

    def _send_follow_up_lookout(self, task_id: str) -> tuple[str, str, bool, str]:
        if not self._act_task.wait_for_server(timeout_sec=1.0):
            return "SUCCEEDED", "", self._holding_object, "lookout skipped (executor unavailable)"
        goal = ExecuteTask.Goal()
        goal.goal.task_id = task_id
        goal.goal.action = "RETURN_LOOKOUT"
        goal.goal.enable_closed_loop_refine = False
        gh = _wait_future(self._act_task.send_goal_async(goal), timeout_s=3.0)
        if gh is None or not gh.accepted:
            return "FAILED", "LOOKOUT_REJECTED", self._holding_object, "follow-up RETURN_LOOKOUT rejected"
        wrapped = _wait_future(gh.get_result_async(), timeout_s=20.0)
        if wrapped is None:
            return "FAILED", "LOOKOUT_TIMEOUT", self._holding_object, "follow-up RETURN_LOOKOUT timed out"
        r = wrapped.result
        return str(r.status), str(r.error_code), bool(r.holding_object), str(r.message)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TaskOrchestratorNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_worker()
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
