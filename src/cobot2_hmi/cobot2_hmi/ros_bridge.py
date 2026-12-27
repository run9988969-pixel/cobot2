"""Thread-safe canonical ROS 2 bridge for `cobot2_hmi` (zero JSON-over-String topics).

Communication channels:
  Action Clients:
    - `/cobot2/execute_task` (`cobot2_msgs/action/ExecuteTask`)
    - `/cobot2/manual_move`  (`cobot2_msgs/action/ManualMove`)
  Service Clients:
    - `/cobot2/estimate_grasp` (`cobot2_msgs/srv/EstimateGrasp`)
    - `/cobot2/query_point_3d` (`cobot2_msgs/srv/QueryPoint3D`)
    - `/cobot2_task_executor/set_parameters` (`rcl_interfaces/srv/SetParameters`)
    - `/cobot2/confirm_handover`, `/cobot2/recover_place_down`, `/cobot2/recover_release`,
      `/cobot2/reset_tidy_slots`, `/sim/tare_ft` (`std_srvs/srv/Trigger`)
  Typed Topic Subscriptions:
    - `/camera/color/image_raw`, `/cobot2/grasp_overlay`, `/seg/overlay` (`sensor_msgs/msg/Image`)
    - `/cobot2/primary_target`, `/cobot2/secondary_target` (`cobot2_msgs/msg/GraspTarget`)
    - `/cobot2/telemetry` (`cobot2_msgs/msg/ArmTelemetry`)
    - `/rt_topic/external_tcp_force` (`std_msgs/msg/Float64MultiArray`)
    - `/sim/button_events` (`cobot2_msgs/msg/ButtonEvent`)
"""

from __future__ import annotations

from collections import deque
import math
import queue
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from cobot2_control.m0609_arm import doosan_pose_to_pos_quat
from cobot2_control.robot_tasks import GraspTarget
from cobot2_control.task_executor_node import grasp_msg_to_target, target_to_grasp_msg


class HmiRosBridge:
    """Canonical ROS 2 Action/Service/Parameter client bridge for the modular Tkinter HMI."""

    def __init__(
        self,
        *,
        rgb_topic: str = "/camera/color/image_raw",
        grasp_overlay_topic: str = "/cobot2/grasp_overlay",
        seg_overlay_topic: str = "/seg/overlay",
        use_compressed: bool = False,
    ) -> None:
        from cobot2_msgs.action import ExecuteTask, ManualMove
        from cobot2_msgs.msg import ArmTelemetry, ButtonEvent, GraspTarget as GraspTargetMsg
        from cobot2_msgs.srv import EstimateGrasp, QueryPoint3D
        from cv_bridge import CvBridge
        from rcl_interfaces.msg import Parameter as RosParam, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage, Image
        from std_msgs.msg import Float64MultiArray
        from std_srvs.srv import Trigger

        self._rclpy = rclpy
        self._ExecuteTask = ExecuteTask
        self._ManualMove = ManualMove
        self._EstimateGrasp = EstimateGrasp
        self._QueryPoint3D = QueryPoint3D
        self._SetParameters = SetParameters
        self._RosParam = RosParam
        self._ParamType = ParameterType
        self._ParamValue = ParameterValue
        self._Trigger = Trigger
        self._bridge = CvBridge()

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("cobot2_hmi_console")
        self.cb = ReentrantCallbackGroup()
        self.lock = threading.Lock()

        self.latest_rgb: Optional[np.ndarray] = None
        self.latest_grasp_overlay: Optional[np.ndarray] = None
        self.latest_seg_overlay: Optional[np.ndarray] = None
        self._rgb_times: Deque[float] = deque(maxlen=25)
        self._overlay_times: Deque[float] = deque(maxlen=25)

        self.primary_target: Optional[GraspTarget] = None
        self.secondary_target: Optional[GraspTarget] = None
        self.latest_telemetry: Dict[str, Any] = {}
        self.safety_max_force_n: float = 20.0
        self.force_history: Deque[Tuple[float, float, float, float, float]] = deque(maxlen=400)
        self.peak_force_n: float = 0.0
        self.latest_force_n: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._last_rt_force_t: float = 0.0
        self._manual_in_flight: bool = False

        self._active_task_gh = None
        self._active_manual_gh = None
        self.log_q: "queue.Queue[Tuple[str, str]]" = queue.Queue()
        self._seq = 0

        # Canonical Action Clients
        self.act_task = ActionClient(self.node, ExecuteTask, "/cobot2/execute_task", callback_group=self.cb)
        self.act_manual = ActionClient(self.node, ManualMove, "/cobot2/manual_move", callback_group=self.cb)

        # Canonical Service Clients
        self.srv_estimate = self.node.create_client(EstimateGrasp, "/cobot2/estimate_grasp", callback_group=self.cb)
        self.srv_query_3d = self.node.create_client(QueryPoint3D, "/cobot2/query_point_3d", callback_group=self.cb)
        self.srv_set_params = self.node.create_client(
            SetParameters, "/cobot2_task_executor/set_parameters", callback_group=self.cb
        )
        self.srv_confirm = self.node.create_client(Trigger, "/cobot2/confirm_handover", callback_group=self.cb)
        self.srv_recover_place = self.node.create_client(Trigger, "/cobot2/recover_place_down", callback_group=self.cb)
        self.srv_recover_rel = self.node.create_client(Trigger, "/cobot2/recover_release", callback_group=self.cb)
        self.srv_reset_tidy = self.node.create_client(Trigger, "/cobot2/reset_tidy_slots", callback_group=self.cb)
        self.srv_tare_ft = self.node.create_client(Trigger, "/cobot2/tare_ft", callback_group=self.cb)

        # Typed Subscriptions (use_compressed=True avoids raw LAN saturation with real HW bringup)
        if use_compressed:
            def _to_comp(t: str) -> str:
                return t if t.endswith("/compressed") else f"{t}/compressed"
            self.node.create_subscription(CompressedImage, _to_comp(rgb_topic), self._on_rgb_comp, qos_profile_sensor_data, callback_group=self.cb)
            self.node.create_subscription(CompressedImage, _to_comp(grasp_overlay_topic), self._on_grasp_overlay_comp, qos_profile_sensor_data, callback_group=self.cb)
            self.node.create_subscription(CompressedImage, _to_comp(seg_overlay_topic), self._on_seg_overlay_comp, qos_profile_sensor_data, callback_group=self.cb)
        else:
            self.node.create_subscription(Image, rgb_topic, self._on_rgb, qos_profile_sensor_data, callback_group=self.cb)
            self.node.create_subscription(Image, grasp_overlay_topic, self._on_grasp_overlay, qos_profile_sensor_data, callback_group=self.cb)
            self.node.create_subscription(Image, seg_overlay_topic, self._on_seg_overlay, qos_profile_sensor_data, callback_group=self.cb)
        self.node.create_subscription(GraspTargetMsg, "/cobot2/primary_target", self._on_primary_target, 10, callback_group=self.cb)
        self.node.create_subscription(GraspTargetMsg, "/cobot2/secondary_target", self._on_secondary_target, 10, callback_group=self.cb)
        self.node.create_subscription(ArmTelemetry, "/cobot2/telemetry", self._on_telemetry, 10, callback_group=self.cb)
        self.node.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", self._on_rt_force, 20, callback_group=self.cb)
        self.node.create_subscription(ButtonEvent, "/sim/button_events", self._on_button_event, 10, callback_group=self.cb)

        self._executor = MultiThreadedExecutor(num_threads=4)
        self._executor.add_node(self.node)
        self._spin_thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._spin_thread.start()

    def log(self, category: str, text: str) -> None:
        self.log_q.put((category.upper(), f"[{time.strftime('%H:%M:%S')}] {text}"))

    def next_id(self, prefix: str = "hmi") -> str:
        self._seq += 1
        return f"{prefix}-{int(time.time())}-{self._seq}"

    # ----- Typed Callbacks -----

    @staticmethod
    def _decode_compressed_rgb(msg) -> Optional[np.ndarray]:
        import cv2

        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if buf.size == 0:
            return None
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _on_rgb_comp(self, msg) -> None:
        now = time.monotonic()
        with self.lock:
            # 오버레이가 정상 수신 중이면 중복 원본 RGB 디코딩 생략 + 12 Hz 상한 스로틀(CPU 절감)
            if self._overlay_times and (now - self._overlay_times[-1]) < 0.8:
                return
            if self._rgb_times and (now - self._rgb_times[-1]) < 0.08:
                return
        rgb = self._decode_compressed_rgb(msg)
        if rgb is None:
            return
        with self.lock:
            self.latest_rgb = rgb
            self._rgb_times.append(now)

    def _on_grasp_overlay_comp(self, msg) -> None:
        now = time.monotonic()
        with self.lock:
            if self._overlay_times and (now - self._overlay_times[-1]) < 0.08:
                return
        rgb = self._decode_compressed_rgb(msg)
        if rgb is None:
            return
        with self.lock:
            self.latest_grasp_overlay = rgb
            self._overlay_times.append(now)

    def _on_seg_overlay_comp(self, msg) -> None:
        rgb = self._decode_compressed_rgb(msg)
        if rgb is None:
            return
        with self.lock:
            self.latest_seg_overlay = rgb

    def _on_rgb(self, msg) -> None:
        try:
            rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception:
            return
        with self.lock:
            self.latest_rgb = rgb
            self._rgb_times.append(time.monotonic())

    def _on_grasp_overlay(self, msg) -> None:
        try:
            rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception:
            return
        with self.lock:
            self.latest_grasp_overlay = rgb
            self._overlay_times.append(time.monotonic())

    def _on_seg_overlay(self, msg) -> None:
        try:
            rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception:
            return
        with self.lock:
            self.latest_seg_overlay = rgb

    def _on_primary_target(self, msg) -> None:
        gt = grasp_msg_to_target(msg)
        with self.lock:
            self.primary_target = gt
        if gt.grasp_ok:
            clr_txt = f" clr={gt.clearance_width_mm:.0f}mm" if gt.clearance_width_mm > 0 else ""
            self.log(
                "PERCEPT",
                f"주 타깃 [{gt.source}] {gt.name} | base={[round(x, 1) for x in (gt.base_mm or [])]} | "
                f"W={gt.width_mm:.1f} H={gt.height_mm:.1f} yaw={gt.angle_deg:+.1f}°{clr_txt}",
            )
        else:
            self.log("WARN", f"타깃 추정 실패({gt.name}): {gt.reason}")

    def _on_secondary_target(self, msg) -> None:
        gt = grasp_msg_to_target(msg)
        with self.lock:
            self.secondary_target = gt
        if gt.grasp_ok:
            self.log("PERCEPT", f"2차/목표 지점 [{gt.source}] {gt.name} | base={[round(x, 1) for x in (gt.base_mm or [])]}")

    def _on_telemetry(self, msg) -> None:
        d = {
            "busy": bool(msg.busy),
            "active_task_id": str(msg.active_task_id),
            "active_phase": str(msg.active_phase),
            "holding_object": bool(msg.holding_object),
            "environment": str(msg.environment),
            "tcp_pose_mm": [round(float(v), 2) for v in msg.tcp_pose_doosan_mm_deg],
            "joints_deg": [round(float(v), 2) for v in msg.joint_positions_deg],
            "force_n": [
                round(float(msg.external_wrench.force.x), 2),
                round(float(msg.external_wrench.force.y), 2),
                round(float(msg.external_wrench.force.z), 2),
            ],
            "force_norm_n": round(float(msg.external_force_norm_n), 2),
            "gripper_width_mm": round(float(msg.gripper_width_m) * 1000.0, 1),
            "gripper_busy": bool(msg.gripper_busy),
            "gripper_grip_detected": bool(msg.gripper_grip_detected),
            "safety_max_force_n": self.safety_max_force_n,
        }
        now = time.monotonic()
        with self.lock:
            self.latest_telemetry = d
            # 실기(use_rt_topic_pub=false)에서 /rt_topic/external_tcp_force 미수신 시 텔레메트리 외력으로 차트 지속 갱신
            if (now - self._last_rt_force_t) > 0.25:
                fx, fy, fz = d["force_n"]
                fn = d["force_norm_n"]
                self.latest_force_n = (fx, fy, fz, fn)
                if fn > self.peak_force_n:
                    self.peak_force_n = fn
                if not self.force_history or (now - self.force_history[-1][0]) >= 0.05:
                    self.force_history.append((now, fx, fy, fz, fn))

    def _on_rt_force(self, msg) -> None:
        if len(msg.data) < 3:
            return
        fx, fy, fz = float(msg.data[0]), float(msg.data[1]), float(msg.data[2])
        fn = math.sqrt(fx * fx + fy * fy + fz * fz)
        now = time.monotonic()
        with self.lock:
            self._last_rt_force_t = now
            self.latest_force_n = (fx, fy, fz, fn)
            if fn > self.peak_force_n:
                self.peak_force_n = fn
            if not self.force_history or (now - self.force_history[-1][0]) >= 0.028:
                self.force_history.append((now, fx, fy, fz, fn))

    def _on_button_event(self, msg) -> None:
        state = "눌림(ON)" if msg.pressed else "해제(OFF)"
        self.log("BUTTON", f"물리 스위치 '{msg.name}' {state} | 깊이={msg.displacement_m * 1000.0:.2f} mm")

    # ----- Canonical Service & Action Calls -----

    def send_grasp_click(
        self,
        u: int,
        v: int,
        *,
        slot: str = "primary",
        label: str = "object",
        drag_uv: Optional[Tuple[int, int]] = None,
        drag_defines_span: bool = True,
        pin_click_center: bool = False,
        override_width_mm: Optional[float] = None,
        override_grasp_z_mm: Optional[float] = None,
        override_quat_xyzw: Optional[List[float]] = None,
    ) -> None:
        def _worker():
            if not self.srv_estimate.wait_for_service(timeout_sec=1.5):
                self.log("ERROR", "/cobot2/estimate_grasp 서비스가 응답하지 않습니다.")
                return
            req = self._EstimateGrasp.Request()
            req.mode = "drag" if drag_uv is not None else "click"
            req.role = slot
            req.label = label or "object"
            req.u = int(u)
            req.v = int(v)
            req.pin_click_center = bool(pin_click_center)
            req.drag_defines_span = bool(drag_defines_span)
            if drag_uv is not None:
                req.u2 = int(drag_uv[0])
                req.v2 = int(drag_uv[1])
            if override_width_mm is not None and float(override_width_mm) > 0.0:
                req.has_override_width = True
                req.override_width_m = float(override_width_mm) * 0.001
            if override_grasp_z_mm is not None:
                req.has_override_grasp_z = True
                req.override_grasp_z_m = float(override_grasp_z_mm) * 0.001
            if override_quat_xyzw is not None and len(override_quat_xyzw) == 4:
                req.has_override_quat = True
                req.override_quat.x = float(override_quat_xyzw[0])
                req.override_quat.y = float(override_quat_xyzw[1])
                req.override_quat.z = float(override_quat_xyzw[2])
                req.override_quat.w = float(override_quat_xyzw[3])
            fut = self.srv_estimate.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 5.0:
                time.sleep(0.02)
            if fut.done() and fut.result() is not None:
                res = fut.result()
                if not res.success:
                    self.log("WARN", f"EstimateGrasp: {res.message}")

        threading.Thread(target=_worker, daemon=True).start()

    def clear_targets(self) -> None:
        with self.lock:
            self.primary_target = None
            self.secondary_target = None

        def _worker():
            if not self.srv_estimate.wait_for_service(timeout_sec=1.0):
                return
            req = self._EstimateGrasp.Request()
            req.mode = "clear"
            self.srv_estimate.call_async(req)

        threading.Thread(target=_worker, daemon=True).start()

    def send_manual_target(self, target: GraspTarget, slot: str = "primary") -> None:
        def _worker():
            if not self.srv_estimate.wait_for_service(timeout_sec=1.5):
                self.log("ERROR", "/cobot2/estimate_grasp 서비스가 응답하지 않습니다.")
                return
            req = self._EstimateGrasp.Request()
            req.mode = "manual_target"
            req.role = slot
            req.label = target.name
            req.has_manual_target = True
            req.manual_target = target_to_grasp_msg(target, stamp_msg=self.node.get_clock().now().to_msg())
            fut = self.srv_estimate.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 5.0:
                time.sleep(0.02)

        threading.Thread(target=_worker, daemon=True).start()

    def query_pixel_3d(self, u: int, v: int, callback) -> None:
        def _worker():
            if not self.srv_query_3d.wait_for_service(timeout_sec=1.5):
                callback({"ok": False})
                return
            req = self._QueryPoint3D.Request()
            req.u = int(u)
            req.v = int(v)
            fut = self.srv_query_3d.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 3.0:
                time.sleep(0.02)
            if fut.done() and fut.result() is not None and fut.result().success:
                r = fut.result()
                pb = r.point_base.point
                pc = r.point_camera.point
                callback({
                    "ok": True,
                    "base_mm": [round(pb.x * 1000.0, 2), round(pb.y * 1000.0, 2), round(pb.z * 1000.0, 2)],
                    "camera_mm": [round(pc.x * 1000.0, 2), round(pc.y * 1000.0, 2), round(pc.z * 1000.0, 2)],
                })
            else:
                callback({"ok": False})

        threading.Thread(target=_worker, daemon=True).start()

    def send_task_goal(
        self,
        *,
        task_id: str,
        action: str,
        target: Optional[GraspTarget],
        secondary: Optional[GraspTarget],
        destination_zone: str = "",
        destination_pose_mm: Optional[List[float]] = None,
        release_mode: str = "force_pull",
        constraints: Optional[Dict[str, Any]] = None,
        enable_closed_loop_refine: bool = True,
    ) -> None:
        def _worker():
            if not self.act_task.wait_for_server(timeout_sec=2.0):
                self.log("ERROR", "/cobot2/execute_task 액션 서버가 응답하지 않습니다.")
                return
            goal = self._ExecuteTask.Goal()
            spec = goal.goal
            spec.task_id = task_id
            spec.action = action
            spec.release_mode = release_mode
            spec.enable_closed_loop_refine = bool(enable_closed_loop_refine)
            now_msg = self.node.get_clock().now().to_msg()
            if target is not None:
                spec.target = target_to_grasp_msg(target, stamp_msg=now_msg)
            if secondary is not None:
                spec.has_secondary_target = True
                spec.secondary_target = target_to_grasp_msg(secondary, stamp_msg=now_msg)
            if destination_zone:
                spec.destination_zone = destination_zone
            if destination_pose_mm is not None and len(destination_pose_mm) >= 6:
                spec.has_destination_pose = True
                spec.destination_pose.header.frame_id = "base_link"
                spec.destination_pose.header.stamp = now_msg
                pos_m, quat = doosan_pose_to_pos_quat(destination_pose_mm)
                spec.destination_pose.pose.position.x, spec.destination_pose.pose.position.y, spec.destination_pose.pose.position.z = pos_m
                spec.destination_pose.pose.orientation.x, spec.destination_pose.pose.orientation.y, spec.destination_pose.pose.orientation.z, spec.destination_pose.pose.orientation.w = quat
            if constraints:
                spec.grip_force_n = float(constraints.get("grip_force_n", 0.0))
                spec.speed_m_s = float(constraints.get("travel_speed_mm_s", 0.0)) * 0.001
                spec.safety_max_force_n = float(constraints.get("safety_max_force_n", 0.0))
                spec.grip_depth_m = float(constraints.get("grip_depth_mm", 0.0)) * 0.001
                spec.touch_force_n = float(constraints.get("touch_force_n", 0.0))

            def _on_fb(fb_msg):
                fb = fb_msg.feedback
                cat = "FORCE" if "force" in fb.step_label.lower() else "PHASE"
                self.log(cat, f"[{fb.phase} {fb.progress * 100:3.0f}%] {fb.step_label} | {fb.message}")

            send_fut = self.act_task.send_goal_async(goal, feedback_callback=_on_fb)
            while not send_fut.done():
                time.sleep(0.02)
            gh = send_fut.result()
            if gh is None or not gh.accepted:
                self.log("WARN", f"태스크({action})가 거절되었습니다 (현재 다른 동작 실행 중).")
                return
            with self.lock:
                self._active_task_gh = gh
            res_fut = gh.get_result_async()
            while not res_fut.done():
                time.sleep(0.05)
            with self.lock:
                self._active_task_gh = None
            res = res_fut.result().result
            cat = "OK" if res.status == "SUCCEEDED" else ("WARN" if res.status == "CANCELED" else "ERROR")
            bag_txt = f" | bag={res.bag_path}" if res.bag_path else ""
            self.log(cat, f"TASK {action} -> {res.status} [{res.phase}] {res.message}{bag_txt}")

        threading.Thread(target=_worker, daemon=True).start()

    def is_robot_busy(self) -> bool:
        with self.lock:
            return bool(self._manual_in_flight or self._active_manual_gh is not None or self.latest_telemetry.get("busy"))

    def send_manual_command(self, payload: Dict[str, Any], *, drop_if_busy: bool = False) -> None:
        kind = str(payload.get("kind", "")).lower()
        if kind == "stop":
            self.send_stop()
            return
        with self.lock:
            if drop_if_busy and (
                self._manual_in_flight or self._active_manual_gh is not None or self.latest_telemetry.get("busy")
            ):
                return
            self._manual_in_flight = True
            my_token = getattr(self, "_manual_token", 0) + 1
            self._manual_token = my_token

        def _worker():
            try:
                if not self.act_manual.wait_for_server(timeout_sec=1.5):
                    self.log("ERROR", "/cobot2/manual_move 액션 서버가 응답하지 않습니다.")
                    return
                goal = self._ManualMove.Goal()
                goal.force_guard = bool(payload.get("force_guard", True))
                goal.ignore_bounds = bool(payload.get("ignore_bounds", False))
                goal.frame_id = str(payload.get("frame_id", "base_link"))
                if kind == "lookout":
                    goal.command_type = "lookout"
                elif kind == "jog_pose":
                    goal.command_type = "jog"
                    raw_d = payload.get("delta_mm", [0.0, 0.0, 0.0])
                    goal.delta_xyz_m = [float(raw_d[0]) * 0.001, float(raw_d[1]) * 0.001, float(raw_d[2]) * 0.001]
                    if "delta_deg" in payload:
                        drpy = payload["delta_deg"]
                    elif len(raw_d) >= 6:
                        drpy = raw_d[3:6]
                    else:
                        drpy = [0.0, 0.0, 0.0]
                    goal.delta_rpy_deg = [float(drpy[0]), float(drpy[1]), float(drpy[2])]
                    goal.speed_m_s = float(payload.get("speed_mm_s", 35.0)) * 0.001
                elif kind == "jog_joint":
                    goal.command_type = "jog_joint"
                    goal.target_joints_deg = [float(v) for v in payload.get("delta_deg", [0.0] * 6)]
                elif kind in ("move_pose", "move_above_point"):
                    goal.command_type = kind
                    goal.target_pose.header.frame_id = "base_link"
                    if kind == "move_pose":
                        p = payload.get("pose_mm", [400.0, 0.0, 300.0, 0.0, 180.0, 0.0])
                        pos_m, quat = doosan_pose_to_pos_quat(p)
                        goal.target_pose.pose.position.x, goal.target_pose.pose.position.y, goal.target_pose.pose.position.z = pos_m
                        goal.target_pose.pose.orientation.x, goal.target_pose.pose.orientation.y, goal.target_pose.pose.orientation.z, goal.target_pose.pose.orientation.w = quat
                    else:
                        pt = payload.get("point_mm") or payload.get("base_mm") or [400.0, 0.0, 150.0]
                        z_off = payload.get("z_offset_mm", payload.get("clearance_mm", 80.0))
                        goal.target_pose.pose.position.x = float(pt[0]) * 0.001
                        goal.target_pose.pose.position.y = float(pt[1]) * 0.001
                        goal.target_pose.pose.position.z = float(pt[2]) * 0.001
                        goal.above_offset_m = float(z_off) * 0.001
                    goal.speed_m_s = float(payload.get("speed_mm_s", 35.0)) * 0.001
                elif kind == "move_gripper":
                    goal.command_type = "move_gripper"
                    goal.gripper_width_m = float(payload.get("width_mm", 80.0)) * 0.001
                    goal.gripper_force_n = float(payload.get("force_n", 15.0))
                else:
                    self.log("WARN", f"지원하지 않는 수동 명령: {kind}")
                    return

                send_fut = self.act_manual.send_goal_async(goal)
                t_send = time.monotonic()
                while not send_fut.done():
                    if time.monotonic() - t_send > 5.0:
                        self.log("WARN", f"[수동:{kind}] 액션 수락 응답 시간 초과(5s) — 상태를 해제합니다.")
                        return
                    time.sleep(0.02)
                gh = send_fut.result()
                if gh is None or not gh.accepted:
                    if not drop_if_busy:
                        self.log("WARN", f"수동 명령({kind}) 거절됨 (동작 중).")
                    return
                with self.lock:
                    self._active_manual_gh = gh
                res_fut = gh.get_result_async()
                t_res = time.monotonic()
                while not res_fut.done():
                    if time.monotonic() - t_res > 25.0:
                        try:
                            gh.cancel_goal_async()
                        except Exception:
                            pass
                        self.log("WARN", f"[수동:{kind}] 완료 응답 시간 초과(25s) — 자동 취소 및 잠금 해제.")
                        return
                    time.sleep(0.04)
                res_wrap = res_fut.result()
                if res_wrap is None or res_wrap.result is None:
                    self.log("WARN", f"[수동:{kind}] 빈 결과 수신")
                    return
                res = res_wrap.result
                self.log("MANUAL" if res.success else "ERROR", f"[수동:{kind}] {res.message}")
            finally:
                with self.lock:
                    if getattr(self, "_manual_token", 0) == my_token:
                        self._active_manual_gh = None
                        self._manual_in_flight = False

        threading.Thread(target=_worker, daemon=True).start()

    def send_runtime_config(self, cfg_dict: Dict[str, Any]) -> None:
        """Apply live constraints via canonical ROS 2 `SetParameters` service."""
        def _worker():
            if not self.srv_set_params.wait_for_service(timeout_sec=1.5):
                self.log("ERROR", "/cobot2_task_executor/set_parameters 서비스가 응답하지 않습니다.")
                return
            params = []
            mapping = {
                "safety_max_force_n": ("safety_max_force_n", 1.0),
                "grip_force_n": ("grip_force_n", 1.0),
                "touch_force_n": ("touch_force_n", 1.0),
                "grip_depth_mm": ("grip_depth_m", 0.001),
                "travel_speed_mm_s": ("travel_speed_m_s", 0.001),
                "descend_speed_mm_s": ("descend_speed_m_s", 0.001),
                "transit_gripper_width_mm": ("transit_gripper_width_m", 0.001),
                "pre_grasp_distance_mm": ("pre_grasp_distance_m", 0.001),
            }
            for k, v in cfg_dict.items():
                if k in mapping:
                    pname, scale = mapping[k]
                    p = self._RosParam()
                    p.name = pname
                    p.value = self._ParamValue(type=self._ParamType.PARAMETER_DOUBLE, double_value=float(v) * scale)
                    params.append(p)
                    if k == "safety_max_force_n":
                        self.safety_max_force_n = float(v)
                elif k in ("manual_force_guard", "enable_closed_loop_refine"):
                    p = self._RosParam()
                    p.name = k
                    p.value = self._ParamValue(type=self._ParamType.PARAMETER_BOOL, bool_value=bool(v))
                    params.append(p)
            req = self._SetParameters.Request(parameters=params)
            fut = self.srv_set_params.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 3.0:
                time.sleep(0.02)
            if fut.done() and fut.result() is not None:
                ok = all(r.successful for r in fut.result().results)
                self.log("OK" if ok else "ERROR", f"ROS 2 Dynamic Parameters 적용 {'완료' if ok else '일부 실패'}: {cfg_dict}")

        threading.Thread(target=_worker, daemon=True).start()

    def send_stop(self) -> None:
        with self.lock:
            t_gh = self._active_task_gh
            m_gh = self._active_manual_gh
        if t_gh is not None:
            t_gh.cancel_goal_async()
        if m_gh is not None:
            m_gh.cancel_goal_async()
        self.log("WARN", "비상 정지(Action Cancel / Fail-Hold) 요청 전송!")

    def send_confirm(self) -> None:
        self.call_trigger_async(self.srv_confirm, "핸드오버 수령 확인")

    def call_trigger_async(self, client, title: str) -> None:
        def _worker():
            if not client.wait_for_service(timeout_sec=1.5):
                self.log("ERROR", f"{title}: 서비스가 응답하지 않습니다.")
                return
            fut = client.call_async(self._Trigger.Request())
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 20.0:
                time.sleep(0.05)
            if fut.done() and fut.result() is not None:
                res = fut.result()
                self.log("OK" if res.success else "ERROR", f"{title}: {res.message}")
            else:
                self.log("ERROR", f"{title}: 시간 초과")

        threading.Thread(target=_worker, daemon=True).start()

    def reset_peak_force(self) -> None:
        with self.lock:
            self.peak_force_n = 0.0

    def get_camera_fps(self) -> Tuple[float, float]:
        def _fps(ts: Deque[float]) -> float:
            if len(ts) < 2:
                return 0.0
            span = ts[-1] - ts[0]
            return (len(ts) - 1) / span if span > 1e-3 else 0.0

        with self.lock:
            return _fps(self._rgb_times), _fps(self._overlay_times)

    def shutdown(self) -> None:
        try:
            self._executor.shutdown()
            self.node.destroy_node()
            self._rclpy.try_shutdown()
        except Exception:
            pass
