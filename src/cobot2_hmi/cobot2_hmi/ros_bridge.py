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
from dataclasses import dataclass
import math
import queue
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from cobot2_control.m0609_arm import doosan_pose_to_pos_quat
from cobot2_control.robot_tasks import GraspTarget
from cobot2_control.task_executor_node import grasp_msg_to_target, target_to_grasp_msg


@dataclass(frozen=True)
class Pixel3DResult:
    """Typed response from `/cobot2/query_point_3d`."""

    ok: bool
    base_mm: Optional[Tuple[float, float, float]] = None
    camera_mm: Optional[Tuple[float, float, float]] = None


@dataclass(frozen=True)
class RuntimeParamUpdate:
    """Typed runtime parameter / constraint bundle for `SetParameters` and `ExecuteTask`.

    Fields left as `None` are omitted from `SetParameters` or sent as `0.0` in `ExecuteTask`
    so `task_executor_node` keeps its active Dynamic Parameter values as the single source of truth.
    """

    safety_max_force_n: Optional[float] = None
    touch_force_n: Optional[float] = None
    grip_force_n: Optional[float] = None
    grip_depth_mm: Optional[float] = None
    travel_speed_mm_s: Optional[float] = None
    descend_speed_mm_s: Optional[float] = None
    transit_gripper_width_mm: Optional[float] = None
    pre_grasp_distance_mm: Optional[float] = None
    manual_force_guard: Optional[bool] = None
    enable_closed_loop_refine: Optional[bool] = None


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
        from rcl_interfaces.srv import GetParameters, SetParameters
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
        self._GetParameters = GetParameters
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
        self._estimate_in_flight: int = 0
        self._estimate_timeout_s: float = 10.0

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
        self.srv_get_params = self.node.create_client(
            GetParameters, "/cobot2_task_executor/get_parameters", callback_group=self.cb
        )
        self.srv_set_params = self.node.create_client(
            SetParameters, "/cobot2_task_executor/set_parameters", callback_group=self.cb
        )
        self.srv_get_est_params = self.node.create_client(
            GetParameters, "/cobot2_grasp_estimator/get_parameters", callback_group=self.cb
        )
        self.srv_set_est_params = self.node.create_client(
            SetParameters, "/cobot2_grasp_estimator/set_parameters", callback_group=self.cb
        )
        self.srv_estop = self.node.create_client(Trigger, "/cobot2/emergency_stop", callback_group=self.cb)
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
        try:  # 창을 닫은 뒤에도 ~/.ros/log 파일에서 전체 HMI 로그를 추적할 수 있도록 기록
            self.node.get_logger().info(f"[{category.upper()}] {text}")
        except Exception:
            pass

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
            "tcp_quat_xyzw": [
                float(msg.tcp_pose.orientation.x),
                float(msg.tcp_pose.orientation.y),
                float(msg.tcp_pose.orientation.z),
                float(msg.tcp_pose.orientation.w),
            ],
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

    @property
    def estimate_busy(self) -> bool:
        with self.lock:
            return self._estimate_in_flight > 0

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
            with self.lock:
                self._estimate_in_flight += 1
            try:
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
                while not fut.done() and time.monotonic() - t0 < self._estimate_timeout_s:
                    time.sleep(0.02)
                dt_ms = (time.monotonic() - t0) * 1000.0
                if fut.done() and fut.result() is not None:
                    res = fut.result()
                    if not res.success:
                        self.log("WARN", f"EstimateGrasp ({dt_ms:.0f} ms): {res.message}")
                    else:
                        self.log("PERCEPT", f"EstimateGrasp 완료 ({dt_ms:.0f} ms)")
                else:
                    self.log("WARN", f"EstimateGrasp 응답 대기 초과 ({self._estimate_timeout_s:.1f} s)")
            finally:
                with self.lock:
                    self._estimate_in_flight = max(0, self._estimate_in_flight - 1)

        threading.Thread(target=_worker, daemon=True).start()

    def send_surface_press_click(
        self,
        u: int,
        v: int,
        *,
        slot: str = "primary",
        label: str = "button",
    ) -> None:
        """Estimate wall/slanted button press target via RANSAC+PCA surface normal (`mode=surface_press`)."""
        def _worker():
            with self.lock:
                self._estimate_in_flight += 1
            try:
                if not self.srv_estimate.wait_for_service(timeout_sec=1.5):
                    self.log("ERROR", "/cobot2/estimate_grasp 서비스가 응답하지 않습니다.")
                    return
                req = self._EstimateGrasp.Request()
                req.mode = "surface_press"
                req.role = slot
                req.label = label or "button"
                req.u = int(u)
                req.v = int(v)
                fut = self.srv_estimate.call_async(req)
                t0 = time.monotonic()
                while not fut.done() and time.monotonic() - t0 < self._estimate_timeout_s:
                    time.sleep(0.02)
                dt_ms = (time.monotonic() - t0) * 1000.0
                if fut.done() and fut.result() is not None:
                    res = fut.result()
                    self.log("PERCEPT" if res.success else "WARN", f"SurfacePress ({dt_ms:.0f} ms): {res.message}")
                else:
                    self.log("WARN", f"SurfacePress 응답 대기 초과 ({self._estimate_timeout_s:.1f} s)")
            finally:
                with self.lock:
                    self._estimate_in_flight = max(0, self._estimate_in_flight - 1)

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

    def query_pixel_3d(self, u: int, v: int, callback: Callable[[Pixel3DResult], None]) -> None:
        def _worker():
            if not self.srv_query_3d.wait_for_service(timeout_sec=1.5):
                callback(Pixel3DResult(ok=False))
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
                callback(
                    Pixel3DResult(
                        ok=True,
                        base_mm=(round(pb.x * 1000.0, 2), round(pb.y * 1000.0, 2), round(pb.z * 1000.0, 2)),
                        camera_mm=(round(pc.x * 1000.0, 2), round(pc.y * 1000.0, 2), round(pc.z * 1000.0, 2)),
                    )
                )
            else:
                callback(Pixel3DResult(ok=False))

        threading.Thread(target=_worker, daemon=True).start()

    def send_task_goal(
        self,
        *,
        task_id: str,
        action: str,
        target: Optional[GraspTarget],
        secondary: Optional[GraspTarget],
        destination_zone: str = "",
        destination_pose_mm: Optional[Sequence[float]] = None,
        release_mode: str = "hybrid",
        constraints: Optional[RuntimeParamUpdate] = None,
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
                pos_m, quat = doosan_pose_to_pos_quat(list(destination_pose_mm))
                spec.destination_pose.pose.position.x, spec.destination_pose.pose.position.y, spec.destination_pose.pose.position.z = pos_m
                spec.destination_pose.pose.orientation.x, spec.destination_pose.pose.orientation.y, spec.destination_pose.pose.orientation.z, spec.destination_pose.pose.orientation.w = quat
            if constraints is not None:
                spec.grip_force_n = float(constraints.grip_force_n or 0.0)
                spec.speed_m_s = float(constraints.travel_speed_mm_s or 0.0) * 0.001
                spec.safety_max_force_n = float(constraints.safety_max_force_n or 0.0)
                spec.grip_depth_m = float(constraints.grip_depth_mm or 0.0) * 0.001
                spec.touch_force_n = float(constraints.touch_force_n or 0.0)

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

    def _dispatch_manual_goal(
        self,
        label: str,
        build_goal: Callable[[Any], None],
        *,
        drop_if_busy: bool = False,
    ) -> None:
        """Thread-safe dispatcher for `/cobot2/manual_move` with timeout & token-gated lock release."""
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
                build_goal(goal)

                send_fut = self.act_manual.send_goal_async(goal)
                t_send = time.monotonic()
                while not send_fut.done():
                    if time.monotonic() - t_send > 5.0:
                        self.log("WARN", f"[수동:{label}] 액션 수락 응답 시간 초과(5s) — 상태를 해제합니다.")
                        return
                    time.sleep(0.02)
                gh = send_fut.result()
                if gh is None or not gh.accepted:
                    if not drop_if_busy:
                        self.log("WARN", f"수동 명령({label}) 거절됨 (동작 중).")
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
                        self.log("WARN", f"[수동:{label}] 완료 응답 시간 초과(25s) — 자동 취소 및 잠금 해제.")
                        return
                    time.sleep(0.04)
                res_wrap = res_fut.result()
                if res_wrap is None or res_wrap.result is None:
                    self.log("WARN", f"[수동:{label}] 빈 결과 수신")
                    return
                res = res_wrap.result
                self.log("MANUAL" if res.success else "ERROR", f"[수동:{label}] {res.message}")
            finally:
                with self.lock:
                    if getattr(self, "_manual_token", 0) == my_token:
                        self._active_manual_gh = None
                        self._manual_in_flight = False

        threading.Thread(target=_worker, daemon=True).start()

    def send_lookout(self, *, force_guard: bool = True, ignore_bounds: bool = False) -> None:
        def _build(goal) -> None:
            goal.command_type = "lookout"
            goal.frame_id = "base_link"
            goal.force_guard = bool(force_guard)
            goal.ignore_bounds = bool(ignore_bounds)

        self._dispatch_manual_goal("lookout", _build)

    def send_jog_pose(
        self,
        delta_mm: Sequence[float],
        delta_deg: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        frame_id: str = "base_link",
        speed_mm_s: Optional[float] = None,
        force_guard: bool = True,
        ignore_bounds: bool = False,
        drop_if_busy: bool = False,
    ) -> None:
        # speed_mm_s=None -> 0.0 so task_executor_node Dynamic Parameters stay the single source of truth
        d_lin = [float(delta_mm[0]) * 0.001, float(delta_mm[1]) * 0.001, float(delta_mm[2]) * 0.001]
        d_rot = [float(delta_deg[0]), float(delta_deg[1]), float(delta_deg[2])]

        def _build(goal) -> None:
            goal.command_type = "jog"
            goal.frame_id = str(frame_id)
            goal.delta_xyz_m = d_lin
            goal.delta_rpy_deg = d_rot
            goal.speed_m_s = float(speed_mm_s) * 0.001 if speed_mm_s is not None else 0.0
            goal.force_guard = bool(force_guard)
            goal.ignore_bounds = bool(ignore_bounds)

        self._dispatch_manual_goal("jog_pose", _build, drop_if_busy=drop_if_busy)

    def send_jog_joint(
        self,
        delta_deg: Sequence[float],
        *,
        joint_speed_deg_s: Optional[float] = None,
        force_guard: bool = True,
        ignore_bounds: bool = False,
        drop_if_busy: bool = False,
    ) -> None:
        joints = [float(v) for v in delta_deg[:6]]

        def _build(goal) -> None:
            goal.command_type = "jog_joint"
            goal.frame_id = "base_link"
            goal.target_joints_deg = joints
            goal.joint_speed_deg_s = float(joint_speed_deg_s) if joint_speed_deg_s is not None else 0.0
            goal.force_guard = bool(force_guard)
            goal.ignore_bounds = bool(ignore_bounds)

        self._dispatch_manual_goal("jog_joint", _build, drop_if_busy=drop_if_busy)

    def send_move_joints(
        self,
        joints_deg: Sequence[float],
        *,
        joint_speed_deg_s: Optional[float] = None,
        force_guard: bool = True,
        ignore_bounds: bool = False,
        drop_if_busy: bool = False,
    ) -> None:
        """절대 관절 각도 `[j1..j6]`(deg)로 이동합니다 (`ManualMove` `move_joints`)."""
        joints = [float(v) for v in joints_deg[:6]]

        def _build(goal) -> None:
            goal.command_type = "move_joints"
            goal.frame_id = "base_link"
            goal.target_joints_deg = joints
            goal.joint_speed_deg_s = float(joint_speed_deg_s) if joint_speed_deg_s is not None else 0.0
            goal.force_guard = bool(force_guard)
            goal.ignore_bounds = bool(ignore_bounds)

        self._dispatch_manual_goal("move_joints", _build, drop_if_busy=drop_if_busy)

    def send_move_pose(
        self,
        pose_mm: Sequence[float],
        *,
        speed_mm_s: Optional[float] = None,
        force_guard: bool = True,
        ignore_bounds: bool = False,
    ) -> None:
        pos_m, quat = doosan_pose_to_pos_quat(list(pose_mm))

        def _build(goal) -> None:
            goal.command_type = "move_pose"
            goal.frame_id = "base_link"
            goal.target_pose.header.frame_id = "base_link"
            goal.target_pose.pose.position.x, goal.target_pose.pose.position.y, goal.target_pose.pose.position.z = pos_m
            (
                goal.target_pose.pose.orientation.x,
                goal.target_pose.pose.orientation.y,
                goal.target_pose.pose.orientation.z,
                goal.target_pose.pose.orientation.w,
            ) = quat
            goal.speed_m_s = float(speed_mm_s) * 0.001 if speed_mm_s is not None else 0.0
            goal.force_guard = bool(force_guard)
            goal.ignore_bounds = bool(ignore_bounds)

        self._dispatch_manual_goal("move_pose", _build)

    def send_move_above_point(
        self,
        point_mm: Sequence[float],
        *,
        z_offset_mm: float = 80.0,
        speed_mm_s: Optional[float] = None,
        force_guard: bool = True,
        ignore_bounds: bool = False,
    ) -> None:
        pt = (float(point_mm[0]) * 0.001, float(point_mm[1]) * 0.001, float(point_mm[2]) * 0.001)

        def _build(goal) -> None:
            goal.command_type = "move_above_point"
            goal.frame_id = "base_link"
            goal.target_pose.header.frame_id = "base_link"
            goal.target_pose.pose.position.x, goal.target_pose.pose.position.y, goal.target_pose.pose.position.z = pt
            goal.above_offset_m = float(z_offset_mm) * 0.001
            goal.speed_m_s = float(speed_mm_s) * 0.001 if speed_mm_s is not None else 0.0
            goal.force_guard = bool(force_guard)
            goal.ignore_bounds = bool(ignore_bounds)

        self._dispatch_manual_goal("move_above_point", _build)

    def send_move_gripper(
        self,
        width_mm: float,
        *,
        force_n: Optional[float] = None,
        force_guard: bool = True,
    ) -> None:
        # force_n=None -> 0.0 so task_executor_node grip_force_n Dynamic Parameter is inherited
        def _build(goal) -> None:
            goal.command_type = "move_gripper"
            goal.frame_id = "base_link"
            goal.gripper_width_m = float(width_mm) * 0.001
            goal.gripper_force_n = float(force_n) if force_n is not None else 0.0
            goal.force_guard = bool(force_guard)

        self._dispatch_manual_goal("move_gripper", _build)

    def send_runtime_config(self, update: RuntimeParamUpdate) -> None:
        """Apply live constraints via canonical ROS 2 `SetParameters` service."""
        def _worker():
            if not self.srv_set_params.wait_for_service(timeout_sec=1.5):
                self.log("ERROR", "/cobot2_task_executor/set_parameters 서비스가 응답하지 않습니다.")
                return
            params = []
            applied: Dict[str, Any] = {}
            double_fields = (
                ("safety_max_force_n", update.safety_max_force_n, "safety_max_force_n", 1.0),
                ("grip_force_n", update.grip_force_n, "grip_force_n", 1.0),
                ("touch_force_n", update.touch_force_n, "touch_force_n", 1.0),
                ("grip_depth_mm", update.grip_depth_mm, "grip_depth_m", 0.001),
                ("travel_speed_mm_s", update.travel_speed_mm_s, "travel_speed_m_s", 0.001),
                ("descend_speed_mm_s", update.descend_speed_mm_s, "descend_speed_m_s", 0.001),
                ("transit_gripper_width_mm", update.transit_gripper_width_mm, "transit_gripper_width_m", 0.001),
                ("pre_grasp_distance_mm", update.pre_grasp_distance_mm, "pre_grasp_distance_m", 0.001),
            )
            for key, val, pname, scale in double_fields:
                if val is None:
                    continue
                p = self._RosParam()
                p.name = pname
                p.value = self._ParamValue(type=self._ParamType.PARAMETER_DOUBLE, double_value=float(val) * scale)
                params.append(p)
                applied[key] = float(val)
                if key == "safety_max_force_n":
                    self.safety_max_force_n = float(val)
            for key, val in (
                ("manual_force_guard", update.manual_force_guard),
                ("enable_closed_loop_refine", update.enable_closed_loop_refine),
            ):
                if val is None:
                    continue
                p = self._RosParam()
                p.name = key
                p.value = self._ParamValue(type=self._ParamType.PARAMETER_BOOL, bool_value=bool(val))
                params.append(p)
                applied[key] = bool(val)
            if not params:
                return
            req = self._SetParameters.Request(parameters=params)
            fut = self.srv_set_params.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 3.0:
                time.sleep(0.02)
            if fut.done() and fut.result() is not None:
                ok = all(r.successful for r in fut.result().results)
                self.log("OK" if ok else "ERROR", f"ROS 2 Dynamic Parameters 적용 {'완료' if ok else '일부 실패'}: {applied}")

        threading.Thread(target=_worker, daemon=True).start()

    def send_estimator_config(
        self,
        *,
        grasp_algorithm: Optional[str] = None,
        sampling_mode: Optional[str] = None,
        max_approach_z: Optional[float] = None,
    ) -> None:
        """Apply live 6-DoF perception Dynamic Parameters to `/cobot2_grasp_estimator`."""
        def _worker():
            if not self.srv_set_est_params.wait_for_service(timeout_sec=1.5):
                self.log("ERROR", "/cobot2_grasp_estimator/set_parameters 서비스가 응답하지 않습니다.")
                return
            params = []
            applied: Dict[str, Any] = {}
            if grasp_algorithm is not None:
                p = self._RosParam()
                p.name = "grasp_algorithm"
                p.value = self._ParamValue(type=self._ParamType.PARAMETER_STRING, string_value=str(grasp_algorithm))
                params.append(p)
                applied["grasp_algorithm"] = str(grasp_algorithm)
            if sampling_mode is not None:
                p = self._RosParam()
                p.name = "grasp_6dof_sampling_mode"
                p.value = self._ParamValue(type=self._ParamType.PARAMETER_STRING, string_value=str(sampling_mode))
                params.append(p)
                applied["grasp_6dof_sampling_mode"] = str(sampling_mode)
            if max_approach_z is not None:
                p = self._RosParam()
                p.name = "grasp_6dof_max_approach_z"
                p.value = self._ParamValue(type=self._ParamType.PARAMETER_DOUBLE, double_value=float(max_approach_z))
                params.append(p)
                applied["grasp_6dof_max_approach_z"] = float(max_approach_z)
            if not params:
                return
            req = self._SetParameters.Request(parameters=params)
            fut = self.srv_set_est_params.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 3.0:
                time.sleep(0.02)
            if fut.done() and fut.result() is not None:
                ok = all(r.successful for r in fut.result().results)
                self.log("OK" if ok else "ERROR", f"인식 파라미터 적용 {'완료' if ok else '실패'}: {applied}")

        threading.Thread(target=_worker, daemon=True).start()

    def fetch_estimator_config(
        self,
        callback: Callable[[Optional[Dict[str, Any]]], None],
        *,
        timeout_sec: float = 2.0,
    ) -> None:
        """Query live 6-DoF perception Dynamic Parameters from `/cobot2_grasp_estimator/get_parameters`."""
        names = ["grasp_algorithm", "grasp_6dof_sampling_mode", "grasp_6dof_max_approach_z"]

        def _worker():
            if not self.srv_get_est_params.wait_for_service(timeout_sec=timeout_sec):
                callback(None)
                return
            req = self._GetParameters.Request(names=names)
            fut = self.srv_get_est_params.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < timeout_sec:
                time.sleep(0.02)
            if not fut.done() or fut.result() is None:
                callback(None)
                return
            vals = fut.result().values
            if len(vals) < 3:
                callback(None)
                return
            out: Dict[str, Any] = {}
            if vals[0].type == self._ParamType.PARAMETER_STRING:
                out["grasp_algorithm"] = str(vals[0].string_value)
            if vals[1].type == self._ParamType.PARAMETER_STRING:
                out["grasp_6dof_sampling_mode"] = str(vals[1].string_value)
            if vals[2].type == self._ParamType.PARAMETER_DOUBLE:
                out["grasp_6dof_max_approach_z"] = float(vals[2].double_value)
            callback(out)

        threading.Thread(target=_worker, daemon=True).start()

    def fetch_runtime_config(
        self,
        callback: Callable[[Optional[RuntimeParamUpdate]], None],
        *,
        timeout_sec: float = 2.0,
    ) -> None:
        """Query live Dynamic Parameters from `/cobot2_task_executor/get_parameters` (non-blocking)."""
        double_specs = (
            ("safety_max_force_n", "safety_max_force_n", 1.0),
            ("grip_force_n", "grip_force_n", 1.0),
            ("touch_force_n", "touch_force_n", 1.0),
            ("grip_depth_mm", "grip_depth_m", 0.001),
            ("travel_speed_mm_s", "travel_speed_m_s", 0.001),
            ("descend_speed_mm_s", "descend_speed_m_s", 0.001),
            ("transit_gripper_width_mm", "transit_gripper_width_m", 0.001),
            ("pre_grasp_distance_mm", "pre_grasp_distance_m", 0.001),
        )
        bool_specs = (
            ("manual_force_guard", "manual_force_guard"),
            ("enable_closed_loop_refine", "enable_closed_loop_refine"),
        )
        req_names = [pname for _, pname, _ in double_specs] + [pname for _, pname in bool_specs]

        def _worker():
            if not self.srv_get_params.wait_for_service(timeout_sec=timeout_sec):
                callback(None)
                return
            req = self._GetParameters.Request(names=req_names)
            fut = self.srv_get_params.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < timeout_sec:
                time.sleep(0.02)
            if not fut.done() or fut.result() is None:
                callback(None)
                return
            vals = fut.result().values
            if len(vals) != len(req_names):
                callback(None)
                return
            kwargs: Dict[str, Any] = {}
            n_dbl = len(double_specs)
            for idx, (field_key, _pname, scale) in enumerate(double_specs):
                pv = vals[idx]
                if pv.type == self._ParamType.PARAMETER_DOUBLE:
                    kwargs[field_key] = round(float(pv.double_value) / scale, 1)
                elif pv.type == self._ParamType.PARAMETER_INTEGER:
                    kwargs[field_key] = round(float(pv.integer_value) / scale, 1)
            for idx, (field_key, _pname) in enumerate(bool_specs):
                pv = vals[n_dbl + idx]
                if pv.type == self._ParamType.PARAMETER_BOOL:
                    kwargs[field_key] = bool(pv.bool_value)
            if not kwargs:
                callback(None)
                return
            upd = RuntimeParamUpdate(**kwargs)
            if upd.safety_max_force_n is not None:
                self.safety_max_force_n = float(upd.safety_max_force_n)
            callback(upd)

        threading.Thread(target=_worker, daemon=True).start()

    def send_stop(self) -> None:
        with self.lock:
            t_gh = self._active_task_gh
            m_gh = self._active_manual_gh
        # 1) 실행 중인 Action/Service(복구 포함) 종류와 무관하게 직통 비상정지 서비스 호출
        def _call_estop():
            if not self.srv_estop.wait_for_service(timeout_sec=1.0):
                self.log("WARN", "/cobot2/emergency_stop 서비스 응답 없음 (Action Cancel만 시도)")
                return
            fut = self.srv_estop.call_async(self._Trigger.Request())
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 2.0:
                time.sleep(0.02)
            if fut.done() and fut.result() is not None:
                res = fut.result()
                self.log("WARN" if res.success else "ERROR", f"비상 정지 응답: {res.message}")

        threading.Thread(target=_call_estop, daemon=True).start()
        # 2) 추적 중인 Action Goal도 표준 Cancel 요청 전송
        if t_gh is not None:
            t_gh.cancel_goal_async()
        if m_gh is not None:
            m_gh.cancel_goal_async()
        self.log("WARN", "비상 정지(직통 /cobot2/emergency_stop + Action Cancel) 요청 전송!")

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

    def fetch_zones_config_path(self, callback: Callable[[str], None], *, timeout_sec: float = 5.0) -> None:
        """실행 중인 task_executor가 사용하는 zones 설정 파일 경로를 조회합니다 (비차단)."""

        def _worker():
            if not self.srv_get_params.wait_for_service(timeout_sec=timeout_sec):
                return
            fut = self.srv_get_params.call_async(self._GetParameters.Request(names=["zones_config"]))
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < timeout_sec:
                time.sleep(0.02)
            if fut.done() and fut.result() is not None and fut.result().values:
                callback(str(fut.result().values[0].string_value))

        threading.Thread(target=_worker, daemon=True).start()

    def get_camera_fps(self) -> Tuple[float, float]:
        def _fps(ts: Deque[float]) -> float:
            if len(ts) < 2 or time.monotonic() - ts[-1] > 1.0:
                return 0.0  # 영상 수신이 끊기면 이전 FPS를 유지하지 않고 0.0으로 표시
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
