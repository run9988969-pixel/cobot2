#!/usr/bin/env python3
"""Canonical ROS 2 Part 3 task execution & manual control node (`cobot2_task_executor`).

Interfaces (100% typed `cobot2_msgs`, zero JSON-over-String topics):
  Action Servers:
    - `/cobot2/execute_task` (`cobot2_msgs/action/ExecuteTask`) — long-running task execution with live feedback & cancel
    - `/cobot2/manual_move`  (`cobot2_msgs/action/ManualMove`)  — jog, move_pose, move_above_point, move_joints, move_gripper, lookout
  Service Clients:
    - `/cobot2/refine_grasp` (`cobot2_msgs/srv/RefineGrasp`)    — 2-step closed-loop (`Pre-grasp Look-again`) visual re-centering
  Published Topics:
    - `/cobot2/telemetry`    (`cobot2_msgs/msg/ArmTelemetry`, 15 Hz)
  Subscribed Topics:
    - `/cobot2/primary_target` (`cobot2_msgs/msg/GraspTarget`)
    - `<namespace>/joint_states` (`sensor_msgs/msg/JointState`)
  Standard Trigger Services (`std_srvs/srv/Trigger`):
    - `/cobot2/confirm_handover`, `/cobot2/recover_place_down`, `/cobot2/recover_release`, `/cobot2/reset_tidy_slots`
  Dynamic Parameters (`rcl_interfaces/srv/SetParameters` / `GetParameters`):
    - `safety_max_force_n`, `grip_force_n`, `travel_speed_m_s`, `descend_speed_m_s`, `touch_force_n`,
      `grip_depth_m`, `manual_force_guard`, `enable_closed_loop_refine`, `transit_gripper_width_m`,
      `pre_grasp_distance_m`, `finger_margin_per_side_m`
"""

from __future__ import annotations

import argparse
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .bag_recorder import (
    BagRecorder,
    PROFILE_DEBUG,
    TaskEventPublisher,
    _TeeEpisodeRecorder,
    default_bag_root,
    make_episode_dir,
)
from .m0609_arm import (
    M0609Arm,
    R_LINK6_TO_RG2,
    doosan_pose_to_pos_quat,
    pos_quat_to_doosan_pose,
    rotation_matrix_to_doosan_zyz,
)
from .backends import create_rg2_adapter
from .executor import TaskExecutor
from .primitives import ArmStep, GripStep, ReachPose, TargetJoints, TargetPose
from .task_types import (
    Constraints,
    DestinationSpec,
    ExecutionEvent,
    GraspTarget,
    RefineResult,
    TaskCommand,
    TaskPhase,
    TaskResult,
    TaskStatus,
    load_zone_config,
    resolve_constraints,
)

try:
    import rclpy
    from cobot2_msgs.action import ExecuteTask, ManualMove
    from cobot2_msgs.msg import ArmTelemetry, GraspTarget as GraspTargetMsg
    from cobot2_msgs.srv import RefineGrasp
    from rcl_interfaces.msg import SetParametersResult
    from rclpy.action import ActionServer, CancelResponse, GoalResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import JointState
    from std_srvs.srv import Trigger
    _HAS_ROS2 = True
except ImportError:
    rclpy = None
    Node = object  # type: ignore[assignment,misc]
    SetParametersResult = Any  # type: ignore[assignment,misc]
    GoalResponse = Any  # type: ignore[assignment,misc]
    CancelResponse = Any  # type: ignore[assignment,misc]
    GraspTargetMsg = Any  # type: ignore[assignment,misc]
    JointState = Any  # type: ignore[assignment,misc]
    _HAS_ROS2 = False


_PHASE_PROGRESS: Dict[str, float] = {
    "PRECHECK": 0.05,
    "APPROACH": 0.25,
    "DESCEND": 0.45,
    "GRASP": 0.55,
    "LIFT": 0.65,
    "TRANSPORT": 0.78,
    "DELIVER": 0.86,
    "RELEASE": 0.92,
    "RETREAT": 0.98,
    "RECOVER": 0.95,
}


def compute_jog_target_pose(
    cur_pose_mm_deg: List[float],
    delta_xyz_mm: List[float],
    delta_rpy_deg: List[float],
    *,
    frame_id: str = "base_link",
) -> List[float]:
    """Compute gimbal-lock-free 6-DoF jog target pose `[x, y, z, rx, ry, rz]` (mm, Doosan ZYZ deg).

    - `frame_id == "tcp"` (or `"rg2"` / `"tool0"`):
        Translates & rotates in the physical RG2 gripper frame (`+Z` = finger approach direction,
        `+Y` = finger closing axis, `+X` = orthogonal). Right-multiplies `R_rg2_new = R_rg2 @ R_delta`.
    - `frame_id == "base_link"` (default):
        Translates along `base_link` X/Y/Z and rotates around `base_link` X/Y/Z (`R_new = R_delta @ R_cur`).
    """
    p_cur = np.asarray(cur_pose_mm_deg[:3], dtype=np.float64)
    cur_zyz = [float(v) for v in cur_pose_mm_deg[3:6]]
    d_xyz = np.asarray(delta_xyz_mm[:3], dtype=np.float64)
    d_rpy = [float(v) for v in delta_rpy_deg[:3]]

    R_cur = Rotation.from_euler("ZYZ", cur_zyz, degrees=True).as_matrix()
    has_rot = any(abs(v) > 1e-7 for v in d_rpy)
    R_delta = Rotation.from_euler("xyz", d_rpy, degrees=True).as_matrix() if has_rot else np.eye(3)

    f = (frame_id or "base_link").strip().lower()
    if f in ("tcp", "rg2", "tool", "tool0", "gripper"):
        R_rg2 = R_cur @ R_LINK6_TO_RG2
        p_new = p_cur + (R_rg2 @ d_xyz)
        if has_rot:
            R_rg2_new = R_rg2 @ R_delta
            R_tcp_new = R_rg2_new @ R_LINK6_TO_RG2.T
            new_zyz = list(rotation_matrix_to_doosan_zyz(R_tcp_new, cur_zyz))
        else:
            new_zyz = cur_zyz
    else:
        p_new = p_cur + d_xyz
        if has_rot:
            R_tcp_new = R_delta @ R_cur
            new_zyz = list(rotation_matrix_to_doosan_zyz(R_tcp_new, cur_zyz))
        else:
            new_zyz = cur_zyz

    return [float(p_new[0]), float(p_new[1]), float(p_new[2]), float(new_zyz[0]), float(new_zyz[1]), float(new_zyz[2])]


def grasp_msg_to_target(msg) -> GraspTarget:
    """Convert `cobot2_msgs.msg.GraspTarget` (SI meters/quat) to internal `GraspTarget`."""
    p = msg.grasp_pose.pose.position
    q = msg.grasp_pose.pose.orientation
    q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    quat = [q.x / q_norm, q.y / q_norm, q.z / q_norm, q.w / q_norm] if q_norm > 1e-6 else None
    yaw_deg = 0.0
    if quat is not None:
        R = Rotation.from_quat(quat).as_matrix()
        close_xy = R[:2, 1]
        if math.hypot(close_xy[0], close_xy[1]) > 1e-6:
            yaw_deg = math.degrees(math.atan2(float(close_xy[1]), float(close_xy[0])))
            yaw_deg = ((yaw_deg + 90.0) % 180.0) - 90.0
    return GraspTarget(
        grasp_ok=bool(msg.grasp_ok),
        reason=str(msg.reason),
        name=str(msg.name) or "object",
        stamp=time.time(),
        frame_id=str(msg.grasp_pose.header.frame_id or msg.header.frame_id or "base_link"),
        base_mm=[float(p.x) * 1000.0, float(p.y) * 1000.0, float(p.z) * 1000.0],
        quat_xyzw=quat,
        approach_distance_mm=float(msg.approach_distance_m) * 1000.0 if msg.approach_distance_m > 0.0 else 120.0,
        height_mm=float(msg.height_m) * 1000.0,
        width_mm=float(msg.width_m) * 1000.0,
        angle_deg=round(yaw_deg, 2),
        clearance_width_mm=float(msg.clearance_width_m) * 1000.0,
        side_mm=float(msg.side_obstacle_m) * 1000.0,
        score=float(msg.score),
        source=str(msg.source),
        recommended_force_n=float(msg.recommended_force_n) if msg.recommended_force_n > 0.0 else None,
        grasp_z_mm=float(msg.grasp_z_override_m) * 1000.0 if bool(msg.has_grasp_z_override) else None,
        collision_verified=bool(getattr(msg, "collision_verified", False)),
        open_width_mm=float(getattr(msg, "open_width_m", 0.0)) * 1000.0,
    )


def target_to_grasp_msg(target: GraspTarget, stamp_msg=None):
    """Convert internal `GraspTarget` to `cobot2_msgs.msg.GraspTarget` (SI meters/quat)."""
    from cobot2_msgs.msg import GraspTarget as GraspTargetMsg

    msg = GraspTargetMsg()
    msg.header.frame_id = target.frame_id or "base_link"
    if stamp_msg is not None:
        msg.header.stamp = stamp_msg
    msg.grasp_ok = bool(target.grasp_ok)
    msg.reason = str(target.reason)
    msg.name = str(target.name)
    msg.source = str(target.source)
    msg.grasp_pose.header.frame_id = target.frame_id or "base_link"
    if stamp_msg is not None:
        msg.grasp_pose.header.stamp = stamp_msg
    if target.base_mm is not None and len(target.base_mm) >= 3:
        msg.grasp_pose.pose.position.x = float(target.base_mm[0]) * 0.001
        msg.grasp_pose.pose.position.y = float(target.base_mm[1]) * 0.001
        msg.grasp_pose.pose.position.z = float(target.base_mm[2]) * 0.001
    if target.quat_xyzw is not None and len(target.quat_xyzw) == 4:
        q = target.quat_xyzw
    else:
        yr = math.radians(float(target.angle_deg))
        import numpy as np

        y_ax = np.array([math.cos(yr), math.sin(yr), 0.0], dtype=np.float64)
        z_ax = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        x_ax = np.cross(y_ax, z_ax)
        q = Rotation.from_matrix(np.column_stack([x_ax, y_ax, z_ax])).as_quat()
    msg.grasp_pose.pose.orientation.x = float(q[0])
    msg.grasp_pose.pose.orientation.y = float(q[1])
    msg.grasp_pose.pose.orientation.z = float(q[2])
    msg.grasp_pose.pose.orientation.w = float(q[3])
    msg.approach_distance_m = float(target.approach_distance_mm) * 0.001
    msg.width_m = float(target.width_mm) * 0.001
    msg.height_m = float(target.height_mm) * 0.001
    msg.clearance_width_m = float(target.clearance_width_mm) * 0.001
    msg.side_obstacle_m = float(target.side_mm) * 0.001
    msg.has_grasp_z_override = target.grasp_z_mm is not None
    msg.grasp_z_override_m = float(target.grasp_z_mm) * 0.001 if target.grasp_z_mm is not None else 0.0
    msg.score = float(target.score)
    msg.recommended_force_n = float(target.recommended_force_n) if target.recommended_force_n is not None else 0.0
    if hasattr(msg, "collision_verified"):
        msg.collision_verified = bool(target.collision_verified)
    if hasattr(msg, "open_width_m"):
        msg.open_width_m = float(target.open_width_mm) * 0.001
    return msg



class TaskExecutorNode(Node):
    """Canonical ROS 2 Part 3 task execution & manual control node."""

    def __init__(
        self,
        *,
        arm_override=None,
        gripper_override=None,
        param_overrides: Optional[Dict[str, Any]] = None,
    ):
        if not _HAS_ROS2:
            raise RuntimeError("ROS 2 Python dependencies (rclpy / cobot2_msgs) are not available.")
        overrides = [Parameter(k, value=v) for k, v in (param_overrides or {}).items()]
        super().__init__("cobot2_task_executor", parameter_overrides=overrides)
        self.cb_group = ReentrantCallbackGroup()

        # Static configuration parameters
        self.declare_parameter("namespace", "/dsr01")
        self.declare_parameter("controller", "dsr_controller2")
        self.declare_parameter("rg2_action_name", "/onrobot/gripper_cmd")
        self.declare_parameter("zones_config", "")
        self.declare_parameter("primary_target_topic", "/cobot2/primary_target")
        self.declare_parameter("refine_grasp_service", "/cobot2/refine_grasp")
        self.declare_parameter("environment", "real")
        self.declare_parameter("use_rt_topics", True)
        self.declare_parameter("virtual_assume_grasp", False)
        self.declare_parameter("check_ready_before_task", False)
        self.declare_parameter("target_max_age_s", 15.0)
        self.declare_parameter("record_bag", False)
        self.declare_parameter("bag_profile", PROFILE_DEBUG)
        self.declare_parameter("bag_dir", "")
        self.declare_parameter("rg2_probe_timeout_s", 1.0)
        self.declare_parameter("telemetry_hz", 15.0)
        self.declare_parameter("auto_move_lookout", False)
        self.declare_parameter("auto_lookout_delay_s", 2.0)

        ns = str(self.get_parameter("namespace").value)
        ctrl = str(self.get_parameter("controller").value)
        act_name = str(self.get_parameter("rg2_action_name").value)
        zones_path = str(self.get_parameter("zones_config").value).strip()
        self.environment = str(self.get_parameter("environment").value)
        use_rt = bool(self.get_parameter("use_rt_topics").value)
        virtual_assume_grasp = bool(self.get_parameter("virtual_assume_grasp").value)
        self.check_ready_before_task = bool(self.get_parameter("check_ready_before_task").value)
        self.target_max_age_s = float(self.get_parameter("target_max_age_s").value)
        self.record_bag = bool(self.get_parameter("record_bag").value)
        self.bag_profile = str(self.get_parameter("bag_profile").value)
        bag_dir_param = str(self.get_parameter("bag_dir").value).strip()
        self.bag_dir = bag_dir_param if bag_dir_param else str(default_bag_root())
        probe_s = float(self.get_parameter("rg2_probe_timeout_s").value)

        self.zone_config = load_zone_config(zones_path if zones_path else None)
        defs = self.zone_config.defaults

        # Dynamic ROS 2 Parameters (canonical replacement for JSON runtime_config_cmd!)
        self.declare_parameter("safety_max_force_n", float(defs.get("safety_max_force_n", 20.0)))
        self.declare_parameter("grip_force_n", float(defs.get("grip_force_n", 15.0)))
        self.declare_parameter("travel_speed_m_s", float(defs.get("travel_speed_mm_s", 40.0)) * 0.001)
        self.declare_parameter("descend_speed_m_s", float(defs.get("descend_speed_mm_s", 15.0)) * 0.001)
        self.declare_parameter("touch_force_n", float(defs.get("touch_force_n", 8.0)))
        self.declare_parameter("grip_depth_m", float(self.zone_config.grip_depth_mm) * 0.001)
        self.declare_parameter("manual_force_guard", True)
        self.declare_parameter("enable_closed_loop_refine", bool(defs.get("enable_closed_loop_refine", True)))
        self.declare_parameter("transit_gripper_width_m", float(defs.get("transit_gripper_width_mm", 20.0)) * 0.001)
        self.declare_parameter("pre_grasp_distance_m", float(defs.get("approach_clearance_mm", 120.0)) * 0.001)
        self.declare_parameter("finger_margin_per_side_m", float(defs.get("finger_margin_per_side_mm", 11.0)) * 0.001)

        self._rt_params: Dict[str, Any] = {
            "safety_max_force_n": float(self.get_parameter("safety_max_force_n").value),
            "grip_force_n": float(self.get_parameter("grip_force_n").value),
            "travel_speed_m_s": float(self.get_parameter("travel_speed_m_s").value),
            "descend_speed_m_s": float(self.get_parameter("descend_speed_m_s").value),
            "touch_force_n": float(self.get_parameter("touch_force_n").value),
            "grip_depth_m": float(self.get_parameter("grip_depth_m").value),
            "manual_force_guard": bool(self.get_parameter("manual_force_guard").value),
            "enable_closed_loop_refine": bool(self.get_parameter("enable_closed_loop_refine").value),
            "transit_gripper_width_m": float(self.get_parameter("transit_gripper_width_m").value),
            "pre_grasp_distance_m": float(self.get_parameter("pre_grasp_distance_m").value),
            "finger_margin_per_side_m": float(self.get_parameter("finger_margin_per_side_m").value),
        }
        self.add_on_set_parameters_callback(self._on_set_parameters)

        self.arm = arm_override if arm_override is not None else M0609Arm(
            self,
            namespace=ns,
            controller=ctrl,
            use_rt_topics=use_rt,
            spin_fn=time.sleep,
            callback_group=self.cb_group,
        )
        self.gripper = gripper_override if gripper_override is not None else create_rg2_adapter(
            self,
            action_name=act_name,
            spin_fn=time.sleep,
            callback_group=self.cb_group,
            probe_timeout_s=probe_s,
            virtual_assume_grasp=virtual_assume_grasp,
        )

        self._lock = threading.Lock()
        self._busy = False
        self._active_task_id: str = ""
        self._active_phase: str = "IDLE"
        self._active_goal_handle = None
        self._cancel_event = threading.Event()
        self._confirm_event = threading.Event()
        self._latest_target: Optional[GraspTarget] = None
        self._latest_target_mono: float = 0.0
        self._latest_js_deg: Optional[List[float]] = None
        self._cached_idle_pose: Optional[List[float]] = None
        self._last_idle_poll_t: float = 0.0
        self._ft_soft_bias: List[float] = [0.0, 0.0, 0.0]

        self.telemetry_pub = self.create_publisher(ArmTelemetry, "/cobot2/telemetry", 10)
        self.event_publisher = TaskEventPublisher(self)
        self.refine_client = self.create_client(
            RefineGrasp,
            str(self.get_parameter("refine_grasp_service").value),
            callback_group=self.cb_group,
        )

        self.executor_engine = TaskExecutor(
            self.arm,
            self.gripper,
            zone_config=self.zone_config,
            event_callback=self._on_exec_event,
            grasp_refiner=self._call_refine_grasp_service,
            log_callback=self.get_logger().info,
        )

        self.create_subscription(
            GraspTargetMsg,
            str(self.get_parameter("primary_target_topic").value),
            self._on_primary_target,
            10,
            callback_group=self.cb_group,
        )
        self.create_subscription(
            JointState,
            f"{ns.rstrip('/')}/joint_states",
            self._on_dsr_joint_states,
            10,
            callback_group=self.cb_group,
        )

        # Standard Action Servers
        self._task_action_srv = ActionServer(
            self,
            ExecuteTask,
            "/cobot2/execute_task",
            execute_callback=self._execute_task_cb,
            goal_callback=self._task_goal_cb,
            cancel_callback=self._task_cancel_cb,
            callback_group=self.cb_group,
        )
        self._manual_action_srv = ActionServer(
            self,
            ManualMove,
            "/cobot2/manual_move",
            execute_callback=self._execute_manual_cb,
            goal_callback=self._manual_goal_cb,
            cancel_callback=self._manual_cancel_cb,
            callback_group=self.cb_group,
        )

        # Standard Trigger Services (parameterless operations)
        self.create_service(
            Trigger, "/cobot2/emergency_stop", self._srv_emergency_stop, callback_group=self.cb_group
        )
        self.create_service(
            Trigger, "/cobot2/confirm_handover", self._srv_confirm, callback_group=self.cb_group
        )
        self.create_service(
            Trigger, "/cobot2/recover_place_down", self._srv_recover_place_down, callback_group=self.cb_group
        )
        self.create_service(
            Trigger, "/cobot2/recover_release", self._srv_recover_release, callback_group=self.cb_group
        )
        self.create_service(
            Trigger, "/cobot2/reset_tidy_slots", self._srv_reset_tidy_slots, callback_group=self.cb_group
        )
        self.create_service(
            Trigger, "/cobot2/tare_ft", self._srv_tare_ft, callback_group=self.cb_group
        )

        tel_hz = max(1.0, float(self.get_parameter("telemetry_hz").value))
        self.create_timer(1.0 / tel_hz, self._tick_telemetry, callback_group=self.cb_group)

        if bool(self.get_parameter("auto_move_lookout").value):
            delay_s = max(0.5, float(self.get_parameter("auto_lookout_delay_s").value))
            # 초기 lookout 이동 및 Gazebo TCP 등록이 끝나기 전에 외부 명령이 진입하는 레이스를 차단합니다.
            with self._lock:
                self._busy = True
                self._active_task_id = "boot_lookout"
                self._active_phase = "RETREAT"
                self._cancel_event.clear()
            threading.Thread(target=self._auto_boot_lookout, args=(delay_s,), daemon=True).start()

        self.get_logger().info(
            f"cobot2_task_executor ready (canonical Actions + Dynamic Params + 2-Step Closed-Loop) | "
            f"env={self.environment} bag_dir={self.bag_dir}"
        )

    # ----- Dynamic Parameters -----

    def _on_set_parameters(self, params) -> SetParametersResult:
        with self._lock:
            for p in params:
                name = p.name
                if name == "safety_max_force_n":
                    v = float(p.value)
                    if not (3.0 <= v <= 60.0):
                        return SetParametersResult(successful=False, reason="safety_max_force_n must be in [3, 60] N")
                    self._rt_params[name] = v
                elif name == "grip_force_n":
                    v = float(p.value)
                    if not (3.0 <= v <= 40.0):
                        return SetParametersResult(successful=False, reason="grip_force_n must be in [3, 40] N")
                    self._rt_params[name] = v
                elif name in ("travel_speed_m_s", "descend_speed_m_s"):
                    v = float(p.value)
                    if not (0.005 <= v <= 0.25):
                        return SetParametersResult(successful=False, reason=f"{name} must be in [0.005, 0.25] m/s")
                    self._rt_params[name] = v
                elif name == "touch_force_n":
                    self._rt_params[name] = max(1.0, min(30.0, float(p.value)))
                elif name == "grip_depth_m":
                    self._rt_params[name] = max(0.015, min(0.110, float(p.value)))
                elif name == "transit_gripper_width_m":
                    self._rt_params[name] = max(0.005, min(0.095, float(p.value)))
                elif name == "pre_grasp_distance_m":
                    self._rt_params[name] = max(0.060, min(0.220, float(p.value)))
                elif name == "finger_margin_per_side_m":
                    self._rt_params[name] = max(0.004, min(0.030, float(p.value)))
                elif name in ("manual_force_guard", "enable_closed_loop_refine"):
                    self._rt_params[name] = bool(p.value)
        return SetParametersResult(successful=True)

    # ----- 2-Step Closed-Loop Service Client Hook -----

    def _call_refine_grasp_service(self, initial: GraspTarget, constraints: Constraints) -> RefineResult:
        if not self.refine_client.wait_for_service(timeout_sec=1.5):
            return RefineResult(
                success=False,
                error_code="SERVICE_UNAVAILABLE",
                message="/cobot2/refine_grasp 서비스에 연결할 수 없어 초기 추정을 유지합니다.",
            )
        req = RefineGrasp.Request()
        req.initial_target = target_to_grasp_msg(initial, stamp_msg=self.get_clock().now().to_msg())
        req.roi_radius_m = float(constraints.refine_roi_radius_mm) * 0.001
        req.max_drift_m = float(constraints.refine_max_drift_mm) * 0.001
        req.wait_fresh_frame = True
        req.timeout_s = 2.0

        fut = self.refine_client.call_async(req)
        deadline = time.monotonic() + 3.5
        while not fut.done():
            if self._cancel_event.is_set():
                return RefineResult(success=False, error_code="CANCELED", message="재관측 중 취소됨")
            if time.monotonic() > deadline:
                return RefineResult(success=False, error_code="SERVICE_TIMEOUT", message="RefineGrasp 응답 타임아웃")
            time.sleep(0.02)

        resp = fut.result()
        if resp is None:
            return RefineResult(success=False, error_code="SERVICE_ERROR", message="RefineGrasp 빈 응답")
        refined = grasp_msg_to_target(resp.refined_target) if resp.refined_target.grasp_ok else None
        return RefineResult(
            success=bool(resp.success),
            error_code=str(resp.error_code),
            message=str(resp.message),
            refined_target=refined,
            center_shift_mm=float(resp.center_shift_m) * 1000.0,
            yaw_shift_deg=float(resp.yaw_shift_deg),
            width_delta_mm=float(resp.width_delta_m) * 1000.0,
            recommended_open_width_mm=float(resp.recommended_open_width_m) * 1000.0,
        )

    # ----- Subscriptions & Telemetry -----

    def _on_primary_target(self, msg: GraspTargetMsg) -> None:
        with self._lock:
            self._latest_target = grasp_msg_to_target(msg)
            self._latest_target_mono = time.monotonic()

    def _on_dsr_joint_states(self, msg: JointState) -> None:
        if not msg.position or len(msg.position) < 6:
            return
        by_name = dict(zip(msg.name, msg.position))
        if all(f"joint_{i}" in by_name for i in range(1, 7)):
            vals = [math.degrees(float(by_name[f"joint_{i}"])) for i in range(1, 7)]
        else:
            vals = [math.degrees(float(v)) for v in msg.position[:6]]
        with self._lock:
            self._latest_js_deg = vals

    def _on_exec_event(self, ev: ExecutionEvent) -> None:
        with self._lock:
            self._active_phase = ev.phase.value
            gh = self._active_goal_handle
        # HMI/터미널 창을 닫은 뒤에도 ~/.ros/log에서 실행 단계와 실패 원인을 추적할 수 있도록 기록합니다.
        line = f"[Task {ev.task_id}] {ev.phase.value}/{ev.event} {ev.detail or ''}"
        if ev.event in ("task_failed", "task_rejected"):
            self.get_logger().error(line)
        else:
            self.get_logger().info(line)
        if gh is not None:
            fb = ExecuteTask.Feedback()
            fb.task_id = ev.task_id
            fb.phase = ev.phase.value
            fb.step_label = ev.event
            fb.message = str(ev.detail) if ev.detail else ev.event
            fb.progress = float(_PHASE_PROGRESS.get(ev.phase.value, 0.5))
            try:
                gh.publish_feedback(fb)
            except Exception:
                pass

    def _tick_telemetry(self) -> None:
        msg = ArmTelemetry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"

        with self._lock:
            msg.busy = self._busy
            msg.active_task_id = self._active_task_id
            msg.active_phase = self._active_phase
            js_deg = list(self._latest_js_deg) if self._latest_js_deg else None

        msg.holding_object = bool(self.executor_engine.holding_object)
        msg.environment = self.environment

        pose = None
        if hasattr(self.arm, "get_rt_value"):
            rt_p = self.arm.get_rt_value("actual_tcp_position")
            if rt_p is not None and len(rt_p) >= 6:
                pose = [float(v) for v in rt_p[:6]]
        elif hasattr(self.arm, "pose"):
            pose = [float(v) for v in self.arm.pose[:6]]

        # Gazebo/Virtual(DRCF RT 미송출)에서 태스크 수행 중에도 move_line 폴링으로 갱신된 최신 TCP 포즈 노출
        if pose is None and hasattr(self.arm, "get_diagnostics"):
            diag_p = self.arm.get_diagnostics().get("pose")
            if diag_p is not None and len(diag_p) >= 6:
                pose = [float(v) for v in diag_p[:6]]

        if pose is None and not msg.busy:
            now_m = time.monotonic()
            if now_m - self._last_idle_poll_t >= 1.0:
                self._last_idle_poll_t = now_m
                try:
                    self._cached_idle_pose = [float(v) for v in self.arm.get_pose(ref=0, timeout=0.4)[:6]]
                except Exception:
                    pass
                if hasattr(self.arm, "get_diagnostics") and hasattr(self.arm, "get_tool_force"):
                    rt_hz_map = self.arm.get_diagnostics().get("rt_hz") or {}
                    if float(rt_hz_map.get("external_tcp_force", 0.0) or 0.0) < 1.0:
                        try:
                            self.arm.get_tool_force(ref=0, timeout=0.35)
                        except Exception:
                            pass
            pose = self._cached_idle_pose

        if pose is not None:
            msg.tcp_pose_doosan_mm_deg = pose
            pos_m, quat = doosan_pose_to_pos_quat(pose)
            msg.tcp_pose.position.x, msg.tcp_pose.position.y, msg.tcp_pose.position.z = pos_m
            msg.tcp_pose.orientation.x, msg.tcp_pose.orientation.y, msg.tcp_pose.orientation.z, msg.tcp_pose.orientation.w = quat

        if js_deg is not None:
            msg.joint_positions_deg = js_deg
        elif hasattr(self.arm, "joints"):
            msg.joint_positions_deg = [float(v) for v in self.arm.joints[:6]]

        ft = None
        if hasattr(self.arm, "get_diagnostics"):
            diag_f = self.arm.get_diagnostics().get("force")
            if diag_f is not None and len(diag_f) >= 3:
                ft = [float(v) for v in diag_f[:6]] if len(diag_f) >= 6 else [float(v) for v in diag_f[:3]] + [0.0, 0.0, 0.0]
        elif hasattr(self.arm, "force"):
            ft = [float(v) for v in self.arm.force[:3]] + [0.0, 0.0, 0.0]
        if ft is not None:
            with self._lock:
                bx, by, bz = self._ft_soft_bias
            fx_n, fy_n, fz_n = ft[0] - bx, ft[1] - by, ft[2] - bz
            msg.external_wrench.force.x, msg.external_wrench.force.y, msg.external_wrench.force.z = fx_n, fy_n, fz_n
            msg.external_wrench.torque.x, msg.external_wrench.torque.y, msg.external_wrench.torque.z = ft[3], ft[4], ft[5]
            msg.external_force_norm_n = math.sqrt(fx_n ** 2 + fy_n ** 2 + fz_n ** 2)

        try:
            gw = self.gripper.get_width_mm()
            if gw is not None:
                msg.gripper_width_m = float(gw) * 0.001
            if hasattr(self.gripper, "get_grip_detected"):
                gd = self.gripper.get_grip_detected()
                msg.gripper_grip_detected = bool(gd) if gd is not None else False
            elif hasattr(self.gripper, "get_status"):
                st = self.gripper.get_status()
                msg.gripper_busy = bool(st.get("busy", False))
                msg.gripper_grip_detected = bool(st.get("grip_detected", False))
        except Exception:
            pass

        if hasattr(self.arm, "get_diagnostics"):
            d = self.arm.get_diagnostics()
            msg.telemetry_source = str(d.get("source", ""))
            rt_hz_val = d.get("rt_hz", 0.0)
            if isinstance(rt_hz_val, dict):
                hz_list = [float(v) for v in rt_hz_val.values() if isinstance(v, (int, float))]
                msg.rt_hz = max(hz_list) if hz_list else 0.0
            else:
                msg.rt_hz = float(rt_hz_val)
        else:
            msg.telemetry_source = "mock"
            msg.rt_hz = 0.0

        self.telemetry_pub.publish(msg)

    # ----- Auto Boot Lookout -----

    def _auto_boot_lookout(self, delay_s: float) -> None:
        try:
            time.sleep(delay_s)
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline and rclpy.ok():
                try:
                    pose = self.arm.get_pose(ref=0, timeout=1.0)
                    if pose is not None and len(pose) == 6:
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            else:
                return
            c = self._build_runtime_constraints()
            self.executor_engine.execute_arm_step(
                ArmStep(
                    generator=TargetJoints(self.zone_config.lookout_joints_deg, vel_deg_s=c.joint_speed_deg_s),
                    termination=ReachPose(),
                    constraints=c.copy_with(safety_max_force_n=max(c.safety_max_force_n, 25.0)),
                    label="boot_lookout",
                ),
                cancel_event=self._cancel_event,
            )
            self.get_logger().info("초기 홈/관찰 자세(lookout) 이동 완료.")
            # Gazebo DRCF 에뮬레이터: 팔 전개 직후 단일 제어권 스레드에서 TCP(GripperDA_v2) 등록 (경합·특이점 방지)
            if self.environment == "gazebo":
                reg_cli = self.create_client(Trigger, "/sim/register_tcp", callback_group=self.cb_group)
                if reg_cli.wait_for_service(timeout_sec=5.0):
                    rfut = reg_cli.call_async(Trigger.Request())
                    t_w = time.monotonic()
                    while not rfut.done() and time.monotonic() - t_w < 8.0:
                        time.sleep(0.05)
                    if rfut.done() and rfut.result() is not None:
                        self.get_logger().info(f"Gazebo TCP 등록 응답: {rfut.result().message}")
        except Exception as exc:
            self.get_logger().warning(f"초기 lookout 이동 실패(무시 가능): {exc}")
        finally:
            with self._lock:
                self._busy = False
                self._active_task_id = ""
                self._active_phase = "IDLE"

    def _build_runtime_constraints(self, goal=None) -> Constraints:
        with self._lock:
            rp = dict(self._rt_params)
        overrides: Dict[str, Any] = {
            "safety_max_force_n": rp["safety_max_force_n"],
            "grip_force_n": rp["grip_force_n"],
            "travel_speed_mm_s": rp["travel_speed_m_s"] * 1000.0,
            "descend_speed_mm_s": rp["descend_speed_m_s"] * 1000.0,
            "touch_force_n": rp["touch_force_n"],
            "grip_depth_mm": rp["grip_depth_m"] * 1000.0,
            "enable_closed_loop_refine": rp["enable_closed_loop_refine"],
            "transit_gripper_width_mm": rp["transit_gripper_width_m"] * 1000.0,
            "approach_clearance_mm": rp["pre_grasp_distance_m"] * 1000.0,
            "finger_margin_per_side_mm": rp["finger_margin_per_side_m"] * 1000.0,
        }
        if goal is not None:
            if goal.grip_force_n > 0.0:
                overrides["grip_force_n"] = float(goal.grip_force_n)
            if goal.speed_m_s > 0.0:
                overrides["travel_speed_mm_s"] = float(goal.speed_m_s) * 1000.0
            if goal.safety_max_force_n > 0.0:
                overrides["safety_max_force_n"] = float(goal.safety_max_force_n)
            if goal.grip_depth_m > 0.0:
                overrides["grip_depth_mm"] = float(goal.grip_depth_m) * 1000.0
            if goal.touch_force_n > 0.0:
                overrides["touch_force_n"] = float(goal.touch_force_n)
            overrides["enable_closed_loop_refine"] = bool(goal.enable_closed_loop_refine)
        return resolve_constraints(zone_config=self.zone_config, overrides=overrides)

    # ----- ExecuteTask Action Server -----

    def _task_goal_cb(self, goal_request) -> GoalResponse:
        with self._lock:
            if self._busy:
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _trigger_emergency_stop(self) -> None:
        """실행 중인 Action/Service 종류와 무관하게 즉시 취소 플래그 설정 + 로봇·그리퍼 정지."""
        self._cancel_event.set()
        try:
            self.arm.stop(stop_mode=2, timeout=1.0)
        except Exception:
            pass
        try:
            if hasattr(self.gripper, "cancel"):
                self.gripper.cancel()
        except Exception:
            pass

    def _task_cancel_cb(self, goal_handle) -> CancelResponse:
        self._trigger_emergency_stop()
        return CancelResponse.ACCEPT

    def _execute_task_cb(self, goal_handle):
        spec = goal_handle.request.goal
        task_id = spec.task_id or f"task_{int(time.time())}"
        action_name = (spec.action or "").strip().upper()

        with self._lock:
            if self._busy:
                goal_handle.abort()
                out = ExecuteTask.Result()
                out.task_id = task_id
                out.status = TaskStatus.FAILED.value
                out.error_code = "BUSY"
                out.message = "다른 태스크 또는 수동 이동이 실행 중입니다."
                return out
            self._busy = True
            self._active_task_id = task_id
            self._active_phase = "PRECHECK"
            self._active_goal_handle = goal_handle
            self._cancel_event.clear()
            self._confirm_event.clear()
            cached_target = self._latest_target
            cached_age = time.monotonic() - self._latest_target_mono

        target: Optional[GraspTarget] = None
        if spec.target.grasp_ok:
            target = grasp_msg_to_target(spec.target)
        elif cached_target is not None and cached_age <= self.target_max_age_s:
            target = cached_target

        secondary = grasp_msg_to_target(spec.secondary_target) if spec.has_secondary_target else None
        dest = DestinationSpec(zone=spec.destination_zone or None)
        if spec.has_destination_pose:
            dp = spec.destination_pose.pose
            cur_pose = [0.0, 0.0, 0.0, 0.0, 180.0, 0.0]
            try:
                cur_pose = self.arm.get_pose(ref=0, timeout=1.0)
            except Exception:
                pass
            dest.base_pose_mm = pos_quat_to_doosan_pose(
                [dp.position.x, dp.position.y, dp.position.z],
                [dp.orientation.x, dp.orientation.y, dp.orientation.z, dp.orientation.w],
                cur_zyz_deg=cur_pose[3:6],
            )

        c = self._build_runtime_constraints(goal=spec)
        cmd = TaskCommand(
            task_id=task_id,
            action=action_name,
            target=target,
            secondary_target=secondary,
            destination=dest,
            constraints=c,
            release_mode=spec.release_mode or "hybrid",
            grip_force_n=c.grip_force_n,
            speed_mm_s=c.travel_speed_mm_s,
        )

        recorder = self.event_publisher
        bag_recorder = None
        bag_path = ""
        if self.record_bag:
            try:
                ep_dir = make_episode_dir(self.bag_dir, task_id)
                bag_recorder = BagRecorder(
                    self,
                    ep_dir,
                    profile=self.bag_profile,
                    publish_internal=False,
                    callback_group=self.cb_group,
                )
                recorder = _TeeEpisodeRecorder(self.event_publisher, bag_recorder)
                bag_path = str(ep_dir)
            except Exception as exc:
                self.get_logger().warning(f"BagRecorder 시작 실패(태스크는 계속 진행): {exc}")

        try:
            res: TaskResult = self.executor_engine.run(
                cmd,
                cancel_event=self._cancel_event,
                confirm_event=self._confirm_event,
                recorder=recorder,
                check_ready=self.check_ready_before_task,
                bag_path=bag_path or None,
            )
        finally:
            if bag_recorder is not None:
                try:
                    bag_recorder.close()
                except Exception:
                    pass
            with self._lock:
                self._busy = False
                self._active_task_id = ""
                self._active_phase = "IDLE"
                self._active_goal_handle = None

        out = ExecuteTask.Result()
        out.task_id = res.task_id
        out.status = res.status.value
        out.phase = res.phase.value
        out.holding_object = bool(res.holding_object)
        out.error_code = str(res.error_code)
        out.message = str(res.message)
        out.bag_path = bag_path

        if res.status == TaskStatus.SUCCEEDED:
            goal_handle.succeed()
        elif goal_handle.is_cancel_requested:
            goal_handle.canceled()
        else:
            # 직통 /cobot2/emergency_stop 등으로 중단된 경우 goal_handle은 EXECUTING 상태이므로
            # rcl_action 상태 머신 규칙상 abort()로 닫아야 out.status="CANCELED" 결과가 정상 전달됩니다.
            goal_handle.abort()
        return out

    # ----- ManualMove Action Server -----

    def _manual_goal_cb(self, goal_request) -> GoalResponse:
        with self._lock:
            if self._busy:
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _manual_cancel_cb(self, goal_handle) -> CancelResponse:
        self._trigger_emergency_stop()
        return CancelResponse.ACCEPT

    def _execute_manual_cb(self, goal_handle):
        req = goal_handle.request
        ctype = (req.command_type or "").strip().lower()
        out = ManualMove.Result()
        with self._lock:
            if self._busy:
                out.success = False
                out.error_code = "BUSY"
                out.message = "다른 동작이 실행 중입니다."
                goal_handle.abort()
                return out
            self._busy = True
            self._active_task_id = f"manual_{ctype}"
            self._active_phase = "MANUAL"
            self._cancel_event.clear()

        try:
            c = self._build_runtime_constraints()
            force_guard = bool(req.force_guard)
            if not force_guard:
                c = c.copy_with(safety_max_force_n=0.0)
            vel_mm_s = float(req.speed_m_s) * 1000.0 if req.speed_m_s > 0.0 else c.travel_speed_mm_s
            jvel = float(req.joint_speed_deg_s) if req.joint_speed_deg_s > 0.0 else c.joint_speed_deg_s
            b = self.zone_config.bounds

            if ctype == "lookout":
                self.executor_engine.execute_arm_step(
                    ArmStep(
                        generator=TargetJoints(self.zone_config.lookout_joints_deg, vel_deg_s=jvel),
                        termination=ReachPose(),
                        constraints=c,
                        label="manual_lookout",
                    ),
                    cancel_event=self._cancel_event,
                )
            elif ctype == "move_joints":
                self.executor_engine.execute_arm_step(
                    ArmStep(
                        generator=TargetJoints(list(req.target_joints_deg), vel_deg_s=jvel),
                        termination=ReachPose(),
                        constraints=c,
                        label="manual_joints",
                    ),
                    cancel_event=self._cancel_event,
                )
            elif ctype == "jog_joint":
                cur_j = self.arm.get_joints()
                tgt_j = [float(a) + float(b) for a, b in zip(cur_j, req.target_joints_deg)]
                self.executor_engine.execute_arm_step(
                    ArmStep(
                        generator=TargetJoints(tgt_j, vel_deg_s=jvel),
                        termination=ReachPose(),
                        constraints=c,
                        label="manual_jog_joint",
                    ),
                    cancel_event=self._cancel_event,
                )
            elif ctype == "move_gripper":
                w_mm = max(0.0, min(110.0, float(req.gripper_width_m) * 1000.0))
                f_n = float(req.gripper_force_n) if req.gripper_force_n > 0.0 else c.grip_force_n
                self.executor_engine.execute_grip_step(
                    GripStep(width_mm=w_mm, force_n=f_n, expect_object=None, label="manual_gripper"),
                    cancel_event=self._cancel_event,
                )
            elif ctype == "jog":
                cur = self.arm.get_pose(ref=0)
                d_xyz_mm = [float(v) * 1000.0 for v in req.delta_xyz_m]
                d_rpy_deg = [float(v) for v in req.delta_rpy_deg]
                frame = req.frame_id or "base_link"
                target = compute_jog_target_pose(
                    cur,
                    d_xyz_mm,
                    d_rpy_deg,
                    frame_id=frame,
                )
                if not bool(req.ignore_bounds) and not b.contains_xyz(target[0], target[1], target[2]):
                    viol = b.describe_violation(target[0], target[1], target[2])
                    raise ValueError(
                        f"작업 영역 이탈: ({target[0]:.1f}, {target[1]:.1f}, {target[2]:.1f}) mm ({viol})"
                    )
                R_cur = Rotation.from_euler("ZYZ", cur[3:6], degrees=True).as_matrix()
                R_tgt = Rotation.from_euler("ZYZ", target[3:6], degrees=True).as_matrix()
                cmd_rv = Rotation.from_matrix(R_tgt @ R_cur.T).as_rotvec(degrees=True)
                self.get_logger().info(
                    f"[JOG_START] frame={frame} d_xyz={[round(v, 1) for v in d_xyz_mm]} "
                    f"d_rpy={[round(v, 1) for v in d_rpy_deg]} "
                    f"cur_zyz={[round(float(v), 2) for v in cur[3:6]]} "
                    f"tgt_zyz={[round(float(v), 2) for v in target[3:6]]} "
                    f"cmd_rotvec={[round(float(v), 2) for v in cmd_rv]}"
                )
                outcome = self.executor_engine.execute_arm_step(
                    ArmStep(
                        generator=TargetPose(target, vel_mm_s=vel_mm_s),
                        termination=ReachPose(),
                        constraints=c,
                        label="manual_jog",
                    ),
                    cancel_event=self._cancel_event,
                )
                fp_jog = outcome.final_pose or self.arm.get_pose(ref=0)
                R_fin = Rotation.from_euler("ZYZ", fp_jog[3:6], degrees=True).as_matrix()
                end_rv = Rotation.from_matrix(R_fin @ R_cur.T).as_rotvec(degrees=True)
                mid_zyz = outcome.command_summary.get("jog_mid_zyz")
                mid_rv_txt = ""
                if mid_zyz is not None:
                    R_mid = Rotation.from_euler("ZYZ", mid_zyz, degrees=True).as_matrix()
                    mid_rv = Rotation.from_matrix(R_mid @ R_cur.T).as_rotvec(degrees=True)
                    mid_rv_txt = (
                        f" mid_zyz={[round(float(v), 2) for v in mid_zyz]}"
                        f" mid_rotvec={[round(float(v), 2) for v in mid_rv]}"
                    )
                self.get_logger().info(
                    f"[JOG_END] frame={frame} fin_zyz={[round(float(v), 2) for v in fp_jog[3:6]]}"
                    f"{mid_rv_txt} end_rotvec={[round(float(v), 2) for v in end_rv]}"
                )
            elif ctype in ("move_pose", "move_above_point"):
                cur = self.arm.get_pose(ref=0)
                tp = req.target_pose.pose
                z_off = float(req.above_offset_m) if ctype == "move_above_point" else 0.0
                q = tp.orientation
                if ctype == "move_pose" and math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) > 1e-6:
                    target = pos_quat_to_doosan_pose(
                        [tp.position.x, tp.position.y, tp.position.z + z_off],
                        [q.x, q.y, q.z, q.w],
                        cur_zyz_deg=cur[3:6],
                    )
                else:
                    # move_above_point는 ROS 기본 단위 쿼터니언(0,0,0,1 -> ry=0° 천장향함!)을 쓰지 않고
                    # 현재 수직 하향 자세(ry=180°)를 유지하며, 실기 바닥 높이 기준 안전 상공을 확보합니다.
                    safe_z_mm = max(
                        (tp.position.z + z_off) * 1000.0,
                        float(self.zone_config.floor_z_mm) + z_off * 1000.0,
                    )
                    target = [
                        tp.position.x * 1000.0,
                        tp.position.y * 1000.0,
                        safe_z_mm,
                        float(cur[3]),
                        180.0,
                        float(cur[5]),
                    ]
                if not bool(req.ignore_bounds) and not b.contains_xyz(target[0], target[1], target[2]):
                    viol = b.describe_violation(target[0], target[1], target[2])
                    raise ValueError(
                        f"작업 영역 이탈: ({target[0]:.1f}, {target[1]:.1f}, {target[2]:.1f}) mm ({viol})"
                    )
                self.executor_engine.execute_arm_step(
                    ArmStep(
                        generator=TargetPose(target, vel_mm_s=vel_mm_s),
                        termination=ReachPose(),
                        constraints=c,
                        label=f"manual_{ctype}",
                    ),
                    cancel_event=self._cancel_event,
                )
            else:
                raise ValueError(f"알 수 없는 manual command_type: {ctype}")

            try:
                fp = self.arm.get_pose(ref=0, timeout=1.0)
                pos_m, quat = doosan_pose_to_pos_quat(fp)
                out.final_tcp_pose.position.x, out.final_tcp_pose.position.y, out.final_tcp_pose.position.z = pos_m
                out.final_tcp_pose.orientation.x, out.final_tcp_pose.orientation.y, out.final_tcp_pose.orientation.z, out.final_tcp_pose.orientation.w = quat
            except Exception:
                pass
            out.success = True
            out.message = f"수동 명령({ctype}) 완료"
            goal_handle.succeed()
        except Exception as exc:
            out.success = False
            out.error_code = type(exc).__name__
            out.message = str(exc)
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
            else:
                goal_handle.abort()
        finally:
            with self._lock:
                self._busy = False
                self._active_task_id = ""
                self._active_phase = "IDLE"
        return out

    # ----- Standard Parameterless Trigger Services -----

    def _srv_emergency_stop(self, _req, resp):
        with self._lock:
            was_busy = self._busy
            active_id = self._active_task_id
        self._trigger_emergency_stop()
        resp.success = True
        if was_busy and active_id:
            resp.message = f"비상 정지 실행 완료 (중단 대상: {active_id})"
        else:
            resp.message = "비상 정지 신호(move_stop + cancel)를 전송했습니다."
        return resp

    def _srv_confirm(self, _req, resp):
        self._confirm_event.set()
        resp.success = True
        resp.message = "HANDOVER 수령 확인 신호를 전달했습니다."
        return resp

    def _srv_recover_place_down(self, _req, resp):
        with self._lock:
            if self._busy:
                resp.success = False
                resp.message = "동작 실행 중에는 복구를 시작할 수 없습니다."
                return resp
            self._busy = True
            self._active_task_id = "recover_place_down"
            self._active_phase = "RECOVER"
            self._cancel_event.clear()
        try:
            rt_constraints = self._build_runtime_constraints()
            res = self.executor_engine.recover_place_down(
                constraints=rt_constraints,
                cancel_event=self._cancel_event,
                recorder=self.event_publisher,
            )
            resp.success = res.status == TaskStatus.SUCCEEDED
            resp.message = res.message
        except Exception as exc:
            resp.success = False
            resp.message = str(exc)
        finally:
            with self._lock:
                self._busy = False
                self._active_task_id = ""
                self._active_phase = "IDLE"
        return resp

    def _srv_recover_release(self, _req, resp):
        with self._lock:
            if self._busy:
                resp.success = False
                resp.message = "동작 실행 중에는 즉시 해제를 시작할 수 없습니다."
                return resp
            self._busy = True
            self._active_task_id = "recover_release"
            self._active_phase = "RECOVER"
            self._cancel_event.clear()
        try:
            res = self.executor_engine.recover_release(
                cancel_event=self._cancel_event,
                recorder=self.event_publisher,
            )
            resp.success = res.status == TaskStatus.SUCCEEDED
            resp.message = res.message
        except Exception as exc:
            resp.success = False
            resp.message = str(exc)
        finally:
            with self._lock:
                self._busy = False
                self._active_task_id = ""
                self._active_phase = "IDLE"
        return resp

    def _srv_reset_tidy_slots(self, _req, resp):
        self.executor_engine.tidy_slots.reset()
        resp.success = True
        resp.message = "tidy_tray 슬롯 점유 상태를 초기화했습니다."
        return resp

    def _srv_tare_ft(self, _req, resp):
        sim_cli = self.create_client(Trigger, "/sim/tare_ft", callback_group=self.cb_group)
        if sim_cli.wait_for_service(timeout_sec=0.35):
            fut = sim_cli.call_async(Trigger.Request())
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 1.5:
                time.sleep(0.03)
            if fut.done() and fut.result() is not None:
                with self._lock:
                    self._ft_soft_bias = [0.0, 0.0, 0.0]
                resp.success = bool(fut.result().success)
                resp.message = str(fut.result().message)
                return resp
        cur_f = [0.0, 0.0, 0.0]
        try:
            if hasattr(self.arm, "get_tool_force"):
                cur_f = [float(v) for v in self.arm.get_tool_force(ref=0, timeout=0.8)[:3]]
            elif hasattr(self.arm, "force"):
                cur_f = [float(v) for v in self.arm.force[:3]]
        except Exception:
            pass
        with self._lock:
            self._ft_soft_bias = cur_f
        resp.success = True
        resp.message = f"손목 외력 소프트웨어 영점 보정 완료: bias=({cur_f[0]:+.2f}, {cur_f[1]:+.2f}, {cur_f[2]:+.2f}) N"
        return resp

def create_executor_node(
    *,
    arm_override=None,
    gripper_override=None,
    param_overrides: Optional[Dict[str, Any]] = None,
) -> TaskExecutorNode:
    """Backward-compatible factory wrapper returning `TaskExecutorNode`."""
    return TaskExecutorNode(
        arm_override=arm_override,
        gripper_override=gripper_override,
        param_overrides=param_overrides,
    )



def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="cobot2 canonical Part 3 task executor node")
    parser.add_argument("--mock", action="store_true", help="Run with built-in MockArm + MockGripper")
    parsed, ros_args = parser.parse_known_args(args=args)

    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    arm_ov, grip_ov, p_ov = None, None, None
    if parsed.mock:
        from .fake_backends import _FakeArmBackend, _FakeGripperBackend

        arm_ov = _FakeArmBackend()
        grip_ov = _FakeGripperBackend()
        p_ov = {"environment": "mock", "use_rt_topics": False}

    rclpy.init(args=ros_args)
    node = create_executor_node(arm_override=arm_ov, gripper_override=grip_ov, param_overrides=p_ov)
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
