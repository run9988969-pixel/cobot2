#!/usr/bin/env python3
"""Canonical ROS 2 Part 2 perception node: GT-free RGB-D 6-DoF grasp estimation & 2-step pre-grasp refinement.

Services (`cobot2_msgs`):
  - `/cobot2/estimate_grasp`  (`cobot2_msgs/srv/EstimateGrasp`) — click, two-finger drag, manual override, remote seg
  - `/cobot2/refine_grasp`    (`cobot2_msgs/srv/RefineGrasp`)   — 2-step closed-loop pre-grasp look-again re-centering
  - `/cobot2/query_point_3d`  (`cobot2_msgs/srv/QueryPoint3D`)  — single pixel 3D backprojection in `base_link`

Published Topics:
  - `/cobot2/primary_target`   (`cobot2_msgs/msg/GraspTarget`)
  - `/cobot2/secondary_target` (`cobot2_msgs/msg/GraspTarget`)
  - `/cobot2/grasp_overlay`    (`sensor_msgs/msg/Image`)

Subscribed Topics:
  - `/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`, `/camera/color/camera_info`
  - `/clicked_point` (`geometry_msgs/msg/PointStamped`, RViz2 3D Publish Point)
  - `/seg/target_uv` (`geometry_msgs/msg/PointStamped`), `/seg/target_cloud` (`sensor_msgs/msg/PointCloud2`),
    `/seg/detections_3d` (`vision_msgs/msg/Detection3DArray`)
"""

from __future__ import annotations

import argparse
import math
import struct
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from typing import Any

from .grasp_6dof_gpg import Gpg6DSelection
from .grasp_6dof_selector import Grasp6DConfig, Grasp6DSelection
from .grasp_cgn_backend import (
    CgnConfig,
    CgnSelection,
    ContactGraspNetBackend,
    estimate_grasp_cgn,
)
from .grasp_geometry import (
    backproject_pixel_to_base,
    compute_drag_grasp_base,
    depth_image_to_meters,
    estimate_grasp_from_cloud_base,
    make_wrist_reach_checker,
    estimate_grasp_from_rgbd_click,
    pointcloud2_xyz_to_numpy,
)
from .grasp_overlay import render_grasp_overlay
from .grasp_refine import refine_grasp_from_close_rgbd
from .surface_normal import estimate_press_target_from_rgbd_click
from .grasp_types import (
    GraspEstimate,
    RefineDiagnostics,
    build_topdown_grasp_quat,
    estimate_from_ros_msg,
    estimate_to_ros_msg,
)

try:
    import rclpy
    from cobot2_msgs.action import SegmentAtPixel
    from cobot2_msgs.msg import GraspTarget
    from cobot2_msgs.srv import EstimateGrasp, QueryPoint3D, RefineGrasp
    from cv_bridge import CvBridge
    from geometry_msgs.msg import Point, PointStamped
    from rcl_interfaces.msg import SetParametersResult
    from rclpy.action import ActionClient
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField
    from std_msgs.msg import ColorRGBA
    import tf2_ros
    from visualization_msgs.msg import Marker, MarkerArray

    try:
        from vision_msgs.msg import Detection3DArray
    except Exception:
        Detection3DArray = None
    _HAS_ROS2 = True
except ImportError:
    rclpy = None
    Node = object  # type: ignore[assignment,misc]
    SetParametersResult = Any  # type: ignore[assignment,misc]
    Image = Any  # type: ignore[assignment,misc]
    CompressedImage = Any  # type: ignore[assignment,misc]
    CameraInfo = Any  # type: ignore[assignment,misc]
    PointCloud2 = Any  # type: ignore[assignment,misc]
    PointStamped = Any  # type: ignore[assignment,misc]
    EstimateGrasp = Any  # type: ignore[assignment,misc]
    RefineGrasp = Any  # type: ignore[assignment,misc]
    QueryPoint3D = Any  # type: ignore[assignment,misc]
    SegmentAtPixel = Any  # type: ignore[assignment,misc]
    Detection3DArray = None
    _HAS_ROS2 = False
from .urdf_self_filter import RG2_LINK_NAMES, UrdfMeshSelfFilter


class GraspEstimatorNode(Node):
    """Canonical ROS 2 Part 2 RGB-D 6-DoF grasp estimation & 2-step refine node."""

    def __init__(self):
        if not _HAS_ROS2:
            raise RuntimeError("ROS 2 Python dependencies (rclpy / cobot2_msgs / tf2_ros) are not available.")
        super().__init__("cobot2_grasp_estimator")
        self.cb = ReentrantCallbackGroup()
        # 원격 세그멘테이션 ActionClient 콜백이 서비스 콜백과 교착되지 않도록 별도 콜백 그룹으로 분리
        self._cb_seg_action = MutuallyExclusiveCallbackGroup()

        self.declare_parameter("perception_mode", "auto")  # auto | local_rgbd_pca | remote_seg
        self.declare_parameter("segment_action_name", "/cobot2/segment_at_pixel")
        self.declare_parameter("remote_seg_timeout_s", 4.0)
        self.declare_parameter("remote_seg_fallback_local", True)
        self.declare_parameter("floor_z_m", 0.099)
        self.declare_parameter("finger_margin_per_side_m", 0.011)
        self.declare_parameter("self_filter_mode", "urdf_mesh")  # urdf_mesh (canonical) | z_slice (legacy baseline)
        self.declare_parameter("self_filter_padding_m", 0.008)
        self.declare_parameter("depth_edge_jump_m", 0.014)  # >0: 3D depth-edge cut (canonical), <=0: legacy 2D cc
        self.declare_parameter(
            "grasp_algorithm",
            "local_antipodal",
        )  # local_antipodal | local_antipodal_6dof(_world|_hybrid) | pca_2d
        self.declare_parameter("grasp_6dof_sampling_mode", "")  # ""(별칭 자동) | camera_cone | world_z_cone | hybrid
        self.declare_parameter("grasp_6dof_max_approach_z", -0.08)  # 수평/벽면 버튼 시 0.0~1.0 완화
        self.declare_parameter("grasp_6dof_include_topdown_bonus", False)  # camera_cone 순수 시선 원뿔 유지
        self.declare_parameter("save_click_snapshot", False)  # True 시 클릭당 runs/live_clicks/<ts>_<label>/ 저장
        # 로봇 독립 기하 코어(gpg_6dof) 바깥에서 주입하는 손목 중심 최대 리치 필터 (M0609 + GripperDA_v2 기본값)
        self.declare_parameter("enable_wrist_reach_filter", True)
        self.declare_parameter("robot_shoulder_z_m", 0.1345)  # M0609 joint_1 Z (dsr_description2)
        self.declare_parameter("robot_max_reach_m", 0.779)    # M0609 L2+L3 (0.411 + 0.368)
        self.declare_parameter("robot_flange_d6_m", 0.121)    # M0609 joint_6 오프셋
        self.declare_parameter("robot_tcp_z_m", 0.222)        # Gazebo GripperDA_v2 (실기는 0.208로 오버라이드)
        self.declare_parameter("robot_pre_grasp_offset_m", 0.120)
        self.declare_parameter("robot_min_reach_margin_m", 0.050)
        # Contact-GraspNet 선택적 지연 로드 백엔드 (grasp_algorithm=contact_graspnet 일 때만 로드)
        self.declare_parameter("cgn_checkpoint_dir", "")
        self.declare_parameter("cgn_filter_mode", "filtered")  # raw | filtered
        self.declare_parameter("cgn_max_width_m", 0.095)
        self.declare_parameter("cgn_panda_grasp_depth_m", 0.1034)
        self.declare_parameter("cgn_local_regions", True)
        self.declare_parameter("cgn_forward_passes", 1)
        self.declare_parameter("cgn_device", "cuda")
        self.declare_parameter("cgn_mock_mode", False)
        self.declare_parameter("publish_self_filter_debug", True)
        self.declare_parameter("rgb_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("target_uv_topic", "/seg/target_uv")
        self.declare_parameter("target_cloud_topic", "/seg/target_cloud")
        self.declare_parameter("detections_topic", "/seg/detections_3d")
        self.declare_parameter("primary_target_topic", "/cobot2/primary_target")
        self.declare_parameter("secondary_target_topic", "/cobot2/secondary_target")
        self.declare_parameter("overlay_topic", "/cobot2/grasp_overlay")
        self.declare_parameter("seg_overlay_topic", "/seg/overlay")
        self.declare_parameter("overlay_hz", 10.0)
        self.declare_parameter("use_compressed", False)

        self.mode = str(self.get_parameter("perception_mode").value)
        self.segment_action_name = str(self.get_parameter("segment_action_name").value)
        self.remote_seg_timeout_s = max(0.2, float(self.get_parameter("remote_seg_timeout_s").value))
        self.remote_seg_fallback_local = bool(self.get_parameter("remote_seg_fallback_local").value)
        self.floor_z_m = float(self.get_parameter("floor_z_m").value)
        self.finger_margin_m = float(self.get_parameter("finger_margin_per_side_m").value)
        self.self_filter_mode = str(self.get_parameter("self_filter_mode").value).strip().lower()
        self.self_filter_padding_m = float(self.get_parameter("self_filter_padding_m").value)
        self.depth_edge_jump_m = float(self.get_parameter("depth_edge_jump_m").value)
        self.grasp_algorithm = str(self.get_parameter("grasp_algorithm").value).strip().lower()
        self.grasp_6dof_sampling_mode = str(self.get_parameter("grasp_6dof_sampling_mode").value).strip().lower()
        self.grasp_6dof_max_approach_z = max(-1.0, min(1.0, float(self.get_parameter("grasp_6dof_max_approach_z").value)))
        self.grasp_6dof_include_topdown_bonus = bool(self.get_parameter("grasp_6dof_include_topdown_bonus").value)
        self.save_click_snapshot = bool(self.get_parameter("save_click_snapshot").value)
        self.enable_wrist_reach_filter = bool(self.get_parameter("enable_wrist_reach_filter").value)
        self.robot_shoulder_z_m = float(self.get_parameter("robot_shoulder_z_m").value)
        self.robot_max_reach_m = float(self.get_parameter("robot_max_reach_m").value)
        self.robot_flange_d6_m = float(self.get_parameter("robot_flange_d6_m").value)
        self.robot_tcp_z_m = float(self.get_parameter("robot_tcp_z_m").value)
        self.robot_pre_grasp_offset_m = float(self.get_parameter("robot_pre_grasp_offset_m").value)
        self.robot_min_reach_margin_m = float(self.get_parameter("robot_min_reach_margin_m").value)
        self.cgn_checkpoint_dir = str(self.get_parameter("cgn_checkpoint_dir").value).strip()
        self.cgn_filter_mode = str(self.get_parameter("cgn_filter_mode").value).strip().lower()
        self.cgn_max_width_m = float(self.get_parameter("cgn_max_width_m").value)
        self.cgn_panda_grasp_depth_m = float(self.get_parameter("cgn_panda_grasp_depth_m").value)
        self.cgn_local_regions = bool(self.get_parameter("cgn_local_regions").value)
        self.cgn_forward_passes = max(1, int(self.get_parameter("cgn_forward_passes").value))
        self.cgn_device = str(self.get_parameter("cgn_device").value).strip() or "cuda"
        self.cgn_mock_mode = bool(self.get_parameter("cgn_mock_mode").value)
        self._cgn_backend: Optional[ContactGraspNetBackend] = None
        self._cgn_backend_cfg: Optional[CgnConfig] = None
        self.publish_sf_debug = bool(self.get_parameter("publish_self_filter_debug").value)
        self.use_compressed = bool(self.get_parameter("use_compressed").value)
        self.add_on_set_parameters_callback(self._on_params)

        self.urdf_self_filter: Optional[UrdfMeshSelfFilter] = None
        try:
            self.urdf_self_filter = UrdfMeshSelfFilter.from_rg2_urdf(
                default_padding_m=self.self_filter_padding_m
            )
        except Exception as exc:
            self.get_logger().warning(f"URDF STL Self-Filter 초기화 실패(z_slice 폴백 사용): {exc}")

        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.lock = threading.Lock()
        self.depth_cond = threading.Condition(self.lock)
        self.latest_rgb: Optional[np.ndarray] = None
        self._latest_rgb_msg: Optional[Image] = None
        self._latest_rgb_comp_bytes: Optional[bytes] = None
        self._latest_rgb_comp_mono: float = 0.0
        self._decoded_rgb_mono: float = -1.0
        self._latest_rgb_stamp = None
        self._decoded_rgb_stamp = None
        self.latest_depth_m: Optional[np.ndarray] = None
        self._latest_depth_msg: Optional[Image] = None
        self._latest_depth_comp: Optional[Tuple[bytes, str]] = None
        self._decoded_depth_mono: float = -1.0
        self._latest_depth_stamp = None
        self._decoded_depth_stamp = None
        self._latest_rgb_mono: float = 0.0
        self.latest_depth_mono: float = 0.0
        self.latest_info: Optional[Tuple[float, float, float, float]] = None
        self._latest_info_msg: Optional[CameraInfo] = None
        self.latest_cam_frame: str = "camera_color_optical_frame"
        self.latest_seg_dets_3d: List[Tuple[np.ndarray, str, float]] = []
        self.primary_target: Optional[GraspEstimate] = None
        self.secondary_target: Optional[GraspEstimate] = None
        self.last_recommended_open_m: Optional[float] = None
        self.last_click_uv: Optional[Tuple[int, int]] = None
        self.last_drag_uv: Optional[Tuple[int, int]] = None
        self._pending_remote_meta: Optional[dict] = None
        self._target_gen: int = 0

        self.primary_pub = self.create_publisher(
            GraspTarget, str(self.get_parameter("primary_target_topic").value), 10
        )
        self.secondary_pub = self.create_publisher(
            GraspTarget, str(self.get_parameter("secondary_target_topic").value), 10
        )
        overlay_topic = str(self.get_parameter("overlay_topic").value)
        self.overlay_pub = self.create_publisher(
            Image, overlay_topic, qos_profile_sensor_data
        )
        self.overlay_comp_pub = self.create_publisher(
            CompressedImage, f"{overlay_topic}/compressed", qos_profile_sensor_data
        )
        seg_overlay_topic = str(self.get_parameter("seg_overlay_topic").value)
        self.seg_overlay_pub = self.create_publisher(
            Image, seg_overlay_topic, qos_profile_sensor_data
        )
        self.seg_overlay_comp_pub = self.create_publisher(
            CompressedImage, f"{seg_overlay_topic}/compressed", qos_profile_sensor_data
        )
        self.sf_markers_pub = self.create_publisher(MarkerArray, "/cobot2/self_filter_markers", 10)
        self.sf_cloud_pub = self.create_publisher(PointCloud2, "/cobot2/self_filter_cloud", 10)
        self.uv_fwd_pub = self.create_publisher(
            PointStamped, str(self.get_parameter("target_uv_topic").value), 10
        )

        rgb_topic = str(self.get_parameter("rgb_topic").value)
        depth_topic = str(self.get_parameter("depth_topic").value)
        if self.use_compressed:
            rgb_comp = rgb_topic if rgb_topic.endswith("/compressed") else f"{rgb_topic}/compressed"
            dep_comp = depth_topic if depth_topic.endswith("/compressedDepth") else f"{depth_topic}/compressedDepth"
            self.create_subscription(
                CompressedImage, rgb_comp, self._on_rgb_compressed,
                qos_profile_sensor_data, callback_group=self.cb,
            )
            self.create_subscription(
                CompressedImage, dep_comp, self._on_depth_compressed,
                qos_profile_sensor_data, callback_group=self.cb,
            )
            self.get_logger().info(f"Compressed 모드 활성: rgb={rgb_comp}, depth={dep_comp}")
        else:
            self.create_subscription(
                Image, rgb_topic, self._on_rgb,
                qos_profile_sensor_data, callback_group=self.cb,
            )
            self.create_subscription(
                Image, depth_topic, self._on_depth,
                qos_profile_sensor_data, callback_group=self.cb,
            )
        self.create_subscription(
            CameraInfo, str(self.get_parameter("camera_info_topic").value), self._on_info,
            qos_profile_sensor_data, callback_group=self.cb,
        )
        self.create_subscription(
            PointStamped, str(self.get_parameter("target_uv_topic").value), self._on_target_uv,
            10, callback_group=self.cb,
        )
        self.create_subscription(
            PointStamped, "/clicked_point", self._on_rviz_clicked_point,
            10, callback_group=self.cb,
        )
        self.create_subscription(
            PointCloud2, str(self.get_parameter("target_cloud_topic").value), self._on_seg_cloud,
            qos_profile_sensor_data, callback_group=self.cb,
        )
        if Detection3DArray is not None:
            self.create_subscription(
                Detection3DArray, str(self.get_parameter("detections_topic").value), self._on_seg_det3d,
                qos_profile_sensor_data, callback_group=self.cb,
            )

        self.create_service(
            EstimateGrasp, "/cobot2/estimate_grasp", self._srv_estimate_grasp, callback_group=self.cb
        )
        self.create_service(
            RefineGrasp, "/cobot2/refine_grasp", self._srv_refine_grasp, callback_group=self.cb
        )
        self.create_service(
            QueryPoint3D, "/cobot2/query_point_3d", self._srv_query_point_3d, callback_group=self.cb
        )
        self._act_segment = ActionClient(
            self,
            SegmentAtPixel,
            self.segment_action_name,
            callback_group=self._cb_seg_action,
        )

        hz = max(1.0, float(self.get_parameter("overlay_hz").value))
        self.create_timer(1.0 / hz, self._tick_overlay, callback_group=self.cb)
        self.get_logger().info(
            f"cobot2_grasp_estimator ready (canonical services) | mode={self.mode} "
            f"self_filter={self.self_filter_mode} (urdf_loaded={self.urdf_self_filter is not None}) "
            f"floor_z={self.floor_z_m:.3f}m"
        )

    def _on_params(self, params) -> SetParametersResult:
        for p in params:
            if p.name == "perception_mode":
                self.mode = str(p.value)
            elif p.name == "remote_seg_timeout_s":
                self.remote_seg_timeout_s = max(0.2, float(p.value))
            elif p.name == "remote_seg_fallback_local":
                self.remote_seg_fallback_local = bool(p.value)
            elif p.name == "floor_z_m":
                self.floor_z_m = float(p.value)
            elif p.name == "finger_margin_per_side_m":
                self.finger_margin_m = max(0.004, float(p.value))
            elif p.name == "self_filter_mode":
                val = str(p.value).strip().lower()
                if val not in ("urdf_mesh", "z_slice"):
                    return SetParametersResult(successful=False, reason="self_filter_mode must be urdf_mesh or z_slice")
                self.self_filter_mode = val
            elif p.name == "self_filter_padding_m":
                self.self_filter_padding_m = max(0.0, min(0.04, float(p.value)))
            elif p.name == "depth_edge_jump_m":
                self.depth_edge_jump_m = max(0.0, min(0.10, float(p.value)))
            elif p.name == "grasp_algorithm":
                val = str(p.value).strip().lower()
                allowed = (
                    "local_antipodal",
                    "local_antipodal_6dof",
                    "local_antipodal_6dof_world",
                    "local_antipodal_6dof_hybrid",
                    "gpg_6dof",
                    "contact_graspnet",
                    "pca_2d",
                )
                if val not in allowed:
                    return SetParametersResult(
                        successful=False,
                        reason=f"grasp_algorithm must be one of {allowed}",
                    )
                self.grasp_algorithm = val
            elif p.name == "grasp_6dof_sampling_mode":
                val = str(p.value).strip().lower()
                if val not in ("", "camera_cone", "world_z_cone", "hybrid"):
                    return SetParametersResult(
                        successful=False,
                        reason="grasp_6dof_sampling_mode must be '', camera_cone, world_z_cone, or hybrid",
                    )
                self.grasp_6dof_sampling_mode = val
            elif p.name == "grasp_6dof_max_approach_z":
                self.grasp_6dof_max_approach_z = max(-1.0, min(1.0, float(p.value)))
            elif p.name == "grasp_6dof_include_topdown_bonus":
                self.grasp_6dof_include_topdown_bonus = bool(p.value)
            elif p.name == "save_click_snapshot":
                self.save_click_snapshot = bool(p.value)
            elif p.name == "enable_wrist_reach_filter":
                self.enable_wrist_reach_filter = bool(p.value)
            elif p.name == "robot_shoulder_z_m":
                self.robot_shoulder_z_m = float(p.value)
            elif p.name == "robot_max_reach_m":
                self.robot_max_reach_m = max(0.1, float(p.value))
            elif p.name == "robot_flange_d6_m":
                self.robot_flange_d6_m = max(0.0, float(p.value))
            elif p.name == "robot_tcp_z_m":
                self.robot_tcp_z_m = max(0.0, float(p.value))
            elif p.name == "robot_pre_grasp_offset_m":
                self.robot_pre_grasp_offset_m = max(0.0, float(p.value))
            elif p.name == "robot_min_reach_margin_m":
                self.robot_min_reach_margin_m = float(p.value)
            elif p.name == "cgn_checkpoint_dir":
                self.cgn_checkpoint_dir = str(p.value).strip()
            elif p.name == "cgn_filter_mode":
                val = str(p.value).strip().lower()
                if val not in ("raw", "filtered"):
                    return SetParametersResult(successful=False, reason="cgn_filter_mode must be raw or filtered")
                self.cgn_filter_mode = val
            elif p.name == "cgn_max_width_m":
                self.cgn_max_width_m = max(0.02, min(0.11, float(p.value)))
            elif p.name == "cgn_panda_grasp_depth_m":
                self.cgn_panda_grasp_depth_m = max(0.0, min(0.25, float(p.value)))
            elif p.name == "cgn_local_regions":
                self.cgn_local_regions = bool(p.value)
            elif p.name == "cgn_forward_passes":
                self.cgn_forward_passes = max(1, int(p.value))
            elif p.name == "cgn_device":
                self.cgn_device = str(p.value).strip() or "cuda"
            elif p.name == "cgn_mock_mode":
                self.cgn_mock_mode = bool(p.value)
            elif p.name == "publish_self_filter_debug":
                self.publish_sf_debug = bool(p.value)
        return SetParametersResult(successful=True)

    def _get_cgn_backend(self) -> ContactGraspNetBackend:
        """현재 Dynamic Parameter에 동기화된 지연 로드 Contact-GraspNet 백엔드를 반환한다."""
        cfg = CgnConfig(
            checkpoint_dir=self.cgn_checkpoint_dir,
            filter_mode=self.cgn_filter_mode,
            max_width_m=self.cgn_max_width_m,
            panda_grasp_depth_m=self.cgn_panda_grasp_depth_m,
            local_regions=self.cgn_local_regions,
            forward_passes=self.cgn_forward_passes,
            device=self.cgn_device,
            mock_mode=self.cgn_mock_mode,
        )
        if self._cgn_backend is None or self._cgn_backend_cfg != cfg:
            self._cgn_backend = ContactGraspNetBackend(cfg)
            self._cgn_backend_cfg = cfg
        return self._cgn_backend

    def _build_wrist_reach_checker(self):
        """`gpg_6dof`용 손목 중심 최대 리치 필터 콜백을 반환한다(비활성화 시 None)."""
        if not self.enable_wrist_reach_filter:
            return None
        return make_wrist_reach_checker(
            shoulder_z_m=self.robot_shoulder_z_m,
            max_reach_m=self.robot_max_reach_m,
            flange_plus_tcp_m=self.robot_flange_d6_m + self.robot_tcp_z_m,
            pre_grasp_offset_m=self.robot_pre_grasp_offset_m,
            min_margin_m=self.robot_min_reach_margin_m,
        )

    def _build_cfg_6d(self) -> Optional[Grasp6DConfig]:
        """`grasp_algorithm`이 6-DoF 옵트인 모드일 때 Dynamic Parameter 기반 `Grasp6DConfig`를 구성합니다."""
        alg = (self.grasp_algorithm or "").strip().lower()
        if not alg.startswith("local_antipodal_6dof"):
            return None
        if self.grasp_6dof_sampling_mode in ("camera_cone", "world_z_cone", "hybrid"):
            mode = self.grasp_6dof_sampling_mode
            if (alg.endswith("_world") and mode != "world_z_cone") or (
                alg.endswith("_hybrid") and mode != "hybrid"
            ):
                self.get_logger().warning(
                    f"grasp_algorithm='{alg}' 별칭이 grasp_6dof_sampling_mode='{mode}' 오버라이드로 대체됩니다 "
                    "(별칭을 쓰려면 sampling_mode=''로 설정)."
                )
        elif alg.endswith("_world"):
            mode = "world_z_cone"
        elif alg.endswith("_hybrid"):
            mode = "hybrid"
        else:
            mode = "camera_cone"
        return Grasp6DConfig(
            sampling_mode=mode,
            max_world_approach_z=float(self.grasp_6dof_max_approach_z),
            include_topdown_bonus=bool(self.grasp_6dof_include_topdown_bonus),
        )

    def _lookup_rg2_link_transforms(self, stamp=None) -> Dict[str, np.ndarray]:
        tfs: Dict[str, np.ndarray] = {}
        for lname in RG2_LINK_NAMES:
            T = self._lookup_T_base_cam(lname, stamp)
            if T is not None:
                tfs[lname] = T
        return tfs

    def _publish_self_filter_debug(
        self,
        diag: Optional[RefineDiagnostics],
        link_tfs: Dict[str, np.ndarray],
    ) -> None:
        if not self.publish_sf_debug or diag is None:
            return
        now_msg = self.get_clock().now().to_msg()

        # 1) 3D URDF STL convex-hull TRIANGLE_LIST markers for RViz2
        if self.urdf_self_filter is not None and link_tfs:
            ma = MarkerArray()
            meshes = self.urdf_self_filter.get_world_meshes(link_tfs, padding_m=diag.padding_m)
            for idx, (lname, (verts, simplices)) in enumerate(meshes.items()):
                m = Marker()
                m.header.stamp = now_msg
                m.header.frame_id = "base_link"
                m.ns = "rg2_urdf_self_filter"
                m.id = idx
                m.type = Marker.TRIANGLE_LIST
                m.action = Marker.ADD
                m.scale.x = m.scale.y = m.scale.z = 1.0
                m.color = ColorRGBA(r=0.15, g=0.82, b=0.95, a=0.35)
                pts_list = []
                for tri in simplices:
                    for vi in tri:
                        v = verts[int(vi)]
                        pts_list.append(Point(x=float(v[0]), y=float(v[1]), z=float(v[2])))
                m.points = pts_list
                ma.markers.append(m)
            self.sf_markers_pub.publish(ma)

        # 2) Color-coded debug PointCloud2 (Green=object, OrangeRed=self-removed, Blue=neighbors)
        chunks: List[Tuple[np.ndarray, Tuple[int, int, int]]] = [
            (diag.target_obj_base, (40, 235, 110)),
            (diag.removed_self_base, (255, 75, 45)),
            (diag.neighbor_obs_base, (70, 150, 255)),
        ]
        total = sum(arr.shape[0] for arr, _ in chunks if arr.size > 0)
        if total == 0:
            return
        buf = bytearray(total * 16)
        off = 0
        for arr, (r, g, b) in chunks:
            if arr.size == 0:
                continue
            rgb_u32 = (int(r) << 16) | (int(g) << 8) | int(b)
            for p in arr:
                struct.pack_into("<fffI", buf, off, float(p[0]), float(p[1]), float(p[2]), rgb_u32)
                off += 16
        pc = PointCloud2()
        pc.header.stamp = now_msg
        pc.header.frame_id = "base_link"
        pc.height = 1
        pc.width = total
        pc.is_dense = True
        pc.is_bigendian = False
        pc.point_step = 16
        pc.row_step = 16 * total
        pc.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=12, datatype=PointField.UINT32, count=1),
        ]
        pc.data = bytes(buf)
        self.sf_cloud_pub.publish(pc)

    def _stamp_is_usable(self, stamp) -> bool:
        """멀티 PC 시계 오차가 크면 엉뚱한 과거 자세를 조회하게 되므로 허용 범위(-0.05..0.5s) 내에만 사용."""
        try:
            age_s = (self.get_clock().now() - rclpy.time.Time.from_msg(stamp)).nanoseconds * 1e-9
        except Exception:
            return False
        if -0.05 <= age_s <= 0.5:
            return True
        self.get_logger().warning(
            f"깊이 영상 촬영 시각이 현재와 {age_s:+.2f}초 차이 납니다. 최신 TF로 폴백합니다 (시계 동기화 확인).",
            throttle_duration_sec=5.0,
        )
        return False

    def _lookup_T_base_cam(self, frame_id: str, stamp=None) -> Optional[np.ndarray]:
        """`stamp` 지정 시 촬영 시각 TF 우선 조회, 불가 시 최신 TF 폴백."""
        src = frame_id.strip("/") or "camera_color_optical_frame"
        try:
            tf = None
            if stamp is not None and (getattr(stamp, "sec", 0) or getattr(stamp, "nanosec", 0)) and self._stamp_is_usable(stamp):
                try:
                    tf = self.tf_buffer.lookup_transform("base_link", src, rclpy.time.Time.from_msg(stamp))
                except Exception:
                    tf = None
            if tf is None:
                tf = self.tf_buffer.lookup_transform("base_link", src, rclpy.time.Time())
            t = tf.transform.translation
            q = tf.transform.rotation
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            T[:3, 3] = [t.x, t.y, t.z]
            return T
        except Exception:
            return None

    def _on_rgb(self, msg: Image) -> None:
        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception:
            return
        with self.lock:
            self.latest_rgb = rgb
            self._latest_rgb_msg = msg
            self._latest_rgb_mono = time.monotonic()
            self._decoded_rgb_mono = self._latest_rgb_mono
            self._latest_rgb_stamp = msg.header.stamp
            self._decoded_rgb_stamp = msg.header.stamp

    def _on_rgb_compressed(self, msg: CompressedImage) -> None:
        # 30Hz 전 프레임 즉시 디코딩을 피하고 raw 바이트만 보관 -> _tick_overlay(10Hz)에서 지연 디코딩
        if not msg.data:
            return
        raw_bytes = bytes(msg.data)
        now = time.monotonic()
        with self.lock:
            self._latest_rgb_comp_bytes = raw_bytes
            self._latest_rgb_comp_mono = now
            self._latest_rgb_mono = now
            self._latest_rgb_stamp = msg.header.stamp

    def _get_latest_rgb_with_stamp(self) -> Tuple[Optional[np.ndarray], Any]:
        with self.lock:
            raw_bytes = self._latest_rgb_comp_bytes
            comp_mono = self._latest_rgb_comp_mono
            dec_mono = self._decoded_rgb_mono
            cached = self.latest_rgb
            stamp = self._latest_rgb_stamp
            cached_stamp = self._decoded_rgb_stamp
        if raw_bytes is not None and comp_mono > dec_mono:
            import cv2

            try:
                buf = np.frombuffer(raw_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    with self.lock:
                        self.latest_rgb = rgb
                        self._decoded_rgb_mono = comp_mono
                        self._decoded_rgb_stamp = stamp
                    return rgb, stamp
            except Exception:
                return cached, cached_stamp
        return cached, cached_stamp

    def _get_latest_rgb(self) -> Optional[np.ndarray]:
        rgb, _ = self._get_latest_rgb_with_stamp()
        return rgb

    def _on_depth(self, msg: Image) -> None:
        try:
            raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            dm = depth_image_to_meters(raw)
        except Exception:
            return
        with self.depth_cond:
            self.latest_depth_m = dm
            self._latest_depth_msg = msg
            self._latest_depth_comp = None
            self.latest_depth_mono = time.monotonic()
            self._decoded_depth_mono = self.latest_depth_mono
            self._latest_depth_stamp = msg.header.stamp
            self._decoded_depth_stamp = msg.header.stamp
            self.depth_cond.notify_all()

    def _on_depth_compressed(self, msg: CompressedImage) -> None:
        # 30Hz 1280x720 16-bit PNG 상시 디코딩(CPU 100%)을 방지: 바이트만 저장하고 클릭/Refine 시 지연 디코딩
        if len(msg.data) <= 12:
            return
        raw_bytes = bytes(msg.data)
        fmt = str(msg.format or "")
        with self.depth_cond:
            self._latest_depth_comp = (raw_bytes, fmt)
            self.latest_depth_mono = time.monotonic()
            self._latest_depth_stamp = msg.header.stamp
            self.depth_cond.notify_all()

    def _get_latest_depth_with_stamp(self) -> Tuple[Optional[np.ndarray], Any]:
        with self.lock:
            comp = self._latest_depth_comp
            d_mono = self.latest_depth_mono
            dec_mono = self._decoded_depth_mono
            cached = self.latest_depth_m
            stamp = self._latest_depth_stamp
            cached_stamp = self._decoded_depth_stamp
        if comp is not None and d_mono > dec_mono:
            import cv2

            raw_bytes, fmt = comp
            try:
                buf = np.frombuffer(raw_bytes, dtype=np.uint8)
                fmt_l = fmt.lower()
                payload = buf[12:] if "compresseddepth" in fmt_l else buf
                raw = cv2.imdecode(payload, cv2.IMREAD_UNCHANGED)
                if raw is None and "compresseddepth" not in fmt_l and buf.size > 12:
                    raw = cv2.imdecode(buf[12:], cv2.IMREAD_UNCHANGED)
                if raw is not None:
                    dm = depth_image_to_meters(raw)
                    with self.lock:
                        self.latest_depth_m = dm
                        self._decoded_depth_mono = d_mono
                        self._decoded_depth_stamp = stamp
                    return dm, stamp
            except Exception:
                return cached, cached_stamp
        return cached, cached_stamp

    def _get_latest_depth_m(self) -> Optional[np.ndarray]:
        dm, _ = self._get_latest_depth_with_stamp()
        return dm

    def _on_info(self, msg: CameraInfo) -> None:
        intr = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))
        with self.lock:
            self.latest_info = intr
            self._latest_info_msg = msg
            if msg.header.frame_id:
                self.latest_cam_frame = msg.header.frame_id

    def _on_seg_det3d(self, msg) -> None:
        parsed: List[Tuple[np.ndarray, str, float]] = []
        for det in msg.detections:
            pos = det.bbox.center.position
            c = np.array([float(pos.x), float(pos.y), float(pos.z)], dtype=np.float64)
            lbl, sc = "", 0.0
            if det.results:
                hyp = det.results[0].hypothesis
                lbl = str(hyp.class_id or "").strip()
                sc = float(hyp.score)
            parsed.append((c, lbl, sc))
        with self.lock:
            self.latest_seg_dets_3d = parsed

    def _publish_target(self, est: GraspEstimate, role: str = "primary", open_width_m: Optional[float] = None):
        msg = estimate_to_ros_msg(est, stamp_msg=self.get_clock().now().to_msg())
        with self.lock:
            if role == "secondary":
                self.secondary_target = est
            else:
                self.primary_target = est
                self.last_recommended_open_m = open_width_m
        if role == "secondary":
            self.secondary_pub.publish(msg)
        else:
            self.primary_pub.publish(msg)
        return msg

    def _on_seg_cloud(self, msg: PointCloud2) -> None:
        if self.mode == "local_rgbd_pca":
            return
        now = time.monotonic()
        with self.lock:
            meta = self._pending_remote_meta
            if meta is None:
                return
            dt = now - meta.get("t", 0.0)
            if dt > 3.5:
                self._pending_remote_meta = None
                return
            if dt < 0.12:
                return
            self._pending_remote_meta = None
            dets_3d = list(self.latest_seg_dets_3d)
            cam_frame = msg.header.frame_id or self.latest_cam_frame

        T_base_cam = self._lookup_T_base_cam(cam_frame)
        if T_base_cam is None:
            return
        pts_cam = pointcloud2_xyz_to_numpy(msg)
        if pts_cam.shape[0] < 8:
            return
        pts_base = (pts_cam @ T_base_cam[:3, :3].T) + T_base_cam[:3, 3]
        label = meta.get("label") or "object"
        score = 85.0
        if dets_3d:
            cloud_c = np.median(pts_cam, axis=0)
            best_d, best_lbl, best_sc = 0.15, "", 0.0
            for c, lbl, sc in dets_3d:
                d = float(np.linalg.norm(c - cloud_c))
                if d < best_d and lbl:
                    best_d, best_lbl, best_sc = d, lbl, sc
            if best_lbl:
                label = best_lbl
                if best_sc > 0.0:
                    score = round(best_sc * 100.0, 1)
        est = estimate_grasp_from_cloud_base(
            pts_base,
            floor_z_m=self.floor_z_m,
            label=label,
            source="universal_seg_tools+pca2d",
            score=score,
        )
        self._publish_target(est, role=meta.get("role", "primary"))

    def _on_target_uv(self, msg: PointStamped) -> None:
        if msg.header.frame_id == "cobot2_estimator_self":
            return
        self._estimate_from_click(
            u=int(round(msg.point.x)),
            v=int(round(msg.point.y)),
            role="primary",
            label="object",
            forward_uv=False,
        )

    def _on_rviz_clicked_point(self, msg: PointStamped) -> None:
        src_frame = (msg.header.frame_id or "base_link").strip("/")
        pt = np.array([float(msg.point.x), float(msg.point.y), float(msg.point.z)], dtype=np.float64)
        if src_frame != "base_link":
            T_b_s = self._lookup_T_base_cam(src_frame)
            if T_b_s is None:
                self.get_logger().warning(f"RViz /clicked_point TF lookup failed: base_link <- {src_frame}")
                return
            pt = (T_b_s @ np.append(pt, 1.0))[:3]
        with self.lock:
            prev = self.primary_target
        w_m = prev.width_m if (prev is not None and prev.grasp_ok) else 0.055
        quat = prev.quat_xyzw if (prev is not None and prev.grasp_ok) else build_topdown_grasp_quat(0.0)
        h_m = max(0.025, float(pt[2]) - self.floor_z_m + 0.020)
        est = GraspEstimate(
            grasp_ok=True,
            name="rviz_point",
            source="manual_rviz_3d",
            frame_id="base_link",
            position_m=(round(float(pt[0]), 5), round(float(pt[1]), 5), round(max(float(pt[2]), self.floor_z_m + 0.020), 5)),
            quat_xyzw=quat,
            width_m=w_m,
            height_m=round(h_m, 4),
            grasp_z_override_m=round(float(pt[2]), 5),
            score=100.0,
        )
        self._publish_target(est, role="primary")
        self.get_logger().info(
            f"RViz 3D grasp target: xyz=({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f})m W={w_m * 1000:.0f}mm"
        )

    def _estimate_from_click(
        self,
        *,
        u: int,
        v: int,
        role: str = "primary",
        label: str = "object",
        drag_uv: Optional[Tuple[int, int]] = None,
        drag_defines_span: bool = True,
        pin_click_center: bool = False,
        override_width_m: Optional[float] = None,
        override_grasp_z_m: Optional[float] = None,
        override_quat_xyzw: Optional[Tuple[float, float, float, float]] = None,
        forward_uv: bool = True,
    ) -> GraspEstimate:
        t_clk0 = time.perf_counter()
        dm, depth_stamp = self._get_latest_depth_with_stamp()
        t_dec_ms = (time.perf_counter() - t_clk0) * 1000.0
        with self.lock:
            intr = self.latest_info
            cam_frame = self.latest_cam_frame
            self.last_click_uv = (u, v)
            self.last_drag_uv = drag_uv

        T_base_cam = self._lookup_T_base_cam(cam_frame, depth_stamp)
        eff_yaw = None
        eff_width = override_width_m
        eff_center_xy = None
        if drag_uv is not None and dm is not None and intr is not None and T_base_cam is not None:
            drag_res = compute_drag_grasp_base(dm, u, v, drag_uv[0], drag_uv[1], intr, T_base_cam)
            if drag_res is not None:
                d_center, d_yaw, d_width = drag_res
                eff_yaw = d_yaw
                if drag_defines_span:
                    eff_center_xy = d_center
                    if eff_width is None:
                        eff_width = d_width

        is_manual_drag = (drag_uv is not None) or (override_quat_xyzw is not None)
        if forward_uv and self.mode == "auto" and not is_manual_drag:
            with self.lock:
                self._pending_remote_meta = {
                    "t": time.monotonic(),
                    "role": role,
                    "label": label,
                }
            pt = PointStamped()
            pt.header.stamp = self.get_clock().now().to_msg()
            pt.header.frame_id = "cobot2_estimator_self"
            pt.point.x = float(u)
            pt.point.y = float(v)
            self.uv_fwd_pub.publish(pt)

        if dm is None or intr is None or T_base_cam is None:
            est = GraspEstimate(
                grasp_ok=False,
                reason="깊이 영상·CameraInfo 또는 TF(base_link←camera)가 아직 수신되지 않았습니다.",
                name=label,
                source="rgbd_click_3d_cc_pca",
            )
            self._publish_target(est, role=role)
            return est

        cfg_6d = self._build_cfg_6d()
        want_6d_dbg = cfg_6d is not None
        t_est0 = time.perf_counter()
        res_est = estimate_grasp_from_rgbd_click(
            dm, u, v, intr, T_base_cam,
            floor_z_m=self.floor_z_m,
            label=label or "object",
            override_yaw_deg=eff_yaw,
            override_width_m=eff_width,
            override_center_xy_m=eff_center_xy,
            override_grasp_z_m=override_grasp_z_m,
            override_quat_xyzw=override_quat_xyzw,
            pin_click_center=bool(pin_click_center),
            depth_edge_jump_m=self.depth_edge_jump_m,
            grasp_algorithm=self.grasp_algorithm,
            config_6d=cfg_6d,
            return_debug=want_6d_dbg,
        )
        t_est_ms = (time.perf_counter() - t_est0) * 1000.0
        if want_6d_dbg:
            est, dbg = res_est
            sel6d = dbg.get("selection_6d")
            if sel6d is not None:
                best = sel6d.best
                best_cam = next((c for c in sel6d.top_candidates if c.sampling_source == "camera_cone"), None)
                cam_note = ""
                if best is not None and best_cam is not None and best_cam is not best:
                    cam_note = (
                        f" | best_cam_cone={best_cam.score:.1f}(tilt={best_cam.tilt_deg:.1f}°,"
                        f"cam={best_cam.cam_angle_deg:.1f}°,d={best_cam.grip_dist_m*1000:.0f}mm)"
                    )
                if best is not None:
                    self.get_logger().info(
                        f"[6DoF:{sel6d.sampling_mode}] eval={sel6d.total_evaluated} pass={sel6d.passed_count} "
                        f"t_dec={t_dec_ms:.0f}ms t_est={t_est_ms:.0f}ms "
                        f"chosen={best.sampling_source} score={best.score:.1f} tilt={best.tilt_deg:.1f}° "
                        f"cam={best.cam_angle_deg:.1f}° W={best.width_m*1000:.1f}mm "
                        f"grip_dist={best.grip_dist_m*1000:.1f}mm parts={best.parts}{cam_note} "
                        f"rej={sel6d.rejected_reasons}"
                    )
                else:
                    self.get_logger().warning(
                        f"[6DoF:{sel6d.sampling_mode}] NO_CAND eval={sel6d.total_evaluated} "
                        f"t_dec={t_dec_ms:.0f}ms t_est={t_est_ms:.0f}ms "
                        f"rej={sel6d.rejected_reasons} reason={sel6d.nbv_reason}"
                    )
        else:
            est = res_est
        self._publish_target(est, role=role)
        return est

    def _wait_future(self, future, timeout_s: float) -> Tuple[bool, Any]:
        """별도 콜백 그룹의 Action future 완료를 타임아웃까지 대기합니다."""
        if future.done():
            return True, future.result()
        evt = threading.Event()
        future.add_done_callback(lambda _f: evt.set())
        if not evt.wait(timeout=max(0.0, float(timeout_s))):
            return False, None
        return True, future.result()

    def _build_segment_snapshot_msgs(
        self,
    ) -> Tuple[Optional[Image], Optional[Image], Optional[CameraInfo], str, Any]:
        """클릭/요청 시점의 RGB·Depth·CameraInfo 스냅샷 메시지를 구성합니다."""
        with self.lock:
            rgb_msg = self._latest_rgb_msg
            depth_msg = self._latest_depth_msg
            info_msg = self._latest_info_msg
            cam_frame = self.latest_cam_frame
            depth_stamp = self._latest_depth_stamp

        if rgb_msg is None:
            rgb_arr = self._get_latest_rgb()
            if rgb_arr is not None:
                rgb_msg = self.bridge.cv2_to_imgmsg(rgb_arr, encoding="rgb8")
                rgb_msg.header.frame_id = cam_frame
                rgb_msg.header.stamp = depth_stamp if depth_stamp is not None else self.get_clock().now().to_msg()

        if depth_msg is None:
            dm, dec_stamp = self._get_latest_depth_with_stamp()
            if dm is not None:
                depth_stamp = dec_stamp or depth_stamp
                # 2PC Action 전송량 절감을 위해 mm 단위 16UC1(2 B/px, 32FC1 대비 50%)으로 직렬화
                depth_u16 = np.clip(np.nan_to_num(dm, nan=0.0, posinf=0.0, neginf=0.0) * 1000.0, 0.0, 65535.0).astype(
                    np.uint16
                )
                depth_msg = Image()
                depth_msg.header.frame_id = cam_frame
                depth_msg.header.stamp = depth_stamp if depth_stamp is not None else self.get_clock().now().to_msg()
                depth_msg.height = int(depth_u16.shape[0])
                depth_msg.width = int(depth_u16.shape[1])
                depth_msg.encoding = "16UC1"
                depth_msg.is_bigendian = 0
                depth_msg.step = int(depth_u16.shape[1]) * 2
                depth_msg.data = depth_u16.tobytes()
        elif str(depth_msg.encoding or "").lower() == "32fc1" and depth_msg.data:
            # 비압축 Gazebo/카메라 32FC1 깊이도 16UC1로 변환해 2PC UDP 단편화 드롭을 방지
            dm = np.frombuffer(depth_msg.data, dtype=np.float32).reshape(depth_msg.height, depth_msg.width)
            depth_u16 = np.clip(np.nan_to_num(dm, nan=0.0, posinf=0.0, neginf=0.0) * 1000.0, 0.0, 65535.0).astype(
                np.uint16
            )
            conv = Image()
            conv.header = depth_msg.header
            conv.height = int(depth_u16.shape[0])
            conv.width = int(depth_u16.shape[1])
            conv.encoding = "16UC1"
            conv.is_bigendian = 0
            conv.step = int(depth_u16.shape[1]) * 2
            conv.data = depth_u16.tobytes()
            depth_msg = conv

        return rgb_msg, depth_msg, info_msg, cam_frame, depth_stamp

    def _fallback_or_fail_remote_seg(
        self,
        *,
        u: int,
        v: int,
        role: str,
        label: str,
        reason: str,
        pin_click_center: bool,
        override_width_m: Optional[float],
        override_grasp_z_m: Optional[float],
        override_quat_xyzw: Optional[Tuple[float, float, float, float]],
    ) -> GraspEstimate:
        """원격 세그 실패/타임아웃 시 설정에 따라 로컬 3D CC 폴백 또는 실패 반환."""
        if self.remote_seg_fallback_local:
            self.get_logger().warning(f"[SegmentAction] {reason} -> 로컬 3D CC 폴백 수행")
            return self._estimate_from_click(
                u=u,
                v=v,
                role=role,
                label=label,
                pin_click_center=pin_click_center,
                override_width_m=override_width_m,
                override_grasp_z_m=override_grasp_z_m,
                override_quat_xyzw=override_quat_xyzw,
                forward_uv=False,
            )
        return GraspEstimate(
            grasp_ok=False,
            reason=reason,
            name=label,
            source="segment_action_failed",
        )

    def _backproject_roi_around_mask(
        self,
        depth_msg: Image,
        info_msg: CameraInfo,
        mask_msg: Optional[Image],
        T_base_cam: np.ndarray,
        *,
        margin_px: int = 96,
        stride: int = 2,
        exclude_halo_m: float = 0.004,
    ) -> Optional[np.ndarray]:
        """스냅샷 깊이의 마스크 주변 ROI를 `base_link` 점군으로 역투영해 로컬 지지면/장애물 검사에 전달합니다.

        복잡한 2-Zone 규칙 대신 마스크 + 단순 1줄 물리 팽창(`exclude_halo_m`)만 제외해
        자기 테두리 오탐을 막고, `15~65 mm` 지지면 링 및 주변 실제 장애물은 그대로 보존합니다.
        """
        try:
            enc = str(depth_msg.encoding or "").lower()
            if enc == "16uc1" and depth_msg.data:
                d_raw = np.frombuffer(depth_msg.data, dtype=np.uint16).reshape(depth_msg.height, depth_msg.width)
                dm = depth_image_to_meters(d_raw)
            elif enc == "32fc1" and depth_msg.data:
                d_raw = np.frombuffer(depth_msg.data, dtype=np.float32).reshape(depth_msg.height, depth_msg.width)
                dm = depth_image_to_meters(d_raw)
            else:
                return None
            h, w = dm.shape[:2]
            u0, v0, u1, v1 = 0, 0, w, h
            fx, fy, cx, cy = float(info_msg.k[0]), float(info_msg.k[4]), float(info_msg.k[2]), float(info_msg.k[5])
            if fx <= 1e-6 or fy <= 1e-6:
                return None
            excl_roi: Optional[np.ndarray] = None
            if mask_msg is not None and mask_msg.data and mask_msg.height > 0 and mask_msg.width > 0:
                m_arr = np.frombuffer(mask_msg.data, dtype=np.uint8).reshape(mask_msg.height, mask_msg.width)
                ys, xs = np.nonzero(m_arr > 0)
                if ys.size > 0:
                    sx = float(w) / float(mask_msg.width)
                    sy = float(h) / float(mask_msg.height)
                    u0 = max(0, int(math.floor(float(xs.min()) * sx)) - margin_px)
                    u1 = min(w, int(math.ceil(float(xs.max()) * sx)) + margin_px + 1)
                    v0 = max(0, int(math.floor(float(ys.min()) * sy)) - margin_px)
                    v1 = min(h, int(math.ceil(float(ys.max()) * sy)) + margin_px + 1)
                    if exclude_halo_m > 0.0:
                        import cv2

                        m_bin = (m_arr > 0).astype(np.uint8)
                        if m_bin.shape != (h, w):
                            m_bin = cv2.resize(m_bin, (w, h), interpolation=cv2.INTER_NEAREST)
                        m_crop = m_bin[v0:v1, u0:u1]
                        d_mask = dm[v0:v1, u0:u1][m_crop > 0]
                        d_ok = d_mask[np.isfinite(d_mask) & (d_mask >= 0.12) & (d_mask <= 2.5)]
                        z_med = float(np.median(d_ok)) if d_ok.size > 0 else 0.45
                        r_px = int(np.clip(round(float(exclude_halo_m) * fx / max(0.15, z_med)), 2, 12))
                        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
                        excl_roi = (cv2.dilate(m_crop, k) > 0)[::stride, ::stride]
            sub = dm[v0:v1:stride, u0:u1:stride]
            valid = np.isfinite(sub) & (sub >= 0.12) & (sub <= 2.5)
            if excl_roi is not None and excl_roi.shape == valid.shape:
                valid = valid & (~excl_roi)
            if not np.any(valid):
                return None
            uu, vv = np.meshgrid(np.arange(u0, u1, stride, dtype=np.float64), np.arange(v0, v1, stride, dtype=np.float64))
            z = np.where(valid, sub, 0.0)
            pc = np.stack([(uu - cx) * z / fx, (vv - cy) * z / fy, z], axis=-1)[valid]
            return (pc @ T_base_cam[:3, :3].T) + T_base_cam[:3, 3]
        except Exception:
            return None

    def _publish_seg_overlay(
        self,
        rgb_msg: Image,
        mask_msg: Optional[Image],
        *,
        u: int,
        v: int,
        label: str,
        cam_frame: str,
    ) -> None:
        """단발 `SegmentAtPixel` 응답 마스크를 스냅샷 RGB에 합성해 `/seg/overlay`로 발행합니다."""
        want_raw = self.seg_overlay_pub.get_subscription_count() > 0
        want_comp = self.seg_overlay_comp_pub.get_subscription_count() > 0
        if not want_raw and not want_comp:
            return
        if mask_msg is None or not mask_msg.data or mask_msg.height <= 0 or mask_msg.width <= 0:
            return
        try:
            import cv2

            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8").copy()
            h, w = rgb.shape[:2]
            m_arr = np.frombuffer(mask_msg.data, dtype=np.uint8).reshape(mask_msg.height, mask_msg.width)
            if m_arr.shape[:2] != (h, w):
                m_arr = cv2.resize(m_arr, (w, h), interpolation=cv2.INTER_NEAREST)
            fg = m_arr > 0
            if np.any(fg):
                tint = np.array([0.0, 235.0, 110.0], dtype=np.float32)
                rgb[fg] = np.clip(rgb[fg].astype(np.float32) * 0.62 + tint * 0.38, 0, 255).astype(np.uint8)
                contours, _ = cv2.findContours(fg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(rgb, contours, -1, (0, 255, 140), 2)
            cv2.drawMarker(rgb, (int(u), int(v)), (255, 230, 40), cv2.MARKER_CROSS, 18, 2)
            tag = f"seg:{label or 'object'} ({int(np.count_nonzero(fg))} px)"
            cv2.putText(rgb, tag, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(rgb, tag, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 140), 2, cv2.LINE_AA)

            now_msg = self.get_clock().now().to_msg()
            if want_raw:
                out_msg = self.bridge.cv2_to_imgmsg(rgb, encoding="rgb8")
                out_msg.header.stamp = now_msg
                out_msg.header.frame_id = cam_frame
                self.seg_overlay_pub.publish(out_msg)
            if want_comp:
                ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    cmsg = CompressedImage()
                    cmsg.header.stamp = now_msg
                    cmsg.header.frame_id = cam_frame
                    cmsg.format = "jpeg"
                    cmsg.data = enc.tobytes()
                    self.seg_overlay_comp_pub.publish(cmsg)
        except Exception as exc:
            self.get_logger().warning(f"[SegmentAction] seg overlay 발행 실패: {exc}")

    def _estimate_via_segment_action(
        self,
        *,
        u: int,
        v: int,
        role: str = "primary",
        label: str = "object",
        pin_click_center: bool = False,
        override_width_m: Optional[float] = None,
        override_grasp_z_m: Optional[float] = None,
        override_quat_xyzw: Optional[Tuple[float, float, float, float]] = None,
    ) -> GraspEstimate:
        """정식 `SegmentAtPixel` Action으로 요청 시점 스냅샷을 1:1 분할한 뒤 파지점을 추정합니다."""
        with self.lock:
            self.last_click_uv = (u, v)
            self.last_drag_uv = None

        timeout_s = float(self.remote_seg_timeout_s)
        deadline = time.monotonic() + timeout_s

        if not self._act_segment.wait_for_server(timeout_sec=min(1.0, timeout_s)):
            return self._fallback_or_fail_remote_seg(
                u=u, v=v, role=role, label=label,
                reason=f"Action 서버({self.segment_action_name}) 미연결",
                pin_click_center=pin_click_center,
                override_width_m=override_width_m,
                override_grasp_z_m=override_grasp_z_m,
                override_quat_xyzw=override_quat_xyzw,
            )

        rgb_msg, depth_msg, info_msg, cam_frame, depth_stamp = self._build_segment_snapshot_msgs()
        if rgb_msg is None or depth_msg is None or info_msg is None:
            return self._fallback_or_fail_remote_seg(
                u=u, v=v, role=role, label=label,
                reason="RGB/Depth/CameraInfo 스냅샷이 아직 준비되지 않았습니다.",
                pin_click_center=pin_click_center,
                override_width_m=override_width_m,
                override_grasp_z_m=override_grasp_z_m,
                override_quat_xyzw=override_quat_xyzw,
            )

        goal = SegmentAtPixel.Goal()
        goal.header.stamp = depth_stamp if depth_stamp is not None else self.get_clock().now().to_msg()
        goal.header.frame_id = cam_frame
        goal.mode = "point_prompt"
        goal.u = int(u)
        goal.v = int(v)
        goal.class_hint = "" if label in ("", "object") else label
        goal.rgb = rgb_msg
        goal.depth = depth_msg
        goal.camera_info = info_msg

        def _on_feedback(fb_msg) -> None:
            fb = fb_msg.feedback
            self.get_logger().debug(f"[SegmentAction] stage={fb.stage} elapsed={fb.elapsed_s:.2f}s")

        rem_send = deadline - time.monotonic()
        if rem_send <= 0.0:
            return self._fallback_or_fail_remote_seg(
                u=u, v=v, role=role, label=label,
                reason=f"원격 세그 전송 전 타임아웃({timeout_s:.1f}s)",
                pin_click_center=pin_click_center,
                override_width_m=override_width_m,
                override_grasp_z_m=override_grasp_z_m,
                override_quat_xyzw=override_quat_xyzw,
            )

        send_future = self._act_segment.send_goal_async(goal, feedback_callback=_on_feedback)
        ok_send, goal_handle = self._wait_future(send_future, rem_send)
        if not ok_send or goal_handle is None or not goal_handle.accepted:
            return self._fallback_or_fail_remote_seg(
                u=u, v=v, role=role, label=label,
                reason="원격 세그 Goal이 거부되었거나 전송 시간 초과",
                pin_click_center=pin_click_center,
                override_width_m=override_width_m,
                override_grasp_z_m=override_grasp_z_m,
                override_quat_xyzw=override_quat_xyzw,
            )

        rem_res = deadline - time.monotonic()
        res_future = goal_handle.get_result_async()
        ok_res, wrapped = self._wait_future(res_future, rem_res)
        if not ok_res or wrapped is None:
            # 타임아웃 시 서버에 취소 요청을 보내 지연 응답이 기존 타깃을 덮어쓰지 않도록 차단
            try:
                goal_handle.cancel_goal_async()
            except Exception:
                pass
            return self._fallback_or_fail_remote_seg(
                u=u, v=v, role=role, label=label,
                reason=f"원격 세그 결과 타임아웃({timeout_s:.1f}s) -> Goal 취소 요청",
                pin_click_center=pin_click_center,
                override_width_m=override_width_m,
                override_grasp_z_m=override_grasp_z_m,
                override_quat_xyzw=override_quat_xyzw,
            )

        res = wrapped.result
        if not res.success or res.target_cloud.width < 8:
            return self._fallback_or_fail_remote_seg(
                u=u, v=v, role=role, label=label,
                reason=f"원격 세그 실패(code={res.error_code}): {res.message}",
                pin_click_center=pin_click_center,
                override_width_m=override_width_m,
                override_grasp_z_m=override_grasp_z_m,
                override_quat_xyzw=override_quat_xyzw,
            )

        cloud_frame = res.target_cloud.header.frame_id or cam_frame
        cloud_stamp = res.target_cloud.header.stamp
        T_base_cam = self._lookup_T_base_cam(cloud_frame, cloud_stamp)
        if T_base_cam is None:
            return self._fallback_or_fail_remote_seg(
                u=u, v=v, role=role, label=label,
                reason=f"TF 조회 실패(base_link <- {cloud_frame})",
                pin_click_center=pin_click_center,
                override_width_m=override_width_m,
                override_grasp_z_m=override_grasp_z_m,
                override_quat_xyzw=override_quat_xyzw,
            )

        pts_cam = pointcloud2_xyz_to_numpy(res.target_cloud)
        if pts_cam.shape[0] < 8:
            return self._fallback_or_fail_remote_seg(
                u=u, v=v, role=role, label=label,
                reason="원격 세그 점군이 너무 적습니다.",
                pin_click_center=pin_click_center,
                override_width_m=override_width_m,
                override_grasp_z_m=override_grasp_z_m,
                override_quat_xyzw=override_quat_xyzw,
            )

        pts_base = (pts_cam @ T_base_cam[:3, :3].T) + T_base_cam[:3, 3]
        est_label = (res.label or label or "object").strip()
        score_pct = round(float(res.score) * 100.0, 1) if res.score > 0.0 else 85.0
        self._publish_seg_overlay(rgb_msg, res.mask, u=int(u), v=int(v), label=est_label, cam_frame=cam_frame)
        all_roi_base = self._backproject_roi_around_mask(depth_msg, info_msg, res.mask, T_base_cam)
        cam_pos_base = tuple(float(v) for v in np.asarray(T_base_cam, dtype=np.float64)[:3, 3])
        alg_now = (self.grasp_algorithm or "").strip().lower()
        dm_vis: Optional[np.ndarray] = None
        intr_vis: Optional[Tuple[float, float, float, float]] = None
        if alg_now in ("gpg_6dof", "contact_graspnet") or self.save_click_snapshot:
            try:
                enc_d = str(depth_msg.encoding or "").lower()
                if enc_d == "16uc1" and depth_msg.data:
                    dm_vis = depth_image_to_meters(np.frombuffer(depth_msg.data, dtype=np.uint16).reshape(depth_msg.height, depth_msg.width))
                elif enc_d == "32fc1" and depth_msg.data:
                    dm_vis = depth_image_to_meters(np.frombuffer(depth_msg.data, dtype=np.float32).reshape(depth_msg.height, depth_msg.width))
                if len(info_msg.k) == 9 and float(info_msg.k[0]) > 1.0:
                    intr_vis = (float(info_msg.k[0]), float(info_msg.k[4]), float(info_msg.k[2]), float(info_msg.k[5]))
            except Exception:
                dm_vis, intr_vis = None, None
        depth_vis = (dm_vis, intr_vis, T_base_cam) if (alg_now == "gpg_6dof" and dm_vis is not None and intr_vis is not None) else None
        sel6d_holder: List[Grasp6DSelection] = []
        gpg_holder: List[Gpg6DSelection] = []
        cgn_sel: Optional[CgnSelection] = None
        t_gpg0 = time.perf_counter()
        if alg_now == "contact_graspnet" and override_quat_xyzw is None:
            mask_2d: Optional[np.ndarray] = None
            try:
                if res.mask is not None and res.mask.data and res.mask.height > 0 and res.mask.width > 0:
                    mask_2d = np.frombuffer(res.mask.data, dtype=np.uint8).reshape(res.mask.height, res.mask.width)
            except Exception:
                mask_2d = None
            if dm_vis is None or intr_vis is None or mask_2d is None:
                est = GraspEstimate(
                    grasp_ok=False,
                    reason="Contact-GraspNet 추론에 필요한 depth/camera_info/mask 스냅샷이 부족합니다.",
                    name=est_label,
                    source=f"segment_action:{self.segment_action_name}",
                    frame_id="base_link",
                    stamp_s=time.time(),
                )
            else:
                est, cgn_sel = estimate_grasp_cgn(
                    backend=self._get_cgn_backend(),
                    depth_m=dm_vis,
                    intrinsics=intr_vis,
                    target_mask=mask_2d,
                    T_base_cam=T_base_cam,
                    target_pts_base=pts_base,
                    scene_pts_base=all_roi_base,
                    self_filter=self.urdf_self_filter,
                    ik_checker=self._build_wrist_reach_checker(),
                    label=est_label,
                    source=f"segment_action:{self.segment_action_name}",
                    floor_z_m=self.floor_z_m,
                )
        else:
            est = estimate_grasp_from_cloud_base(
                pts_base,
                floor_z_m=self.floor_z_m,
                label=est_label,
                source=f"segment_action:{self.segment_action_name}",
                score=score_pct,
                all_roi_base=all_roi_base,
                override_width_m=override_width_m,
                override_grasp_z_m=override_grasp_z_m,
                override_quat_xyzw=override_quat_xyzw,
                grasp_algorithm=self.grasp_algorithm,
                pin_click_center=bool(pin_click_center),
                camera_pos_base=cam_pos_base,
                depth_visibility=depth_vis,
                config_6d=self._build_cfg_6d(),
                selection_6d_out=sel6d_holder,
                gpg_selection_out=gpg_holder,
                ik_checker=self._build_wrist_reach_checker(),
            )
        t_gpg_ms = (time.perf_counter() - t_gpg0) * 1000.0
        if cgn_sel is not None:
            if cgn_sel.best is not None:
                bc = cgn_sel.best
                self.get_logger().info(
                    f"[cgn:remote_seg] model={cgn_sel.model_name} mode={cgn_sel.filter_mode} "
                    f"label={est_label} pass={cgn_sel.passed_count}/{cgn_sel.total_predicted} "
                    f"infer={cgn_sel.inference_ms:.0f}ms total={t_gpg_ms:.0f}ms "
                    f"W={bc.width_m*1000:.1f}mm score={bc.model_score:.3f} "
                    f"z_appr={[round(v,2) for v in bc.approach_axis]} rej={cgn_sel.rejected_reasons}"
                )
            else:
                self.get_logger().warning(
                    f"[cgn:remote_seg] REFUSED model={cgn_sel.model_name} mode={cgn_sel.filter_mode} "
                    f"label={est_label} pass=0/{cgn_sel.total_predicted} t={t_gpg_ms:.0f}ms "
                    f"{cgn_sel.error_reason} rej={cgn_sel.rejected_reasons}"
                )
        elif sel6d_holder:
            s6 = sel6d_holder[0]
            self.get_logger().info(
                f"[6-DoF {s6.sampling_mode}] passed={s6.passed_count}/{s6.total_evaluated} "
                f"needs_nbv={s6.needs_nbv} {s6.nbv_reason}".strip()
            )
        elif gpg_holder:
            sg = gpg_holder[0]
            if sg.best is not None:
                bg = sg.best
                obj_c = np.median(pts_base, axis=0)
                c_vec = obj_c - np.asarray(cam_pos_base, dtype=np.float64)
                c_norm = float(np.linalg.norm(c_vec))
                cam_ang = (
                    math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(bg.approach_axis, c_vec / c_norm))))))
                    if c_norm > 1e-3 else -1.0
                )
                self.get_logger().info(
                    f"[gpg_6dof:remote_seg] label={est_label} pts={pts_base.shape[0]} "
                    f"pass={sg.passed_count}/{sg.total_evaluated} t={t_gpg_ms:.0f}ms "
                    f"W={bg.width_m*1000:.1f}mm d*={bg.insert_depth_m*1000:.1f}mm "
                    f"d3d={bg.dist_to_centroid_m*1000:.1f}mm lim={bg.d_max_limiter} "
                    f"cam_ang={cam_ang:.1f}° z_appr={[round(v,2) for v in bg.approach_axis]} "
                    f"score={bg.score:.1f} rej={sg.rejected_reasons}"
                )
            else:
                self.get_logger().warning(
                    f"[gpg_6dof:remote_seg] REFUSED label={est_label} pts={pts_base.shape[0]} "
                    f"pass=0/{sg.total_evaluated} t={t_gpg_ms:.0f}ms {sg.nbv_reason} rej={sg.rejected_reasons}"
                )
        if self.save_click_snapshot:
            self._write_click_snapshot(
                label=est_label,
                u=int(u),
                v=int(v),
                rgb_msg=rgb_msg,
                mask_msg=res.mask,
                depth_m=dm_vis,
                intr=intr_vis,
                T_base_cam=T_base_cam,
                target_pts=pts_base,
                scene_pts=all_roi_base,
                gpg_sel=gpg_holder[0] if gpg_holder else None,
                t_ms=t_gpg_ms,
            )
        self._publish_target(est, role=role)
        return est

    def _write_click_snapshot(
        self,
        *,
        label: str,
        u: int,
        v: int,
        rgb_msg: Image,
        mask_msg: Optional[Image],
        depth_m: Optional[np.ndarray],
        intr: Optional[Tuple[float, float, float, float]],
        T_base_cam: np.ndarray,
        target_pts: np.ndarray,
        scene_pts: Optional[np.ndarray],
        gpg_sel: Optional[Gpg6DSelection],
        t_ms: float,
    ) -> None:
        """opt-in 클릭 단위 진단 스냅샷을 `runs/live_clicks/<ts>_<label>/`에 저장한다."""
        try:
            from dataclasses import asdict
            from datetime import datetime
            import json
            import os
            from pathlib import Path
            import cv2

            safe_lbl = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in (label or "obj"))
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            base_runs = Path(os.environ.get("COBOT2_RUNS_DIR", "runs"))
            out_dir = base_runs / "live_clicks" / f"{ts}_{safe_lbl}"
            out_dir.mkdir(parents=True, exist_ok=True)
            if rgb_msg is not None and rgb_msg.width > 0 and rgb_msg.data:
                enc = str(rgb_msg.encoding or "").lower()
                if enc in ("rgb8", "bgr8"):
                    arr = np.frombuffer(rgb_msg.data, dtype=np.uint8).reshape(rgb_msg.height, rgb_msg.width, 3)
                    bgr = arr[:, :, ::-1] if enc == "rgb8" else arr
                    cv2.imwrite(str(out_dir / "rgb.png"), bgr)
            if mask_msg is not None and mask_msg.width > 0 and mask_msg.data:
                m_arr = np.frombuffer(mask_msg.data, dtype=np.uint8).reshape(mask_msg.height, mask_msg.width)
                cv2.imwrite(str(out_dir / "mask.png"), m_arr)
            if depth_m is not None:
                np.save(out_dir / "depth_m.npy", depth_m.astype(np.float32))
            meta: Dict[str, Any] = {
                "label": label,
                "u": u,
                "v": v,
                "intrinsics_fx_fy_cx_cy": list(intr) if intr is not None else None,
                "T_base_cam": np.asarray(T_base_cam, dtype=np.float64).tolist(),
                "camera_pos_base": np.asarray(T_base_cam, dtype=np.float64)[:3, 3].tolist(),
                "target_pts_count": int(target_pts.shape[0]),
                "scene_pts_count": int(scene_pts.shape[0]) if scene_pts is not None else 0,
                "t_gpg_ms": round(float(t_ms), 1),
            }
            if gpg_sel is not None:
                meta["gpg"] = {
                    "needs_nbv": bool(gpg_sel.needs_nbv),
                    "nbv_reason": gpg_sel.nbv_reason,
                    "total_evaluated": int(gpg_sel.total_evaluated),
                    "passed_count": int(gpg_sel.passed_count),
                    "rejected_reasons": dict(gpg_sel.rejected_reasons),
                    "best": asdict(gpg_sel.best) if gpg_sel.best is not None else None,
                    "top_candidates": [asdict(c) for c in gpg_sel.top_candidates],
                }
            (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            self.get_logger().info(f"[CLICK_SNAP] saved {out_dir}")
        except Exception as exc:
            self.get_logger().warning(f"[CLICK_SNAP] 저장 실패: {exc}")

    def _srv_estimate_grasp(self, request: EstimateGrasp.Request, response: EstimateGrasp.Response):
        with self.lock:
            self._target_gen += 1
        mode = (request.mode or "click").strip().lower()
        role = (request.role or "primary").strip().lower()
        label = (request.label or "object").strip()

        if mode == "clear":
            with self.lock:
                self.primary_target = None
                self.secondary_target = None
                self.last_click_uv = None
                self.last_drag_uv = None
                self.last_recommended_open_m = None
            response.success = True
            response.message = "타깃을 초기화했습니다."
            return response

        if mode == "manual_target" and request.has_manual_target:
            est = estimate_from_ros_msg(request.manual_target)
            if not est.source:
                est.source = "manual_override"
            msg = self._publish_target(est, role=role)
            response.success = est.grasp_ok
            response.message = "수동 파지 타깃이 적용되었습니다." if est.grasp_ok else est.reason
            response.target = msg
            return response

        if mode in ("surface_press", "press"):
            dm, depth_stamp = self._get_latest_depth_with_stamp()
            with self.lock:
                intr = self.latest_info
                cam_frame = self.latest_cam_frame
            T_base_cam = self._lookup_T_base_cam(cam_frame, depth_stamp) if cam_frame else None
            if dm is None or intr is None or T_base_cam is None:
                response.success = False
                response.message = "깊이 영상·CameraInfo 또는 TF(base_link←camera)가 아직 수신되지 않았습니다."
                return response
            est, res_n = estimate_press_target_from_rgbd_click(
                dm, int(request.u), int(request.v), intr, T_base_cam, label=label or "button"
            )
            msg = self._publish_target(est, role=role)
            response.success = est.grasp_ok
            response.message = (
                f"표면 법선({res_n.method}): inlier={res_n.inlier_ratio:.2f}, "
                f"rms={res_n.rms_error_m*1000:.2f}mm, ray_diff={res_n.angle_vs_ray_deg:.1f}°"
                if est.grasp_ok
                else est.reason
            )
            response.target = msg
            return response

        drag_uv = (int(request.u2), int(request.v2)) if mode == "drag" else None
        ov_w = float(request.override_width_m) if bool(request.has_override_width) else None
        ov_zg = float(request.override_grasp_z_m) if bool(request.has_override_grasp_z) else None
        ov_quat = None
        if bool(request.has_override_quat):
            oq = request.override_quat
            qn = math.sqrt(oq.x * oq.x + oq.y * oq.y + oq.z * oq.z + oq.w * oq.w)
            if qn > 1e-6:
                ov_quat = (oq.x / qn, oq.y / qn, oq.z / qn, oq.w / qn)
        if mode == "remote_seg" or (mode == "click" and self.mode == "remote_seg" and ov_quat is None):
            est = self._estimate_via_segment_action(
                u=int(request.u),
                v=int(request.v),
                role=role,
                label=label,
                pin_click_center=bool(request.pin_click_center),
                override_width_m=ov_w,
                override_grasp_z_m=ov_zg,
                override_quat_xyzw=ov_quat,
            )
            response.success = bool(est.grasp_ok)
            response.message = "원격 세그 파지점 추정 완료" if est.grasp_ok else est.reason
            response.target = estimate_to_ros_msg(est, stamp_msg=self.get_clock().now().to_msg())
            return response

        est = self._estimate_from_click(
            u=int(request.u),
            v=int(request.v),
            role=role,
            label=label,
            drag_uv=drag_uv,
            drag_defines_span=bool(request.drag_defines_span) if mode == "drag" else True,
            pin_click_center=bool(request.pin_click_center),
            override_width_m=ov_w,
            override_grasp_z_m=ov_zg,
            override_quat_xyzw=ov_quat,
            forward_uv=(mode != "drag" and ov_quat is None and self.mode == "auto"),
        )
        response.success = bool(est.grasp_ok)
        response.message = "파지점 추정 완료" if est.grasp_ok else est.reason
        response.target = estimate_to_ros_msg(est, stamp_msg=self.get_clock().now().to_msg())
        return response

    def _srv_refine_grasp(self, request: RefineGrasp.Request, response: RefineGrasp.Response):
        """2-Step Closed-Loop (`Pre-grasp Look-again`): wait for fresh close-range frame & refine."""
        t_req = time.monotonic()
        timeout_s = float(request.timeout_s) if request.timeout_s > 0.0 else 1.5
        roi_radius_m = float(request.roi_radius_m) if request.roi_radius_m > 0.0 else 0.085
        max_drift_m = float(request.max_drift_m) if request.max_drift_m > 0.0 else 0.065
        max_age_s = max(timeout_s + 1.5, 3.5)
        req_stamp = request.initial_target.header.stamp
        req_stamp_ns = int(req_stamp.sec) * 1_000_000_000 + int(req_stamp.nanosec)
        if req_stamp_ns <= 0:
            req_stamp_ns = int(self.get_clock().now().nanoseconds)
        with self.lock:
            self._target_gen += 1
            req_gen = self._target_gen

        with self.depth_cond:
            if request.wait_fresh_frame:
                deadline = t_req + timeout_s
                while self.latest_depth_mono <= t_req:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    self.depth_cond.wait(timeout=rem)
                if (self.latest_depth_m is None and self._latest_depth_comp is None) or self.latest_depth_mono <= t_req:
                    response.success = False
                    response.error_code = "NO_FRESH_FRAME"
                    response.message = f"Pre-grasp 도착 후 {timeout_s:.1f}s 내 새 깊이 프레임을 수신하지 못했습니다."
                    return response
            intr = self.latest_info
            cam_frame = self.latest_cam_frame
        dm, depth_stamp = self._get_latest_depth_with_stamp()

        if dm is None or intr is None:
            response.success = False
            response.error_code = "NO_FRESH_FRAME"
            response.message = "깊이 영상 또는 CameraInfo가 준비되지 않았습니다."
            return response

        T_base_cam = self._lookup_T_base_cam(cam_frame, depth_stamp)
        if T_base_cam is None:
            response.success = False
            response.error_code = "TF_UNAVAILABLE"
            response.message = f"TF(base_link <- {cam_frame})를 조회할 수 없습니다."
            return response

        initial = estimate_from_ros_msg(request.initial_target)
        link_tfs = self._lookup_rg2_link_transforms(depth_stamp)
        active_sf = (
            self.urdf_self_filter
            if (self.self_filter_mode == "urdf_mesh" and self.urdf_self_filter is not None and link_tfs)
            else None
        )
        outcome = refine_grasp_from_close_rgbd(
            dm,
            intr,
            T_base_cam,
            initial,
            floor_z_m=self.floor_z_m,
            roi_radius_m=roi_radius_m,
            max_drift_m=max_drift_m,
            margin_per_side_m=self.finger_margin_m,
            self_filter=active_sf,
            link_transforms_base=link_tfs if active_sf is not None else None,
            self_filter_padding_m=self.self_filter_padding_m,
            collect_diagnostics=self.publish_sf_debug,
            grasp_algorithm=self.grasp_algorithm,
            config_6d=self._build_cfg_6d(),
        )
        self._publish_self_filter_debug(outcome.diagnostics, link_tfs)
        response.success = bool(outcome.success)
        response.error_code = outcome.error_code
        response.message = outcome.message
        response.center_shift_m = float(outcome.center_shift_m)
        response.yaw_shift_deg = float(outcome.yaw_shift_deg)
        response.width_delta_m = float(outcome.width_delta_m)
        response.recommended_open_width_m = float(outcome.recommended_open_width_m)
        if outcome.success and outcome.refined is not None:
            response.refined_target = estimate_to_ros_msg(
                outcome.refined, stamp_msg=self.get_clock().now().to_msg()
            )
            now_ns = int(self.get_clock().now().nanoseconds)
            age_s = max(0.0, float(now_ns - req_stamp_ns) * 1e-9)
            with self.lock:
                is_latest = req_gen == self._target_gen
            if is_latest and age_s <= max_age_s:
                msg = self._publish_target(
                    outcome.refined,
                    role="primary",
                    open_width_m=outcome.recommended_open_width_m,
                )
                response.refined_target = msg
            else:
                self.get_logger().warning(
                    f"[RefineGrasp] stale 결과 발행 스킵 (gen={req_gen}/{self._target_gen}, age={age_s:.2f}s > {max_age_s:.2f}s)"
                )
        self.get_logger().info(f"[RefineGrasp] ok={response.success} code={response.error_code} | {response.message}")
        return response

    def _srv_query_point_3d(self, request: QueryPoint3D.Request, response: QueryPoint3D.Response):
        dm, depth_stamp = self._get_latest_depth_with_stamp()
        with self.lock:
            intr = self.latest_info
            cam_frame = self.latest_cam_frame
        T_base_cam = self._lookup_T_base_cam(cam_frame, depth_stamp)
        if dm is None or intr is None or T_base_cam is None:
            response.success = False
            response.message = "깊이 영상·CameraInfo 또는 TF가 아직 수신되지 않았습니다."
            return response
        bp = backproject_pixel_to_base(dm, int(request.u), int(request.v), intr, T_base_cam)
        if bp is None:
            response.success = False
            response.message = f"픽셀({request.u},{request.v})에 유효 깊이가 없습니다."
            return response
        p_cam, p_base = bp
        now_msg = self.get_clock().now().to_msg()
        response.success = True
        response.message = "OK"
        response.point_base.header.stamp = now_msg
        response.point_base.header.frame_id = "base_link"
        response.point_base.point.x = float(p_base[0])
        response.point_base.point.y = float(p_base[1])
        response.point_base.point.z = float(p_base[2])
        response.point_camera.header.stamp = now_msg
        response.point_camera.header.frame_id = cam_frame
        response.point_camera.point.x = float(p_cam[0])
        response.point_camera.point.y = float(p_cam[1])
        response.point_camera.point.z = float(p_cam[2])
        return response

    def _tick_overlay(self) -> None:
        want_raw = (not self.use_compressed) or (self.overlay_pub.get_subscription_count() > 0)
        want_comp = self.overlay_comp_pub.get_subscription_count() > 0
        if not want_raw and not want_comp:
            return
        rgb, rgb_stamp = self._get_latest_rgb_with_stamp()
        with self.lock:
            intr = self.latest_info
            cam_frame = self.latest_cam_frame
            primary = self.primary_target
            secondary = self.secondary_target
            c_uv = self.last_click_uv
            d_uv = self.last_drag_uv
            rec_open = self.last_recommended_open_m
            rgb_age_s = (time.monotonic() - self._latest_rgb_mono) if self._latest_rgb_mono > 0.0 else 0.0
        if rgb is None:
            return
        # RGB 촬영 시각과 일치하는 TF로 투영해 로봇 이동 중 오버레이 마커 미끄러짐을 방지
        T_base_cam = self._lookup_T_base_cam(cam_frame, rgb_stamp)
        vis = render_grasp_overlay(
            rgb,
            primary,
            intrinsics=intr,
            T_base_cam=T_base_cam,
            secondary=secondary,
            click_uv=c_uv,
            drag_uv=d_uv,
            open_width_m=rec_open,
            fingertips_base=(
                self.urdf_self_filter.fingertip_points_base(self._lookup_rg2_link_transforms(rgb_stamp))
                if self.urdf_self_filter is not None
                else None
            ),
            image_age_s=rgb_age_s,
        )
        try:
            now_msg = self.get_clock().now().to_msg()
            if not self.use_compressed or self.overlay_pub.get_subscription_count() > 0:
                out_msg = self.bridge.cv2_to_imgmsg(vis, encoding="rgb8")
                out_msg.header.stamp = now_msg
                out_msg.header.frame_id = cam_frame
                self.overlay_pub.publish(out_msg)
            if self.overlay_comp_pub.get_subscription_count() > 0:
                import cv2

                ok, enc = cv2.imencode(".jpg", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    cmsg = CompressedImage()
                    cmsg.header.stamp = now_msg
                    cmsg.header.frame_id = cam_frame
                    cmsg.format = "jpeg"
                    cmsg.data = enc.tobytes()
                    self.overlay_comp_pub.publish(cmsg)
        except Exception:
            pass

def create_grasp_estimator_node() -> GraspEstimatorNode:
    """Backward-compatible factory wrapper returning `GraspEstimatorNode`."""
    return GraspEstimatorNode()


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="cobot2 canonical Part 2 grasp estimator node")
    parser.add_argument("--self-test", action="store_true", help="Run pure-Python geometry & 2-step refine self-test")
    parsed, ros_args = parser.parse_known_args(args=args)
    if parsed.self_test:
        _self_test()
        return

    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init(args=ros_args)
    node = create_grasp_estimator_node()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


def _self_test() -> None:
    T_base_cam = np.array(
        [[1.0, 0.0, 0.0, 0.40], [0.0, -1.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.55], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    intr = (600.0, 600.0, 320.0, 240.0)
    floor_z = 0.099
    depth = np.full((480, 640), 0.55 - floor_z, dtype=np.float32)
    yy, xx = np.ogrid[:480, :640]
    depth[((xx - 320) ** 2 + (yy - 240) ** 2) <= 44 ** 2] = 0.55 - (floor_z + 0.090)
    dm = depth_image_to_meters(depth)

    est = estimate_grasp_from_rgbd_click(dm, 320, 240, intr, T_base_cam, floor_z_m=floor_z, label="cup")
    assert est.grasp_ok and abs(est.position_m[0] - 0.40) < 0.004

    # Simulate close-range look-again with a 15 mm initial bias + neighbor obstacle at +55 mm
    biased = GraspEstimate(
        grasp_ok=True,
        name="cup",
        source="rgbd_click_pca2d",
        position_m=(0.415, 0.005, floor_z + 0.090),
        quat_xyzw=build_topdown_grasp_quat(0.0),
        width_m=0.068,
        height_m=0.090,
    )
    T_close = np.array(
        [[1.0, 0.0, 0.0, 0.40], [0.0, -1.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.42], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    d_close = np.full((480, 640), 0.42 - floor_z, dtype=np.float32)
    d_close[((xx - 320) ** 2 + (yy - 240) ** 2) <= 64 ** 2] = 0.42 - (floor_z + 0.090)
    out = refine_grasp_from_close_rgbd(depth_image_to_meters(d_close), intr, T_close, biased, floor_z_m=floor_z)
    assert out.success and out.refined is not None
    assert abs(out.refined.position_m[0] - 0.40) < 0.005
    assert out.recommended_open_width_m < 0.095
    print(f"cobot2_perception --self-test OK ({out.message})")


if __name__ == "__main__":
    main()
