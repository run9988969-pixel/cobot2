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

from .grasp_math import (
    GraspEstimate,
    RefineDiagnostics,
    backproject_pixel_to_base,
    build_topdown_grasp_quat,
    compute_drag_grasp_base,
    depth_image_to_meters,
    estimate_from_ros_msg,
    estimate_grasp_from_cloud_base,
    estimate_grasp_from_rgbd_click,
    estimate_to_ros_msg,
    pointcloud2_xyz_to_numpy,
    refine_grasp_from_close_rgbd,
    render_grasp_overlay,
)
from .urdf_self_filter import RG2_LINK_NAMES, UrdfMeshSelfFilter


def create_grasp_estimator_node():
    import rclpy
    from cobot2_msgs.msg import GraspTarget
    from cobot2_msgs.srv import EstimateGrasp, QueryPoint3D, RefineGrasp
    from cv_bridge import CvBridge
    from geometry_msgs.msg import Point, PointStamped
    from rcl_interfaces.msg import SetParametersResult
    from rclpy.callback_groups import ReentrantCallbackGroup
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

    class GraspEstimatorNode(Node):
        def __init__(self):
            super().__init__("cobot2_grasp_estimator")
            self.cb = ReentrantCallbackGroup()

            self.declare_parameter("perception_mode", "auto")  # auto | local_rgbd_pca | remote_seg
            self.declare_parameter("floor_z_m", 0.099)
            self.declare_parameter("finger_margin_per_side_m", 0.011)
            self.declare_parameter("self_filter_mode", "urdf_mesh")  # urdf_mesh (canonical) | z_slice (legacy baseline)
            self.declare_parameter("self_filter_padding_m", 0.008)
            self.declare_parameter("depth_edge_jump_m", 0.014)  # >0: 3D depth-edge cut (canonical), <=0: legacy 2D cc
            self.declare_parameter("grasp_algorithm", "local_antipodal")  # local_antipodal (canonical) | pca_2d (legacy)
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
            self.declare_parameter("overlay_hz", 10.0)
            self.declare_parameter("use_compressed", False)

            self.mode = str(self.get_parameter("perception_mode").value)
            self.floor_z_m = float(self.get_parameter("floor_z_m").value)
            self.finger_margin_m = float(self.get_parameter("finger_margin_per_side_m").value)
            self.self_filter_mode = str(self.get_parameter("self_filter_mode").value).strip().lower()
            self.self_filter_padding_m = float(self.get_parameter("self_filter_padding_m").value)
            self.depth_edge_jump_m = float(self.get_parameter("depth_edge_jump_m").value)
            self.grasp_algorithm = str(self.get_parameter("grasp_algorithm").value).strip().lower()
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
            self._latest_rgb_comp_bytes: Optional[bytes] = None
            self._latest_rgb_comp_mono: float = 0.0
            self._decoded_rgb_mono: float = -1.0
            self.latest_depth_m: Optional[np.ndarray] = None
            self._latest_depth_comp: Optional[Tuple[bytes, str]] = None
            self._decoded_depth_mono: float = -1.0
            self._latest_depth_stamp = None      # 최신 수신 깊이 프레임의 촬영 시각
            self._decoded_depth_stamp = None     # latest_depth_m에 해당하는 촬영 시각
            self._latest_rgb_mono: float = 0.0
            self.latest_depth_mono: float = 0.0
            self.latest_info: Optional[Tuple[float, float, float, float]] = None
            self.latest_cam_frame: str = "camera_color_optical_frame"
            self.latest_seg_dets_3d: List[Tuple[np.ndarray, str, float]] = []
            self.primary_target: Optional[GraspEstimate] = None
            self.secondary_target: Optional[GraspEstimate] = None
            self.last_recommended_open_m: Optional[float] = None
            self.last_click_uv: Optional[Tuple[int, int]] = None
            self.last_drag_uv: Optional[Tuple[int, int]] = None
            self._pending_remote_meta: Optional[dict] = None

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
                    if val not in ("local_antipodal", "pca_2d"):
                        return SetParametersResult(successful=False, reason="grasp_algorithm must be local_antipodal or pca_2d")
                    self.grasp_algorithm = val
                elif p.name == "publish_self_filter_debug":
                    self.publish_sf_debug = bool(p.value)
            return SetParametersResult(successful=True)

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
            """카메라가 다른 PC에 있어 시계가 어긋나면 엉뚱한 과거 자세를 쓰게 되므로 촬영 시각을 믿지 않습니다."""
            age_s = (self.get_clock().now() - rclpy.time.Time.from_msg(stamp)).nanoseconds * 1e-9
            if -0.05 <= age_s <= 0.5:
                return True
            self.get_logger().warning(
                f"깊이 영상 촬영 시각이 현재와 {age_s:+.2f}초 차이 납니다. 최신 TF를 사용합니다 "
                "(카메라 PC와 시계 동기화 확인).",
                throttle_duration_sec=5.0,
            )
            return False

        def _lookup_T_base_cam(self, frame_id: str, stamp=None) -> Optional[np.ndarray]:
            """`stamp`를 주면 촬영 시각의 TF를 씁니다(이동 중 측정용). 조회할 수 없으면 최신 TF로 대체합니다."""
            src = frame_id.strip("/") or "camera_color_optical_frame"
            try:
                tf = None
                if stamp is not None and (stamp.sec or stamp.nanosec) and self._stamp_is_usable(stamp):
                    try:
                        tf = self.tf_buffer.lookup_transform(
                            "base_link", src, rclpy.time.Time.from_msg(stamp),
                            timeout=rclpy.duration.Duration(seconds=0.05),
                        )
                    except Exception as exc:
                        self.get_logger().warning(
                            f"촬영 시각 TF 조회 실패, 최신 TF 사용 ({src}): {exc}", throttle_duration_sec=5.0
                        )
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
                self._latest_rgb_mono = time.monotonic()

        def _on_rgb_compressed(self, msg: CompressedImage) -> None:
            # 30Hz 전 프레임 즉시 디코딩을 피하고 raw 바이트만 보관 -> _tick_overlay(10Hz)에서 지연 디코딩
            if not msg.data:
                return
            raw_bytes = bytes(msg.data)
            with self.lock:
                self._latest_rgb_comp_bytes = raw_bytes
                self._latest_rgb_comp_mono = time.monotonic()
                self._latest_rgb_mono = self._latest_rgb_comp_mono

        def _get_latest_rgb(self) -> Optional[np.ndarray]:
            with self.lock:
                raw_bytes = self._latest_rgb_comp_bytes
                comp_mono = self._latest_rgb_comp_mono
                dec_mono = self._decoded_rgb_mono
                cached = self.latest_rgb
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
                        return rgb
                except Exception:
                    return cached
            return cached

        def _on_depth(self, msg: Image) -> None:
            try:
                raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                dm = depth_image_to_meters(raw)
            except Exception:
                return
            with self.depth_cond:
                self.latest_depth_m = dm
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
                self._latest_depth_stamp = msg.header.stamp
                self.latest_depth_mono = time.monotonic()
                self.depth_cond.notify_all()

        def _get_latest_depth_m(self) -> Optional[np.ndarray]:
            return self._get_latest_depth_with_stamp()[0]

        def _get_latest_depth_with_stamp(self):
            """(깊이 영상[m], 그 영상의 촬영 시각)을 짝이 맞게 반환합니다."""
            with self.lock:
                stamp = self._latest_depth_stamp
                cached_stamp = self._decoded_depth_stamp
                comp = self._latest_depth_comp
                d_mono = self.latest_depth_mono
                dec_mono = self._decoded_depth_mono
                cached = self.latest_depth_m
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

        def _on_info(self, msg: CameraInfo) -> None:
            intr = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))
            with self.lock:
                self.latest_info = intr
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
            dm = self._get_latest_depth_m()
            with self.lock:
                intr = self.latest_info
                cam_frame = self.latest_cam_frame
                self.last_click_uv = (u, v)
                self.last_drag_uv = drag_uv

            T_base_cam = self._lookup_T_base_cam(cam_frame)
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
            if forward_uv and self.mode in ("auto", "remote_seg") and not is_manual_drag:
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

            est = estimate_grasp_from_rgbd_click(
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
            )
            self._publish_target(est, role=role)
            return est

        def _srv_estimate_grasp(self, request: EstimateGrasp.Request, response: EstimateGrasp.Response):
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

            drag_uv = (int(request.u2), int(request.v2)) if mode == "drag" else None
            ov_w = float(request.override_width_m) if bool(request.has_override_width) else None
            ov_zg = float(request.override_grasp_z_m) if bool(request.has_override_grasp_z) else None
            ov_quat = None
            if bool(request.has_override_quat):
                oq = request.override_quat
                qn = math.sqrt(oq.x * oq.x + oq.y * oq.y + oq.z * oq.z + oq.w * oq.w)
                if qn > 1e-6:
                    ov_quat = (oq.x / qn, oq.y / qn, oq.z / qn, oq.w / qn)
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
                forward_uv=(mode != "drag" and ov_quat is None),
            )
            response.success = bool(est.grasp_ok)
            response.message = "파지점 추정 완료" if est.grasp_ok else est.reason
            response.target = estimate_to_ros_msg(est, stamp_msg=self.get_clock().now().to_msg())
            return response

        def _srv_refine_grasp(self, request: RefineGrasp.Request, response: RefineGrasp.Response):
            response = self._refine_grasp(request, response)
            self.get_logger().info(f"[RefineGrasp] ok={response.success} code={response.error_code} | {response.message}")
            return response

        def _refine_grasp(self, request: RefineGrasp.Request, response: RefineGrasp.Response):
            """2-Step Closed-Loop (`Pre-grasp Look-again`): wait for fresh close-range frame & refine."""
            t_req = time.monotonic()
            timeout_s = float(request.timeout_s) if request.timeout_s > 0.0 else 1.5
            roi_radius_m = float(request.roi_radius_m) if request.roi_radius_m > 0.0 else 0.085
            max_drift_m = float(request.max_drift_m) if request.max_drift_m > 0.0 else 0.065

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
                # 실패한 측정은 화면·다음 태스크의 타깃을 바꾸지 않도록 발행하지 않음
                msg = self._publish_target(
                    outcome.refined,
                    role="primary",
                    open_width_m=outcome.recommended_open_width_m,
                )
                response.refined_target = msg
            return response

        def _srv_query_point_3d(self, request: QueryPoint3D.Request, response: QueryPoint3D.Response):
            dm = self._get_latest_depth_m()
            with self.lock:
                intr = self.latest_info
                cam_frame = self.latest_cam_frame
            T_base_cam = self._lookup_T_base_cam(cam_frame)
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
            rgb = self._get_latest_rgb()
            with self.lock:
                intr = self.latest_info
                cam_frame = self.latest_cam_frame
                primary = self.primary_target
                secondary = self.secondary_target
                c_uv = self.last_click_uv
                d_uv = self.last_drag_uv
                rec_open = self.last_recommended_open_m
                rgb_age_s = time.monotonic() - self._latest_rgb_mono
            if rgb is None:
                return
            T_base_cam = self._lookup_T_base_cam(cam_frame)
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
                    self.urdf_self_filter.fingertip_points_base(self._lookup_rg2_link_transforms())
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
