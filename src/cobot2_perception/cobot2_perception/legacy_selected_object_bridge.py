#!/usr/bin/env python3
"""Optional boundary adapter bridging legacy teammate `/selected_object` (JSON String) <-> typed `/cobot2/primary_target`.

Keep Core packages 100% typed (`cobot2_msgs/msg/GraspTarget`); run this adapter only when integrating
unmigrated teammate branches (`live_object.py`, `feat/modular-grasp`) that publish `/selected_object` JSON.
"""

from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_math import GraspEstimate, build_topdown_grasp_quat, estimate_to_ros_msg


def main(args=None) -> None:
    import rclpy
    from cobot2_msgs.msg import GraspTarget
    from rclpy.node import Node
    from std_msgs.msg import String
    import tf2_ros

    class LegacySelectedObjectBridge(Node):
        def __init__(self):
            super().__init__("legacy_selected_object_bridge")
            self.declare_parameter("legacy_topic", "/selected_object")
            self.declare_parameter("canonical_topic", "/cobot2/primary_target")
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
            self.pub = self.create_publisher(
                GraspTarget, str(self.get_parameter("canonical_topic").value), 10
            )
            self.create_subscription(
                String, str(self.get_parameter("legacy_topic").value), self._on_legacy, 10
            )
            self.get_logger().info("legacy_selected_object_bridge active (JSON -> cobot2_msgs/GraspTarget via tf2)")

        def _transform_cam_to_base(self, pt_cam_m: np.ndarray, frame_id: str) -> Optional[np.ndarray]:
            try:
                tf = self.tf_buffer.lookup_transform("base_link", frame_id, rclpy.time.Time())
                t = tf.transform.translation
                q = tf.transform.rotation
                R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                return R @ pt_cam_m + np.array([t.x, t.y, t.z], dtype=np.float64)
            except Exception:
                return None

        def _on_legacy(self, msg: String) -> None:
            try:
                raw = json.loads(msg.data)
            except Exception as exc:
                self.get_logger().warning(f"Invalid legacy JSON on /selected_object: {exc}")
                return
            pos_m = None
            if raw.get("base_mm"):
                b = raw["base_mm"]
                pos_m = (float(b[0]) * 0.001, float(b[1]) * 0.001, float(b[2]) * 0.001)
            elif raw.get("camera_mm"):
                c = raw["camera_mm"]
                frame = str(raw.get("frame_id") or "camera_color_optical_frame").strip("/")
                p_b = self._transform_cam_to_base(np.array([float(c[0]), float(c[1]), float(c[2])]) * 0.001, frame)
                if p_b is not None:
                    pos_m = (float(p_b[0]), float(p_b[1]), float(p_b[2]))
            if pos_m is None:
                return
            est = GraspEstimate(
                grasp_ok=bool(raw.get("grasp_ok", False)),
                reason=str(raw.get("reason", "")),
                name=str(raw.get("name", "object")),
                source=f"legacy_bridge({raw.get('from', raw.get('source', 'selected_object'))})",
                frame_id="base_link",
                position_m=pos_m,
                quat_xyzw=build_topdown_grasp_quat(float(raw.get("angle_deg", 0.0))),
                width_m=float(raw.get("width_mm", 0.0)) * 0.001,
                height_m=float(raw.get("height_mm", 0.0)) * 0.001,
                side_obstacle_m=float(raw.get("side_mm", 0.0)) * 0.001,
                grasp_z_override_m=(
                    float(raw["grasp_z_mm"]) * 0.001 if raw.get("grasp_z_mm") is not None else None
                ),
                score=float(raw.get("score", 0.0)),
                recommended_force_n=float(raw.get("recommended_force_n") or 0.0),
            )
            self.pub.publish(estimate_to_ros_msg(est, stamp_msg=self.get_clock().now().to_msg()))

    rclpy.init(args=args)
    node = LegacySelectedObjectBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
