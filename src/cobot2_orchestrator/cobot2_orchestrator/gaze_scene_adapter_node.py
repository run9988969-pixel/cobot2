"""Quarantined ROS 2 boundary adapter node for legacy JSON scene & gaze topics.

Subscribes to legacy `std_msgs/String` JSON payloads (`/table/objects`,
`/gaze/confirmed`, `/gaze/confirmed_pixel`), converts mm/deg -> REP-103 SI
(m/rad) via `boundary_adapters.py`, and republishes typed `cobot2_msgs`
topics (`/cobot2/scene_state`, `/cobot2/gaze_selection`).
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from cobot2_msgs.msg import GazeSelection, SceneObject, SceneState

from .boundary_adapters import (
    GazeSelectionData,
    SceneStateData,
    parse_gaze_confirmed_json,
    parse_gaze_confirmed_pixel_json,
    parse_table_objects_json,
)


def _float_to_stamp(stamp_s: float, fallback_msg):
    if stamp_s <= 0.0:
        return fallback_msg
    from builtin_interfaces.msg import Time

    sec = int(stamp_s)
    nsec = int(round((stamp_s - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    t = Time()
    t.sec = max(0, sec)
    t.nanosec = max(0, nsec)
    return t


class GazeSceneAdapterNode(Node):
    """Thin boundary translator isolating legacy JSON perception/gaze formats."""

    def __init__(self) -> None:
        super().__init__("gaze_scene_adapter_node")

        self.declare_parameter("table_objects_topic", "/table/objects")
        self.declare_parameter("gaze_confirmed_topic", "/gaze/confirmed")
        self.declare_parameter("gaze_confirmed_pixel_topic", "/gaze/confirmed_pixel")
        self.declare_parameter("gaze_transient_local", False)
        self.declare_parameter("scene_out_topic", "/cobot2/scene_state")
        self.declare_parameter("gaze_out_topic", "/cobot2/gaze_selection")

        tbl_topic = str(self.get_parameter("table_objects_topic").value)
        gz_topic = str(self.get_parameter("gaze_confirmed_topic").value)
        gz_px_topic = str(self.get_parameter("gaze_confirmed_pixel_topic").value)
        transient = bool(self.get_parameter("gaze_transient_local").value)
        scene_out = str(self.get_parameter("scene_out_topic").value)
        gaze_out = str(self.get_parameter("gaze_out_topic").value)

        gaze_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL if transient else DurabilityPolicy.VOLATILE,
        )

        self._pub_scene = self.create_publisher(SceneState, scene_out, 10)
        self._pub_gaze = self.create_publisher(GazeSelection, gaze_out, 10)

        self.create_subscription(String, tbl_topic, self._on_table_objects, 10)
        self.create_subscription(String, gz_topic, self._on_gaze_confirmed, gaze_qos)
        self.create_subscription(String, gz_px_topic, self._on_gaze_pixel, gaze_qos)

        self.get_logger().info(
            f"GazeSceneAdapterNode ready | {tbl_topic} -> {scene_out} "
            f"| ({gz_topic}, {gz_px_topic}) -> {gaze_out} | transient_local={transient}"
        )

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_table_objects(self, msg: String) -> None:
        now_s = self._now_s()
        data, err = parse_table_objects_json(msg.data, now_s=now_s)
        if data is None:
            self.get_logger().warning(f"Dropped invalid /table/objects payload: {err}")
            return
        self._publish_scene(data)

    def _on_gaze_confirmed(self, msg: String) -> None:
        now_s = self._now_s()
        data, err = parse_gaze_confirmed_json(msg.data, now_s=now_s)
        if data is None:
            if err != "unselected":
                self.get_logger().warning(f"Dropped invalid /gaze/confirmed payload: {err}")
            return
        self._publish_gaze(data)

    def _on_gaze_pixel(self, msg: String) -> None:
        now_s = self._now_s()
        data, err = parse_gaze_confirmed_pixel_json(msg.data, now_s=now_s)
        if data is None:
            self.get_logger().warning(f"Dropped invalid /gaze/confirmed_pixel payload: {err}")
            return
        self._publish_gaze(data)

    def _publish_scene(self, data: SceneStateData) -> None:
        now_msg = self.get_clock().now().to_msg()
        out = SceneState()
        out.header.stamp = _float_to_stamp(data.stamp_s, now_msg)
        out.header.frame_id = "base_link"
        out.arm_moving = bool(data.arm_moving)
        out.seen_ratio = float(data.seen_ratio)
        out.source = str(data.source)
        out.problem = str(data.problem)
        for obj in data.objects:
            mo = SceneObject()
            mo.id = str(obj.obj_id)
            mo.label = str(obj.label)
            mo.position_m.x, mo.position_m.y, mo.position_m.z = obj.position_m
            mo.width_m = float(obj.width_m)
            mo.length_m = float(obj.length_m)
            mo.height_m = float(obj.height_m)
            mo.yaw_rad = float(obj.yaw_rad)
            mo.age_s = float(obj.age_s)
            mo.stale = bool(obj.stale)
            mo.near_cable = bool(obj.near_cable)
            mo.at_edge = bool(obj.at_edge)
            out.objects.append(mo)
        self._pub_scene.publish(out)

    def _publish_gaze(self, data: GazeSelectionData) -> None:
        now_msg = self.get_clock().now().to_msg()
        out = GazeSelection()
        out.header.stamp = _float_to_stamp(data.stamp_s, now_msg)
        out.header.frame_id = "base_link"
        out.confirmed = bool(data.confirmed)
        out.object_id = str(data.object_id)
        out.label = str(data.label)
        out.source = str(data.source)
        if data.point_m is not None:
            out.point_m.x, out.point_m.y, out.point_m.z = data.point_m
        out.has_pixel = bool(data.has_pixel)
        out.u = int(data.u)
        out.v = int(data.v)
        out.image_width = int(data.image_width)
        out.image_height = int(data.image_height)
        out.in_view = bool(data.in_view)
        out.arm_moving = bool(data.arm_moving)
        out.problem = str(data.problem)
        self._pub_gaze.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GazeSceneAdapterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
