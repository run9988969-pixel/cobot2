"""테이블 위 물체의 위치를 `/cobot2/scene_state`로, 위에서 본 테이블 사진을 `/cobot2/table_view/compressed`로 보내는 노드.

구독만 하고 로봇에 명령하지 않는다. 팔이 움직이는 동안의 사진은 쓰지 않는다. 충돌 방지나 사람 감지에 쓰면 안 된다.
"""

from __future__ import annotations

import math

from cobot2_msgs.msg import SceneObject, SceneState
import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from .data_store import DataStore
from .table_map import freshness, LOOKS_DOWN, Table, warp_color
from .wrist_camera import decode, decode_depth, NoPicture, stamp_ns, WristCamera

SCENE, VIEW = "/cobot2/scene_state", "/cobot2/table_view/compressed"


class TableSceneNode(Node):
    def __init__(self, **kwargs):
        super().__init__("table_scene_node", **kwargs)
        store = DataStore(self.declare_parameter("data_dir", "").value)
        rate = float(self.declare_parameter("rate_hz", 3.0).value)
        min_height = float(self.declare_parameter("min_height_m", 0.012).value)
        self.stale_s = float(self.declare_parameter("stale_s", 3.0).value)
        setup = store.table_setup()
        self.mask = setup["mask"]
        self.table = Table(setup["box"], empty=setup["empty"], min_height=1000 * min_height, clutter=setup["clutter"])
        t = self.table
        self.picture = np.full((int(t.y1 - t.y0), int(t.x1 - t.x0), 3), 40, np.uint8)       # 1 mm = 화소 1개
        self.camera = WristCamera(self, setup["T_tool0_camera"])
        self.used, self.seen, self.moving = 0, 0.0, False
        self.pub = self.create_publisher(SceneState, SCENE, 10)
        self.pub_view = self.create_publisher(CompressedImage, VIEW, 1)
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f"TableSceneNode ready | {SCENE}, {VIEW} | 자료 {store.root}")

    def look(self):
        """새 사진 한 장을 지도에 더한다."""
        depth = self.camera.fresh(self.camera.depths[-1] if self.camera.depths else None, "depth")
        t = stamp_ns(depth)
        if t == self.used:
            return
        K, color = self.camera.intrinsics(), self.camera.color
        T, self.moving = self.camera.pose(t)
        self.used = t
        if self.moving:
            return
        image = decode_depth(depth)
        if image.shape != self.mask.shape:
            raise NoPicture(f"camera is {image.shape[1]}x{image.shape[0]} but the gripper mask is {self.mask.shape[1]}x{self.mask.shape[0]}")
        self.table.look_through(image, K, T, self.mask)
        if -T[2, 2] < LOOKS_DOWN:                       # 벽을 보는 중: 카메라 앞의 손이 테이블 위 물건이 되지 않게
            self.seen = self.table.update(np.full_like(self.table.h, np.nan), t / 1e9)
            return
        height = self.table.measure(image, K, T, self.mask)
        self.seen = self.table.update(height, t / 1e9)
        if color is not None and T[2, 3] > 100 and abs(stamp_ns(color) - t) < 3e8:
            new = warp_color(self.table, decode(color), K, T, 1.0)
            seen = cv2.resize(np.flipud(np.isfinite(height)).astype(np.uint8), self.picture.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            seen &= new.max(2) > 0
            self.picture[seen] = new[seen]

    def tick(self):
        problem = ""
        try:
            self.look()
        except NoPicture as e:
            problem = str(e)
        now = self.get_clock().now()
        out = SceneState(arm_moving=self.moving, seen_ratio=float(self.seen), source="live_table", problem=problem)
        out.header.frame_id = "base_link"
        out.header.stamp = rclpy.time.Time(nanoseconds=self.used).to_msg() if self.used else now.to_msg()
        for o in self.table.objects(now.nanoseconds / 1e9, self.stale_s):
            m = SceneObject(id=str(o["id"]), width_m=min(o["size"]) / 1000, length_m=max(o["size"]) / 1000, height_m=max(0.0, o["height"]) / 1000,
                            yaw_rad=math.radians(o["angle"]), age_s=max(0.0, float(o["age_s"])), stale=o["stale"], near_cable=o["near_cable"],
                            at_edge=o["at_edge"])
            m.position_m.x, m.position_m.y, m.position_m.z = o["x"] / 1000, o["y"] / 1000, m.height_m
            out.objects.append(m)
        self.pub.publish(out)
        if self.pub_view.get_subscription_count():
            png = np.dstack([self.picture, freshness(self.table, self.picture, now.nanoseconds / 1e9)])
            view = CompressedImage(header=out.header, format="bgra8; png compressed bgra8")
            view.data = cv2.imencode(".png", png, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
            self.pub_view.publish(view)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TableSceneNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
