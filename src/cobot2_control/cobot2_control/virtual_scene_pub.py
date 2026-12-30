#!/usr/bin/env python3
"""RViz 가상 씬 퍼블리셔 (`visualization_msgs/msg/MarkerArray`, `/cobot2/virtual_scene`).

`mode:=virtual`(DRCF 에뮬레이터 + `gripper_virtual_node`)은 작업대·구역·물체를 렌더링하지
않으므로, `config/zones.yaml` 기준으로 아래 요소를 RViz 마커로 시각화합니다.
  - 작업대(table slab, 상면 Z = `floor_z_mm`)
  - 작업 영역 경계 박스(`area_x_mm`, `area_y_mm`, `min_z_mm..max_z_mm`)
  - 구역(`user_handover`, `place_default`, `safe_drop`) + `tidy_tray` 슬롯 4칸 + 라벨
  - 타깃 물체(`cup`, `snack`, `remote`, `box`) 및 2차 배치 대상(`tray`)
    * `holding=True`일 때는 현재 TCP 포즈를 따라 이동하고, 해제 시 놓은 위치에 유지됩니다.

독립 실행 예:
  python3 virtual_scene_pub.py
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .robot_tasks import GraspTarget, ZoneConfig, load_zone_config


def _euler_zyz_deg_to_quat(rx_deg: float, ry_deg: float, rz_deg: float) -> Tuple[float, float, float, float]:
    from scipy.spatial.transform import Rotation

    q = Rotation.from_euler("ZYZ", [rx_deg, ry_deg, rz_deg], degrees=True).as_quat()
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _make_color(r: float, g: float, b: float, a: float = 1.0):
    from std_msgs.msg import ColorRGBA

    c = ColorRGBA()
    c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
    return c


class VirtualScenePublisher:
    """`MarkerArray`로 작업대·구역·물체를 `/cobot2/virtual_scene`에 발행합니다."""

    def __init__(
        self,
        node,
        zone_config: Optional[ZoneConfig] = None,
        *,
        topic: str = "/cobot2/virtual_scene",
        frame_id: str = "base_link",
    ):
        from visualization_msgs.msg import Marker, MarkerArray

        self._Marker = Marker
        self._MarkerArray = MarkerArray
        self.node = node
        self.cfg = zone_config if zone_config is not None else load_zone_config()
        self.frame_id = frame_id
        self.pub = node.create_publisher(MarkerArray, topic, 10)

        self._active_target: Optional[GraspTarget] = None
        self._target_center_mm: Optional[List[float]] = None
        self._target_height_mm: float = 90.0
        self._target_width_mm: float = 60.0
        self._target_name: str = "cup"
        self._secondary: Optional[GraspTarget] = None
        self._was_holding: bool = False
        self._held_offset_z_mm: float = 0.0

    def set_target(self, target: Optional[GraspTarget], secondary: Optional[GraspTarget] = None) -> None:
        self._active_target = target
        self._secondary = secondary
        if target is None or target.base_mm is None:
            self._target_center_mm = None
            return
        h = float(target.height_mm)
        floor_z = float(self.cfg.floor_z_mm)
        self._target_name = str(target.name)
        self._target_height_mm = h
        self._target_width_mm = float(target.width_mm)
        # 마커 중심 Z = 바닥 + 높이/2 (시각적으로 테이블 위에 정확히 안착)
        self._target_center_mm = [float(target.base_mm[0]), float(target.base_mm[1]), floor_z + h * 0.5]
        self._was_holding = False

    def reset_target(self) -> None:
        if self._active_target is not None:
            self.set_target(self._active_target, self._secondary)

    def _new_marker(self, ns: str, mid: int, mtype: int, stamp):
        m = self._Marker()
        m.header.frame_id = self.frame_id
        m.header.stamp = stamp
        m.ns = ns
        m.id = int(mid)
        m.type = mtype
        m.action = self._Marker.ADD
        m.pose.orientation.w = 1.0
        return m

    def build_markers(
        self,
        *,
        tcp_pose_mm: Optional[Sequence[float]] = None,
        holding: bool = False,
        tidy_slots_snapshot: Optional[Sequence[Optional[str]]] = None,
    ):
        from geometry_msgs.msg import Point

        M = self._Marker
        stamp = self.node.get_clock().now().to_msg()
        arr = self._MarkerArray()
        bounds = self.cfg.bounds
        floor_z = float(self.cfg.floor_z_mm)

        # 1) 작업대 상판 (상면 Z = floor_z_mm, 두께 30 mm)
        cx = 0.5 * (bounds.area_x_mm[0] + bounds.area_x_mm[1]) * 0.001
        cy = 0.5 * (bounds.area_y_mm[0] + bounds.area_y_mm[1]) * 0.001
        sx = (bounds.area_x_mm[1] - bounds.area_x_mm[0]) * 0.001 + 0.16
        sy = (bounds.area_y_mm[1] - bounds.area_y_mm[0]) * 0.001 + 0.20
        table_thick = 0.03
        table = self._new_marker("table", 0, M.CUBE, stamp)
        table.pose.position.x = cx
        table.pose.position.y = cy
        table.pose.position.z = floor_z * 0.001 - table_thick * 0.5
        table.scale.x, table.scale.y, table.scale.z = sx, sy, table_thick
        table.color = _make_color(0.76, 0.70, 0.60, 0.85)
        arr.markers.append(table)

        # 2) 작업 영역 경계 박스 와이어프레임 (LINE_LIST)
        x0, x1 = bounds.area_x_mm[0] * 0.001, bounds.area_x_mm[1] * 0.001
        y0, y1 = bounds.area_y_mm[0] * 0.001, bounds.area_y_mm[1] * 0.001
        z0, z1 = bounds.min_z_mm * 0.001, bounds.max_z_mm * 0.001
        corners = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        box = self._new_marker("workspace_bounds", 1, M.LINE_LIST, stamp)
        box.scale.x = 0.005
        box.color = _make_color(0.20, 0.75, 1.0, 0.45)
        for a, b in edges:
            p1, p2 = Point(), Point()
            p1.x, p1.y, p1.z = corners[a]
            p2.x, p2.y, p2.z = corners[b]
            box.points.extend((p1, p2))
        arr.markers.append(box)

        # 3) 구역 패드 및 텍스트 라벨
        zone_colors: Dict[str, Tuple[float, float, float, float]] = {
            "user_handover": (0.10, 0.75, 0.95, 0.55),
            "place_default": (0.20, 0.80, 0.35, 0.55),
            "safe_drop": (1.00, 0.60, 0.15, 0.55),
        }
        zid = 10
        for name, pose in self.cfg.zones.items():
            rgba = zone_colors.get(name, (0.7, 0.7, 0.7, 0.45))
            if name == "user_handover":
                pad = self._new_marker("zones", zid, M.SPHERE, stamp)
                pad.scale.x = pad.scale.y = pad.scale.z = 0.09
                pad.pose.position.z = float(pose[2]) * 0.001
            else:
                pad = self._new_marker("zones", zid, M.CYLINDER, stamp)
                pad.scale.x = pad.scale.y = 0.11
                pad.scale.z = 0.008
                pad.pose.position.z = floor_z * 0.001 + 0.004
            pad.pose.position.x = float(pose[0]) * 0.001
            pad.pose.position.y = float(pose[1]) * 0.001
            pad.color = _make_color(*rgba)
            arr.markers.append(pad)

            lbl = self._new_marker("zone_labels", zid + 100, M.TEXT_VIEW_FACING, stamp)
            lbl.pose.position.x = float(pose[0]) * 0.001
            lbl.pose.position.y = float(pose[1]) * 0.001
            lbl.pose.position.z = (
                float(pose[2]) * 0.001 + 0.08
                if name == "user_handover"
                else floor_z * 0.001 + 0.06
            )
            lbl.scale.z = 0.045
            lbl.text = name
            lbl.color = _make_color(1.0, 1.0, 1.0, 0.95)
            arr.markers.append(lbl)
            zid += 1

        # 4) 정리 트레이 슬롯 (tidy_tray)
        occ_list = list(tidy_slots_snapshot) if tidy_slots_snapshot is not None else [None] * len(self.cfg.tidy_slots)
        for idx, pose in enumerate(self.cfg.tidy_slots):
            is_occ = idx < len(occ_list) and occ_list[idx] is not None
            slot = self._new_marker("tidy_slots", 50 + idx, M.CUBE, stamp)
            slot.pose.position.x = float(pose[0]) * 0.001
            slot.pose.position.y = float(pose[1]) * 0.001
            slot.pose.position.z = floor_z * 0.001 + 0.005
            slot.scale.x, slot.scale.y, slot.scale.z = 0.085, 0.085, 0.01
            slot.color = (
                _make_color(0.75, 0.25, 0.85, 0.80)
                if is_occ
                else _make_color(0.55, 0.35, 0.85, 0.45)
            )
            arr.markers.append(slot)

            slbl = self._new_marker("tidy_labels", 150 + idx, M.TEXT_VIEW_FACING, stamp)
            slbl.pose.position.x = float(pose[0]) * 0.001
            slbl.pose.position.y = float(pose[1]) * 0.001
            slbl.pose.position.z = floor_z * 0.001 + 0.04
            slbl.scale.z = 0.032
            slbl.text = f"tidy#{idx}" + (f" ({occ_list[idx]})" if is_occ else "")
            slbl.color = _make_color(0.92, 0.85, 1.0, 0.95)
            arr.markers.append(slbl)

        # 5) 2차 배치 대상 (tray — PLACE_ON_OBJECT용)
        if self._secondary is not None and self._secondary.base_mm is not None:
            sec = self._secondary
            sm = self._new_marker("secondary_object", 200, M.CUBE, stamp)
            sm.pose.position.x = float(sec.base_mm[0]) * 0.001
            sm.pose.position.y = float(sec.base_mm[1]) * 0.001
            sm.pose.position.z = (floor_z + float(sec.height_mm) * 0.5) * 0.001
            sm.scale.x = float(sec.width_mm) * 0.001 + 0.04
            sm.scale.y = float(sec.width_mm) * 0.001 + 0.04
            sm.scale.z = float(sec.height_mm) * 0.001
            sm.color = _make_color(0.25, 0.55, 0.95, 0.85)
            arr.markers.append(sm)

            sl = self._new_marker("secondary_label", 201, M.TEXT_VIEW_FACING, stamp)
            sl.pose.position.x = sm.pose.position.x
            sl.pose.position.y = sm.pose.position.y
            sl.pose.position.z = (floor_z + float(sec.height_mm) + 40.0) * 0.001
            sl.scale.z = 0.04
            sl.text = sec.name
            sl.color = _make_color(0.75, 0.90, 1.0, 1.0)
            arr.markers.append(sl)

        # 6) 타깃 물체 (holding 시 TCP 추종, 해제 시 현재 위치에 안착)
        if self._target_center_mm is not None:
            if holding and tcp_pose_mm is not None:
                if not self._was_holding:
                    self._held_offset_z_mm = self._target_center_mm[2] - float(tcp_pose_mm[2])
                    self._was_holding = True
                self._target_center_mm = [
                    float(tcp_pose_mm[0]),
                    float(tcp_pose_mm[1]),
                    float(tcp_pose_mm[2]) + self._held_offset_z_mm,
                ]
            elif self._was_holding and not holding:
                self._was_holding = False

            name_l = self._target_name.lower()
            is_cyl = any(k in name_l for k in ("cup", "mug", "bottle", "can", "glass"))
            om = self._new_marker("target_object", 300, M.CYLINDER if is_cyl else M.CUBE, stamp)
            om.pose.position.x = self._target_center_mm[0] * 0.001
            om.pose.position.y = self._target_center_mm[1] * 0.001
            om.pose.position.z = self._target_center_mm[2] * 0.001
            if holding and tcp_pose_mm is not None:
                qx, qy, qz, qw = _euler_zyz_deg_to_quat(
                    float(tcp_pose_mm[3]), float(tcp_pose_mm[4]), float(tcp_pose_mm[5])
                )
                om.pose.orientation.x = qx
                om.pose.orientation.y = qy
                om.pose.orientation.z = qz
                om.pose.orientation.w = qw
            w_m = max(0.025, self._target_width_mm * 0.001)
            h_m = max(0.020, self._target_height_mm * 0.001)
            om.scale.x = w_m
            om.scale.y = w_m if is_cyl else max(0.04, w_m * 1.4)
            om.scale.z = h_m
            om.color = (
                _make_color(0.95, 0.30, 0.25, 0.95)
                if holding
                else _make_color(0.98, 0.78, 0.18, 0.95)
            )
            arr.markers.append(om)

            ol = self._new_marker("target_label", 301, M.TEXT_VIEW_FACING, stamp)
            ol.pose.position.x = om.pose.position.x
            ol.pose.position.y = om.pose.position.y
            ol.pose.position.z = om.pose.position.z + h_m * 0.5 + 0.045
            ol.scale.z = 0.04
            ol.text = f"{self._target_name}{' [HELD]' if holding else ''}"
            ol.color = _make_color(1.0, 0.95, 0.75, 1.0)
            arr.markers.append(ol)
        else:
            del_m = self._new_marker("target_object", 300, M.CUBE, stamp)
            del_m.action = M.DELETE
            arr.markers.append(del_m)
            del_l = self._new_marker("target_label", 301, M.TEXT_VIEW_FACING, stamp)
            del_l.action = M.DELETE
            arr.markers.append(del_l)

        return arr

    def publish(
        self,
        *,
        tcp_pose_mm: Optional[Sequence[float]] = None,
        holding: bool = False,
        tidy_slots_snapshot: Optional[Sequence[Optional[str]]] = None,
    ) -> int:
        arr = self.build_markers(
            tcp_pose_mm=tcp_pose_mm,
            holding=holding,
            tidy_slots_snapshot=tidy_slots_snapshot,
        )
        self.pub.publish(arr)
        return len(arr.markers)


def main() -> None:
    import rclpy

    rclpy.init()
    node = rclpy.create_node("cobot2_virtual_scene_pub")
    viz = VirtualScenePublisher(node)
    viz.set_target(
        GraspTarget(name="cup", base_mm=[380.0, 50.0, 189.0], height_mm=90.0, width_mm=60.0),
        secondary=GraspTarget(name="tray", base_mm=[460.0, 140.0, 149.0], height_mm=50.0, width_mm=80.0),
    )
    node.get_logger().info("Publishing RViz virtual scene on /cobot2/virtual_scene (base_link)")
    try:
        while rclpy.ok():
            viz.publish()
            rclpy.spin_once(node, timeout_sec=0.2)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
