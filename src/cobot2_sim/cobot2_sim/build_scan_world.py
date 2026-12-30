#!/usr/bin/env python3
"""실측 테이블 스캔 데이터(`workspace.json`, `live_table_setup.npz`, `live_table_clutter.npz`)를
Gazebo Harmonic (SDF 1.9) 월드로 변환하는 오프라인 생성기.

원칙:
  - 모든 물리량은 REP-103 SI 단위(m, rad)로 변환해 기록합니다.
  - 입력 파일은 CLI 인자 또는 명시 경로로 주입하며 특정 PC 절대경로를 하드코딩하지 않습니다.
  - Real-to-Sim 실측 마찰 데이터가 없으므로 기본 마찰값은 보수적(낮은 테이블 마찰) 프로파일을 사용합니다.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class ClutterBox:
    """실측 고정 케이블/장애물 높이맵에서 추출한 단일 직육면체 근사."""

    name: str
    center_xy_m: Tuple[float, float]
    size_xyz_m: Tuple[float, float, float]
    area_cells: int


def extract_clutter_boxes(
    clutter_mm: np.ndarray,
    box_mm: Sequence[float],
    *,
    cell_mm: float = 5.0,
    min_height_mm: float = 8.0,
    min_area_cells: int = 8,
    max_boxes: int = 8,
) -> List[ClutterBox]:
    """`live_table_clutter.npz` 높이맵에서 유의미한 고정 케이블·단차 클러스터를 추출."""
    arr = np.asarray(clutter_mm, dtype=np.float32)
    ny, nx = arr.shape
    x0_mm, _x1_mm, y0_mm, _y1_mm = [float(v) for v in box_mm]
    xs = x0_mm + (np.arange(nx) + 0.5) * cell_mm
    ys = y0_mm + (np.arange(ny) + 0.5) * cell_mm
    gx, gy = np.meshgrid(xs, ys)

    mask = (np.nan_to_num(arr, nan=0.0) >= float(min_height_mm)).astype(np.uint8)
    n_lab, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    raw: List[Tuple[int, ClutterBox]] = []
    for i in range(1, n_lab):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < min_area_cells:
            continue
        m = lab == i
        cx_mm = 0.5 * (float(gx[m].min()) + float(gx[m].max()))
        cy_mm = 0.5 * (float(gy[m].min()) + float(gy[m].max()))
        sx_mm = max(cell_mm, float(gx[m].max() - gx[m].min()) + cell_mm)
        sy_mm = max(cell_mm, float(gy[m].max() - gy[m].min()) + cell_mm)
        hz_mm = max(min_height_mm, float(np.percentile(arr[m], 90)))
        raw.append(
            (
                area,
                ClutterBox(
                    name=f"scan_cable_{len(raw) + 1}",
                    center_xy_m=(cx_mm * 1e-3, cy_mm * 1e-3),
                    size_xyz_m=(sx_mm * 1e-3, sy_mm * 1e-3, hz_mm * 1e-3),
                    area_cells=area,
                ),
            )
        )

    raw.sort(key=lambda item: item[0], reverse=True)
    # 정렬 후 이름 번호를 면적 순으로 다시 부여
    out: List[ClutterBox] = []
    for idx, (_area, b) in enumerate(raw[:max_boxes], start=1):
        out.append(
            ClutterBox(
                name=f"scan_cable_{idx}",
                center_xy_m=b.center_xy_m,
                size_xyz_m=b.size_xyz_m,
                area_cells=b.area_cells,
            )
        )
    return out


def render_scan_world_sdf(
    *,
    world_name: str,
    table_box_mm: Sequence[float],
    map_box_mm: Sequence[float],
    wall_box_mm: Sequence[float],
    wall_x_mm: float,
    table_z_m: float,
    clutter_boxes: Sequence[ClutterBox],
    table_mu: float = 0.28,
    object_mu: float = 0.65,
    webcam_pos_m: Tuple[float, float, float] = (0.615, -0.309, 0.463),
) -> str:
    """실측 치수·벽면·케이블 단차 및 일상 물체가 포함된 Gazebo SDF 1.9 문자열 생성."""
    tx0, tx1, ty0, ty1 = [float(v) * 1e-3 for v in table_box_mm]
    _mx0, _mx1, _my0, my1 = [float(v) * 1e-3 for v in map_box_mm]
    wy0, wy1, wz0, wz1 = [float(v) * 1e-3 for v in wall_box_mm]
    wx = float(wall_x_mm) * 1e-3

    # 상판 두께 30 mm, 상면 높이 = table_z_m
    thick = 0.030
    tcx, tcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
    tsx, tsy = max(0.20, tx1 - tx0), max(0.20, ty1 - ty0)
    tcz = table_z_m - 0.5 * thick

    # 실측 뒷벽
    wcy = 0.5 * (wy0 + wy1)
    wsy = max(0.20, wy1 - wy0)
    wcz = table_z_m + 0.5 * (wz0 + wz1)
    wsz = max(0.20, wz1 - wz0)

    # 좌측 확장 서랍 영역 (테이블 y1 바깥에 실제 서랍이 있을 때만 추가)
    drawer_xml = ""
    if my1 > ty1 + 0.08:
        dy0 = ty1 + 0.06
        dy1 = my1
        dcy = 0.5 * (dy0 + dy1)
        dsy = dy1 - dy0
        drawer_xml = f"""
    <!-- 실측 확장 맵 기준 좌측 서랍/박스 영역 -->
    <model name="scan_left_drawer">
      <static>true</static>
      <pose>{0.58:.3f} {dcy:.3f} {table_z_m + 0.14:.3f} 0 0 0</pose>
      <link name="drawer_link">
        <collision name="col"><geometry><box><size>0.48 {dsy:.3f} 0.28</size></box></geometry></collision>
        <visual name="vis">
          <geometry><box><size>0.48 {dsy:.3f} 0.28</size></box></geometry>
          <material><ambient>0.62 0.58 0.52 1</ambient><diffuse>0.70 0.65 0.58 1</diffuse></material>
        </visual>
      </link>
    </model>"""

    # 실측 고정 케이블 단차 XML
    cable_lines: List[str] = []
    for cb in clutter_boxes:
        cx, cy = cb.center_xy_m
        sx, sy, sz = cb.size_xyz_m
        cz = table_z_m + 0.5 * sz
        cable_lines.append(
            f"""    <model name="{cb.name}">
      <static>true</static>
      <pose>{cx:.4f} {cy:.4f} {cz:.4f} 0 0 0</pose>
      <link name="link">
        <collision name="col">
          <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
          <surface><friction><ode><mu>{table_mu:.2f}</mu><mu2>{table_mu:.2f}</mu2></ode></friction></surface>
        </collision>
        <visual name="vis">
          <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
          <material><ambient>0.12 0.12 0.14 1</ambient><diffuse>0.18 0.18 0.22 1</diffuse></material>
        </visual>
      </link>
    </model>"""
        )
    cables_xml = "\n".join(cable_lines)

    wpx, wpy, wpz = webcam_pos_m
    obj_z = table_z_m
    return f"""<?xml version="1.0" ?>
<!--
  실측 스캔(workspace.json + live_table_setup.npz + live_table_clutter.npz) 기반
  Gazebo Harmonic 보수적 시뮬레이션 월드 (build_scan_world.py 자동 생성).
  좌표계: 로봇 base_link = 월드 원점, 작업대 상면 Z = {table_z_m:.4f} m, table_mu = {table_mu:.2f}.
-->
<sdf version="1.9">
  <world name="{world_name}">
    <physics name="dart_1ms" type="dart">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>1000</real_time_update_rate>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin filename="gz-sim-forcetorque-system" name="gz::sim::systems::ForceTorque"/>

    <scene>
      <ambient>0.55 0.55 0.55 1</ambient>
      <background>0.82 0.86 0.90 1</background>
      <shadows>true</shadows>
    </scene>

    <light type="directional" name="sun_main">
      <cast_shadows>true</cast_shadows>
      <pose>0.6 -0.4 3.0 0 0 0</pose>
      <diffuse>0.92 0.90 0.86 1</diffuse>
      <specular>0.25 0.25 0.25 1</specular>
      <direction>-0.35 0.2 -0.92</direction>
    </light>

    <!-- 방 바닥 -->
    <model name="room_floor">
      <static>true</static>
      <pose>0 0 -0.60 0 0 0</pose>
      <link name="floor_link">
        <collision name="col"><geometry><plane><normal>0 0 1</normal><size>8 8</size></plane></geometry></collision>
        <visual name="vis">
          <geometry><plane><normal>0 0 1</normal><size>8 8</size></plane></geometry>
          <material><ambient>0.58 0.50 0.42 1</ambient><diffuse>0.64 0.55 0.46 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- 실측 치수 기반 작업대 (보수적 마찰 mu={table_mu:.2f}) -->
    <model name="scan_table">
      <static>true</static>
      <link name="table_link">
        <collision name="top_col">
          <pose>{tcx:.4f} {tcy:.4f} {tcz:.4f} 0 0 0</pose>
          <geometry><box><size>{tsx:.4f} {tsy:.4f} {thick:.4f}</size></box></geometry>
          <surface><friction><ode><mu>{table_mu:.2f}</mu><mu2>{table_mu:.2f}</mu2></ode></friction></surface>
        </collision>
        <visual name="top_vis">
          <pose>{tcx:.4f} {tcy:.4f} {tcz:.4f} 0 0 0</pose>
          <geometry><box><size>{tsx:.4f} {tsy:.4f} {thick:.4f}</size></box></geometry>
          <material><ambient>0.82 0.80 0.76 1</ambient><diffuse>0.88 0.86 0.82 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- 실측 뒷벽 (wall_x={wx:.3f} m) -->
    <model name="scan_back_wall">
      <static>true</static>
      <pose>{wx:.4f} {wcy:.4f} {wcz:.4f} 0 0 0</pose>
      <link name="wall_link">
        <collision name="col"><geometry><box><size>0.04 {wsy:.4f} {wsz:.4f}</size></box></geometry></collision>
        <visual name="vis">
          <geometry><box><size>0.04 {wsy:.4f} {wsz:.4f}</size></box></geometry>
          <material><ambient>0.86 0.85 0.82 1</ambient><diffuse>0.90 0.89 0.86 1</diffuse></material>
        </visual>
      </link>
    </model>
{drawer_xml}
    <!-- 가상 사용자 웹캠 기준 마커 (시각 전용, 실측 webcam_prior.json 좌표) -->
    <model name="virtual_webcam_marker">
      <static>true</static>
      <pose>{wpx:.3f} {wpy:.3f} {wpz + table_z_m:.3f} 0 0 0</pose>
      <link name="cam_link">
        <visual name="body">
          <geometry><box><size>0.03 0.06 0.025</size></box></geometry>
          <material><ambient>0.10 0.45 0.85 1</ambient><diffuse>0.15 0.55 0.95 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- 실측 고정 케이블/단차 클러스터 -->
{cables_xml}

    <!-- 보수적 마찰 일상 조작 물체 (object_mu={object_mu:.2f}) -->
    <model name="cup">
      <pose>0.380 0.080 {obj_z + 0.045:.4f} 0 0 0</pose>
      <link name="link">
        <inertial><mass>0.16</mass><inertia><ixx>1.4e-4</ixx><iyy>1.4e-4</iyy><izz>9.0e-5</izz></inertia></inertial>
        <collision name="col">
          <geometry><cylinder><radius>0.033</radius><length>0.090</length></cylinder></geometry>
          <surface><friction><ode><mu>{object_mu:.2f}</mu><mu2>{object_mu:.2f}</mu2></ode></friction></surface>
        </collision>
        <visual name="vis">
          <geometry><cylinder><radius>0.033</radius><length>0.090</length></cylinder></geometry>
          <material><ambient>0.85 0.32 0.22 1</ambient><diffuse>0.92 0.38 0.26 1</diffuse></material>
        </visual>
      </link>
    </model>

    <model name="medicine_bottle">
      <pose>0.460 -0.020 {obj_z + 0.040:.4f} 0 0 0</pose>
      <link name="link">
        <inertial><mass>0.09</mass><inertia><ixx>6.0e-5</ixx><iyy>6.0e-5</iyy><izz>3.0e-5</izz></inertia></inertial>
        <collision name="col">
          <geometry><cylinder><radius>0.022</radius><length>0.080</length></cylinder></geometry>
          <surface><friction><ode><mu>{object_mu:.2f}</mu><mu2>{object_mu:.2f}</mu2></ode></friction></surface>
        </collision>
        <visual name="vis">
          <geometry><cylinder><radius>0.022</radius><length>0.080</length></cylinder></geometry>
          <material><ambient>0.90 0.55 0.10 1</ambient><diffuse>0.95 0.62 0.16 1</diffuse></material>
        </visual>
      </link>
    </model>

    <model name="remote">
      <pose>0.410 0.200 {obj_z + 0.011:.4f} 0 0 0.18</pose>
      <link name="link">
        <inertial><mass>0.12</mass><inertia><ixx>2.5e-4</ixx><iyy>4.0e-5</iyy><izz>2.6e-4</izz></inertia></inertial>
        <collision name="col">
          <geometry><box><size>0.160 0.044 0.022</size></box></geometry>
          <surface><friction><ode><mu>{object_mu:.2f}</mu><mu2>{object_mu:.2f}</mu2></ode></friction></surface>
        </collision>
        <visual name="vis">
          <geometry><box><size>0.160 0.044 0.022</size></box></geometry>
          <material><ambient>0.18 0.20 0.24 1</ambient><diffuse>0.24 0.26 0.30 1</diffuse></material>
        </visual>
      </link>
    </model>

    <model name="apple_proxy">
      <pose>0.340 -0.090 {obj_z + 0.036:.4f} 0 0 0</pose>
      <link name="link">
        <inertial><mass>0.18</mass><inertia><ixx>1.0e-4</ixx><iyy>1.0e-4</iyy><izz>1.0e-4</izz></inertia></inertial>
        <collision name="col">
          <geometry><sphere><radius>0.036</radius></sphere></geometry>
          <surface><friction><ode><mu>{object_mu:.2f}</mu><mu2>{object_mu:.2f}</mu2></ode></friction></surface>
        </collision>
        <visual name="vis">
          <geometry><sphere><radius>0.036</radius></sphere></geometry>
          <material><ambient>0.78 0.16 0.14 1</ambient><diffuse>0.88 0.20 0.18 1</diffuse></material>
        </visual>
      </link>
    </model>
  </world>
</sdf>
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="실측 스캔 NPZ/JSON -> Gazebo SDF 1.9 변환기")
    ap.add_argument("--workspace-json", type=Path, required=True, help="workspace.json 경로")
    ap.add_argument("--setup-npz", type=Path, required=True, help="live_table_setup.npz 경로")
    ap.add_argument("--clutter-npz", type=Path, default=None, help="live_table_clutter.npz 경로 (선택)")
    ap.add_argument("--out-sdf", type=Path, required=True, help="출력 SDF 파일 경로")
    ap.add_argument("--world-name", default="cobot2_real_scan_conservative")
    ap.add_argument("--table-z-offset-m", type=float, default=0.0295, help="테이블 상면 Z 오프셋 (기본 zones_real.yaml 0.0295 m)")
    ap.add_argument("--table-mu", type=float, default=0.28, help="보수적 테이블 마찰계수")
    ap.add_argument("--object-mu", type=float, default=0.65, help="보수적 물체 마찰계수")
    ap.add_argument("--webcam-pos-m", nargs=3, type=float, default=[0.615, -0.309, 0.463])
    args = ap.parse_args(argv)

    ws = json.loads(args.workspace_json.read_text(encoding="utf-8"))
    setup = np.load(args.setup_npz, allow_pickle=True)
    box_mm = [float(v) for v in setup["box"].tolist()]
    map_box_mm = [float(v) for v in ws.get("map_box_mm", box_mm)]
    wall_box_mm = [float(v) for v in ws.get("wall_box_mm", [-770, 560, -21, 670])]
    wall_x_mm = float(ws.get("wall_x_mm", 927.0))

    clutter_boxes: List[ClutterBox] = []
    if args.clutter_npz is not None and args.clutter_npz.is_file():
        clutter_data = np.load(args.clutter_npz, allow_pickle=True)
        clutter_boxes = extract_clutter_boxes(clutter_data["clutter"], box_mm)

    sdf_text = render_scan_world_sdf(
        world_name=args.world_name,
        table_box_mm=box_mm,
        map_box_mm=map_box_mm,
        wall_box_mm=wall_box_mm,
        wall_x_mm=wall_x_mm,
        table_z_m=float(args.table_z_offset_m),
        clutter_boxes=clutter_boxes,
        table_mu=float(args.table_mu),
        object_mu=float(args.object_mu),
        webcam_pos_m=(float(args.webcam_pos_m[0]), float(args.webcam_pos_m[1]), float(args.webcam_pos_m[2])),
    )
    args.out_sdf.parent.mkdir(parents=True, exist_ok=True)
    args.out_sdf.write_text(sdf_text, encoding="utf-8")
    print(f"SDF 생성 완료: {args.out_sdf} (케이블 클러스터 {len(clutter_boxes)}개, table_z={args.table_z_offset_m:.4f} m, mu={args.table_mu:.2f}/{args.object_mu:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
