#!/usr/bin/env python3
"""실기(Real HW) · 시뮬레이션 공통 대화형 프리플라이트 점검 · 캘리브레이션 · 스모크 검증 도우미.

실행 예시:
  # 1) 로봇 움직임 없이 통신·토픽·TF·TCP·작업대 깊이 높이만 즉시 점검 (실기 투입 직전 필수!)
  source scripts/ros_env.sh lan    # 로컬 Gazebo 점검 시에는 local
  ros2 run cobot2_control real_hw_assistant --check-only

  # 2) 단계별 한글 설명을 읽으며 TCP 등록 · 작업대 floor_z 캘리브레이션 · 미세 조그까지 대화형 진행
  ros2 run cobot2_control real_hw_assistant
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .bag_recorder import default_bag_root
from .robot_tasks import load_zone_config


def _banner(step_no: int, title: str, explanation: str) -> None:
    print("\n" + "=" * 78)
    print(f" [단계 {step_no}] {title}")
    print("-" * 78)
    for line in explanation.strip().splitlines():
        print(f"   {line}")
    print("=" * 78)


def _ask(prompt: str, *, auto_yes: bool = False, default: str = "n") -> str:
    if auto_yes:
        return "y"
    if not sys.stdin.isatty():
        return default
    ans = input(f"\n👉 {prompt} ").strip().lower()
    return ans if ans else default


def measure_tabletop_depth_plane_mm(
    depth_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
    *,
    x_range_m: Tuple[float, float] = (0.28, 0.56),
    y_range_m: Tuple[float, float] = (-0.22, 0.22),
    expected_floor_m: float = 0.099,
    search_band_m: float = 0.12,
) -> Optional[Dict[str, float]]:
    """Estimate tabletop `floor_z_mm` and plane tilt deg from D435i depth image in `base_link`."""
    fx, fy, cx, cy = intrinsics
    if fx <= 0.0 or fy <= 0.0:
        return None
    h, w = depth_m.shape[:2]
    vv, uu = np.mgrid[0:h:3, 0:w:3]
    sd = depth_m[::3, ::3]
    valid = np.isfinite(sd) & (sd >= 0.15) & (sd <= 1.4)
    if int(np.sum(valid)) < 80:
        return None
    z = np.where(valid, sd, 0.0)
    pts_c = np.stack([(uu - cx) * z / fx, (vv - cy) * z / fy, z], axis=-1)
    pts_b = (pts_c @ T_base_cam[:3, :3].T + T_base_cam[:3, 3])[valid]

    in_xy = (
        (pts_b[:, 0] >= x_range_m[0])
        & (pts_b[:, 0] <= x_range_m[1])
        & (pts_b[:, 1] >= y_range_m[0])
        & (pts_b[:, 1] <= y_range_m[1])
        & (np.abs(pts_b[:, 2] - expected_floor_m) <= search_band_m)
    )
    cand = pts_b[in_xy]
    if cand.shape[0] < 60:
        return None

    # Lowest dense 15~45th percentile mode corresponds to the bare tabletop surface (below objects)
    low_cut = float(np.percentile(cand[:, 2], 30.0))
    plane_pts = cand[np.abs(cand[:, 2] - low_cut) <= 0.012]
    if plane_pts.shape[0] < 40:
        plane_pts = cand

    floor_med_m = float(np.median(plane_pts[:, 2]))
    # Least-squares plane z = a*x + b*y + c -> normal = [-a, -b, 1]
    A = np.column_stack([plane_pts[:, 0], plane_pts[:, 1], np.ones(plane_pts.shape[0])])
    coef, _, _, _ = np.linalg.lstsq(A, plane_pts[:, 2], rcond=None)
    normal = np.array([-coef[0], -coef[1], 1.0], dtype=np.float64)
    normal /= max(1e-9, float(np.linalg.norm(normal)))
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(normal[2])))))
    std_mm = float(np.std(plane_pts[:, 2] - (A @ coef))) * 1000.0
    return {
        "floor_z_depth_mm": round(floor_med_m * 1000.0, 2),
        "plane_tilt_deg": round(tilt_deg, 2),
        "plane_rms_mm": round(std_mm, 2),
        "sample_points": int(plane_pts.shape[0]),
    }


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="cobot2 실기/시뮬 대화형 점검 및 캘리브레이션 도우미")
    parser.add_argument("--check-only", action="store_true", help="로봇 이동·설정 변경 없이 무동작 진단만 수행")
    parser.add_argument("--namespace", default="/dsr01", help="두산 컨트롤러 네임스페이스")
    parser.add_argument("--expected-tcp", default="GripperDA_v2", help="권장 활성 TCP 이름")
    parser.add_argument("--tcp-z-mm", type=float, default=222.0, help="RG2 끝단 TCP Z 오프셋 (mm)")
    parser.add_argument("--compressed", action="store_true", help="실기 LAN 대역폭 보호: /compressed 및 /compressedDepth 구독")
    parsed, ros_args = parser.parse_known_args(args=args)

    import rclpy
    from cobot2_msgs.action import ManualMove
    from cobot2_msgs.msg import ArmTelemetry
    from cobot2_msgs.srv import EstimateGrasp
    from cobot2_perception.urdf_self_filter import RG2_LINK_NAMES
    from control_msgs.action import GripperCommand
    from cv_bridge import CvBridge
    from rcl_interfaces.msg import Parameter as RosParam, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image
    from std_msgs.msg import Float64MultiArray
    import tf2_ros

    rclpy.init(args=ros_args)
    node = Node("cobot2_real_hw_assistant")
    bridge = CvBridge()
    tf_buffer = tf2_ros.Buffer()
    tf2_ros.TransformListener(tf_buffer, node)
    zone_cfg = load_zone_config()

    state: Dict[str, Any] = {
        "rgb_wh": None,
        "depth_m": None,
        "info": None,
        "rt_ft_count": 0,
        "rt_tcp_count": 0,
        "tel": None,
    }
    lock = threading.Lock()

    def _on_rgb(msg: Image):
        with lock:
            state["rgb_wh"] = (int(msg.width), int(msg.height))

    def _on_depth(msg: Image):
        try:
            raw = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            arr = np.asarray(raw, dtype=np.float64)
            if raw.dtype == np.uint16:
                arr = arr * 0.001
                arr[raw == 0] = np.nan
            else:
                arr[~np.isfinite(arr) | (arr <= 0.0)] = np.nan
            with lock:
                state["depth_m"] = arr
        except Exception:
            pass

    def _on_info(msg: CameraInfo):
        with lock:
            state["info"] = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))

    def _on_rt_ft(_msg: Float64MultiArray):
        with lock:
            state["rt_ft_count"] += 1

    def _on_rt_tcp(_msg: Float64MultiArray):
        with lock:
            state["rt_tcp_count"] += 1

    def _on_tel(msg: ArmTelemetry):
        with lock:
            state["tel"] = msg

    def _on_rgb_comp(msg: CompressedImage):
        import cv2

        try:
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size > 0 else None
            if img is not None:
                with lock:
                    state["rgb_wh"] = (int(img.shape[1]), int(img.shape[0]))
        except Exception:
            pass

    def _on_depth_comp(msg: CompressedImage):
        import cv2

        try:
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            if buf.size <= 12:
                return
            fmt = (msg.format or "").lower()
            payload = buf[12:] if "compresseddepth" in fmt else buf
            raw = cv2.imdecode(payload, cv2.IMREAD_UNCHANGED)
            if raw is None and "compresseddepth" not in fmt:
                raw = cv2.imdecode(buf[12:], cv2.IMREAD_UNCHANGED)
            if raw is None:
                return
            arr = np.asarray(raw, dtype=np.float64)
            if raw.dtype == np.uint16:
                arr = arr * 0.001
                arr[raw == 0] = np.nan
            else:
                arr[~np.isfinite(arr) | (arr <= 0.0)] = np.nan
            with lock:
                state["depth_m"] = arr
        except Exception:
            pass

    if parsed.compressed:
        node.create_subscription(CompressedImage, "/camera/color/image_raw/compressed", _on_rgb_comp, qos_profile_sensor_data)
        node.create_subscription(CompressedImage, "/camera/aligned_depth_to_color/image_raw/compressedDepth", _on_depth_comp, qos_profile_sensor_data)
    else:
        node.create_subscription(Image, "/camera/color/image_raw", _on_rgb, qos_profile_sensor_data)
        node.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw", _on_depth, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, "/camera/color/camera_info", _on_info, qos_profile_sensor_data)
    ns_prefix = parsed.namespace.rstrip("/")
    node.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", _on_rt_ft, 10)
    node.create_subscription(Float64MultiArray, "/rt_topic/actual_tcp_position", _on_rt_tcp, 10)
    if ns_prefix:
        node.create_subscription(Float64MultiArray, f"{ns_prefix}/rt_topic/external_tcp_force", _on_rt_ft, 10)
        node.create_subscription(Float64MultiArray, f"{ns_prefix}/rt_topic/actual_tcp_position", _on_rt_tcp, 10)
    node.create_subscription(ArmTelemetry, "/cobot2/telemetry", _on_tel, 10)

    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()

    report: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "check_only": bool(parsed.check_only),
        "checks": {},
    }

    try:
        # ------------------------------------------------------------------
        # 단계 1: DDS 환경 및 브링업 · 카메라 · 그리퍼 · 코어 노드 통신 점검
        # ------------------------------------------------------------------
        _banner(
            1,
            "네트워크 · DDS · 브링업 및 코어 노드 통신 점검 (로봇 움직임 없음)",
            "현재 터미널의 DDS 설정(로컬 격리 vs 실기 LAN)과 두산 M0609 컨트롤러,\n"
            "OnRobot RG2 그리퍼(Fork 액션 vs 기본 서비스), RealSense D435i 해상도·깊이 정합,\n"
            "그리고 cobot2 인식/제어 노드가 모두 살아 있는지 1.5초 동안 샘플링합니다.",
        )
        time.sleep(1.5)
        disc_range = os.environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE", "(미설정=SUBNET)")
        cyc_uri = os.environ.get("CYCLONEDDS_URI", "(미설정)")
        dom_id = os.environ.get("ROS_DOMAIN_ID", "0")
        print(f"  • DDS 환경: ROS_DOMAIN_ID={dom_id} | DISCOVERY_RANGE={disc_range} | CYCLONEDDS_URI={cyc_uri}")

        ns = parsed.namespace.rstrip("/")
        srv_names = dict(node.get_service_names_and_types())
        dsr_ok = f"{ns}/dsr_controller2/aux_control/get_current_posx" in srv_names
        rg2_srv_ok = "/onrobot/sendCommand" in srv_names
        rg2_act_cli = ActionClient(node, GripperCommand, "/onrobot/gripper_cmd")
        rg2_fork_ok = rg2_act_cli.wait_for_server(timeout_sec=0.6)
        est_cli = node.create_client(EstimateGrasp, "/cobot2/estimate_grasp")
        est_ok = est_cli.wait_for_service(timeout_sec=0.6)
        man_act = ActionClient(node, ManualMove, "/cobot2/manual_move")
        exec_ok = man_act.wait_for_server(timeout_sec=0.6)

        with lock:
            rgb_wh = state["rgb_wh"]
            dm = state["depth_m"]
            intr = state["info"]
            rt_ft_hz = state["rt_ft_count"] / 1.5
            rt_tcp_hz = state["rt_tcp_count"] / 1.5

        print(f"  • [{'정상' if dsr_ok else '미감지'}] M0609 컨트롤러 ({ns}/dsr_controller2/*)")
        print(
            f"  • [{'정상(Fork 액션)' if rg2_fork_ok else ('호환(기본 SetCommand)' if rg2_srv_ok else '미감지')}] "
            f"OnRobot RG2 그리퍼 (action={rg2_fork_ok}, SetCommand={rg2_srv_ok})"
        )
        print(
            f"  • [{'정상' if (rgb_wh and dm is not None and intr) else '미감지'}] RealSense D435i RGB-D "
            f"(RGB 해상도={rgb_wh}, Depth={None if dm is None else dm.shape}, fx={None if not intr else round(intr[0],1)})"
        )
        if rgb_wh and rgb_wh != (640, 480):
            print(
                f"    ℹ️ 실기 고해상도({rgb_wh[0]}x{rgb_wh[1]}) 감지됨 — HMI 카메라 패널이 클릭 좌표를 원본 해상도로 자동 스케일링합니다."
            )
        print(
            f"  • [{'활성' if rt_ft_hz > 5.0 else '폴백(서비스 조회)'}] 100Hz RT 스트림 "
            f"(external_tcp_force={rt_ft_hz:.1f}Hz, actual_tcp_position={rt_tcp_hz:.1f}Hz)"
        )
        if rt_ft_hz <= 1.0:
            print(
                "    💡 참고: 실기 기본 dsr_controller2.yaml은 use_rt_topic_pub=false라 서비스 폴백으로 안전 동작합니다.\n"
                "       100Hz 고속 외력 스트림을 켜려면 config/real_hw/dsr_rt_override.yaml 가이드를 참고하세요."
            )
        print(f"  • [{'정상' if (est_ok and exec_ok) else '미기동'}] cobot2 코어 노드 (estimator={est_ok}, executor={exec_ok})")

        report["checks"]["step1_comm"] = {
            "dsr_ok": dsr_ok,
            "rg2_fork_action": rg2_fork_ok,
            "rg2_legacy_service": rg2_srv_ok,
            "rgb_wh": rgb_wh,
            "depth_ready": dm is not None,
            "rt_ft_hz": round(rt_ft_hz, 1),
            "cobot2_nodes_ready": bool(est_ok and exec_ok),
        }

        # ------------------------------------------------------------------
        # 단계 2: TF 트리 · Hand-Eye · RG2 7링크 Self-Filter 정합 점검
        # ------------------------------------------------------------------
        _banner(
            2,
            "TF 좌표계 체인 · Hand-Eye · RG2 7개 링크 URDF 메쉬 정합 점검",
            "인식 노드의 3D 역투영(base_link ← camera_color_optical_frame)과\n"
            "Exp 01 URDF STL 메쉬 Self-Filter에 쓰이는 RG2 7개 링크 TF가 모두 끊김 없이\n"
            "수신되는지 확인합니다.",
        )

        def _lookup_tf(target_frame: str) -> Optional[np.ndarray]:
            try:
                tfm = tf_buffer.lookup_transform("base_link", target_frame, rclpy.time.Time())
                tr = tfm.transform.translation
                qr = tfm.transform.rotation
                M = np.eye(4, dtype=np.float64)
                M[:3, :3] = Rotation.from_quat([qr.x, qr.y, qr.z, qr.w]).as_matrix()
                M[:3, 3] = [tr.x, tr.y, tr.z]
                return M
            except Exception:
                return None

        T_bc = _lookup_tf("camera_color_optical_frame")
        T_tool = _lookup_tf("tool0")
        rg2_found = [lnk for lnk in RG2_LINK_NAMES if _lookup_tf(lnk) is not None]
        if T_bc is not None:
            p_cam = T_bc[:3, 3] * 1000.0
            print(f"  • [정상] Hand-Eye TF (base_link ← camera_color_optical_frame): 위치=({p_cam[0]:.1f}, {p_cam[1]:.1f}, {p_cam[2]:.1f}) mm")
        else:
            print("  • [경고] base_link ← camera_color_optical_frame TF를 찾을 수 없습니다! (robot_state_publisher 확인)")
        print(f"  • [{'정상' if len(rg2_found) == 7 else '일부 누락'}] RG2 URDF Self-Filter 링크 TF: {len(rg2_found)}/7개 수신")
        report["checks"]["step2_tf"] = {
            "camera_tf_ok": T_bc is not None,
            "tool0_tf_ok": T_tool is not None,
            "rg2_links_found": len(rg2_found),
        }

        # ------------------------------------------------------------------
        # 단계 3: 두산 제어기 활성 TCP (GripperDA_v2, Z=222mm) 확인 및 등록
        # ------------------------------------------------------------------
        _banner(
            3,
            f"두산 M0609 활성 TCP ('{parsed.expected_tcp}', Z={parsed.tcp_z_mm:.1f} mm) 검증",
            "두산 제어기의 현재 TCP가 플랜지(Z=0 mm)로 되어 있으면, 로봇이 물체 위치로 갈 때\n"
            "그리퍼 길이(222 mm)만큼 작업대를 아래로 파고들어 충돌할 위험이 있습니다!\n"
            "현재 등록된 TCP와 실제 끝단 Z 좌표를 TF(rg2_base_link + 끝단)와 교차 검증합니다.",
        )
        cur_tcp_name = "(조회 불가)"
        cur_posx: Optional[List[float]] = None
        if dsr_ok:
            try:
                from dsr_msgs2.srv import ConfigCreateTcp, GetCurrentPosx, GetCurrentTcp, SetCurrentTcp, SetRobotMode

                def _call_srv(srv_t, rel_name: str, req):
                    cli = node.create_client(srv_t, f"{ns}/dsr_controller2/{rel_name}")
                    if not cli.wait_for_service(timeout_sec=1.5):
                        return None
                    f = cli.call_async(req)
                    t0 = time.monotonic()
                    while not f.done() and time.monotonic() - t0 < 3.0:
                        time.sleep(0.03)
                    return f.result() if f.done() else None

                r_tcp = _call_srv(GetCurrentTcp, "tcp/get_current_tcp", GetCurrentTcp.Request())
                if r_tcp is not None:
                    cur_tcp_name = str(r_tcp.info).strip() or "(비어 있음 — 플랜지 Z=0 주의!)"
                r_px = _call_srv(GetCurrentPosx, "aux_control/get_current_posx", GetCurrentPosx.Request(ref=0))
                if r_px is not None and r_px.task_pos_info:
                    cur_posx = [float(v) for v in r_px.task_pos_info[0].data[:6]]

                print(f"  • 현재 제어기 활성 TCP 이름: '{cur_tcp_name}'")
                if cur_posx is not None:
                    print(f"  • 현재 제어기 보고 TCP 좌표: X={cur_posx[0]:.1f}, Y={cur_posx[1]:.1f}, Z={cur_posx[2]:.1f} mm")
                if T_tool is not None and cur_posx is not None:
                    # Compare reported TCP distance from tool0 (~222 mm expected!)
                    dist_from_flange = float(np.linalg.norm(np.asarray(cur_posx[:3]) - T_tool[:3, 3] * 1000.0))
                    print(f"  • 플랜지(tool0) ~ 보고된 TCP 거리: {dist_from_flange:.1f} mm (기대값 ≈ {parsed.tcp_z_mm:.1f} mm)")
                    if abs(dist_from_flange - parsed.tcp_z_mm) > 25.0:
                        print(
                            f"    ⚠️ [중요 경고] 플랜지~TCP 거리가 {dist_from_flange:.1f} mm입니다! "
                            f"TCP({parsed.expected_tcp}, Z={parsed.tcp_z_mm:.1f}mm)가 적용되지 않았을 가능성이 높습니다."
                        )
                        if not parsed.check_only:
                            ans = _ask(f"지금 제어기에 '{parsed.expected_tcp}' (0, 0, {parsed.tcp_z_mm:.1f} mm)를 등록·활성화할까요? [y/N]:")
                            if ans == "y":
                                _call_srv(SetRobotMode, "system/set_robot_mode", SetRobotMode.Request(robot_mode=0))
                                _call_srv(
                                    ConfigCreateTcp,
                                    "tcp/config_create_tcp",
                                    ConfigCreateTcp.Request(name=parsed.expected_tcp, pos=[0.0, 0.0, float(parsed.tcp_z_mm), 0.0, 0.0, 0.0]),
                                )
                                rs = _call_srv(SetCurrentTcp, "tcp/set_current_tcp", SetCurrentTcp.Request(name=parsed.expected_tcp))
                                _call_srv(SetRobotMode, "system/set_robot_mode", SetRobotMode.Request(robot_mode=1))
                                time.sleep(0.3)
                                r_px2 = _call_srv(GetCurrentPosx, "aux_control/get_current_posx", GetCurrentPosx.Request(ref=0))
                                if r_px2 is not None and r_px2.task_pos_info:
                                    cur_posx = [float(v) for v in r_px2.task_pos_info[0].data[:6]]
                                print(f"    ✅ TCP 등록 응답: {None if rs is None else rs.success}, 갱신된 TCP 포즈={cur_posx}")
            except Exception as exc:
                print(f"  • [참고] dsr_msgs2 TCP 상세 조회 건너뜀: {exc}")
        report["checks"]["step3_tcp"] = {"active_tcp": cur_tcp_name, "tcp_pose_mm": cur_posx}

        # ------------------------------------------------------------------
        # 단계 4: 작업대 바닥 높이(floor_z_mm) 비접촉 깊이 측정 & 접촉 교차 캘리브레이션
        # ------------------------------------------------------------------
        _banner(
            4,
            f"작업대 바닥 높이 (floor_z_mm, 현재 설정={zone_cfg.floor_z_mm:.1f} mm) 캘리브레이션",
            "실기 로봇 베이스가 장착된 높이에 따라 작업대 상면 Z 좌표(floor_z_mm)가 달라집니다.\n"
            "  [4-A] 손목 D435i 깊이 영상에서 작업대 평면 Z 높이와 수평 기울기를 비접촉 측정합니다.\n"
            "  [4-B] (대화형 선택) 그리퍼 끝을 작업대 위 종이에 살짝 댔을 때의 TCP Z와 비교해\n"
            "        Hand-Eye Z 오차(카메라 외참수 오차)까지 한 번에 진단하고 런타임에 반영합니다.",
        )
        with lock:
            dm_now = None if state["depth_m"] is None else state["depth_m"].copy()
            intr_now = state["info"]
        T_bc_now = _lookup_tf("camera_color_optical_frame")
        plane_info = None
        if dm_now is not None and intr_now is not None and T_bc_now is not None:
            plane_info = measure_tabletop_depth_plane_mm(
                dm_now, intr_now, T_bc_now, expected_floor_m=zone_cfg.floor_z_mm * 0.001
            )
        if plane_info is not None:
            dz_cfg = plane_info["floor_z_depth_mm"] - zone_cfg.floor_z_mm
            print(
                f"  • [4-A 깊이 평면 실측] 작업대 Z = {plane_info['floor_z_depth_mm']:.1f} mm "
                f"(현재 zones.yaml 대비 {dz_cfg:+.1f} mm) | 평면 기울기={plane_info['plane_tilt_deg']:.2f}° "
                f"| 노이즈 RMS={plane_info['plane_rms_mm']:.1f} mm ({plane_info['sample_points']}점)"
            )
            if abs(dz_cfg) > 6.0:
                print(
                    f"    ⚠️ zones.yaml의 floor_z_mm({zone_cfg.floor_z_mm:.1f} mm)와 {dz_cfg:+.1f} mm 차이가 있습니다! "
                    f"실기 파지 전 {plane_info['floor_z_depth_mm']:.1f} mm로 갱신하는 것을 권장합니다."
                )
        else:
            print("  • [4-A 안내] 현재 카메라 시야에서 작업대 평면 점군이 충분하지 않습니다 (관찰자세 이동 후 재측정 권장).")

        if not parsed.check_only and dsr_ok:
            ans_touch = _ask(
                "HMI 수동 조그로 그리퍼 끝을 작업대(종이 위)에 살짝 댄 상태에서 TCP Z 교차 측정을 진행할까요? (현재 공중이면 n) [y/N]:"
            )
            if ans_touch == "y":
                from dsr_msgs2.srv import GetCurrentPosx

                cli_px = node.create_client(GetCurrentPosx, f"{ns}/dsr_controller2/aux_control/get_current_posx")
                f = cli_px.call_async(GetCurrentPosx.Request(ref=0))
                t0 = time.monotonic()
                while not f.done() and time.monotonic() - t0 < 2.0:
                    time.sleep(0.03)
                if f.done() and f.result() is not None and f.result().task_pos_info:
                    touch_z = float(f.result().task_pos_info[0].data[2])
                    print(f"  • [4-B 물리 접촉 실측] 작업대 TCP Z = {touch_z:.2f} mm")
                    if plane_info is not None:
                        he_err = plane_info["floor_z_depth_mm"] - touch_z
                        print(
                            f"  • [Hand-Eye Z 정합 오차] 카메라 깊이 바닥({plane_info['floor_z_depth_mm']:.1f}) - "
                            f"실제 TCP 바닥({touch_z:.1f}) = {he_err:+.2f} mm "
                            f"({'양호(<=8mm)' if abs(he_err) <= 8.0 else '브라켓/TCP Z 오프셋 점검 권장'})"
                        )
                    if _ask(f"실행 중인 인식 노드의 floor_z_m을 {touch_z:.1f} mm로 즉시 반영할까요? [y/N]:") == "y":
                        p_cli = node.create_client(SetParameters, "/cobot2_grasp_estimator/set_parameters")
                        if p_cli.wait_for_service(timeout_sec=1.5):
                            p = RosParam(
                                name="floor_z_m",
                                value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=touch_z * 0.001),
                            )
                            p_cli.call_async(SetParameters.Request(parameters=[p]))
                            time.sleep(0.2)
                            print(
                                f"    ✅ /cobot2_grasp_estimator floor_z_m={touch_z * 0.001:.4f} m 즉시 반영 완료! "
                                f"(영구 저장은 src/cobot2_control/config/zones.yaml의 floor_z_mm을 {touch_z:.1f}로 수정)"
                            )
        report["checks"]["step4_floor_calib"] = plane_info

        # ------------------------------------------------------------------
        # 단계 5: 안전 미세 조그 (TCP Z축 ±5° 회전 + 외력 가드) 스모크 검증
        # ------------------------------------------------------------------
        if not parsed.check_only and exec_ok:
            _banner(
                5,
                "안전 미세 수동 조그 (TCP 기준 손목 회전 ±5° 왕복 · 외력 가드 ON) 검증",
                "주변에 장애물이 없는 공중 상태에서 그리퍼(TCP) Z축으로 +5° 회전 후 다시 -5° 원복하여,\n"
                "짐벌 락 없는 3축 행렬 조그와 외력 안전 가드가 실기에서도 부드럽게 동작하는지 확인합니다.",
            )
            if _ask("그리퍼 주변 반경 15 cm가 비어 있습니까? TCP Z축 ±5° 미세 회전 테스트를 실행할까요? [y/N]:") == "y":
                for step_deg in (+5.0, -5.0):
                    g = ManualMove.Goal()
                    g.command_type = "jog"
                    g.frame_id = "tcp"
                    g.delta_xyz_m = [0.0, 0.0, 0.0]
                    g.delta_rpy_deg = [0.0, 0.0, step_deg]
                    g.force_guard = True
                    sf = man_act.send_goal_async(g)
                    while not sf.done():
                        time.sleep(0.03)
                    gh = sf.result()
                    if gh is not None and gh.accepted:
                        rf = gh.get_result_async()
                        while not rf.done():
                            time.sleep(0.05)
                        res = rf.result().result
                        print(f"    • TCP ΔRz={step_deg:+.1f}° -> success={res.success} | {res.message}")

        # ------------------------------------------------------------------
        # 단계 6: 진단 리포트 저장 및 실기 실행 요약 안내
        # ------------------------------------------------------------------
        bag_root = default_bag_root()
        bag_root.mkdir(parents=True, exist_ok=True)
        out_json = bag_root / f"real_hw_preflight_{time.strftime('%Y%m%d_%H%M%S')}.json"
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n" + "=" * 78)
        print(f" ✅ 점검 리포트 저장 완료: {out_json}")
        print(" 🚀 실기 HMI 구동 요약:")
        print("    1) 브링업 터미널: ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=<로봇IP> camera:=true")
        print("    2) 앱 노드 터미널: ros2 launch cobot2_control cobot2_real_app.launch.py record_bag:=true")
        print("    3) HMI 콘솔 터미널: ros2 run cobot2_hmi cobot2_hmi")
        print("=" * 78 + "\n")
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
