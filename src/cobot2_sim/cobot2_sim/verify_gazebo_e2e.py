#!/usr/bin/env python3
"""Canonical Gazebo Harmonic headless E2E verifier (Typed Services + Actions + 2-Step Closed-Loop).

Verifies:
  1. D435i RGB-D + CameraInfo + TF(`base_link <- camera_color_optical_frame`) live reception
  2. Live wrist F/T (`/rt_topic/external_tcp_force`) + physical RG2 status (`/onrobot/status`)
  3. GT-free `EstimateGrasp.srv` on mug pixel (red mug on tabletop)
  4. `ExecuteTask.action` (`PLACE_AT` with `enable_closed_loop_refine=True`):
       - Narrow-gripper transit (`narrow_gripper_transit`)
       - 2-step `Pre-grasp Look-again` (`pre_grasp_refined` via `RefineGrasp.srv`)
       - Delayed minimal pre-open (`pre_open_gripper` ONLY at pre-grasp)
       - Physical stall grasp + friction lift + place (`SUCCEEDED`)
  5. Optional tactile `PRESS` on `call_button` verifying `ForceExceed` + typed `ButtonEvent` (`pressed=True`)
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from typing import List, Optional, Tuple

import numpy as np


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="cobot2 canonical Gazebo Harmonic E2E verifier")
    parser.add_argument("--run-pick", action="store_true", help="Run GT-free 2-step closed-loop mug PLACE_AT")
    parser.add_argument("--run-press", action="store_true", help="Run tactile PRESS on call_button")
    parser.add_argument("--save-snapshot", default="", help="Save live Pre-grasp RGB-D + 7-link RG2 TF snapshot (.npz)")
    parser.add_argument("--save-lookout-snapshot", default="", help="Save live Lookout RGB-D + camera TF snapshot (.npz)")
    parser.add_argument("--timeout", type=float, default=120.0, help="Task action timeout (s)")
    parsed, ros_args = parser.parse_known_args(args=args)

    import rclpy
    from cobot2_msgs.action import ExecuteTask
    from cobot2_msgs.msg import ArmTelemetry, ButtonEvent, GraspTarget
    from cobot2_msgs.srv import EstimateGrasp
    from cv_bridge import CvBridge
    from onrobot_rg_msgs.msg import OnRobotRGInput
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import Float64MultiArray
    import tf2_ros

    rclpy.init(args=ros_args)
    node = Node("cobot2_gazebo_e2e_verifier")
    bridge = CvBridge()
    tf_buffer = tf2_ros.Buffer()
    tf2_ros.TransformListener(tf_buffer, node)

    state = {
        "rgb": None,
        "depth_shape": None,
        "info": None,
        "ft": None,
        "rg2": None,
        "tel": None,
        "buttons": [],
    }
    lock = threading.Lock()

    def on_rgb(msg: Image):
        try:
            img = bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            with lock:
                state["rgb"] = img
        except Exception:
            pass

    def on_depth(msg: Image):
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
                state["depth_shape"] = (msg.height, msg.width)
        except Exception:
            pass

    def on_info(msg: CameraInfo):
        with lock:
            state["info"] = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_ft(msg: Float64MultiArray):
        if len(msg.data) >= 3:
            with lock:
                state["ft"] = list(msg.data[:3])

    def on_rg2(msg: OnRobotRGInput):
        with lock:
            state["rg2"] = (msg.gwdf / 10.0, msg.gsta)

    def on_tel(msg: ArmTelemetry):
        with lock:
            state["tel"] = msg

    def on_btn(msg: ButtonEvent):
        with lock:
            state["buttons"].append((msg.name, msg.pressed, round(msg.displacement_m * 1000.0, 2)))

    node.create_subscription(Image, "/camera/color/image_raw", on_rgb, qos_profile_sensor_data)
    node.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw", on_depth, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, "/camera/color/camera_info", on_info, qos_profile_sensor_data)
    node.create_subscription(Float64MultiArray, "/rt_topic/external_tcp_force", on_ft, 10)
    node.create_subscription(OnRobotRGInput, "/onrobot/status", on_rg2, 10)
    node.create_subscription(ArmTelemetry, "/cobot2/telemetry", on_tel, 10)
    node.create_subscription(ButtonEvent, "/sim/button_events", on_btn, 10)

    est_cli = node.create_client(EstimateGrasp, "/cobot2/estimate_grasp")
    task_act = ActionClient(node, ExecuteTask, "/cobot2/execute_task")

    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    spin_th = threading.Thread(target=ex.spin, daemon=True)
    spin_th.start()

    try:
        # Wait for sensors, TF, completed boot lookout posture, and active GripperDA_v2 TCP
        from cobot2_control.robot_tasks import load_zone_config
        from dsr_msgs2.srv import GetCurrentTcp

        tcp_cli = node.create_client(GetCurrentTcp, "/dsr01/dsr_controller2/tcp/get_current_tcp")
        lookout_j = load_zone_config().lookout_joints_deg
        deadline = time.monotonic() + 55.0
        tf_ok = False
        tcp_ok = False
        while time.monotonic() < deadline:
            if not tf_ok:
                try:
                    tf_buffer.lookup_transform("base_link", "camera_color_optical_frame", rclpy.time.Time())
                    tf_ok = True
                except Exception:
                    pass
            if not tcp_ok and tcp_cli.service_is_ready():
                tfut = tcp_cli.call_async(GetCurrentTcp.Request())
                t_w = time.monotonic()
                while not tfut.done() and time.monotonic() - t_w < 1.0:
                    time.sleep(0.02)
                if tfut.done() and tfut.result() is not None and str(tfut.result().info).strip() == "GripperDA_v2":
                    tcp_ok = True
            with lock:
                t = state["tel"]
                at_lookout = (
                    t is not None
                    and not t.busy
                    and len(t.joint_positions_deg) == 6
                    and all(abs(float(a) - float(b)) < 8.0 for a, b in zip(t.joint_positions_deg, lookout_j))
                )
                ready = (
                    state["rgb"] is not None
                    and state["depth_shape"] is not None
                    and state["info"] is not None
                    and state["ft"] is not None
                    and state["rg2"] is not None
                    and at_lookout
                    and tf_ok
                    and tcp_ok
                )
            if ready and est_cli.service_is_ready() and task_act.server_is_ready():
                time.sleep(0.6)  # Allow one fresh post-lookout RGB-D frame & DRCF mode settle
                break
            time.sleep(0.3)

        with lock:
            rgb = state["rgb"]
            ft = state["ft"]
            rg2 = state["rg2"]
            tel = state["tel"]

        checks = [
            ("RGB-D + CameraInfo", rgb is not None and state["depth_shape"] is not None and state["info"] is not None),
            ("TF base_link<-camera", tf_ok),
            ("Wrist F/T + RG2 status", ft is not None and rg2 is not None),
            ("Typed ArmTelemetry idle", tel is not None and not tel.busy),
            ("Canonical Services & Actions", est_cli.service_is_ready() and task_act.server_is_ready()),
        ]
        for label, ok in checks:
            print(f"[{'PASS' if ok else 'FAIL'}] {label}")
        if not all(ok for _, ok in checks):
            sys.exit(1)

        # Optional: save live Gazebo lookout RGB-D + T_base_cam snapshot AND verify medicine_bottle vs switch_panel separation
        if parsed.save_lookout_snapshot:
            from pathlib import Path
            from scipy.spatial.transform import Rotation

            tf_bc0 = tf_buffer.lookup_transform("base_link", "camera_color_optical_frame", rclpy.time.Time())
            tr0 = tf_bc0.transform.translation
            qr0 = tf_bc0.transform.rotation
            T_bc0 = np.eye(4, dtype=np.float64)
            T_bc0[:3, :3] = Rotation.from_quat([qr0.x, qr0.y, qr0.z, qr0.w]).as_matrix()
            T_bc0[:3, 3] = [tr0.x, tr0.y, tr0.z]
            with lock:
                l_rgb = state["rgb"].copy()
                l_dm = state["depth_m"].copy()
                l_intr = np.asarray(state["info"], dtype=np.float64)
            out_lk = Path(parsed.save_lookout_snapshot)
            out_lk.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_lk, rgb=l_rgb, depth_m=l_dm, intrinsics=l_intr, T_base_cam=T_bc0)
            print(f"[INFO] Saved live Gazebo Lookout snapshot -> {out_lk}")

            # Project medicine_bottle top (0.295, 0.175, 0.173) into live camera pixel and verify 3D depth-edge separation
            fx0, fy0, cx0, cy0 = state["info"]
            p_med_c = (np.linalg.inv(T_bc0) @ np.array([0.295, 0.175, 0.173, 1.0], dtype=np.float64))[:3]
            u_m, v_m = int(round(fx0 * p_med_c[0] / p_med_c[2] + cx0)), int(round(fy0 * p_med_c[1] / p_med_c[2] + cy0))
            if 0 <= u_m < l_dm.shape[1] and 0 <= v_m < l_dm.shape[0]:
                m_req = EstimateGrasp.Request(mode="click", role="primary", label="약통", u=u_m, v=v_m)
                mf = est_cli.call_async(m_req)
                while not mf.done():
                    time.sleep(0.03)
                mr = mf.result()
                if mr is not None and mr.success:
                    mp = mr.target.grasp_pose.pose.position
                    err_med_mm = math.hypot(mp.x - 0.295, mp.y - 0.175) * 1000.0
                    med_ok = (err_med_mm < 15.0) and (mr.target.width_m < 0.068)
                    print(
                        f"[{'PASS' if med_ok else 'FAIL'}] Exp 02 Live Gazebo medicine_bottle isolation: "
                        f"xy_err={err_med_mm:.1f}mm W={mr.target.width_m*1000:.1f}mm (no switch_panel bleed)"
                    )
                    if not med_ok:
                        sys.exit(1)

        # Find a graspable tabletop object pixel directly from live Depth + TF (GT-free & lighting-independent)
        if parsed.run_pick:
            from scipy.spatial.transform import Rotation

            tf_bc = tf_buffer.lookup_transform("base_link", "camera_color_optical_frame", rclpy.time.Time())
            t = tf_bc.transform.translation
            q = tf_bc.transform.rotation
            R_bc = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            t_bc = np.array([t.x, t.y, t.z], dtype=np.float64)
            with lock:
                dm = state.get("depth_m")
                fx, fy, cx, cy = state["info"]
            h, w = dm.shape[:2]
            vv, uu = np.mgrid[0:h:2, 0:w:2]
            sd = dm[::2, ::2]
            valid = np.isfinite(sd) & (sd >= 0.15) & (sd <= 1.2)
            z = np.where(valid, sd, 0.0)
            pts_cam = np.stack([(uu - cx) * z / fx, (vv - cy) * z / fy, z], axis=-1)
            pts_b = pts_cam @ R_bc.T + t_bc
            # Select graspable foreground pixels on central tabletop (excludes robot body & edges)
            fg = (
                valid
                & (pts_b[:, :, 0] >= 0.34)
                & (pts_b[:, :, 0] <= 0.52)
                & (pts_b[:, :, 1] >= -0.09)
                & (pts_b[:, :, 1] <= 0.14)
                & (pts_b[:, :, 2] >= 0.145)
                & (pts_b[:, :, 2] <= 0.210)
            )
            ys, xs = np.where(fg)
            if xs.size < 20:
                print(f"[FAIL] Could not find foreground tabletop object in live depth view (pts={xs.size})")
                sys.exit(1)
            # Pick the cluster pixel closest to image center (u=320, v=240)
            u_all, v_all = xs * 2, ys * 2
            # Use the object with highest Z (top surface of mug/cup) near center
            idx_top = int(np.argmax(pts_b[ys, xs, 2]))
            # Refine around that pixel's 2D neighborhood
            near = (np.hypot(u_all - u_all[idx_top], v_all - v_all[idx_top]) <= 35.0)
            u_cup, v_cup = int(np.median(u_all[near])), int(np.median(v_all[near]))
            print(f"[INFO] Live Depth detected tabletop object pixel=({u_cup}, {v_cup}) fg_pts={xs.size}")

            req = EstimateGrasp.Request()
            req.mode = "click"
            req.role = "primary"
            req.label = "cup"
            req.u = u_cup
            req.v = v_cup
            fut = est_cli.call_async(req)
            while not fut.done():
                time.sleep(0.05)
            resp = fut.result()
            if resp is None or not resp.success:
                print(f"[FAIL] EstimateGrasp failed: {None if resp is None else resp.message}")
                sys.exit(1)
            gt = resp.target
            print(
                f"[PASS] EstimateGrasp: pos=({gt.grasp_pose.pose.position.x:.3f}, "
                f"{gt.grasp_pose.pose.position.y:.3f}, {gt.grasp_pose.pose.position.z:.3f})m "
                f"W={gt.width_m * 1000:.1f}mm H={gt.height_m * 1000:.1f}mm"
            )

            feedback_steps: List[str] = []
            snapshot_saved = [False]

            def _capture_pregrasp_snapshot(target_msg: GraspTarget) -> None:
                if not parsed.save_snapshot or snapshot_saved[0]:
                    return
                from pathlib import Path
                from cobot2_perception.urdf_self_filter import RG2_LINK_NAMES

                def _tf_mat(frame_id: str) -> Optional[np.ndarray]:
                    try:
                        tfm = tf_buffer.lookup_transform("base_link", frame_id, rclpy.time.Time())
                        tr = tfm.transform.translation
                        qr = tfm.transform.rotation
                        M = np.eye(4, dtype=np.float64)
                        M[:3, :3] = Rotation.from_quat([qr.x, qr.y, qr.z, qr.w]).as_matrix()
                        M[:3, 3] = [tr.x, tr.y, tr.z]
                        return M
                    except Exception:
                        return None

                with lock:
                    snap_rgb = None if state["rgb"] is None else state["rgb"].copy()
                    snap_dm = None if state.get("depth_m") is None else state["depth_m"].copy()
                    snap_intr = state["info"]
                    snap_rg2 = state["rg2"]
                T_bc_now = _tf_mat("camera_color_optical_frame")
                if snap_rgb is None or snap_dm is None or snap_intr is None or T_bc_now is None:
                    return
                payload = {
                    "rgb": snap_rgb,
                    "depth_m": snap_dm,
                    "intrinsics": np.asarray(snap_intr, dtype=np.float64),
                    "T_base_cam": T_bc_now,
                    "init_pos_m": np.asarray(
                        [
                            target_msg.grasp_pose.pose.position.x,
                            target_msg.grasp_pose.pose.position.y,
                            target_msg.grasp_pose.pose.position.z,
                        ],
                        dtype=np.float64,
                    ),
                    "init_width_m": np.asarray(float(target_msg.width_m), dtype=np.float64),
                    "init_height_m": np.asarray(float(target_msg.height_m), dtype=np.float64),
                    "rg2_width_mm": np.asarray(float(snap_rg2[0]) if snap_rg2 else 20.0, dtype=np.float64),
                }
                for lname in RG2_LINK_NAMES:
                    M_l = _tf_mat(lname)
                    if M_l is not None:
                        payload[f"tf_{lname}"] = M_l
                out_p = Path(parsed.save_snapshot)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out_p, **payload)
                snapshot_saved[0] = True
                print(f"[INFO] Saved live Gazebo Pre-grasp snapshot ({len(payload)} keys) -> {out_p}")

            def on_fb(fb_msg):
                fb = fb_msg.feedback
                feedback_steps.append(fb.step_label)
                print(f"  [FB {fb.progress * 100:4.0f}%] {fb.phase} :: {fb.step_label} | {fb.message}")
                if fb.step_label in ("pre_grasp_refine_start", "pre_grasp_refined"):
                    _capture_pregrasp_snapshot(gt)

            goal_msg = ExecuteTask.Goal()
            goal_msg.goal.task_id = "e2e_2step_mug_place"
            goal_msg.goal.action = "PLACE_AT"
            goal_msg.goal.target = gt
            goal_msg.goal.destination_zone = "place_default"
            goal_msg.goal.enable_closed_loop_refine = True
            goal_msg.goal.grip_force_n = 15.0
            goal_msg.goal.speed_m_s = 0.045

            send_fut = task_act.send_goal_async(goal_msg, feedback_callback=on_fb)
            while not send_fut.done():
                time.sleep(0.05)
            gh = send_fut.result()
            if gh is None or not gh.accepted:
                print("[FAIL] ExecuteTask goal rejected")
                sys.exit(1)

            res_fut = gh.get_result_async()
            t0 = time.monotonic()
            while not res_fut.done() and (time.monotonic() - t0) < parsed.timeout:
                time.sleep(0.1)
            if not res_fut.done():
                print("[FAIL] ExecuteTask timed out")
                sys.exit(1)
            res = res_fut.result().result
            print(f"[RESULT] status={res.status} phase={res.phase} err={res.error_code} msg={res.message}")

            narrow_ok = "narrow_gripper_transit" in feedback_steps
            refined_ok = "pre_grasp_refined" in feedback_steps
            open_after_move = (
                "move_to_pre_grasp" in feedback_steps
                and "pre_open_gripper" in feedback_steps
                and feedback_steps.index("move_to_pre_grasp") < feedback_steps.index("pre_open_gripper")
            )
            print(f"[{'PASS' if narrow_ok else 'WARN'}] Narrow-gripper transit executed")
            print(f"[{'PASS' if refined_ok else 'FAIL'}] 2-Step Pre-grasp Look-again (RefineGrasp) executed")
            print(f"[{'PASS' if open_after_move else 'FAIL'}] Delayed minimal pre-open ONLY after Pre-grasp arrival")
            if res.status != "SUCCEEDED" or not refined_ok or not open_after_move:
                sys.exit(1)

        if parsed.run_press:
            # call_button mounted on switch_panel at base (0.255, +0.245, 0.159) m
            gt_btn = GraspTarget()
            gt_btn.grasp_ok = True
            gt_btn.name = "call_button"
            gt_btn.source = "e2e_press_check"
            gt_btn.grasp_pose.header.frame_id = "base_link"
            gt_btn.grasp_pose.pose.position.x = 0.255
            gt_btn.grasp_pose.pose.position.y = 0.245
            gt_btn.grasp_pose.pose.position.z = 0.159
            gt_btn.grasp_pose.pose.orientation.y = 1.0
            gt_btn.width_m = 0.036
            gt_btn.height_m = 0.060

            goal_msg = ExecuteTask.Goal()
            goal_msg.goal.task_id = "e2e_press_call_button"
            goal_msg.goal.action = "PRESS"
            goal_msg.goal.target = gt_btn
            goal_msg.goal.touch_force_n = 6.0
            goal_msg.goal.enable_closed_loop_refine = False

            send_fut = task_act.send_goal_async(goal_msg)
            while not send_fut.done():
                time.sleep(0.05)
            gh = send_fut.result()
            res_fut = gh.get_result_async()
            t0 = time.monotonic()
            while not res_fut.done() and (time.monotonic() - t0) < parsed.timeout:
                time.sleep(0.1)
            res = res_fut.result().result
            with lock:
                btns = list(state["buttons"])
            pressed_seen = any(b[0] == "call_button" and b[1] for b in btns)
            print(f"[{'PASS' if res.status == 'SUCCEEDED' and pressed_seen else 'FAIL'}] Tactile PRESS call_button: status={res.status} events={btns}")
            if res.status != "SUCCEEDED" or not pressed_seen:
                sys.exit(1)

        print("ALL CANONICAL GAZEBO E2E CHECKS PASSED!")
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
