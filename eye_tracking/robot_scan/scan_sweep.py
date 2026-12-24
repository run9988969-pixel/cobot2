#!/usr/bin/env python3
"""Small-radius wrist sweep for 3D scanning with the wrist RealSense.

Run this ONLY on the PC that has command authority over the robot, with a
person holding the emergency stop. Recording is separate (scan_record.py,
which only listens). This program publishes /scan_log/marker events, so the
recording shows when each move started and ended.

Motion: the TCP orientation is tilted and turned around a PIVOT point that
lies PIVOT_BACK mm behind the active TCP along the tool axis (roughly halfway
between the gripper tip and the flange). The pivot stays still, so both the
gripper tip and the camera swing on small circles. No TCP is created or
changed on the controller: the pivot is computed here and every target is
sent as a normal move_line of the active TCP.

Order (each returns to the start orientation before the next axis):
    tilt about tool X  +TILT, -TILT, 0
    tilt about tool Y  +TILT, -TILT, 0
    diagonals          4 directions at TILT, back to 0 between them
    turn about tool Z  +SPIN, -SPIN, 0

    python3 robot_scan/scan_sweep.py --check            # compute + check only, no motion
    python3 robot_scan/scan_sweep.py                    # record + move to the end + print the result
    python3 robot_scan/scan_sweep.py --tilt 15 --spin 45 --pivot-back 105 --step

The start pose is wherever the robot is now: gripper pointing straight down,
tip at least 15 cm above the highest object, gripper closed.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from rclpy.qos import qos_profile_sensor_data
from rosidl_runtime_py.convert import message_to_ordereddict
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parent))
import photo  # noqa: E402
from dsr_msgs2.srv import (CheckMotion, GetCurrentPosj, GetCurrentPosx, GetCurrentSolutionSpace,
                           GetCurrentTcp, GetRobotMode, GetRobotState, GetToolForce, Ikin, MoveLine,
                           MoveStop)

PREFIX = "/dsr01/dsr_controller2/"
HERE = Path(__file__).resolve().parent
SCANS = HERE.parent / "scans"
TCP_NAME = "GripperDA_v2"            # same as the team's pick_lift.py
TCP_LENGTH = 210.0                   # flange -> TCP along tool Z (mm), estimated; set from the pendant
CALIBRATION = Path.home() / "cobot2_ws/src/cobot2/robot_control/resource/T_gripper2camera.npy"
AREA_X, AREA_Y = (200, 650), (-350, 350)   # same work area as pick_lift.py (TCP position, mm)
JOINT_LIMIT = [360, 360, 150, 360, 360, 360]  # M0609 URDF limits (deg)
JOINT_MARGIN = 15                    # stay this far from limits (deg)
J5_MIN = 10                          # |J5| below this is the wrist singularity (deg)
MAX_JOINT_CHANGE = 90                # any joint moving more than this from start = suspicious IK (deg)
MAX_PUSH = 15                        # tool force change that stops the sweep (N)
LOOP_HZ = 10                         # status checks per second while moving (sequential, one at a time)


class Stop(Exception):
    pass


def pose_matrix(pose):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("ZYZ", pose[3:6], degrees=True).as_matrix()
    m[:3, 3] = pose[:3]
    return m


def matrix_pose(m):
    return list(m[:3, 3]) + list(Rotation.from_matrix(m[:3, :3]).as_euler("ZYZ", degrees=True))


def pose_gap(a, b):
    ra, rb = pose_matrix(a)[:3, :3], pose_matrix(b)[:3, :3]
    ang = math.degrees(np.linalg.norm(Rotation.from_matrix(ra.T @ rb).as_rotvec()))
    return math.dist(a[:3], b[:3]), ang


class Robot:
    def __init__(self):
        self.node = rclpy.create_node("scan_sweep")
        self.marker = self.node.create_publisher(String, "/scan_log/marker", 50)
        names = {GetCurrentPosx: "aux_control/get_current_posx", GetCurrentPosj: "aux_control/get_current_posj",
                 GetToolForce: "aux_control/get_tool_force", GetCurrentTcp: "tcp/get_current_tcp",
                 GetRobotMode: "system/get_robot_mode", GetRobotState: "system/get_robot_state",
                 GetCurrentSolutionSpace: "aux_control/get_current_solution_space",
                 Ikin: "motion/ikin", CheckMotion: "motion/check_motion",
                 MoveLine: "motion/move_line", MoveStop: "motion/move_stop"}
        self.services = {t: self.node.create_client(t, PREFIX + n) for t, n in names.items()}
        self.moving = False
        self.events = None          # file for marker events (set in main)
        self.photos = []            # photo_done markers from scan_record.py
        self.node.create_subscription(String, "/scan_log/marker", self.on_marker, 50)

    def call(self, kind, timeout=3.0, **values):
        client = self.services[kind]
        if not client.wait_for_service(timeout_sec=timeout):
            raise Stop(f"robot service missing: {client.srv_name}")
        req = kind.Request()
        for k, v in values.items():
            setattr(req, k, v)
        fut = client.call_async(req)
        end = time.time() + timeout
        while not fut.done():
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if time.time() > end:
                raise Stop(f"robot did not answer: {client.srv_name}")
        res = fut.result()
        if res is None or not res.success:
            raise Stop(f"robot refused: {client.srv_name}")
        return res

    def on_marker(self, msg):
        try:
            e = json.loads(msg.data)
        except ValueError:
            return
        if e.get("source") == "scan_record" and e.get("event") == "photo_done":
            self.photos.append(e)

    def mark(self, **event):
        event.update(source="scan_sweep", t_ns=time.time_ns())
        line = json.dumps(event, default=float)
        self.marker.publish(String(data=line))
        rclpy.spin_once(self.node, timeout_sec=0)
        if self.events:
            self.events.write(line + "\n")
            self.events.flush()

    def posx(self):
        return list(self.call(GetCurrentPosx, ref=0).task_pos_info[0].data[:6])

    def posj(self):
        return list(self.call(GetCurrentPosj).pos)

    def force(self):
        return np.array(self.call(GetToolForce, ref=0).tool_force[:3])

    def ikin(self, pose, sol):
        return list(self.call(Ikin, pos=[float(v) for v in pose], sol_space=int(sol), ref=0).conv_posj)

    def check_ready(self):
        others = {"robot_control_node", "pick_and_place", "pick_lift"} & set(self.node.get_node_names())
        if others:
            raise Stop(f"another robot program is running: {', '.join(others)}")
        tcp = self.call(GetCurrentTcp).info
        if tcp != TCP_NAME:
            raise Stop(f"active TCP is '{tcp}', expected '{TCP_NAME}'")
        if self.call(GetRobotMode).robot_mode != 1:
            raise Stop("robot is not in autonomous mode")
        state = self.call(GetRobotState).robot_state
        if state != 1:
            raise Stop(f"robot is not standby (state {state})")

    def snapshot(self, folder, after_ns, extra, timeout=5.0):
        """Fallback photo when no recorder runs (--no-record). Normally scan_record.py takes the photos."""
        got, infos, subs = {}, {}, []
        for name, (img_t, info_t) in photo.STREAMS.items():
            subs.append(self.node.create_subscription(
                Image, img_t, lambda m, n=name: got.setdefault(n, m) if photo.stamp_ns(m) >= after_ns else None,
                qos_profile_sensor_data))
            subs.append(self.node.create_subscription(
                CameraInfo, info_t, lambda m, n=name: infos.setdefault(n, m), qos_profile_sensor_data))
        end = time.time() + timeout
        while (len(got) < len(photo.STREAMS) or len(infos) < len(photo.STREAMS)) and time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        for sub in subs:
            self.node.destroy_subscription(sub)
        return photo.save_set(folder, got, infos, extra)

    def wait_photo(self, k, timeout=6.0):
        """Wait for scan_record.py's photo_done marker for sweep step k."""
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            for e in list(self.photos):
                if e.get("sweep_k") == k:
                    return e
        return None

    def move(self, target, lin, ang):
        """move_line to target and watch state, force and arrival (one call at a time)."""
        base_force = self.force()
        start = self.posx()
        far, turn = pose_gap(start, target)
        limit = time.time() + max(far / lin, turn / ang) * 2 + 15
        self.moving = True
        self.call(MoveLine, pos=[float(v) for v in target], vel=[float(lin), float(ang)],
                  acc=[float(lin), float(ang)], time=0.0, radius=0.0, ref=0, mode=0,
                  blend_type=0, sync_type=1)
        begin = quiet = time.time()
        last = start
        while True:
            time.sleep(1.0 / LOOP_HZ)
            state = self.call(GetRobotState).robot_state
            if state not in (1, 2):
                raise Stop(f"robot stopped (state {state}); check the pendant")
            change = float(np.linalg.norm(self.force() - base_force))
            if change > MAX_PUSH:
                raise Stop(f"force changed by {change:.0f} N: something was touched")
            here = self.posx()
            busy = self.call(CheckMotion).status != 0
            if busy or max(pose_gap(here, last)) > 0.2:
                quiet, last = time.time(), here
            elif time.time() - quiet > 0.7 and time.time() - begin > 1.2:
                left, twist = pose_gap(here, target)
                if left < 2 and twist < 1:
                    self.moving = False
                    return
                raise Stop(f"stopped {left:.0f} mm / {twist:.1f} deg short of the target")
            if time.time() > limit:
                raise Stop("move took too long")

    def stop(self):
        self.call(MoveStop, stop_mode=2)
        self.moving = False


def sweep_rotations(tilt, spin):
    """Rotations (tool frame) in visiting order, with labels."""
    out = []
    for axis in ("x", "y"):
        out += [(f"tilt {axis} {s:+g}", Rotation.from_euler(axis, s, degrees=True)) for s in (tilt, -tilt)]
        out.append(("back to start", Rotation.identity()))
    d = tilt / math.sqrt(2)
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        out.append((f"diagonal {sx * d:+.1f}/{sy * d:+.1f}", Rotation.from_euler("xy", [sx * d, sy * d], degrees=True)))
        out.append(("back to start", Rotation.identity()))
    out += [(f"turn z {s:+g}", Rotation.from_euler("z", s, degrees=True)) for s in (spin, -spin)]
    out.append(("back to start", Rotation.identity()))
    return out


def plan(robot, args):
    now = robot.posx()
    T0 = pose_matrix(now)
    if T0[2, 2] > -math.cos(math.radians(10)):
        raise Stop("gripper is not pointing straight down (within 10 deg); move to a ready pose first")
    j0 = robot.posj()
    sol = robot.call(GetCurrentSolutionSpace).sol_space
    pivot_local = np.array([0, 0, -args.pivot_back, 1.0])
    pivot = T0 @ pivot_local
    flange_local = np.array([0, 0, -args.tcp_length, 1.0])
    cam = np.load(CALIBRATION, allow_pickle=False) if CALIBRATION.is_file() else None
    cam_local = cam[:, 3] if cam is not None else None

    def points(T):
        p = {"tip": T[:3, 3], "flange": (T @ flange_local)[:3]}
        if cam_local is not None:
            p["camera"] = (T @ cam_local)[:3]
        return p

    start_pts = points(T0)
    rows, problems = [], []
    for label, rot in sweep_rotations(args.tilt, args.spin):
        R = T0[:3, :3] @ rot.as_matrix()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = pivot[:3] - R @ pivot_local[:3]
        pose = matrix_pose(T)
        pts = points(T)
        bad = []
        if not (AREA_X[0] < pose[0] < AREA_X[1] and AREA_Y[0] < pose[1] < AREA_Y[1]):
            bad.append("TCP outside work area")
        for name, p in pts.items():
            if p[2] < start_pts[name][2] - args.max_drop:
                bad.append(f"{name} drops {start_pts[name][2] - p[2]:.0f} mm")
        try:
            j = robot.ikin(pose, sol)
        except Stop as e:
            j, bad = None, bad + [f"no IK solution ({e})"]
        if j is not None:
            for i, (q, q0) in enumerate(zip(j, j0)):
                if abs(q) > JOINT_LIMIT[i] - JOINT_MARGIN:
                    bad.append(f"J{i + 1} {q:.0f} near limit")
                if abs(q - q0) > MAX_JOINT_CHANGE:
                    bad.append(f"J{i + 1} changes {q - q0:+.0f} deg")
            if abs(j[4]) < J5_MIN:
                bad.append(f"J5 {j[4]:.1f} near wrist singularity")
        move = {k: float(np.linalg.norm(pts[k] - start_pts[k])) for k in pts}
        rows.append(dict(label=label, pose=pose, joints=j, swing=move, problems=bad))
        problems += [f"{label}: {b}" for b in bad]
    return dict(start=now, start_joints=j0, sol_space=sol, pivot=list(pivot[:3]), rows=rows, problems=problems)


def show(p, args):
    print(f"start TCP {np.round(p['start'], 1).tolist()}  pivot {np.round(p['pivot'], 1).tolist()} "
          f"({args.pivot_back:g} mm behind TCP)")
    print(f"{'step':24s} {'tip mm':>7s} {'camera mm':>9s} {'flange mm':>9s}  joints (deg)")
    for r in p["rows"]:
        s = r["swing"]
        j = " ".join(f"{q:6.1f}" for q in r["joints"]) if r["joints"] else "-"
        flag = "  <- " + "; ".join(r["problems"]) if r["problems"] else ""
        print(f"{r['label']:24s} {s['tip']:7.0f} {s.get('camera', float('nan')):9.0f} {s['flange']:9.0f}  {j}{flag}")


class Tee:
    """Print to the terminal and to the session log at the same time."""
    def __init__(self, path):
        self.term, self.file = sys.stdout, open(path, "a", encoding="utf-8")

    def write(self, text):
        self.term.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.term.flush()


def ask(prompt):
    """Enter = go, q (or n) = stop. Keys typed ahead of time are thrown away first."""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:  # noqa: BLE001 - not a terminal
        pass
    if input(f"{prompt} [Enter = go, q = stop]: ").strip().lower() in ("q", "n", "no", "quit", "stop"):
        raise Stop("cancelled")


def start_recorder(session, args):
    log = open(session / "recorder_console.log", "w")
    cmd = [sys.executable, str(HERE / "scan_record.py"), "--session-dir", str(session), "--name", "sweep",
           "--note", f"scan_sweep tilt {args.tilt:g} spin {args.spin:g} pivot_back {args.pivot_back:g} "
                     f"TCP {TCP_NAME}. {args.note}".strip(),
           "--photo-delay", str(args.snap_delay), "--no-auto-photo"] + (["--no-photos"] if args.no_snap else [])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
    end = time.time() + 40
    while time.time() < end:
        if proc.poll() is not None:
            raise Stop("recorder exited; see recorder_console.log")
        if "RECORDING" in (session / "recorder_console.log").read_text(errors="ignore"):
            print("recorder running")
            return proc
        time.sleep(0.3)
    stop_recorder(proc)
    raise Stop("recorder did not start in 40 s; see recorder_console.log")


def stop_recorder(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        time.sleep(1.0)  # keep the last frames after the robot stops
        proc.stdin.write("q\n")
        proc.stdin.flush()
        proc.wait(timeout=60)
        print("recorder stopped")
    except Exception:  # noqa: BLE001
        proc.terminate()
        print("recorder terminated")


def summary(session, p):
    """Short result printed at the end: motion accuracy and what the recording holds."""
    print("\n===== result =====")
    ev = [json.loads(l) for l in (session / "sweep_events.jsonl").read_text().splitlines() if l.strip()]
    arrived = [e for e in ev if e.get("event") == "arrived"]
    if arrived:
        errs = [pose_gap(e["posx"], p["rows"][e["k"]]["pose"]) for e in arrived]
        print(f"poses reached {len(arrived)}/{len(p['rows'])}, max error {max(x[0] for x in errs):.2f} mm "
              f"/ {max(x[1] for x in errs):.2f} deg")
        starts = {e["k"]: e["t_ns"] for e in ev if e.get("event") == "move_start"}
        if starts:
            print(f"sweep time {(arrived[-1]['t_ns'] - min(starts.values())) / 1e9:.0f} s")
    meta = session / "meta.json"
    if not meta.exists():
        print("no recording in this folder")
        return
    m = json.loads(meta.read_text())
    print(f"recording {m.get('seconds', '?')} s")
    for line in m.get("bag_info", "").splitlines():
        if "Bag size" in line or any(k in line for k in ("color/image_raw/compressed |", "depth/image_rect_raw/compressedDepth",
                                                         "aligned_depth_to_color/image_raw/compressedDepth", "/dsr01/joint_states |",
                                                         "/scan_log/marker", "/tf |")):
            print("  " + " ".join(line.replace("Topic:", "").split())[:110])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compute and check only, never move")
    ap.add_argument("--tilt", type=float, default=15.0, help="tilt angle (deg), keep <= 20 at first")
    ap.add_argument("--spin", type=float, default=45.0, help="turn about tool Z (deg)")
    ap.add_argument("--pivot-back", type=float, default=105.0, help="pivot distance behind the TCP (mm)")
    ap.add_argument("--tcp-length", type=float, default=TCP_LENGTH, help="flange to TCP along tool Z (mm)")
    ap.add_argument("--max-drop", type=float, default=30.0, help="max mm any point may go below its start height")
    ap.add_argument("--lin", type=float, default=20.0, help="linear speed (mm/s)")
    ap.add_argument("--ang", type=float, default=10.0, help="rotation speed (deg/s)")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds to stay still at each step")
    ap.add_argument("--step", action="store_true", help="press Enter before every step")
    ap.add_argument("--confirm", action="store_true", help="press Enter once before moving")
    ap.add_argument("--countdown", type=float, default=3.0, help="seconds before moving (Ctrl+C to cancel)")
    ap.add_argument("--no-record", action="store_true", help="do not start scan_record.py automatically")
    ap.add_argument("--note", default="", help="extra note for the recording (objects on the table ...)")
    ap.add_argument("--no-snap", action="store_true", help="no still photos (only matters with --no-record)")
    ap.add_argument("--snap-delay", type=float, default=0.3, help="seconds after arrival before the photo")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session = SCANS / f"{stamp}_sweep{'_check' if args.check else ''}"
    session.mkdir(parents=True)
    sys.stdout = Tee(session / "sweep_log.txt")
    print(f"session {session}")
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    robot = Robot()
    robot.events = open(session / "sweep_events.jsonl", "a", encoding="utf-8")
    recorder, done, p = None, False, None
    try:
        robot.check_ready()
        p = plan(robot, args)
        show(p, args)
        (session / "sweep_plan.json").write_text(json.dumps(
            dict(args=vars(args), tcp=TCP_NAME, tcp_length=args.tcp_length, **p), indent=1, default=float))
        if p["problems"]:
            raise Stop(f"{len(p['problems'])} problem(s) above; nothing moved. Lower --tilt/--spin or change the start pose")
        if args.check:
            print("\ncheck only: the robot did not move.")
            return
        if not args.no_record:
            recorder = start_recorder(session, args)
        if args.confirm:
            ask("\nHold the emergency stop. Move now?")
        else:
            for t in range(int(math.ceil(args.countdown)), 0, -1):
                print(f"moving in {t} s  (Ctrl+C to cancel, hold the emergency stop)")
                time.sleep(1.0)
        robot.mark(event="sweep_start", args=vars(args), pivot=p["pivot"], start=p["start"])
        for k, r in enumerate(p["rows"]):
            if args.step:
                ask(f"[{k + 1}/{len(p['rows'])}] {r['label']}")
            robot.mark(event="move_start", k=k, label=r["label"], target=r["pose"])
            robot.move(r["pose"], args.lin, args.ang)
            t_arrive = time.time_ns()
            posx, posj = robot.posx(), robot.posj()
            robot.mark(event="arrived", k=k, label=r["label"], posx=posx, posj=posj)
            note = ""
            if recorder is not None and not args.no_snap:  # scan_record.py takes the photo on the 'arrived' marker
                e = robot.wait_photo(k)
                note = "  photo" if e and not e["missing"] else f"  photo FAILED ({e['missing'] if e else 'timeout'})"
            elif not args.no_snap:
                time.sleep(args.snap_delay)
                folder = session / "snaps" / f"{k:02d}_{r['label'].replace(' ', '_').replace('/', '_')}"
                missing = robot.snapshot(folder, t_arrive + int(args.snap_delay * 1e9), dict(
                    k=k, label=r["label"], trigger="sweep (no recorder)", target=r["pose"], posx_arrived=posx,
                    posj_arrived=posj, t_arrived_ns=t_arrive, tcp=TCP_NAME))
                note = "  photo" + (f" (missing {', '.join(missing)})" if missing else "")
            print(f"[{k + 1}/{len(p['rows'])}] {r['label']} done{note}")
            time.sleep(args.hold)
        robot.mark(event="sweep_end")
        done = True
        gap = pose_gap(robot.posx(), p["start"])
        print(f"done. back at start ({gap[0]:.1f} mm, {gap[1]:.2f} deg from the start pose)")
    except Stop as e:
        print(f"\nSTOP: {e}")
        halt(robot)
    except (KeyboardInterrupt, EOFError):
        print("\nSTOP: interrupted")
        halt(robot)
    finally:
        stop_recorder(recorder)
        robot.events.close()
        if p is not None and not args.check:
            try:
                summary(session, p)
            except Exception as e:  # noqa: BLE001
                print(f"(summary failed: {e})")
        robot.node.destroy_node()
        rclpy.try_shutdown()
        print(f"saved {session}")
        try:  # do not leave stray keys for the shell
            import termios
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        except Exception:  # noqa: BLE001
            pass


def halt(robot):
    robot.mark(event="sweep_stopped")
    if not robot.moving:
        return
    try:
        robot.stop()
        print("stop command sent to the robot.")
    except Stop as e:
        print(f"stop command failed: {e} -> PRESS THE EMERGENCY STOP")


if __name__ == "__main__":
    main()
