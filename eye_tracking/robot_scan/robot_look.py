#!/usr/bin/env python3
"""Turn the wrist camera to ONE place on the table or the wall, take a picture, go back. Started by gaze_live.py --robot
as its child: commands come only over stdin (one JSON per line), answers go to stdout, so no other PC can send it moves.

    {"cmd": "look", "surface": "wall", "point": [927, 175, 551], "clear_z": 200}   -> moving, then arrived (picture) or failed
    {"cmd": "lens", "name": "left_bottom"}                                       -> moving, then arrived with the lens position
    {"cmd": "back"}                                                               -> moving, then back
Ctrl+C (SIGINT) stops the robot at once and the program stays ready; stdin closing (gaze_live gone) stops it too and ends.

Checks before every move, the same as scan_sweep.py: tip, flange and camera along the whole way (controller FK) stay above
clear_z, 150 mm from the wall (foam board!) and out of the user's side; the whole arm (URDF, as thick lines) keeps away from the webcam, the
table, the wall and the user; joint limits, wrist singularity, no big joint turns. While moving: robot state and tool force.
NOT known: things that are not in the map (cables, a new object outside the camera's view, people). Hold the emergency stop.

    python3 robot_scan/robot_look.py --check                   # can it see the stickers and the table? never moves
"""
import argparse
import json
import os
import signal
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, CompressedImage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_sweep as ss  # noqa: E402
from scan_sweep import GetCurrentSolutionSpace, Stop  # noqa: E402

SCANS = ss.SCANS
WALL_X, KEEP_Y = 927.0, -300.0
# The wall is a foam board: a push breaks it and the 15 N force stop would come too late. So keep well away, measured from its
# most forward part (the top leans toward the robot: depth gave x 898..911 there, 2026-12-28).
WALL_FRONT, WALL_CLEAR, WALL_GAP = 895.0, 150.0, 80.0     # x; tip, flange, camera; thick arm and gripper (mm)
SHOT = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "eyetrack_look.jpg"
SHOT_DEPTH = SHOT.with_name("eyetrack_look_depth.png")     # mm, same pixels as the photo
START = SHOT.with_name("eyetrack_look_start.json")        # where to go back to, kept while the arm is away (also over a restart)
PATH_STEP = 4.0                      # deg between checked points of the way
ARM_R, HAND_R = 75.0, 95.0           # half thickness: arm links; gripper with camera (mm)
WEBCAM_R, GAP = 60.0, 80.0           # webcam with its holder; free space to keep (mm)


# Where the camera stands while the user looks into its lens (gaze_zero.py): the four corners of what is looked at later.
# Joints from gaze_test/record_poses.py (CORNERS), used there with this robot and a user in front of the webcam since 2026-12-28.
LENS = {"left_bottom": [31.257, 28.642, 94.525, -72.961, 116.221, -142.841], "right_bottom": [24.017, 46.129, 63.977, -82.552, 112.688, -158.396],
        "right_high": [13.717, 45.529, 25.603, -95.600, 102.212, -199.267], "left_high": [24.747, 16.577, 68.277, -93.694, 114.156, -185.861]}
RAISED = [0.0, -5.0, 60.0, 0.0, 125.0, 0.0]               # detour when the straight way is not free


def say(**d):
    print(json.dumps(d, default=float), flush=True)


def mount():
    """T_tcp_camera, the same file as the maps use (photo_mosaic.camera_mount)."""
    files = sorted(SCANS.glob("*/map/T_tcp_camera_refined.npy"))
    if not files:
        raise Stop("no refined camera mount under scans/")
    return np.load(files[-1])


class Arm:
    """Joint positions from the robot's own URDF (/robot_description), to know where the elbow and the wrist are."""

    def __init__(self, node):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String
        got = []
        sub = node.create_subscription(String, "/robot_description", got.append, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        end = time.time() + 6.0
        while not got and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        node.destroy_subscription(sub)
        if not got:
            raise Stop("no /robot_description: the arm links can not be checked")
        by_child = {j.find("child").get("link"): j for j in ET.fromstring(got[0].data).findall("joint")}
        self.chain, link = [], "tool0"
        while link != "base_link":
            j = by_child[link]
            o = j.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in o.get("rpy", "0 0 0").split()]).as_matrix()
                T[:3, 3] = [1000 * float(v) for v in o.get("xyz", "0 0 0").split()]
            axis = None if j.get("type") == "fixed" else np.array([float(v) for v in j.find("axis").get("xyz").split()])
            self.chain.insert(0, (T, axis))
            link = j.find("parent").get("link")
        if sum(a is not None for _, a in self.chain) != 6:
            raise Stop("the URDF arm does not have 6 joints")

    def points(self, joints):
        """Origins of the joints from the base to the flange (mm)."""
        T, q, out = np.eye(4), list(np.radians(joints)), []
        for M, axis in self.chain:
            T = T @ M
            if axis is not None:
                R = np.eye(4)
                R[:3, :3] = Rotation.from_rotvec(axis * q.pop(0)).as_matrix()
                T = T @ R
            out.append(T[:3, 3].copy())
        return out


def webcam_at():
    """Webcam position (base frame, mm) of the newest calibration; the live view uses the same one."""
    f = sorted(SCANS.glob("*/webcam_calib/webcam_calib.json"))
    if not f:
        raise Stop("webcam position unknown")
    return np.array(json.loads(f[-1].read_text())["T_base_webcam"])[:3, 3]


def views(surface, point):
    """Camera poses (base frame) that have the point in the middle of the picture, best first."""
    out = []
    aims = [(0, 0), (20, 0), (-20, 0), (0, 20), (0, -20), (20, 20), (-20, 20), (20, -20), (-20, -20), (35, 0), (-35, 0), (0, 35), (0, -35)]
    for dist in (400.0, 480.0, 330.0, 560.0):
        for a, b in aims:
            a_, b_ = np.radians(a), np.radians(b)
            if surface == "wall":
                z = np.array([np.cos(a_) * np.cos(b_), np.sin(a_) * np.cos(b_), np.sin(b_)])
                up = np.array([0, 0, 1.0])
            else:
                z = np.array([np.sin(a_), np.sin(b_) * np.cos(a_), -np.cos(a_) * np.cos(b_)])
                up = np.array([1.0, 0, 0])
            x = np.cross(z, up)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            for roll in range(4):
                x, y = y, -x
                T = np.eye(4)
                T[:3, :3] = np.array([x, y, z]).T
                T[:3, 3] = np.asarray(point, float) - dist * z
                out.append((abs(a) + abs(b) + abs(dist - 400) / 8, T))
    return out


class Look:
    def __init__(self, jvel):
        self.robot, self.X, self.jvel = ss.Robot(), mount(), jvel
        self.arm, self.webcam = Arm(self.robot.node), webcam_at()
        q = self.robot.posj()
        gap = np.linalg.norm(self.arm.points(q)[-1] - (ss.pose_matrix(self.robot.posx()) @ [0, 0, -ss.TCP_LENGTH, 1.0])[:3])
        if gap > 5:                                       # also catches a changed TCP length
            raise Stop(f"flange by URDF and by TCP differ by {gap:.0f} mm")
        self.start = None                                 # (joints, clear height) to go back to
        if START.exists():
            old = json.loads(START.read_text())
            if np.max(np.abs(np.array(old["joints"]) - q)) > 1.0:
                self.start = (old["joints"], old["clear_z"])
            else:
                START.unlink()
        self.last = {}
        self.robot.node.create_subscription(CompressedImage, "/camera/color/image_raw/compressed",
                                            lambda m: self.last.__setitem__("c", m), qos_profile_sensor_data)
        self.robot.node.create_subscription(CompressedImage, "/camera/aligned_depth_to_color/image_raw/compressedDepth",
                                            lambda m: self.last.__setitem__("d", m), qos_profile_sensor_data)
        self.robot.node.create_subscription(CameraInfo, "/camera/color/camera_info", lambda m: self.last.__setitem__("k", m), qos_profile_sensor_data)
        self.local = {"tip": np.array([0, 0, 0, 1.0]), "flange": np.array([0, 0, -ss.TCP_LENGTH, 1.0]), "camera": self.X[:, 3]}

    def problem(self, T, clear_z, first=None):
        for name, v in self.local.items():
            p = (T @ v)[:3]
            # where the arm already is may be outside a limit: then it must at least not get worse
            low, far, side = clear_z, WALL_FRONT - WALL_CLEAR, KEEP_Y
            if first is not None:
                q = (first @ v)[:3]
                low, far, side = min(low, q[2] - 1), max(far, q[0] + 1), min(side, q[1] - 1)
            if p[2] < low:
                return f"{name} too low (z {p[2]:.0f})"
            if p[0] > far:
                return f"{name} too close to the wall"
            if p[1] < side:
                return f"{name} on the user's side"
        return None

    def body(self, joints, T):
        """Smallest free space (mm) of the whole arm: to the webcam and its stand, table, wall and user's side."""
        J = self.arm.points(joints)
        tip, cam = T[:3, 3], (T @ self.X[:, 3])[:3]
        lines = [(a, b, ARM_R) for a, b in zip(J[1:-1], J[2:])] + [(J[-1], tip, HAND_R), (J[-1], cam, HAND_R)]
        P, R = [], []
        for a, b, r in lines:
            k = max(2, int(np.linalg.norm(b - a) / 25) + 1)
            P += [a + (b - a) * t for t in np.linspace(0, 1, k)]
            R += [r] * k
        P, R = np.array(P), np.array(R)
        # the webcam and everything below it (stand) is an upright post
        d = np.hypot(np.hypot(*(P[:, :2] - self.webcam[:2]).T), np.maximum(0, P[:, 2] - self.webcam[2]))
        out = np.hypot(P[:, 0], P[:, 1]) > 250            # the robot's own foot stands on the table
        return {"webcam": float((d - R).min() - WEBCAM_R), "table": float((P[:, 2] - R)[out].min(initial=999.0)),
                "wall": float((WALL_FRONT - P[:, 0] - R).min()), "user": float((P[:, 1] - R).min() - (KEEP_Y - 150))}

    def way(self, a, b, clear_z):
        """Problem on the joint move a -> b, or None."""
        first = ss.pose_matrix(self.robot.fkin(a))
        free0 = self.body(a, first)
        for f in np.linspace(0, 1, max(4, int(np.ceil(np.max(np.abs(np.array(b) - a)) / PATH_STEP)) + 1))[1:]:
            q = list(np.array(a) + (np.array(b) - a) * f)
            T = ss.pose_matrix(self.robot.fkin(q))
            bad = self.problem(T, clear_z, first)
            if bad:
                return bad
            need = {"webcam": GAP, "table": 40.0, "wall": WALL_GAP, "user": 0.0}
            for name, d in self.body(q, T).items():       # already closer at the start: at least not worse
                if d < min(need[name], free0[name] - 1):
                    return f"arm too close to the {name} ({d:.0f} mm)"
        return None

    def route(self, goal, clear_z):
        """Joint targets to a known pose: straight, or over the raised pose. Every part is checked before the first move."""
        now = self.robot.posj()
        bad = self.way(now, goal, clear_z)
        if bad is None:
            return [goal]
        if self.way(now, RAISED, clear_z) is None and self.way(RAISED, goal, clear_z) is None:
            return [RAISED, goal]
        raise Stop("way there: " + bad)

    def plan(self, surface, point, clear_z):
        """(joints, TCP pose) of the best view of the point; Stop with the reason when there is none."""
        now, sol = self.robot.posj(), self.robot.call(GetCurrentSolutionSpace).sol_space
        good, why = [], {}

        def no(r):
            why[r] = why.get(r, 0) + 1
        for cost, Tc in sorted(views(surface, point), key=lambda v: v[0]):
            if len(good) >= 12:                           # enough to choose from; every view asks the controller
                break
            T = Tc @ np.linalg.inv(self.X)
            bad = self.problem(T, clear_z)
            if bad:
                no(bad.split(" (")[0])
                continue
            if np.linalg.norm((T @ self.local["flange"])[:3] - [0, 0, 135]) > 860:      # beyond the arm: do not ask the controller
                no("out of reach")
                continue
            pose = ss.matrix_pose(T)
            try:
                j = self.robot.ikin(pose, sol)
            except Stop:
                no("out of reach")
                continue
            if max(ss.pose_gap(self.robot.fkin(j), pose)) > 1.0:
                no("out of reach")
                continue
            turn = np.abs(np.array(j) - now)
            if any(abs(q) > m - ss.JOINT_MARGIN for q, m in zip(j, ss.JOINT_LIMIT)) or turn.max() > ss.MAX_JOINT_CHANGE:
                no("joint turns too far")
            elif abs(j[4]) < ss.J5_MIN:
                no("wrist singularity")
            else:
                good.append((cost + turn.max(), j, pose))
        for _, j, pose in sorted(good, key=lambda g: g[0])[:6]:
            bad = self.way(now, j, clear_z)
            if bad is None:
                return j, pose
            no("way there: " + bad.split(" (")[0])
        raise Stop("no safe view: " + (max(why, key=why.get) if why else "?"))

    def picture(self):
        """A picture taken after the arm came to rest, with where the camera was."""
        after = time.time() + 0.4
        T = None
        while time.time() < after + 3.0:
            rclpy.spin_once(self.robot.node, timeout_sec=0.05)
            m, k = self.last.get("c"), self.last.get("k")
            if m is not None and k is not None and m.header.stamp.sec + m.header.stamp.nanosec / 1e9 > after:
                T = ss.pose_matrix(self.robot.posx()) @ self.X
                SHOT.write_bytes(bytes(m.data))
                out, end = dict(picture=str(SHOT), K=list(map(float, k.k)), T_base_camera=T.tolist()), time.time() + 1.0
                while time.time() < end:                  # the depth of the same view; without it only the photo is shown
                    d = self.last.get("d")
                    if d is not None and d.header.stamp.sec + d.header.stamp.nanosec / 1e9 > after:
                        SHOT_DEPTH.write_bytes(bytes(d.data)[12:])
                        out["depth"] = str(SHOT_DEPTH)
                        break
                    rclpy.spin_once(self.robot.node, timeout_sec=0.05)
                return out
        raise Stop("no camera picture")

    def go(self, joints, pose):
        self.robot.untouched()                            # still where the way was planned from?
        self.robot.check_ready(0.1)                       # this node has been listening all along
        ss.sound("ready")
        turn = float(np.max(np.abs(np.array(joints) - self.robot.posj())))
        say(state="moving", seconds=turn / self.jvel + 2)
        self.robot.move(pose, 20.0, 10.0, joints=joints, jvel=self.jvel, at_rest=lambda: say(state="settling"))

    def do(self, c):
        if c["cmd"] == "look":
            self.robot.check_ready(0.1)
            say(state="planning")
            clear = max(200.0, float(c.get("clear_z", 0)))
            joints, pose = self.plan(c["surface"], c["point"], clear)
            if self.start is None:
                self.start = (self.robot.posj(), clear)
                START.write_text(json.dumps(dict(joints=list(map(float, self.start[0])), clear_z=clear)))
            self.go(joints, pose)
            say(state="arrived", **self.picture())
        elif c["cmd"] == "lens":
            self.robot.check_ready(0.1)
            say(state="planning")
            clear = max(200.0, float(c.get("clear_z", 0)))
            stops = self.route(LENS[c["name"]], clear)
            if self.start is None:
                self.start = (self.robot.posj(), clear)
                START.write_text(json.dumps(dict(joints=list(map(float, self.start[0])), clear_z=clear)))
            for joints in stops:
                self.go(joints, self.robot.fkin(joints))
            say(state="arrived", name=c["name"], lens=(ss.pose_matrix(self.robot.posx()) @ self.X)[:3, 3].tolist())
        elif c["cmd"] == "back" and self.start is None:
            say(state="back")                             # it never left
        elif c["cmd"] == "back":
            joints, clear = self.start
            self.robot.check_ready(0.1)                   # the arm may have been jogged meanwhile: plan from where it is
            try:
                stops = self.route(joints, max(clear, float(c.get("clear_z", 0))))
            except Stop as e:
                raise Stop(str(e).replace("way there", "way back"))
            for q in stops:
                self.go(q, self.robot.fkin(q))
            self.start = None
            START.unlink(missing_ok=True)
            say(state="back")


def check(look):
    """Plan only. Which stickers and table places can be looked at from here?"""
    places = [("wall", n, (WALL_X, y, z)) for n, y, z in (("blue circle", 175, 551), ("red heart", 1, 571), ("yellow circle", -138, 578),
                                                         ("blue heart", 196, 333), ("red star", 5, 369), ("yellow star", -143, 326))]
    places += [("table", f"({x}, {y})", (x, y, 1.0)) for y in (-250, 0, 250) for x in (100, 300, 500, 700, 850)]
    for surface, name, p in places:
        t = time.time()
        try:
            j, pose = look.plan(surface, p, 200.0)
            turn = np.max(np.abs(np.array(j) - look.robot.posj()))
            now = np.array(look.robot.posj())
            free = [look.body(now + (np.array(j) - now) * f, ss.pose_matrix(look.robot.fkin(list(now + (np.array(j) - now) * f)))) for f in np.linspace(0, 1, 12)]
            print("free mm on the way:", {k: round(min(x[k] for x in free)) for k in free[0]})
            print(f"{surface:5s} {name:14s} ok   {turn:3.0f} deg, {turn / look.jvel + 1:3.0f} s   joints {np.round(j).astype(int).tolist()}"
                  f"  tip {np.round(pose[:3]).astype(int).tolist()}   (planned in {time.time() - t:.1f} s)")
        except Stop as e:
            print(f"{surface:5s} {name:14s} NO   {e}   ({time.time() - t:.1f} s)")


def check_lens(look):
    """Plan only: from here to every lens pose, from each to the next, and back."""
    now, seen = list(look.robot.posj()), [("here", None)] + list(LENS.items())
    for (a, qa), (b, qb) in zip(seen, seen[1:] + [("here", None)]):
        look.robot.posj = lambda q=qa or now: list(q)
        try:
            print(f"lens  {a:12s} -> {b:12s} ok   over {len(look.route(qb or now, 200.0)) - 1} detour")
        except Stop as e:
            print(f"lens  {a:12s} -> {b:12s} NO   {e}")


def halt(look, why):
    stopped = look.robot.moving
    if stopped:
        for left in (2, 1, 0):
            try:
                look.robot.stop()
                break
            except Stop as e:
                if left == 0:
                    look.robot.moving = False
                    why = f"STOP COMMAND FAILED ({e}): PRESS THE EMERGENCY STOP"
    try:
        say(state="failed", why=why, stopped=stopped, away=look.start is not None)
    except OSError:                                       # nobody reads any more
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="plan only, never move")
    ap.add_argument("--jvel", type=float, default=10.0, help="joint speed (deg/s)")
    args = ap.parse_args()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    look, todo, alive = None, [], [True]
    try:
        look = Look(args.jvel)
        look.robot.check_ready()
        if args.check:
            check(look)
            check_lens(look)
            return
        say(state="ready", away=look.start is not None)
    except Stop as e:
        say(state="failed", why=str(e), fatal=True)
        return

    def listen():
        for line in sys.stdin:
            try:
                todo.append(json.loads(line))
            except ValueError:
                pass
        alive[0] = False                                  # gaze_live.py is gone: never keep moving without it
        os.kill(os.getpid(), signal.SIGINT)
    threading.Thread(target=listen, daemon=True).start()
    while alive[0]:
        try:
            rclpy.spin_once(look.robot.node, timeout_sec=0.05)
            if todo:
                look.do(todo.pop(0))
        except (Stop, KeyboardInterrupt) as e:
            signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second key must not cut off the stop command
            todo.clear()
            halt(look, str(e) or "stopped by hand")
            signal.signal(signal.SIGINT, signal.default_int_handler)
    halt(look, "gaze_live ended")


if __name__ == "__main__":
    main()
