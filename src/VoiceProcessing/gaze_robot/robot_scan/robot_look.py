#!/usr/bin/env python3
"""Move the wrist camera the way ~/gaze_test/follow_surface.py does, take a picture, go back to the waiting pose. Copy of
eyetrack/robot_scan/robot_look.py; the poses and rules are in moves.py. Started by gaze_live.py --robot as its child:
commands come only over stdin (one JSON per line), answers go to stdout, so no other PC can send it moves.

    {"cmd": "look", "eye": [x, y, z], "way": [x, y, z]}  -> which side was looked at (moves.VIEWS), go to its pose, shift the
                                                            camera until the place is in the middle -> arrived (picture)
    {"cmd": "jog", "to": "left"}                         -> camera 40 mm to a side of its picture -> arrived (new picture)
    {"cmd": "whole", "spot": .., "pixel": .., "span": ..} -> shift until a thing cut by the picture's edge is whole -> arrived
    {"cmd": "lens", "name": "left_bottom"}               -> arrived with the lens position (gaze calibration)
    {"cmd": "back"}  -> to the waiting pose -> back       {"cmd": "home"} -> to the home pose -> home
"force": true (after a person looked): go although something was seen near the way.
Ctrl+C (SIGINT) stops the robot at once and the program stays ready; stdin closing (gaze_live gone) stops it too and ends.

Checks before every move: those of gaze_test (gripper and camera stay above 150 mm, away from everything the camera has seen,
no big joint turns) and, as in the original, the whole arm (URDF, as thick lines) against the webcam, table, wall and user's
side. While moving: robot state and tool force. NOT known: things the camera has not seen, people. Hold the emergency stop.

    python3 robot_scan/robot_look.py --check                   # are the ways between all poses free? never moves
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

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, CompressedImage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direction  # noqa: E402
import moves  # noqa: E402
import scan_sweep as ss  # noqa: E402
from scan_sweep import GetCurrentSolutionSpace, Stop  # noqa: E402

SCANS = ss.SCANS
KEEP_Y = -300.0                      # user's side
# The wall is a foam board: a push breaks it and the 15 N force stop would come too late. Measured from its most forward
# part (the top leans toward the robot: depth gave x 898..911 there, 2026-12-28).
WALL_FRONT, WALL_GAP = 895.0, 80.0   # x; free space of the thick arm and gripper (mm)
SHOT = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "gaze_robot_look.jpg"
SHOT_DEPTH = SHOT.with_name("gaze_robot_look_depth.png")   # mm, same pixels as the photo
PATH_STEP = 4.0                      # deg between checked points of the way
FRAMES = 5                           # depth pictures for one scene
ARM_R, HAND_R = 75.0, 95.0           # half thickness: arm links; gripper with camera (mm)
WEBCAM_R, GAP = 60.0, 60.0           # webcam with its holder; free space to keep (mm). left_high -> WAIT passes at 81


# Where the camera stands while the user looks into its lens (gaze_zero.py): the four corners of what is looked at later.
# Joints from gaze_test/record_poses.py (CORNERS), used there with this robot and a user in front of the webcam since 2026-12-28.
LENS = {"left_bottom": [31.257, 28.642, 94.525, -72.961, 116.221, -142.841], "right_bottom": [24.017, 46.129, 63.977, -82.552, 112.688, -158.396],
        "right_high": [13.717, 45.529, 25.603, -95.600, 102.212, -199.267], "left_high": [24.747, 16.577, 68.277, -93.694, 114.156, -185.861]}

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


class Blocked(Stop):
    """Something was seen near the way: a person may decide."""


class Look:
    def __init__(self, jvel):
        self.robot, self.X, self.jvel = ss.Robot(), mount(), jvel
        self.arm, self.webcam = Arm(self.robot.node), webcam_at()
        q = self.robot.posj()
        gap = np.linalg.norm(self.arm.points(q)[-1] - (ss.pose_matrix(self.robot.posx()) @ [0, 0, -ss.TCP_LENGTH, 1.0])[:3])
        if gap > 5:                                       # also catches a changed TCP length
            raise Stop(f"flange by URDF and by TCP differ by {gap:.0f} mm")
        self.clouds, self.surfaces = moves.load_around(), direction.load()     # what the camera saw on earlier rounds
        self.view, self.scene = None, None                # base joints of the side it looks at, last picture there
        self.last = {}
        self.robot.node.create_subscription(CompressedImage, "/camera/color/image_raw/compressed",
                                            lambda m: self.last.__setitem__("c", m), qos_profile_sensor_data)
        self.robot.node.create_subscription(CompressedImage, "/camera/aligned_depth_to_color/image_raw/compressedDepth",
                                            lambda m: self.last.__setitem__("d", m), qos_profile_sensor_data)
        self.robot.node.create_subscription(CameraInfo, "/camera/color/camera_info", lambda m: self.last.__setitem__("k", m), qos_profile_sensor_data)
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

    def away(self):
        return not moves.near(self.robot.posj(), moves.WAIT)

    def way(self, a, b):
        """Problem of the whole arm on the joint move a -> b, or None."""
        free0 = self.body(a, ss.pose_matrix(self.robot.fkin(a)))
        need = {"webcam": GAP, "table": 40.0, "wall": WALL_GAP, "user": 0.0}
        for f in np.linspace(0, 1, max(4, int(np.ceil(np.max(np.abs(np.array(b) - a)) / PATH_STEP)) + 1))[1:]:
            q = list(np.array(a) + (np.array(b) - a) * f)
            for name, d in self.body(q, ss.pose_matrix(self.robot.fkin(q))).items():      # already closer at the start: at least not worse
                if d < min(need[name], free0[name] - 1):
                    return f"arm too close to the {name} ({d:.0f} mm)"
        return None

    def legs(self, goal, force=False):
        """Joint targets to a known pose, as travel() of gaze_test: straight, or lifted a little in the middle."""
        now = self.robot.posj()
        known = [moves.HOME, moves.WAIT] + list(LENS.values()) + [p for _, p in moves.VIEWS]
        if self.view is None and min(np.abs(np.array(now) - p).max() for p in known) > moves.MOST_TURN + 5:
            raise Stop("unknown pose")
        if moves.near(now, goal, 1.0):
            return []
        stops = moves.find_way(now, goal, self.clouds)
        if stops is None:
            if not force:
                raise Blocked("something is near the way")
            stops = []
        return [*stops, list(goal)]

    def travel(self, goal, force=False, view=None):
        legs, at = self.legs(goal, force), self.robot.posj()
        for q in legs:                                    # all of it before the first move
            bad = self.way(at, q)
            if bad:
                raise Stop("way there: " + bad)
            at = q
        for q in legs:
            self.go(q, view)

    def look_here(self):
        """The scene in front of the camera, from pictures taken after the arm came to rest."""
        after, end, depths, photo, k = time.time() + 0.4, time.time() + 6.0, {}, None, None
        stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec / 1e9  # noqa: E731
        while time.time() < end and (len(depths) < FRAMES or photo is None or k is None):
            rclpy.spin_once(self.robot.node, timeout_sec=0.05)
            c, d, k = self.last.get("c"), self.last.get("d"), self.last.get("k")
            if c is not None and stamp(c) > after:
                photo = c
            if d is not None and stamp(d) > after and stamp(d) not in depths:
                depths[stamp(d)] = cv2.imdecode(np.frombuffer(bytes(d.data)[12:], np.uint8), cv2.IMREAD_UNCHANGED)
        if photo is None or k is None or not depths:
            raise Stop("no camera picture")
        place = self.robot.posx()
        self.photo, self.K = bytes(photo.data), list(map(float, k.k))
        return moves.Scene(cv2.imdecode(np.frombuffer(self.photo, np.uint8), 1), list(depths.values()),
                           [self.K[0], self.K[4], self.K[2], self.K[5]], place, ss.pose_matrix(place) @ self.X)

    def arrived(self, scene, eye=None, way=None, **more):
        """Remember what was seen (gaze_test does the same) and hand the picture over."""
        self.scene, name = scene, self.view[0]
        self.clouds[name] = scene.solid
        direction.add(self.surfaces, name, scene)
        moves.save_all(self.clouds, self.surfaces)
        SHOT.write_bytes(self.photo)
        cv2.imwrite(str(SHOT_DEPTH), scene.depth.astype(np.uint16))
        if eye is not None:
            self.gaze = eye, way
        spot = scene.hit(*self.gaze)
        if spot is not None and scene.pixel(spot) is None:
            spot = None
        say(state="arrived", view=name, picture=str(SHOT), depth=str(SHOT_DEPTH), K=self.K, T_base_camera=scene.camera.tolist(),
            gaze_spot=None if spot is None else spot.tolist(), away=True, **more)

    def solve(self, pose):
        try:
            return self.robot.ikin(pose, self.robot.call(GetCurrentSolutionSpace).sol_space)
        except Stop:
            return None

    def shifted(self, want, parts, box, turn=moves.MOST_TURN):
        """(joints, shift, reason): as much of the wanted shift as is safe."""
        here, why = self.robot.posj(), ""
        for part in parts:
            q, why = moves.safe_joints(here, self.solve, self.scene, self.view[1], want * part, box, turn)
            if q is not None:
                bad = self.way(here, q)
                if bad is None:
                    return q, want * part, ""
                why = "로봇 팔이 다른 것과 너무 가까워집니다"
        return None, None, why

    def look(self, c):
        eye, way, force = np.array(c["eye"], float), moves.unit(np.array(c["way"], float)), bool(c.get("force"))
        if not self.away():                               # what stands around the waiting pose
            self.clouds["기다리는 자리"] = self.look_here().solid
        pick, apart = moves.choose_view(eye, way, self.surfaces, self.X)
        name, base = moves.VIEWS[pick]
        say(state="planning", view=name, apart={k: round(v, 1) for k, v in apart.items()})
        self.view = (name, base)
        self.travel(base, force, name)
        self.scene = scene = self.look_here()
        self.clouds[name] = scene.solid
        direction.add(self.surfaces, name, scene)
        aim, moved, more = scene.hit(eye, way), np.zeros(3), {}
        if aim is None:
            aim = scene.guess(eye, way)
        if aim is not None:
            q, shift, why = self.shifted(moves.to_middle(scene, aim), (1.0, 0.75, 0.5, 0.25), moves.BOX)
            if q is not None and np.linalg.norm(shift) > 15:
                self.go(q, name)
                scene, moved = self.look_here(), shift
            elif q is None:
                more["not_centred"] = why                 # for the log
        self.arrived(scene, eye, way, shift=np.round(moved).tolist(), **more)

    def nudge(self, want, parts, **more):
        """A small shift from where it stands; when it is not possible the old picture stays, with the reason."""
        q, _, why = self.shifted(want, parts, moves.JOG_BOX, moves.JOG_TURN)
        if q is None:
            return self.arrived(self.scene, note=why or "더 옮길 수 없습니다", **more)
        self.go(q, self.view[0])
        self.arrived(self.look_here(), **more)

    def go(self, joints, view=None):
        self.robot.untouched()                            # still where the way was planned from?
        self.robot.check_ready(0.1)                       # this node has been listening all along
        ss.sound("ready")
        turn = float(np.max(np.abs(np.array(joints) - self.robot.posj())))
        say(state="moving", seconds=turn / self.jvel + 2, view=view, away=True)
        self.robot.move(self.robot.fkin(joints), 20.0, 10.0, joints=joints, jvel=self.jvel, at_rest=lambda: say(state="settling", view=view))

    def do(self, c):
        self.robot.check_ready(0.1)
        say(state="planning")
        cmd, force = c["cmd"], bool(c.get("force"))
        if cmd == "look":
            self.look(c)
        elif cmd in ("jog", "whole"):
            if self.scene is None or self.view is None:
                raise Stop("no picture to start from")
            if cmd == "jog":
                self.nudge(self.scene.camera[:3, :3] @ np.array(moves.JOG_WAY[c["to"]], float) * moves.JOG, (1.0,))
            else:
                want = moves.to_whole(self.scene, c["spot"], c["pixel"], c["span"])
                self.nudge(want, [p for p in (1.0, 0.75, 0.5) if np.linalg.norm(want * p) >= 5], whole=True)
        elif cmd == "lens":
            goal, now = LENS[c["name"]], self.robot.posj()
            # from the home pose first up, then to the lens pose (record_poses.py); between lens poses directly
            legs, at = ([moves.WAIT] if moves.near(now, moves.HOME) else []) + [goal], now
            if self.view is None and min(np.abs(np.array(now) - p).max() for p in [moves.HOME, moves.WAIT, *LENS.values()]) > moves.MOST_TURN + 5:
                raise Stop("unknown pose")
            for q in legs:
                bad = self.way(at, q)
                if bad:
                    raise Stop("way there: " + bad)
                at = q
            for q in legs:
                self.go(q)
            say(state="arrived", name=c["name"], lens=(ss.pose_matrix(self.robot.posx()) @ self.X)[:3, 3].tolist(), away=True)
        elif cmd in ("back", "home"):
            self.travel(moves.WAIT if cmd == "back" else moves.HOME, force)
            self.view = self.scene = None
            say(state=cmd, away=cmd == "home")


def check(look):
    """Compute only: is the whole arm free on every way of gaze_test? Never moves."""
    poses = [("준비자세", moves.HOME), ("기다리는 자세", moves.WAIT)] + moves.VIEWS + list(LENS.items())
    at, lens = dict(poses), list(LENS)
    ways = [("준비자세", "기다리는 자세")] + [w for n, _ in moves.VIEWS for w in (("기다리는 자세", n), (n, "기다리는 자세"))]
    ways += [("기다리는 자세", lens[0])] + list(zip(lens, lens[1:])) + [(lens[-1], "기다리는 자세"), ("기다리는 자세", "준비자세")]
    print("now:", np.round(look.robot.posj(), 1).tolist())
    for a, b in ways:
        bad = look.way(at[a], at[b])
        stops = moves.find_way(at[a], at[b], look.clouds)
        print(f"{a} -> {b}:", bad or "ok", "| seen things:", "near the way" if stops is None else "lifted" if stops else "free")


def halt(look, why, blocked=False):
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
        away = look.away()
    except Stop:
        away = True
    try:
        say(state="failed", why=why, stopped=stopped, away=away, blocked=blocked)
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
            return
        say(state="ready", away=look.away())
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
            halt(look, str(e) or "stopped by hand", isinstance(e, Blocked))
            signal.signal(signal.SIGINT, signal.default_int_handler)
    halt(look, "gaze_live ended")


if __name__ == "__main__":
    main()
