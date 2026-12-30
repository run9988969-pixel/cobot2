#!/usr/bin/env python3
"""Turn the wrist camera to ONE place on the table or the wall, take a picture, go to the home pose. Started by gaze_live.py --robot
as its child: commands come only over stdin (one JSON per line), answers go to stdout, so no other PC can send it moves.

    {"cmd": "look", "surface": "wall", "point": [927, 175, 551], "clear_z": 200}   -> moving, then arrived (picture) or failed
    {"cmd": "look", "surface": "box", "eye": [..], "way": [..], "clear_z": 200}   -> the box beside the table: first a photo from OVERLOOK, see survey()
    {"cmd": "lens", "name": "left_bottom"}                                       -> moving, then arrived with the lens position
    {"cmd": "back"}                                                               -> moving to the home pose (REST), then back
Ctrl+C (SIGINT) stops the robot at once and the program stays ready; stdin closing (gaze_live gone) stops it too and ends.

Checks before every move, the same as scan_sweep.py: tip, flange and camera along the whole way (controller FK) stay above
clear_z, 150 mm from the wall (foam board!) and out of the user's side; the whole arm (URDF, as thick lines) keeps away from the webcam, the
table, the wall and the user; joint limits, wrist singularity, no big joint turns. For look and back also the things the wrist
camera has seen (class Seen): gripper and camera stay 60 mm away from them, by lifting the arm a little on the way when needed.
Only that near them is free -> failed with "near": true; the same command with "force": true goes after a person has looked.
While moving: robot state, robot alarms and tool force. NOT known: things the camera has not seen, people. Hold the emergency stop.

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

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, CompressedImage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gaze_ray  # noqa: E402
import scan_sweep as ss  # noqa: E402
from scan_sweep import GetCurrentSolutionSpace, Stop  # noqa: E402

SCANS = ss.SCANS
WALL_X, KEEP_Y = 927.0, -300.0
# The wall is a foam board: a push breaks it and the 15 N force stop would come too late. So keep well away, measured from its
# most forward part (the top leans toward the robot: depth gave x 898..911 there, 2026-12-28).
WALL_FRONT, WALL_CLEAR, WALL_GAP = 895.0, 150.0, 80.0     # x; tip, flange, camera; thick arm and gripper (mm)
# Beside the table: the drawer box (from y 402, less half a gripper = SIDE_Y; from x BOX_X on), up to 125 mm high where the scans saw it, but its inside was never
# seen, and unknown things left of it. So over there: nothing of the arm at x < BOX_X, tip, flange and camera over SIDE_Z, the arm's own
# underside over SIDE_FREE. Before it goes there, a photo from OVERLOOK measures how high things stand (survey); both limits rise with them.
SIDE_Y, BOX_X, SIDE_Z, SIDE_FREE = 300.0, 300.0, 350.0, 250.0
OVERLOOK = [-34.1, 7.4, 63.9, 64.3, 110.3, -2.3]         # over the table; its photo shows all of the space over the box up to 480 mm
SIDE_ROOM, MOST_OVER = 110.0, 150.0                      # mm over the highest thing there; not nearer when the limits would rise by more
SHOT = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "eyetrack_look.jpg"
SHOT_DEPTH = SHOT.with_name("eyetrack_look_depth.png")     # mm, same pixels as the photo
START = SHOT.with_name("eyetrack_look_start.json")        # exists while the arm is away from REST (also over a restart)
REST = ss.HOME                       # where "back" goes after a look, wherever the arm stood before; the grasp command will take its place later
PATH_STEP = 4.0                      # deg between checked points of the way
ARM_R, HAND_R = 75.0, 95.0           # half thickness: arm links; gripper with camera (mm)
WEBCAM_R, GAP = 60.0, 80.0           # webcam with its holder; free space to keep (mm)


# Where the camera stands while the user looks into its lens (gaze_zero.py): the four corners of what is looked at later.
# Joints from gaze_test/record_poses.py (CORNERS), used there with this robot and a user in front of the webcam since 2026-12-28.
LENS = {"left_bottom": [31.257, 28.642, 94.525, -72.961, 116.221, -142.841], "right_bottom": [24.017, 46.129, 63.977, -82.552, 112.688, -158.396],
        "right_high": [13.717, 45.529, 25.603, -95.600, 102.212, -199.267], "left_high": [24.747, 16.577, 68.277, -93.694, 114.156, -185.861]}
RAISED = [0.0, -5.0, 60.0, 0.0, 125.0, 0.0]               # detour when the straight way is not free

# Keeping away from what the wrist camera has seen: method and numbers of ~/gaze_test (follow_surface.py, arm.py).
SEEN = SHOT.with_name("eyetrack_seen.npz")               # kept over a restart, for SEEN_OLD seconds
SEEN_OLD, SCAN_OLD = 2 * 3600.0, 12 * 3600.0             # s; an older table scan is not used
OWN_HAND, FAR = 250.0, 1500.0        # nearer than this is our own gripper; farther is not used (mm)
SEEN_GAP, NEAR_END = 60.0, 150.0     # free space on the way; within NEAR_END of where it stands, only as much as it has there (mm)
LIFTS = [(-15, 0), (-15, -15), (-20, -20), (-30, -15), (-15, -30), (0, -30)]      # more lift of J2, J3 half way (deg)
# points that stand for gripper and camera, flange frame (mm); the first two are the finger tips
HAND = np.array([(-50, 0, 250), (50, 0, 250), (0, 0, 250), (-70, 0, 120), (70, 0, 120), (0, 0, 60), (-15, 110, -10), (80, 110, -10),
                 (33, 76, 5), (0, -60, 0), (-15, 82, 34), (80, 82, 34)], float)


class Near(Stop):
    """Something the camera has seen is near every way: a person may decide. at: where (base frame, mm)."""

    def __init__(self, at):
        super().__init__(f"something seen is near the way, at x {at[0]:.0f} y {at[1]:.0f}, {at[2]:.0f} mm high")
        self.at = at


class Seen:
    """Surfaces the wrist camera has seen (base frame, mm). A place it now sees through is forgotten.
    From one pose the camera often sees only the foot of a tall thing, so it starts with the photos of the newest table scan."""

    def __init__(self, X):
        self.points, t = np.zeros((0, 3)), 0.0
        try:
            with np.load(SEEN) as f:
                if time.time() - float(f["t"]) < SEEN_OLD:
                    self.points, t = f["points"], float(f["t"])
        except (OSError, KeyError, ValueError):
            pass
        for s in sorted(SCANS.glob("*_sweep"), reverse=True):
            photos = sorted(f.parent for f in s.glob("snaps/*/depth_aligned.png") if "user" not in f.parent.name)
            if len(photos) >= 5:
                made = photos[-1].stat().st_mtime
                if t < made and time.time() - made < SCAN_OLD:       # newer than what we remember
                    self.points = np.zeros((0, 3))
                    for d in photos:
                        self.from_photo(d, X)
                break

    def from_photo(self, d, X):
        try:
            pj, fj = json.loads((d / "pose.json").read_text()), json.loads((d / "frames.json").read_text())
            posx = pj.get("posx_arrived") or (pj.get("sweep_marker") or {}).get("posx")
            depth = cv2.imread(str(d / "depth_aligned.png"), cv2.IMREAD_UNCHANGED)
            if posx is not None and depth is not None and pj.get("still", True):
                self.add(depth, list(map(float, fj["color"]["camera_info"]["k"])), ss.pose_matrix(posx) @ X)
        except (OSError, KeyError, ValueError):           # one bad photo: the others still count
            pass

    def add(self, depth, K, T):
        """depth: mm, same pixels as the photo; T: camera in the base frame, arm standing still."""
        depth = depth.astype(np.float32)
        jump = cv2.morphologyEx(depth, cv2.MORPH_GRADIENT, np.ones((9, 9)))
        if len(self.points):
            p = (self.points - T[:3, 3]) @ T[:3, :3]
            with np.errstate(all="ignore"):
                u, v = p[:, 0] / p[:, 2] * K[0] + K[2], p[:, 1] / p[:, 2] * K[4] + K[5]
            h, w = depth.shape
            inside = (p[:, 2] > OWN_HAND) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            i, now = np.flatnonzero(inside), np.zeros(len(p))
            now[i] = depth[v[i].astype(int), u[i].astype(int)]
            self.points = self.points[~(now > p[:, 2] + 40)]       # behind it something is visible: it is gone
        rows, cols = np.mgrid[0:depth.shape[0]:4, 0:depth.shape[1]:4]
        d = depth[::4, ::4]
        ok = (d > OWN_HAND) & (d < FAR) & (jump[::4, ::4] < 40)   # no false depth at the edges of things
        # small spots in the air are errors of the depth camera (5 of 20 real photos had some, under 1 cm2, 30 cm away)
        for cells, reach in ((60, 500.0), (12, FAR)):
            spots, _ = cv2.filterSpeckles(d.astype(np.int16), 0, cells, 30)
            ok &= (spots > 0) | (d >= reach)
        d = d[ok]
        new = np.stack([(cols[ok] - K[2]) / K[0] * d, (rows[ok] - K[5]) / K[4] * d, d], 1) @ T[:3, :3].T + T[:3, 3]
        both = np.concatenate([self.points, new])
        self.points = both[np.unique(np.round(both / 15).astype(int), axis=0, return_index=True)[1]]
        self.save()

    def save(self):
        try:
            part = SEEN.with_name("eyetrack_seen_part.npz")
            np.savez(part, points=self.points, t=time.time())
            os.replace(part, SEEN)
        except OSError:                                   # only the memory over a restart is lost
            pass

    def near(self, way, known):
        """The seen place that gripper or camera would come too near to (its highest point), or None.
        way: (steps, points, 3). known: the end is a pose where the arm stood before."""
        if not len(self.points):
            return None
        tree = cKDTree(self.points)
        gaps = tree.query(way.reshape(-1, 3))[0].reshape(way.shape[:2]).min(1)
        need = np.full(len(way), SEEN_GAP)
        for end in (0, -1) if known else (0,):
            close = np.linalg.norm(way - way[end], axis=2).max(1) < NEAR_END
            need[close] = np.minimum(need[close], gaps[end] - 5)
        bad = gaps < need
        if not bad.any():
            return None
        i = sorted({j for js in tree.query_ball_point(way[bad].reshape(-1, 3), SEEN_GAP) for j in js})
        p = self.points[i] if i else self.points[tree.query(way[bad].reshape(-1, 3))[1]]
        return p[p[:, 2].argmax()]

    def forget(self, way):
        """A person said the way is free."""
        if len(self.points):
            gaps = cKDTree(way.reshape(-1, 3)).query(self.points)[0]
            self.points = self.points[gaps > SEEN_GAP + 15]
            self.save()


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
        return self.frames(joints)[0]

    def frames(self, joints):
        """(origins as in points(), pose of the URDF's flange)"""
        T, q, out = np.eye(4), list(np.radians(joints)), []
        for M, axis in self.chain:
            T = T @ M
            if axis is not None:
                R = np.eye(4)
                R[:3, :3] = Rotation.from_rotvec(axis * q.pop(0)).as_matrix()
                T = T @ R
            out.append(T[:3, 3].copy())
        return out, T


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
    if surface == "box":                                  # from the table's side first: the arm stays shorter over the box
        aims = [(a, b) for b in (20, 35, 0, 45) for a in (0, 20, -20, 35, -35)]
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
    over = 0.0                                            # mm: higher than SIDE_Z and SIDE_FREE over the box (measured by survey)
    out = ()                                              # joints on the way from the overlook to the box

    def __init__(self, jvel):
        self.robot, self.X, self.jvel = ss.Robot(), mount(), jvel
        self.arm, self.webcam = Arm(self.robot.node), webcam_at()
        q = self.robot.posj()
        gap = np.linalg.norm(self.arm.points(q)[-1] - (ss.pose_matrix(self.robot.posx()) @ [0, 0, -ss.TCP_LENGTH, 1.0])[:3])
        if gap > 5:                                       # also catches a changed TCP length
            raise Stop(f"flange by URDF and by TCP differ by {gap:.0f} mm")
        # the URDF's flange may be turned against the controller's one
        flange = ss.pose_matrix(self.robot.posx())
        flange[:3, 3] = flange[:3, :3] @ [0, 0, -ss.TCP_LENGTH] + flange[:3, 3]
        self.turned = np.linalg.inv(self.arm.frames(q)[1]) @ flange
        self.seen, self.force = Seen(self.X), False
        self.start = None                                 # (REST, clear height) while the arm is away
        self.box = False                                  # on the way to, at, or back from the drawer box
        # Not at home when started (a trip was cut off, or another program left the arm there): first home. From elsewhere many
        # places have no safe view: 2026-12-29 the arm still stood at a lens pose and the box was refused as "tip too low".
        old = json.loads(START.read_text()) if START.exists() else {}
        if np.max(np.abs(np.array(REST) - q)) > 1.0:
            self.start = (REST, old.get("clear_z", 200.0))
            self.over = float(old.get("over", 0.0))
            self.box = old.get("box", False) or bool(max(flange[1, 3], self.robot.posx()[1]) > SIDE_Y)
        else:
            START.unlink(missing_ok=True)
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
            if self.box and p[1] > SIDE_Y:
                there = first is not None and (first @ v)[1] > SIDE_Y      # already over there: at least not lower
                if p[0] < BOX_X:
                    return f"{name} over the things beside the box"
                if p[2] < (min(SIDE_Z + self.over, (first @ v)[2] - 1) if there else SIDE_Z + self.over):
                    return f"{name} too low over the box (z {p[2]:.0f})"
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
        over = P[:, 1] > SIDE_Y
        side = 999.0 if not self.box or not over.any() else -999.0 if P[over, 0].min() < BOX_X else float((P[:, 2] - R)[over].min() - SIDE_FREE - self.over)
        return {"box": side, "webcam": float((d - R).min() - WEBCAM_R), "table": float((P[:, 2] - R)[out].min(initial=999.0)),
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
            need = {"box": 0.0, "webcam": GAP, "table": 40.0, "wall": WALL_GAP, "user": 0.0}
            for name, d in self.body(q, T).items():       # already closer at the start: at least not worse
                if d < min(need[name], free0[name] - 1):
                    return f"arm too close to the {name} ({d:.0f} mm)"
        return None

    def hand_way(self, stops):
        """Points of gripper and camera while the arm goes over these joint targets: (steps, points, 3)"""
        out = []
        for a, b in zip(stops, stops[1:]):
            for f in np.linspace(0, 1, 25):
                T = self.arm.frames(np.array(a) + (np.array(b) - np.array(a)) * f)[1] @ self.turned
                out.append(HAND @ T[:3, :3].T + T[:3, 3])
        return np.array(out)

    def free(self, now, goal, clear_z, known, detours):
        """(joint targets, None) of the first way that is free, or (None, reason). Seen things first: that needs no controller."""
        why, near = None, None
        middle = (np.array(now) + goal) / 2
        # wrist first, then the arm: beside the webcam it keeps 100 mm where the other ways keep 80 or less (MSI, 2026-12-29 20:30)
        ways = [[goal]] + ([[RAISED, goal], [[*now[:3], *goal[3:]], goal]] if detours != "none" else [])
        if detours == "all":
            ways += [[(middle + [0, *lift, 0, 0, 0]).tolist(), goal] for lift in LIFTS]
        for stops in ways:
            whole = [now, *stops]
            at = None if self.force else self.seen.near(self.hand_way(whole), known)
            if at is not None and near is not None:       # one way that only a seen thing blocks is enough to ask about
                continue
            bad = next((x for x in (self.way(a, b, clear_z) for a, b in zip(whole, whole[1:])) if x), None)
            if bad is None and at is None:
                return stops, None
            near = at if bad is None else near
            why = why or bad
        return None, Near(near) if near is not None else Stop("way there: " + (why or "?"))

    def route(self, goal, clear_z, seen=True):
        """Joint targets to a known pose: straight, or with a detour. Every part is checked before the first move."""
        old, self.force = self.force, self.force or not seen
        try:
            stops, why = self.free(self.robot.posj(), goal, clear_z, True, "all" if seen else "raised")
        finally:
            self.force = old
        if stops is None:
            raise why
        return stops

    def snap(self):
        """Remember what stands in front of the camera now (arm at rest). Without a camera picture the old knowledge stays."""
        asked, end = time.time(), time.time() + 1.5
        while time.time() < end:
            d, k = self.last.get("d"), self.last.get("k")
            if d is not None and k is not None and d.header.stamp.sec + d.header.stamp.nanosec / 1e9 > asked - 0.1:
                return self.remember(bytes(d.data)[12:], k, ss.pose_matrix(self.robot.posx()) @ self.X)
            rclpy.spin_once(self.robot.node, timeout_sec=0.05)

    def remember(self, png, k, T):
        depth = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        if depth is not None:
            self.seen.add(depth, list(map(float, k.k)), T)

    def told_free(self, stops):
        """The person looked and said the way is free: do not ask about the same things again on the way back."""
        if self.force:
            self.seen.forget(self.hand_way([self.robot.posj(), *stops]))

    def plan(self, surface, point, clear_z):
        """[(joints, TCP pose)] of the way to the best view of the point; Stop with the reason when there is none."""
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
        near = None
        for detours in ("raised" if self.box else "none", "all"):
            for _, j, pose in sorted(good, key=lambda g: g[0])[:6]:
                stops, bad = self.free(now, j, clear_z, False, detours)
                if stops:
                    return [(q, self.robot.fkin(q)) for q in stops[:-1]] + [(j, pose)]
                if isinstance(bad, Near):
                    near = near or bad
                else:
                    no(str(bad).split(" (")[0])
            if near is None:                              # lifting only helps against seen things
                break
        raise near or Stop("no safe view: " + (max(why, key=why.get) if why else "?"))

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
                        self.remember(bytes(d.data)[12:], k, T)
                        out["depth"] = str(SHOT_DEPTH)
                        break
                    rclpy.spin_once(self.robot.node, timeout_sec=0.05)
                return out
        raise Stop("no camera picture")

    def go(self, joints, pose, last=True):
        """last: False = more follows at once, so it still counts as moving and any key still stops it."""
        self.robot.untouched()                            # still where the way was planned from?
        self.robot.check_ready(0.1)                       # this node has been listening all along
        ss.sound("ready")
        turn = float(np.max(np.abs(np.array(joints) - self.robot.posj())))
        say(state="moving", seconds=turn / self.jvel + 2)
        self.robot.move(pose, 20.0, 10.0, joints=joints, jvel=self.jvel, at_rest=(lambda: say(state="settling")) if last else None)

    def leave(self, clear):
        """Just before the first move away: where "back" goes, also after a restart."""
        if self.start is None:
            self.start = (REST, clear)
        START.write_text(json.dumps(dict(joints=list(map(float, self.start[0])), clear_z=self.start[1], box=self.box, over=self.over)))

    def survey(self, c, clear):
        """The box: nobody is asked what stands on it. First a photo from over the table: how high are the things there, and what does the
        gaze meet? Then nearer to that, over the highest thing. When that is not possible, the first photo is the answer."""
        self.out = []
        if np.max(np.abs(np.array(OVERLOOK) - self.robot.posj())) > 1.0:
            stops = self.route(OVERLOOK, clear)
            self.told_free(stops)
            self.leave(clear)
            for i, q in enumerate(stops):
                self.go(q, self.robot.fkin(q), i == len(stops) - 1)
        shot = self.picture()
        say(state="planning", step="survey")
        depth = cv2.imread(shot["depth"], cv2.IMREAD_UNCHANGED) if shot.get("depth") else None
        if depth is None:
            return say(state="arrived", far="no depth picture", **shot)
        K, T = np.array(shot["K"]).reshape(3, 3), np.array(shot["T_base_camera"])
        high, glass, seen = gaze_ray.highest(depth, K, T)
        eye = np.array(c["eye"], float)
        hit = gaze_ray.meets(depth, K, T, eye, np.array(c["way"], float))
        if hit is not None and not (SIDE_Y < hit[1] < 820 and hit[2] > 30):
            hit = None                                    # past the box: the wall, the room
        over = max(0.0, max(high, glass) + SIDE_ROOM - SIDE_Z)
        found = dict(high=round(high), glass=round(glass), seen=round(seen, 2), hit=None if hit is None else hit.round().tolist())
        why = ("the gaze meets nothing" if hit is None else "space over the box not all seen" if seen < 0.97 else
               f"things {max(high, glass):.0f} mm high" if over > MOST_OVER else None)
        stops = None
        if why is None:
            before, self.over = self.over, max(over, self.over)
            try:
                stops = self.plan("box", hit, clear)
            except Stop as e:
                why, self.over = str(e), before
        if stops is None:
            return say(state="arrived", far=why, **found, **shot)
        self.leave(clear)
        self.out = [list(map(float, self.robot.posj()))] + [list(q) for q, _ in stops[:-1]]
        say(state="planning", step="nearer", over=round(self.over), **found)
        for i, (joints, pose) in enumerate(stops):
            self.go(joints, pose, i == len(stops) - 1)
        say(state="arrived", **found, **self.picture())

    def home(self, joints, clear):
        """The way home; from the box, when seen things are near every way: back the way it came, if nothing new stands there."""
        try:
            return self.route(joints, clear)
        except Near:
            for i in range(len(self.out)):
                stops = self.out[i:][::-1]
                whole = [self.robot.posj(), *stops]
                if self.seen.near(self.hand_way(whole), True) is None and not any(self.way(a, b, clear) for a, b in zip(whole, whole[1:])):
                    rest, why = self.free(stops[-1], joints, clear, True, "all")
                    if rest:
                        return stops + rest
            raise

    def do(self, c):
        self.force = bool(c.get("force"))
        if c["cmd"] == "look":
            self.robot.check_ready(0.1)
            say(state="planning")
            self.snap()
            clear = max(200.0, float(c.get("clear_z", 0)))
            self.box = c["surface"] == "box" or self.box and self.start is not None
            if c["surface"] == "box":
                return self.survey(c, clear)
            stops = self.plan(c["surface"], c["point"], clear)
            self.told_free([q for q, _ in stops])
            if self.start is None:
                self.leave(clear)
            for i, (joints, pose) in enumerate(stops):
                self.go(joints, pose, i == len(stops) - 1)
            say(state="arrived", **self.picture())
        elif c["cmd"] == "lens":
            self.robot.check_ready(0.1)
            say(state="planning")
            clear = max(200.0, float(c.get("clear_z", 0)))
            self.box = self.box and self.start is not None
            stops = self.route(LENS[c["name"]], clear, seen=False)      # known poses, tried many times; nobody at the keys to ask
            if self.start is None:
                self.leave(clear)
            for i, joints in enumerate(stops):
                self.go(joints, self.robot.fkin(joints), i == len(stops) - 1)
            say(state="arrived", name=c["name"], lens=(ss.pose_matrix(self.robot.posx()) @ self.X)[:3, 3].tolist())
        elif c["cmd"] == "back" and self.start is None:
            say(state="back")                             # it never left
        elif c["cmd"] == "back":
            joints, clear = self.start
            self.robot.check_ready(0.1)                   # the arm may have been jogged meanwhile: plan from where it is
            try:
                # the home pose itself may be up to 60 mm under the wanted height, or it could never return
                clear = max(clear, float(c.get("clear_z", 0)))
                clear = max(clear - 60, min(clear, self.robot.fkin(joints)[2] - 1))
                self.snap()
                stops = self.home(joints, clear)
                self.told_free(stops)
            except Near:
                raise
            except Stop as e:
                raise Stop(str(e).replace("way there", "way back"))
            for i, q in enumerate(stops):
                self.go(q, self.robot.fkin(q), i == len(stops) - 1)
            self.start, self.box, self.over, self.out = None, False, 0.0, []
            START.unlink(missing_ok=True)
            say(state="back")


def check(look):
    """Plan only. Which stickers and table places can be looked at from here?"""
    places = [("wall", n, (WALL_X, y, z)) for n, y, z in (("blue circle", 175, 551), ("red heart", 1, 571), ("yellow circle", -138, 578),
                                                         ("blue heart", 196, 333), ("red star", 5, 369), ("yellow star", -143, 326))]
    places += [("table", f"({x}, {y})", (x, y, 1.0)) for y in (-250, 0, 250) for x in (100, 300, 500, 700, 850)]
    places += [("box", f"({x}, {y})", (x, y, 95.0)) for y in (430, 520, 600, 680, 740) for x in (380, 500, 620, 740, 850)]
    for surface, name, p in places:
        t = time.time()
        try:
            look.box = surface == "box"
            j, pose = look.plan(surface, p, 200.0)[-1]
            turn = np.max(np.abs(np.array(j) - look.robot.posj()))
            now = np.array(look.robot.posj())
            free = [look.body(now + (np.array(j) - now) * f, ss.pose_matrix(look.robot.fkin(list(now + (np.array(j) - now) * f)))) for f in np.linspace(0, 1, 12)]
            print("free mm on the way:", {k: round(min(x[k] for x in free)) for k in free[0]})
            print(f"{surface:5s} {name:14s} ok   {turn:3.0f} deg, {turn / look.jvel + 1:3.0f} s   joints {np.round(j).astype(int).tolist()}"
                  f"  tip {np.round(pose[:3]).astype(int).tolist()}   (planned in {time.time() - t:.1f} s)")
        except Stop as e:
            print(f"{surface:5s} {name:14s} NO   {e}   ({time.time() - t:.1f} s)")


def check_lens(look):
    """Plan only: from here to every lens pose, from each to the next, and to the home pose."""
    now, seen = list(look.robot.posj()), [("here", None)] + list(LENS.items())
    for (a, qa), (b, qb) in zip(seen, seen[1:] + [("home", REST)]):
        look.robot.posj = lambda q=qa or now: list(q)
        try:
            print(f"lens  {a:12s} -> {b:12s} ok   over {len(look.route(qb, 200.0)) - 1} detour")
        except Stop as e:
            print(f"lens  {a:12s} -> {b:12s} NO   {e}")


def halt(look, why, near=None):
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
        say(state="failed", why=why, stopped=stopped, away=look.start is not None, near=near is not None, at=near)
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
            halt(look, str(e) or "stopped by hand", np.round(e.at).tolist() if isinstance(e, Near) else None)
            signal.signal(signal.SIGINT, signal.default_int_handler)
    halt(look, "gaze_live ended")


if __name__ == "__main__":
    main()
