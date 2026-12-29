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
  with --wall (then, about the same pivot, in the BASE frame):
    tilt toward the wall (--wall-dir, 0 = +X) by each of --wall-tilts (30, 45, 60),
    at each tilt turn sideways by --wall-yaws (-25, 0, +25), snake order,
    back through the smaller tilts to the start.
    70 deg toward +X put J5 at 4.8 deg (wrist singularity) in an offline check, so 60 is the default top.

    python3 robot_scan/scan_sweep.py --wall --check     # empty table + wall: check only
    python3 robot_scan/scan_sweep.py --wall --note "empty table + wall"
    python3 robot_scan/scan_sweep.py --check            # compute + check only, no motion
    python3 robot_scan/scan_sweep.py                    # record + move to the end + print the result
    python3 robot_scan/scan_sweep.py --tilt 15 --spin 45 --pivot-back 105 --step

The start pose is wherever the robot is now (or HOME with --home, which joint-moves
there first; with --check it only checks that move): gripper pointing straight down,
tip at least 15 cm above the highest object, gripper closed.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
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
from dsr_msgs2.msg import RobotDisconnection, RobotError  # noqa: E402
from dsr_msgs2.srv import (CheckMotion, GetCurrentPosj, GetCurrentPosx, GetCurrentSolutionSpace,
                           GetCurrentTcp, GetRobotMode, GetRobotState, GetToolForce, Fkin, Ikin, MoveJoint,
                           MoveLine, MoveStop)
try:                                 # the team's messages: only needed while their task executor runs
    from cobot2_msgs.action import ManualMove
    from cobot2_msgs.msg import ArmTelemetry
    from rclpy.action import ActionClient
except ImportError:
    ManualMove = None

# The team's HMI is only a screen: every move it asks for is made by this node, one at a time (its busy lock).
EXECUTOR = "cobot2_task_executor"
TELEMETRY_OLD = 2.0                  # its state (15 Hz) must not be older than this while we move (s)
PREFIX = "/dsr01/dsr_controller2/"
ALARMS = "/dsr01/"                   # the driver publishes "error" and "robot_disconnection" here
HERE = Path(__file__).resolve().parent
SCANS = HERE.parent / "scans"
ALARM_LOG = HERE.parent / "results/robot_alarms.txt"
TCP_NAME = "GripperDA_v2"            # same as the team's pick_lift.py
TCP_LENGTH = 210.0                   # flange -> TCP along tool Z (mm), estimated; set from the pendant
CALIBRATION = Path.home() / "cobot2_ws/src/cobot2/robot_control/resource/T_gripper2camera.npy"
# camera position used only for the safety checks; the refined mount (build_map.py) is ~50 mm closer to the TCP
REFINED = SCANS / "20261224_210933_sweep/map/T_tcp_camera_refined.npy"
AREA_X, AREA_Y = (200, 650), (-350, 350)   # same work area as pick_lift.py (TCP position, mm)
JOINT_LIMIT = [360, 360, 150, 360, 360, 360]  # M0609 URDF limits (deg)
JOINT_MARGIN = 15                    # stay this far from limits (deg)
J5_MIN = 10                          # |J5| below this is the wrist singularity (deg)
MAX_JOINT_CHANGE = 90                # any joint moving more than this from start = suspicious IK (deg)
MAX_PUSH = 15                        # tool force change that stops the sweep (N)
# The box beside the table (+Y): "fill +Y 30" ends at its front edge. From here its whole lid is in the photo, with things
# up to 5 cm high on it (computed with the 2026-12-29 17:28 scan). Tilt toward +Y (deg), pivot moved by (mm, base frame).
BOX_TILT, BOX_SHIFT = 45.0, (150.0, 0.0, 100.0)
HOME = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]  # joints (deg) the scan poses were chosen from (--home)
MOVED = 0.5                          # a joint this far from where we left it = somebody else moved the arm (deg)
LOOP_HZ = 10                         # status checks per second while moving (sequential, one at a time)


class Stop(Exception):
    pass


class Touched(Stop):
    """Somebody else moved or stopped the arm (jog window, HMI, pendant): stay where it is, no way back on our own."""


# names of alarm codes, from the driver's DRFC.h and DRFC.py; other codes are shown as numbers
ALARM_NAMES = {1206: "position out of reach", 3014: "no heartbeat", 3205: "entered a singularity region",
               3206: "left a singularity region", 7060: "collision detected", 9011: "collision detected",
               9012: "safety limit of position", 9015: "safety limit of force"}


# sounds for the person at the webcam: (frequency Hz, seconds) notes, 0 Hz = pause
SOUNDS = {"ready": [(660, 0.18), (0, 0.12), (660, 0.18)],                                  # get ready, robot on its way
          "look": [(990, 0.7)],                                                            # look at the webcam, hold still
          "adjust": [(330, 0.25)],                                                         # move: a camera misses the face
          "done": [(880, 0.12), (0, 0.08), (880, 0.12), (0, 0.08), (880, 0.12)]}           # finished, you can move


def sound(kind):
    """Play a sound without waiting for it. Never stops the scan: no speaker or no aplay just means silence."""
    try:
        path = Path(tempfile.gettempdir()) / f"scan_sound_{os.getuid()}_{kind}.wav"
        rate = 44100
        notes = []
        for hz, sec in [(0, 0.05)] + SOUNDS[kind]:
            t = np.arange(int(rate * sec)) / rate
            fade = np.clip(np.minimum(t, sec - t) / 0.01, 0, 1)
            notes.append(0.6 * np.sin(2 * np.pi * hz * t) * fade)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((np.concatenate(notes) * 32767).astype("<i2").tobytes())
        return subprocess.Popen(["aplay", "-q", str(path)], stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        print(f"(no sound: {e})")
        return None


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
                 Ikin: "motion/ikin", Fkin: "motion/fkin", CheckMotion: "motion/check_motion",
                 MoveLine: "motion/move_line", MoveJoint: "motion/move_joint", MoveStop: "motion/move_stop"}
        self.services = {t: self.node.create_client(t, PREFIX + n) for t, n in names.items()}
        self.moving = False
        self.rest = None            # joints where the arm was left standing
        self.events = None          # file for marker events (set in main)
        self.photos = []            # photo_done markers from scan_record.py
        self.telemetry = None       # (arrival time, newest state of the task executor)
        self.goal = self.result = None      # our move while the task executor makes it for us
        if ManualMove is not None:
            self.node.create_subscription(ArmTelemetry, "/cobot2/telemetry",
                                          lambda m: setattr(self, "telemetry", (time.time(), m)), 1)
            self.manual = ActionClient(self.node, ManualMove, "/cobot2/manual_move")
        self.node.create_subscription(String, "/scan_log/marker", self.on_marker, 50)
        self.alarm = None           # (arrival time, text) of the newest warning or error of the robot
        self.node.create_subscription(RobotError, ALARMS + "error", self.on_alarm, 100)
        self.node.create_subscription(RobotDisconnection, ALARMS + "robot_disconnection",
                                      lambda _: self.keep_alarm(3, "connection to the robot lost"), 10)

    def on_alarm(self, m):
        more = " ".join(t.strip() for t in (m.msg1, m.msg2, m.msg3) if t.strip())
        self.keep_alarm(m.level, f"{ALARM_NAMES.get(m.code, 'code')} [{m.code}] {more}".strip())

    def keep_alarm(self, level, text):
        """Every message goes to the log, with what we were doing; warnings and errors (level 2, 3) stop our move."""
        if level >= 2:
            self.alarm = (time.time(), text)
        try:
            ALARM_LOG.parent.mkdir(exist_ok=True)
            with open(ALARM_LOG, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  level {level}  "
                        f"{'during our move' if self.moving else 'not moving'}  {text}\n")
        except OSError:                                   # a full disk must not stop the stop
            pass

    def check_alarm(self, since):
        """The driver clears a protective stop by itself, so the state alone can miss a collision. Touched: no way back
        on our own after it."""
        if self.alarm and self.alarm[0] >= since:
            raise Touched(f"robot alarm: {self.alarm[1]}")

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

    def fkin(self, joints):
        return list(self.call(Fkin, pos=[float(v) for v in joints], ref=0).conv_posx)

    def check_ready(self, wait=2.0):
        end = time.time() + wait                 # give discovery of the other PCs time
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        names = self.node.get_node_names()
        others = {"robot_control_node", "pick_and_place", "pick_lift"} & set(names)
        double = [n for n in ("dsr_controller2", "controller_manager") if names.count(n) > 1]
        if double:
            raise Stop(f"two robot bringups are running ({', '.join(double)} twice): keep only one")
        if others:
            raise Stop(f"another robot program is running: {', '.join(others)}")
        self.executor_free()
        tcp = self.call(GetCurrentTcp).info
        if tcp != TCP_NAME:
            raise Stop(f"active TCP is '{tcp}', expected '{TCP_NAME}'")
        if self.call(GetRobotMode).robot_mode != 1:
            raise Stop("robot is not in autonomous mode")
        state = self.call(GetRobotState).robot_state
        if state != 1:
            raise Stop(f"robot is not standby (state {state})")
        self.rest = self.posj()

    def untouched(self):
        """Before every move. The jog window may stay open: it does nothing while the arm moves, but a button pressed
        while we stand still (photo, countdown) moves the arm, and our way was checked from where we left it."""
        end = time.time() + 1.5
        while (state := self.call(GetRobotState).robot_state) != 1:
            if state != 2 or time.time() > end:
                raise Touched(f"the arm was moved from outside (state {state})")
            time.sleep(0.1)
        if self.call(GetRobotMode).robot_mode != 1:
            raise Touched("robot is not in autonomous mode (hand guiding was switched on?)")
        if self.rest is not None:
            off = float(np.max(np.abs(np.array(self.posj()) - np.array(self.rest))))
            if off > MOVED:
                raise Touched(f"the arm was moved from outside ({off:.1f} deg from where it stood)")

    def executor_free(self):
        """False: the team's task executor is not running. True: it runs and is free. Stop: we must not move now."""
        n = self.node.get_node_names().count(EXECUTOR)
        if n == 0:
            return False
        if n > 1:
            raise Stop("two task executors are running: keep only one")
        if ManualMove is None:
            raise Stop("the task executor is running but cobot2_msgs is missing here: "
                       "source ~/co_op_2_ws/cobot2/install/setup.bash first")
        asked = time.time()                      # a state from now on; our own last move may just be ending
        while time.time() < asked + 2.0:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if self.telemetry and self.telemetry[0] > asked and not self.telemetry[1].busy:
                break
        if not self.telemetry or self.telemetry[0] <= asked:
            raise Stop("the task executor does not report its state (/cobot2/telemetry)")
        m = self.telemetry[1]
        if m.busy:
            raise Stop(f"the task executor is busy ({m.active_task_id})")
        if m.holding_object:
            raise Stop("the task executor holds an object in the gripper")
        if m.environment != "real":
            raise Stop(f"the task executor is not for the real robot ({m.environment})")
        return True

    def executor_busy(self):
        return bool(self.telemetry and self.telemetry[1].busy and time.time() - self.telemetry[0] < TELEMETRY_OLD)

    def wait(self, future, seconds):
        end = time.time() + seconds
        while not future.done() and time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
        return future.done()

    def send_shared(self, joints, jvel):
        """Let the task executor make the joint move: it is busy meanwhile, so the HMI can not start another one."""
        if not self.manual.wait_for_server(timeout_sec=2.0):
            self.moving = False
            raise Stop("the task executor does not take moves (/cobot2/manual_move)")
        self.result = None
        self.goal = self.manual.send_goal_async(ManualMove.Goal(
            command_type="move_joints", target_joints_deg=[float(v) for v in joints],
            joint_speed_deg_s=float(jvel), force_guard=True))
        if not self.wait(self.goal, 3.0):
            raise Stop("the task executor did not answer")
        if not self.goal.result().accepted:
            self.goal, self.moving = None, False         # not our motion: nothing of ours to stop
            raise Stop("the task executor is busy (it refused the move)")
        self.result = self.goal.result().get_result_async()

    def shared_ok(self):
        """Has the task executor finished our move? Stop when it failed or was stopped from the HMI."""
        if not self.result.done():
            return False
        r = self.result.result().result
        if not r.success:
            self.goal = None                             # it has ended there
            if r.error_code == "BUSY":
                self.moving = False
                raise Stop("the task executor is busy (another move came first)")
            raise Stop(f"the task executor ended the move: {r.error_code} {r.message}")
        return True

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

    def move(self, target, lin, ang, joints=None, jvel=10.0, at_rest=None, watch=None):
        """move_line (or move_joint when joints are given) to target and watch state, force and
        arrival (one call at a time). Either way arrival is judged on the TCP pose. at_rest: called once
        when it stands still at the target, before the last checks. watch(pose): called in every round while it
        moves; it raises Stop when it sees a reason to stop.
        While the team's task executor runs, it makes the joint moves for us. It has no command for our line moves
        (its work area is smaller), so those are sent directly and stop as soon as it gets something to do."""
        running = self.executor_free()
        self.untouched()
        shared = running and joints is not None
        base_force = self.force()
        start = self.posx()
        self.check_alarm(time.time() - 2)                 # one that just came in: do not start
        far, turn = pose_gap(start, target)
        asked = time.time()
        self.moving = True
        if joints is None:
            limit = time.time() + max(far / lin, turn / ang) * 2 + 15
            self.call(MoveLine, pos=[float(v) for v in target], vel=[float(lin), float(ang)],
                      acc=[float(lin), float(ang)], time=0.0, radius=0.0, ref=0, mode=0,
                      blend_type=0, sync_type=1)
        else:
            swing = float(np.max(np.abs(np.array(joints) - np.array(self.posj()))))
            limit = time.time() + swing / jvel * 2 + 15
            if shared:
                limit += 5
                self.send_shared(joints, jvel)
            else:
                self.call(MoveJoint, pos=[float(v) for v in joints], vel=float(jvel), acc=float(jvel),
                          time=0.0, radius=0.0, mode=0, blend_type=0, sync_type=1)
        begin = quiet = time.time()
        last, started = start, not shared
        while True:
            time.sleep(1.0 / LOOP_HZ)
            self.check_alarm(asked)
            state = self.call(GetRobotState).robot_state
            self.check_alarm(asked)                       # says more than the state
            if state not in (1, 2):
                raise Stop(f"robot stopped (state {state}); check the pendant")
            change = float(np.linalg.norm(self.force() - base_force))
            if change > MAX_PUSH:
                raise Stop(f"force changed by {change:.0f} N: something was touched")
            here = self.posx()
            self.check_alarm(asked)
            if watch:
                watch(here)
            busy = self.call(CheckMotion).status != 0
            if running and time.time() - self.telemetry[0] > TELEMETRY_OLD:
                raise Stop("the task executor does not report its state any more")
            if shared:                                   # it reads the robot first, so the motion starts a little later
                started = self.shared_ok() or started or busy or max(pose_gap(here, start)) > 0.2
                if not started and time.time() - begin < 4:
                    quiet = time.time()
            elif self.executor_busy():
                raise Stop(f"the task executor is busy ({self.telemetry[1].active_task_id}): it started during our move")
            if busy or max(pose_gap(here, last)) > 0.2:
                quiet, last = time.time(), here
            elif at_rest and time.time() - begin > 1.2 and max(pose_gap(here, target)) < 1:
                at_rest()
                at_rest = None
            elif time.time() - quiet > 0.7 and time.time() - begin > 1.2:
                left, twist = pose_gap(here, target)
                if left < 2 and twist < 1:
                    if shared:
                        self.wait(self.result, 3.0)
                        if not self.shared_ok():
                            raise Stop("the task executor did not end the move")
                        self.goal = None
                    self.moving = False
                    self.rest = self.posj()
                    return
                raise Touched(f"stopped {left:.0f} mm / {twist:.1f} deg short of the target")
            if time.time() > limit:
                raise Stop("move took too long")

    def stop(self):
        if self.goal is not None:
            self.stop_shared()
        self.call(MoveStop, stop_mode=2)
        # A button on the HMI during our direct move: its own move may come out just after our stop. Two people want
        # different things then, so everything stops: repeat until the executor has given up as well.
        end = time.time() + 4.0
        while self.executor_busy():
            if time.time() > end:
                raise Stop("the task executor did not confirm the stop")
            self.call(MoveStop, stop_mode=2)
            for _ in range(4):
                rclpy.spin_once(self.node, timeout_sec=0.05)
        self.moving = False

    def stop_shared(self):
        """Stop the move the task executor makes for us. One stop command is not enough: it may arrive just before the
        executor sends its move. So cancel there and repeat the stop until the executor says that the move has ended."""
        end, cancelled = time.time() + 4.0, False
        while time.time() < end:
            try:
                self.call(MoveStop, timeout=1.0, stop_mode=2)
            except Stop:
                pass                                     # again below; the last one, in stop(), must work
            if self.goal.done():
                handle = self.goal.result()
                if not handle.accepted:
                    self.goal = None
                    return
                self.result = self.result or handle.get_result_async()
                if not cancelled:
                    handle.cancel_goal_async()
                    cancelled = True
                if self.wait(self.result, 0.2):
                    self.goal = None
                    return
            else:
                self.wait(self.goal, 0.2)
        if not self.telemetry or time.time() - self.telemetry[0] > TELEMETRY_OLD:
            self.goal = None                             # it is gone, nothing can follow: the direct stop is enough
            return
        raise Stop("the task executor did not confirm the stop")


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


def wall_rotations(tilts, yaws, direction):
    """Rotations (BASE frame, about the pivot) that turn the downward camera toward a wall.

    A tilt of t degrees toward base heading h (0 = +X) is a rotation about the horizontal axis
    (sin h, -cos h, 0). Rows are visited as a snake so neighbouring poses differ by one step,
    and the way back goes through the smaller tilts, because move_line keeps the pivot fixed only
    at the end points of a move.
    """
    out = []
    for i, t in enumerate(tilts):
        row = yaws if i % 2 == 0 else yaws[::-1]
        for y in row:
            h = math.radians(direction + y)
            axis = np.array([math.sin(h), -math.cos(h), 0.0])
            out.append((f"wall {t:g} @ {y:+g}", Rotation.from_rotvec(axis * math.radians(t))))
    for t in tilts[-2::-1]:
        h = math.radians(direction)
        out.append((f"wall back {t:g}", Rotation.from_rotvec(np.array([math.sin(h), -math.cos(h), 0.0]) * math.radians(t))))
    out.append(("back to start", Rotation.identity()))
    return out


def fill_rotations(args):
    """Base-frame tilts about the pivot that look back beside the robot base (-Y) and at the +Y corner,
    the table parts the downward sweep never sees. Same construction as the wall rows."""
    out = [(lab.replace("wall", "fill"), rot) for lab, rot in
           wall_rotations(args.fill_tilts, args.fill_yaws, args.fill_dir)]
    out += [(lab.replace("wall", "fill +Y"), rot) for lab, rot in wall_rotations([args.fill_plus_y], [0.0], 90.0)
            if lab.startswith("wall")]
    out.append(("back to start", Rotation.identity()))
    return out


def look_joints(args):
    """Joint targets with the arm raised and the camera facing forward (about 80 cm above the table,
    pitched -11 deg). J1 sets the heading; J5 stays at 70 deg, far from the wrist singularity."""
    j2, j3, j5 = args.look_arm
    out = [(f"look {h:+g}", [h, j2, j3, 0.0, j5, 0.0]) for h in args.look_heads]
    if args.user_pose:
        out.append(("look user", list(args.user_pose)))
    return out


def base_tilt(tilt, heading):
    """Base-frame rotation about the pivot tilting the downward camera by `tilt` toward `heading` (deg)."""
    h = math.radians(heading)
    return Rotation.from_rotvec(np.array([math.sin(h), -math.cos(h), 0.0]) * math.radians(tilt))


def quick_steps(args, groups=("table", "fill", "wall", "look", "user")):
    """The photo poses of the chosen groups in one stroke: every pose once, no stop without a photo, back to the start
    only at the end (plan() adds that). (group, label, rotation or (rotation, pivot shift) or joints, photo)
    Poses: chosen from two full scans (20261228_075521 and _082620), they see 99% of what all 44 poses saw, plus "box".
    Order: the shortest one whose direct ways stay 200 mm above the table, with the user last (2026-12-29). Do not change
    it by hand: "wall 60 @ +25" <-> "wall 60 @ -25" dips to 143 mm, "wall 60 @ +25" <-> "fill 50 @ +30" to 132 mm."""
    d = 15.0 / math.sqrt(2)
    j2, j3, j5 = args.look_arm
    fd, wd = args.fill_dir, args.wall_dir
    right = ("wall", "wall 60 @ -25", base_tilt(60, wd - 25), True)
    left = ("wall", "wall 60 @ +25", base_tilt(60, wd + 25), True)
    look = [("look", "look +20", [20.0, j2, j3, 0.0, j5, 0.0], True),
            ("look", "look -10", [-10.0, j2, j3, 0.0, j5, 0.0], True)]
    if "table" in groups:
        steps = [right,
                 ("fill", "fill 50 @ +30", base_tilt(50, fd + 30), True),
                 ("fill", "fill 35 @ +30", base_tilt(35, fd + 30), True),
                 ("fill", "fill 35 @ +0", base_tilt(35, fd), True),
                 ("fill", "fill 35 @ -30", base_tilt(35, fd - 30), True),
                 ("table", "tilt y +15", Rotation.from_euler("y", 15, degrees=True), True),
                 ("table", f"diagonal {-d:+.1f}/{d:+.1f}", Rotation.from_euler("xy", [-d, d], degrees=True), True),
                 ("fill", "fill +Y 30", base_tilt(args.fill_plus_y, 90.0), True),
                 left,
                 ("fill", "box", (base_tilt(BOX_TILT, 90.0), BOX_SHIFT), True),
                 *look]
    else:                                                # without the table rows: the look rows lie between the two wall rows
        steps = [right, *look, left]
    if args.user_pose:
        steps.append(("user", "look user", list(args.user_pose), True))
    return [("look" if g == "user" else g, *rest) for g, *rest in steps if g in groups]


def fast_steps(args):
    """Per-session check in about 30 s: one high pose that sees almost the whole table and the whole wall,
    one pose that sees the table beside the base on the -Y side, and the user / webcam pose. Chosen offline
    (URDF + 1280x720 colour view): together about 100 % of the table and wall. Joint targets only."""
    steps = [("look", "overview", list(args.overview_pose), True),
             ("look", "overview -Y", list(args.overview_side_pose), True)]
    if args.user_pose:
        steps.append(("look", "look user", list(args.user_pose), True))
    return steps


# --parts: the --quick rows each calibration needs. The table needs the wall rows too: without them only 67 % of the
# table is seen, with them 97 %; the wall needs the raised look rows (24 -> 46 %, same as all rows). 2026-12-28 photos.
PARTS = {"table": ("table", "fill", "wall"), "wall": ("wall", "look"), "webcam": ("user",)}


def part_steps(args):
    """The --quick rows of the chosen --parts, each row once."""
    want = {g for p in args.parts for g in PARTS[p]}
    if "webcam" in args.parts and not args.user_pose:
        raise Stop("--parts webcam needs --user-pose")
    return quick_steps(args, want)


def plan(robot, args, start=None):
    """start = (TCP pose, joints, solution space) plans from there instead of from where the robot is now."""
    now = start[0] if start else robot.posx()
    T0 = pose_matrix(now)
    if T0[2, 2] > -math.cos(math.radians(10)):
        raise Stop("gripper is not pointing straight down (within 10 deg); move to a ready pose first")
    j0 = list(start[1]) if start else robot.posj()
    sol = start[2] if start else robot.call(GetCurrentSolutionSpace).sol_space
    pivot_local = np.array([0, 0, -args.pivot_back, 1.0])
    pivot = T0 @ pivot_local
    flange_local = np.array([0, 0, -args.tcp_length, 1.0])
    cam_file = REFINED if REFINED.is_file() else CALIBRATION
    cam = np.load(cam_file, allow_pickle=False) if cam_file.is_file() else None
    cam_local = cam[:, 3] if cam is not None else None

    def points(T):
        p = {"tip": T[:3, 3], "flange": (T @ flange_local)[:3]}
        if cam_local is not None:
            p["camera"] = (T @ cam_local)[:3]
        return p

    start_pts = points(T0)
    rows, problems = [], []
    prev_j = list(j0)
    if args.parts:
        steps = part_steps(args)
    elif args.fast:
        steps = fast_steps(args)
    elif args.quick:
        steps = quick_steps(args)
    else:
        steps = [("table", label, rot, True) for label, rot in sweep_rotations(args.tilt, args.spin)]
        if args.fill:
            steps += [("fill", label, rot, True) for label, rot in fill_rotations(args)]
        if args.wall:
            steps += [("wall", label, rot, True)
                      for label, rot in wall_rotations(args.wall_tilts, args.wall_yaws, args.wall_dir)]
        if args.look:
            steps += [("look", label, q, True) for label, q in look_joints(args)]
    stroke = bool(args.parts or args.quick and not args.fast)     # quick_steps(): long ways between the poses, so joint moves
    if stroke or any(g == "look" for g, *_ in steps):
        steps.append(("look", "back to start", list(j0), False))
    for group, label, rot, take_photo in steps:
        given = None
        if group == "look":
            # joint targets: the pose comes from the controller's forward kinematics, no IK needed
            given = [float(v) for v in rot]
            T = pose_matrix(robot.fkin(given))
        else:
            # table rows turn in the tool frame, fill/wall rows in the base frame (all about the pivot)
            rot, shift = rot if isinstance(rot, tuple) else (rot, (0.0, 0.0, 0.0))
            R = T0[:3, :3] @ rot.as_matrix() if group == "table" else rot.as_matrix() @ T0[:3, :3]
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = pivot[:3] + shift - R @ pivot_local[:3]
        pose = matrix_pose(T)
        pts = points(T)
        bad = []
        if group != "look" and not (AREA_X[0] < pose[0] < AREA_X[1] and AREA_Y[0] < pose[1] < AREA_Y[1]):
            bad.append("TCP outside work area")
        for name, p in pts.items():
            if group == "table" and p[2] < start_pts[name][2] - args.max_drop:
                bad.append(f"{name} drops {start_pts[name][2] - p[2]:.0f} mm")
            if p[2] < args.min_z:
                bad.append(f"{name} at z {p[2]:.0f} mm (min {args.min_z:g})")
            if args.wall_x is not None and p[0] > args.wall_x - args.wall_clear:
                bad.append(f"{name} at x {p[0]:.0f} mm, closer than {args.wall_clear:g} mm to the wall")
            if args.keep_y is not None and p[1] < args.keep_y:
                bad.append(f"{name} at y {p[1]:.0f} mm, past --keep-y {args.keep_y:g} (user side)")
        if given is not None:
            j = given
        else:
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
        joint_move = stroke or group == "look" or (group in ("wall", "fill") and not args.wall_line)
        along = list(pts.values())
        if joint_move and j is not None:
            # a joint move follows a curve in space: check points along it with the controller's FK
            for f in np.linspace(0, 1, args.path_checks + 2)[1:-1]:
                q = [a + (b - a) * f for a, b in zip(prev_j, j)]
                mid = points(pose_matrix(robot.fkin(q)))
                along += list(mid.values())
                for name, m in mid.items():
                    if m[2] < args.min_z:
                        bad.append(f"path: {name} at z {m[2]:.0f} mm")
                    if args.wall_x is not None and m[0] > args.wall_x - args.wall_clear:
                        bad.append(f"path: {name} at x {m[0]:.0f} mm")
                    if args.keep_y is not None and m[1] < args.keep_y:
                        bad.append(f"path: {name} at y {m[1]:.0f} mm (user side)")
        if j is not None:
            prev_j = list(j)
        move = {k: float(np.linalg.norm(pts[k] - start_pts[k])) for k in pts}
        bad = list(dict.fromkeys(bad))                                # same warning once per row
        rows.append(dict(group=group, label=label, pose=pose, joints=j, swing=move, problems=bad,
                         joint_move=joint_move, photo=take_photo,
                         lowest_z=float(min(q[2] for q in along)), max_x=float(max(q[0] for q in along))))
        problems += [f"{label}: {b}" for b in bad]
    return dict(start=now, start_joints=j0, sol_space=sol, pivot=list(pivot[:3]), rows=rows, problems=problems,
                camera_mount=str(cam_file))


def return_after_stop(robot, args, session):
    """After a STOP: joint move back to this sweep's start pose (same checks as --go-start, 3 s countdown so the
    person at the emergency stop can cancel). If the robot does not answer, say how to do it by hand."""
    for attempt in range(3):
        try:
            now = robot.posj()
            break
        except Stop:
            print(f"robot not answering, retry in 3 s ({attempt + 1}/3)")
            time.sleep(3.0)
    else:
        print("the robot does not answer: when it is back, run "
              "python3 robot_scan/scan_sweep.py --go-start last --check, then without --check (or use the pendant)")
        return
    start_j = json.loads((session / "sweep_plan.json").read_text())["start_joints"]
    if np.max(np.abs(np.array(now) - np.array(start_j))) < 0.5:
        print("still at the start pose: nothing to return")
        return
    print("\nreturning to the start pose (Ctrl+C to cancel)")
    saved = args.go_start
    args.go_start = str(session)
    try:
        go_start(robot, args, session)
        print("back at the start pose")
    except (Stop, KeyboardInterrupt) as e:
        halt(robot)
        print(f"did not return ({e}): use python3 robot_scan/scan_sweep.py --go-start last, or the pendant")
    finally:
        args.go_start = saved


def home_state(robot):
    """(TCP pose, joints, solution space) at HOME, computed by the controller without moving."""
    pose = robot.fkin(HOME)
    for sol in range(8):
        try:
            j = robot.ikin(pose, sol)
        except Stop:
            continue
        if np.max(np.abs(np.array(j) - np.array(HOME))) < 1.0:
            return pose, list(HOME), sol
    raise Stop("no solution space gives the home joints back; nothing moved")


def go_home(robot, args):
    """--home: joint move to HOME before the scan. The way there AND the whole scan from HOME are checked first,
    so the robot does not move at all when either has a problem. Returns the plan made from HOME, or None when the
    robot already is at HOME. Objects on the table are not known here: only floor, wall and user side are checked."""
    now = robot.posj()
    swing = float(np.max(np.abs(np.array(HOME) - np.array(now))))
    if swing < 0.5:
        print("--home: already at the home pose")
        return None
    state = home_state(robot)
    cam_file = REFINED if REFINED.is_file() else CALIBRATION
    local = {"tip": np.array([0, 0, 0, 1.0]), "flange": np.array([0, 0, -args.tcp_length, 1.0])}
    if cam_file.is_file():
        local["camera"] = np.load(cam_file, allow_pickle=False)[:, 3]
    bad, low, far, first = [], 1e9, -1e9, {}
    if swing > MAX_JOINT_CHANGE:
        bad.append(f"a joint would turn {swing:.0f} deg (max {MAX_JOINT_CHANGE})")
    for f in np.linspace(0, 1, max(17, int(math.ceil(swing / 3)) + 1)):
        T = pose_matrix(robot.fkin([a + (b - a) * f for a, b in zip(now, HOME)]))
        for name, v in local.items():
            pt = (T @ v)[:3]
            first.setdefault(name, pt)
            low, far = min(low, pt[2]), max(far, pt[0])
            if pt[2] < args.min_z:
                bad.append(f"{name} below z {args.min_z:g} mm on the way")
            if args.wall_x is not None and pt[0] > args.wall_x - args.wall_clear:
                bad.append(f"{name} closer than {args.wall_clear:g} mm to the wall on the way")
            if args.keep_y is not None and pt[1] < min(args.keep_y, first[name][1] - 1.0):
                bad.append(f"{name} past --keep-y {args.keep_y:g} (user side) on the way")
    print(f"--home: joints {np.round(now, 1).tolist()} -> {HOME}")
    print(f"  largest joint change {swing:.1f} deg (about {swing / args.jvel + 1:.0f} s); "
          f"on the way lowest point {low:.0f} mm, furthest +X {far:.0f} mm")
    if bad:
        raise Stop("home move: " + "; ".join(dict.fromkeys(bad)) + ". Nothing moved; use the pendant")
    p = plan(robot, args, start=state)
    if p["problems"]:
        show(p, args)
        raise Stop(f"{len(p['problems'])} problem(s) in the scan from home; nothing moved")
    print("  way home and the scan from there: ok")
    if args.check:
        return p
    if args.confirm:
        ask("\nHold the emergency stop. Move to the home pose now?")
    else:
        for t in range(int(math.ceil(args.countdown)), 0, -1):
            print(f"moving HOME in {t} s  (Ctrl+C to cancel, hold the emergency stop)")
            time.sleep(1.0)
    robot.mark(event="go_home", target=state[0], joints=HOME)
    robot.move(state[0], args.lin, args.ang, joints=HOME, jvel=args.jvel)
    print("at the home pose")
    return p


def go_start(robot, args, session):
    """Joint move back to the start pose of an earlier sweep (e.g. after a STOP left the robot tilted)."""
    if args.go_start == "last":
        plans = sorted(f for f in SCANS.glob("*_sweep/sweep_plan.json") if f.parent != session)
        if not plans:
            raise Stop("no earlier sweep_plan.json under scans/")
        src = plans[-1]
    else:
        src = Path(args.go_start)
        src = src / "sweep_plan.json" if src.is_dir() else src
    old = json.loads(src.read_text())
    target_j, target = old["start_joints"], old["start"]
    now_j = robot.posj()
    for _ in range(20):                                  # right after a stop the arm may still be slowing down
        time.sleep(0.15)
        before, now_j = now_j, robot.posj()
        if np.max(np.abs(np.array(now_j) - np.array(before))) < 0.05:
            break
    robot.rest = now_j                                   # the way is checked from here
    cam_file = REFINED if REFINED.is_file() else CALIBRATION
    cam = np.load(cam_file, allow_pickle=False) if cam_file.is_file() else None
    local = {"tip": np.array([0, 0, 0, 1.0]), "flange": np.array([0, 0, -args.tcp_length, 1.0])}
    if cam is not None:
        local["camera"] = cam[:, 3]
    print(f"go back to the start pose of {src.parent.name}")
    print(f"  now    joints {np.round(now_j, 1).tolist()}")
    print(f"  target joints {np.round(target_j, 1).tolist()}  TCP {np.round(target, 1).tolist()}")
    bad, low, far = [], 1e9, -1e9
    for f in np.linspace(0, 1, 17):
        q = [a + (b - a) * f for a, b in zip(now_j, target_j)]
        T = pose_matrix(robot.fkin(q))
        for name, v in local.items():
            pt = (T @ v)[:3]
            low, far = min(low, pt[2]), max(far, pt[0])
            if pt[2] < args.min_z:
                bad.append(f"{name} at z {pt[2]:.0f} mm on the way")
            if args.wall_x is not None and pt[0] > args.wall_x - args.wall_clear:
                bad.append(f"{name} at x {pt[0]:.0f} mm on the way")
    swing = float(np.max(np.abs(np.array(target_j) - np.array(now_j))))
    print(f"  largest joint change {swing:.1f} deg ({swing / args.jvel:.0f} s at {args.jvel:g} deg/s); "
          f"on the way lowest point {low:.0f} mm, furthest +X {far:.0f} mm")
    bad = list(dict.fromkeys(bad))
    if bad:
        raise Stop("; ".join(bad) + ". Nothing moved; use the pendant")
    if args.check:
        print("check only: the robot did not move.")
        return
    for t in range(int(math.ceil(args.countdown)), 0, -1):
        print(f"moving in {t} s  (Ctrl+C to cancel, hold the emergency stop)")
        time.sleep(1.0)
    robot.mark(event="go_start", target=target, joints=target_j, source_plan=str(src))
    robot.move(target, args.lin, args.ang, joints=target_j, jvel=args.jvel)
    gap = pose_gap(robot.posx(), target)
    print(f"back at the start pose ({gap[0]:.1f} mm, {gap[1]:.2f} deg)")


def show(p, args):
    print(f"start TCP {np.round(p['start'], 1).tolist()}  pivot {np.round(p['pivot'], 1).tolist()} "
          f"({args.pivot_back:g} mm behind TCP)")
    print(f"camera position for the checks from {p.get('camera_mount')}")
    print("move: L = move_line (TCP straight), J = move_joint (fill, wall, look and all --quick / --parts rows; avoids the controller's singularity stop);")
    print("      low z / max x of J rows include points along the joint path")
    print(f"{'step':22s} m {'tip mm':>7s} {'camera mm':>9s} {'flange mm':>9s} {'low z':>6s} {'max x':>6s}  joints (deg)")
    for r in p["rows"]:
        s = r["swing"]
        j = " ".join(f"{q:6.1f}" for q in r["joints"]) if r["joints"] else "-"
        flag = "  <- " + "; ".join(r["problems"]) if r["problems"] else ""
        name = r['label'] + ("" if r.get("photo", True) else " (pass)")
        print(f"{name:22s} {'J' if r.get('joint_move') else 'L'} {s['tip']:7.0f} {s.get('camera', float('nan')):9.0f} {s['flange']:9.0f} "
              f"{r['lowest_z']:6.0f} {r['max_x']:6.0f}  {j}{flag}")
    print(f"furthest point toward +X: {max(r['max_x'] for r in p['rows']):.0f} mm, lowest point: "
          f"{min(r['lowest_z'] for r in p['rows']):.0f} mm (the wall must be further than that)")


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
            why = [l.split("ERROR:", 1)[1].strip() for l in
                   (session / "recorder_console.log").read_text(errors="ignore").splitlines() if "ERROR:" in l]
            raise Stop((why[-1] + "; restart the camera. " if why else "") + "recorder exited; see recorder_console.log")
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


class FaceCheck:
    """At 'look user' the robot waits here until BOTH cameras see the whole face; the person moves, not the robot."""

    def __init__(self, session):
        self.folder, self.words, self.proc = session / "face", [], None
        self.folder.mkdir(exist_ok=True)
        try:
            self.proc = subprocess.Popen([str(HERE.parent / ".venv/bin/python"), str(HERE / "face_check.py"), str(self.folder)],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True,
                                         stderr=open(self.folder / "face_check.log", "w"))
            threading.Thread(target=self.read, daemon=True).start()
        except OSError as e:
            print(f"(no face check: {e})")

    def read(self):
        for line in self.proc.stdout:
            self.words.append(line.strip())

    def wait(self, robot, posx, timeout, need=4):
        """True = both cameras see the face, False = not within the time, None = the check itself does not work."""
        if self.proc is None:
            return None
        end = time.time() + 20
        while "ready" not in self.words:
            if self.proc.poll() is not None or time.time() > end:
                print("   face check does not work (see face/face_check.log); taking the photos without it")
                return None
            time.sleep(0.05)
        robot.mark(event="face_on")
        try:
            self.proc.stdin.write("start " + ",".join(f"{v:.3f}" for v in posx) + "\n")
            self.proc.stdin.flush()
            start, seen, shown, beep = time.time(), 1, None, time.time()
            while time.time() - start < timeout:
                if self.proc.poll() is not None:
                    print("   face check stopped (see face/face_check.log); taking the photos without it")
                    return None
                new = self.words[seen:]
                if new:
                    if new[-1] != shown and (new[-1] != "ok" or shown is None):
                        shown = new[-1]
                        print(f"   face check: {shown}")
                    if len(self.words) > need and all(w == "ok" for w in self.words[-need:]):
                        print("   face check: ok")
                        return True
                    if new[-1] != "ok" and time.time() - beep > 3.0:
                        beep = time.time()
                        sound("adjust")
                time.sleep(0.05)
            print(f"   face check: FAILED, the face was not in both cameras within {timeout:g} s; no photos of the user")
            (self.folder / "failed.txt").write_text(shown or "no-image")
            return False
        except OSError:
            return None
        finally:
            robot.mark(event="face_off")

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


def make_mosaic(session, pictures=True, webcam=True):
    """Stitched table / wall pictures from the still photos (photo_mosaic.py, a few seconds), then the webcam pose."""
    if pictures:
        make_pictures(session)
    if webcam:
        find_webcam_pose(session)
    if pictures:
        make_scene(session)


def make_pictures(session):
    py = HERE.parent / ".venv-map" / "bin" / "python"
    if not py.exists() or not (session / "snaps").is_dir():
        print("(no mosaic: .venv-map or photos missing)")
        return
    print("\nmaking table / wall pictures ...")
    r = subprocess.run([str(py), str(HERE / "photo_mosaic.py"), str(session)], capture_output=True, text=True)
    for line in (r.stdout + r.stderr).splitlines():
        if "Warning" not in line and line.strip():
            print("  " + line)
    if (session / "mosaic" / "table.png").exists():
        print(f"  table picture: {session / 'mosaic' / 'table.png'}")
    if (session / "mosaic" / "wall.png").exists():
        print(f"  wall picture:  {session / 'mosaic' / 'wall.png'}")


def make_scene(session):
    """The picture of the workspace for the screen (scene_map.py). For looking only: nothing else depends on it."""
    py = HERE.parent / ".venv-map" / "bin" / "python"
    if py.exists() and (session / "mosaic" / "table_raw.png").exists():
        print("\nmaking the picture for the screen ...")
        try:
            r = subprocess.run([str(py), str(HERE / "scene_map.py"), str(session)], capture_output=True, text=True, timeout=120)
            print("  " + (r.stdout.strip() if r.returncode == 0 else "failed: " + (r.stderr.strip().splitlines() or ["?"])[-1]))
        except subprocess.TimeoutExpired:
            print("  failed: took too long")


def find_webcam_pose(session):
    py2 = HERE.parent / ".venv" / "bin" / "python"           # mediapipe lives in the eye-tracking venv
    if py2.exists() and any((session / "snaps").glob("*/webcam.png")):
        print("\nfinding the webcam pose from the face (webcam_calib.py) ...")
        r = subprocess.run([str(py2), str(HERE / "webcam_calib.py"), str(session)], capture_output=True, text=True)
        keep = ("NOT RELIABLE", "apart", "webcam", "landmark", "eyes", "direction", "saved", "face", "free PnP", "skipped", "no ")
        for line in (r.stdout + r.stderr).splitlines():
            if line.strip() and any(k in line for k in keep) and "inference_feedback" not in line:
                print("  " + line.strip())


def summary(session, p):
    """Short result printed at the end: motion accuracy and what the recording holds."""
    print("\n===== result =====")
    ev = [json.loads(l) for l in (session / "sweep_events.jsonl").read_text().splitlines() if l.strip()]
    arrived = [e for e in ev if e.get("event") in ("arrived", "passed")]      # passed = transition, no photo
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
    ap.add_argument("--max-drop", type=float, default=30.0, help="table rows: max mm any point may go below its start height")
    ap.add_argument("--min-z", type=float, default=80.0, help="every point (tip, flange, camera) stays above this z (mm)")
    ap.add_argument("--wall", action="store_true", help="add poses that turn the camera toward the wall")
    ap.add_argument("--wall-dir", type=float, default=0.0, help="wall heading in the base frame (deg, 0 = +X)")
    ap.add_argument("--wall-tilts", type=lambda v: [float(x) for x in v.split(",")], default=[30.0, 45.0, 60.0],
                    help="tilts toward the wall (deg from straight down), comma separated")
    ap.add_argument("--wall-yaws", type=lambda v: [float(x) for x in v.split(",")], default=[-25.0, 0.0, 25.0],
                    help="sideways headings around --wall-dir (deg), comma separated")
    ap.add_argument("--wall-x", type=float, default=None, help="wall position along +X (mm) if known, for a clearance check")
    ap.add_argument("--wall-clear", type=float, default=100.0, help="clearance to keep from --wall-x (mm)")
    ap.add_argument("--jvel", type=float, default=10.0, help="joint speed and acceleration for wall rows (deg/s)")
    ap.add_argument("--wall-line", action="store_true",
                    help="wall rows with move_line like the table rows (the controller stopped one at J5 ~40 deg)")
    ap.add_argument("--fill", action="store_true",
                    help="add poses that look back beside the robot base (-Y) and at the +Y corner of the table")
    ap.add_argument("--fill-dir", type=float, default=-120.0, help="fill tilt heading (deg, -90 = -Y)")
    ap.add_argument("--fill-tilts", type=lambda v: [float(x) for x in v.split(",")], default=[35.0, 50.0])
    ap.add_argument("--fill-yaws", type=lambda v: [float(x) for x in v.split(",")], default=[-30.0, 0.0, 30.0])
    ap.add_argument("--fill-plus-y", type=float, default=30.0, help="one tilt toward +Y for the far corner (deg)")
    ap.add_argument("--look", action="store_true",
                    help="add raised-arm poses with the camera facing forward (wall top, person, webcam)")
    ap.add_argument("--look-heads", type=lambda v: [float(x) for x in v.split(",")], default=[20.0, -10.0, -40.0],
                    help="J1 angles for the look poses (deg; negative = toward -Y, the user's side)")
    ap.add_argument("--look-arm", type=lambda v: [float(x) for x in v.split(",")], default=[-10.0, 40.0, 70.0],
                    metavar="J2,J3,J5", help="arm shape for the look poses (deg)")
    ap.add_argument("--user-pose", type=lambda v: [float(x) for x in v.split(",")] if v else None,
                    default=[-60.0, -20.0, 40.0, 0.0, 90.0, 0.0], metavar="J1..J6",     # -48 cut the face off (18:05 scan)
                    help="look pose toward the webcam and the user (deg); '' to leave it out")
    ap.add_argument("--user-photos", type=int, default=3, help="photo pairs taken at the look user pose")
    ap.add_argument("--user-gap", type=float, default=0.7, help="seconds between those photos")
    ap.add_argument("--user-lead", type=float, default=3.0, help="seconds between the get-ready sound and that move")
    ap.add_argument("--user-settle", type=float, default=1.5, help="seconds between the look-now sound and the photo")
    ap.add_argument("--face-wait", type=float, default=30.0,
                    help="at look user: seconds to wait until both cameras see the whole face (0 = do not check)")
    ap.add_argument("--sound-test", action="store_true", help="only play the sounds; no robot")
    ap.add_argument("--keep-y", type=float, default=-300.0,
                    help="no checked point (tip, flange, camera, along joint paths) may go below this y (mm): "
                         "keeps the arm away from the user on the -Y side")
    ap.add_argument("--full", action="store_true", help="same as --fill --wall --look")
    ap.add_argument("--quick", action="store_true",
                    help="short set in one stroke: 13 photo poses (+2 extra of the user) instead of 44, about the same coverage")
    ap.add_argument("--fast", action="store_true",
                    help="per-session check, about 30 s: 2 table/wall poses + the user pose (joint moves)")
    ap.add_argument("--parts", type=lambda v: [p for p in PARTS if p in v.split(",")] if set(v.split(",")) <= set(PARTS)
                    else ap.error(f"--parts: choose from {','.join(PARTS)}"), default=None, metavar="table,wall,webcam",
                    help="only the --quick rows these calibrations need (webcam = find it again after it was moved)")
    ap.add_argument("--overview-pose", type=float, nargs=6, default=[0.0, -35.0, 30.0, 0.0, 130.0, 0.0],
                    metavar="J1..J6", help="--fast: high pose looking forward and down at the table and wall")
    ap.add_argument("--overview-side-pose", type=float, nargs=6, default=[-60.0, -40.0, 80.0, 0.0, 130.0, 0.0],
                    metavar="J1..J6", help="--fast: pose that sees the table beside the base on the -Y side")
    ap.add_argument("--no-return", action="store_true",
                    help="after a STOP stay where the robot stopped (default: joint move back to the start pose)")
    ap.add_argument("--no-mosaic", action="store_true", help="do not make the table / wall pictures at the end")
    ap.add_argument("--go-start", nargs="?", const="last", default=None, metavar="SESSION",
                    help="only joint-move back to the start pose of the last (or given) sweep session")
    ap.add_argument("--home", action="store_true",
                    help=f"first joint-move to the home pose {HOME}, then scan (with --check: only check both)")
    ap.add_argument("--path-checks", type=int, default=8, help="points checked along each joint move (controller FK)")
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
    if args.sound_test:
        for kind, text in (("ready", "get ready"), ("adjust", "a camera misses your face, move a little"), ("look", "look at the webcam, hold still"), ("done", "done")):
            print(f"{kind}: {text}")
            p = sound(kind)
            if p is not None and p.wait() != 0:
                print("  aplay failed: check the speaker / sound output")
            time.sleep(1.0)
        return
    if args.home and args.go_start:
        ap.error("--home and --go-start do not go together")
    if args.parts and (args.full or args.fast):
        ap.error("--parts does not go together with --full or --fast")
    if args.full:
        args.fill = args.wall = args.look = True

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session = SCANS / f"{stamp}_sweep{'_check' if args.check else ''}"
    session.mkdir(parents=True)
    sys.stdout = Tee(session / "sweep_log.txt")
    print(f"session {session}")
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    robot = Robot()
    robot.events = open(session / "sweep_events.jsonl", "a", encoding="utf-8")
    recorder, done, p = None, False, None
    faces, user_seen = None, True
    try:
        robot.check_ready()
        if args.go_start:
            go_start(robot, args, session)
            return
        from_home = go_home(robot, args) if args.home else None
        # after a real home move plan again from the measured pose; with --check the robot is not there yet
        p = from_home if from_home and args.check else plan(robot, args)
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
            if args.face_wait > 0 and not args.no_snap and any(r["label"] == "look user" for r in p["rows"]):
                faces = FaceCheck(session)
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
            person = r["label"] == "look user"           # the only pose that needs someone at the webcam
            if person:
                print(f"   >>> next: LOOK AT THE WEBCAM. Moving in {args.user_lead:g} s (two beeps = get ready, "
                      "long beep = look and hold still, three = done)")
                sound("ready")
                time.sleep(args.user_lead)
            robot.mark(event="move_start", k=k, label=r["label"], target=r["pose"])
            robot.move(r["pose"], args.lin, args.ang, joints=r["joints"] if r.get("joint_move") else None, jvel=args.jvel)
            if person and faces is not None and faces.wait(robot, robot.posx(), args.face_wait) is False:
                # the table and wall photos are good, so the scan still ends in the normal way
                user_seen = False
                sound("done")
                robot.mark(event="passed", k=k, label=r["label"], posx=robot.posx(), posj=robot.posj())
                print(f"[{k + 1}/{len(p['rows'])}] {r['label']} skipped")
                continue
            if person:
                print("   look user: LOOK at the webcam now and hold still ...")
                sound("look")
                time.sleep(args.user_settle)             # before the 'arrived' marker, so the photo shows the settled face
            t_arrive = time.time_ns()
            posx, posj = robot.posx(), robot.posj()
            if not r.get("photo", True):                 # transition only: no photo
                robot.mark(event="passed", k=k, label=r["label"], posx=posx, posj=posj)
                print(f"[{k + 1}/{len(p['rows'])}] {r['label']} (pass)")
                time.sleep(0.2)
                continue
            robot.mark(event="arrived", k=k, label=r["label"], posx=posx, posj=posj)
            note = ""
            if recorder is not None and not args.no_snap:  # scan_record.py takes the photo on the 'arrived' marker
                e = robot.wait_photo(k, timeout=20.0)
                note = "  photo" if e and not e["missing"] else f"  photo FAILED ({e['missing'] if e else 'timeout'})"
                if e is None or e["missing"]:
                    print(f"[{k + 1}/{len(p['rows'])}] {r['label']}{note}")
                    raise Stop("the camera stream stopped, so the rest of the scan would be useless")
                if r["label"] == "look user" and args.user_photos > 1:
                    # the user is not fixed like an object: take a few more pairs (RealSense + webcam) and
                    # let webcam_calib.py combine them
                    got = 1
                    for i in range(1, args.user_photos):
                        time.sleep(args.user_gap)
                        robot.mark(event="extra_photo", k=f"{k}.{i}", label=f"look user {i + 1}",
                                   posx=robot.posx(), posj=robot.posj())
                        e2 = robot.wait_photo(f"{k}.{i}", timeout=20.0)
                        got += bool(e2 and not e2["missing"])
                    note += f" (+{got - 1} more of the user)"
            elif not args.no_snap:
                time.sleep(args.snap_delay)
                folder = session / "snaps" / f"{k:02d}_{r['label'].replace(' ', '_').replace('/', '_')}"
                missing = robot.snapshot(folder, t_arrive + int(args.snap_delay * 1e9), dict(
                    k=k, label=r["label"], trigger="sweep (no recorder)", target=r["pose"], posx_arrived=posx,
                    posj_arrived=posj, t_arrived_ns=t_arrive, tcp=TCP_NAME))
                note = "  photo" + (f" (missing {', '.join(missing)})" if missing else "")
            if person:
                sound("done")
            print(f"[{k + 1}/{len(p['rows'])}] {r['label']} done{note}")
            time.sleep(args.hold)
        robot.mark(event="sweep_end")
        done = True
        gap = pose_gap(robot.posx(), p["start"])
        print(f"done. back at start ({gap[0]:.1f} mm, {gap[1]:.2f} deg from the start pose)")
    except Stop as e:
        print(f"\nSTOP: {e}")
        halt(robot)
        if isinstance(e, Touched):
            print("somebody else moved or stopped the arm, so it stays where it is. When the way is free: "
                  "python3 robot_scan/scan_sweep.py --go-start last --check, then without --check")
        elif p is not None and not args.check and not args.no_return:
            return_after_stop(robot, args, session)
        elif "pointing straight down" in str(e) or p is not None:
            print("to return to the start pose: python3 robot_scan/scan_sweep.py --go-start last --check, then without --check")
    except (KeyboardInterrupt, EOFError):
        print("\nSTOP: interrupted")
        halt(robot)
    finally:
        if faces is not None:
            faces.close()
        stop_recorder(recorder)
        robot.events.close()
        if p is not None and not args.check:
            try:
                summary(session, p)
                if done and not args.no_mosaic:
                    make_mosaic(session, pictures=args.parts != ["webcam"],
                                webcam=user_seen and (not args.parts or "webcam" in args.parts))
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
