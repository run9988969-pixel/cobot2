#!/usr/bin/env python3
"""Robot + RealSense scan recorder: records everything, computes nothing.

While the robot moves (by a teammate, the pendant or a separate motion
program), this records every ROS topic to a rosbag2 (mcap) and polls the
Doosan driver's read-only `get_*` services at a fixed rate. Each answer is
stored with its send and receive times. All later calculations (pose
interpolation, time offset, 3D map, calibration check) run offline from this
data, so a new idea does not need a new recording.

This program never sends a motion command to the robot.

Run with the system python3, ROS sourced (not .venv):
    source /opt/ros/jazzy/setup.bash
    python3 robot_scan/scan_record.py --name scan01 --note "TCP fixed, wrist sweep"
    python3 robot_scan/scan_record.py --name test --start-camera --no-robot --duration 10

While recording: type a line + Enter to leave a timestamped marker
("start sweep", "pause" ...); type q + Enter or press Ctrl+C to stop.

Output: scans/<YYYYmmdd_HHMMSS>_<name>/
    bag/                 rosbag2 (mcap): all topics + /scan_log/* (poll answers, markers)
    robot_poll.jsonl     same poll answers as plain JSON lines (readable without ROS)
    markers.jsonl        markers
    meta.json            settings, host, ROS graph before/after, poll stats, bag info
    params/*.yaml        parameter dumps of camera and robot nodes
    calib/               copy of the hand-eye file (if --calib is given)
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import collections

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState

sys.path.insert(0, str(Path(__file__).resolve().parent))
import photo  # noqa: E402
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.parameter import Parameter, parameter_value_to_python
from rosidl_runtime_py.convert import message_to_ordereddict
from rosidl_runtime_py.utilities import get_service
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parent.parent
# image_transport plugins republish every image compressed; the raw image is
# already recorded, so these are pure duplicates (no information is lost).
# /camera/depth/color/points and /camera/rgbd are rebuilt exactly from the raw
# depth, color and camera_info, and would triple the data rate (~500 MB/s).
_ALWAYS = r".*/(theora|ffmpeg)(/.*)?$|.*/points$|.*/rgbd$"
# --images: which copy of each image to record.
#   compressed (default): color/infra as JPEG (/compressed), depth as lossless
#     16-bit PNG (/compressedDepth). Raw images over the network drop frames.
#     The aligned depth is NOT recorded: the camera node packs both depth PNGs in one thread, which filled a
#     CPU core and stopped the colour stream for up to 44 s (tested 2026-12-28 with the robot standing still).
#     photo.py rebuilds it from the raw depth; build_map.py uses the raw depth by default.
#   raw: uncompressed only (about 190 MB/s).   both: raw + compressed.
IMAGE_EXCLUDE = {
    "compressed": _ALWAYS + r"|.*/image_(raw|rect_raw)$|.*/zstd(/.*)?$"
                  r"|.*/aligned_depth_to_color/image_raw/.*"
                  r"|.*/(color|infra\d)/image_[a-z_]+/compressedDepth$|.*depth[a-z_]*/image_[a-z_]+/compressed$",
    "raw": _ALWAYS + r"|.*/(compressed|compressedDepth|zstd)(/.*)?$",
    "both": _ALWAYS + r"|.*/zstd(/.*)?$"
                  r"|.*/(color|infra\d)/image_[a-z_]+/compressedDepth$|.*depth[a-z_]*/image_[a-z_]+/compressed$",
}
# Camera launch: turn on every stream the D435i has, so nothing is missing later.
CAMERA_ARGS = [
    "align_depth.enable:=true", "enable_color:=true", "enable_depth:=true",
    "enable_infra1:=true", "enable_infra2:=true",
    "enable_gyro:=true", "enable_accel:=true", "unite_imu_method:=2",
    "enable_sync:=true", "publish_tf:=true",
]
# Read-only getters to poll. Fast group: what changes while moving.
# Only robot state getters (motion, system, TCP, tool groups). I/O, modbus,
# registers, realtime streams, DRL and getters that need arguments are skipped.
POLL_PATTERN = re.compile(r"/(aux_control|system|tcp|tool)/get_[a-z0-9_]+$")
FAST_PATTERN = re.compile(r"get_(current|desired)_(posx|posj|velx|velj|rotm|tool_flange_posx)$|"
                          r"get_(joint_torque|external_torque|tool_force)$")
SKIP_PATTERN = re.compile(r"logger|parameter|get_orientation_error|get_result|get_rt_|modbus|register|"
                          r"digital|analog|get_drl|solution_space|user_cart_coord")


def now_ns():
    return time.time_ns()


def to_jsonable(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (bytes, bytearray)):
        return list(o)
    if hasattr(o, "__iter__"):
        return list(o)
    return str(o)


def run(cmd, timeout=10):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001 - meta collection must never stop a recording
        return f"<failed: {e}>"


def graph_snapshot(node):
    return {
        "t_ns": now_ns(),
        "topics": {n: t for n, t in node.get_topic_names_and_types()},
        "services": {n: t for n, t in node.get_service_names_and_types()},
        "nodes": sorted(f"{ns.rstrip('/')}/{n}" for n, ns in node.get_node_names_and_namespaces()),
        "publishers": {n: node.count_publishers(n) for n, _ in node.get_topic_names_and_types()},
    }


class Recorder(Node):
    def __init__(self, session, robot_ns, fast_hz, slow_hz, use_robot):
        super().__init__("scan_recorder")
        self.session = session
        self.poll_file = open(session / "robot_poll.jsonl", "a", encoding="utf-8")
        self.marker_file = open(session / "markers.jsonl", "a", encoding="utf-8")
        self.file_lock = threading.Lock()
        self.marker_pub = self.create_publisher(String, "/scan_log/marker", 50)
        self.pollers = {}
        self.robot_ns = "/" + robot_ns.strip("/") if robot_ns else ""
        self.use_robot = use_robot
        self.fast_hz, self.slow_hz = fast_hz, slow_hz

    # -------------------------------------------------------------- robot ---
    def setup_pollers(self, wait_s):
        if not self.use_robot:
            return []
        deadline = time.time() + wait_s
        found = {}
        while time.time() < deadline:
            for name, types in self.get_service_names_and_types():
                if not name.startswith(self.robot_ns + "/") or not POLL_PATTERN.search(name):
                    continue
                if SKIP_PATTERN.search(name) or not types:
                    continue
                found[name] = types[0]
            if found:
                time.sleep(1.0)  # let discovery settle once something shows up
                for name, types in self.get_service_names_and_types():
                    if name.startswith(self.robot_ns + "/") and POLL_PATTERN.search(name) \
                            and not SKIP_PATTERN.search(name) and types:
                        found[name] = types[0]
                break
            time.sleep(0.5)
        for name, type_str in sorted(found.items()):
            try:
                srv = get_service(type_str)
            except Exception as e:  # noqa: BLE001 - type package not installed here
                self.get_logger().warn(f"skip {name} ({type_str}): {e}")
                continue
            fast = bool(FAST_PATTERN.search(name.rsplit("/", 1)[-1]))
            topic = "/scan_log/robot" + re.sub(r"[^A-Za-z0-9_/]", "_", name[len(self.robot_ns):])
            self.pollers[name] = {
                "type": type_str, "srv": srv, "fast": fast,
                "client": self.create_client(srv, name),
                "pub": self.create_publisher(String, topic, 100),
                "topic": topic, "busy": False, "sent": 0, "ok": 0, "fail": 0,
                "lat_ms": [], "t_first": None, "t_last": None,
            }
        if self.pollers:
            self.create_timer(1.0 / self.fast_hz, lambda: self.poll(fast=True))
            self.create_timer(1.0 / self.slow_hz, lambda: self.poll(fast=False))
        return sorted(self.pollers)

    def poll(self, fast):
        for name, p in self.pollers.items():
            if p["fast"] != fast or p["busy"]:
                continue  # one request in flight per service: never pile up on the driver
            p["busy"] = True
            p["sent"] += 1
            t_send = now_ns()
            fut = p["client"].call_async(p["srv"].Request())
            fut.add_done_callback(lambda f, n=name, t=t_send: self.on_answer(n, t, f))

    def on_answer(self, name, t_send, fut):
        p = self.pollers[name]
        t_recv = now_ns()
        p["busy"] = False
        try:
            res = message_to_ordereddict(fut.result())
            p["ok"] += 1
        except Exception as e:  # noqa: BLE001
            res = {"error": str(e)}
            p["fail"] += 1
        p["t_first"] = p["t_first"] or t_recv
        p["t_last"] = t_recv
        if len(p["lat_ms"]) < 20000:
            p["lat_ms"].append((t_recv - t_send) / 1e6)
        rec = {"service": name, "t_send_ns": t_send, "t_recv_ns": t_recv, "response": res}
        line = json.dumps(rec, default=to_jsonable, ensure_ascii=False)
        p["pub"].publish(String(data=line))
        with self.file_lock:
            self.poll_file.write(line + "\n")

    # ------------------------------------------------------------ markers ---
    def mark(self, text):
        rec = {"t_ns": now_ns(), "text": text}
        line = json.dumps(rec, ensure_ascii=False)
        self.marker_pub.publish(String(data=line))
        with self.file_lock:
            self.marker_file.write(line + "\n")
            self.marker_file.flush()

    def poll_stats(self):
        out = {}
        for name, p in self.pollers.items():
            lat = sorted(p["lat_ms"])
            span = (p["t_last"] - p["t_first"]) / 1e9 if p["t_first"] and p["t_last"] else 0
            out[name] = {
                "type": p["type"], "topic": p["topic"], "group": "fast" if p["fast"] else "slow",
                "sent": p["sent"], "ok": p["ok"], "fail": p["fail"],
                "rate_hz": round((p["ok"] - 1) / span, 2) if span > 0 else None,
                "latency_ms_median": round(lat[len(lat) // 2], 2) if lat else None,
                "latency_ms_p95": round(lat[int(len(lat) * 0.95)], 2) if lat else None,
            }
        return out

    def close(self):
        with self.file_lock:
            self.poll_file.close()
            self.marker_file.close()


class CameraLight:
    """Turns off camera-node work a recording does not need, and puts the old values back at the end.

    The RealSense node does everything (alignment, point cloud, JPEG, PNG) in one thread. In a scan that thread
    used 81% of a CPU core and the colour stream stopped for up to 104 s on busy scenes; with these settings 37%
    (2026-12-28). Nothing is lost: PNG is lossless at any level, the point cloud and the aligned depth are
    computed from the raw depth.

    pointcloud.enable and align_depth.enable are NOT switched while the camera runs: the node then removes a publisher
    that another thread is still sending on, and crashed twice (segmentation fault, 2026-12-29 16:13 and 16:14).
    Start the camera with pointcloud.enable:=false and enable_rgbd:=false instead; HEAVY only tells about it."""
    WANT = {"camera.depth.image_rect_raw.compressedDepth.png_level": 1}
    HEAVY = ("pointcloud.enable", "enable_rgbd")
    # The camera node can come up with "jpeg" here (seen 2026-12-28 after its USB reset). Depth can not be sent as JPEG,
    # so nothing at all is published, without an error. Set to png and NOT put back: jpeg never works.
    DEPTH_FORMAT = "camera.depth.image_rect_raw.compressedDepth.format"

    def __init__(self, node, camera="/camera"):
        self.old = {}
        self.get = node.create_client(GetParameters, f"{camera}/get_parameters")
        self.set = node.create_client(SetParameters, f"{camera}/set_parameters")

    @staticmethod
    def call(client, req, timeout=5.0):
        """The recorder's executor spins in another thread, so waiting here is fine."""
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError("camera node does not answer")
        done = threading.Event()
        fut = client.call_async(req)
        fut.add_done_callback(lambda _: done.set())
        if not done.wait(timeout):
            raise RuntimeError("camera node does not answer")
        return fut.result()

    def apply(self, values):
        failed = []
        for name, value in values.items():
            res = self.call(self.set, SetParameters.Request(parameters=[Parameter(name, value=value).to_parameter_msg()]))
            if not res.results[0].successful:
                failed.append(name)
        return failed

    def start(self):
        try:
            fmt = self.call(self.get, GetParameters.Request(names=[self.DEPTH_FORMAT])).values
            if fmt and fmt[0].string_value and fmt[0].string_value != "png":
                bad = self.apply({self.DEPTH_FORMAT: "png"})
                print(f"[scan] depth format was '{fmt[0].string_value}' (sends no depth), "
                      + ("could NOT be changed" if bad else "changed to png"), flush=True)
            names = list(self.WANT)
            now = self.call(self.get, GetParameters.Request(names=names)).values
            now = {n: parameter_value_to_python(v) for n, v in zip(names, now)}
            self.old = {n: v for n, v in now.items() if v is not None and v != self.WANT[n]}
            failed = self.apply({n: self.WANT[n] for n in self.old})
            print(f"[scan] camera load reduced for the recording: {', '.join(self.old) or 'already light'}"
                  + (f"  (refused: {', '.join(failed)})" if failed else ""), flush=True)
            heavy = self.call(self.get, GetParameters.Request(names=list(self.HEAVY))).values
            heavy = [n for n, v in zip(self.HEAVY, heavy) if v.bool_value]
            if heavy:
                print(f"[scan] WARNING: the camera runs with {', '.join(heavy)} on; the colour stream may stall. "
                      "Restart the camera with these set to false", flush=True)
        except Exception as e:  # noqa: BLE001 - the recording must go on
            print(f"[scan] WARNING: camera settings not changed ({e}); the colour stream may stall", flush=True)

    def restore(self):
        if not self.old:
            return
        try:
            failed = self.apply(self.old)
            print("[scan] camera settings put back" + (f", except {', '.join(failed)}" if failed else ""), flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[scan] WARNING: camera settings not put back ({e}). Restart the camera, or set {self.old}", flush=True)


def images_missing(node, timeout=8.0):
    """Names of the compressed streams that send no image. camera_info keeps coming when the images do not, so only a
    real image counts. Called before the bag starts: there is never a second subscriber (that would cause multicast)."""
    left = {"color": threading.Event(), "depth": threading.Event()}
    subs = [node.create_subscription(CompressedImage, photo.STREAMS[n][0] + photo.COMPRESSED[n],
                                     lambda m, e=e: e.set() if len(m.data) else None, qos_profile_sensor_data)
            for n, e in left.items()]
    end = time.time() + timeout
    missing = [n for n, e in left.items() if not e.wait(max(0.0, end - time.time()))]
    for sub in subs:
        node.destroy_subscription(sub)
    return missing


INTRINSICS = Path(__file__).resolve().parent.parent / "camera_intrinsics.json"


def find_webcam(spec):
    """'auto' -> the first capture node whose name has C270 (the user's webcam); a /dev/videoN path; 'none'."""
    if spec in (None, "", "none"):
        return None, None
    names = {}
    for d in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])):
        try:
            names[f"/dev/{d.name}"] = (d / "name").read_text().strip()
        except OSError:
            pass
    if spec != "auto":
        return spec, names.get(spec, spec)
    for dev, name in names.items():
        if "C270" in name:
            return dev, name            # the first node of a UVC camera is the capture node
    return None, None


class Webcam:
    """Grabs the user's webcam continuously and keeps the last 25 s of frames (JPEG in memory) with their host
    time, so a photo can take the webcam frame closest to the RealSense frame even when the RealSense colour
    stream stalled and the photo is only finished many seconds later. Nothing is written unless a photo asks."""

    def __init__(self, dev, name, size=(1280, 720)):
        import cv2
        self.cv2, self.dev, self.name = cv2, dev, name
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError(f"webcam {dev} gives no frames")
        self.size = (f.shape[1], f.shape[0])
        self.frames = collections.deque(maxlen=750)
        self.intr = None
        try:
            for k, v in json.loads(INTRINSICS.read_text()).items():
                if name.split(":")[0] in k and list(v["resolution"]) == list(self.size):
                    self.intr = dict(v, key=k)
        except (OSError, ValueError):
            pass
        self.running = True
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                t = time.time_ns()                         # host time when the frame arrived
                done, jpg = self.cv2.imencode(".jpg", f, [self.cv2.IMWRITE_JPEG_QUALITY, 95])
                if done:
                    self.frames.append((t, jpg))

    def save(self, folder, t_ref):
        """Write the frame closest to t_ref (waits up to 0.3 s for a later frame)."""
        end = time.time() + 0.3
        while time.time() < end and not any(t >= t_ref for t, _ in list(self.frames)):
            time.sleep(0.01)
        frames = list(self.frames)
        if not frames:
            return None
        t, f = min(frames, key=lambda x: abs(x[0] - t_ref))
        self.cv2.imwrite(str(Path(folder) / "webcam.png"), self.cv2.imdecode(f, self.cv2.IMREAD_COLOR))
        info = {"device": self.dev, "name": self.name, "size": list(self.size), "arrived_ns": t,
                "minus_color_stamp_ms": (t - t_ref) / 1e6, "intrinsics": self.intr,
                "note": "arrived_ns is host time when the frame was read (includes USB/decoding delay)"}
        (Path(folder) / "webcam.json").write_text(json.dumps(info, indent=1))
        return info

    def close(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


def decompress(m, name):
    """CompressedImage (colour JPEG / depth PNG with a 12-byte header) -> sensor_msgs/Image, or None."""
    import cv2
    raw = np.frombuffer(bytes(m.data), np.uint8)
    if name != "color":
        raw = raw[12:]
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    out = Image()
    out.header = m.header
    out.height, out.width = img.shape[:2]
    out.encoding = "bgr8" if img.ndim == 3 else "16UC1"
    out.step = int(img.strides[0])
    out.data = img.tobytes()
    return out


class Photographer(Node):
    """Saves a still photo set (raw color, aligned depth, depth as lossless PNG) whenever the robot stands still.

    Triggers: a scan_sweep 'arrived' marker, the robot becoming still after moving (from /dsr01/joint_states,
    so it also works with the pendant), or typing p + Enter. After each set it publishes a 'photo_done' marker."""

    def __init__(self, session, joint_topic, delay, still_s, auto, webcam=None, webcam_when="look"):
        super().__init__("scan_photographer")
        self.session, self.delay, self.still_s, self.auto = session, delay, still_s, auto
        self.webcam, self.webcam_when = webcam, webcam_when
        self.frames = {n: collections.deque(maxlen=12) for n in photo.STREAMS}
        self.infos = {}
        self.joints = collections.deque(maxlen=600)          # (stamp_ns, positions rad), about 6 s at 100 Hz
        self.joint_names = []
        self.lock = threading.Lock()
        self.queue = collections.deque()
        self.count = 0
        self.last_move_ns, self.travel = 0, 0.0             # travel = joint motion since the last photo (rad)
        self.marker_pub = self.create_publisher(String, "/scan_log/marker", 50)
        # No image subscriptions here: the photo images are cut from the bag's compressed frames after the
        # recording (photo.fill_from_bag). A second subscriber to a camera topic makes CycloneDDS send it by
        # multicast on the robot network (enp3s0), which flooded it and cut the robot controller's heartbeat.
        # Only the small camera_info messages (same stamp as each frame) are watched, to know that a frame
        # after the photo time really came (the colour stream stops for seconds when the wrist bends a lot).
        self.info_stamps = {n: collections.deque(maxlen=90) for n in photo.STREAMS}
        for name, (img_t, info_t) in photo.STREAMS.items():
            self.create_subscription(CameraInfo, info_t, lambda m, n=name: self.info_stamps[n].append(photo.stamp_ns(m)),
                                     qos_profile_sensor_data)
        self.create_subscription(JointState, joint_topic, self.on_joints, 200)
        self.create_subscription(String, "/scan_log/marker", self.on_marker, 50)
        self.create_timer(0.1, self.check_still)
        self.done = []
        self.busy = False
        self.face_sub = None
        threading.Thread(target=self.worker, daemon=True).start()

    def idle(self):
        return not self.queue and not self.busy

    def on_joints(self, m):
        t, q = photo.stamp_ns(m) or time.time_ns(), np.array(m.position, float)
        self.joint_names = list(m.name)
        with self.lock:
            if self.joints:
                step = float(np.abs(q - self.joints[-1][1]).max())
                if step > 1e-4:                                 # about 0.006 deg per sample
                    self.last_move_ns = t
                    self.travel += step
            self.joints.append((t, q))

    def on_marker(self, msg):
        try:
            ev = json.loads(msg.data)
        except ValueError:
            return
        if ev.get("source") == "scan_sweep" and ev.get("event") == "arrived":
            self.travel = 0.0                                   # this stop is handled here, not by auto
            self.request(ev["t_ns"] + int(self.delay * 1e9), f"{ev.get('label', 'pose')}", "sweep", ev)
        elif ev.get("source") == "scan_sweep" and ev.get("event") in ("face_on", "face_off"):
            self.face_pictures(ev["event"] == "face_on")
        elif ev.get("source") == "scan_sweep" and ev.get("event") == "extra_photo":
            self.request(ev["t_ns"], f"{ev.get('label', 'extra')}", "sweep", ev)

    def face_pictures(self, on):
        """While the user is placed in front of the cameras: both pictures as files for face_check.py, 6 per second.
        Only here a second subscriber reads the colour stream, for seconds, with the robot standing still."""
        if self.face_sub is not None:
            self.destroy_subscription(self.face_sub)
            self.face_sub = None
        folder = self.session / "face"
        if not on:
            for f in ("realsense.jpg", "webcam.jpg"):
                (folder / f).unlink(missing_ok=True)
            return
        if self.webcam is None:
            return
        folder.mkdir(exist_ok=True)
        last = [0.0]

        def save(m):
            frames = self.webcam.frames
            if time.time() - last[0] < 0.16 or not frames or self.face_sub is None:
                return
            last[0] = time.time()
            for name, data in (("realsense.jpg", bytes(m.data)), ("webcam.jpg", frames[-1][1].tobytes())):
                tmp = folder / (name + ".tmp")
                tmp.write_bytes(data)
                os.replace(tmp, folder / name)
        self.face_sub = self.create_subscription(CompressedImage, photo.STREAMS["color"][0] + photo.COMPRESSED["color"],
                                                 save, qos_profile_sensor_data)

    def check_still(self):
        if not self.auto or not self.last_move_ns:
            return
        if self.travel > np.radians(0.5) and time.time_ns() - self.last_move_ns > self.still_s * 1e9:
            self.travel = 0.0
            self.request(time.time_ns(), "auto", "robot still")

    def request(self, after_ns, label, trigger, marker=None):
        self.queue.append((after_ns, label, trigger, marker))

    def joints_between(self, t0, t1):
        with self.lock:
            sel = [q for t, q in self.joints if t0 <= t <= t1]
            near = min(self.joints, key=lambda x: abs(x[0] - t1), default=(None, None))
        return sel, near

    def worker(self):
        while True:
            if not self.queue:
                time.sleep(0.02)
                continue
            self.busy = True
            after_ns, label, trigger, marker = self.queue.popleft()
            while time.time_ns() < after_ns:
                time.sleep(0.01)
            end = time.time() + 15.0         # wait until colour and raw depth have a frame after the photo time
            frame_ns, both = {}, None
            while time.time() < end and len(frame_ns) < len(photo.STREAMS):
                # the aligned depth can stall for a minute; photo.py rebuilds it from the raw depth, so give it 0.5 s
                if {"color", "depth"} <= set(frame_ns):
                    both = both or time.time()
                    if time.time() - both > 0.5:
                        break
                for n, dq in self.info_stamps.items():
                    if n not in frame_ns:
                        later = [t for t in list(dq) if t >= after_ns]
                        if later:
                            frame_ns[n] = min(later)
                time.sleep(0.02)
            waited = max([(t - after_ns) / 1e9 for t in frame_ns.values()], default=None)
            time.sleep(0.3)                  # joints a little after the photo time, for the stillness check
            t_last = after_ns + int(0.3e9)
            sel, (t_near, q_near) = self.joints_between(after_ns - int(0.2e9), t_last)
            change = float(np.degrees(np.ptp(np.array(sel), axis=0).max())) if len(sel) > 1 else None
            k = self.count
            self.count += 1
            folder = self.session / "snaps" / f"{k:02d}_{re.sub(r'[^A-Za-z0-9+._-]', '_', label)}"
            extra = {"k": k, "label": label, "trigger": trigger, "after_ns": after_ns,
                     "joint_names": self.joint_names,
                     "joints_rad": None if q_near is None else q_near.tolist(),
                     "joints_deg": None if q_near is None else np.degrees(q_near).tolist(),
                     "joints_stamp_ns": t_near,
                     "joint_change_during_photo_deg": change,
                     "still": change is not None and change < 0.05,
                     "sweep_marker": marker,
                     "images": "cut from the bag's compressed frames after the recording (photo.fill_from_bag)",
                     "frame_stamp_ns": frame_ns, "frame_after_photo_s": waited}
            photo.save_set(folder, {}, {}, extra)
            missing = sorted(set(photo.STREAMS) - set(frame_ns) - {"depth_aligned"})
            if self.webcam is not None and (self.webcam_when == "all" or label.startswith("look")
                                            or trigger == "keyboard"):
                w = self.webcam.save(folder, frame_ns.get("color", after_ns))   # same moment as the colour frame
                if w is None:
                    missing = missing + ["webcam"]
            done = {"source": "scan_record", "event": "photo_done", "k": k, "label": label, "trigger": trigger,
                    "folder": folder.name, "missing": missing, "still": extra["still"], "t_ns": time.time_ns(),
                    "sweep_k": marker.get("k") if marker else None}
            self.marker_pub.publish(String(data=json.dumps(done)))
            self.done.append(done)
            print(f"[scan] photo {folder.name}" + (f" missing {missing}" if missing else "")
                  + ("" if extra["still"] else "  (robot was moving)"), flush=True)
            self.busy = False


def dump_params(node_names, out_dir):
    out_dir.mkdir(exist_ok=True)
    saved = []
    for n in node_names:
        if not re.search(r"camera|realsense|dsr|robot|controller", n, re.I):
            continue
        text = run(["ros2", "param", "dump", n], timeout=15)
        f = out_dir / (n.strip("/").replace("/", "__") + ".yaml")
        f.write_text(text, encoding="utf-8")
        saved.append(f.name)
    return saved


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="scan", help="short label for the session folder")
    ap.add_argument("--note", default="", help="conditions: robot motion, lighting, what is on the table")
    ap.add_argument("--out", default=str(ROOT / "scans"))
    ap.add_argument("--session-dir", default=None, help="write into this exact folder (used by scan_sweep.py)")
    ap.add_argument("--robot-ns", default="dsr01", help="Doosan driver namespace")
    ap.add_argument("--poll-robot", action="store_true",
                    help="ALSO call the driver's get_* services. OFF by default: on 2026-12-24 polling 24 services "
                         "at once was followed by the driver no longer answering services. Robot pose is recorded "
                         "anyway from /dsr01/joint_states (100 Hz) and /tf.")
    ap.add_argument("--fast-hz", type=float, default=30.0, help="poll rate for pose/velocity/torque getters")
    ap.add_argument("--slow-hz", type=float, default=1.0, help="poll rate for state/mode/tcp getters")
    ap.add_argument("--robot-wait", type=float, default=8.0, help="seconds to wait for robot services")
    ap.add_argument("--images", choices=sorted(IMAGE_EXCLUDE), default="compressed",
                    help="compressed (default: JPEG color, lossless PNG depth), raw, or both")
    ap.add_argument("--exclude", default=None, help="topic regex not to record; overrides --images ('' = record all)")
    ap.add_argument("--compress", action="store_true", help="zstd_fast storage preset (less disk, more CPU)")
    ap.add_argument("--calib", default=str(Path.home() / "cobot2_ws/src/cobot2/robot_control/resource/T_gripper2camera.npy"),
                    help="hand-eye file to copy into the session (skipped if missing)")
    ap.add_argument("--start-camera", action="store_true", help="also launch realsense2_camera with all streams on")
    ap.add_argument("--camera-arg", action="append", default=[], help="extra rs_launch.py arg, e.g. camera_namespace:=")
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = until q / Ctrl+C)")
    ap.add_argument("--keep-camera", action="store_true",
                    help="do not switch off point cloud / aligned depth in the camera node while recording")
    ap.add_argument("--no-photos", action="store_true", help="do not save still photos")
    ap.add_argument("--webcam", default="auto", help="user's webcam for photos: auto (C270), /dev/videoN or none")
    ap.add_argument("--webcam-when", choices=["look", "all"], default="look",
                    help="save a webcam frame with look photos and manual photos (default) or with every photo")
    ap.add_argument("--no-auto-photo", action="store_true", help="photos only on sweep markers or p + Enter")
    ap.add_argument("--photo-delay", type=float, default=0.3, help="seconds after the robot stops before the photo")
    ap.add_argument("--still", type=float, default=0.5, help="seconds without joint motion = robot stopped (auto)")
    ap.add_argument("--joint-topic", default="/dsr01/joint_states")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.session_dir:
        session = Path(args.session_dir).expanduser()
        session.mkdir(parents=True, exist_ok=True)
    else:
        session = Path(args.out).expanduser() / f"{stamp}_{re.sub(r'[^A-Za-z0-9_-]', '_', args.name)}"
        session.mkdir(parents=True)
    print(f"[scan] session {session}")

    procs = []
    if args.start_camera:
        cam_cmd = ["ros2", "launch", "realsense2_camera", "rs_launch.py", *CAMERA_ARGS, *args.camera_arg]
        cam_log = open(session / "camera_launch.log", "w")
        procs.append(("camera", subprocess.Popen(cam_cmd, stdout=cam_log, stderr=subprocess.STDOUT,
                                                 stdin=subprocess.DEVNULL, start_new_session=True)))
        print("[scan] camera launching ...")

    rclpy.init()
    node = Recorder(session, args.robot_ns, args.fast_hz, args.slow_hz, args.poll_robot)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    shooter = None
    if not args.no_photos:
        webcam = None
        dev, wname = find_webcam(args.webcam)
        if dev:
            try:
                webcam = Webcam(dev, wname)
                print(f"[scan] webcam {dev} ({wname}) {webcam.size[0]}x{webcam.size[1]}, "
                      f"frames saved with {'every photo' if args.webcam_when == 'all' else 'look and manual photos'}"
                      + ("" if webcam.intr else "  (no intrinsics in camera_intrinsics.json for this size)"), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[scan] webcam {dev} not used: {e}", flush=True)
        elif args.webcam == "auto":
            print("[scan] no C270 webcam found; photos without webcam frames", flush=True)
        shooter = Photographer(session, args.joint_topic, args.photo_delay, args.still, not args.no_auto_photo,
                               webcam, args.webcam_when)
        executor.add_node(shooter)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()

    if args.start_camera:  # wait until the camera publishes something
        t0 = time.time()
        while time.time() - t0 < 25 and not any("image_raw" in t for t, _ in node.get_topic_names_and_types()):
            time.sleep(0.5)
        time.sleep(3.0)  # let all streams start

    polled = node.setup_pollers(args.robot_wait)
    if not args.poll_robot:
        print("[scan] robot service polling off (pose comes from /dsr01/joint_states and /tf topics)")
    elif polled:
        print(f"[scan] polling {len(polled)} robot services "
              f"({sum(node.pollers[n]['fast'] for n in polled)} at {args.fast_hz:g} Hz, rest at {args.slow_hz:g} Hz)")
    else:
        print(f"[scan] WARNING: no /{args.robot_ns.strip('/')}/.../get_* services found. "
              "Robot driver not running, other ROS_DOMAIN_ID, or dsr_msgs2 not installed on this PC.")

    light = None
    if args.images == "compressed" and not args.keep_camera:
        light = CameraLight(node)
        light.start()
    if args.images == "compressed" and not args.no_photos:
        missing = images_missing(node)
        if missing:
            print(f"[scan] ERROR: the camera stream sends no {' and no '.join(missing)} image", flush=True)
            if light is not None:
                light.restore()
            for _, p in procs:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGINT)
            os._exit(3)                 # nothing recorded yet; the console reader thread would hold a normal exit
        print("[scan] colour and depth images arrive", flush=True)

    before = graph_snapshot(node)
    params = dump_params(before["nodes"], session / "params")

    calib_info = None
    calib = Path(args.calib).expanduser()
    if calib.is_file():
        (session / "calib").mkdir(exist_ok=True)
        shutil.copy2(calib, session / "calib" / calib.name)
        calib_info = {"source": str(calib), "sha256": hashlib.sha256(calib.read_bytes()).hexdigest(),
                      "mtime": datetime.fromtimestamp(calib.stat().st_mtime).isoformat()}

    bag_cmd = ["ros2", "bag", "record", "--all-topics", "--include-hidden-topics", "-s", "mcap",
               "-o", str(session / "bag"), "--disable-keyboard-controls", "-p", "200",
               "--node-name", "scan_bag_recorder"]
    exclude = IMAGE_EXCLUDE[args.images] if args.exclude is None else args.exclude
    if exclude:
        bag_cmd += ["--exclude-regex", exclude]
    if args.compress:
        bag_cmd += ["--storage-preset-profile", "zstd_fast"]
    bag_log = open(session / "bag_record.log", "w")
    bag = subprocess.Popen(bag_cmd, stdout=bag_log, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, start_new_session=True)
    procs.insert(0, ("bag", bag))

    meta = {
        "session": session.name, "name": args.name, "note": args.note, "created": datetime.now().isoformat(),
        "args": vars(args), "bag_cmd": bag_cmd, "exclude_regex": exclude,
        "camera_cmd": procs[-1][1].args if args.start_camera else None,
        "host": {"hostname": socket.gethostname(), "ros_distro": os.environ.get("ROS_DISTRO"),
                 "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
                 "rmw": os.environ.get("RMW_IMPLEMENTATION"),
                 "timedatectl": run(["timedatectl", "show"]),
                 "chrony": run(["chronyc", "tracking"]) if shutil.which("chronyc") else None,
                 "realsense": run(["rs-enumerate-devices", "-s"]) if shutil.which("rs-enumerate-devices") else None},
        "time_note": "all *_ns and bag receive times are this PC's wall clock (time.time_ns). RealSense header stamps "
                     "may be in the camera HARDWARE_CLOCK domain (driver warns 'time domain is HARDWARE_CLOCK') and can "
                     "reset; then map them to wall time offline by fitting header stamp vs bag receive time per stream.",
        "calibration": calib_info, "param_dumps": params, "graph_before": before,
    }
    (session / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=to_jsonable))

    time.sleep(2.0)
    if bag.poll() is not None:
        print("[scan] ERROR: ros2 bag stopped. See", session / "bag_record.log")
    t_start = now_ns()
    node.mark("recording_start")
    print("[scan] RECORDING. Type a marker + Enter, p + Enter = photo, q + Enter / Ctrl+C = stop."
          + ("" if args.no_photos else "  Photos: every time the robot stops."), flush=True)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    def read_markers():
        for line in sys.stdin:
            text = line.strip()
            if text.lower() == "p" and shooter:
                shooter.request(time.time_ns(), "manual", "keyboard")
                continue
            if text.lower() in ("q", "quit", "exit"):
                stop.set()
                return
            if text:
                node.mark(text)
                print(f"[scan] marker: {text}")
    threading.Thread(target=read_markers, daemon=True).start()

    last = time.time()
    while not stop.is_set():
        if args.duration and (now_ns() - t_start) / 1e9 >= args.duration:
            break
        if bag.poll() is not None:
            print("[scan] ERROR: ros2 bag stopped early. See bag_record.log")
            break
        if time.time() - last >= 10:
            last = time.time()
            ok = sum(p["ok"] for p in node.pollers.values())
            print(f"[scan] {(now_ns() - t_start) / 1e9:5.0f}s  robot answers {ok}")
        time.sleep(0.2)

    end = time.time() + 6
    while shooter and not shooter.idle() and time.time() < end:  # finish photos already asked for
        time.sleep(0.05)
    node.mark("recording_stop")
    t_stop = now_ns()
    time.sleep(0.5)  # let the last poll answers and the marker reach the bag
    after = graph_snapshot(node)
    for label, p in procs:  # bag first, camera last
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
    if light is not None:
        light.restore()
    seconds = (t_stop - t_start) / 1e9
    stats = node.poll_stats()
    node.close()
    executor.shutdown(timeout_sec=2)
    node.destroy_node()
    if shooter:
        if shooter.webcam is not None:
            shooter.webcam.close()
        shooter.destroy_node()
    rclpy.shutdown()

    if shooter and shooter.done:
        try:
            photo.fill_from_bag(session)
        except Exception as e:  # noqa: BLE001
            print(f"[scan] could not cut the photos from the bag ({e}): run python3 robot_scan/photo.py {session}")
    meta.update({"t_start_ns": t_start, "t_stop_ns": t_stop, "seconds": round(seconds, 2),
                 "poll_stats": stats, "graph_after": after,
                 "photos": shooter.done if shooter else None,
                 "bag_info": run(["ros2", "bag", "info", str(session / "bag")], timeout=60)})
    (session / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=to_jsonable))
    size = sum(f.stat().st_size for f in (session / "bag").rglob("*") if f.is_file()) if (session / "bag").exists() else 0
    print(f"[scan] done: {seconds:.1f}s, bag {size / 1e9:.2f} GB ({size / 1e6 / max(seconds, 1e-9):.0f} MB/s)")
    for name, s in stats.items():
        print(f"   {name}: {s['rate_hz']} Hz, latency median {s['latency_ms_median']} ms, fail {s['fail']}")
    print(f"[scan] saved {session}")


if __name__ == "__main__":
    main()
