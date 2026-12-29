#!/usr/bin/env python3
"""Live object positions on the table from the wrist RealSense. Subscribes only: it never moves the robot
and never calls a robot service.

Each update: aligned depth + TF -> height of every 5 mm table cell in the robot base frame. Cells the camera
does not see keep their last value and their age. Cells higher than the EMPTY table are grouped into objects,
which keep an id while they stay or move a little. Frames taken while the arm moves are ignored.

    source ~/cobot2_ws/install/setup.bash        # already in ~/.bashrc
    cd ~/eyetrack
    .venv-map/bin/python robot_scan/live_table.py                        # window, 2 updates per second
    .venv-map/bin/python robot_scan/live_table.py --hz 1 --no-window
    .venv-map/bin/python robot_scan/live_table.py --setup scans/20261228_075521_sweep --mask-from scans/20261228_084255_sweep   # once: empty table + mount

Publishes /table/objects (std_msgs/String, JSON): t_ns (photo time), arm_moving, seen (share of the table in
the latest photo), objects [{id, x, y, height, size [long, short], angle, age_s, stale, at_edge}], mm / deg.
 stale    = not seen for --stale seconds (arm elsewhere, or hidden): last known position, may be wrong
 near_cable = closer than 4 cm to a known cable (--clutter): the gripper could catch the cable
 at_edge  = touches the edge of the table area: may be a hand or an arm, not an object to grasp
This is not a safety function: it must not be used to avoid collisions or detect people.
Keys: q = quit, c = forget everything seen so far.
"""
import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SCANS = HERE.parent / "scans"
sys.path.insert(0, str(HERE))
from ktext import legend, put  # noqa: E402
SETUP = HERE / "live_table_setup.npz"
CLUTTER = HERE / "live_table_clutter.npz"        # cables that stay on the table: --clutter
MIN_DEPTH, MAX_DEPTH = 280.0, 1300.0
MAX_HEIGHT = 300.0
LOOKS_DOWN = 0.65                    # how much the camera must look down to judge the table (1 = straight). Views of the wall: up to 0.57, of the table: from 0.82
VIEW = Path(os.environ.get("XDG_RUNTIME_DIR") or "/dev/shm") / "eyetrack_live_table.npy"      # memory, not disk; only this user


def share(tab, pic, now):
    """The live table picture for the gaze window: BGR + how current each place is (0 never seen, 128 old, 255 now)."""
    age = cv2.resize(np.flipud(now - tab.t).astype(np.float32), (pic.shape[1], pic.shape[0]), interpolation=cv2.INTER_NEAREST)
    a = np.where(~np.isfinite(age), 0, np.where(age > 3, 128, 255)).astype(np.uint8)
    a[(pic == 40).all(2)] = 0                          # measured, but never painted
    tmp = VIEW.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, np.dstack([pic, a]))
    os.replace(tmp, VIEW)                              # the reader never sees half a file


class Table:
    """Height grid of the table. Row = y (up), column = x."""

    def __init__(self, box, cell=5.0, empty=None, min_height=12.0, min_area=250.0, wall_x=927.0, clutter=None):
        self.x0, self.x1, self.y0, self.y1 = [float(v) for v in box]
        self.cell, self.min_height, self.min_area = cell, min_height, min_area
        self.nx = int(round((self.x1 - self.x0) / cell))
        self.ny = int(round((self.y1 - self.y0) / cell))
        self.empty = np.zeros((self.ny, self.nx), np.float32) if empty is None else np.nan_to_num(empty)
        gx = self.x0 + (np.arange(self.nx) + 0.5) * cell
        gy = self.y0 + (np.arange(self.ny) + 0.5) * cell
        self.gx, self.gy = np.meshgrid(gx, gy)
        # the robot base with its lower links, and the strip along the wall (wall_x 927 mm)
        self.ignore = ((self.gx < 130) & (np.abs(self.gy) < 170)) | (self.gx > wall_x - 35)
        # things that always lie there (cables): their height + 15 mm around them. Something taller on top still counts
        c = np.zeros((self.ny, self.nx), np.float32) if clutter is None else clutter.astype(np.float32)
        self.clutter = cv2.dilate(c, np.ones((7, 7), np.uint8))
        self.far = cv2.distanceTransform((c <= 0).astype(np.uint8), cv2.DIST_L2, 5) * cell if c.any() else np.full(c.shape, np.inf)
        self.border = self.ignore.copy()
        self.border[0], self.border[-1], self.border[:, 0], self.border[:, -1] = True, True, True, True
        self.reset()

    def reset(self):
        self.h = np.full((self.ny, self.nx), np.nan, np.float32)
        self.t = np.full((self.ny, self.nx), -np.inf)
        self.through = np.zeros((self.ny, self.nx), np.uint8)
        self.tracks, self.next_id = [], 1

    def measure(self, depth, K, T, mask=None, step=2):
        """Height per cell from one aligned depth image (mm). T: camera -> base. NaN = not seen."""
        d = depth.astype(np.float32)
        ok = (d > MIN_DEPTH) & (d < MAX_DEPTH)
        # drop mixed pixels on the outline of things (they float between the object and the table)
        k = np.ones((3, 3), np.uint8)
        ok &= (cv2.dilate(d, k) - cv2.erode(d, k)) < 25
        if mask is not None:
            ok &= ~mask
        v, u = np.nonzero(ok[::step, ::step])
        u, v = u * step, v * step
        z = d[v, u].astype(np.float64)
        P = np.vstack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
        W = T[:3, :3] @ P + T[:3, 3:4]
        ix = np.floor((W[0] - self.x0) / self.cell).astype(int)
        iy = np.floor((W[1] - self.y0) / self.cell).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny) & (W[2] > -40) & (W[2] < MAX_HEIGHT)
        flat, zz = iy[ok] * self.nx + ix[ok], W[2][ok]
        out = np.full(self.ny * self.nx, np.nan, np.float32)
        if len(flat):
            order = np.lexsort((zz, flat))
            flat, zz = flat[order], zz[order]
            cells, first, n = np.unique(flat, return_index=True, return_counts=True)
            good = n >= 2
            out[cells[good]] = zz[(first + (0.8 * (n - 1)).astype(int))[good]]      # 80th percentile
        return self.level(out.reshape(self.ny, self.nx))

    def level(self, h):
        """Remove the small tilt / offset left by the camera mount and depth error, using the bare table."""
        d = h - self.empty
        use = np.abs(d) < 15
        if use.sum() < 1500:
            return h
        A = np.column_stack([self.gx[use] / 1000, self.gy[use] / 1000, np.ones(use.sum())])
        y = d[use]
        keep = np.ones(len(y), bool)
        for _ in range(4):
            c, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
            r = y - A @ c
            keep = np.abs(r) < max(2.0, 2.5 * np.median(np.abs(r[keep])))
        if np.hypot(c[0], c[1]) > 30:                  # more than about 1.7 deg is not a mount error
            return h
        return h - (c[0] * self.gx / 1000 + c[1] * self.gy / 1000 + c[2]).astype(np.float32)

    def look_through(self, depth, K, T, mask=None, margin=60.0):
        """Forget high cells where the camera now sees something farther away: what was there is gone. Without this one wrong
        moment (a hand before the camera) stayed as an object for good, and kept the robot from looking again (2026-12-29).
        Three heights of the cell must be in the picture with clearly more depth behind them, in two updates in a row."""
        d = depth.astype(np.float32)
        d[d <= 0] = 0                                     # no depth = says nothing
        if mask is not None:
            d[mask] = 0
        d = cv2.erode(d, np.ones((7, 7), np.uint8))       # the nearest around it; 0 = not sure
        up = self.h - self.empty
        iy, ix = np.nonzero(np.isfinite(up) & (up > self.min_height))
        gone = np.ones(len(iy), bool)
        C = np.linalg.inv(T)
        for f in (0.6, 0.8, 1.0):
            p = C[:3, :3] @ np.vstack([self.gx[iy, ix], self.gy[iy, ix], self.empty[iy, ix] + f * up[iy, ix]]) + C[:3, 3:4]
            z = np.maximum(p[2], 1.0)
            u, v = np.round(K[0, 0] * p[0] / z + K[0, 2]).astype(int), np.round(K[1, 1] * p[1] / z + K[1, 2]).astype(int)
            ok = (p[2] > 100) & (u >= 0) & (u < d.shape[1]) & (v >= 0) & (v < d.shape[0])
            gone &= ok
            gone[ok] &= d[v[ok], u[ok]] > z[ok] + margin
        n = np.zeros_like(self.through)
        n[iy[gone], ix[gone]] = np.minimum(self.through[iy[gone], ix[gone]] + 1, 2)
        self.through = n
        self.h[n >= 2], self.t[n >= 2] = np.nan, -np.inf
        return int((n >= 2).sum())

    def update(self, h, now):
        seen = np.isfinite(h)
        self.h[seen] = h[seen]
        self.t[seen] = now
        self._track(self.blobs(now), now)
        return float(seen.mean())

    def blobs(self, now):
        up = np.nan_to_num(self.h - self.empty, nan=0.0)
        occ = ((up > self.min_height + np.where(self.clutter > 0, self.clutter + 3, 0)) & ~self.ignore).astype(np.uint8)
        occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
        out = []
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] * self.cell ** 2 < self.min_area:
                continue
            m = lab == i
            near = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            pts = np.column_stack([self.gx[m], self.gy[m]]).astype(np.float32)
            (cx, cy), (a, b), ang = cv2.minAreaRect(pts)
            if a < b:
                a, b, ang = b, a, ang + 90
            top, gap = float(np.percentile(up[m], 90)), float(self.far[m].min())
            if gap < 60 and top < 35 and b + self.cell <= 32:
                continue                                 # low and thin beside a known cable: the cable has moved a little
            t = self.t[m]
            t = t[np.isfinite(t)]
            out.append(dict(x=float(cx), y=float(cy), height=top, near_cable=bool(gap < 40),
                            size=[float(a + self.cell), float(b + self.cell)], angle=float((ang + 90) % 180 - 90),
                            t_seen=float(np.median(t)) if len(t) else -math.inf,
                            at_edge=bool((near & self.border).any())))
        return out

    def _track(self, blobs, now, reach=60.0):
        pairs = sorted((math.hypot(t["x"] - b["x"], t["y"] - b["y"]), i, j)
                       for i, t in enumerate(self.tracks) for j, b in enumerate(blobs))
        ti, bj, new = set(), set(), []
        for d, i, j in pairs:
            if d < reach and i not in ti and j not in bj:
                ti.add(i); bj.add(j)
                new.append({**blobs[j], "id": self.tracks[i]["id"], "hits": self.tracks[i]["hits"] + 1})
        for j, b in enumerate(blobs):
            if j not in bj:
                new.append({**b, "id": None, "hits": 1})
        for t in new:                                  # an id only after 3 sightings: no flicker from noise
            if t["id"] is None and t["hits"] >= 3:
                t["id"], self.next_id = self.next_id, self.next_id + 1
        self.tracks = new

    def objects(self, now, stale=3.0):
        return [dict(id=t["id"], x=round(t["x"], 1), y=round(t["y"], 1), height=round(t["height"], 1),
                     size=[round(v) for v in t["size"]], angle=round(t["angle"]), age_s=round(now - t["t_seen"], 1),
                     stale=bool(now - t["t_seen"] > stale), at_edge=t["at_edge"],
                     near_cable=t["near_cable"])
                for t in sorted((t for t in self.tracks if t["id"]), key=lambda t: t["id"])]


def setup(session, box, mask_from=None):
    """Empty-table heights, gripper mask and tool0 -> camera from one scan session of the EMPTY table."""
    from build_map import TfLookup, load_photos, read_bag, solve_tool0_tcp
    from photo_mosaic import camera_mount, gripper_mask
    session = Path(session)
    photos = load_photos(session)
    X, mount = camera_mount(session)
    bag = read_bag(session, want_images=False)
    Y, info = solve_tool0_tcp(photos, TfLookup(bag["tf"], bag["tf_static"]))
    mask = gripper_mask(photos, MIN_DEPTH, 25)
    # the live camera may run at another resolution than the empty-table scan: its own gripper mask
    live_mask = gripper_mask(load_photos(Path(mask_from)), MIN_DEPTH, 25) if mask_from else mask
    tab = Table(box)
    hs = [tab.measure(p["depth"], p["K"], p["A"] @ X, mask) for p in photos]
    hs = np.array([h for h in hs if np.isfinite(h).mean() > 0.05])
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        empty = np.nanmedian(hs, axis=0).astype(np.float32)
    np.savez_compressed(SETUP, empty=empty, mask=live_mask, T_tool0_camera=Y @ X, box=np.array(box, float),
                        session=session.name, mount=mount)
    print(f"tool0 -> TCP from {info['n']} photos, spread {info['spread_max_mm']:.2f} mm / {info['spread_max_deg']:.3f} deg")
    print(f"empty table: {np.isfinite(empty).mean():.0%} of the cells known from {len(hs)} photos. gripper mask {live_mask.shape[1]}x{live_mask.shape[0]}. saved {SETUP}")


def learn_clutter(session):
    """Remember what lies on the table in this scan (only cables, no objects!) so that it is not reported as objects."""
    from build_map import load_photos
    from photo_mosaic import camera_mount
    session, s = Path(session), np.load(SETUP)
    X, _ = camera_mount(session)
    tab = Table(s["box"], empty=s["empty"])
    hs = [tab.measure(p["depth"], p["K"], p["A"] @ X, s["mask"]) for p in load_photos(session)]
    up = np.array([h - tab.empty for h in hs if np.isfinite(h).mean() > 0.05])
    n = np.isfinite(up).sum(0)
    # seen as higher in at least half of the photos that show the place: a single photo has depth errors
    high = (np.nan_to_num(up, nan=0.0) > 7).sum(0) >= np.maximum(1, 0.5 * n)
    c = np.where((n > 0) & high & ~tab.ignore, np.nanmax(np.where(np.isfinite(up), up, 0), 0), 0).astype(np.float32)
    k, lab, st, _ = cv2.connectedComponentsWithStats((c > 0).astype(np.uint8), connectivity=8)
    for i in range(1, k):
        m = lab == i
        if st[i, cv2.CC_STAT_AREA] < 4 or np.percentile(c[m], 90) > 60:      # noise, or no cable but an object
            c[m] = 0
    np.savez_compressed(CLUTTER, clutter=c, session=session.name)
    print(f"cables from {session.name}: {(c > 0).sum() * tab.cell ** 2 / 100:.0f} cm2, up to {c.max():.0f} mm high. saved {CLUTTER}")


GREEN, ORANGE, GREY = (0, 200, 0), (0, 140, 255), (150, 150, 150)


def advice(why, moving, seen, objects):
    """What the user should know or do right now: (text, BGR background)."""
    red, blue, green = (60, 40, 200), (150, 90, 30), (70, 120, 30)
    if why:
        if "stopped" in why:
            return "카메라 영상이 멈췄습니다. 스캔 중이면 끝날 때까지 기다리고, 아니면 카메라를 다시 켜세요", red
        if "robot pose" in why:
            return "로봇 위치를 받지 못하고 있습니다. 로봇 프로그램(브링업)이 켜져 있는지 확인하세요", red
        return "카메라 영상을 기다리는 중입니다. 계속 이러면 로봇 손목 카메라를 켜세요", red
    if moving:
        return "로봇 팔이 움직이는 중입니다. 멈추면 다시 갱신합니다", blue
    if seen < 0.05:
        return "카메라가 테이블을 보고 있지 않습니다. 조그로 팔을 움직여 테이블을 내려다보게 하세요", red
    fresh = sum(not o["stale"] for o in objects)
    if not objects:
        return f"테이블의 {seen:.0%}가 보입니다. 밝은 곳에 물건을 올려 보세요", green
    return f"테이블의 {seen:.0%}가 보입니다. 지금 보이는 물체 {fresh}개" + (f", 가려진 물체 {len(objects) - fresh}개" if fresh < len(objects) else ""), green


def draw(tab, pic, objects, moving, seen, now, scale, why=None):
    """Top view: right = +X, up = +Y."""
    img = pic.copy()
    age = cv2.resize(np.flipud(now - tab.t).astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    img[~np.isfinite(age)] = (40, 40, 40)
    old = np.isfinite(age) & (age > 3)
    img[old] = (img[old] * 0.5).astype(np.uint8)       # darker = old information
    px = lambda x, y: (int((x - tab.x0) * scale), int((tab.y1 - y) * scale))
    for o in objects:
        col = GREY if o["stale"] else ORANGE if o["at_edge"] else GREEN
        rect = cv2.boxPoints(((o["x"], o["y"]), tuple(o["size"]), o["angle"]))
        cv2.polylines(img, [np.array([px(*p) for p in rect], np.int32)], True, col, 2)
        x, y = px(o["x"], o["y"])
        tag = f"{o['id']}번 " + (f"{o['age_s']:.0f}초 전 위치" if o["stale"] else f"높이 {o['height'] / 10:.0f}cm")
        put(img, min(x + 8, img.shape[1] - 130), y - 24, tag, 17, (255, 255, 255), edge=tuple(int(c * 0.45) for c in col))
    text, back = advice(why, moving, seen, objects)
    top = np.full((46, img.shape[1], 3), back, np.uint8)
    put(top, 12, 8, text, 20, (255, 255, 255))
    foot = np.full((62, img.shape[1], 3), 245, np.uint8)
    legend(foot, 12, 4, [(GREEN, "지금 보이는 물체"), (GREY, "가려진 물체(마지막 위치)"), (ORANGE, "가장자리(손이나 팔일 수 있음)")])
    legend(foot, 12, 32, [((90, 90, 90), "어두운 곳 = 예전 모습"), ((40, 40, 40), "검은 곳 = 아직 못 봄")])
    put(foot, img.shape[1] - 250, 32, "Q = 닫기    C = 지도 지우기", 17, (60, 60, 60))
    return np.vstack([top, img, foot])


def warp_color(tab, color, K, T, scale):
    """Colour photo laid on the table plane (z = 0), same picture geometry as draw()."""
    w, h = int((tab.x1 - tab.x0) * scale), int((tab.y1 - tab.y0) * scale)
    Ti = np.linalg.inv(T)
    G = K @ np.column_stack([Ti[:3, 0], Ti[:3, 1], Ti[:3, 3]])           # table (x, y, 1) -> photo pixel
    M = G @ np.array([[1 / scale, 0, tab.x0], [0, -1 / scale, tab.y1], [0, 0, 1]])
    return cv2.warpPerspective(color, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def run(args):
    import rclpy
    import tf2_ros
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo, CompressedImage
    from std_msgs.msg import String
    if not SETUP.exists():
        raise SystemExit("run --setup scans/<empty scan session> once first")
    s = np.load(SETUP)
    clutter = np.load(CLUTTER) if CLUTTER.exists() else None
    tab = Table(s["box"], empty=s["empty"], min_height=args.min_height, clutter=None if clutter is None else clutter["clutter"])
    if clutter is not None:
        print(f"ignoring the cables of {clutter['session']}")
    mask, T_tc = s["mask"], s["T_tool0_camera"]
    rclpy.init()
    node = rclpy.create_node("live_table")
    buf = tf2_ros.Buffer()
    tf2_ros.TransformListener(buf, node)
    pub = node.create_publisher(String, "/table/objects", 5)
    last = {}
    cam = "/camera/aligned_depth_to_color/"
    node.create_subscription(CompressedImage, cam + "image_raw/compressedDepth", lambda m: last.__setitem__("d", m), qos_profile_sensor_data)
    node.create_subscription(CameraInfo, cam + "camera_info", lambda m: last.__setitem__("k", m), qos_profile_sensor_data)
    if args.share or not args.no_window:
        node.create_subscription(CompressedImage, "/camera/color/image_raw/compressed", lambda m: last.__setitem__("c", m), qos_profile_sensor_data)
    ex = SingleThreadedExecutor()
    ex.add_node(node)

    def spin():
        try:
            ex.spin()
        except ExternalShutdownException:
            pass
    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()

    def tool0(t_ns):
        tr = buf.lookup_transform("base_link", "tool0", Time(nanoseconds=int(t_ns))).transform
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w]).as_matrix()
        T[:3, 3] = [1000 * tr.translation.x, 1000 * tr.translation.y, 1000 * tr.translation.z]
        return T

    pic = np.full((int((tab.y1 - tab.y0) * args.scale), int((tab.x1 - tab.x0) * args.scale), 3), 40, np.uint8)
    seen, moving, used, told, n, cost = 0.0, False, 0, 0.0, 0, 0.0
    if not args.no_window:
        cv2.namedWindow("live table", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("live table", pic.shape[1], pic.shape[0] + 108)
        cv2.setWindowTitle("live table", "테이블 물체 (실시간)")
    start = time.time()
    print("live table: subscribing only, the robot is not commanded. Ctrl+C or q to quit")
    try:
        while rclpy.ok() and (args.seconds <= 0 or time.time() - start < args.seconds):
            t_loop = time.time()
            d, k = last.get("d"), last.get("k")
            why = None
            stamp = d.header.stamp.sec * 10**9 + d.header.stamp.nanosec if d else 0
            if d is None or k is None:
                why = "no camera depth yet"
            elif stamp == used:
                why = "camera depth stopped"
            else:
                try:
                    # the arm must have been still around the photo (TF 100 Hz; robot and camera share this PC's clock)
                    t_end = time.time() + 0.3
                    while True:
                        try:
                            A, B = tool0(stamp), tool0(stamp - 300_000_000)
                            break
                        except tf2_ros.TransformException:
                            if time.time() > t_end:
                                raise
                            time.sleep(0.02)
                    D = np.linalg.inv(A) @ B
                    turn = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
                    moving = bool(np.linalg.norm(D[:3, 3]) > 1.0 or turn > 0.15)
                    used = stamp
                    if not moving:
                        K = np.array(k.k).reshape(3, 3)
                        T = A @ T_tc
                        depth = cv2.imdecode(np.frombuffer(bytes(d.data)[12:], np.uint8), cv2.IMREAD_UNCHANGED)
                        if mask.shape != depth.shape:
                            raise SystemExit(f"camera is {depth.shape[1]}x{depth.shape[0]} but the gripper mask is "
                                             f"{mask.shape[1]}x{mask.shape[0]}: check the USB 3 port or redo --setup")
                        tab.look_through(depth, K, T, mask)
                        down = -T[2, 2] > LOOKS_DOWN       # turned to the wall: a hand before it must not become a thing on the table
                        h = tab.measure(depth, K, T, mask) if down else np.full_like(tab.h, np.nan)
                        seen = tab.update(h, stamp / 1e9)
                        n, cost = n + 1, cost + time.time() - t_loop
                        c = last.get("c")
                        if c is not None and down:
                            col = cv2.imdecode(np.frombuffer(bytes(c.data), np.uint8), cv2.IMREAD_COLOR)
                            if col is not None and T[2, 3] > 100:
                                new = warp_color(tab, col, K, T, args.scale)
                                vis = cv2.resize(np.flipud(np.isfinite(h)).astype(np.uint8), (pic.shape[1], pic.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                                vis &= new.max(2) > 0              # outside the photo the warp is black
                                pic[vis] = new[vis]
                except tf2_ros.TransformException as e:
                    why = f"no robot pose: {str(e)[:90]}"
            now = time.time()
            objs = tab.objects(now, args.stale)
            pub.publish(String(data=json.dumps(dict(t_ns=used, arm_moving=moving, seen=round(seen, 3), problem=why, objects=objs))))
            if args.share:
                share(tab, pic, now)
            if now - told > args.print_every:
                told = now
                print(f"[{now - start:6.1f}s] " + (why or ("arm moving" if moving else f"sees {seen:.0%}")) + f", {len(objs)} objects " +
                      "; ".join(f"#{o['id']} ({o['x']:.0f},{o['y']:.0f}) h{o['height']:.0f} {o['size']}{' old' if o['stale'] else ''}{' edge' if o['at_edge'] else ''}" for o in objs), flush=True)
            if args.no_window:
                time.sleep(max(0.0, 1 / args.hz - (time.time() - t_loop)))
            else:
                cv2.imshow("live table", draw(tab, pic, objs, moving, seen, now, args.scale, why))
                key = cv2.waitKey(max(1, int(1000 * (1 / args.hz - (time.time() - t_loop))))) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    tab.reset()
                    pic[:] = 40
    except KeyboardInterrupt:
        pass
    if n:
        print(f"{n} updates, {1000 * cost / n:.0f} ms each")
    if args.share:
        VIEW.unlink(missing_ok=True)
    ex.shutdown()
    rclpy.try_shutdown()
    spinner.join(timeout=2.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", metavar="SESSION", help="learn the empty table, gripper mask and camera mount from this scan")
    ap.add_argument("--mask-from", metavar="SESSION", help="with --setup: a scan at the live resolution (1280x720) for the gripper mask")
    ap.add_argument("--clutter", metavar="SESSION", help="ignore the cables on the table in this scan (no objects on it!); 'none' = forget them")
    ap.add_argument("--hz", type=float, default=2.0, help="updates per second")
    ap.add_argument("--min-height", type=float, default=12.0, help="higher than the empty table by this = object (mm)")
    ap.add_argument("--stale", type=float, default=3.0, help="seconds without being seen before an object is marked old")
    ap.add_argument("--scale", type=float, default=1.0, help="window pixels per mm")
    ap.add_argument("--print-every", type=float, default=2.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop by itself after this long (0 = never)")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--share", action="store_true", help="give the live picture to gaze_live.py, which shows it under the gaze (one window)")
    args = ap.parse_args()
    if args.clutter == "none":
        CLUTTER.unlink(missing_ok=True)
    elif args.clutter:
        learn_clutter(args.clutter)
    elif args.setup:
        setup(args.setup, json.loads((HERE / "workspace.json").read_text())["table_box_mm"], args.mask_from)
    else:
        run(args)


if __name__ == "__main__":
    main()
