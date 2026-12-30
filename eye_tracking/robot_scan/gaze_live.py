#!/usr/bin/env python3
"""Live gaze on the table and wall pictures.

Webcam (C270) -> MediaPipe face landmarks + head pose -> UniGaze-B gaze direction (ETH-XGaze normalization)
-> robot base frame with the webcam pose from webcam_calib.py -> where the gaze ray meets the table (z = table
height) or the wall (x = wall plane) -> a dot on the stitched table.png / wall.png of a scan session.

Objects: with live_table.py running beside it (.venv-map/bin/python robot_scan/live_table.py --share --no-window), the
live picture of the robot camera is the table background and the object looked at is
marked and published on /gaze/target (JSON: object, off_deg, ambiguous, eye, direction, point).
Calibration: key c (or --calibrate), with the robot: look into the lens of its camera at four places (gaze_zero.py). Places
confirmed later are added to it. Nothing has to be on the table.
Accuracy test with sounds: key t (or --test); needs coloured dots on white paper on the table. Look at the dots one by one, near row first, left to right; wait on dot 1,
each beep = move to the next dot (two beeps = next row), three = finished. Shows how far off the calibration in use is and keeps it; only without a
calibration the measured bias is applied.

No pictures are saved: webcam frames stay in memory (the test saves numbers only). The robot is not used. Run with the
gaze venv:
  ~/eyetrack/.venv/bin/python robot_scan/gaze_live.py                 # latest session with webcam_calib + mosaic
  ~/eyetrack/.venv/bin/python robot_scan/gaze_live.py --session scans/20261228_084255_sweep
Keys: q = quit, s = toggle smoothing, arrow keys = shift the gaze direction by 0.5 deg (bias test), 0 = reset,
      c = calibration, t = accuracy test, y / p = flip the sign of the model's yaw / pitch (convention check: the dot must follow the eyes).

Eye position: the head pose comes from the canonical MediaPipe face model, so its distance scales with the size of
the person's face. --face-scale corrects that; by default it is taken from the calibration session, where the
RealSense measured the real eye position at the same moment as the webcam photo (only right for that person).
"""
import argparse
import collections
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import gaze_confirm as gc  # noqa: E402
import gaze_zero as gz  # noqa: E402
import gaze_objects as go  # noqa: E402
import person  # noqa: E402
from ktext import legend, put  # noqa: E402
SCANS = ROOT / "scans"


def when(session):
    """'20261228_182116_sweep' -> '12-28 18:21'"""
    n = session.name
    return f"{n[4:6]}-{n[6:8]} {n[9:11]}:{n[11:13]}"


def find_webcam(name="C270"):
    for d in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            if name.lower() in open(f"{d}/name").read().lower():
                dev = "/dev/" + os.path.basename(d)
                cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
                ok = cap.isOpened() and cap.read()[0]
                cap.release()
                if ok:
                    return dev
        except OSError:
            pass
    return None


def latest_session():
    for s in sorted(SCANS.glob("*_sweep"), reverse=True):
        if (s / "webcam_calib" / "webcam_calib.json").exists():
            return s
    raise SystemExit("no scan session with a good webcam_calib/")


GOOD = {"table": 0.9, "wall": 0.35}      # share of the picture a scan must have seen (all rows: 0.97 and 0.46)


def picture_session(session, kind):
    # where the table / wall picture comes from: this scan, or the newest one that saw enough of it (a scan may
    # have been made for the webcam, the table or the wall only)
    def seen(s):
        f = s / "mosaic" / "mosaic.json"
        return ((json.loads(f.read_text()).get(kind) or {}).get("covered", 0.0)) if f.exists() else -1.0
    every = sorted(SCANS.glob("*_sweep"), reverse=True)
    for s in every if session is None else [session] + every:
        if seen(s) >= GOOD[kind]:
            return s
    if session is not None and seen(session) >= 0:
        return session
    if kind == "wall":
        return None
    raise SystemExit("no scan with a table picture (mosaic/)")


def newer_failed(session):
    # a later scan that photographed the user but gave no usable webcam pose: the older pose may be out of date.
    for s in sorted(SCANS.glob("*_sweep"), reverse=True):
        if s.name <= session.name:
            return None
        if any(s.glob("snaps/*look_user*")):
            return s
    return None


def face_center(norm):
    """Face centre and eye midpoint (webcam optical frame, mm) from the normalizer's last head pose."""
    hR = cv2.Rodrigues(norm.rvec)[0]
    Fc = hR @ norm.model3d.T + norm.tvec
    eyes = Fc[:, norm.EYE_CORNERS].mean(1)
    return np.mean([eyes, Fc[:, norm.NOSE].mean(1)], axis=0), eyes


def scale_from_session(gaze, session, T_bw):
    """Ratio real / model-estimated eye distance, from the calibration photos (RealSense eye position)."""
    cal = json.loads((session / "webcam_calib" / "webcam_calib.json").read_text())
    if not cal.get("eyes_mm"):
        return None
    eye_cam = T_bw[:3, :3].T @ (np.array(cal["eyes_mm"]) - T_bw[:3, 3])
    ratios = []
    for i, f in enumerate(sorted(session.glob("snaps/*look_user*/webcam.png"))):
        img = cv2.imread(str(f))
        gaze.norm.rvec = gaze.norm.tvec = None
        face, _ = gaze.norm(img, i + 1)
        if face is None:
            continue
        _, eyes = face_center(gaze.norm)
        ratios.append(np.linalg.norm(eye_cam) / np.linalg.norm(eyes))
    gaze.norm.rvec = gaze.norm.tvec = None
    return float(np.median(ratios)) if ratios else None


NEAR_BOX = 8.0                               # deg: a gaze that meets nothing and passes the box by less than this counts as meant for the box
LOW = 15.0                                   # lower than this above the table plane = the floor or noise, not a thing beside the table (mm)


class Beside:
    """The things beside the table on the map (the drawer box left of the wall), as a height picture from the scan. They are
    higher than the table, so the gaze ends on them earlier than on the table plane."""

    def __init__(self, high, map_box, px, table_box, table_z):
        self.x0, self.y1, self.px = map_box[0], map_box[3], px
        n = max(0, int((map_box[3] - table_box[3] - 20) / px))        # rows further out than the table
        self.high = high[:n].copy()
        body = (self.high > table_z + LOW).astype(np.uint8)
        body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))      # surfaces seen from the side are speckled
        body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        k, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(body, np.ones((61, 61), np.uint8)))      # rim pieces belong together
        self.found = []
        for i in range(1, k):
            m = body.astype(bool) & (lab == i)
            if m.sum() * px * px < 5000:
                continue
            v, u = np.nonzero(m)
            hull = np.zeros(m.shape, np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(np.stack([u, v], 1).astype(np.int32)), 1)
            top = float(np.nanpercentile(self.high[m], 90))              # the inside was hardly seen: as high as the rim
            self.high[(hull > 0) & ~(self.high > table_z + LOW)] = top
            self.found.append((map_box[0] + u.min() * px, map_box[0] + u.max() * px, map_box[3] - v.max() * px, map_box[3] - v.min() * px, top))
        self.high[~(self.high > table_z + LOW)] = np.nan
        self.top = float(np.nanmax(self.high)) if self.found else None

    def hit(self, o, g):
        if self.top is None or g[2] > -1e-6:
            return None
        t = np.arange(max(0.0, (self.top - o[2]) / g[2]), -o[2] / g[2], 2.0)
        p = o + t[:, None] * g
        u, v = ((p[:, 0] - self.x0) / self.px).astype(int), ((self.y1 - p[:, 1]) / self.px).astype(int)
        ok = (u >= 0) & (v >= 0) & (u < self.high.shape[1]) & (v < self.high.shape[0])
        ok[ok] = p[ok, 2] <= self.high[v[ok], u[ok]]                  # NaN = nothing there
        i = int(np.argmax(ok)) if ok.any() else None
        return None if i is None else (float(t[i]), "box", p[i])

    def near(self, o, g):
        """For a gaze that meets nothing: dict(off: degrees it passes the box by, point: on the gaze, over the middle of the box,
        lid: height), or None. A thing put on the box after the scan is not on the map:
        the robot looks along the gaze, and its depth picture tells what the gaze meets."""
        best = None
        for x0, x1, y0, y1, top in self.found:
            if x1 - x0 < 300 or y1 - y0 < 200 or g[1] < 1e-6:         # only the box itself
                continue
            x, y = np.meshgrid(np.linspace(x0, x1, 25), np.linspace(y0, y1, 17))
            lid = float(np.nanmedian(self.high[:, int((x0 - self.x0) / self.px):int((x1 - self.x0) / self.px)]))
            v = np.stack([x, y, np.full(x.shape, lid)], -1) - o
            off = math.degrees(math.acos(min(1.0, float((v @ g / np.linalg.norm(v, axis=-1)).max()))))
            p = o + g * ((y0 + y1) / 2 - o[1]) / g[1]
            if off < NEAR_BOX and p[2] > lid and (best is None or off < best["off"]):
                best = dict(off=off, point=p, lid=lid)
        return best


def hit(o, g, table_z, table_box, wall_x, wall_box, beside=None):
    """Nearest of: things beside the table, table plane z = table_z inside table_box, wall plane x = wall_x inside wall_box."""
    best = beside.hit(o, g) if beside else None
    if g[2] < -1e-6:
        t = (table_z - o[2]) / g[2]
        p = o + t * g
        if t > 0 and (best is None or t < best[0]) and table_box[0] <= p[0] <= table_box[1] and table_box[2] <= p[1] <= table_box[3]:
            best = (t, "table", p)
    if wall_x is not None and g[0] > 1e-6:
        t = (wall_x - o[0]) / g[0]
        p = o + t * g
        if t > 0 and wall_box[0] <= p[1] <= wall_box[1] and wall_box[2] <= p[2] <= wall_box[3]:
            if best is None or t < best[0]:
                best = (t, "wall", p)
    return best


WAIT_S = 30.0                        # an unanswered question before the robot goes disappears after this
TOO_TALL = 240.0                     # mm: above things higher than this the robot has no view of the table that keeps 10 cm free
LIVE = Path(os.environ.get("XDG_RUNTIME_DIR") or "/dev/shm") / "eyetrack_live_table.npy"      # written by live_table.py --share


def note(text):
    """A line in the robot's log: what was asked before it goes, and the answer."""
    print("robot " + text, flush=True)
    with gc.LOG.with_name("robot_look_log.txt").open("a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + text + "\n")


def in_the_way(wait, objs):
    """Too high right now, or remembered from before and not seen now."""
    return [x for x in objs if x["height"] > (wait["low"] if x["stale"] else TOO_TALL)]


def wait_text(wait, objs, now):
    """The question before the robot goes: (text, BGR background)."""
    orange, red = (0, 90, 200), (0, 0, 190)
    high = in_the_way(wait, objs)
    here = [x for x in high if not x["stale"]]
    if here:
        return f"테이블 위에 높이 {max(x['height'] for x in here) / 10:.0f}cm인 것이 보입니다 (손이나 팔일 수 있음). 치워 주세요   Esc = 취소", red
    if high:
        x = max(high, key=lambda x: x["height"])
        return f"{x['age_s']:.0f}초 전에 높이 {x['height'] / 10:.0f}cm인 것이 보였습니다. 지금은 비어 있나요?   스페이스 = 비었음, 보러 가기   Esc = 취소", orange
    return "이제 비어 보입니다.   스페이스 = 보러 가기 (로봇이 움직입니다)   Esc = 취소", orange


class LastLook:
    """The last steady look at the wall and the last chosen object, kept on the picture for a while: whoever looks at the
    screen to see the result no longer looks at the wall, so the live circle is gone by then."""
    KEEP = 15.0

    def __init__(self):
        self.run, self.wall, self.obj = [], None, None      # wall: (t, point), obj: (t, object)

    def add(self, now, kind, point, target):
        if target is not None:
            self.obj = (now, dict(target))
        if kind != "wall":
            self.run = []
            return
        self.run = [r for r in self.run if now - r[0] < 1.0] + [(now, np.asarray(point, float))]
        P = np.array([p for _, p in self.run])
        mid = np.median(P, 0)
        if len(P) >= 8 and now - self.run[0][0] > 0.7 and np.median(np.linalg.norm(P - mid, axis=1)) < 50:
            self.wall = (now, mid)

    def get(self, now):
        """(wall look, object) that are over but still worth showing"""
        return [x if x and 0.5 < now - x[0] < self.KEEP else None for x in (self.wall, self.obj)]


class LiveTable:
    """Table map kept up to date: what the robot camera sees is laid over the scan photo and STAYS there when the camera
    looks elsewhere. Places not seen since the start keep the paler scan photo. Blue line = what is seen right now."""

    def __init__(self, scan_pic, part=None):
        """part: rows and columns (slices) of the picture that the live table covers; the map may show more than the table."""
        self.part = part or (slice(None), slice(None))
        grey = cv2.cvtColor(cv2.cvtColor(scan_pic, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        self.pale = (0.35 * grey + 0.35 * scan_pic + 0.3 * 255 * 0.45).astype(np.uint8)
        self.scan, self.stamp, self.pic, self.on = scan_pic, None, scan_pic, False

    def get(self, now):
        try:
            t = LIVE.stat().st_mtime
            if now - t > 3.0:
                raise OSError
            if t != self.stamp:
                a = np.load(LIVE)
                h, w = self.scan[self.part].shape[:2]
                rgb = cv2.resize(a[:, :, :3], (w, h))
                m = cv2.resize(a[:, :, 3], (w, h), interpolation=cv2.INTER_NEAREST)
                out = self.pale.copy()
                part = out[self.part]                      # a view: painting it paints the map
                part[m > 0] = rgb[m > 0]
                edge = cv2.morphologyEx((m == 255).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                part[edge > 0] = (255, 200, 0)
                self.stamp, self.pic = t, out
            self.on = True
        except (OSError, ValueError, EOFError):
            self.pic, self.on, self.stamp = self.scan, False, None
        return self.pic


def advice(face, h, target, objs, problem, old_pose, calibrated, feed=None, over=None):
    """What the user should know or do right now: (text, BGR background). h = where the gaze ray meets something."""
    red, blue, green, brown = (60, 40, 200), (150, 90, 30), (70, 120, 30), (20, 100, 170)
    if not face:
        return "얼굴이 안 보입니다. 웹캠 앞에 서서 얼굴을 웹캠 쪽으로 두세요", red
    if old_pose:
        return "예전 웹캠 위치를 쓰고 있습니다. 웹캠을 옮겼다면 닫고 '웹캠 위치'를 다시 보정하세요", red
    if not calibrated:
        return "시선 보정 전이라 위치가 많이 어긋납니다. C 키를 누르면 시선 보정을 시작합니다", brown
    if target:
        return f"{target['id']}번 물체를 보고 있습니다", green
    if feed and not problem and feed.get("seen", 1) < 0.05 and not feed.get("arm_moving"):
        return "로봇 카메라가 테이블을 보고 있지 않아 실시간 영상이 없습니다. 조그로 테이블을 내려다보게 하세요", brown
    if h is None and over:
        return "박스 위쪽을 보고 있습니다. 스페이스 = 그 방향을 로봇으로 확인", blue
    if h is None:
        return "테이블과 벽이 아닌 곳을 보고 있습니다", blue
    if h[1] == "wall":
        return "벽을 보고 있습니다", blue
    if h[1] == "box":
        return "벽 왼쪽 박스를 보고 있습니다", blue
    if problem:
        return "테이블을 보고 있습니다. 로봇 카메라 영상이 들어와야 물체가 표시됩니다", brown
    if not objs:
        return "테이블을 보고 있습니다. 찾은 물체가 없습니다", blue
    return "테이블을 보고 있습니다. 물체를 1초쯤 바라보면 골라집니다", blue


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=None, help="scan session with webcam_calib/ and mosaic/ (default: latest)")
    ap.add_argument("--webcam", default="auto", help="auto (C270) or /dev/videoN")
    ap.add_argument("--face-scale", type=float, default=None,
                    help="real / model eye distance (default: from the calibration session, else 1.0)")
    ap.add_argument("--smooth", type=float, default=0.3, help="median over this many seconds (0 = off)")
    ap.add_argument("--trail", type=float, default=1.5, help="seconds of faded earlier points")
    ap.add_argument("--yaw-offset", type=float, default=0.0, help="deg, added to the gaze direction (bias)")
    ap.add_argument("--pitch-offset", type=float, default=0.0, help="deg, added to the gaze direction (bias)")
    ap.add_argument("--bias", choices=["none", "last"], default="none", help="last: use the bias of the latest accuracy test (same person)")
    ap.add_argument("--test", action="store_true", help="start the accuracy test right away")
    ap.add_argument("--calibrate", action="store_true",
                    help="gaze calibration: look into the lens of the robot camera at four places (the robot MOVES; hold the emergency stop)")
    ap.add_argument("--pick-deg", type=float, default=5.0, help="an object further than this from the gaze ray is not picked (deg)")
    ap.add_argument("--user", default=person.key(), help="who looks, see person.py: P01, P01+glasses, P01-glasses. Never a name. Default: chosen in the calibration window")
    ap.add_argument("--no-learn", action="store_true", help="do not add confirmed places to the calibration")
    ap.add_argument("--robot", action="store_true",
                    help="space: the robot turns its camera to the place looked at before asking (it MOVES; hold the emergency stop)")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop by itself after this long (0 = never)")
    ap.add_argument("--height", type=int, default=640, help="display height of the table / wall pictures (px)")
    args = ap.parse_args()

    session = Path(args.session) if args.session else latest_session()
    cal = json.loads((session / "webcam_calib" / "webcam_calib.json").read_text())
    pin = session if args.session else None                 # default: the newest good picture of each
    pics, wall_pics = picture_session(pin, "table"), picture_session(pin, "wall")
    mos = json.loads((pics / "mosaic" / "mosaic.json").read_text())
    failed = None if args.session else newer_failed(session)
    if failed:
        print(f"WARNING: the later scan {failed.name} found no webcam pose. Using {session.name}: "
              "if the webcam moved since then, the gaze point is WRONG. Calibrate the webcam again")
    T_bw = np.array(cal["T_base_webcam"])
    K = np.array(cal["K"])
    W, H = cal.get("image_size") or [1280, 720]
    hfov = math.degrees(2 * math.atan(W / 2 / K[0, 0]))
    px = mos["px_mm"]
    tx0, tx1 = mos["table"]["x_mm"]
    ty0, ty1 = mos["table"]["y_mm"]
    table_z = mos.get("table_z_mm", 0.0)
    wall = (json.loads((wall_pics / "mosaic" / "mosaic.json").read_text()) if wall_pics else mos).get("wall") or {}
    ws = json.loads((HERE / "workspace.json").read_text()) if (HERE / "workspace.json").exists() else {}
    wall_x = ws.get("wall_x_mm", wall.get("x_mm"))
    wy0, wy1 = wall.get("y_mm", [-770, 560])
    wz0, wz1 = wall.get("z_mm", [-21, 670])
    table_img = cv2.imread(str(pics / "mosaic" / "table_raw.png"))
    wall_img = cv2.imread(str(wall_pics / "mosaic" / "wall_raw.png")) if wall_pics else None
    print(f"session {session.name}: webcam at {np.round(T_bw[:3, 3]).astype(int).tolist()} mm, hfov {hfov:.1f} deg, "
          f"table z {table_z:.0f} mm, wall x {wall_x}, table picture {pics.name}, wall picture {wall_pics.name if wall_pics else 'none'}")

    from adapters_gpu import UniGazeAdapter, pitchyaw_to_vec, vec_to_yawpitch
    print("loading UniGaze-B ...")
    gaze = UniGazeAdapter(hfov=hfov)
    scale = args.face_scale or scale_from_session(gaze, session, T_bw) or 1.0
    print(f"face scale {scale:.3f} ({'given' if args.face_scale else 'from the calibration photos' if scale != 1.0 else 'none'})")

    dev = find_webcam() if args.webcam == "auto" else args.webcam
    if dev is None:
        raise SystemExit("webcam not found, or another program is using it")
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    print(f"webcam {dev} ({int(cap.get(3))}x{int(cap.get(4))}). Window: q = quit")

    # display geometry
    sT = args.height / table_img.shape[0]
    T_disp = cv2.resize(table_img, None, fx=sT, fy=sT)
    if wall_img is not None:
        sW = args.height / wall_img.shape[0]
        W_disp = cv2.resize(wall_img, None, fx=sW, fy=sW)
    lx0, lx1, ly0, ly1 = [float(v) for v in ws.get("table_box_mm", (tx0, tx1, ty0, ty1))]                 # the table itself, as live_table.py shows it
    lx0, lx1, ly0, ly1 = max(lx0, tx0), min(lx1, tx1), max(ly0, ty0), min(ly1, ty1)
    kx, ky = T_disp.shape[1] / (tx1 - tx0), T_disp.shape[0] / (ty1 - ty0)
    live = LiveTable(T_disp, (slice(round((ty1 - ly1) * ky), round((ty1 - ly0) * ky)), slice(round((lx0 - tx0) * kx), round((lx1 - tx0) * kx))))
    looks = LastLook()
    f = pics / "mosaic" / "table_height.npy"
    beside = Beside(np.load(f), (tx0, tx1, ty0, ty1), px, (lx0, lx1, ly0, ly1), table_z) if f.exists() else None
    print("beside the table: " + ("; ".join("x %.0f..%.0f y %.0f..%.0f, %.0f mm high" % b for b in beside.found) or "nothing" if beside else
                                  "not in this scan (made before the wider map)"))
    hist = collections.deque()            # (t, kind, point)
    yaw_off, pitch_off = args.yaw_offset, args.pitch_offset
    model = None                          # correction from an older calibration with points (go.correction)
    zero = None                           # gaze zero with the robot lens (gaze_zero.py), used instead of model
    if args.bias == "last":
        b = go.latest_bias(args.user)
        if b:
            model = b[3]
            if model and "turn" in model:
                zero, model = gz.Zero.load(b[2], hfov), None
            elif model is None:
                yaw_off, pitch_off = b[0], b[1]
            print(f"bias from {b[2].name}: yaw {b[0]:+.1f}, pitch {b[1]:+.1f} deg" + (" (calibration)" if model or zero else ""))
            if json.loads(b[2].read_text()).get("session") != session.name:
                print("WARNING: that bias was measured with another webcam calibration: do the accuracy test again")
        else:
            print(f"no calibration of {args.user}: no bias used")
    ysign, psign = 1.0, 1.0
    feed, dwell, rays, target, told = go.ObjectFeed(), go.Dwell(), collections.deque(), None, 0.0
    dots, no_points = go.table_points(table_img, (tx0, tx1, ty0, ty1))
    print(("STOP: " if args.test else "accuracy test not possible: ") + no_points if no_points else f"{len(dots)} dots on the table picture", flush=True)
    if no_points and args.test:
        raise SystemExit(1)
    test = go.AccuracyTest(T_bw, table_z, dots) if args.test else None
    robot = gc.RobotLook() if (args.robot or args.calibrate) and not args.no_window else None
    sam = gc.gaze_sam.Sam() if robot else None            # finds the things in the photos the robot takes
    wait, last_go, dropped = None, None, set()            # question before the robot goes; how to go again; ids the user said are gone
    ask, sure, hint, looked = None, None, (0.0, ""), collections.deque()       # looked: (t, eye, Rn, raw yaw, raw pitch, eye dir)
    smooth_on = args.smooth > 0
    t0 = time.time()
    fps_t, fps_n, fps = time.time(), 0, 0.0
    win = "gaze on table / wall"
    calib = gz.LensLooks(robot, gz.Zero(args.user, session.name, hfov), gc.in_words) if args.calibrate and robot else None
    if calib is None and not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setWindowTitle(win, f"보고 있는 곳 (실시간)  ·  {person.words(args.user)}")

    def table_px(p):
        return int((p[0] - tx0) / px * sT), int((ty1 - p[1]) / px * sT)

    def wall_px(p):
        return int((wy1 - p[1]) / px * sW), int((wz1 - p[2]) / px * sW)

    while True:
        ok, frame = cap.read()
        if not ok:
            if ask and not ask.over:                      # no webcam picture: the key that stops the robot must still work
                ask.step(feed.objects()[0], cv2.waitKeyEx(1))
            time.sleep(0.01)
            continue
        now = time.time()
        if args.seconds > 0 and now - t0 > args.seconds:
            break
        hole, taking = test.step(now) if test else (None, False)
        objs, obj_problem = feed.objects()
        t_ms = int((now - t0) * 1000) + 100
        info, h = "얼굴 없음", None
        cam_small = cv2.resize(frame, (320, 180))
        face, Rn = gaze.norm(frame, t_ms)
        if face is not None:
            with gaze.torch.no_grad():
                a, b = gaze.predict(face)                 # model output (pitch, yaw) in the normalized frame
            # bias offsets act in the normalized (face) frame; sign flips are a convention check
            c_cam, _ = face_center(gaze.norm)
            c_cam = c_cam * scale
            o = T_bw[:3, :3] @ c_cam + T_bw[:3, 3]
            dy, dp = go.correction(model, ysign * b, psign * a, eye=o)
            yn, pn = ysign * b + dy + math.radians(yaw_off), psign * a + dp + math.radians(pitch_off)
            g_cam = Rn.T @ pitchyaw_to_vec(pn, yn)        # from the eye outwards, webcam optical frame
            g_cam /= np.linalg.norm(g_cam)
            g = T_bw[:3, :3] @ g_cam
            if zero:                                      # the lens calibration gives the robot direction itself
                g = gz.apply(zero.model, Rn.T @ go.vec(ysign * b + math.radians(yaw_off), psign * a + math.radians(pitch_off)))
                g_cam = T_bw[:3, :3].T @ g
            if taking:
                test.add(hole, o, Rn, ysign * b, psign * a)
            if calib and calib.taking(now):
                calib.add(o, Rn, ysign * b, psign * a)
            rays.append((now, o, g))
            looked.append((now, o, Rn, ysign * b, psign * a, g, gaze.norm.rvec.ravel().copy()))
            h = hit(o, g, table_z, (lx0, lx1, ly0, ly1), wall_x, (wy0, wy1, wz0, wz1), beside)
            if h:
                hist.append((now, h[1], h[2]))
                info = f"{dict(table='테이블', wall='벽', box='박스')[h[1]]} x {h[2][0]:.0f} y {h[2][1]:.0f} z {h[2][2]:.0f}mm"
            else:
                info = "테이블과 벽 밖"
            info += f"    웹캠에서 얼굴까지 {np.linalg.norm(c_cam) / 10:.0f}cm"
            # gaze arrow on the webcam thumbnail
            sx = 320 / frame.shape[1]
            p0 = K @ c_cam
            p1 = K @ (c_cam + 150 * g_cam)
            if p0[2] > 0 and p1[2] > 0:
                a = (int(p0[0] / p0[2] * sx), int(p0[1] / p0[2] * sx))
                b = (int(p1[0] / p1[2] * sx), int(p1[1] / p1[2] * sx))
                cv2.arrowedLine(cam_small, a, b, (0, 0, 255), 2, tipLength=0.25)
        if calib:                                         # its own window; the live gaze is not shown meanwhile
            calib.step(now, cv2.waitKeyEx(1), face is not None)
            if calib.over:
                if calib.answer:
                    zero, model, yaw_off, pitch_off = calib.answer, None, 0.0, 0.0
                    print(f"saved {zero.file} (numbers only), error mean {np.mean(zero.errors):.1f} deg"
                          + ("" if zero.shift else ", shift of this person not known yet: confirm 6 places"), flush=True)
                    print("the measured bias is now used", flush=True)
                calib = None
                if args.calibrate:
                    break
            continue
        while looked and now - looked[0][0] > 0.7:
            looked.popleft()
        # a thing the user said is gone stays away until the camera really sees it again; only the log keeps it
        dropped -= {x["id"] for x in objs if not x["stale"]}
        objs = [x for x in objs if x["id"] not in dropped]
        if ask:                                           # its own window; the live gaze waits meanwhile
            if not ask.quiet and not ask.over:
                ask.step(objs, cv2.waitKeyEx(1))
            if ask.over:
                if ask.refused:
                    hint = (now + 6, ask.refused)         # shown for 10 s
                    if "too low" in str(robot.d.get("why")) and any(x["stale"] and x["height"] > 60 for x in objs):
                        wait = dict(t=now, ask=["old"], go=last_go, low=60.0)      # only things not seen now were in the way: ask about them
                if ask.answer:
                    d = gc.save(ask.answer, ask.surface, ask.sample, session.name, args.user)
                    feed.confirmed({k: d[k] for k in ("t", "surface", "kind", "name", "point", "measured")})
                    sure = (now, ask.surface, ask.answer)
                    # "where the gaze hits" is the calibration's own answer: learning from it would only make its error firm
                    own = d["kind"] == "point" and d["name"] != "클릭한 곳"
                    if own and zero:
                        print("gaze zero: nothing learned from the gaze's own point (choose an object or click the true place)", flush=True)
                    if zero and ask.sample and not own and not args.no_learn:
                        off_by, used = zero.learn(ask.sample, d["point"])
                        print(f"gaze zero: this look was {off_by:.1f} deg off, " + (f"added ({len(zero.names)} looks)" if used else "too far, not used"), flush=True)
                    print(f"confirmed: {d['name']} {d['point']}", flush=True)
                ask = None
                rays.clear()
                looked.clear()
                hist.clear()
                continue
            if not ask.quiet:
                continue                                  # quiet: the robot moves, the live view goes on and gets the keys below
        while rays and now - rays[0][0] > max(args.smooth, 0.001):
            rays.popleft()
        found = off = None
        if rays and face is not None:
            om, gm = np.median([x[1] for x in rays], 0), np.median([x[2] for x in rays], 0)
            gm = gm / np.linalg.norm(gm)
            found, off, unsure = go.pick(om, gm, objs, args.pick_deg, table_z)
        held = dwell.add(now, found["id"] if found else None)
        target = next((x for x in objs if x["id"] == held), None) if held is not None else None
        looks.add(now, h[1] if h else None, h[2] if h else None, target)
        if rays and face is not None and ask is None:     # nothing for other programs while the robot goes and looks
            near = target is not None and found is not None and found["id"] == target["id"]
            feed.publish(dict(t=now, object=target, off_deg=round(off, 2) if near else None, ambiguous=unsure if near else None,
                              eye=om.round(1).tolist(), direction=gm.round(4).tolist(),
                              surface=h[1] if h else None, point=h[2].round(1).tolist() if h else None))
        if test and test.done:
            res = go.evaluate_order(test.samples, test.targets, T_bw, table_z)
            print(go.report(res), flush=True)
            now_ok = go.check_model(test.samples, zero.model if zero else model, test.targets, T_bw, table_z, res.get("order_shift", 0)) if res and (zero or model) else None
            f = go.save(res, test.samples, T_bw, table_z, dict(session=session.name, face_scale=scale, kind="test", calibration_in_use=now_ok))
            print(f"saved {f} (numbers only)")
            if res:
                if model is None and zero is None:
                    yaw_off, pitch_off = res["bias_yaw_deg"], res["bias_pitch_deg"]
                    print("the measured bias is now used")
                else:                                     # a test measures; it must not replace the calibration (table AND wall)
                    print("the calibration stays in use" + (f"; it is off by {now_ok['corrected']['mm_median']:.0f} mm (median)" if now_ok else ""))
                shot = go.draw_result(now_ok or res, table_img, (tx0, tx1, ty0, ty1), px)
                cv2.imwrite(str(f.with_suffix(".png")), shot)
                print(f"picture {f.with_suffix('.png')}")
                if not args.no_window:
                    cv2.namedWindow("accuracy result", cv2.WINDOW_NORMAL)
                    cv2.setWindowTitle("accuracy result", "정확도 결과")
                    cv2.imshow("accuracy result", shot)
            test = None
        obj_text = (f"looking at object #{target['id']} ({target['x']:.0f}, {target['y']:.0f})" if target else
                    obj_problem or f"{len(objs)} objects, none looked at")
        if args.no_window:
            fps_n += 1
            if now - told > 2:
                fps, fps_n, told = fps_n / (now - (told or t0)), 0, now
                print(f"{fps:.0f} fps  {info}  |  {obj_text}", flush=True)
            continue
        while hist and now - hist[0][0] > max(args.trail, args.smooth):
            hist.popleft()

        tv = live.get(now).copy()
        wv = W_disp.copy() if wall_img is not None else None
        for t, kind, p in hist:
            if now - t > args.trail:
                continue
            if kind != "wall":
                cv2.circle(tv, table_px(p), 3, (0, 200, 255), -1)
            elif wv is not None:
                cv2.circle(wv, wall_px(p), 3, (0, 200, 255), -1)
        recent = [(k, p) for t, k, p in hist if now - t <= (args.smooth if smooth_on else 0.0001)]
        if recent:
            kinds = [k for k, _ in recent]
            kind = max(set(kinds), key=kinds.count)
            pm = np.median(np.array([p for k, p in recent if k == kind]), axis=0)
            if kind != "wall":
                cv2.circle(tv, table_px(pm), 14, (0, 0, 255), 3)
            elif wv is not None:
                cv2.circle(wv, wall_px(pm), 14, (0, 0, 255), 3)

        for x in objs:                                   # objects from live_table.py
            on = target is not None and x["id"] == target["id"]
            col = (0, 0, 255) if on else (140, 140, 140) if x["stale"] or x["at_edge"] else (0, 200, 0)
            box = cv2.boxPoints(((x["x"], x["y"]), tuple(map(float, x["size"])), float(x["angle"])))
            cv2.polylines(tv, [np.array([table_px(q) for q in box], np.int32)], True, col, 4 if on else 2)
            put(tv, *table_px((x["x"] + 25, x["y"] + 40)), f"{x['id']}번", 19, (255, 255, 255), edge=tuple(int(c * 0.5) for c in col))
        was_wall, was_obj = looks.get(now)
        violet = (200, 40, 160)
        if was_wall and wv is not None:
            u, v = wall_px(was_wall[1])
            cv2.circle(wv, (u, v), 22, violet, 4)
            put(wv, u + 28, v - 14, f"{now - was_wall[0]:.0f}초 전에 본 곳", 20, (255, 255, 255), edge=violet)
        if was_obj and target is None:
            x = was_obj[1]
            u, v = table_px((x["x"], x["y"]))
            cv2.circle(tv, (u, v), 34, violet, 4)
            put(tv, u + 38, v - 14, f"{now - was_obj[0]:.0f}초 전에 본 물체", 20, (255, 255, 255), edge=violet)
        if sure and (sure[1] == "table" or wv is not None):
            pic, (u, v) = (tv, table_px(sure[2]["point"])) if sure[1] != "wall" else (wv, wall_px(sure[2]["point"]))
            cv2.drawMarker(pic, (u, v), (0, 170, 0), cv2.MARKER_TILTED_CROSS, 30, 6)
            put(pic, u + 22, v + 8, "확정한 곳", 20, (255, 255, 255), edge=(0, 110, 0))
        if test and 0 <= hole < len(test.targets):
            cv2.circle(tv, table_px(test.targets[hole]), 20, (255, 0, 255) if taking else (255, 180, 255), 4)
        top = np.hstack([tv, np.full((tv.shape[0], 12, 3), 255, np.uint8), wv]) if wv is not None else tv
        tv_ = top                                         # both pictures side by side
        bar = np.full((190, top.shape[1], 3), 255, np.uint8)
        bar[5:185, 5:325] = cam_small
        fps_n += 1
        if now - fps_t >= 1.0:
            fps, fps_n, fps_t = fps_n / (now - fps_t), 0, now
        if test:
            text, back = (("정확도 검사: 가까운 줄 왼쪽의 1번 점을 보고 기다리세요" if hole < 0 else
                           f"정확도 검사: {min(hole + 1, len(test.targets))}번 점" + ("을 계속 보세요" if taking else "으로 눈을 옮기세요")), (150, 90, 30))
        else:
            text, back = advice(face is not None, h, target, objs, obj_problem, failed is not None,
                                model is not None or zero is not None or yaw_off != 0 or pitch_off != 0, feed.data,
                                over=beside.near(om, gm) if beside and h is None and rays and face is not None else None)
            if sure and now - sure[0] < 5:
                text, back = f"확정했습니다: {sure[2]['name']}", (40, 130, 40)
            if robot and robot.away:
                text, back = "로봇이 홈 위치가 아닙니다.  스페이스 = 홈 위치로 (로봇이 움직입니다)", (0, 0, 190)
            if now - hint[0] < 4:
                text, back = hint[1], (0, 90, 200)
            if wait:
                text, back = wait_text(wait, objs, now)
            if ask:
                text, back = ask.banner()
        if gc.TELL:                                       # shown by gaze_app.py instead of the window below
            steady = bool(rays) and face is not None
            gc.TELL(dict(text=text, colour=back, face=face is not None, eye=om if steady else None, way=gm if steady else None,
                         hit=[h[1], h[2]] if h else None, objects=objs, target=target["id"] if target else None, table_z=table_z,
                         robot=robot.state if robot else None, away=bool(robot and robot.away), asking=bool(ask or wait), fps=round(fps),
                         sure=[sure[2]["name"], sure[2]["point"]] if sure and now - sure[0] < 5 else None))
        head = np.full((52, top.shape[1], 3), back, np.uint8)
        put(head, 14, 9, text, 23, (255, 255, 255))
        legend(bar, 345, 14, [((0, 0, 255), "빨간 원 = 보고 있는 곳, 빨간 상자 = 보고 있는 물체"),
                              ((200, 40, 160), "보라 원 = 방금 본 곳 (15초 동안 남음)")], 19)
        legend(bar, 345, 48, [((0, 200, 0), "지금 보이는 물체"), ((140, 140, 140), "가려졌거나 가장자리에 있는 물체")], 19)
        put(tv_, 10, 8, "테이블: 하늘색 선 안쪽 = 지금 카메라에 보이는 곳" if live.on else f"테이블: {when(pics)} 스캔 사진 (실시간 아님)", 19,
            (255, 255, 255), edge=(30, 110, 30) if live.on else (60, 60, 60))
        if wv is not None:
            put(tv_, tv.shape[1] + 22, 8, f"벽: {when(wall_pics)} 스캔 사진 (실시간 아님)", 19, (255, 255, 255), edge=(60, 60, 60))
        put(bar, 345, 82, "흐린 곳 = 아직 갱신 안 됨 (스캔 사진)     선명한 곳 = 카메라가 본 최신 모습" if live.on else
            "왼쪽 = 위에서 본 테이블     오른쪽 = 앞쪽 벽", 19, (60, 60, 60))
        put(bar, 345, 116, "스페이스 = 지금 보는 곳 확인" + (" (로봇이 움직입니다)" if robot else "") + "     Q = 닫기     C = 시선 보정     T = 정확도 검사", 19, (60, 60, 60))
        put(bar, 345, 154, f"초당 {fps:.0f}장    {info}    보정 {'사용 중' if model or zero else f'좌우 {yaw_off:+.1f} 상하 {pitch_off:+.1f}도'} (화살표 = 조절, 0 = 지우기)"
                           f"    부호 {'+' if ysign > 0 else '-'}{'+' if psign > 0 else '-'} (Y, P)    흔들림 줄이기 {'켬' if smooth_on else '끔'} (S)", 14, (130, 130, 130))
        top = np.vstack([head, top])
        cv2.imshow(win, np.vstack([top, bar]))
        k = cv2.waitKeyEx(1)
        if ask:                                           # every key belongs to the moving robot: stop, cancel, go back
            ask.step(objs, k)
            continue
        if wait:                                          # a question before the robot goes; nothing moves until space
            high = in_the_way(wait, objs)
            if k == 27 or now - wait["t"] > WAIT_S:
                note(f"answer: not going ({wait['ask'][0]})")
                wait = None
            elif k == 32 and now - wait["t"] > 0.7:       # not the key that asked
                if wait["ask"][0] == "old":
                    if any(not x["stale"] for x in high):
                        continue                          # it stands there right now: first take it away
                    dropped |= {x["id"] for x in high}
                    objs = [x for x in objs if x["id"] not in dropped]
                    note(f"answer: nothing there, forgotten: {high}")
                wait["ask"].pop(0)
                wait["t"] = now
                if not wait["ask"]:
                    last_go, wait = wait["go"], None
                    ask = last_go(objs)
            continue
        if k in (ord("q"), 27):
            break
        if k == 32 and test is None and not (robot and robot.away):     # away: space brings it back first (below)
            surface = point = None
            if len(looked) >= 8:                          # the steady last 0.7 s
                om, gm = np.median([x[1] for x in looked], 0), np.median([x[5] for x in looked], 0)
                gm /= np.linalg.norm(gm)
                hh = hit(om, gm, table_z, (lx0, lx1, ly0, ly1), wall_x, (wy0, wy1, wz0, wz1), beside)
                over = beside.near(om, gm) if beside and hh is None else None
                if hh:
                    surface, point = hh[1], hh[2]
                elif over:
                    surface, point = "box", over["point"]
                    note(f"gaze passes the box by {over['off']:.1f} deg: looks along it at {point.round().tolist()}")
                else:
                    note(f"space, but the gaze meets nothing: eye {om.round(0).tolist()} way {gm.round(3).tolist()}")
            if surface is None or (surface == "wall" and wall_img is None):
                hint = (now, "테이블이나 벽을 보면서 스페이스를 누르세요")
            else:
                yp = np.median([x[3:5] for x in looked], 0)
                mid = min(looked, key=lambda x: np.hypot(x[3] - yp[0], x[4] - yp[1]))
                sample = dict(eye=mid[1].round(1).tolist(), Rn=np.round(mid[2], 5).ravel().tolist(), yaw=float(yp[0]), pitch=float(yp[1]),
                              gaze_point=np.round(point, 1).tolist(), n=len(looked),
                              head=np.round(mid[6], 4).tolist())           # head turn (rotation vector, webcam frame)
                box = surface == "box"                    # beside the table: drawn on the table picture
                surface = "table" if box else surface
                near = gc.places(om, gm, surface, point, objs, [], table_z)   # no stickers: they come from the scan and may be gone
                size = (int(round(tx1 - tx0)), int(round(ty1 - ty0))) if surface == "table" else (int(round(wy1 - wy0)), int(round(wz1 - wz0)))
                src = cv2.resize(live.get(now) if surface == "table" else wall_img, size)
                corner = (tx0, ty1) if surface == "table" else (wy1, wz1)
                if box:
                    near[-1]["name"] = "시선이 지나가는 곳" if over else "박스에서 시선이 닿은 곳"
                    near = near[-1:]                      # nothing of the table: the robot looks where the gaze hits the box
                plane = wall_x if surface == "wall" else over["lid"] if over else float(point[2]) if box else table_z

                def go_look(objs, a=(surface, near, sample), pic=(src, surface, corner), plane=plane, to="box" if box else None):
                    tall = max([x["height"] for x in objs], default=0.0)
                    return gc.Confirm(*a, lambda q: gc.MapView(pic[0], pic[1], q["point"], pic[2]), robot, table_z + tall + 100, plane, sam=sam, to=to)
                last_go = go_look
                first = [] if robot is None else (["old"] if any(x["height"] > TOO_TALL for x in objs) else [])
                if first:                                 # the user looks and answers, then the robot goes and takes a new picture
                    wait = dict(t=now, ask=first, go=go_look, low=TOO_TALL)
                    note(f"asks first: {first} {[x for x in objs if x['height'] > TOO_TALL]}")
                else:
                    ask = go_look(objs)
        going_home = k == 32 and robot is not None and robot.away and not robot.busy() and test is None
        if going_home:
            mid = np.array([(tx0 + tx1) / 2, (ty0 + ty1) / 2, table_z])
            src = cv2.resize(live.get(now), (int(round(tx1 - tx0)), int(round(ty1 - ty0))))
            ask = gc.Confirm("table", [dict(kind="point", name="홈 위치로 가기", point=mid)], {},
                             lambda q: gc.MapView(src, "table", q["point"], (tx0, ty1)), robot, table_z + 100, table_z, home=True)
        if k == ord("c") and robot is None:
            hint = (now, "시선 보정은 로봇 카메라를 보며 합니다. 닫고 '로봇 움직임'으로 다시 켜세요")
        elif k == ord("t") and no_points:
            hint = (now, no_points)
        elif k == ord("t") and test is None:
            cv2.namedWindow("look order", cv2.WINDOW_NORMAL)
            cv2.setWindowTitle("look order", "보는 순서")
            cv2.imshow("look order", go.draw_guide(dots, (tx0, tx1, ty0, ty1)))
            test = go.AccuracyTest(T_bw, table_z, dots)
        elif k == ord("c") and test is None:
            calib = gz.LensLooks(robot, gz.Zero(args.user, session.name, hfov), gc.in_words)
        if k == ord("s"):
            smooth_on = not smooth_on
        if k == ord("y"):
            ysign = -ysign
        if k == ord("p"):
            psign = -psign
        if k == ord("0"):
            yaw_off = pitch_off = 0.0
            model = zero = None
        if k in (65361, 2424832):  # left
            yaw_off += 0.5
        if k in (65363, 2555904):  # right
            yaw_off -= 0.5
        if k in (65362, 2490368):  # up
            pitch_off += 0.5
        if k in (65364, 2621440):  # down
            pitch_off -= 0.5
    if robot:
        robot.close()
        sam.close()
    cap.release()
    feed.close()
    if not args.no_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
