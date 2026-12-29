"""Which object is looked at, and how accurate the gaze is. Used by gaze_live.py; no camera or robot code here.

What to look at on the table: small coloured dots drawn on the white paper, found in the scan picture (find_dots). No position is
written in the code. In results and variable names a table place is still called 'hole' (old logs). The gaze error is split into a constant offset (bias, different per person, can be
corrected) and the rest. Results after correction are leave-one-out: each hole is judged with the bias of the others.
"""
import json
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

import person

MIN_DOTS = 4             # fewer are not used. Looks of 2026-12-28, median error: 16 places 3.1 cm, 9 3.8, 4 4.1, 2 8.0, wall only 15
RESULTS = Path(__file__).resolve().parent.parent / "results" / "gaze_table_test"


def yawpitch(v):
    """Same convention as adapters_gpu.vec_to_yawpitch (normalized camera frame), radians."""
    v = v / np.linalg.norm(v)
    return np.array([np.arctan2(-v[0], -v[2]), np.arcsin(np.clip(-v[1], -1, 1))])


def vec(yaw, pitch):
    return np.array([-np.cos(pitch) * np.sin(yaw), -np.sin(pitch), -np.cos(pitch) * np.cos(yaw)])


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


# ------------------------------------------------------------------ objects ---
def to_pixel(point, K, T_base_camera, size):
    """(u, v, in view) of a place (base frame, mm) in the robot camera's picture. size = width, height."""
    x, y, z = np.linalg.inv(T_base_camera)[:3] @ np.array([*map(float, point), 1.0])
    if z < 50:
        return None, None, False                          # behind the camera or right at the lens
    u, v = K[0][0] * x / z + K[0][2], K[1][1] * y / z + K[1][2]
    return float(u), float(v), bool(0 <= u < size[0] and 0 <= v < size[1])


class PointPixel:
    """The confirmed place as a pixel of the robot camera's picture NOW, on /gaze/confirmed_pixel (5 times a second, for KEEP
    seconds after the confirmation). The grasp side takes a pixel, and the pixel changes whenever the arm moves.
    Only an announcement. in_view says that the place lies inside the picture, not that nothing stands in front of it."""
    KEEP = 60.0

    def __init__(self, node, String):
        import tf2_ros
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo
        self.tf2, self.String, self.info, self.place = tf2_ros, String, None, None
        self.mount = np.load(Path(__file__).resolve().parent / "live_table_setup.npz", allow_pickle=True)["T_tool0_camera"]
        self.buf = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buf, node)
        self.pub = node.create_publisher(String, "/gaze/confirmed_pixel", 5)
        node.create_subscription(CameraInfo, "/camera/aligned_depth_to_color/camera_info", self._info, qos_profile_sensor_data)
        node.create_timer(0.2, self._tick)

    def _info(self, m):
        self.info = m

    def _tool0(self, t):
        tr = self.buf.lookup_transform("base_link", "tool0", t).transform
        x, y, z, w = tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w
        T = np.eye(4)
        T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        T[:3, 3] = [1000 * tr.translation.x, 1000 * tr.translation.y, 1000 * tr.translation.z]
        return T

    def _tick(self):
        if self.place is None or time.time() - self.place["t"] > self.KEEP:
            return
        d = dict(point=self.place["point"], name=self.place["name"], confirmed_t=self.place["t"], t=time.time(), u=None, v=None,
                 in_view=False, arm_moving=None, problem=None)
        try:
            if self.info is None:
                raise ValueError("no camera info yet")
            from rclpy.time import Time
            when = self.info.header.stamp.sec * 10**9 + self.info.header.stamp.nanosec
            if abs(time.time() - when / 1e9) > 1.0:
                raise ValueError("the robot camera stopped")
            newest = self.buf.get_latest_common_time("base_link", "tool0").nanoseconds
            if when - newest > 500_000_000:
                raise ValueError("the robot pose stopped")
            at = min(when, newest)
            A, B = self._tool0(Time(nanoseconds=at)), self._tool0(Time(nanoseconds=at - 300_000_000))
            size = (self.info.width, self.info.height)
            u, v, inside = to_pixel(d["point"], np.array(self.info.k).reshape(3, 3), A @ self.mount, size)
            d.update(u=None if u is None else round(u), v=None if v is None else round(v), in_view=inside, width=size[0], height=size[1],
                     stamp_ns=at, arm_moving=bool(np.linalg.norm(A[:3, 3] - B[:3, 3]) > 1.0 or np.abs(A[:3, :3] - B[:3, :3]).max() > 0.0026))
        except (ValueError, self.tf2.TransformException) as e:
            d["problem"] = str(e)[:120]
        self.pub.publish(self.String(data=json.dumps(d, ensure_ascii=False)))


class ObjectFeed:
    """Latest /table/objects from live_table.py, received in the background; also publishes /gaze/target."""

    def __init__(self):
        self.data, self.t, self.error = None, 0.0, None
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from std_msgs.msg import String
            self.rclpy, self.String = rclpy, String
            rclpy.init()
            self.node = rclpy.create_node("gaze_live")
            self.pub = self.node.create_publisher(String, "/gaze/target", 5)
            self.sure = self.node.create_publisher(String, "/gaze/confirmed", 5)
            self.node.create_subscription(String, "/table/objects", self._got, 5)
            self.pixel = None
            try:
                self.pixel = PointPixel(self.node, String)
            except Exception as e:  # noqa: BLE001  the confirmed place still goes out in robot coordinates
                print(f"confirmed place not available as a pixel: {e}")
            self.ex = SingleThreadedExecutor()
            self.ex.add_node(self.node)
            self.spinner = threading.Thread(target=self._spin, daemon=True)
            self.spinner.start()
        except Exception as e:  # noqa: BLE001  gaze still works without ROS
            self.error = f"ROS not available ({e})"

    def _spin(self):
        try:
            self.ex.spin()
        except Exception:  # noqa: BLE001  shutdown
            pass

    def _got(self, m):
        try:
            self.data, self.t = json.loads(m.data), time.time()
        except ValueError:
            pass

    def objects(self):
        """(objects, problem text or None)"""
        if self.error:
            return [], self.error
        if self.data is None or time.time() - self.t > 3.0:
            return [], "live_table.py is not running"
        return self.data["objects"], self.data.get("problem")

    def publish(self, d):
        if not self.error:
            self.pub.publish(self.String(data=json.dumps(d)))

    def confirmed(self, d):
        """A place the user has confirmed (gaze_confirm.py). Only an announcement: nothing here moves the robot for it."""
        if not self.error:
            self.sure.publish(self.String(data=json.dumps(d, ensure_ascii=False)))
            if self.pixel:
                self.pixel.place = dict(t=time.time(), point=[round(float(x), 1) for x in d["point"]], name=d.get("name"))

    def close(self):
        if not self.error:
            self.ex.shutdown()
            self.rclpy.try_shutdown()
            self.spinner.join(timeout=2.0)


def pick(o, g, objects, max_deg, table_z=0.0):
    """Object nearest to the gaze ray, by angle from its centre at half height; the part of the angle inside the
    object's own size counts as 0. Returns (object, off_deg, ambiguous) or (None, off_deg of the nearest, False).
    ambiguous: another object is almost as near, so do not act on it without asking."""
    rows = []
    for b in objects:
        if b.get("at_edge"):
            continue                                     # may be a hand or an arm
        c = np.array([b["x"], b["y"], table_z + b["height"] / 2])
        d = np.linalg.norm(c - o)
        own = np.degrees(np.arctan2(min(b["size"]) / 2, d))
        rows.append((max(0.0, angle(c - o, g) - own), angle(c - o, g), b))
    if not rows:
        return None, None, False
    rows.sort(key=lambda r: (r[0], r[1]))
    off = rows[0][0]
    if off > max_deg:
        return None, off, False
    return rows[0][2], off, bool(len(rows) > 1 and rows[1][1] - rows[0][1] < 2.0)


class Dwell:
    """An object counts as looked at when it was picked in most frames of the last `hold` seconds."""

    def __init__(self, hold=0.6, share=0.7):
        self.hold, self.share, self.q = hold, share, []

    def add(self, now, oid):
        self.q = [(t, i) for t, i in self.q if now - t <= self.hold] + [(now, oid)]
        ids = [i for _, i in self.q]
        if now - self.q[0][0] < 0.7 * self.hold or len(ids) < 4:
            return None
        best = max(set(ids), key=ids.count)
        return best if best is not None and ids.count(best) >= self.share * len(ids) else None


# ------------------------------------------------------------ accuracy test ---
def beep(kind):
    """next = one beep, row = two (first hole of a new row), end = three. Silent if there is no sound device."""
    try:
        f = Path(tempfile.gettempdir()) / f"gaze_beep_{kind}.wav"
        if not f.exists():
            rate, n = 22050, {"next": 1, "row": 2, "end": 3}[kind]
            t = np.arange(int(rate * 0.12)) / rate
            tone = np.sin(2 * np.pi * 880 * t) * np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
            s = np.concatenate([np.r_[tone, np.zeros(int(rate * 0.08))] for _ in range(n)])
            with wave.open(str(f), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
                w.writeframes((s * 20000).astype(np.int16).tobytes())
        subprocess.Popen(["aplay", "-q", str(f)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        pass


class AccuracyTest:
    """Look at each dot while it is announced. Samples are numbers only (eye position, gaze angles), no pictures."""

    def __init__(self, T_bw, table_z, dots, lead=6.0, settle=1.3, collect=2.0):
        self.targets, self.T_bw, self.z = [np.array([*d["pos"], table_z], float) for d in dots], T_bw, table_z
        self.new_row = {i for i in range(1, len(dots)) if dots[i]["row"] != dots[i - 1]["row"]}
        self.lead, self.settle, self.collect = lead, settle, collect
        self.t0, self.k, self.samples, self.done = time.time(), -1, [], False

    def step(self, now):
        """Current target index (-1 before the start) and whether samples are being taken."""
        t = now - self.t0 - self.lead
        if t < 0:
            return -1, False
        k, r = divmod(t, self.settle + self.collect)
        k = int(k)
        if k >= len(self.targets):
            if not self.done:
                self.done = True
                beep("end")
            return len(self.targets), False
        if k != self.k:
            self.k = k
            if k > 0:                       # no sound for hole 1: the user is already waiting on it, a beep means "move on"
                beep("row" if k in self.new_row else "next")
        return k, r >= self.settle

    def add(self, k, o, Rn, yaw, pitch):
        """o: eye position (base, mm). Rn: webcam frame -> normalized frame. yaw / pitch: model output WITHOUT bias."""
        self.samples.append((k, *map(float, o), *map(float, np.asarray(Rn).ravel()), float(yaw), float(pitch)))


def evaluate(samples, targets, T_bw, table_z, min_samples=10):
    """Per hole: median gaze vs true direction. Errors in degrees, and in mm where the ray meets the table."""
    S = np.array(samples, float)
    Rwb = T_bw[:3, :3].T
    rows = []
    for k, tg in enumerate(targets):
        s = S[S[:, 0] == k] if len(S) else S
        if len(s) < min_samples:
            continue
        diff = []
        for r in s:
            o, Rn, yp = r[1:4], r[4:13].reshape(3, 3), r[13:15]
            diff.append(yawpitch(Rn @ Rwb @ (tg - o)) - yp)              # what must be added to the model output
        diff = np.array(diff)
        i = np.argmin(np.linalg.norm(diff - np.median(diff, 0), axis=1))  # most typical frame of this fixation
        mid = s[i]
        rows.append(dict(k=k, target=tg, n=len(s), diff=np.median(diff, 0), o=mid[1:4], Rn=mid[4:13].reshape(3, 3),
                         yp=yawpitch(mid[4:13].reshape(3, 3) @ Rwb @ (tg - mid[1:4])) - np.median(diff, 0),
                         jitter=float(np.degrees(np.sqrt(((diff - np.median(diff, 0)) ** 2).sum(1).mean())))))
    if len(rows) < MIN_DOTS:
        return None

    def error(r, bias):
        g = T_bw[:3, :3] @ r["Rn"].T @ vec(*(r["yp"] + bias))
        deg = angle(g, r["target"] - r["o"])
        t = (table_z - r["o"][2]) / g[2] if g[2] < -1e-3 else np.nan
        p = r["o"] + t * g
        mm = float(np.linalg.norm(p - r["target"]))
        near = np.argmin([angle(g, h - r["o"]) for h in targets])
        return deg, mm, bool(near == r["k"]), p[:2].tolist()
    D = np.array([r["diff"] for r in rows])
    bias = np.median(D, 0)
    raw = [error(r, np.zeros(2)) for r in rows]
    fixed = [error(r, np.median(np.delete(D, i, 0), 0)) for i, r in enumerate(rows)]

    def summary(e):
        a = np.array([[x[0], x[1]] for x in e])
        return dict(deg_median=float(np.median(a[:, 0])), deg_p90=float(np.percentile(a[:, 0], 90)), deg_max=float(a[:, 0].max()),
                    mm_median=float(np.nanmedian(a[:, 1])), mm_p90=float(np.nanpercentile(a[:, 1], 90)),
                    right_hole=float(np.mean([x[2] for x in e])))
    return dict(holes_used=len(rows), holes_total=len(targets), bias_yaw_deg=float(np.degrees(bias[0])),
                bias_pitch_deg=float(np.degrees(bias[1])), jitter_deg_median=float(np.median([r["jitter"] for r in rows])),
                raw=summary(raw), corrected=summary(fixed),
                eye_mm=np.median([r["o"] for r in rows], 0).round().tolist(),
                holes=[dict(x=float(r["target"][0]), y=float(r["target"][1]), n=r["n"], raw_deg=a[0], raw_mm=a[1],
                            corrected_deg=b[0], corrected_mm=b[1], jitter_deg=r["jitter"],
                            k=r["k"], raw_point=a[3], corrected_point=b[3]) for r, a, b in zip(rows, raw, fixed)])


def evaluate_order(samples, targets, T_bw, table_z):
    """evaluate(), but notices when the user was one hole ahead or behind the signals the whole time (one constant
    shift for all looks). Only accepted when it fits far better; res["order_shift"] says so (0 = as announced)."""
    best = evaluate(samples, targets, T_bw, table_z)
    if best is None:
        return None
    best["order_shift"] = 0
    base = best["corrected"]["deg_p90"]
    for sh in (1, -1):
        s = [(x[0] + sh, *x[1:]) for x in samples if 0 <= x[0] + sh < len(targets)]
        e = evaluate(s, targets, T_bw, table_z)
        if e and e["corrected"]["deg_p90"] < min(0.4 * base, best["corrected"]["deg_p90"]):
            best = e
            best["order_shift"] = sh
    return best


def report(res):
    if res is None:
        return "accuracy test: too few holes with a visible face, nothing computed"
    out = [f"accuracy test: {res['holes_used']}/{res['holes_total']} holes, eye at {res['eye_mm']} mm, "
           f"jitter within one look {res['jitter_deg_median']:.1f} deg",
           f"{'hole (x, y)':>14} {'raw':>15} {'bias corrected':>18}"]
    for h in res["holes"]:
        out.append(f"{h['x']:7.0f},{h['y']:5.0f}  {h['raw_deg']:5.1f} deg {h['raw_mm']:4.0f} mm  {h['corrected_deg']:5.1f} deg {h['corrected_mm']:4.0f} mm")
    for n, t in (("raw", "raw"), ("corrected", "bias corrected (leave one out)")):
        s = res[n]
        out.append(f"{t}: median {s['deg_median']:.1f} deg / {s['mm_median']:.0f} mm, 90% within {s['deg_p90']:.1f} deg / {s['mm_p90']:.0f} mm, "
                   f"right one of {res['holes_total']} {s['right_hole']:.0%}")
    if res.get("order_shift"):
        out.append(f"NOTE: the looks were one hole {'ahead of' if res['order_shift'] > 0 else 'behind'} the signals; the numbers above "
                   "are after shifting them back. Repeat the test to confirm.")
    out.append(f"bias: yaw {res['bias_yaw_deg']:+.1f} deg, pitch {res['bias_pitch_deg']:+.1f} deg")
    return "\n".join(out)


def save(res, samples, T_bw, table_z, extra):
    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / (time.strftime("%Y%m%d_%H%M%S") + ".json")
    f.write_text(json.dumps(dict(extra, result=res, T_base_webcam=np.asarray(T_bw).tolist(), table_z_mm=table_z,
                                 samples=samples), default=float))
    return f


def latest_bias(who):
    """The newest calibration (key c) of this person (person.key). An accuracy test (key t) only counts when there is no calibration at all: its
    simple shift comes from the table and put the gaze about 19 cm off on the wall (2026-12-28)."""
    test = None
    for f in sorted(RESULTS.glob("*.json"), reverse=True):
        d = json.loads(f.read_text())
        r = d.get("result")
        if not person.fits(d.get("user"), who):
            continue
        if r and r.get("model"):
            return r["bias_yaw_deg"], r["bias_pitch_deg"], f, r["model"]
        if r and test is None:
            test = r["bias_yaw_deg"], r["bias_pitch_deg"], f, None
    return test


def check_model(samples, model, targets, T_bw, table_z, shift=0):
    """How well a calibration made EARLIER does on the samples of an accuracy test: an honest check of what is in use.
    Returns a result for draw_result(), or None. shift = holes the user was behind the beeps (evaluate_order)."""
    S, T = np.array(samples, float), np.asarray(T_bw)
    holes = []
    for k, tg in enumerate(targets):
        s = S[S[:, 0] == k - shift] if len(S) else S
        if len(s) < 10:
            continue
        yp = np.median(s[:, 13:15], 0)
        q = s[np.argmin(np.linalg.norm(s[:, 13:15] - yp, axis=1))]
        o, R = q[1:4], T[:3, :3] @ q[4:13].reshape(3, 3).T
        h = dict(x=float(tg[0]), y=float(tg[1]), k=k)
        for name, d in (("raw", np.zeros(2)), ("corrected", np.array(correction(model, *yp, eye=o)))):
            g = R @ vec(*(yp + d))
            if name == "corrected" and "turn" in (model or {}):                            # lens calibration (gaze_zero.py)
                import gaze_zero
                g = gaze_zero.apply(model, q[4:13].reshape(3, 3).T @ vec(*yp))
            p = o + (table_z - o[2]) / g[2] * g if g[2] < -1e-3 else np.full(3, 9999.0)
            h.update({f"{name}_deg": angle(g, tg - o), f"{name}_mm": float(np.linalg.norm(p - tg)), f"{name}_point": p[:2].tolist(),
                      f"{name}_hit": int(np.argmin([angle(g, t - o) for t in targets])) == k})
        holes.append(h)
    if not holes:
        return None

    def summary(n):
        d, m = [h[f"{n}_deg"] for h in holes], [h[f"{n}_mm"] for h in holes]
        return dict(deg_median=float(np.median(d)), deg_p90=float(np.percentile(d, 90)), mm_median=float(np.median(m)),
                    mm_p90=float(np.percentile(m, 90)), right_hole=float(np.mean([h[f"{n}_hit"] for h in holes])))
    return dict(holes=holes, raw=summary("raw"), corrected=summary("corrected"))


# ------------------------------------------------------------ calibration ---
def correction(model, yaw, pitch, eye=None):
    """What to add to the model's yaw / pitch (rad). Outside the calibrated range the value at its edge is used.
    eye: position of the eyes (base frame, mm). On the wall the misreading changes with how far beside the webcam they are."""
    if model is None or "turn" in model:                 # turn: gaze_zero.py, does not work with yaw / pitch
        return 0.0, 0.0
    def one(m):
        y, p = np.clip([yaw, pitch], m["low"], m["high"])
        return np.array([1.0, y, p]) @ np.array(m["coef"])
    d = one(model)
    if eye is not None and model.get("side"):             # direction of the face as the webcam sees it, left / right (rad)
        m = model["side"]
        v = np.asarray(eye, float) - m["webcam"]
        a = float(np.arctan2(v @ np.array(m["x"]), v @ np.array(m["z"])))
        d = d + (float(np.clip(a, m["low"], m["high"])) - m["mid"]) * np.array(m["per_rad"])
    if model.get("local"):                                # extra near the wall stickers, fading out away from them
        m = model["local"]
        near = np.exp(-((np.array(m["at"]) - (yaw, pitch)) ** 2).sum(1) / (2 * m["width"] ** 2))
        d = d + near @ np.array(m["weights"])
    if model.get("table"):                                # own correction for the table, passing over to the wall's
        a, b = model["split"]
        w = float(np.clip((pitch - a) / (b - a), 0, 1))
        d = (1 - w) * one(model["table"]) + w * d
    return float(d[0]), float(d[1])


def find_stickers(wall_img, box, wall_x):
    """The coloured stickers on the white wall, from the stitched wall picture (1 px = 1 mm). box = y0, y1, z0, z1 (mm).
    Top row first, in each row from the far side (+Y) to the user's side. [dict(pos, color, words, patch)]"""
    import cv2
    if wall_img is None or wall_x is None:
        return []
    y0, y1, z0, z1 = box
    img = cv2.resize(wall_img, (int(round(y1 - y0)), int(round(z1 - z0))))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 50)).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    found = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        u, v = np.round(cen[i]).astype(int)
        r = 40                                             # a sticker is alone on the white board, all around it
        if not (150 < a < 1500 and max(w, h) < 45 and min(w, h) > 0.6 * max(w, h)) or min(u, v) < r or \
           u + r > img.shape[1] or v + r > img.shape[0]:
            continue
        around = img[v - r:v + r, u - r:u + r][m[v - r:v + r, u - r:u + r] == 0]
        if (around.max(1) < 100).mean() > 0.1:
            continue
        hue = np.median(hsv[:, :, 0][lab == i])
        color = "빨간색" if hue < 9 or hue > 165 else "노란색" if hue < 35 else "초록색" if hue < 85 else "파란색" if hue < 130 else "보라색"
        found.append(dict(pos=(float(wall_x), float(y1 - cen[i][0]), float(z1 - cen[i][1])), color=color,
                          patch=img[v - 17:v + 17, u - 17:u + 17].copy()))
    found.sort(key=lambda s: -s["pos"][2])
    rows = []
    for s in found:
        if not rows or rows[-1][-1]["pos"][2] - s["pos"][2] > 90:
            rows.append([])
        rows[-1].append(s)
    for j, row in enumerate(rows):
        row.sort(key=lambda s: -s["pos"][1])
        name = "" if len(rows) == 1 else "맨 윗줄 " if j == 0 else "맨 아랫줄 " if j == len(rows) - 1 else f"위에서 {j + 1}번째 줄 "
        for i, s in enumerate(row):
            side = "" if len(row) == 1 else "왼쪽 끝" if i == 0 else "오른쪽 끝 (내 쪽)" if i == len(row) - 1 else \
                "가운데" if len(row) == 3 else f"왼쪽에서 {i + 1}번째"
            s["words"] = f"벽 {name}{side}, {s['color']}"
    return [s for row in rows for s in row]


def find_dots(table_img, box):
    """Small coloured dots (about 8 mm) drawn on the white paper on the table, from the stitched picture. Any number,
    any place. box = x0, x1, y0, y1 (mm).
    Near row first, each row left to right as the user sees it. [dict(pos (x, y), color, words)]"""
    import cv2
    if table_img is None:
        return []
    x0, x1, y0, y1 = box
    img = cv2.resize(table_img, (int(round(x1 - x0)), int(round(y1 - y0))))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 50)).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    found, r = [], 18
    for i in range(1, n):
        _, _, w, h, a = st[i]
        u, v = np.round(cen[i]).astype(int)
        if not (20 < a < 350 and max(w, h) < 24 and min(w, h) > 0.55 * max(w, h)) or min(u, v) < r or \
           u + r > img.shape[1] or v + r > img.shape[0]:
            continue
        ring = cv2.dilate((lab[v - r:v + r, u - r:u + r] == i).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
        around = hsv[v - r:v + r, u - r:u + r][ring]       # white paper on all sides: not a part of an object, not wood
        if ((around[:, 1] > 60) | (around[:, 2] < 90)).mean() > 0.05:
            continue
        hue = np.median(hsv[:, :, 0][lab == i])
        color = "빨간색" if hue < 9 or hue > 165 else "노란색" if hue < 35 else "초록색" if hue < 85 else "파란색" if hue < 130 else "보라색"
        found.append(dict(pos=(float(x0 + cen[i][0]), float(y1 - cen[i][1])), color=color))
    found.sort(key=lambda d: d["pos"][1])
    rows = []
    for d in found:
        if not rows or d["pos"][1] - rows[-1][-1]["pos"][1] > 50:
            rows.append([])
        rows[-1].append(d)
    for j, row in enumerate(rows):
        row.sort(key=lambda d: d["pos"][0])
        for i, d in enumerate(row):
            name = "맨 앞줄 (나와 가장 가까운 줄)" if j == 0 else "맨 뒷줄" if j == len(rows) - 1 else f"앞에서 {j + 1}번째 줄"
            side = "" if len(row) == 1 else ",  왼쪽 끝" if i == 0 else ",  오른쪽 끝" if i == len(row) - 1 else f",  왼쪽에서 {i + 1}번째"
            d["row"] = j
            d["words"] = f"{name}{side},  {d['color']} 점"
    return [d for row in rows for d in row]


def table_points(table_img, box):
    """What to look at on the table: (dots, "") or ([], what the user has to do)."""
    dots = find_dots(table_img, box)
    ws = Path(__file__).resolve().parent / "workspace.json"
    if ws.exists():                                       # the map also shows the box beside the table: no dots there
        y0, y1 = json.loads(ws.read_text())["table_box_mm"][2:]
        dots = [d for d in dots if y0 <= d["pos"][1] <= y1]
    p = np.array([d["pos"] for d in dots]).reshape(-1, 2)
    if len(dots) >= MIN_DOTS and np.ptp(p[:, 0]) >= 300 and np.ptp(p[:, 1]) >= 250:
        return dots, ""
    what = "테이블 사진에 볼 점이 없습니다" if not dots else f"점이 {len(dots)}개뿐입니다" if len(dots) < MIN_DOTS else "점들이 한쪽에 몰려 있습니다"
    return [], f"{what}. 흰 종이에 색 점 9개를 넓게 찍고 테이블을 다시 스캔하세요"


def table_log(session, targets, minutes=60):
    """The table part of a calibration just made with this webcam pose, so that only the wall has to be looked at.
    Only when it was made with the same places on the table (targets)."""
    for f in sorted(RESULTS.glob("*.json"), reverse=True):
        r = json.loads(f.read_text())
        if r.get("result") and r.get("kind") == "points":
            old = time.time() - time.mktime(time.strptime(f.stem, "%Y%m%d_%H%M%S")) > 60 * minutes
            if old or r.get("session") != session:
                return None
            old = {h["k"]: (h["x"], h["y"]) for h in r["result"]["holes"] if not h.get("wall")}
            if len(old) != len(targets) or any(k not in old or np.hypot(*(np.array(old[k]) - t[:2])) > 10 for k, t in enumerate(targets)):
                return None
            return [s for s in r["samples"] if s[0] < len(targets)]
    return None


class PointCalib:
    """Self-paced calibration: one hole is marked on the picture, the user looks at that hole on the REAL table and
    presses a key, about a second is logged. The gaze is laid over the picture only at the end: a visible gaze dot
    would pull the eyes along. Same samples as AccuracyTest (numbers only)."""
    WAIT, COLLECT = 0.35, 1.2            # s after the key: eyes settle, then samples
    MAX_JITTER = 1.8                     # deg; a steady look gave 0.6, the unusable log of 2026-12-28 12:14 had 2.5
    MIN_SAMPLES = 10
    FAR_MM = 75.0                        # half the hole spacing: such a point is offered again

    def __init__(self, T_bw, table_z, stickers, dots, session=None):
        """stickers: from find_stickers(), looked at after the table. dots: from table_points().
        session: reuse the table part of a calibration made a moment ago with this webcam pose."""
        self.dots = list(dots)
        self.targets = [np.array([*d["pos"], table_z], float) for d in self.dots]
        self.T_bw, self.z = T_bw, table_z
        before = table_log(session, self.targets) if session else None
        self.holes, self.stickers = len(self.targets), list(stickers)
        self.targets += [np.array(s["pos"]) for s in self.stickers]
        self.logs, self.reused = {}, False
        if before and self.stickers:
            for s in before:
                self.logs.setdefault(int(s[0]), []).append(s)
            self.reused = True
        self.todo = [k for k in range(len(self.targets)) if k not in self.logs]
        self.t_key, self.now_log, self.problem, self.res = None, [], "", None

    @property
    def k(self):
        return self.todo[0] if self.todo else None

    def press(self, now):
        if self.todo and self.t_key is None:
            self.t_key, self.now_log, self.problem = now, [], ""

    def back(self):
        """Do the previous hole again."""
        done = [k for k in self.logs if k not in self.todo]
        if done and self.t_key is None and self.res is None:
            k = done[-1]
            del self.logs[k]
            self.todo.insert(0, k)
            self.problem = ""

    def again(self):
        """Forget everything, also the reused holes."""
        if self.t_key is None and self.res is None:
            self.logs, self.todo, self.reused, self.problem = {}, list(range(len(self.targets))), False, ""

    def taking(self, now):
        return self.t_key is not None and now - self.t_key >= self.WAIT

    def add(self, o, Rn, yaw, pitch):
        self.now_log.append((self.k, *map(float, o), *map(float, np.asarray(Rn).ravel()), float(yaw), float(pitch)))

    def step(self, now):
        """Ends the running log. Returns True when a hole was just finished (good or not)."""
        if self.t_key is None or now - self.t_key < self.WAIT + self.COLLECT:
            return False
        self.t_key = None
        a = np.array(self.now_log, float)
        if len(a) < self.MIN_SAMPLES:
            self.problem = "얼굴이 웹캠에 잘 안 보였습니다. 다시 해 주세요."
            return True
        jitter = np.degrees(np.sqrt(((a[:, 13:15] - np.median(a[:, 13:15], 0)) ** 2).sum(1).mean()))
        if jitter > self.MAX_JITTER:
            self.problem = "눈이 움직였습니다. 같은 곳을 다시 봐 주세요."
            return True
        self.logs[self.todo.pop(0)] = self.now_log
        beep("next" if self.todo else "end")
        if not self.todo:
            self.finish()
        return True

    def finish(self):
        self.res = fit(self.samples(), self.targets, self.T_bw, self.z, self.holes)

    def skip(self):
        """Leave out a dot that is not really there (something else in the picture was taken for one)."""
        if not self.todo or self.t_key is not None or self.res is not None or self.k >= self.holes:
            return
        if sum(k < self.holes for k in [*self.logs, *self.todo]) <= MIN_DOTS:
            self.problem = f"테이블 점은 {MIN_DOTS}개 이상 봐야 합니다."
            return
        self.todo.pop(0)
        self.problem = ""
        if not self.todo:
            self.finish()

    def samples(self):
        return [s for k in sorted(self.logs) for s in self.logs[k]]

    def far(self):
        return [h["k"] for h in self.res["holes"] if not h["corrected_mm"] <= self.FAR_MM] if self.res else []

    def redo(self, holes):
        self.todo, self.res, self.problem = sorted(holes), None, ""


def fit(samples, targets, T_bw, table_z, holes=None):
    """Correction from logged looks: a shift, or shift + stretch (how far the eyes turn is misjudged too) when that
    predicts the left-out holes clearly better. Errors are leave-one-out: each hole with the correction of the others.
    targets: the table holes, then (from index `holes` on) stickers on the wall plane. Both in one correction."""
    holes = len(targets) if holes is None else holes
    S, Rwb = np.array(samples, float), T_bw[:3, :3].T
    rows = []
    for k, tg in enumerate(targets):
        s = S[S[:, 0] == k]
        if len(s):
            r = s[np.argmin(np.linalg.norm(s[:, 13:15] - np.median(s[:, 13:15], 0), axis=1))]
            Rn = r[4:13].reshape(3, 3)
            rows.append(dict(k=k, o=r[1:4], Rn=Rn, yp=np.median(s[:, 13:15], 0), want=yawpitch(Rn @ Rwb @ (tg - r[1:4])),
                             tg=tg, n=len(s)))
    yp, need = np.array([r["yp"] for r in rows]), np.array([r["want"] - r["yp"] for r in rows])

    def solve(use, stretch):
        A = np.c_[np.ones(len(use)), yp[use]]
        C = np.zeros((3, 2))
        C[0] = np.median(need[use], 0)
        if stretch:
            w = np.ones(len(use))
            for _ in range(10):                          # one bad look must not bend the rest
                C = np.linalg.lstsq(A * w[:, None], need[use] * w[:, None], rcond=None)[0]
                e = np.linalg.norm(need[use] - A @ C, axis=1)
                w = np.sqrt(1 / np.maximum(1, e / (1.5 * np.median(e) + 1e-9)))
        return C

    def error(r, C):
        g = T_bw[:3, :3] @ r["Rn"].T @ vec(*(r["yp"] + np.r_[1.0, r["yp"]] @ C))
        wall = r["k"] >= holes
        if wall:
            p = r["o"] + (r["tg"][0] - r["o"][0]) / g[0] * g if g[0] > 1e-3 else np.full(3, np.nan)
        else:
            p = r["o"] + (table_z - r["o"][2]) / g[2] * g if g[2] < -1e-3 else np.full(3, np.nan)
        near = np.allclose(targets[int(np.argmin([angle(g, h - r["o"]) for h in targets]))], r["tg"])      # a target may be there twice
        return angle(g, r["tg"] - r["o"]), float(np.linalg.norm(p - r["tg"])), near, (p[1:] if wall else p[:2]).tolist()

    def summary(e):
        a = np.array([x[:2] for x in e], float)
        a[~np.isfinite(a)] = 9999.0                      # the ray missed the table
        return dict(deg_median=float(np.median(a[:, 0])), deg_p90=float(np.percentile(a[:, 0], 90)), deg_max=float(a[:, 0].max()),
                    mm_median=float(np.median(a[:, 1])), mm_p90=float(np.percentile(a[:, 1], 90)),
                    right_hole=float(np.mean([x[2] for x in e])))
    every = np.arange(len(rows))
    left_out = {st: [error(r, solve(np.delete(every, i), st)) for i, r in enumerate(rows)] for st in (False, True)}
    score = {st: np.mean([x[0] for x in e]) for st, e in left_out.items()}
    C = solve(every, True)
    stretch = bool(score[True] < 0.9 * score[False] and np.abs(C[1:]).max() < 0.6)
    C = solve(every, stretch)
    raw, fixed = [error(r, np.zeros((3, 2))) for r in rows], left_out[stretch]
    margin = np.radians(3.0)
    model = dict(coef=C.tolist(), low=(yp.min(0) - margin).tolist(), high=(yp.max(0) + margin).tolist())
    T, Wl = [i for i, r in enumerate(rows) if r["k"] < holes], [i for i, r in enumerate(rows) if r["k"] >= holes]
    # Table and wall need different corrections (2026-12-28: one for both 40 mm on the table, its own 27 mm). They are told
    # apart by the pitch: the wall stickers are clearly higher than every hole. The wall keeps the common correction.
    if Wl and len(T) >= 8 and yp[Wl, 1].min() - yp[T, 1].max() > np.radians(3.0):
        own = {st: [error(rows[i], solve(np.array([j for j in T if j != i]), st)) for i in T] for st in (False, True)}
        st = bool(np.mean([x[0] for x in own[True]]) < 0.9 * np.mean([x[0] for x in own[False]]))
        if np.mean([x[0] for x in own[st]]) < np.mean([fixed[i][0] for i in T]):
            fixed = list(fixed)
            for i, e in zip(T, own[st]):
                fixed[i] = e
            model.update(table=dict(coef=solve(np.array(T), st).tolist(), low=(yp[T].min(0) - margin).tolist(), high=(yp[T].max(0) + margin).tolist()),
                         split=[float(yp[T, 1].max()), float(yp[Wl, 1].min())])
    wall = dict(raw_wall=summary([raw[i] for i in Wl]), corrected_wall=summary([fixed[i] for i in Wl])) if Wl else {}
    return dict(wall, holes_used=len(rows), holes_total=len(targets), stretch=stretch, order_shift=0,
                model=model,
                bias_yaw_deg=float(np.degrees(np.median(need[:, 0]))), bias_pitch_deg=float(np.degrees(np.median(need[:, 1]))),
                raw=summary([raw[i] for i in T]), corrected=summary([fixed[i] for i in T]), eye_mm=np.median([r["o"] for r in rows], 0).round().tolist(),
                holes=[dict(x=float(r["tg"][0]), y=float(r["tg"][1]), z=float(r["tg"][2]), wall=r["k"] >= holes, n=r["n"], k=r["k"], raw_deg=a[0], raw_mm=a[1], corrected_deg=b[0],
                            corrected_mm=b[1], raw_point=a[3], corrected_point=b[3]) for r, a, b in zip(rows, raw, fixed)])


def draw_point(calib, table_img, box, px_mm, face, busy):
    """The one hole to look at now, on a plain drawing. busy = logging."""
    import cv2
    wall = calib.k >= calib.holes
    col = (0, 130, 255) if busy else (0, 0, 225)
    if wall:
        img, at = _wall_sheet(calib.stickers)
        c = at(calib.targets[calib.k])
    else:
        img, at = _sheet(box)
        c = at(calib.targets[calib.k])
        y = max(62, c[1])                                # the row to look at
        band = img[y - 62:y + 62, MARGIN + 175:-MARGIN - 6]
        band[:] = (band * 0.45 + np.array((150, 235, 255)) * 0.55).astype(np.uint8)
        _dots(img, at, [d["pos"] for d in calib.dots])
    H, W = img.shape[:2]
    for k, t in enumerate(calib.targets):
        if k in calib.logs and k != calib.k and (k >= calib.holes) == wall:
            p = at(t)
            cv2.circle(img, p, 22, (60, 160, 40), -1, cv2.LINE_AA)
            cv2.polylines(img, [np.array([(p[0] - 10, p[1]), (p[0] - 3, p[1] + 8), (p[0] + 11, p[1] - 8)], np.int32)],
                          False, (255, 255, 255), 5, cv2.LINE_AA)
    # a small ring: the unused fifth hole is only 5 cm beside the last one and must stay visible. The arrow is what one sees first
    cv2.circle(img, c, 26, col, 9, cv2.LINE_AA)
    tip = np.array([(0, -36), (-26, -66), (-10, -66), (-10, -96), (10, -96), (10, -66), (26, -66)], np.int32) + c
    cv2.fillPoly(img, [tip], col, cv2.LINE_AA)
    cv2.polylines(img, [tip], True, (255, 255, 255), 2, cv2.LINE_AA)
    words = calib.stickers[calib.k - calib.holes]["words"] if wall else calib.dots[calib.k]["words"]
    what = "실제 벽의 이 스티커" if wall else "실제 테이블의 이 점"
    head = "기록 중! 계속 보세요" if busy else words
    sub, sc = (calib.problem, (0, 0, 225)) if calib.problem else (
        f"화면 말고 {what}{'를' if wall else '을'} 보면서  스페이스 키 (또는 마우스 클릭)", (50, 50, 50))
    if not face:
        sub, sc = "얼굴이 안 보입니다. 웹캠 앞에 서 주세요.", (0, 0, 225)
    sides = _wall_sides(img) if wall else _sides(img)
    keys = "테이블은 방금 한 기록을 씁니다 (A = 테이블부터 다시)      Esc = 취소" if calib.reused else \
        "소리가 나면 다음      B = 이전 것 다시      " + ("N = 없는 점 건너뛰기      " if not wall else "") + "Esc = 취소"
    return _text(img, sides + [(MARGIN, 0, head, 42, col), (MARGIN, 60, sub, 27, sc),
                                     (MARGIN, H - 58, f"{len(calib.logs)} / {len(calib.targets)} 완료", 32, (60, 130, 30)),
                                     (MARGIN + 260, H - 50, keys, 24, (90, 90, 90))])


def draw_review(calib, table_img, box, px_mm):
    """The logged gaze laid over the holes, before and after the correction, and what to press."""
    import cv2
    img = draw_result(calib.res, table_img, box, px_mm, stickers=calib.stickers)
    far = calib.far()
    bar = np.full((64, img.shape[1], 3), 255, np.uint8)
    text = (f"R = 빨간 점 {len(far)}개만 다시      " if far else "") + "스페이스 = 저장      Esc = 취소"
    return np.vstack([img, _text(cv2.rectangle(bar, (0, 0), (img.shape[1], 63), (225, 240, 225), -1),
                                 [(MARGIN, 12, text, 28, (0, 0, 200) if far else (0, 120, 0))])])


# ----------------------------------------------------------------- pictures ---
def _text(img, items):
    """items: (x, y, text, size, BGR). Korean needs PIL and a CJK font; without them the text is skipped."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = next(f for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                                "/usr/share/fonts/truetype/nanum/NanumGothic.ttf") if Path(f).exists())
    except (ImportError, StopIteration):
        print("(no Korean font: picture without text)")
        return img
    im = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(im)
    for x, y, t, size, c in items:
        d.text((x, y), t, font=ImageFont.truetype(font, size), fill=tuple(c[::-1]), stroke_width=2, stroke_fill=(255, 255, 255))
    return np.ascontiguousarray(np.array(im)[:, :, ::-1])


MARGIN, TOP = 160, 110


def _sheet(box):
    """Plain drawing of the table from above, 1 px per mm, the user at the bottom. The stitched photo has seams, cables
    and shadows in which the holes were hard to find. Returns the sheet and (x, y) mm -> pixel."""
    import cv2
    x0, x1, y0, y1 = box
    w, h = int(round(x1 - x0)), int(round(y1 - y0))
    img = np.full((h + MARGIN + TOP, w + 2 * MARGIN, 3), 255, np.uint8)
    img[TOP:TOP + h, MARGIN:MARGIN + w] = (205, 226, 240)
    cv2.rectangle(img, (MARGIN, TOP), (MARGIN + w, TOP + h), (120, 150, 170), 3)
    at = lambda p: (int(round(p[0] - x0)) + MARGIN, int(round(y1 - p[1])) + TOP)
    cv2.rectangle(img, at((x0, 112)), at((108, -112)), (165, 165, 165), -1)            # robot base plate
    cv2.circle(img, at((25, 0)), 62, (235, 235, 235), -1, cv2.LINE_AA)
    cv2.circle(img, at((25, 0)), 62, (120, 120, 120), 3, cv2.LINE_AA)
    cv2.circle(img, at((70, -226)), 30, (255, 255, 255), -1, cv2.LINE_AA)              # cable hole with a white ring
    cv2.circle(img, at((70, -226)), 21, (60, 60, 60), -1, cv2.LINE_AA)
    return img, at


def _dots(img, at, dots):
    """The places to look at on the table."""
    import cv2
    for p in dots:
        cv2.circle(img, at(p), 9, (70, 70, 70), -1, cv2.LINE_AA)


def _wall_sheet(stickers):
    """The white wall as the user sees it: far side left, own side right. (x, y, z) mm -> pixel."""
    import cv2
    img = np.full((650 + MARGIN + TOP, 970 + 2 * MARGIN, 3), 255, np.uint8)
    img[TOP:TOP + 650, MARGIN:MARGIN + 970] = (225, 222, 215)
    ys, zs = [s["pos"][1] for s in stickers] or [0], [s["pos"][2] for s in stickers] or [300]
    mid, top = (max(ys) + min(ys)) / 2, max(max(zs) + 115, 640)
    k = 650 / max(top, 1)
    at = lambda p: (int(round(MARGIN + 485 - (p[1] - mid) * k * 1.25)), int(round(TOP + (top - p[2]) * k)))
    x0, x1 = at((0, max(ys) + 130, 0))[0], at((0, min(ys) - 150, 0))[0]
    cv2.rectangle(img, (max(MARGIN, x0), TOP), (min(MARGIN + 970, x1), TOP + 650), (255, 255, 255), -1)
    cv2.rectangle(img, (max(MARGIN, x0), TOP), (min(MARGIN + 970, x1), TOP + 650), (150, 150, 150), 3)
    for s in stickers:
        x, y = at(s["pos"])
        p = cv2.resize(np.clip(s["patch"].astype(np.float32) * 1.5, 0, 255).astype(np.uint8), (52, 52))
        img[y - 26:y + 26, x - 26:x + 26] = p
    return img, at


def _wall_sides(img):
    H, W = img.shape[:2]
    blue = (200, 60, 0)
    return [(MARGIN + 385, H - MARGIN + 8, "▼  테이블  ▼", 32, blue), (12, TOP + 300, "건너편", 32, blue),
            (W - MARGIN + 30, TOP + 300, "내 쪽", 32, blue)]


def _sides(img):
    H, W = img.shape[:2]
    blue = (200, 60, 0)
    return [(MARGIN + 385, H - MARGIN + 8, "▲  내가 서 있는 쪽  ▲", 32, blue), (40, TOP + 300, "로봇", 32, blue),
            (W - MARGIN + 50, TOP + 300, "벽", 32, blue)]


def draw_guide(dots, box):
    """The order in which to look at the dots."""
    import cv2
    img, at = _sheet(box)
    tg = [d["pos"] for d in dots]
    _dots(img, at, tg)
    txt = [(MARGIN, 14, f"정밀도 검사: 1번부터 {len(dots)}번 점까지 차례로 보기", 32, (0, 0, 0)),
           (MARGIN, 60, "1번을 보며 기다리기 → 첫 삑에 2번으로   삑 2번 = 다음 줄 첫 점   삑 3번 = 끝", 24, (90, 90, 90))] + _sides(img)
    for i, t in enumerate(tg):
        x, y = at(t)
        if i and dots[i]["row"] == dots[i - 1]["row"]:
            a = at(tg[i - 1])
            cv2.arrowedLine(img, (a[0] + 30, a[1]), (x - 30, y), (255, 0, 200), 3, tipLength=0.12)
        cv2.circle(img, (x, y), 24, (0, 160, 0), 4)
        txt.append((x - (18 if i > 8 else 9), y - 66, str(i + 1), 32, (0, 0, 220)))
    return _text(img, txt)


def draw_result(res, table_img, box, px_mm, note="", stickers=()):
    """Metal disc / sticker = what was looked at, dot = where the corrected gaze lands: green / orange / red by distance.
    With wall stickers the wall is drawn beside the table."""
    note = note or ("순서가 한 칸 밀려서 당겨 계산함" if res.get("order_shift") else "")
    img, at = _sheet(box)
    _dots(img, at, [(h["x"], h["y"]) for h in res["holes"] if not h.get("wall")])
    pics = [_result_part(img, at, [h for h in res["holes"] if not h.get("wall")], res["raw"], res["corrected"], "테이블", _sides(img), note)]
    if res.get("corrected_wall"):
        img, at = _wall_sheet(stickers)
        flat = lambda p: at((0, p[0], p[1]))
        pics.append(_result_part(img, flat, [dict(h, x=h["y"], y=h["z"]) for h in res["holes"] if h.get("wall")],
                                 res["raw_wall"], res["corrected_wall"], "벽", _wall_sides(img)))
    return np.hstack(pics)


def _result_part(img, at, holes, a, b, name, sides, note=""):
    import cv2
    H, W = img.shape[:2]
    green, orange, red = (50, 150, 30), (0, 130, 255), (0, 0, 225)
    txt = sides
    lim = lambda p: tuple(int(v) for v in np.clip(p, (12, TOP + 12), (W - 12, H - MARGIN - 12)))
    for h in holes:
        p = h["corrected_point"]
        if not np.isfinite(p).all():
            continue
        c, q = at((h["x"], h["y"])), lim(np.array(at(np.clip(p, -5000, 5000)), float))
        col = green if h["corrected_mm"] < 40 else orange if h["corrected_mm"] < 75 else red
        cv2.line(img, c, q, col, 6, cv2.LINE_AA)
        cv2.circle(img, q, 15, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, q, 12, col, -1, cv2.LINE_AA)
        if col != green:                                     # numbers only where something is off
            txt.append((q[0] + 18, q[1] - 16, f"{h['corrected_mm'] / 10:.0f}cm", 24, col))
    n = [sum(lo <= h["corrected_mm"] < hi for h in holes) for lo, hi in ((0, 40), (40, 75))]
    n.append(len(holes) - sum(n))
    txt += [(MARGIN, 0, f"{name} 시선 오차: 보통 {b['mm_median'] / 10:.1f}cm   (보정 전 {a['mm_median'] / 10:.0f}cm)", 40, (30, 30, 30)),
            (MARGIN, 60, f"● 잘 맞음 {n[0]}개", 27, green), (MARGIN + 230, 60, f"● 보통 {n[1]}개", 27, orange),
            (MARGIN + 420, 60, f"● 많이 벗어남 {n[2]}개", 27, red),
            (MARGIN, H - 48, f"색 점 = 계산된 시선      맞힌 비율 {b['right_hole']:.0%}      각도 오차 {b['deg_median']:.1f}°", 24, (90, 90, 90))]
    if note:
        txt.append((MARGIN + 30, TOP + 6, note, 36, red))
    return _text(img, txt)
