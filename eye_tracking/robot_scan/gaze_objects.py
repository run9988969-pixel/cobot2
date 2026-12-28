"""Which object is looked at, and how accurate the gaze is. Used by gaze_live.py; no camera or robot code here.

Accuracy test: the table's bolt holes (150 mm grid, positions from the scan pictures, about +-4 mm) are the targets, so
nothing has to be put on the table. The gaze error is split into a constant offset (bias, different per person, can be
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

HOLES_X = [270.0, 421.0, 570.0, 722.0]
HOLES_Y = [-222.0, -74.0, 76.0, 229.0]           # near row first for a user standing on the -Y side
RESULTS = Path(__file__).resolve().parent.parent / "results" / "gaze_table_test"


def hole_targets(z=0.0):
    """Order: near row to far row, each row left to right as seen by the user (-Y side, looking at +Y: right = +X)."""
    return [np.array([x, y, z]) for y in HOLES_Y for x in HOLES_X]


def yawpitch(v):
    """Same convention as adapters_gpu.vec_to_yawpitch (normalized camera frame), radians."""
    v = v / np.linalg.norm(v)
    return np.array([np.arctan2(-v[0], -v[2]), np.arcsin(np.clip(-v[1], -1, 1))])


def vec(yaw, pitch):
    return np.array([-np.cos(pitch) * np.sin(yaw), -np.sin(pitch), -np.cos(pitch) * np.cos(yaw)])


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


# ------------------------------------------------------------------ objects ---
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
            self.node.create_subscription(String, "/table/objects", self._got, 5)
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
    """Look at each hole while it is announced. Samples are numbers only (eye position, gaze angles), no pictures."""

    def __init__(self, T_bw, table_z, lead=6.0, settle=1.3, collect=2.0):
        self.targets, self.T_bw, self.z = hole_targets(table_z), T_bw, table_z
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
                beep("row" if k % len(HOLES_X) == 0 else "next")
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
    if len(rows) < 6:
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
                   f"right hole of 16 (150 mm apart) {s['right_hole']:.0%}")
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


def latest_bias():
    for f in sorted(RESULTS.glob("*.json"), reverse=True):
        r = json.loads(f.read_text()).get("result")
        if r:
            return r["bias_yaw_deg"], r["bias_pitch_deg"], f
    return None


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


def _canvas(table_img, box, px_mm):
    """Table photo at 1 px per mm on a white sheet. Returns the sheet and (x, y) mm -> pixel."""
    import cv2
    x0, x1, y0, y1 = box
    w, h = int(round(x1 - x0)), int(round(y1 - y0))
    img = np.full((h + MARGIN + TOP, w + 2 * MARGIN, 3), 255, np.uint8)
    img[TOP:TOP + h, MARGIN:MARGIN + w] = cv2.resize(table_img, (w, h))
    return img, lambda p: (int(round(p[0] - x0)) + MARGIN, int(round(y1 - p[1])) + TOP)


def draw_guide(table_img, box, px_mm):
    """The order in which to look at the holes, on the table photo."""
    import cv2
    img, at = _canvas(table_img, box, px_mm)
    tg = hole_targets()
    txt = [(MARGIN, 14, "정밀도 검사: 1번부터 16번 구멍까지 차례로 보기", 32, (0, 0, 0)),
           (MARGIN, 60, "1번을 보며 기다리기 → 첫 삑에 2번으로   삑 2번 = 다음 줄 첫 구멍   삑 3번 = 끝", 24, (90, 90, 90)),
           (MARGIN + 330, img.shape[0] - 90, "사용자가 서는 쪽 (웹캠 쪽)", 30, (200, 60, 0)),
           (8, TOP + 300, "로봇 쪽", 28, (200, 60, 0)), (img.shape[1] - MARGIN + 14, TOP + 300, "벽 쪽", 28, (200, 60, 0))]
    for i, t in enumerate(tg):
        x, y = at(t)
        if i % len(HOLES_X):
            a = at(tg[i - 1])
            cv2.arrowedLine(img, (a[0] + 30, a[1]), (x - 30, y), (255, 0, 200), 3, tipLength=0.12)
        cv2.circle(img, (x, y), 24, (0, 160, 0), 4)
        txt.append((x - (18 if i > 8 else 9), y - 66, str(i + 1), 32, (0, 0, 220)))
    return _text(img, txt)


def draw_result(res, table_img, box, px_mm, note=""):
    """Green ring = the hole, grey = where the gaze landed before, red / orange / green dot = after bias correction."""
    import cv2
    img, at = _canvas(table_img, box, px_mm)
    H, W = img.shape[:2]
    txt = []
    lim = lambda p: tuple(int(v) for v in np.clip(p, (6, TOP - 10), (W - 6, H - 60)))
    for h in res["holes"]:
        c = at((h["x"], h["y"]))
        cv2.circle(img, c, 20, (0, 170, 0), 3)
        for key, col in (("raw_point", (150, 150, 150)), ("corrected_point", None)):
            if not np.isfinite(h[key]).all():
                continue
            q = lim(np.array(at(np.clip(h[key], -5000, 5000)), float))
            if col is None:
                col = (0, 170, 0) if h["corrected_mm"] < 40 else (0, 140, 255) if h["corrected_mm"] < 75 else (0, 0, 230)
                cv2.line(img, c, q, col, 4, cv2.LINE_AA)
                cv2.circle(img, q, 10, col, -1, cv2.LINE_AA)
                txt.append((q[0] + 12, q[1] - 12, f"{h['corrected_mm']:.0f}mm", 20, col))
            else:
                cv2.line(img, c, q, col, 2, cv2.LINE_AA)
                cv2.circle(img, q, 6, col, -1, cv2.LINE_AA)
    a, b = res["raw"], res["corrected"]
    txt += [(MARGIN, 8, f"보정 후 오차 중앙값 {b['deg_median']:.1f}° / {b['mm_median']:.0f}mm   (90%는 {b['deg_p90']:.1f}° / {b['mm_p90']:.0f}mm 이내)", 28, (0, 0, 0)),
            (MARGIN, 48, f"보정 전 {a['deg_median']:.1f}° / {a['mm_median']:.0f}mm    구멍 맞히기 {a['right_hole']:.0%} → {b['right_hole']:.0%}    "
                         f"쏠림 좌우 {res['bias_yaw_deg']:+.1f}° 상하 {res['bias_pitch_deg']:+.1f}°", 22, (90, 90, 90)),
            (MARGIN, H - 46, "초록 원 = 봐야 할 구멍   회색 = 보정 전   색 점 = 보정 후 (초록 <40mm, 주황 <75mm, 빨강 75mm 이상)", 20, (60, 60, 60))]
    if res.get("order_shift"):
        note = note or "순서가 한 칸 밀려서 당겨 계산함"
    if note:
        txt.append((MARGIN + 30, TOP + 20, note, 40, (0, 0, 230)))
    return _text(img, txt)
