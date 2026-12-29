"""Screen gaze tracking with a webcam (MediaPipe FaceLandmarker + calibrated regression).

Flow (hands-free): face check -> 13-point calibration -> 9-point validation -> live tracking.
Keys (developer only): c = recalibrate, v = validate again, g = toggle grid,
                       space = skip wait, q / ESC = quit.
"""
import os
import random
import subprocess
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "face_landmarker.task")
DATA_DIR = os.path.join(HERE, "data")

# ---------------------------------------------------------------- screen ---
def screen_info():
    """(width_px, height_px, width_mm, height_mm, x_offset, y_offset) of the primary display."""
    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True).stdout
        lines = [l for l in out.splitlines() if " connected" in l]
        line = next((l for l in lines if "primary" in l), lines[0])
        parts = line.split()
        geo = next(p for p in parts if "x" in p and "+" in p)
        size, ox, oy = geo.split("+")
        wpx, hpx = size.split("x")
        mm = [p for p in parts if p.endswith("mm")]
        return int(wpx), int(hpx), int(mm[0][:-2]), int(mm[1][:-2]), int(ox), int(oy)
    except Exception:
        return 1920, 1080, 340, 190, 0, 0


SW, SH, SW_MM, SH_MM, SX, SY = screen_info()
MM_PER_PX = SW_MM / SW

# ---------------------------------------------------------------- camera ---
def find_camera():
    """Webcam device number. EYETRACK_CAMERA=<n> overrides; otherwise a webcam
    plugged into a removable USB port (the external demo webcam) wins over the
    built-in one, and RealSense nodes (the robot's depth camera) are skipped."""
    if os.environ.get("EYETRACK_CAMERA"):
        return int(os.environ["EYETRACK_CAMERA"])
    base = "/sys/class/video4linux"
    try:
        devs = sorted(os.listdir(base), key=lambda d: int(d.replace("video", "")))
    except OSError:
        return 0
    found = []                            # (is_external, number)
    for d in devs:
        try:
            name = open(os.path.join(base, d, "name")).read().strip()
            index = open(os.path.join(base, d, "index")).read().strip()
        except OSError:
            continue
        if index != "0" or "realsense" in name.lower():
            continue
        try:
            usb = os.path.realpath(os.path.join(base, d, "device", ".."))
            external = open(os.path.join(usb, "removable")).read().strip() == "removable"
        except OSError:
            external = False
        found.append((external, int(d.replace("video", ""))))
    if not found:
        return 0
    external = [n for e, n in found if e]
    return external[0] if external else found[0][1]


def calibrated_hfov(w, h, camera=None):
    """HFOV (deg) from camera_intrinsics.json (camera_calib.py): the entry for
    this camera name and resolution; without a name, the only entry with this
    resolution. None when nothing matches."""
    import json
    p = os.path.join(HERE, "camera_intrinsics.json")
    if not os.path.exists(p):
        return None
    data = json.load(open(p))
    if camera:
        e = data.get(f"{camera} {w}x{h}")
        return float(e["hfov_deg"]) if e else None
    hits = [e for e in data.values() if e.get("resolution") == [w, h]]
    return float(hits[0]["hfov_deg"]) if len(hits) == 1 else None


def camera_info(dev=None):
    """Name of the webcam in use and whether it is plugged in from outside.
    The name is the key for its calibration in camera_intrinsics.json."""
    dev = find_camera() if dev is None else dev
    base = f"/sys/class/video4linux/video{dev}"
    try:
        name = open(os.path.join(base, "name")).read().strip()
    except OSError:
        name = f"video{dev}"
    external = None
    try:                                  # USB port flag: "removable" = external, "fixed" = built-in
        usb = os.path.realpath(os.path.join(base, "device", ".."))
        flag = open(os.path.join(usb, "removable")).read().strip()
        external = {"removable": True, "fixed": False}.get(flag)
    except OSError:
        pass
    return dict(name=name, device=f"/dev/video{dev}", external=external)


def open_camera():
    """Open the webcam at 1280x720 MJPG 30 fps (falls back to whatever it gives)."""
    dev = find_camera()
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # needed for 720p at 30fps
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    try:
        name = open(f"/sys/class/video4linux/video{dev}/name").read().strip()
    except OSError:
        name = "?"
    print(f"[camera] /dev/video{dev} ({name})", flush=True)
    return cap


# ------------------------------------------------------------- landmarks ---
# per eye: corner a, corner b, top lid, bottom lid, iris center
EYE_IDX = {"R": (33, 133, 159, 145, 468), "L": (362, 263, 386, 374, 473)}
EYE_CONTOURS = {
    "R": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "L": [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
}


def open_fullscreen(win):
    """Create a borderless fullscreen window on the measured (primary) screen.
    Show it first, then request fullscreen: on Wayland/XWayland (Qt) a fullscreen
    request made before the window is shown, or right after moveWindow, is ignored
    and the window stays small. Moving is only needed with several monitors."""
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if SX or SY:
        cv2.moveWindow(win, SX + 50, SY + 50)
    blank = np.zeros((SH, SW, 3), np.uint8)
    for _ in range(20):                      # up to ~1 s until the window manager complies
        cv2.imshow(win, blank)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.waitKey(50)
        x, y, w, h = cv2.getWindowImageRect(win)
        if w >= SW - 2 and h >= SH - 2:
            return True
    print(f"[window] WARNING: window is {w}x{h}, not fullscreen {SW}x{SH}. "
          "Positions on screen will not match the log.", flush=True)
    return False


def extract_features(res, w, h):
    """Return (feature vector, info dict) or (None, None) if no usable face."""
    if not res.face_landmarks:
        return None, None
    lm = res.face_landmarks[0]
    P = lambda i: np.array([lm[i].x * w, lm[i].y * h])

    exs, eys, opens = [], [], []
    for eye in ("R", "L"):
        a, b, top, bot, iris = (P(i) for i in EYE_IDX[eye])
        if a[0] > b[0]:
            a, b = b, a
        width = np.linalg.norm(b - a)
        u = (b - a) / max(width, 1e-6)          # along the eye (left -> right in image)
        v = np.array([-u[1], u[0]])             # perpendicular, pointing down
        c = (a + b) / 2
        exs.append(np.dot(iris - c, u) / width)
        eys.append(np.dot(iris - c, v) / width)  # normalised by width, not lid gap
        opens.append(np.linalg.norm(bot - top) / width)

    bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
    blink = (bs["eyeBlinkLeft"] + bs["eyeBlinkRight"]) / 2
    look_up = (bs["eyeLookUpLeft"] + bs["eyeLookUpRight"]) / 2
    look_down = (bs["eyeLookDownLeft"] + bs["eyeLookDownRight"]) / 2
    look_h = (bs["eyeLookOutLeft"] + bs["eyeLookInRight"]
              - bs["eyeLookInLeft"] - bs["eyeLookOutRight"]) / 2

    M = np.array(res.facial_transformation_matrixes[0])
    R, t = M[:3, :3], M[:3, 3]
    yaw, pitch, roll = R[0, 2], R[1, 2], R[0, 1]

    # Linear features only: with ~17 calibration points, more terms (quadratic,
    # head pose) overfit badly in tests on recorded calibration data.
    feat = np.array([np.mean(exs), np.mean(eys), np.mean(opens), look_up, look_down, look_h])
    info = {"blink": blink, "dist_cm": abs(t[2]), "head_t": t.copy(),
            "head_r": np.array([yaw, pitch, roll]), "lm": lm}
    return feat, info


# ------------------------------------------------------------ regression ---
class GazeModel:
    """Standardised ridge regression, features -> screen (x, y) in pixels."""

    def fit(self, X, Y, groups, interior=None):
        X, Y, groups = trim_saccades(X, Y, groups)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        test_groups = interior if interior is not None else np.unique(groups)
        best = None
        for alpha in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
            errs = []
            for g in test_groups:              # leave-one-point-out, interior points only
                tr, te = groups != g, groups == g
                if not te.any():
                    continue
                W, b = self._solve(Z[tr], Y[tr], alpha)
                errs.append(np.linalg.norm((Z[te] @ W + b).mean(0) - Y[te][0]))
            e = float(np.mean(errs))
            if best is None or e < best[0]:
                best = (e, alpha)
        self.cv_err, self.alpha = best
        self.W, self.b = self._solve(Z, Y, self.alpha)
        P = Z @ self.W + self.b
        self.point_err = {int(g): float(np.linalg.norm(P[groups == g].mean(0) - Y[groups == g][0]))
                          for g in np.unique(groups)}
        return self

    @staticmethod
    def _solve(Z, Y, alpha):
        zm, ym = Z.mean(0), Y.mean(0)
        Zc, Yc = Z - zm, Y - ym
        W = np.linalg.solve(Zc.T @ Zc + alpha * len(Z) * np.eye(Z.shape[1]), Zc.T @ Yc)
        return W, ym - zm @ W

    A = None   # 3x2 affine correction fitted on validation points (removes shift / squash)

    def predict_raw(self, x):
        return ((x - self.mu) / self.sd) @ self.W + self.b

    def predict(self, x):
        p = self.predict_raw(x)
        return p if self.A is None else np.append(p, 1.0) @ self.A

    def fit_correction(self, raw_means, targets):
        """Affine map raw prediction -> target. Rejected if it would distort too much."""
        P = np.c_[raw_means, np.ones(len(raw_means))]
        A, *_ = np.linalg.lstsq(P, targets, rcond=None)
        scale = np.linalg.svd(A[:2], compute_uv=False)
        if len(raw_means) >= 6 and 0.5 < scale.min() and scale.max() < 2.5:
            self.A = A
            return True
        return False


def trim_saccades(X, Y, G):
    """Drop frames far from each point's median eye position (eye still travelling)."""
    keep = np.zeros(len(X), bool)
    for g in np.unique(G):
        idx = np.where(G == g)[0]
        e = X[idx, :2]
        d = np.linalg.norm(e - np.median(e, 0), axis=1)
        keep[idx[d <= 3 * np.median(d) + 1e-9]] = True
    return X[keep], Y[keep], G[keep]


class OneEuro:
    """One Euro filter: steady when fixating, responsive on saccades."""

    def __init__(self, min_cutoff=0.8, beta=0.007, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _a(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        self.dx = self.dx + self._a(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.dx)
        self.x = self.x + self._a(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x


# ----------------------------------------------------------------- points ---
def grid(xs, ys):
    return [(int(x * SW), int(y * SH)) for y in ys for x in xs]


def snake(xs, ys):
    pts = []
    for r, y in enumerate(ys):
        row = [(int(x * SW), int(y * SH)) for x in xs]
        pts += row if r % 2 == 0 else row[::-1]
    return pts


CALIB_PTS = snake((0.05, 0.35, 0.65, 0.95), (0.06, 0.35, 0.65, 0.94)) + [(SW // 2, SH // 2)]
CALIB_INTERIOR = [5, 6, 9, 10, 16]   # indices not on the outer border (used to pick alpha)
VALID_PTS = grid((0.18, 0.5, 0.82), (0.2, 0.5, 0.8))
POINT_TIME, SETTLE_TIME = 1.7, 0.7   # seconds per point, seconds ignored at start


# ---------------------------------------------------------------- drawing ---
def text(img, s, org, scale=1.0, color=(230, 230, 230), thick=2, center=False):
    if center:
        (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        org = (org[0] - tw // 2, org[1] + th // 2)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_target(img, p, frac):
    r = int(28 - 20 * min(frac, 1.0))
    cv2.circle(img, p, r, (60, 180, 255), -1, cv2.LINE_AA)
    cv2.circle(img, p, 4, (20, 20, 20), -1, cv2.LINE_AA)


def preview(img, frame, info, pos=(20, 20), width=320):
    f = cv2.flip(frame, 1)
    h0, w0 = f.shape[:2]
    if info is not None:
        for eye in ("R", "L"):
            pts = np.array([[(1 - info["lm"][i].x) * w0, info["lm"][i].y * h0]
                            for i in EYE_CONTOURS[eye]], np.int32)
            cv2.polylines(f, [pts], True, (0, 255, 0), 1, cv2.LINE_AA)
            ic = info["lm"][EYE_IDX[eye][4]]
            cv2.circle(f, (int((1 - ic.x) * w0), int(ic.y * h0)), 2, (0, 0, 255), -1)
    hh = int(h0 * width / w0)
    img[pos[1]:pos[1] + hh, pos[0]:pos[0] + width] = cv2.resize(f, (width, hh))
    cv2.rectangle(img, pos, (pos[0] + width, pos[1] + hh), (120, 120, 120), 1)


# ------------------------------------------------------------------- main ---
def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    ))
    cap = open_camera()
    win = "gaze"
    open_fullscreen(win)

    state, t_state = "wait", time.time()
    face_since = None
    model, filt = None, OneEuro()
    calib_X, calib_Y, calib_G, calib_H = [], [], [], []
    valid_pred, valid_raw = {}, {}   # point index -> list of predictions
    valid_res = None
    calib_head = None
    point_i = 0
    queue, redo_round = list(range(len(CALIB_PTS))), 0
    valid_X = []
    show_grid = True
    last_ts, fps, t_prev = 0, 0.0, time.time()
    session = time.strftime("%Y%m%d_%H%M%S")

    def start(s):
        nonlocal state, t_state, point_i
        state, t_state, point_i = s, time.time(), 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        ts = max(int(time.monotonic() * 1000), last_ts + 1)
        last_ts = ts
        h, w = frame.shape[:2]
        res = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
        feat, info = extract_features(res, w, h)
        usable = feat is not None and info["blink"] < 0.4

        canvas = np.full((SH, SW, 3), 18, np.uint8)
        el = now - t_state

        # ---------------- wait for a steady face, then start calibration ----
        if state == "wait":
            face_since = (face_since or now) if feat is not None else None
            steady = face_since is not None and now - face_since > 1.0
            text(canvas, "Look at each orange dot until it shrinks.", (SW // 2, SH // 2 - 60), 1.3, center=True)
            text(canvas, "Keep your head still. Calibration starts automatically.",
                 (SW // 2, SH // 2), 0.9, (180, 180, 180), center=True)
            msg = "Face found - starting..." if steady else "Looking for your face..."
            text(canvas, msg, (SW // 2, SH // 2 + 60), 0.9, (60, 180, 255), center=True)
            if steady and el > 3.0:
                calib_X, calib_Y, calib_G, calib_H = [], [], [], []
                queue, redo_round = list(range(len(CALIB_PTS))), 0
                start("calib")

        # ---------------- calibration -------------------------------------
        elif state == "calib":
            pid = queue[point_i]
            p = CALIB_PTS[pid]
            draw_target(canvas, p, el / POINT_TIME)
            label = "calibration" if redo_round == 0 else "re-checking"
            text(canvas, f"{label} {point_i + 1}/{len(queue)}", (SW // 2, SH - 30),
                 0.7, (120, 120, 120), 1, center=True)
            if usable and el > SETTLE_TIME:
                calib_X.append(feat)
                calib_Y.append(p)
                calib_G.append(pid)
                calib_H.append(info["head_t"])
            if el > POINT_TIME:
                point_i += 1
                t_state = now
                if point_i >= len(queue):
                    X, Y, G = np.array(calib_X), np.array(calib_Y, float), np.array(calib_G)
                    if len(np.unique(G)) < 12:
                        start("wait")        # too many lost frames: try again
                        continue
                    model = GazeModel().fit(X, Y, G, interior=CALIB_INTERIOR)   # A reset
                    errs = model.point_err
                    med = np.median(list(errs.values()))
                    bad = [k for k, e in errs.items() if e > max(120.0, 2.5 * med)]
                    if bad and redo_round < 2:
                        # throw away the bad points' samples and collect them again
                        keep = ~np.isin(np.array(calib_G), bad)
                        calib_X = [x for x, k in zip(calib_X, keep) if k]
                        calib_Y = [y for y, k in zip(calib_Y, keep) if k]
                        calib_G = [g_ for g_, k in zip(calib_G, keep) if k]
                        calib_H = [h_ for h_, k in zip(calib_H, keep) if k]
                        print(f"[calibration] re-collecting points {bad} "
                              f"(errors {[round(errs[k]) for k in bad]}px)", flush=True)
                        queue, redo_round = bad, redo_round + 1
                        start("calib")
                        continue
                    calib_head = np.mean(calib_H, 0)
                    filt = OneEuro()
                    np.savez(os.path.join(DATA_DIR, f"calib_{session}.npz"), X=X, Y=Y, G=G,
                             screen=np.array([SW, SH, SW_MM, SH_MM]))
                    valid_pred, valid_raw, valid_X = {}, {}, []
                    start("valid")

        # ---------------- validation --------------------------------------
        elif state == "valid":
            order = VALID_PTS
            p = order[point_i]
            draw_target(canvas, p, el / POINT_TIME)
            text(canvas, f"validation {point_i + 1}/{len(order)}", (SW // 2, SH - 30),
                 0.7, (120, 120, 120), 1, center=True)
            if usable and el > SETTLE_TIME:
                valid_pred.setdefault(point_i, []).append(model.predict(feat))
                valid_raw.setdefault(point_i, []).append(model.predict_raw(feat))
                valid_X.append((point_i, feat))
            if el > POINT_TIME:
                point_i += 1
                t_state = now
                if point_i >= len(order):
                    rows = []
                    for i, tp in enumerate(order):
                        pr = np.array(valid_pred.get(i, []))
                        if len(pr):
                            m = pr.mean(0)
                            rows.append((tp, m, np.linalg.norm(m - tp), pr.std(0).mean()))
                    dist = info["dist_cm"] if info else 60.0
                    acc_px = np.mean([r[2] for r in rows]) if rows else float("nan")
                    prec_px = np.mean([r[3] for r in rows]) if rows else float("nan")
                    acc_cm = acc_px * MM_PER_PX / 10
                    acc_deg = np.degrees(np.arctan2(acc_cm, dist))
                    # fit shift/squash correction for live use (e.g. "drifts to the left")
                    ids = [i for i in range(len(order)) if valid_raw.get(i)]
                    raw_m = np.array([np.mean(valid_raw[i], 0) for i in ids])
                    tgt = np.array([order[i] for i in ids], float)
                    corrected = model.fit_correction(raw_m, tgt)
                    after_px = (np.linalg.norm(np.c_[raw_m, np.ones(len(raw_m))] @ model.A - tgt, axis=1).mean()
                                if corrected else acc_px)
                    valid_res = dict(rows=rows, acc_px=acc_px, prec_px=prec_px,
                                     acc_cm=acc_cm, acc_deg=acc_deg, dist=dist,
                                     corrected=corrected, after_cm=after_px * MM_PER_PX / 10,
                                     bias=np.mean([r[1] - r[0] for r in rows], 0) if rows else np.zeros(2))
                    np.savez(os.path.join(DATA_DIR, f"valid_{session}_{int(now)}.npz"),
                             targets=np.array([r[0] for r in rows]),
                             means=np.array([r[1] for r in rows]),
                             acc_px=acc_px, prec_px=prec_px, dist_cm=dist,
                             X=np.array([f for _, f in valid_X]),
                             G=np.array([i for i, _ in valid_X]),
                             points=np.array(order))
                    print(f"[validation] accuracy {acc_px:.0f}px = {acc_cm:.1f}cm = {acc_deg:.1f}deg "
                          f"(dist ~{dist:.0f}cm), precision {prec_px:.0f}px, "
                          f"ridge alpha {model.alpha}, calib CV {model.cv_err:.0f}px, "
                          f"mean bias dx={valid_res['bias'][0]:+.0f} dy={valid_res['bias'][1]:+.0f}px, "
                          f"correction {'applied' if corrected else 'rejected'} "
                          f"(fit on these points: {after_px:.0f}px)", flush=True)
                    start("result")

        # ---------------- validation result -------------------------------
        elif state == "result":
            r = valid_res
            for tp, m, err, _ in r["rows"]:
                tp, m = tuple(map(int, tp)), tuple(map(int, m))
                cv2.line(canvas, tp, m, (90, 90, 90), 1, cv2.LINE_AA)
                cv2.circle(canvas, tp, 10, (60, 180, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, m, 7, (80, 220, 120), -1, cv2.LINE_AA)
                text(canvas, f"{err * MM_PER_PX / 10:.1f}cm", (m[0] + 10, m[1] - 10), 0.6, (200, 200, 200), 1)
            text(canvas, f"Accuracy: {r['acc_cm']:.1f} cm  ({r['acc_deg']:.1f} deg at ~{r['dist']:.0f} cm)",
                 (SW // 2, SH // 2 - 40), 1.2, center=True)
            text(canvas, f"Jitter: {r['prec_px'] * MM_PER_PX / 10:.1f} cm   |   orange = target, green = estimate",
                 (SW // 2, SH // 2 + 10), 0.8, (180, 180, 180), center=True)
            if r["corrected"]:
                text(canvas, f"Shift correction applied (bias was dx {r['bias'][0] * MM_PER_PX / 10:+.1f} cm, "
                     f"dy {r['bias'][1] * MM_PER_PX / 10:+.1f} cm). Press v to measure again.",
                     (SW // 2, SH // 2 + 110), 0.7, (150, 200, 150), 1, center=True)
            text(canvas, "Live tracking starts in a few seconds...", (SW // 2, SH // 2 + 60),
                 0.8, (60, 180, 255), center=True)
            if el > 7.0:
                start("live")

        # ---------------- live tracking -----------------------------------
        elif state == "live":
            if show_grid:
                g = None
                if feat is not None and model is not None:
                    gx, gy = filt(model.predict(feat), now) if usable else (filt.x if filt.x is not None else (None, None))
                    if gx is not None:
                        g = (int(np.clip(gx, 0, SW - 1)), int(np.clip(gy, 0, SH - 1)))
                for r_ in range(3):
                    for c_ in range(3):
                        x0, y0 = c_ * SW // 3, r_ * SH // 3
                        hit = g is not None and x0 <= g[0] < x0 + SW // 3 and y0 <= g[1] < y0 + SH // 3
                        cv2.rectangle(canvas, (x0 + 6, y0 + 6), (x0 + SW // 3 - 6, y0 + SH // 3 - 6),
                                      (70, 110, 40) if hit else (40, 40, 40), -1 if hit else 2)
            else:
                g = None
                if usable and model is not None:
                    gx, gy = filt(model.predict(feat), now)
                    g = (int(np.clip(gx, 0, SW - 1)), int(np.clip(gy, 0, SH - 1)))
            if g is not None:
                cv2.circle(canvas, g, 22, (60, 220, 255), 3, cv2.LINE_AA)
                cv2.circle(canvas, g, 5, (60, 220, 255), -1, cv2.LINE_AA)
            if feat is None:
                text(canvas, "NO FACE", (SW // 2, SH // 2), 2.0, (60, 60, 230), 4, center=True)
            elif calib_head is not None and np.linalg.norm(info["head_t"] - calib_head) > 6.0:
                text(canvas, "Head moved - press c to recalibrate", (SW // 2, 60), 1.0, (60, 180, 255), center=True)
            if valid_res:
                text(canvas, f"accuracy {valid_res['acc_cm']:.1f} cm", (SW - 300, SH - 30), 0.7, (150, 150, 150), 1)
            text(canvas, f"fps {fps:.0f}   c: recalibrate  v: validate  g: grid  q: quit",
                 (20, SH - 30), 0.7, (150, 150, 150), 1)
            preview(canvas, frame, info, pos=(20, SH - 300))

        if state in ("wait",):
            preview(canvas, frame, info, pos=(SW // 2 - 160, SH // 2 + 110))

        cv2.imshow(win, canvas)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("c"):
            face_since = None
            start("wait")
        elif k == ord("v") and model is not None:
            valid_pred, valid_raw, valid_X = {}, {}, []
            start("valid")
        elif k == ord("g"):
            show_grid = not show_grid
        elif k == ord(" ") and state == "wait":
            t_state -= 3.0
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
