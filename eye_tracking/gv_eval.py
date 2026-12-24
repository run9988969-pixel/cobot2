"""Step 2 of the gaze-vector evaluation: point at the screen with a 3D gaze ray.

Camera = origin (0,0,0), OpenCV axes (x right in the image, y down, z towards
the user), millimetres. The built-in webcam sits in the screen bezel, so the
screen is the plane z = 0 whatever the lid angle:
    screen pixel (px, py) -> X = -(px - W/2) * mm_x,  Y = TOP_OFF + py * mm_y
(the user's right is the camera's -x).

Per frame:  eye origin E = face centre from MediaPipe landmarks + canonical face
model (solvePnP, intrinsics from an assumed HFOV);  model direction g from the
cached yaw/pitch (ETH models: camera frame at HFOV 70, re-rotated for other
HFOVs);  truth = unit(T - E) for the one dot on screen.

Scores per test point (median over 0.6-2.0 s): angle between model and truth
vectors, and where the ray hits the screen. Three settings:
    raw    - no calibration at all
    bias   - per-person yaw/pitch offset fitted on the 17 calibration dots
    affine - per-axis gain + offset fitted on the calibration dots
Only reads caches; no GPU model is run here.

Usage:  python gv_eval.py [recordings/<session> ...] [--hfov 66.1 70]
Without --hfov the calibrated value from camera_intrinsics.json (camera_calib.py)
is used when it holds exactly one entry for the recording resolution, else 70.
Needs recordings/<s>/gv_landmarks.npz (gv_landmarks.py), features_<model>.npz
and eval_<model>.json (evaluate.py on the GPU computer)."""
import csv, glob, json, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ["l2cs", "puregaze", "gazetr", "unigaze_b"]
ETH = {"puregaze", "gazetr", "unigaze_b"}
EYE_CORNERS, NOSE = [33, 133, 362, 263], [98, 327]
TOP_OFF = 8.0           # mm from lens centre down to the top edge of the picture (assumed)

V = np.array([list(map(float, l.split()[1:4])) for l in
              open(os.path.join(HERE, "models", "face_geometry", "canonical_face_model.obj"))
              if l.startswith("v ")])
MODEL3D = (V * np.array([10.0, -10.0, -10.0]))[:468]


def vec(pitch, yaw):        # ETH convention, from the eye outwards
    return np.array([-np.cos(pitch) * np.sin(yaw), -np.sin(pitch), -np.cos(pitch) * np.cos(yaw)])


def yawpitch(g):
    g = g / np.linalg.norm(g)
    return np.arctan2(-g[0], -g[2]), np.arcsin(np.clip(-g[1], -1, 1))


_HG = {}


def head_geometry(pts, size, hfov):
    """Per frame: face centre E (mm) and ETH normalization rotation R (cached)."""
    key = (pts.shape, float(pts[0, 0, 0]), float(pts[-1, -1, 1]), hfov)
    if key in _HG:
        return _HG[key]
    _HG[key] = _head_geometry(pts, size, hfov)
    return _HG[key]


def _head_geometry(pts, size, hfov):
    w, h = size
    f = (w / 2) / np.tan(np.radians(hfov / 2))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
    E, R, rv, tv = [], [], None, None
    for p in pts:
        guess = rv is not None
        ok, rv2, tv2 = cv2.solvePnP(MODEL3D, p.astype(float), K, None,
                                    rvec=rv.copy() if guess else None, tvec=tv.copy() if guess else None,
                                    useExtrinsicGuess=guess, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or tv2[2, 0] <= 0:
            E.append(None); R.append(None); rv = tv = None
            continue
        rv, tv = rv2, tv2
        hR = cv2.Rodrigues(rv)[0]
        Fc = hR @ MODEL3D.T + tv
        c = np.mean([Fc[:, EYE_CORNERS].mean(1), Fc[:, NOSE].mean(1)], axis=0)
        fwd = c / np.linalg.norm(c)
        down = np.cross(fwd, hR[:, 0]); down /= np.linalg.norm(down)
        right = np.cross(down, fwd); right /= np.linalg.norm(right)
        E.append(c); R.append(np.c_[right, down, fwd].T)
    return E, R


def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def hit(E, g):
    t = -E[2] / g[2]
    return E + t * g if t > 0 else None


def l2cs_vec(f, conv):
    a, b = (f[1], f[0]) if conv[2] else (f[0], f[1])
    return vec(conv[1] * b, conv[0] * a)          # f = [yaw, pitch]


def session_points(path, model, hfov, conv=None):
    meta = json.load(open(os.path.join(path, "meta.json")))
    rows = list(csv.DictReader(open(os.path.join(path, "frames.csv"))))
    L = np.load(os.path.join(path, "gv_landmarks.npz"))
    feats = np.load(os.path.join(path, f"features_{model}.npz"), allow_pickle=True)["feats"]
    E, R = head_geometry(L["pts"], L["size"], hfov)
    if model in ETH and hfov != 70:
        _, R70 = head_geometry(L["pts"], L["size"], 70)
    W, H = meta["screen_px"]
    mmx, mmy = meta["screen_mm"][0] / W, meta["screen_mm"][1] / H
    pts = {}
    for k, n in enumerate(L["frame"]):
        f = feats[n]
        if f is None or E[k] is None:
            continue
        f = np.asarray(f, float)
        if model in ETH:
            g = vec(f[1], f[0])
            if hfov != 70:
                if R70[k] is None:
                    continue
                g = R[k].T @ (R70[k] @ g)
        else:
            g = l2cs_vec(f, conv)
        r = rows[n]
        T = np.array([-(float(r["tx"]) - W / 2) * mmx, TOP_OFF + float(r["ty"]) * mmy, 0.0])
        key = (r["phase"], int(r["idx"]))
        d = pts.setdefault(key, dict(T=T, cell=r["cell"], E=[], g=[], px=(float(r["tx"]), float(r["ty"]))))
        d["E"].append(E[k]); d["g"].append(g / np.linalg.norm(g))
    out = []
    for (phase, i), d in pts.items():
        if len(d["g"]) < 5:
            continue
        Em = np.median(d["E"], 0)
        gm = np.mean(d["g"], 0); gm /= np.linalg.norm(gm)
        tm = d["T"] - Em; tm /= np.linalg.norm(tm)
        out.append(dict(phase=phase, idx=i, E=Em, g=gm, t=tm, T=d["T"], cell=d["cell"], px=d["px"]))
    return out, meta


def apply(points, meta, mode, fit_pts):
    """Return test errors (deg, cm, 9-cell hit) after the chosen calibration."""
    W, H = meta["screen_px"]
    mmx, mmy = meta["screen_mm"][0] / W, meta["screen_mm"][1] / H
    gy = np.array([yawpitch(p["g"]) for p in fit_pts]); ty = np.array([yawpitch(p["t"]) for p in fit_pts])
    if mode == "raw":
        fy = lambda a: a
    elif mode == "bias":
        off = np.median(ty - gy, 0)
        fy = lambda a: a + off
    else:
        co = [np.polyfit(gy[:, j], ty[:, j], 1) for j in range(2)]
        fy = lambda a: np.array([np.polyval(co[0], a[0]), np.polyval(co[1], a[1])])
    deg, cm, hits = [], [], []
    for p in points:
        if p["phase"] != "test":
            continue
        yw, pt = fy(np.array(yawpitch(p["g"])))
        g = vec(pt, yw)
        deg.append(angle(g, p["t"]))
        P = hit(p["E"], g)
        if P is None:
            cm.append(np.nan); hits.append(False); continue
        cm.append(np.linalg.norm(P[:2] - p["T"][:2]) / 10)
        px, py = W / 2 - P[0] / mmx, (P[1] - TOP_OFF) / mmy
        on = 0 <= px < W and 0 <= py < H
        hits.append(on and str(int(px // (W / 3)) + 3 * int(py // (H / 3))) == p["cell"])
    return np.mean(deg), np.nanmean(cm), np.mean(hits)


def choose_l2cs(path):
    best = None
    for sx in (1, -1):
        for sy in (1, -1):
            for sw in (False, True):
                pts, meta = session_points(path, "l2cs", 70, (sx, sy, sw))
                cal = [p for p in pts if p["phase"] == "calib"]
                e = np.median([angle(p["g"], p["t"]) for p in cal])
                if best is None or e < best[0]:
                    best = (e, (sx, sy, sw))
    return best[1]


def calibrated_hfov(w, h, camera=None):
    """HFOV from camera_intrinsics.json: the entry for this camera name and
    resolution; for recordings without a camera name, the only entry with
    this resolution. None when nothing matches."""
    p = os.path.join(HERE, "camera_intrinsics.json")
    if not os.path.exists(p):
        return None
    data = json.load(open(p))
    if camera:
        e = data.get(f"{camera} {w}x{h}")
        return float(e["hfov_deg"]) if e else None
    hits = [e for e in data.values() if e.get("resolution") == [w, h]]
    return float(hits[0]["hfov_deg"]) if len(hits) == 1 else None


def session_hfov(s):
    """(hfov, source) for one recording."""
    sz = np.load(os.path.join(s, "gv_landmarks.npz"))["size"]
    cam = (json.load(open(os.path.join(s, "meta.json"))).get("camera") or {}).get("name")
    cal = calibrated_hfov(int(sz[0]), int(sz[1]), cam)
    return (cal, f"camera_intrinsics.json [{cam or 'by resolution'}]") if cal else (70.0, "assumed, no calibration")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--hfov", type=float, nargs="+")
    a = ap.parse_args()
    sessions = sorted(a.sessions) if a.sessions else sorted(
        d for d in glob.glob(os.path.join(HERE, "recordings", "*"))
        if os.path.exists(os.path.join(d, "gv_landmarks.npz")))
    hfov_of = {}                            # per recording: --hfov list, else its own camera's calibration
    for s in sessions:
        if a.hfov:
            hfov_of[s] = a.hfov
        else:
            hf, src = session_hfov(s)
            hfov_of[s] = [hf]
            print(os.path.basename(s), "HFOV", hf, f"({src})", flush=True)
    conv = choose_l2cs(sessions[0])
    print("l2cs convention (yaw sign, pitch sign, swap):", conv, flush=True)
    rows = []
    for s in sessions:
        meta0 = json.load(open(os.path.join(s, "meta.json")))
        old = {m: json.load(open(os.path.join(s, f"eval_{m}.json")))["summary"] for m in MODELS}
        for m in MODELS:
            for hf in hfov_of[s]:
                pts, meta = session_points(s, m, hf, conv)
                cal = [p for p in pts if p["phase"] == "calib"]
                r = dict(session=os.path.basename(s), user=meta0["user"], glasses=meta0.get("glasses"),
                         head=meta0.get("head"), model=m, hfov=hf,
                         eye_dist_cm=round(float(np.median([np.linalg.norm(p["E"]) for p in pts])) / 10, 1),
                         reg_cm=old[m]["accuracy_cm"], reg_deg=old[m]["accuracy_deg"], reg_hit=old[m]["cell_hit_rate"])
                for mode in ("raw", "bias", "affine"):
                    d, c, h = apply(pts, meta, mode, cal)
                    r.update({f"{mode}_deg": d, f"{mode}_cm": c, f"{mode}_hit": h})
                rows.append(r)
        print(os.path.basename(s), "done", flush=True)
    out = os.path.join(HERE, "results", "gaze_vector_eval.csv")
    done = {(r["session"], r["model"], float(r["hfov"])) for r in rows}
    keep = []
    if os.path.exists(out):                 # keep rows of other sessions / HFOVs
        with open(out, newline="") as f:
            keep = [r for r in csv.DictReader(f)
                    if (r["session"], r["model"], float(r["hfov"])) not in done]
    allrows = sorted(keep + rows, key=lambda r: (r["session"], float(r["hfov"]), MODELS.index(r["model"])))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore"); w.writeheader(); w.writerows(allrows)
    print("saved", out)
