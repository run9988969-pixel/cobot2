"""Offline evaluation of gaze models on recordings made with gaze_record.py.

Every model goes through the same steps, so the numbers are comparable:
  1. the model turns each video frame into a feature vector (or None = lost frame)
  2. a ridge regression is fitted on the calibration part (17 points)
  3. the test part (9 cells x rounds, random points) is scored

Usage:
  .venv/bin/python evaluate.py                       # all recordings, all models
  .venv/bin/python evaluate.py recordings/2026...    # one recording
  .venv/bin/python evaluate.py --models mediapipe

Adding a model (e.g. L2CS-Net / PureGaze on the GPU machine): write a class with
  name, and features(frame_bgr, t_ms) -> np.ndarray | None
whose first two features are the main horizontal / vertical gaze signals
(e.g. yaw, pitch), and register it in ADAPTERS.

Outputs: recordings/<session>/eval_<model>.json and results/summary.csv
"""
import argparse
import csv
import glob
import json
import os
import time

os.environ.setdefault("GLOG_minloglevel", "2")       # quieter MediaPipe / LiteRT logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW = (0.6, 2.0)      # seconds after target onset used for scoring (skip the saccade)
LATENCY_CM = 3.0         # "reached the target" radius for time-to-target


# ------------------------------------------------------------------ models ---
class MediaPipeAdapter:
    """Baseline: MediaPipe FaceLandmarker iris/eyelid features + blendshapes."""
    name = "mediapipe"

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        import gaze_screen
        self.mp, self.gs = mp, gaze_screen
        self.lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=gaze_screen.MODEL),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        self.last_dist = None

    def features(self, frame, t_ms):
        res = self.lmk.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), t_ms)
        feat, info = self.gs.extract_features(res, frame.shape[1], frame.shape[0])
        if feat is None:
            return None
        self.last_dist = info["dist_cm"]
        return None if info["blink"] > 0.4 else feat


ADAPTERS = {"mediapipe": MediaPipeAdapter}
try:                                   # GPU models (need torch; see adapters_gpu.py)
    from adapters_gpu import GazeTRAdapter, L2CSAdapter, PureGazeAdapter, UniGazeAdapter
    for _a in (L2CSAdapter, PureGazeAdapter, GazeTRAdapter, UniGazeAdapter):
        ADAPTERS[_a.name] = _a
except ImportError as e:
    print(f"[adapters] GPU adapters unavailable: {e}")


# ---------------------------------------------------------------- helpers ---
def load_session(path):
    meta = json.load(open(os.path.join(path, "meta.json")))
    rows = list(csv.DictReader(open(os.path.join(path, "frames.csv"))))
    return meta, rows


def tag(adapter_cls, hfov):
    """File-name suffix: only ETH-normalized models depend on the HFOV."""
    return f"_hfov{hfov:g}" if hfov and getattr(adapter_cls, "USES_HFOV", False) else ""


def session_hfov(path, meta, how):
    """--hfov value for one recording: a number, or "calib" = this recording's
    camera in camera_intrinsics.json (by the camera name stored in meta.json)."""
    if not how:
        return None
    if how != "calib":
        return float(how)
    import gaze_screen as gs
    w, h = meta.get("camera_px") or (1280, 720)
    hf = gs.calibrated_hfov(int(w), int(h), (meta.get("camera") or {}).get("name"))
    if hf is None:
        raise SystemExit(f"{os.path.basename(path)}: no calibration for its camera - run camera_calib.py")
    return hf


def extract(path, adapter_cls, rows, hfov=None):
    """Run the model over the video once; cache features per frame."""
    cache = os.path.join(path, f"features_{adapter_cls.name}{tag(adapter_cls, hfov)}.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        feats = [None if f is None else np.asarray(f, dtype=float) for f in d["feats"]]
        return feats, d["dist"], float(d["fps"])
    ad = adapter_cls(hfov) if tag(adapter_cls, hfov) else adapter_cls()
    cap = cv2.VideoCapture(os.path.join(path, "video.avi"))
    feats, dist = [], []
    t_start, last = time.time(), -1
    print(f"[{adapter_cls.name}] {os.path.basename(path)}: processing {len(rows)} frames...", flush=True)
    for n, r in enumerate(rows):
        ok, frame = cap.read()
        if not ok:
            break
        if n and n % 300 == 0:
            el = time.time() - t_start
            print(f"  {n}/{len(rows)} frames ({n / el:.0f} fps, ~{(len(rows) - n) * el / n:.0f} s left)", flush=True)
        t_ms = max(int(float(r["t"]) * 1000), last + 1)
        last = t_ms
        f = ad.features(frame, t_ms)
        feats.append(f)
        dist.append(getattr(ad, "last_dist", None) or np.nan)
    fps = len(feats) / max(time.time() - t_start, 1e-6)
    obj = np.empty(len(feats), dtype=object)       # 1-D object array even if no frame is None
    obj[:] = feats
    np.savez(cache, feats=obj, dist=np.array(dist, float), fps=fps)
    return feats, np.array(dist, float), fps


def evaluate(path, adapter_cls, hfov_how=None):
    import gaze_screen as gs
    meta, rows = load_session(path)
    hfov = session_hfov(path, meta, hfov_how)
    feats, dist, fps = extract(path, adapter_cls, rows, hfov)
    rows = rows[:len(feats)]
    mm_px = meta["screen_mm"][0] / meta["screen_px"][0]
    sw, sh = meta["screen_px"]

    # ---- calibration fit ----
    X, Y, G = [], [], []
    for r, f in zip(rows, feats):
        if r["phase"] == "calib" and f is not None and float(r["t_onset"]) > meta["settle_time"]:
            X.append(f); Y.append((float(r["tx"]), float(r["ty"]))); G.append(int(r["idx"]))
    if len(set(G)) < 12:
        return None, f"too few calibration points with a face ({len(set(G))}/17)"
    model = gs.GazeModel().fit(np.array(X), np.array(Y), np.array(G),
                               interior=meta["calib_interior"])

    # ---- score test points ----
    # Viewing distance is a property of the session, not of the model: every model
    # uses the MediaPipe head-pose estimate for this recording (needed for degrees).
    mp_cache = os.path.join(path, "features_mediapipe.npz")
    if adapter_cls.name != "mediapipe" and os.path.exists(mp_cache):
        dist = np.load(mp_cache, allow_pickle=True)["dist"]
    d_cm = float(np.nanmedian(dist)) if np.isfinite(dist).any() else 60.0
    per = {}
    for r, f in zip(rows, feats):
        if r["phase"] != "test":
            continue
        i = int(r["idx"])
        p = per.setdefault(i, dict(target=(float(r["tx"]), float(r["ty"])), cell=int(r["cell"]),
                                   t=[], pred=[], n_total=0))
        p["n_total"] += 1
        if f is not None:
            p["t"].append(float(r["t_onset"]))
            p["pred"].append(model.predict(f))

    points = []
    for i, p in sorted(per.items()):
        t, pr, tgt = np.array(p["t"]), np.array(p["pred"]).reshape(-1, 2), np.array(p["target"])
        win = (t >= WINDOW[0]) & (t <= WINDOW[1])
        n_win_total = max(1, int(round(p["n_total"] * (WINDOW[1] - WINDOW[0]) / meta["test_time"])))
        entry = dict(idx=i, cell=p["cell"], target=tgt.tolist(),
                     valid_ratio=min(1.0, win.sum() / n_win_total))
        if win.sum() >= 5:
            w = pr[win]
            med = np.median(w, 0)
            err = med - tgt
            on_screen = bool(0 <= med[0] < sw and 0 <= med[1] < sh)
            col = int(np.clip(med[0] // (sw / 3), 0, 2)); row = int(np.clip(med[1] // (sh / 3), 0, 2))
            err_cm = float(np.linalg.norm(err) * mm_px / 10)
            err_deg = float(np.degrees(np.arctan2(err_cm, d_cm)))
            s2s = np.sqrt(np.mean(np.sum(np.diff(w, axis=0) ** 2, 1))) if len(w) > 1 else np.nan
            # time to target: first time a 3-frame median gets within LATENCY_CM
            lat = None
            for k in range(2, len(pr)):
                m3 = np.median(pr[k - 2:k + 1], 0)
                if np.linalg.norm(m3 - tgt) * mm_px / 10 < LATENCY_CM:
                    lat = float(t[k]); break
            entry.update(pred=med.tolist(), err_cm=err_cm, err_deg=err_deg, on_screen=on_screen,
                         hit_3deg=err_deg <= 3.0, hit_5deg=err_deg <= 5.0,
                         dx_cm=float(err[0] * mm_px / 10), dy_cm=float(err[1] * mm_px / 10),
                         sd_cm=float(np.mean(np.std(w, 0)) * mm_px / 10),
                         s2s_cm=float(s2s * mm_px / 10),
                         # a prediction off the screen never counts as the right cell
                         hit=bool(on_screen and row * 3 + col == p["cell"]), latency_s=lat)
        points.append(entry)

    scored = [p for p in points if "err_cm" in p]
    def m(key, sub=scored):
        v = [p[key] for p in sub if p.get(key) is not None and np.isfinite(p[key])]
        return float(np.mean(v)) if v else float("nan")
    rows_err = {name: m("err_cm", [p for p in scored if p["cell"] // 3 == k])
                for k, name in enumerate(("top", "middle", "bottom"))}
    acc = m("err_cm")
    summary = dict(
        session=meta["session"], user=meta["user"], note=meta["note"], model=adapter_cls.name,
        n_test=len(points), n_scored=len(scored),
        accuracy_cm=acc, accuracy_deg=m("err_deg"), distance_cm=d_cm,
        abs_dx_cm=float(np.mean([abs(p["dx_cm"]) for p in scored])) if scored else float("nan"),
        abs_dy_cm=float(np.mean([abs(p["dy_cm"]) for p in scored])) if scored else float("nan"),
        bias_dx_cm=m("dx_cm"), bias_dy_cm=m("dy_cm"),
        precision_sd_cm=m("sd_cm"), precision_s2s_cm=m("s2s_cm"),
        cell_hit_rate=float(np.mean([p["hit"] for p in scored])) if scored else float("nan"),
        hit_3deg_rate=float(np.mean([p["hit_3deg"] for p in scored])) if scored else float("nan"),
        hit_5deg_rate=float(np.mean([p["hit_5deg"] for p in scored])) if scored else float("nan"),
        off_screen_ratio=float(np.mean([not p["on_screen"] for p in scored])) if scored else float("nan"),
        err_top_cm=rows_err["top"], err_middle_cm=rows_err["middle"], err_bottom_cm=rows_err["bottom"],
        valid_ratio=float(np.mean([p["valid_ratio"] for p in points])) if points else float("nan"),
        latency_s=m("latency_s"),
        reached_ratio=float(np.mean([p["latency_s"] is not None for p in scored])) if scored else float("nan"),
        model_fps=fps, calib_cv_px=model.cv_err, ridge_alpha=model.alpha,
        hfov=hfov if tag(adapter_cls, hfov) else "",
    )
    json.dump(dict(summary=summary, points=points),
              open(os.path.join(path, f"eval_{adapter_cls.name}{tag(adapter_cls, hfov)}.json"), "w"), indent=1)
    return summary, None


COLUMNS = [("model", "model", "{}"), ("session", "session", "{}"),
           ("accuracy_cm", "acc cm", "{:.2f}"), ("accuracy_deg", "acc deg", "{:.2f}"),
           ("abs_dx_cm", "|dx|", "{:.2f}"), ("abs_dy_cm", "|dy|", "{:.2f}"),
           ("err_top_cm", "top", "{:.2f}"), ("err_middle_cm", "mid", "{:.2f}"), ("err_bottom_cm", "bot", "{:.2f}"),
           ("cell_hit_rate", "hit 9", "{:.0%}"), ("hit_3deg_rate", "<3deg", "{:.0%}"),
           ("hit_5deg_rate", "<5deg", "{:.0%}"), ("precision_sd_cm", "SD cm", "{:.2f}"),
           ("precision_s2s_cm", "S2S cm", "{:.2f}"), ("latency_s", "lat s", "{:.2f}"),
           ("valid_ratio", "valid", "{:.0%}"), ("model_fps", "fps", "{:.0f}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--models", default=",".join(ADAPTERS))
    ap.add_argument("--hfov", help='webcam HFOV for the ETH-normalized models: a number, or "calib" for each '
                    "recording's camera in camera_intrinsics.json. Default 70 (the original runs). With --hfov "
                    "the caches, eval files and table get an _hfov suffix, so the 70-deg results stay")
    args = ap.parse_args()
    sessions = args.sessions or sorted(glob.glob(os.path.join(HERE, "recordings", "*")))
    sessions = [s for s in sessions if os.path.exists(os.path.join(s, "meta.json"))]
    if not sessions:
        raise SystemExit("no recordings found - run gaze_record.py first")

    results = []
    for s in sessions:
        for name in args.models.split(","):
            summ, err = evaluate(s, ADAPTERS[name], args.hfov)
            if err:
                print(f"[skip] {os.path.basename(s)} / {name}: {err}")
            else:
                results.append(summ)

    # Merge into the existing table: replace only the (session, model) rows
    # evaluated now and keep every other row, so a partial run does not
    # wipe earlier results.
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", "summary_hfov_calib.csv" if args.hfov else "summary.csv")
    done = {(r["session"], r["model"]) for r in results}
    rows = []
    if os.path.exists(out):
        with open(out, newline="") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("session"), r.get("model")) not in done]
    rows += results
    rows.sort(key=lambda r: (r["session"], list(ADAPTERS).index(r["model"]) if r["model"] in ADAPTERS else 99))
    fields = list(results[0].keys()) if results else (list(rows[0].keys()) if rows else ["model"])
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    head = "  ".join(f"{h:>8}" for _, h, _ in COLUMNS)
    print(head)
    for r in results:
        print("  ".join(f"{fmt.format(r[k]):>8}" if not isinstance(r[k], str) else f"{r[k][-8:]:>8}"
                        for k, _, fmt in COLUMNS))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
