#!/usr/bin/env python3
"""Live gaze on the table and wall pictures.

Webcam (C270) -> MediaPipe face landmarks + head pose -> UniGaze-B gaze direction (ETH-XGaze normalization)
-> robot base frame with the webcam pose from webcam_calib.py -> where the gaze ray meets the table (z = table
height) or the wall (x = wall plane) -> a dot on the stitched table.png / wall.png of a scan session.

Nothing is saved: webcam frames stay in memory. The robot is not used. Run with the gaze venv:
  ~/eyetrack/.venv/bin/python robot_scan/gaze_live.py                 # latest session with webcam_calib + mosaic
  ~/eyetrack/.venv/bin/python robot_scan/gaze_live.py --session scans/20261228_084255_sweep
Keys: q = quit, s = toggle smoothing, arrow keys = shift the gaze direction by 0.5 deg (bias test), 0 = reset,
      y / p = flip the sign of the model's yaw / pitch (convention check: the dot must follow the eyes).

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
SCANS = ROOT / "scans"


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
        if (s / "webcam_calib" / "webcam_calib.json").exists() and (s / "mosaic" / "mosaic.json").exists():
            return s
    raise SystemExit("no scan session with webcam_calib/ and mosaic/")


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


def hit(o, g, table_z, table_box, wall_x, wall_box):
    """Nearest of: table plane z = table_z inside table_box, wall plane x = wall_x inside wall_box."""
    best = None
    if g[2] < -1e-6:
        t = (table_z - o[2]) / g[2]
        p = o + t * g
        if t > 0 and table_box[0] <= p[0] <= table_box[1] and table_box[2] <= p[1] <= table_box[3]:
            best = (t, "table", p)
    if wall_x is not None and g[0] > 1e-6:
        t = (wall_x - o[0]) / g[0]
        p = o + t * g
        if t > 0 and wall_box[0] <= p[1] <= wall_box[1] and wall_box[2] <= p[2] <= wall_box[3]:
            if best is None or t < best[0]:
                best = (t, "wall", p)
    return best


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
    ap.add_argument("--height", type=int, default=560, help="display height of the table / wall pictures (px)")
    args = ap.parse_args()

    session = Path(args.session) if args.session else latest_session()
    cal = json.loads((session / "webcam_calib" / "webcam_calib.json").read_text())
    mos = json.loads((session / "mosaic" / "mosaic.json").read_text())
    T_bw = np.array(cal["T_base_webcam"])
    K = np.array(cal["K"])
    W, H = cal.get("image_size") or [1280, 720]
    hfov = math.degrees(2 * math.atan(W / 2 / K[0, 0]))
    px = mos["px_mm"]
    tx0, tx1 = mos["table"]["x_mm"]
    ty0, ty1 = mos["table"]["y_mm"]
    table_z = mos.get("table_z_mm", 0.0)
    wall = mos.get("wall") or {}
    ws = json.loads((HERE / "workspace.json").read_text()) if (HERE / "workspace.json").exists() else {}
    wall_x = ws.get("wall_x_mm", wall.get("x_mm"))
    wy0, wy1 = wall.get("y_mm", [-770, 560])
    wz0, wz1 = wall.get("z_mm", [-21, 670])
    table_img = cv2.imread(str(session / "mosaic" / "table_raw.png"))
    wall_img = cv2.imread(str(session / "mosaic" / "wall_raw.png")) if (session / "mosaic" / "wall_raw.png").exists() else None
    print(f"session {session.name}: webcam at {np.round(T_bw[:3, 3]).astype(int).tolist()} mm, hfov {hfov:.1f} deg, "
          f"table z {table_z:.0f} mm, wall x {wall_x}")

    from adapters_gpu import UniGazeAdapter, pitchyaw_to_vec, vec_to_yawpitch
    print("loading UniGaze-B ...")
    gaze = UniGazeAdapter(hfov=hfov)
    scale = args.face_scale or scale_from_session(gaze, session, T_bw) or 1.0
    print(f"face scale {scale:.3f} ({'given' if args.face_scale else 'from the calibration photos' if scale != 1.0 else 'none'})")

    dev = find_webcam() if args.webcam == "auto" else args.webcam
    if dev is None:
        raise SystemExit("webcam not found")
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
    hist = collections.deque()            # (t, kind, point)
    yaw_off, pitch_off = args.yaw_offset, args.pitch_offset
    ysign, psign = 1.0, 1.0
    smooth_on = args.smooth > 0
    t0 = time.time()
    fps_t, fps_n, fps = time.time(), 0, 0.0
    win = "gaze on table / wall"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def table_px(p):
        return int((p[0] - tx0) / px * sT), int((ty1 - p[1]) / px * sT)

    def wall_px(p):
        return int((wy1 - p[1]) / px * sW), int((wz1 - p[2]) / px * sW)

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue
        now = time.time()
        t_ms = int((now - t0) * 1000) + 100
        info = "no face"
        cam_small = cv2.resize(frame, (320, 180))
        face, Rn = gaze.norm(frame, t_ms)
        if face is not None:
            with gaze.torch.no_grad():
                a, b = gaze.predict(face)                 # model output (pitch, yaw) in the normalized frame
            # bias offsets act in the normalized (face) frame; sign flips are a convention check
            yn, pn = ysign * b + math.radians(yaw_off), psign * a + math.radians(pitch_off)
            g_cam = Rn.T @ pitchyaw_to_vec(pn, yn)        # from the eye outwards, webcam optical frame
            g_cam /= np.linalg.norm(g_cam)
            c_cam, _ = face_center(gaze.norm)
            c_cam = c_cam * scale
            o = T_bw[:3, :3] @ c_cam + T_bw[:3, 3]
            g = T_bw[:3, :3] @ g_cam
            h = hit(o, g, table_z, (tx0, tx1, ty0, ty1), wall_x, (wy0, wy1, wz0, wz1))
            if h:
                hist.append((now, h[1], h[2]))
                info = f"{h[1]}  x {h[2][0]:.0f}  y {h[2][1]:.0f}  z {h[2][2]:.0f} mm"
            else:
                info = "looking outside the table and wall"
            info += f"   eye {np.round(o).astype(int).tolist()}  dist {np.linalg.norm(c_cam) / 10:.0f} cm"
            # gaze arrow on the webcam thumbnail
            sx = 320 / frame.shape[1]
            p0 = K @ c_cam
            p1 = K @ (c_cam + 150 * g_cam)
            if p0[2] > 0 and p1[2] > 0:
                a = (int(p0[0] / p0[2] * sx), int(p0[1] / p0[2] * sx))
                b = (int(p1[0] / p1[2] * sx), int(p1[1] / p1[2] * sx))
                cv2.arrowedLine(cam_small, a, b, (0, 0, 255), 2, tipLength=0.25)
        while hist and now - hist[0][0] > max(args.trail, args.smooth):
            hist.popleft()

        tv = T_disp.copy()
        wv = W_disp.copy() if wall_img is not None else None
        for t, kind, p in hist:
            if now - t > args.trail:
                continue
            if kind == "table":
                cv2.circle(tv, table_px(p), 3, (0, 200, 255), -1)
            elif wv is not None:
                cv2.circle(wv, wall_px(p), 3, (0, 200, 255), -1)
        recent = [(k, p) for t, k, p in hist if now - t <= (args.smooth if smooth_on else 0.0001)]
        if recent:
            kinds = [k for k, _ in recent]
            kind = max(set(kinds), key=kinds.count)
            pm = np.median(np.array([p for k, p in recent if k == kind]), axis=0)
            if kind == "table":
                cv2.circle(tv, table_px(pm), 14, (0, 0, 255), 3)
            elif wv is not None:
                cv2.circle(wv, wall_px(pm), 14, (0, 0, 255), 3)

        top = np.hstack([tv, np.full((tv.shape[0], 12, 3), 255, np.uint8), wv]) if wv is not None else tv
        bar = np.full((190, top.shape[1], 3), 255, np.uint8)
        bar[5:185, 5:325] = cam_small
        fps_n += 1
        if now - fps_t >= 1.0:
            fps, fps_n, fps_t = fps_n / (now - fps_t), 0, now
        lines = [info, f"{fps:.0f} fps   smoothing {'%.1f s' % args.smooth if smooth_on else 'off'} (s)   "
                       f"bias yaw {yaw_off:+.1f} pitch {pitch_off:+.1f} deg (arrows, 0 = reset)   "
                       f"sign yaw {'+' if ysign > 0 else '-'} pitch {'+' if psign > 0 else '-'} (y / p)   q = quit",
                 "left: table from above (right = +X, up = +Y)   right: wall seen from the robot (right = -Y)"]
        for i, s in enumerate(lines):
            cv2.putText(bar, s, (340, 40 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
        cv2.imshow(win, np.vstack([top, bar]))
        k = cv2.waitKeyEx(1)
        if k in (ord("q"), 27):
            break
        if k == ord("s"):
            smooth_on = not smooth_on
        if k == ord("y"):
            ysign = -ysign
        if k == ord("p"):
            psign = -psign
        if k == ord("0"):
            yaw_off = pitch_off = 0.0
        if k in (65361, 2424832):  # left
            yaw_off += 0.5
        if k in (65363, 2555904):  # right
            yaw_off -= 0.5
        if k in (65362, 2490368):  # up
            pitch_off += 0.5
        if k in (65364, 2621440):  # down
            pitch_off -= 0.5
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
