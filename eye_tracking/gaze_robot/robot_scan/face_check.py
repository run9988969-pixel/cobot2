"""Is the user's face fully visible to BOTH the wrist RealSense and the webcam? Runs in .venv (MediaPipe, no ROS).

Started by scan_sweep.py. The robot stands still at the 'look user' pose and the PERSON moves, never the robot.
scan_record.py (it owns the webcam) writes <folder>/realsense.jpg and webcam.jpg a few times per second.

stdin:  "start x,y,z,a,b,c" = TCP pose at look user (to turn the picture upright), then nothing; closing stdin ends it
stdout: "ready", then one word per checked picture pair, see judge(); "ok" = both cameras see the whole face
<folder>/view.jpg: both pictures as in a mirror, with the allowed area; calib_ui.py shows it
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from webcam_calib import camera_mount, faces_finder, pose_matrix, upright

# allowed area as share of the picture (left, top, right, bottom). RealSense: the gripper covers x > 0.90.
# Webcam: a hair of the forehead may be cut (its landmarks are then guessed), not more
RS_AREA = (0.04, 0.04, 0.90, 0.96)
WC_AREA = (0.02, -0.03, 0.98, 0.98)
RS_MIN_HEIGHT = 0.07                    # smaller = someone in the background (user: 0.09 to 0.18)
WC_MIN_HEIGHT = 0.25


def box(face, shape):
    """(left, top, right, bottom) as share of the picture."""
    h, w = shape[:2]
    return np.r_[face.min(0) / [w, h], face.max(0) / [w, h]]


def outside(b, area):
    """Which sides stick out."""
    return {s for s, bad in zip(("left", "top", "right", "bottom"),
                                (b[0] < area[0], b[1] < area[1], b[2] > area[2], b[3] > area[3])) if bad}


def judge(rs, wc):
    """One word: what the person should do. rs, wc: face boxes or None. right / left are the PERSON's own sides: both
    cameras look at the person's front, so the person's right is the left side of the (not mirrored) picture."""
    if rs is None and wc is None:
        return "none"
    if rs is None:
        return "rs-none"
    if wc is None:
        return "wc-none"
    a, b = outside(rs, RS_AREA), outside(wc, WC_AREA)
    want = set()
    for s in (a, b):
        want |= {"right"} if "right" in s else set()
        want |= {"left"} if "left" in s else set()
    if {"left", "right"} <= want or "top" in b:     # opposite wishes, or too close: the webcam looks up from below
        return "back"
    if want:
        return want.pop()
    if "bottom" in b:
        return "closer"
    if "top" in a:
        return "lower"
    if "bottom" in a:
        return "higher"
    return "ok"


def draw(img, b, area, good, height=480):
    """Mirrored, so that moving right moves the picture right."""
    h, w = img.shape[:2]
    v = img.copy()
    x0, y0, x1, y1 = (int(round(np.clip(k, 0, 1) * n)) for k, n in zip(area, (w, h, w, h)))
    shade = (v * 0.4).astype(np.uint8)
    shade[y0:y1, x0:x1] = v[y0:y1, x0:x1]
    v = shade
    if b is not None:
        cv2.rectangle(v, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)),
                      (60, 200, 60) if good else (40, 40, 230), max(3, h // 200))
    v = cv2.flip(v, 1)
    return cv2.resize(v, (int(w * height / h), height), interpolation=cv2.INTER_AREA)


def write(path, img):
    """Whole file or nothing: the window reads it at any moment."""
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(jpg.tobytes())
        os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    find = faces_finder()
    find(np.zeros((720, 1280, 3), np.uint8))        # the first call is slow
    X, _ = camera_mount(args.folder.parent)
    print("ready", flush=True)
    line = sys.stdin.readline()
    if not line.startswith("start "):
        return
    T = pose_matrix([float(v) for v in line[6:].split(",")]) @ X
    files = [args.folder / "realsense.jpg", args.folder / "webcam.jpg"]
    last = None
    while os.getppid() != 1:                        # scan_sweep.py is gone: stop too
        try:
            t = [f.stat().st_mtime_ns for f in files]
        except OSError:
            t = None
        if t is None or time.time_ns() - min(t) > 1.5e9:
            print("no-image", flush=True)
            time.sleep(0.5)
            continue
        if t == last:
            time.sleep(0.02)
            continue
        last = t
        rs, wc = (cv2.imread(str(f)) for f in files)
        if rs is None or wc is None:
            continue
        rs, _ = upright(rs, T)
        a, b = find(rs, RS_MIN_HEIGHT), find(wc, WC_MIN_HEIGHT)
        a = None if a is None else box(a, rs.shape)
        b = None if b is None else box(b, wc.shape)
        word = judge(a, b)
        write(args.folder / "view.jpg", np.hstack([
            draw(rs, a, RS_AREA, a is not None and not outside(a, RS_AREA)), np.full((480, 10, 3), 255, np.uint8),
            draw(wc, b, WC_AREA, b is not None and not outside(b, WC_AREA))]))
        print(word, flush=True)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
