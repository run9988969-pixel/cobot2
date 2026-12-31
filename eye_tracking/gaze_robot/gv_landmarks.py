"""Step 1 of the gaze-vector evaluation: face landmarks for the frames that are
scored (calibration after settle time, test 0.6-2.0 s after onset).
MediaPipe only, runs on the laptop. Output: recordings/<s>/gv_landmarks.npz"""
import csv, glob, json, os, sys
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import gaze_screen

HERE = os.path.dirname(os.path.abspath(__file__))


def run(path):
    out = os.path.join(path, "gv_landmarks.npz")
    if os.path.exists(out):
        return
    meta = json.load(open(os.path.join(path, "meta.json")))
    rows = list(csv.DictReader(open(os.path.join(path, "frames.csv"))))
    want = []
    for n, r in enumerate(rows):
        to = float(r["t_onset"])
        if (r["phase"] == "calib" and to > meta["settle_time"]) or (r["phase"] == "test" and 0.6 <= to <= 2.0):
            want.append(n)
    want_set = set(want)
    lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=gaze_screen.MODEL),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))
    cap = cv2.VideoCapture(os.path.join(path, "video.avi"))
    idx, pts, last = [], [], -1
    for n, r in enumerate(rows):
        ok, frame = cap.read()
        if not ok:
            break
        if n not in want_set:
            continue
        t_ms = max(int(float(r["t"]) * 1000), last + 1)
        last = t_ms
        res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), t_ms)
        if not res.face_landmarks:
            continue
        h, w = frame.shape[:2]
        lm = res.face_landmarks[0]
        idx.append(n)
        pts.append([[lm[i].x * w, lm[i].y * h] for i in range(468)])
    np.savez(out, frame=np.array(idx), pts=np.array(pts, np.float32), size=np.array([w, h]))
    print(f"{os.path.basename(path)}: {len(idx)}/{len(want)} frames", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
