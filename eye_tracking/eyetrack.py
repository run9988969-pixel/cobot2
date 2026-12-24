"""Realtime webcam eye tracking demo (MediaPipe FaceLandmarker, iris landmarks).

Keys:  c = calibrate center (look at the middle of the screen, then press)
       q / ESC = quit
"""
import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

# Landmark indices (MediaPipe face mesh, 478 points with iris)
EYES = {
    # name: (iris center, corner a, corner b, top lid, bottom lid, iris ring)
    "R": (468, 33, 133, 159, 145, range(469, 473)),
    "L": (473, 362, 263, 386, 374, range(474, 478)),
}
EYE_CONTOURS = {
    "R": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "L": [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
}


def eye_ratios(lm, w, h, eye):
    iris, a, b, top, bot, _ = EYES[eye]
    p = lambda i: np.array([lm[i].x * w, lm[i].y * h])
    ic, ca, cb, ct, cbm = p(iris), p(a), p(b), p(top), p(bot)
    left, right = (ca, cb) if ca[0] < cb[0] else (cb, ca)
    hx = (ic[0] - left[0]) / max(right[0] - left[0], 1e-6)
    vy = (ic[1] - ct[1]) / max(cbm[1] - ct[1], 1e-6)
    return hx, vy


def main():
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(opts)
    from gaze_screen import open_camera
    cap = open_camera()

    center = np.array([0.5, 0.45])   # neutral gaze ratio, updated by 'c'
    smooth = None
    blinks, blink_state = 0, False
    t0, fps = time.time(), 0.0
    win = "Eye Tracking (c: calibrate, q: quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(time.time() * 1000))

        label, gaze = "NO FACE", None
        if res.face_landmarks:
            lm = res.face_landmarks[0]
            ratios = []
            for eye in ("R", "L"):
                pts = np.array([[lm[i].x * w, lm[i].y * h] for i in EYE_CONTOURS[eye]], np.int32)
                cv2.polylines(frame, [pts], True, (0, 255, 0), 1, cv2.LINE_AA)
                ring = np.array([[lm[i].x * w, lm[i].y * h] for i in EYES[eye][5]])
                c = ring.mean(axis=0)
                r = np.linalg.norm(ring - c, axis=1).mean()
                cv2.circle(frame, tuple(c.astype(int)), int(r), (0, 200, 255), 1, cv2.LINE_AA)
                cv2.circle(frame, tuple(c.astype(int)), 2, (0, 0, 255), -1)
                ratios.append(eye_ratios(lm, w, h, eye))
            g = np.mean(ratios, axis=0)
            smooth = g if smooth is None else 0.7 * smooth + 0.3 * g

            # blink from blendshapes
            bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
            blink = (bs.get("eyeBlinkLeft", 0) + bs.get("eyeBlinkRight", 0)) / 2
            if blink > 0.5 and not blink_state:
                blinks += 1
            blink_state = blink > 0.5

            d = smooth - center
            horiz = "RIGHT" if d[0] > 0.06 else "LEFT" if d[0] < -0.06 else ""
            vert = "DOWN" if d[1] > 0.08 else "UP" if d[1] < -0.08 else ""
            label = "BLINK" if blink_state else (f"{vert} {horiz}".strip() or "CENTER")
            gaze = d

        # gaze pad (top-right)
        S, ox, oy = 180, w - 200, 20
        cv2.rectangle(frame, (ox, oy), (ox + S, oy + S), (40, 40, 40), -1)
        cv2.rectangle(frame, (ox, oy), (ox + S, oy + S), (200, 200, 200), 1)
        cv2.line(frame, (ox + S // 2, oy), (ox + S // 2, oy + S), (90, 90, 90), 1)
        cv2.line(frame, (ox, oy + S // 2), (ox + S, oy + S // 2), (90, 90, 90), 1)
        if gaze is not None:
            gx = int(ox + S / 2 + np.clip(gaze[0] / 0.2, -1, 1) * S / 2)
            gy = int(oy + S / 2 + np.clip(gaze[1] / 0.25, -1, 1) * S / 2)
            cv2.circle(frame, (gx, gy), 8, (0, 255, 255), -1)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t0, 1e-6)
        t0 = now
        cv2.putText(frame, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        cv2.putText(frame, f"blinks: {blinks}   fps: {fps:.0f}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "c: calibrate center   q: quit", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow(win, frame)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:  # window already destroyed (closed with X)
            break
        if k == ord("c") and smooth is not None:
            center = smooth.copy()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
