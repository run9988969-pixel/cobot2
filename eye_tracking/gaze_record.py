"""Record an evaluation session: webcam video + per-frame target log.

No gaze model runs here, so every model can later be evaluated offline on the
exact same recording (evaluate.py).

Sequence (hands-free):
  intro (5 s, position yourself)  ->  calibration: 17 fixed points
  ->  test: 9 screen cells x ROUNDS, one random point inside each cell, random order
  ->  done

Output: recordings/<session>/video.avi, frames.csv, meta.json
Keys: space = start now, q / ESC = abort (files written so far are kept).
"""
import argparse
import csv
import json
import os
import random
import time

import cv2
import numpy as np

from gaze_screen import (open_camera, CALIB_INTERIOR, CALIB_PTS, POINT_TIME, SETTLE_TIME, SH, SH_MM, SW,
                         SW_MM, SX, SY, draw_target, text)

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_TIME = 2.0          # seconds each test point is shown
INTRO_TIME = 5.0


def test_points(rounds, rng):
    """One random point inside each of the 9 cells per round, shuffled per round."""
    pts = []
    cw, ch = SW / 3, SH / 3
    for r in range(rounds):
        cells = list(range(9))
        rng.shuffle(cells)
        for cell in cells:
            row, col = divmod(cell, 3)
            mx, my = 0.15 * cw, 0.15 * ch                     # keep away from cell borders
            x = rng.uniform(col * cw + mx, (col + 1) * cw - mx)
            y = rng.uniform(row * ch + my, (row + 1) * ch - my)
            x = min(max(x, 0.03 * SW), 0.97 * SW)
            y = min(max(y, 0.04 * SH), 0.96 * SH)
            pts.append((int(x), int(y), cell, r))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="anon", help="participant code (no real names)")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--note", default="", help="free text, e.g. camera position, glasses")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else int(time.time())
    rng = random.Random(seed)
    tests = test_points(args.rounds, rng)

    session = time.strftime("%Y%m%d_%H%M%S") + f"_{args.user}"
    out = os.path.join(HERE, "recordings", session)
    os.makedirs(out, exist_ok=True)

    cap = open_camera()
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("camera not available")
    fh, fw = frame.shape[:2]
    writer = cv2.VideoWriter(os.path.join(out, "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (fw, fh))

    meta = dict(session=session, user=args.user, note=args.note, seed=seed,
                screen_px=[SW, SH], screen_mm=[SW_MM, SH_MM], camera_px=[fw, fh],
                calib_points=CALIB_PTS, calib_interior=CALIB_INTERIOR,
                calib_time=POINT_TIME, settle_time=SETTLE_TIME,
                test_points=tests, test_time=TEST_TIME, rounds=args.rounds,
                started=time.strftime("%Y-%m-%d %H:%M:%S"), completed=False)

    csv_f = open(os.path.join(out, "frames.csv"), "w", newline="")
    log = csv.writer(csv_f)
    log.writerow(["frame", "t", "phase", "idx", "tx", "ty", "cell", "t_onset"])

    win = "gaze-record"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.moveWindow(win, SX + 50, SY + 50)   # put it on the measured (primary) screen
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    t0 = time.time()
    phase, idx, t_phase = "intro", 0, t0
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        el = now - t_phase

        # ---- advance the sequence ----
        if phase == "intro" and el > INTRO_TIME:
            phase, idx, t_phase, el = "calib", 0, now, 0.0
        elif phase == "calib" and el > POINT_TIME:
            idx, t_phase, el = idx + 1, now, 0.0
            if idx >= len(CALIB_PTS):
                phase, idx = "test", 0
        elif phase == "test" and el > TEST_TIME:
            idx, t_phase, el = idx + 1, now, 0.0
            if idx >= len(tests):
                phase = "done"

        # ---- draw ----
        canvas = np.full((SH, SW, 3), 18, np.uint8)
        tx = ty = cell = ""
        if phase == "intro":
            text(canvas, "Evaluation recording", (SW // 2, SH // 2 - 120), 1.4, center=True)
            text(canvas, "Look at each orange dot. Keep your head still.", (SW // 2, SH // 2 - 60),
                 1.0, (190, 190, 190), center=True)
            text(canvas, f"Starting in {max(0, INTRO_TIME - el):.0f} s", (SW // 2, SH // 2),
                 1.0, (60, 180, 255), center=True)
            pv = cv2.resize(cv2.flip(frame, 1), (384, 216))
            canvas[SH // 2 + 60:SH // 2 + 276, SW // 2 - 192:SW // 2 + 192] = pv
        elif phase == "calib":
            tx, ty = CALIB_PTS[idx]
            draw_target(canvas, (tx, ty), el / POINT_TIME)
            text(canvas, f"calibration {idx + 1}/{len(CALIB_PTS)}", (SW // 2, SH - 30),
                 0.7, (110, 110, 110), 1, center=True)
        elif phase == "test":
            tx, ty, cell, _ = tests[idx]
            draw_target(canvas, (tx, ty), el / TEST_TIME)
            text(canvas, f"test {idx + 1}/{len(tests)}", (SW // 2, SH - 30),
                 0.7, (110, 110, 110), 1, center=True)
        elif phase == "done":
            meta["completed"] = True
            break

        writer.write(frame)
        log.writerow([n, f"{now - t0:.4f}", phase, idx if phase != "intro" else "",
                      tx, ty, cell, f"{el:.4f}"])
        n += 1

        cv2.imshow(win, canvas)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord(" ") and phase == "intro":
            t_phase -= INTRO_TIME

    meta["frames"] = n
    meta["duration_s"] = round(time.time() - t0, 2)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    csv_f.close()
    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"[record] {'complete' if meta['completed'] else 'ABORTED'}: {out} ({n} frames, "
          f"{meta['duration_s']} s)", flush=True)


if __name__ == "__main__":
    main()
