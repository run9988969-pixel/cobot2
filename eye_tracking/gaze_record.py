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

from gaze_screen import (camera_info, open_camera, open_fullscreen, CALIB_INTERIOR, CALIB_PTS, POINT_TIME, SETTLE_TIME, SH, SH_MM, SW,
                         SW_MM, SX, SY, draw_target, text)

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_TIME = 2.0          # seconds each test point is shown
INTRO_TIME = 25.0          # time to read the instructions (Space starts early)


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


KR_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
KR_FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def glasses_from_note(note):
    """'yes' / 'no' / None from the free-text note."""
    n = note.replace(" ", "")
    if "안경없음" in n or "안경X" in n or "안경벗" in n:
        return "no"
    if "안경있음" in n or "안경O" in n or "안경착용" in n:
        return "yes"
    return None


def instruction_panel(note, glasses, head="still"):
    """Pre-render the Korean instruction screen once (OpenCV cannot draw Hangul)."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (SW, SH), (18, 18, 18))
    d = ImageDraw.Draw(img)
    try:
        f_title = ImageFont.truetype(KR_FONT_BOLD, 54)
        f_big = ImageFont.truetype(KR_FONT_BOLD, 44)
        f_body = ImageFont.truetype(KR_FONT, 32)
    except OSError:                       # no CJK font: fall back to PIL default
        f_title = f_big = f_body = ImageFont.load_default()

    def center(y, s, font, color):
        w = d.textlength(s, font=font)
        d.text(((SW - w) / 2, y), s, font=font, fill=color)

    center(70, "시선 평가 녹화 (약 70초)", f_title, (235, 235, 235))
    if glasses == "yes":
        g_line, g_col = "이번 녹화: 안경을 쓰고 진행합니다", (120, 220, 120)
    elif glasses == "no":
        g_line, g_col = "이번 녹화: 안경을 벗고 진행합니다", (90, 170, 255)
    else:
        g_line, g_col = "이번 녹화: 안경 조건이 메모에 없습니다 - 확인하세요", (255, 90, 70)
    center(170, g_line, f_big, g_col)
    if head == "free":
        h_line = "고개: 자연스럽게 고개도 같이 돌려서 보세요"
    else:
        h_line = "고개: 고개는 고정하고 눈으로만 보세요"
    center(235, h_line, f_big, (235, 210, 120))
    center(300, f"메모: {note or '(없음)'}", f_body, (160, 160, 160))

    lines = [
        "1. 안경 조건이 위와 맞는지 확인하고, 다르면 Q를 눌러 종료하세요.",
        ("2. 평소처럼 고개와 눈을 함께 움직여 주황색 점을 보세요. 몸은 의자에 붙이세요."
         if head == "free" else
         "2. 머리는 움직이지 말고 눈으로만 주황색 점을 보세요."),
        "3. 점이 작아질 때까지 점의 가운데를 계속 보세요.",
        "4. 잘 안 보여도 찡그리지 말고 평소처럼 보세요.",
        "5. 창 크기를 바꾸거나 다른 창을 누르지 마세요.",
        "6. 녹화 중 얼굴 영상이 저장됩니다 (내부 보관, 동의한 경우에만).",
    ]
    y = 380
    for ln in lines:
        d.text((SW // 2 - 560, y), ln, font=f_body, fill=(215, 215, 215))
        y += 52
    center(y + 20, "준비되면 Space를 누르면 바로 시작합니다", f_body, (255, 180, 60))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), y + 80


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="anon", help="participant code (no real names)")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--note", default="", help="free text, e.g. camera position, glasses")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--head", choices=["still", "free"], default="still",
                    help="still: keep the head still, eyes only / free: turn the head naturally")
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
    meta["camera"] = camera_info()        # name picks the calibration in camera_intrinsics.json

    csv_f = open(os.path.join(out, "frames.csv"), "w", newline="")
    log = csv.writer(csv_f)
    log.writerow(["frame", "t", "phase", "idx", "tx", "ty", "cell", "t_onset"])

    glasses = glasses_from_note(args.note)
    meta["glasses"] = glasses
    meta["head"] = args.head
    panel, panel_bottom = instruction_panel(args.note, glasses, args.head)

    win = "gaze-record"
    if not open_fullscreen(win):
        print("[record] not fullscreen - aborting so the log stays valid", flush=True)
        cap.release(); cv2.destroyAllWindows()
        raise SystemExit(1)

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
        tx = ty = cell = ""
        if phase == "intro":
            canvas = panel.copy()
            text(canvas, f"{max(0, INTRO_TIME - el):.0f} s", (SW // 2, panel_bottom + 10),
                 1.2, (60, 180, 255), center=True)
            pv = cv2.resize(cv2.flip(frame, 1), (320, 180))      # posture check
            y0 = min(panel_bottom + 40, SH - 190)
            canvas[y0:y0 + 180, SW // 2 - 160:SW // 2 + 160] = pv
        else:
            canvas = np.full((SH, SW, 3), 18, np.uint8)
        if phase == "calib":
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
