"""Webcam field-of-view calibration by rotating the camera (no board, no ruler).

Point the webcam at a far, textured scene (walls, shelves, ceiling 2 m+), stay
out of the picture, and repeat: move the camera (NOD up/down or TURN left/right,
5-15 degrees), let go and wait ~1 s. Nothing is computed while the camera moves,
so shaking while you touch it does not matter; rest poses are compared with SIFT.
  - built-in webcam: open/close the lid (nod) and swivel the laptop on the desk (turn)
  - external webcam: tilt and turn the webcam itself on its clip or stand

Why it works: when a camera only rotates, two views of the scene are related by
the homography H = K R K^-1. For the right focal length f, K^-1 H K is a pure
rotation; the program searches the f that makes every recorded H closest to a
rotation (square pixels, principal point at the image centre, no distortion).
Camera translation (lid hinge ~21 cm below the lens) adds a small error, smaller
when the scene is far away.

Keys: R reset, Q / Esc finish (saves when enough motion was collected).
Output: camera_intrinsics.json (one entry per camera name and resolution)."""
import json
import os
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "camera_intrinsics.json")
KR_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
MIN_PAIRS = 8          # homographies needed before saving
STEP_FRAC = 0.06       # keyframe change after the scene moved 6% of the width (~4-5 deg)
RANSAC_PX = 4.0        # homography inlier distance (webcam lens distortion + MJPG noise)
MIN_INLIERS = 40
MIN_RATIO = 0.4        # share of tracked points that must agree with one rotation
DEBUG = os.path.join(HERE, "camera_calib_debug.npz")


# ------------------------------------------------------------------ solver ---
def K_of(f, w, h):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)


def rot_residual(H, f, w, h):
    """How far K^-1 H K is from a rotation (0 = perfect)."""
    K = K_of(f, w, h)
    M = np.linalg.inv(K) @ H @ K
    d = np.linalg.det(M)
    if d <= 0:
        return 10.0
    M = M / np.cbrt(d)
    return float(np.linalg.norm(M @ M.T - np.eye(3)))


def rotation_of(H, f, w, h):
    """Nearest rotation -> (nod, turn, total) in degrees."""
    K = K_of(f, w, h)
    M = np.linalg.inv(K) @ H @ K
    U, _, Vt = np.linalg.svd(M / np.cbrt(np.linalg.det(M)))
    R = U @ Vt
    rv = cv2.Rodrigues(R)[0].ravel()
    return np.degrees(abs(rv[0])), np.degrees(abs(rv[1])), np.degrees(np.linalg.norm(rv))


def rotation_signed(H, f, w, h):
    """Camera rotation between two rest poses, signed, in degrees.
    nod  > 0: camera tilted UP   (scene moved down in the picture)
    turn > 0: camera turned to the picture's RIGHT (scene moved left)
    roll > 0: picture rotated clockwise
    Only the rotation is measured; a shift of the camera (hinge, clamp joint) is not."""
    K = K_of(f, w, h)
    M = np.linalg.inv(K) @ H @ K
    U, _, Vt = np.linalg.svd(M / np.cbrt(np.linalg.det(M)))
    R = U @ Vt
    rv = np.degrees(cv2.Rodrigues(R)[0].ravel())
    c = H @ np.array([w / 2, h / 2, 1.0])
    dx, dy = c[0] / c[2] - w / 2, c[1] / c[2] - h / 2
    nod = abs(rv[0]) * (1 if dy > 0 else -1)
    turn = abs(rv[1]) * (1 if dx < 0 else -1)
    return float(nod), float(turn), float(rv[2])


def describe_rot(nod, turn, roll):
    parts = []
    if abs(nod) >= 0.5:
        parts.append(f"끄덕이기 {abs(nod):.1f}도 {'위로' if nod > 0 else '아래로'}")
    if abs(turn) >= 0.5:
        parts.append(f"돌리기 {abs(turn):.1f}도 {'오른쪽' if turn > 0 else '왼쪽'}")
    if abs(roll) >= 0.5:
        parts.append(f"기울기 {abs(roll):.1f}도")
    return ", ".join(parts) or "회전 거의 없음"


def best_f(Hs, w, h, f_lo=200.0, f_hi=4000.0):
    """1-D search of the focal length (px) minimizing the trimmed residual sum."""
    def cost(f):
        r = np.sort([rot_residual(H, f, w, h) for H in Hs])
        keep = r[:max(1, int(np.ceil(len(r) * 0.8)))]          # drop worst 20 %
        return keep.sum()
    grid = np.geomspace(f_lo, f_hi, 200)
    c = [cost(f) for f in grid]
    i = int(np.argmin(c))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    g = (np.sqrt(5) - 1) / 2                                     # golden-section refine
    a, b = lo, hi
    x1, x2 = b - g * (b - a), a + g * (b - a)
    for _ in range(40):
        if cost(x1) < cost(x2):
            b, x2 = x2, x1
            x1 = b - g * (b - a)
        else:
            a, x1 = x1, x2
            x2 = a + g * (b - a)
    return (a + b) / 2


def per_pair_f(Hs, w, h):
    return np.array([best_f([H], w, h) for H in Hs])


def fov(f, w, h):
    return 2 * np.degrees(np.arctan(w / 2 / f)), 2 * np.degrees(np.arctan(h / 2 / f))


# -------------------------------------------------------------------- live ---
def kr_overlay(frame, lines):
    """Draw Korean text (OpenCV cannot draw Hangul)."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype(KR_FONT, 24)
    except OSError:
        font = ImageFont.load_default()
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    y = 12
    for s, col in lines:
        d.rectangle([8, y - 2, 16 + d.textlength(s, font=font), y + 30], fill=(0, 0, 0))
        d.text((12, y), s, font=font, fill=col)
        y += 36
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


STILL_PX = 0.6        # frame-to-frame shift (px, full resolution) that counts as "not moving"
STILL_FRAMES = 12     # ~0.4 s at 30 fps of no motion = a rest pose
N_COMPARE = 30        # compare a new rest pose with this many previous ones
MAX_FRAC = 0.22       # more than 22% of the width (~15 deg) leaves too little overlap


def match_rest(a, b):
    """SIFT matches between two rest poses -> (H, inliers, n_matches, rms, median shift)."""
    if a["des"] is None or b["des"] is None or len(a["kp"]) < 20 or len(b["kp"]) < 20:
        return None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a["des"], b["des"], k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 20:
        return None
    p1 = np.float32([a["kp"][g.queryIdx] for g in good])
    p2 = np.float32([b["kp"][g.trainIdx] for g in good])
    H, inl = cv2.findHomography(p1, p2, cv2.RANSAC, RANSAC_PX)
    if H is None:
        return None
    k = inl.ravel() == 1
    d = cv2.perspectiveTransform(p1[k].reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((d - p2[k]) ** 2, 1)))) if k.any() else float("nan")
    shift = float(np.median(np.linalg.norm(p2[k] - p1[k], axis=1))) if k.any() else 0.0
    return H, int(k.sum()), len(good), rms, shift


def main():
    from gaze_screen import find_camera, open_camera
    dev = find_camera()
    try:
        cam_name = open(f"/sys/class/video4linux/video{dev}/name").read().strip()
    except OSError:
        cam_name = f"video{dev}"
    cap = open_camera()
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("camera did not give a frame")
    h, w = frame.shape[:2]
    win = "camera calibration"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02)   # plain walls: keep weak corners too

    Hs, attempts, rests = [], [], []
    f_est, spread, msg, rot_msg = None, None, "", ""
    small_prev = None
    still = 0
    captured_this_rest = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (w // 4, h // 4)).astype(np.float32)
        motion = 99.0
        if small_prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(small_prev, small)
            motion = 4 * float(np.hypot(dx, dy))
        small_prev = small
        if motion < STILL_PX:
            still += 1
        else:
            still = 0
            captured_this_rest = False

        if still >= STILL_FRAMES and not captured_this_rest:      # just came to rest: take a snapshot
            captured_this_rest = True
            kp, des = sift.detectAndCompute(gray, None)
            cur = dict(kp=[k.pt for k in kp], des=des)
            new_pairs, too_close = 0, False
            last_shift, last_H = None, None
            for prev in rests[-N_COMPARE:]:
                r = match_rest(prev, cur)
                if r is None:
                    continue
                H, n_in, n_m, rms, shift = r
                if prev is rests[-1]:
                    last_shift = shift
                    last_H = H
                if shift < STEP_FRAC * w:
                    too_close = True                               # did not move enough since that pose
                    continue
                kept = n_in >= MIN_INLIERS and n_in >= MIN_RATIO * n_m
                attempts.append(dict(n=n_m, n_in=n_in, rms=rms, shift=shift, kept=kept))
                if kept:
                    Hs.append(H)
                    new_pairs += 1
            if too_close and new_pairs == 0 and rests:
                msg = "멈춤 감지: 직전 자세와 거의 같음. 조금 더 크게 움직여 주세요"
            else:
                rests.append(cur)
                if new_pairs:
                    msg = f"멈춤 감지: 움직임 {new_pairs}개 기록 (총 {len(Hs)}개)"
                    if last_H is not None:                     # angle since the previous rest pose
                        f_use = f_est or best_f([last_H], w, h)
                        rot_msg = "직전 자세에서 " + describe_rot(*rotation_signed(last_H, f_use, w, h)) + \
                                  ("" if f_est else " (화각 확정 전 임시값)")
                elif len(rests) == 1:
                    msg = "첫 자세 기록. 이제 카메라를 움직였다가 멈춰 주세요"
                elif last_shift is not None and last_shift > MAX_FRAC * w or last_shift is None:
                    msg = "멈춤 감지: 너무 크게 움직였어요. 한 번에 5~10도만 움직여 주세요"
                else:
                    a = attempts[-1] if attempts else None
                    msg = ("멈춤 감지: 이전 자세와 맞는 점이 부족 (" +
                           (f"일치 {a['n_in']}/{a['n']}개" if a else "겹치는 장면 없음") +
                           "). 무늬가 더 많은 곳을 비춰 주세요")
            if len(Hs) >= 3:
                f_est = best_f(Hs, w, h)
                spread = np.percentile(per_pair_f(Hs, w, h), [25, 75])

        vis = frame.copy()
        state = ("멈춤 " + "■" * min(still, STILL_FRAMES)) if motion < STILL_PX else "움직이는 중 (계산 안 함)"
        lines = [("멀리 있는 벽·천장을 비추고, 카메라 화면 밖에서 조작해 주세요", (255, 255, 255)),
                 ("움직이기 → 손 떼고 1초 기다리기 를 반복 (한 번에 5~10도만, 조금씩)", (255, 255, 255)),
                 (f"상태: {state}", (120, 230, 255) if motion < STILL_PX else (255, 180, 120)),
                 (f"기록한 자세 {len(rests)}개 / 기록한 움직임 {len(Hs)}개 (최소 {MIN_PAIRS}개)", (120, 230, 255))]
        if f_est:
            hf, vf = fov(f_est, w, h)
            lines.append((f"현재 추정: 가로 화각 {hf:.1f}도, 세로 {vf:.1f}도 (f = {f_est:.0f}px, "
                          f"움직임별 {spread[0]:.0f}~{spread[1]:.0f}px)", (120, 255, 120)))
        if msg:
            lines.append((msg, (255, 220, 120)))
        if rot_msg:
            lines.append((rot_msg, (180, 255, 255)))
        lines.append(("R: 다시 시작   Q: 끝내고 저장", (200, 200, 200)))
        cv2.imshow(win, kr_overlay(vis, lines))
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("r"):
            Hs, attempts, rests, f_est, spread, msg, rot_msg = [], [], [], None, None, "다시 시작", ""
            captured_this_rest = False
    cap.release()
    cv2.destroyAllWindows()
    if attempts:
        np.savez_compressed(DEBUG, w=w, h=h, Hs=np.array(Hs) if Hs else np.zeros((0, 3, 3)),
                            n=[a["n"] for a in attempts], n_in=[a["n_in"] for a in attempts],
                            rms=[a["rms"] for a in attempts], shift=[a["shift"] for a in attempts],
                            kept=[a["kept"] for a in attempts])
        print(f"{len(rests)} rest poses, {len(attempts)} pairs tried, {len(Hs)} kept; details in {DEBUG}")

    if len(Hs) < MIN_PAIRS:
        print(f"not saved: only {len(Hs)} movements recorded (need {MIN_PAIRS})")
        return
    f_est = best_f(Hs, w, h)
    pf = per_pair_f(Hs, w, h)
    hf, vf = fov(f_est, w, h)
    rots = [rotation_of(H, f_est, w, h) for H in Hs]
    entry = dict(camera=cam_name, device=f"/dev/video{dev}", resolution=[w, h],
                 f_px=round(f_est, 1), hfov_deg=round(hf, 2), vfov_deg=round(vf, 2),
                 cx=w / 2, cy=h / 2, distortion="not modelled",
                 movements=len(Hs), rest_poses=len(rests),
                 f_per_movement_iqr=[round(x, 1) for x in np.percentile(pf, [25, 75])],
                 nod_movements=sum(1 for r in rots if r[0] > r[1]),
                 turn_movements=sum(1 for r in rots if r[0] <= r[1]),
                 rotations_deg=[dict(zip(("nod_up", "turn_right", "roll_cw"),
                                         [round(v, 2) for v in rotation_signed(H, f_est, w, h)])) for H in Hs],
                 method="rotation self-calibration between rest poses (camera_calib.py)",
                 date=time.strftime("%Y-%m-%d %H:%M"))
    data = json.load(open(OUT)) if os.path.exists(OUT) else {}
    data[f"{cam_name} {w}x{h}"] = entry
    json.dump(data, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(entry, indent=2, ensure_ascii=False))
    print("saved", OUT)


if __name__ == "__main__":
    main()
