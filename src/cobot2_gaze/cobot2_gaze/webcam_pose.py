"""표식 없이 웹캠의 위치와 방향을 구한다. 순수 Python, mm, base_link 기준.

로봇 카메라와 웹캠이 같은 얼굴을 동시에 찍은 사진을 쓴다. 위치는 로봇 카메라에 보인 웹캠 몸통의 깊이로 잰다.
얼굴은 작고 거의 평평해서 위치까지 얼굴로 구하면 30 cm 넘게 틀린다. 그래서 얼굴 점으로는 방향만 구한다.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .scan_files import upright

EYES = [468, 473]               # 두 눈동자
MAX_DT_MS = 300.0               # 두 사진의 시각 차이가 이보다 크면 쓰지 않는다
SPREAD = 150.0                  # 얼굴 가운데 깊이에서 이보다 먼 점은 뺀다
WORST_PX = 25.0
SCREEN_PX = 45                  # 웹캠을 찾을 화소 범위


class NoWebcam(RuntimeError):
    """웹캠 위치를 구하지 못했다. 글은 이유."""


def faces_finder(model):
    """find(사진, 최소 높이) → 가장 큰 얼굴의 478개 점(화소) 또는 None. 뒤에 있는 다른 사람은 작아서 빠진다."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(model)), num_faces=4))

    def tall(f):
        return np.ptp(f[:, 1])

    def once(bgr, low):
        got = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
        h, w = bgr.shape[:2]
        faces = [np.array([[p.x * w, p.y * h] for p in f]) for f in got.face_landmarks]
        return max((f for f in faces if tall(f) >= low), key=tall, default=None)

    def find(bgr, min_height=0.07):
        h, w = bgr.shape[:2]
        low = min_height * h
        whole = once(bgr, low)
        if whole is not None:
            return whole
        parts = []                                      # 큰 사진의 작은 얼굴은 놓치므로 나눠서 다시 본다
        for y in (0, h // 4, h // 2):
            for x in (0, w // 4, w // 2):
                f = once(bgr[y:y + h // 2, x:x + w // 2], low)
                if f is not None:
                    parts.append(f + [x, y])
        return max(parts, key=tall, default=None)
    return find


def webcam_body(p, guess=None, pixel=None, near=100.0):
    """로봇 카메라 사진에서 웹캠 몸통의 (자리, 화소) 또는 None. pixel: 사람이 짚은 화소(그러면 guess는 쓰지 않는다)"""
    h, w = p.depth.shape
    clicked = pixel is not None
    if not clicked:
        q = (guess - p.T[:3, 3]) @ p.T[:3, :3]
        if q[2] <= 0:
            return None
        pixel = p.K[0, 0] * q[0] / q[2] + p.K[0, 2], p.K[1, 1] * q[1] / q[2] + p.K[1, 2]
    u0, v0 = int(round(pixel[0])), int(round(pixel[1]))
    if not (0 <= u0 < w and 0 <= v0 < h):
        return None
    ys, xs = np.mgrid[max(0, v0 - SCREEN_PX):min(h, v0 + SCREEN_PX + 1), max(0, u0 - SCREEN_PX):min(w, u0 + SCREEN_PX + 1)]
    z = p.depth[ys, xs].astype(float)
    m = z > 0
    P = np.c_[(xs[m] - p.K[0, 2]) * z[m] / p.K[0, 0], (ys[m] - p.K[1, 2]) * z[m] / p.K[1, 1], z[m]] @ p.T[:3, :3].T + p.T[:3, 3]
    if clicked:
        at = np.hypot(xs[m] - u0, ys[m] - v0) < 8
        if at.sum() < 10:
            return None
        guess = np.median(P[at], axis=0)
    close = np.linalg.norm(P - guess, axis=1) < near
    if close.sum() < 30:
        return None
    close = np.linalg.norm(P - np.median(P[close], axis=0), axis=1) < 60.0
    return np.median(P[close], axis=0), (u0, v0)


def save_where(out, p, body):
    """무엇을 웹캠으로 보았는지 표시한 사진. 틀린 자리도 오차로는 드러나지 않아 사람이 이 사진을 봐야 한다.
    where.json은 이 사진을 클릭한 곳을 원래 화소로 바꾸는 데 쓴다."""
    up, back = upright(p.color, p.T)
    up = up.copy()
    o, a, b = back(np.array([[0, 0], [1, 0], [0, 1]], float))
    if body is not None:
        c = np.linalg.solve(np.c_[a - o, b - o], np.array(body[1], float) - o)
        c = int(round(c[0])), int(round(c[1]))
        cv2.circle(up, c, 45, (0, 0, 0), 7)
        cv2.circle(up, c, 45, (0, 255, 0), 3)
        cv2.drawMarker(up, c, (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
    cv2.imwrite(str(out / "where.png"), up)
    (out / "where.json").write_text(json.dumps(dict(photo=p.name, found=body is not None, size=list(up.shape[1::-1]), origin=o.tolist(),
                                                    dx=(a - o).tolist(), dy=(b - o).tolist())))


def depth_at(depth, pts):
    out, (h, w) = np.full(len(pts), np.nan), depth.shape
    for i, (x, y) in enumerate(np.round(pts).astype(int)):
        if 2 <= x < w - 2 and 2 <= y < h - 2:
            d = depth[y - 2:y + 3, x - 2:x + 3].astype(float)
            d = d[d > 0]
            if len(d) >= 5:
                out[i] = np.median(d)
    return out


def face_points(p, face):
    """로봇 카메라에 보인 얼굴 점의 (3D 자리, 쓸 수 있는 점)"""
    z = depth_at(p.depth, face)
    ok = np.isfinite(z)
    if ok.sum() < 50:
        return None
    ok &= np.abs(z - np.nanmedian(z)) < SPREAD
    return np.c_[(face[:, 0] - p.K[0, 2]) * z / p.K[0, 0], (face[:, 1] - p.K[1, 2]) * z / p.K[1, 1], z] @ p.T[:3, :3].T + p.T[:3, 3], ok


def project(O, T, K):
    q = (O - T[:3, 3]) @ T[:3, :3]
    return (q[:, :2] / q[:, 2:3]) @ K[:2, :2].T + K[:2, 2]


def direction(at, O, I, K, look):
    """at에 있는 웹캠이 어느 쪽을 보는지. look: 처음 짐작으로 볼 곳"""
    z = (look - at) / np.linalg.norm(look - at)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)

    def off(r):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rotation.from_rotvec(r).as_matrix(), at
        return (project(O, T, K) - I).ravel()
    return Rotation.from_rotvec(least_squares(off, Rotation.from_matrix(np.c_[x, np.cross(z, x), z]).as_rotvec(), loss="huber", f_scale=3.0).x).as_matrix()


def find_webcam_pose(session, snaps, find, guesses=(), pixel=None, log=print) -> dict:
    """session/webcam_calib/에 결과와 확인용 사진을 쓴다. 믿을 수 없으면 webcam_calib_unreliable.json으로 남기고 NoWebcam.

    find: faces_finder(). guesses: 웹캠이 있을 만한 곳(전에 구한 위치). pixel: 사람이 첫 사진에서 짚은 웹캠의 화소.
    """
    out = Path(session) / "webcam_calib"
    out.mkdir(exist_ok=True)
    guesses = [np.asarray(g, float) for g in guesses if g is not None]
    obj, img, eyes, bodies, used, K = [], [], [], [], [], None
    for p in snaps:
        got = p.webcam()
        if got is None:
            continue
        picture, info = got
        if abs(info.get("minus_color_stamp_ms", 0.0)) > MAX_DT_MS:
            log(f"{p.name}: 두 사진의 시각이 {info['minus_color_stamp_ms'] / 1000:+.1f}초 달라 쓰지 않음")
            continue
        lens = info.get("intrinsics")
        if not lens:
            log(f"{p.name}: 이 웹캠의 화각을 모릅니다 (camera_intrinsics.json)")
            continue
        Kw = np.array([[lens["f_px"], 0, lens["cx"]], [0, lens["f_px"], lens["cy"]], [0, 0, 1.0]])
        if K is not None and not np.allclose(K, Kw):
            continue
        up, back = upright(p.color, p.T)
        ours, theirs = find(up), find(picture)
        if ours is None or theirs is None:
            log(f"{p.name}: {'로봇 카메라' if ours is None else '웹캠'}에서 얼굴을 찾지 못함")
            continue
        pts = face_points(p, back(ours))
        if pts is None:
            log(f"{p.name}: 얼굴의 깊이를 재지 못함")
            continue
        W, ok = pts
        K = Kw
        body = None
        if pixel is not None and not used:
            body = webcam_body(p, pixel=pixel)
            guesses = [] if body is None else [body[0]]
        else:
            for g in guesses:
                body = webcam_body(p, g)
                if body is not None:
                    guesses = [g]
                    break
        if body is not None:
            bodies.append(body[0])
        if not used:
            save_where(out, p, body)
            first = picture
        used.append(p)
        obj.append(W[ok])
        img.append(theirs[ok])
        if ok[EYES].all():
            eyes.append(W[EYES].mean(0))
        log(f"{p.name}: 얼굴 점 {int(ok.sum())}쌍")
    if not used:
        raise NoWebcam("얼굴이 웹캠과 로봇 카메라에 함께 보인 사진이 없습니다")
    O, I = np.concatenate(obj), np.concatenate(img)
    if not bodies:
        (out / "webcam_calib.json").unlink(missing_ok=True)
        raise NoWebcam("로봇 카메라 사진에서 웹캠을 찾지 못했습니다. 사진에서 웹캠을 클릭해 주세요")
    at, look = np.median(bodies, axis=0), np.mean(eyes, axis=0) if eyes else O.mean(0)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = direction(at, O, I, K, look), at
    turn = [np.degrees(Rotation.from_matrix(direction(at + d, O, I, K, look).T @ T[:3, :3]).magnitude()) for d in 20.0 * np.vstack([np.eye(3), -np.eye(3)])]
    there = project(O, T, K)
    err, axis = np.linalg.norm(there - I, axis=1), T[:3, 2]
    for (a, b), (c, d) in zip(I[:len(obj[0])].astype(int), there[:len(obj[0])].astype(int)):
        cv2.circle(first, (a, b), 2, (0, 255, 0), -1)
        cv2.circle(first, (c, d), 2, (0, 0, 255), -1)
    cv2.imwrite(str(out / "check.png"), first)
    info = dict(session=Path(session).name, photos=[p.name for p in used], T_base_webcam=T.tolist(), K=K.tolist(), image_size=list(first.shape[1::-1]),
                position_mm=at.tolist(), heading_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))), pitch_deg=float(np.degrees(np.arcsin(axis[2]))),
                position_from=f"RealSense depth of the webcam body ({len(bodies)} photo(s))", pairs=len(O), reproj_px_median=float(np.median(err)),
                reproj_px_p90=float(np.percentile(err, 90)), direction_change_if_position_2cm_off_deg=float(max(turn)),
                eyes_mm=look.tolist() if eyes else None, note="camera frame: x right, y down, z forward (OpenCV). Distortion not modelled.")
    good = bool(np.median(err) < WORST_PX)
    # 나쁜 결과가 가장 새 보정으로 쓰이면 안 된다
    (out / ("webcam_calib.json" if good else "webcam_calib_unreliable.json")).write_text(json.dumps(info, indent=1))
    (out / ("webcam_calib_unreliable.json" if good else "webcam_calib.json")).unlink(missing_ok=True)
    log(f"웹캠 위치 {np.round(at).astype(int).tolist()} mm, 얼굴 점 오차 {np.median(err):.1f}px")
    if not good:
        raise NoWebcam("얼굴 점의 오차가 커서 쓸 수 없습니다")
    return info
