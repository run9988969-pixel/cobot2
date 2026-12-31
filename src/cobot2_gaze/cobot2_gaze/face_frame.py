"""얼굴이 로봇 카메라와 웹캠에 모두 다 들어오는지 보고, 사람이 어느 쪽으로 움직일지 정한다. 로봇은 움직이지 않는다. 순수 Python."""

from __future__ import annotations

import cv2
import numpy as np

# 얼굴이 있어야 할 범위 (사진에서의 비율: 왼쪽, 위, 오른쪽, 아래). 로봇 카메라는 오른쪽 끝을 그리퍼가 가린다
ROBOT_AREA, WEBCAM_AREA = (0.04, 0.04, 0.90, 0.96), (0.02, -0.03, 0.98, 0.98)
ROBOT_LEAST, WEBCAM_LEAST = 0.07, 0.25          # 이보다 작은 얼굴은 뒤에 있는 다른 사람


def box(face, shape):
    h, w = shape[:2]
    return np.r_[face.min(0) / [w, h], face.max(0) / [w, h]]


def outside(b, area):
    return {s for s, bad in zip(("left", "top", "right", "bottom"), (b[0] < area[0], b[1] < area[1], b[2] > area[2], b[3] > area[3])) if bad}


def judge(robot, webcam):
    """할 일 한 마디. right, left는 사람의 오른쪽, 왼쪽이다 (카메라는 앞에서 보므로 사람의 오른쪽이 사진의 왼쪽)."""
    if robot is None or webcam is None:
        return "none" if robot is webcam else "rs-none" if robot is None else "wc-none"
    a, b = outside(robot, ROBOT_AREA), outside(webcam, WEBCAM_AREA)
    want = {s for s in ("left", "right") if s in a or s in b}
    if len(want) == 2 or "top" in b:                # 서로 다른 쪽이거나 너무 가깝다 (웹캠은 아래에서 올려다본다)
        return "back"
    if want:
        return want.pop()
    return "closer" if "bottom" in b else "lower" if "top" in a else "higher" if "bottom" in a else "ok"


def draw(img, b, area, height=480):
    """거울처럼 뒤집은 사진. 범위 밖은 어둡고 얼굴 네모는 맞으면 초록색"""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(round(np.clip(k, 0, 1) * n)) for k, n in zip(area, (w, h, w, h)))
    v = (img * 0.4).astype(np.uint8)
    v[y0:y1, x0:x1] = img[y0:y1, x0:x1]
    if b is not None:
        cv2.rectangle(v, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), (40, 40, 230) if outside(b, area) else (60, 200, 60), max(3, h // 200))
    return cv2.resize(cv2.flip(v, 1), (int(w * height / h), height), interpolation=cv2.INTER_AREA)


def look(robot_picture, webcam_picture, find):
    """(할 일, 두 카메라를 나란히 놓은 사진). robot_picture는 바로 세운 것"""
    a, b = find(robot_picture, ROBOT_LEAST), find(webcam_picture, WEBCAM_LEAST)
    a = None if a is None else box(a, robot_picture.shape)
    b = None if b is None else box(b, webcam_picture.shape)
    return judge(a, b), np.hstack([draw(robot_picture, a, ROBOT_AREA), np.full((480, 10, 3), 255, np.uint8), draw(webcam_picture, b, WEBCAM_AREA)])
