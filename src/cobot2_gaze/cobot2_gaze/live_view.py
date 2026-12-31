"""실시간 시선 화면의 안내 글과, 시선 화살표를 그린 웹캠 그림. 나머지는 앱(`scene_view`)이 그린다. 순수 Python이다."""

from __future__ import annotations

import cv2
import numpy as np

RED, BLUE, GREEN, BROWN, ORANGE = (60, 40, 200), (150, 90, 30), (70, 120, 30), (20, 100, 170), (0, 90, 200)


def advice(face, h, target, objs, problem, old_webcam, calibrated, seen):
    """지금 알아야 할 것 한 줄과 색(BGR). 색은 GazeView.level로 바뀐다."""
    if not face:
        return "얼굴이 안 보입니다. 웹캠 앞에 서서 얼굴을 웹캠 쪽으로 두세요", RED
    if old_webcam:
        return "예전 웹캠 위치를 쓰고 있습니다. 웹캠을 옮겼다면 웹캠 위치를 다시 보정하세요", RED
    if not calibrated:
        return "이 사람의 시선 보정이 없어 위치가 많이 어긋납니다", BROWN
    if target:
        return f"{target['id']}번 물체를 보고 있습니다", GREEN
    if h is None:
        return "테이블과 벽이 아닌 곳을 보고 있습니다", BLUE
    if h[0] != "table":
        return "벽을 보고 있습니다" if h[0] == "wall" else "벽 왼쪽 박스를 보고 있습니다", BLUE
    if problem:
        return f"테이블을 보고 있습니다. 물체 위치를 받지 못하고 있습니다 ({problem})", BROWN
    if seen < 0.05:
        return "로봇 카메라가 테이블을 보고 있지 않아 물체가 표시되지 않습니다", BROWN
    return "테이블을 보고 있습니다. " + ("물체를 1초쯤 바라보면 골라집니다" if objs else "찾은 물체가 없습니다"), BLUE


def webcam_picture(frame, maps, eye=None, way=None, wide=480):
    """작은 웹캠 그림. 눈에서 보는 쪽으로 화살표를 그린다. eye: mm, way: 로봇 기준 방향"""
    k = wide / frame.shape[1]
    small = cv2.resize(frame, (wide, round(frame.shape[0] * k)), interpolation=cv2.INTER_AREA)
    if eye is None:
        return small
    f, T = wide / 2 / np.tan(np.radians(maps.hfov / 2)), maps.T_base_webcam
    a, b = (T[:3, :3].T @ (np.asarray(p, float) - T[:3, 3]) for p in (eye, np.asarray(eye, float) + 150 * np.asarray(way, float)))
    if a[2] > 0 and b[2] > 0:
        a, b = (tuple(int(v) for v in np.clip(p[:2] / p[2] * f + (wide / 2, small.shape[0] / 2), -999, 999)) for p in (a, b))
        cv2.circle(small, a, 5, (0, 0, 255), -1)
        cv2.arrowedLine(small, a, b, (0, 0, 255), 4, cv2.LINE_AA, tipLength=0.25)
    return small
