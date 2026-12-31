"""관절 각도로 M0609 팔의 위치를 계산한다. 움직이기 전에 지나갈 길을 검사하는 용도. 순수 Python, mm와 도, base_link 기준."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

TCP = 212.6                     # 손목 끝에서 그리퍼 끝(TCP)까지
# 로봇에 설정된 관절 한계에서 5도 안쪽. 5번은 로봇이 135도를 넘는 이동을 거부했다(12-31, 알람 1207)
LIMIT = np.array([355.0, 355.0, 145.0, 355.0, 130.0, 355.0])
FLANGE_TOOL0 = np.eye(4)        # URDF의 tool0은 손목 끝과 원점이 같고 축 방향만 다르다
FLANGE_TOOL0[:3, :3] = Rotation.from_euler("xyz", [180, -90, 0], degrees=True).as_matrix()
# 그리퍼와 카메라를 대표하는 점들 (손목 끝 기준). 앞 3개는 손가락 끝, 마지막 2개는 카메라 앞면의 양 끝
HAND = np.array([(-50, 0, 250), (50, 0, 250), (0, 0, 250), (-70, 0, 120), (70, 0, 120), (0, 0, 60),
                 (-15, 110, -10), (80, 110, -10), (33, 76, 5), (0, -60, 0), (-15, 82, 34), (80, 82, 34)], float)


def _step(axis, angle, move=(0, 0, 0)):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    m = np.eye(4)
    m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]] if axis == "z" else [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    m[:3, 3] = move
    return m


def frames(q):
    """어깨, 팔꿈치, 손목, 손목 끝의 위치와 방향 (4x4)"""
    shoulder = _step("z", q[0], (0, 0, 135)) @ _step("y", q[1], (0, 6.2, 0))
    elbow = shoulder @ _step("y", q[2], (0, 0, 411))
    wrist = elbow @ _step("z", q[3], (0, 0, 368)) @ _step("y", q[4])
    return shoulder, elbow, wrist, wrist @ _step("z", q[5], (0, 0, 121))


def many(Q):
    """frames()를 여러 자세에 한꺼번에. 넷 모두 (n, 4, 4)"""
    Q = np.radians(np.atleast_2d(np.asarray(Q, float)))

    def step(axis, k, move=(0, 0, 0)):
        T, c, s = np.tile(np.eye(4), (len(Q), 1, 1)), np.cos(Q[:, k]), np.sin(Q[:, k])
        i, j = (0, 1) if axis == "z" else (2, 0)
        T[:, i, i], T[:, i, j], T[:, j, i], T[:, j, j], T[:, :3, 3] = c, -s, s, c, move
        return T
    shoulder = step("z", 0, (0, 0, 135)) @ step("y", 1, (0, 6.2, 0))
    elbow = shoulder @ step("y", 2, (0, 0, 411))
    wrist = elbow @ step("z", 3, (0, 0, 368)) @ step("y", 4)
    return shoulder, elbow, wrist, wrist @ step("z", 5, (0, 0, 121))


def flange(q):
    return frames(q)[3]


def tool0(q):
    return flange(q) @ FLANGE_TOOL0


def tcp(q):
    T = flange(q)
    return T[:3, 3] + TCP * T[:3, 2]


def reach(z, down=False):
    """높이 z에서 그리퍼 끝(TCP)이 닿는 가장 먼 수평 거리 (mm). down: 그리퍼를 수직으로 내렸을 때. 벽, 물건, 안전 간격은 생각하지 않는다."""
    shoulder, hand = 135.0, 121.0 + TCP
    far, up = (411.0 + 368.0, z + hand - shoulder) if down else (411.0 + 368.0 + hand, z - shoulder)
    return float(np.sqrt(max(0.0, far ** 2 - up ** 2)))


def between(start, goal, count):
    """관절 이동(movej)이 지나는 관절 각도들"""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    return start + (goal - start) * np.linspace(0, 1, count)[:, None]


def path_points(start, goal, count=25):
    """그리퍼와 카메라가 지나갈 점들 (count, 점, 3)"""
    T = np.array([flange(q) for q in between(start, goal, count)])
    return np.einsum("nij,kj->nki", T[:, :3, :3], HAND) + T[:, None, :3, 3]


def shifted(q, move):
    """손목의 방향은 그대로 두고 move(mm)만큼 옮긴 관절 각도. 닿지 않으면 None"""
    now = np.array(q, float)
    goal = flange(now)
    goal[:3, 3] += move

    def off(j):
        T = flange(j)
        return np.r_[goal[:3, 3] - T[:3, 3], 300 * Rotation.from_matrix(goal[:3, :3] @ T[:3, :3].T).as_rotvec()]
    e = off(now)
    for _ in range(60):
        if np.linalg.norm(e) < 0.05:
            return now if (np.abs(now) < LIMIT).all() else None
        J = np.column_stack([(e - off(now + d)) / 0.01 for d in np.eye(6) * 0.01])
        turn = np.linalg.solve(J.T @ J + 0.5 * np.eye(6), J.T @ e)
        now = now + turn * min(1.0, 8.0 / max(1e-9, np.abs(turn).max()))
        e = off(now)
    return None
