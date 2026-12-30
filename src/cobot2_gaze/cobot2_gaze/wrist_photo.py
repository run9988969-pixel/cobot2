"""로봇 손목 카메라로 찍은 사진 한 장과 그 안의 위치 계산. 순수 Python이며 길이는 mm, 기준은 base_link."""

from __future__ import annotations

import cv2
import numpy as np

OWN_HAND = 250.0        # 카메라에서 이보다 가까운 것은 그리퍼로 보고 무시
FARTHEST = 1500.0
SEEN_DEG = 4.0          # 시선에서 이 각도 안에 사진 속 표면이 있어야 본 곳이 찍힌 것으로 본다


class WristPhoto:
    def __init__(self, image, depth, K, T):
        """depth: image와 같은 화소의 깊이 (mm). T: 카메라의 위치와 방향 (4x4)."""
        self.image, self.depth, self.K, self.T = image, np.asarray(depth, float), np.asarray(K, float).reshape(3, 3), np.asarray(T, float)
        rows, columns = np.mgrid[0:self.depth.shape[0]:4, 0:self.depth.shape[1]:4]
        far = self.depth[::4, ::4]
        good = (far > OWN_HAND) & (far < FARTHEST)
        self.cloud = self.to_base(columns[good], rows[good], far[good])

    @property
    def surface(self) -> str:
        """카메라가 어디를 보고 있는지: 아래면 table, 앞이면 wall, 옆이면 drawer."""
        x, _, z = self.T[:3, 2]
        return "table" if -z > 0.7 else "wall" if x > 0.7 else "drawer"

    def to_base(self, u, v, far):
        spots = np.array([(u - self.K[0, 2]) / self.K[0, 0] * far, (v - self.K[1, 2]) / self.K[1, 1] * far, far])
        return (self.T[:3, :3] @ spots).T + self.T[:3, 3]

    def pixel(self, point):
        q = self.K @ (self.T[:3, :3].T @ (np.asarray(point, float) - self.T[:3, 3]))
        return q[0] / q[2], q[1] / q[2]

    def place(self, u, v):
        """화소 (u, v)의 실제 위치. 깊이를 잴 수 없으면 None."""
        x, y = int(u), int(v)
        if not (0 <= x < self.depth.shape[1] and 0 <= y < self.depth.shape[0]):
            return None
        patch = self.depth[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        good = patch[patch > OWN_HAND]
        return None if len(good) <= 10 else self.to_base(u, v, float(np.median(good)))

    def sees(self, eye, way) -> bool:
        """본 곳이 이 사진에 찍혔는지."""
        if not len(self.cloud):
            return False
        to = self.cloud - eye
        ahead = to @ way
        aside = np.linalg.norm(to - ahead[:, None] * way, axis=1)
        return bool((np.degrees(np.arctan2(aside, ahead)) < SEEN_DEG).any())

    def hit(self, eye, way):
        """눈에서 시선 방향으로 가다가 처음 만나는 표면, 없으면 None."""
        if not len(self.cloud):
            return None
        ahead = (self.cloud - eye) @ way
        side = np.linalg.norm(self.cloud - eye - ahead[:, None] * way, axis=1)
        close = np.flatnonzero((side < 10) & (ahead > 200))
        close = close[np.argsort(ahead[close])]
        # 거리가 30 mm 넘게 벌어지면 다른 물체로 보고, 눈에서 가장 가까운 것을 고른다
        for group in np.split(close, np.flatnonzero(np.diff(ahead[close]) > 30) + 1):
            if len(group) < 8:
                continue
            spots = self.cloud[group]
            middle = spots.mean(axis=0)
            flat = np.linalg.svd(spots - middle, full_matrices=False)[2][2]
            slope = way @ flat
            far = (middle - eye) @ flat / slope if abs(slope) > 0.03 else np.median(ahead[group])
            return eye + way * float(np.clip(far, ahead[group[0]], ahead[group[-1]]))
        return None


class UprightView:
    """사진을 사람이 보기 좋은 방향으로 돌린 화면."""

    SIZE = 900

    def __init__(self, photo):
        up = np.array([0, 1.0, 0]) if photo.surface == "table" else np.array([0, 0, 1.0])
        side = photo.T[:3, :3].T @ up
        self.turn = int(np.argmax([-side[1], side[0], side[1], -side[0]]))       # 왼쪽으로 90도씩 돌린 횟수
        self.H, self.W = photo.image.shape[:2]
        img = np.ascontiguousarray(np.rot90(photo.image, self.turn))
        self.k = 1.0 if self.turn % 2 == 0 else self.SIZE / img.shape[0]
        img = cv2.resize(img, None, fx=self.k, fy=self.k)
        self.pad = max(0, (self.SIZE * 4 // 3 - img.shape[1]) // 2)
        self.img = cv2.copyMakeBorder(img, 0, 0, self.pad, self.pad, cv2.BORDER_CONSTANT, value=(40, 40, 40))

    def seen(self, u, v):
        """사진의 화소 → 화면의 위치"""
        a, b = {0: (u, v), 1: (v, self.W - 1 - u), 2: (self.W - 1 - u, self.H - 1 - v), 3: (self.H - 1 - v, u)}[self.turn]
        return a * self.k + self.pad, b * self.k

    def raw(self, a, b):
        """화면의 위치 → 사진의 화소"""
        a, b = (a - self.pad) / self.k, b / self.k
        return {0: (a, b), 1: (self.W - 1 - b, a), 2: (self.W - 1 - a, self.H - 1 - b), 3: (b, self.H - 1 - a)}[self.turn]
