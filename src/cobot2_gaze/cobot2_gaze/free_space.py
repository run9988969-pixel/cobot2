"""로봇 둘레를 20 mm 칸으로 나눠 빈 곳, 물건, 아직 모르는 곳을 기억하고, 그 안에서 갈 수 있는 길과 다음에 찍을 자세를 고른다.

계산만 하며 로봇에 명령하지 않는다. 순수 Python, mm와 도, base_link 기준.
모르는 칸은 물건으로 본다: 팔은 카메라가 비어 있는 것을 본 곳으로만 지나간다.
모르는 것: 사진을 찍은 뒤에 들어온 물건과 사람, 얇은 전선, 유리. 그래서 비상정지를 손에 들고 있어야 한다.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from . import arm_model as arm

CELL = 20.0
LOW, HIGH = np.array([-700.0, -800.0, -60.0]), np.array([960.0, 1000.0, 1100.0])     # 지도의 범위
NEAR, FAR = 280.0, 1300.0                       # 깊이를 믿는 거리
FREE, UNKNOWN, WEAK, SOLID = -1, 0, 1, 2        # 0보다 크면 물건. SOLID는 그 뒤가 두 번 보여야 빈 곳이 된다
GAP_SOLID, GAP_UNKNOWN = 60.0, 10.0             # 팔 겉면에서 물건, 모르는 칸까지 띄울 거리
GAP_AGAIN = 25.0                                # 이미 지나온 길은 이만큼 덜 띄워도 된다 (칸 하나의 차이는 측정 잡음)
GAP_START = 20.0                                # 서 있는 자리가 물건에 이보다 가까우면 움직이지 않는다
WATCH = 150.0                                   # 가는 동안 길에서 이 거리 안에 새로 나타난 것을 본다
SHOULDER, SHOULDER_R = np.array([0.0, 0.0, 135.0]), 230.0      # 어깨 바로 둘레의 위팔은 지도와 견주지 않는다
ARM_R, HAND_R, WEBCAM_R = 75.0, 95.0, 60.0      # 팔, 카메라를 단 그리퍼, 웹캠의 반 두께
CABLE = 80.0                                    # 팔에 늘어진 전선이 카메라에 물건으로 보이지 않게 더 뺄 두께
# 스스로 고르는 자세는 더 좁게: 도착한 각도가 조금 달라도 다음 이동이 막히지 않게 2도 더 안쪽. 2번과 3번의 한계(95, 135도)는 펜던트에서 아직 확인하지 않은 값이다
JOINT_LIMIT = np.minimum(arm.LIMIT, [355.0, 90.0, 130.0, 355.0, 355.0, 355.0]) - 2.0
J5_LEAST = 10.0                                 # 손목이 펴지는 자세를 피한다
STEP = 2.0                                      # 길을 검사하는 간격 (도)
SPAN = np.array([70.0, 45.0, 45.0, 70.0, 50.0, 90.0])          # 한 번에 움직일 관절의 가장 큰 변화
STRIDES = (0.25, 0.6, 1.0)      # SPAN에 곱할 걸음
LEAST = 400.0                                   # 새로 보일 칸이 이보다 적은 자세로는 가지 않는다


def way(a, b, step=STEP):
    """관절 이동이 지나는 관절 각도들"""
    return arm.between(a, b, max(2, int(np.ceil(np.abs(np.subtract(b, a)).max() / step)) + 1))


class Body:
    """팔 전체를 두께가 있는 점들로 나타낸다."""

    def __init__(self, T_tool0_camera):
        self.mount = arm.FLANGE_TOOL0 @ np.asarray(T_tool0_camera, float)
        self.count = None

    def camera(self, Q):
        return arm.many(Q)[3] @ self.mount

    def spheres(self, Q):
        """(점 (n, m, 3), 두께 (m), 어느 부분 (m): 0 위팔, 1 아래팔과 손목, 2 손, 손목 끝 (n, 4, 4))"""
        shoulder, elbow, wrist, T = arm.many(Q)
        hand, tip, cam = T[:, :3, 3], T[:, :3, 3] + arm.TCP * T[:, :3, 2], (T @ self.mount)[:, :3, 3]
        shoulder, elbow, wrist = shoulder[:, :3, 3], elbow[:, :3, 3], wrist[:, :3, 3]
        lines = [(shoulder, elbow, ARM_R, 0), (elbow, wrist, ARM_R, 1), (wrist, hand, ARM_R, 1), (hand, tip, HAND_R, 2), (hand, cam, HAND_R, 2)]
        if self.count is None:                          # 길이는 바뀌지 않으므로 점의 수도 늘 같다
            self.count = [max(2, int(np.linalg.norm(b[0] - a[0]) / 25) + 2) for a, b, _, _ in lines]
            self.R = np.concatenate([np.full(k, r) for k, (_, _, r, _) in zip(self.count, lines)])
            self.part = np.concatenate([np.full(k, p) for k, (_, _, _, p) in zip(self.count, lines)])
        P = [a[:, None] + (b - a)[:, None] * np.linspace(0, 1, k)[None, :, None] for k, (a, b, _, _) in zip(self.count, lines)]
        return np.concatenate(P, 1), self.R, self.part, T

    def own(self, q):
        """(점, 두께) 로봇 자신과 늘어진 전선. 카메라에 보여도 물건이 아니다."""
        P, R, part, _ = self.spheres([q])
        foot = np.array([[0, 0, z] for z in np.arange(0, 400, 40.0)])
        return np.r_[P[0], foot], np.r_[R + np.where(part == 2, 0, CABLE), np.full(len(foot), 160.0)]


class FreeSpace:
    def __init__(self, room, webcam):
        """room: scan.yaml의 gaps. webcam: 웹캠의 위치"""
        self.n = np.round((HIGH - LOW) / CELL).astype(int)
        self.state, self.tries = np.zeros(self.n, np.int8), np.zeros(self.n, np.uint8)      # tries: 봤지만 여전히 모르는 횟수
        self.centre = np.stack(np.meshgrid(*[LOW[i] + (np.arange(self.n[i]) + 0.5) * CELL for i in range(3)], indexing="ij"), -1)
        x, y, z = np.moveaxis(self.centre, -1, 0)
        self.fixed = (z < 0) | (np.hypot(x, y) < 110) & (z < 200) | (x > room["wall_front"])                # 테이블, 로봇 받침, 벽
        self.fixed |= (np.hypot(x - webcam[0], y - webcam[1]) < WEBCAM_R) & (z < webcam[2] + WEBCAM_R)      # 웹캠과 받침대
        self.state[self.fixed] = SOLID
        low, high = np.array(room["fill"], float).T
        self.want = np.all((self.centre > low) & (self.centre < high), -1) & ~self.fixed
        self.fresh()

    def fresh(self):
        self.to_solid = distance_transform_edt(self.state <= 0) * CELL
        self.to_unknown = distance_transform_edt(self.state != UNKNOWN) * CELL

    def index(self, P):
        i = np.floor((np.asarray(P) - LOW) / CELL).astype(int)
        return i, np.all((i >= 0) & (i < self.n), -1)

    def at(self, field, P, outside):
        i, ok = self.index(P)
        out = np.full(ok.shape, outside, field.dtype)
        out[ok] = field[tuple(i[ok].T)]
        return out

    def near(self, P, R):
        """점들에서 R 안에 있는 칸"""
        m = np.zeros(self.n, bool)
        for p, r in zip(P, R):
            a = np.clip(np.floor((p - r - LOW) / CELL).astype(int), 0, self.n)
            b = np.clip(np.ceil((p + r - LOW) / CELL).astype(int) + 1, 0, self.n)
            s = tuple(slice(i, j) for i, j in zip(a, b))
            m[s] |= ((self.centre[s] - p) ** 2).sum(-1) < r * r
        return m

    def carve(self, body, Q, clear=40.0):
        """팔이 지나온 곳은 비어 있다. clear: 팔 겉면에서 이만큼까지"""
        P, R, _, _ = body.spheres(Q)
        self.state[self.near(P.reshape(-1, 3), np.tile(R + clear, len(P))) & ~self.fixed & (self.state == UNKNOWN)] = FREE

    def add(self, depth, K, T, hidden=None, own=None):
        """멈춰서 찍은 깊이 사진 한 장. hidden: 그리퍼가 가리는 화소, own: Body.own(). 새로 알게 된 칸의 수를 돌려준다."""
        d = np.array(depth, np.float32)
        hidden = np.zeros(d.shape, bool) if hidden is None else hidden
        d[hidden] = 0
        self._fill_pinholes(d, hidden)
        hit, before = self._measured(d, K, T, own), self.state.copy()
        free = self._seen_through(d, K, T) & ~hit & ~self.fixed
        self.state[hit] = SOLID
        self.state[free & (before == SOLID)] = WEAK
        self.state[free & (before <= WEAK)] = FREE
        self.fresh()
        return int(((before == UNKNOWN) & (self.state != UNKNOWN) & self.want).sum())

    @staticmethod
    def _fill_pinholes(d, hidden):
        """점처럼 빠진 깊이는 잡음이다. 그보다 크게 빠진 곳(유리, 반짝이는 것)은 모르는 채로 둔다."""
        _, label, stats, _ = cv2.connectedComponentsWithStats(((d == 0) & ~hidden).astype(np.uint8), connectivity=8)
        small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] <= 30)
        m = np.isin(label, small[small > 0])
        d[m] = cv2.dilate(d, np.ones((7, 7), np.uint8))[m]

    def _measured(self, d, K, T, own):
        """표면이 재진 칸"""
        ok, e = (d > NEAR) & (d < FAR), np.ones((3, 3), np.uint8)
        ok &= (cv2.dilate(d, e) - cv2.erode(d, e)) < 0.05 * d + 15             # 두 표면 사이에 생기는 가짜 깊이
        ok[1::2], ok[:, 1::2] = False, False
        P = to_base(d, *np.nonzero(ok), K, T)
        if own is not None and len(P):
            for p, r in zip(*own):
                P = P[((P - p) ** 2).sum(1) >= (r + 30) ** 2]
        i, inside = self.index(P)
        hits = np.zeros(self.n, np.int32)
        np.add.at(hits, tuple(i[inside].T), 1)
        return hits >= 5

    def _seen_through(self, d, K, T):
        """칸을 지나는 모든 화소가 그 뒤를 보고 있으면 빈 칸"""
        q, (h, w) = 4, d.shape
        small = d[:h // q * q, :w // q * q].reshape(h // q, q, w // q, q).min((1, 3))
        C = (self.centre.reshape(-1, 3) - T[:3, 3]) @ T[:3, :3]
        z = C[:, 2]
        see = np.flatnonzero((z > 60) & (z < FAR - CELL))
        u, v = (C[see, 0] * K[0, 0] / z[see] + K[0, 2]) / q, (C[see, 1] * K[1, 1] / z[see] + K[1, 2]) / q
        inside = (u >= 0) & (u < small.shape[1]) & (v >= 0) & (v < small.shape[0])
        see, u, v = see[inside], u[inside].astype(int), v[inside].astype(int)
        steps = np.array([4, 5, 6, 8, 10, 13, 17, 23, 32, 45, 64, 90])
        r = np.minimum(np.searchsorted(steps, np.ceil(0.87 * CELL * K[0, 0] / z[see] / q).astype(int) + 1), len(steps) - 1)
        free = np.zeros(self.state.size, bool)
        for b in np.unique(r):
            nearest = cv2.erode(small, np.ones((2 * steps[b] + 1,) * 2, np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            s = r == b
            free[see[s]] = nearest[v[s], u[s]] > z[see[s]] + 25
        return free.reshape(self.n)

    def known(self):
        """채우고 싶은 곳 중 아는 칸의 비율"""
        return float((self.state[self.want] != UNKNOWN).mean())


def to_base(d, v, u, K, T, scale=1):
    """화소 (v, u)의 자리. scale: d가 원래 사진을 몇 칸씩 건너뛴 것인지"""
    z = d[v, u].astype(np.float64)
    return np.column_stack([(u * scale - K[0, 2]) * z / K[0, 0], (v * scale - K[1, 2]) * z / K[1, 1], z]) @ T[:3, :3].T + T[:3, 3]


class GapPlanner:
    """지나온 자세들의 나무(tree). 새 자세는 지나온 자세 중 하나에서 바로 갈 수 있는 곳만 고른다."""

    def __init__(self, space, body, room, webcam, K, size, start, speed, seed=None):
        """size: 사진의 (가로, 세로)"""
        self.space, self.body, self.room, self.webcam, self.speed = space, body, room, np.asarray(webcam, float), speed
        self.rng = np.random.default_rng(seed)
        self.nodes, self.parent, self.here, self.done = [np.asarray(start, float)], [-1], 0, set()
        u, v = np.meshgrid((np.arange(24) + 0.5) / 24 * size[0], (np.arange(14) + 0.5) / 14 * size[1])
        self.rays = np.column_stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1], np.ones(u.size)])
        self.depths = np.arange(NEAR + 20, FAR - 100, CELL)
        self.share = (size[0] / 24 / K[0, 0]) * (size[1] / 14 / K[1, 1]) * self.depths ** 2 / CELL ** 2        # 빛줄기 하나가 대표하는 칸 수

    # -------------------------------------------------------- 길 검사 ---
    def room_left(self, Q):
        """자세마다 남는 거리 (음수면 너무 가깝다). {이유: (n,)}"""
        P, R, part, T = self.body.spheres(Q)
        room, x, y, z = self.room, P[..., 0], P[..., 1], P[..., 2]
        mine = (part == 0) & (np.linalg.norm(P - SHOULDER, axis=2) < SHOULDER_R)
        solid = np.where(mine, 999.0, self.space.at(self.space.to_solid, P, 0.0) - R)
        unknown = np.where(mine, 999.0, self.space.at(self.space.to_unknown, P, 0.0) - R)
        ends = np.stack([T[:, :3, 3] + arm.TCP * T[:, :3, 2], T[:, :3, 3], (T @ self.body.mount)[:, :3, 3]], 1)
        post = np.hypot(np.hypot(x - self.webcam[0], y - self.webcam[1]), np.maximum(0, z - self.webcam[2]))
        upper, hand = P[:, part == 0], P[:, part == 2]
        own = np.linalg.norm(upper[:, :, None] - hand[:, None], axis=-1).min((1, 2)) - ARM_R - HAND_R
        box, Q = room["box"], np.atleast_2d(Q)
        beside = np.where(ends[..., 1] > box["y"], np.minimum(ends[..., 0] - box["x"], ends[..., 2] - box["hand_z"]), 999.0).min(1)
        arm_beside = np.where(y > box["y"], np.minimum(x - box["x"], z - R - box["arm_z"]), 999.0).min(1)
        return {"물건": solid.min(1) - GAP_SOLID, "아직 모르는 곳": unknown.min(1) - GAP_UNKNOWN, "테이블": np.minimum(
                    ends[..., 2].min(1) - room["lowest"], np.where(np.hypot(x, y) > 250, z - R, 999.0).min(1) - room["keep_free"]["table"]),
                "벽": np.minimum(room["wall_front"] - room["hand_from_wall"] - ends[..., 0].max(1), (room["wall_front"] - x - R).min(1) - room["keep_free"]["wall"]),
                "사람 쪽": np.minimum(ends[..., 1].min(1) - room["user_side"], (y - R).min(1) - room["user_side"] + 150),
                "웹캠": (post - R).min(1) - WEBCAM_R - room["keep_free"]["webcam"], "박스": np.minimum(beside, arm_beside),
                "로봇 자신": own - 20.0, "관절 한계": (JOINT_LIMIT - np.abs(Q)).min(1), "펴진 손목": np.abs(Q[:, 4]) - J5_LEAST}

    def blocked(self, a, b, again=False):
        """a에서 b로 가지 못하는 이유, 갈 수 있으면 None. 서 있는 자리가 이미 조금 가까우면 더 가까워지지만 않으면 된다."""
        for name, left in self.room_left(way(a, b)).items():
            allow = -GAP_AGAIN if again and name == "물건" else 0.0
            if left[0] < 0 and name != "아직 모르는 곳":
                allow = min(allow, left[0] - 1.0)
                if name == "물건" and left[0] < GAP_START - GAP_SOLID:
                    return "팔이 이미 물건에 너무 가까이 있습니다"
            if left.min() < allow:
                return f"{name}에 너무 가까워집니다"
        return None

    # ------------------------------------------------------ 다음 사진 ---
    def _looks_at(self, T):
        """카메라에서 나간 빛줄기들의 자리와 그 칸의 상태, 물건에 막히기 전인지"""
        P = T[:3, 3] + (self.rays @ T[:3, :3].T)[:, None] * self.depths[None, :, None]
        state = self.space.at(self.space.state, P, SOLID)
        return P, state, np.cumsum(state > 0, 1) == 0

    def gain(self, Q):
        """자세마다 새로 보일 칸의 수. 봐도 모르던 칸은 볼 때마다 덜 센다."""
        out = np.zeros(len(Q))
        for n, T in enumerate(self.body.camera(Q)):
            P, state, open_ = self._looks_at(T)
            new = open_ & (state == UNKNOWN)
            new &= (np.cumsum(new, 1) <= 15) & self.space.at(self.space.want, P, False)
            out[n] = (new * self.share * 0.25 ** self.space.at(self.space.tries, P, 0)).sum()
        return out

    def tried(self, q):
        """찍은 뒤: 보였어야 하는데 아직 모르는 칸을 적어 둔다."""
        P, state, open_ = self._looks_at(self.body.camera([q])[0])
        i, ok = self.space.index(P[open_ & (state == UNKNOWN)])
        m = np.zeros(self.space.n, bool)
        m[tuple(i[ok].T)] = True
        m = maximum_filter(m, 3)                        # 빛줄기 사이가 칸보다 넓다
        self.space.tries[m & (self.space.tries < 5)] += 1

    def _best(self, q, count=1500):
        """q에서 바로 갈 수 있는 자세 중 시간에 비해 가장 많이 보이는 곳. (자세, 보일 칸 수) 또는 None"""
        Q = q + self.rng.uniform(-1, 1, (count, 6)) * SPAN * self.rng.choice(STRIDES, (count, 1))
        Q = Q[np.min(list(self.room_left(Q).values()), 0) >= 0]
        if not len(Q):
            return None
        gain = self.gain(Q)
        score = np.where(gain >= LEAST, gain / (np.abs(Q - q).max(1) / self.speed + 5.0), 0)
        for i in np.argsort(-score)[:60]:
            if score[i] <= 0:
                break
            if self.blocked(q, Q[i]) is None:
                return Q[i], float(gain[i])
        return None

    def back(self, i, j):
        """i에서 j까지 나무를 따라 지나는 자세의 번호"""
        def up(k):
            return [k] + (up(self.parent[k]) if self.parent[k] >= 0 else [])
        a, b = up(i), up(j)
        meet = next(k for k in a if k in b)
        return a[1:a.index(meet) + 1] + b[:b.index(meet)][::-1]

    def next(self):
        """(먼저 지나갈 자세 번호들, 어디에서, 새 자세, 보일 칸 수). 더 찍을 곳이 없으면 None"""
        for k in [self.here] + [k for k in range(len(self.nodes) - 1, -1, -1) if k != self.here]:
            if k in self.done:
                continue
            hops = self.back(self.here, k)
            stops = [self.nodes[self.here], *(self.nodes[h] for h in hops)]
            if any(self.blocked(a, b, again=True) for a, b in zip(stops, stops[1:])):
                continue
            found = self._best(self.nodes[k])
            if found is not None:
                return hops, k, *found
            self.done.add(k)
        return None

    def add(self, parent, q):
        self.nodes.append(np.asarray(q, float))
        self.parent.append(parent)
        self.here = len(self.nodes) - 1
        if len(self.nodes) % 5 == 0:
            self.done.clear()                           # 새로 빈 곳이 보이면 예전 자리에서도 갈 곳이 생긴다

    def home(self, now, count=600):
        """시작 자세까지 차례로 갈 관절 각도들. 바로, 지나온 길, 한 곳을 돌아가는 길 순서로 찾고 없으면 None"""
        goal = self.nodes[0]
        if self.blocked(now, goal) is None:
            return [goal]
        stops = [self.nodes[h] for h in self.back(self.here, 0)]
        if stops and not any(self.blocked(a, b, again=True) for a, b in zip([now, *stops], stops)):
            return stops
        low, high = np.minimum(now, goal) - 40, np.maximum(now, goal) + 40
        Q = self.rng.uniform(low, high, (count, 6))
        Q = Q[np.min(list(self.room_left(Q).values()), 0) >= 0]
        for q in Q[np.argsort(np.abs(Q - now).max(1) + np.abs(Q - goal).max(1))][:40]:
            if self.blocked(now, q) is None and self.blocked(q, goal) is None:
                return [q, goal]
        return None

    def watched(self, a, b):
        """가는 동안 살펴볼 칸: 길 둘레에서 지금까지 확실히 비어 있던 곳"""
        P, R, _, _ = self.body.spheres(way(a, b, 5.0))
        s = self.space
        return s.near(P.reshape(-1, 3), np.tile(R + WATCH, len(P))) & (s.state == FREE) & (s.to_solid > 100) & (s.to_unknown > 60)
