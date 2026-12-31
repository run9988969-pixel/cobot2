"""로봇이 본 쪽으로 어디를 거쳐 갈지 정하고 길을 검사한다. 계산만 하며 로봇에 명령하지 않는다. 순수 Python, mm와 도.

기다리는 자세 → 본 쪽의 기본 자세 → 본 곳이 사진 가운데에 오게 위치만 옮기기 → 기다리는 자세.
검사하는 것: 팔 전체와 웹캠, 테이블, 벽, 사람 쪽의 간격, 그리고 카메라가 본 적 있는 물건과 그리퍼의 간격.
모르는 것: 카메라가 본 적 없는 물건과 사람. 그래서 움직일 때는 비상정지를 손에 들고 있어야 한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import yaml

from . import arm_model as arm

BOX, JOG_BOX = 150.0, 200.0     # 기본 자세에서 벗어나도 되는 거리: 처음 맞출 때, 방향키로 옮길 때
JOG = 40.0                      # 방향키 한 번에 옮길 거리
JOG_WAY = dict(left=(-1, 0, 0), right=(1, 0, 0), up=(0, -1, 0), down=(0, 1, 0))      # 카메라 사진 기준
DISTANCE = 450.0                # 본 곳에서 카메라까지 맞출 거리
GAP, PATH_GAP = 100.0, 60.0     # 보이는 물건과 그리퍼의 간격: 위치를 맞출 때, 자세 사이를 오갈 때
NEAR_END = 150.0                # 출발, 도착 자리에서 이 안이면 간격을 그 자리만큼만 요구
MOST_TURN, JOG_TURN = 60.0, 130.0       # 한 관절이 돌아도 되는 각도
KNOWN = MOST_TURN + 5           # 아는 자세에서 이보다 멀면 움직이지 않는다
LIFTS = [(-15, 0), (-15, -15), (-20, -20), (-30, -15), (-15, -30), (0, -30)]         # 중간에 J2, J3을 더 드는 각도
CUT_ROOM, HAND_ROOM = 60, 110   # 잘린 물건을 다시 찍을 때 사진 끝에서 띄울 화소. 아래쪽에는 그리퍼가 보인다
ARM_R, HAND_R, WEBCAM_R = 75.0, 95.0, 60.0      # 팔, 카메라를 단 그리퍼, 웹캠의 반 두께
BACKS = (150.0, 100.0, 50.0)    # 바로 못 갈 때 직선으로 먼저 물러날 거리
BACK_WAYS = ((-1, 0, 0), (-0.7, 0, 0.7), (0, 0, 1))        # 물러날 쪽: 받침 쪽, 비스듬히 위, 위
LINE_SPEED = 50.0               # 직선으로 갈 때의 빠르기 (mm/s)
LINE_STEP, LINE_TURN = 10.0, 3.0        # 직선 길을 검사하는 간격 (mm), 그 사이에 관절이 돌아도 되는 각도
PATH_STEP = 4.0                 # 길을 검사하는 간격 (도)
CLOSEST, ALIKE = 20, 1.0        # 시선에 가장 가까운 점 몇 개를 볼지, 비슷하다고 볼 각도 차이
GRID, GONE = 10.0, 40.0         # 본 표면을 모으는 간격, 이보다 뒤가 보이면 치워진 것
TOO_CLOSE = dict(webcam="웹캠", table="테이블", wall="벽", user="사람 쪽")


class Refused(RuntimeError):
    """갈 수 없다. 글은 사용자에게 보여 줄 이유."""


class Blocked(Refused):
    """길 가까이에 물건이 보인다. 사람이 보고 정할 수 있다."""


def near(q, pose, gap=3.0) -> bool:
    return bool(np.abs(np.subtract(q, pose)).max() < gap)


def degrees_between(a, b):
    a, b = np.asarray(a) / np.linalg.norm(a), np.asarray(b) / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def load_look(path) -> dict:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for q in (d["home"], d["wait"], *d["views"].values(), *d["lens"].values()):
        if len(q) != 6:
            raise ValueError(f"관절 각도가 6개가 아닙니다: {q}")
    if not 0 < d["speed_deg_s"] <= 20:
        raise ValueError("speed_deg_s는 0보다 크고 20 이하여야 합니다")
    return d


def still_there(cloud, photo):
    """모아 둔 점 중 새 사진의 깊이와 어긋나지 않는 것 (사진 밖이거나 가려진 점은 그대로 둔다)"""
    x, y, z = photo.T[:3, :3].T @ (cloud - photo.T[:3, 3]).T
    front, (h, w) = np.maximum(z, 1.0), photo.depth.shape
    u = np.round(x / front * photo.K[0, 0] + photo.K[0, 2]).astype(int)
    v = np.round(y / front * photo.K[1, 1] + photo.K[1, 2]).astype(int)
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    seen = np.zeros(len(cloud))
    seen[inside] = photo.depth[v[inside], u[inside]]
    return seen <= z + GONE


class Straight(list):
    """직선(MoveL)으로 move(mm)만큼 옮겨 도착할 관절 각도. 손의 방향은 그대로다. way: 지나는 관절 각도들"""

    def __init__(self, way, move):
        super().__init__(float(v) for v in way[-1])
        self.way, self.move = way, [float(v) for v in move]


def straight(now, move):
    """now에서 move만큼 직선으로 가는 길. 닿지 않거나 관절이 갑자기 크게 도는 곳을 지나면 None"""
    count = int(np.ceil(np.linalg.norm(move) / LINE_STEP))
    way = [np.array(now, float)]
    for k in range(count):
        q = arm.shifted(way[-1], np.divide(move, count))
        if q is None or np.abs(q - way[-1]).max() > LINE_TURN:
            return None
        way.append(q)
    return Straight(way, move)


class LookPlan:
    def __init__(self, look, T_tool0_camera, webcam, clouds=None, surfaces=None):
        """look: load_look(). webcam: 웹캠의 위치. clouds, surfaces: 전에 카메라로 본 점들 {자세 이름: (n, 3)}"""
        self.look, self.webcam = look, np.asarray(webcam, float)
        self.home, self.wait, self.views, self.lens = look["home"], look["wait"], look["views"], look["lens"]
        self.mount = arm.FLANGE_TOOL0 @ np.asarray(T_tool0_camera, float)       # 손목 끝에서 카메라까지
        self.clouds, self.surfaces = dict(clouds or {}), dict(surfaces or {})

    # -------------------------------------------------------- 어느 쪽 ---
    def choose(self, eye, way):
        """본 쪽의 이름. 전에 본 표면 중 시선이 가장 가까이 지나는 쪽이고, 표면을 모르면 기본 자세의 기준점과 비교한다."""
        centers = {n: (arm.flange(q) @ self.mount @ [0, 0, DISTANCE, 1])[:3] for n, q in self.views.items()}
        apart = {n: degrees_between(c - eye, way) for n, c in centers.items()}
        if any(len(self.surfaces.get(n, ())) < CLOSEST for n in centers):
            return min(apart, key=apart.get)
        gaps = {}
        for n in centers:
            lines = self.surfaces[n] - eye
            best = np.partition(lines @ way / np.linalg.norm(lines, axis=1), -CLOSEST)[-CLOSEST:]
            gaps[n] = float(np.degrees(np.arccos(np.clip(best, -1, 1))).mean())
        return min((n for n in gaps if gaps[n] <= min(gaps.values()) + ALIKE), key=apart.get)

    def remember(self, name, photo):
        """이 자세에서 본 것을 다음 길 검사와 방향 고르기에 쓴다."""
        self.clouds[name] = photo.solid
        if name not in self.views:
            return
        for other, cloud in self.surfaces.items():
            self.surfaces[other] = cloud[still_there(cloud, photo)]
        cloud = np.vstack([self.surfaces.get(name, np.zeros((0, 3))), photo.solid])
        first = np.unique(np.floor(cloud / GRID).astype(int), axis=0, return_index=True)[1]
        self.surfaces[name] = cloud[first].astype(np.float32)

    # -------------------------------------------------------- 길 검사 ---
    def free(self, q):
        """팔 전체에서 웹캠, 테이블, 벽, 사람 쪽까지 남는 거리"""
        shoulder, elbow, wrist, hand = (T[:3, 3] for T in arm.frames(q))
        T = arm.flange(q)
        parts = [(shoulder, elbow, ARM_R), (elbow, wrist, ARM_R), (wrist, hand, ARM_R), (hand, arm.tcp(q), HAND_R), (hand, (T @ self.mount)[:3, 3], HAND_R)]
        P, R = [], []
        for a, b, r in parts:
            k = max(2, int(np.linalg.norm(b - a) / 25) + 1)
            P.append(a + (b - a) * np.linspace(0, 1, k)[:, None])
            R.append(np.full(k, r))
        P, R = np.concatenate(P), np.concatenate(R)
        post = np.hypot(np.hypot(*(P[:, :2] - self.webcam[:2]).T), np.maximum(0, P[:, 2] - self.webcam[2]))     # 웹캠과 그 아래 받침대
        out = np.hypot(P[:, 0], P[:, 1]) > 250                                  # 로봇 받침은 테이블 위에 있다
        room = self.look["workspace"]
        return dict(webcam=float((post - R).min() - WEBCAM_R), table=float((P[:, 2] - R)[out].min(initial=999.0)),
                    wall=float((room["wall_front"] - P[:, 0] - R).min()), user=float((P[:, 1] - R).min() - room["user_side"]))

    def check_arm(self, a, b):
        """팔 전체가 a → b로 가는 동안 너무 가까워지면 Refused"""
        start, need = self.free(a), self.look["keep_free"]
        count = max(4, int(np.ceil(np.abs(np.subtract(b, a)).max() / PATH_STEP)) + 1)
        for q in arm.between(a, b, count)[1:]:
            for name, d in self.free(q).items():
                if d < min(need[name], start[name] - 1):                        # 처음부터 가까웠으면 더 나빠지지만 않으면 된다
                    raise Refused(f"가는 길에 로봇 팔이 {TOO_CLOSE[name]}에 너무 가까워집니다 ({d:.0f} mm)")

    def _clear(self, way, tree):
        if way[:, :, 2].min() < self.look["workspace"]["lowest"]:
            return False
        gaps = tree.query(way.reshape(-1, 3))[0].reshape(way.shape[:2]).min(axis=1)
        need = np.full(len(way), PATH_GAP)
        for end in (0, -1):
            close = np.linalg.norm(way - way[end], axis=2).max(axis=1) < NEAR_END
            need[close] = np.minimum(need[close], gaps[end] - 5)
        return bool((gaps >= need).all())

    def _tree(self):
        """전에 본 물건들. 세 쪽을 다 본 적이 없으면 검사할 수 없어 None"""
        if not all(len(self.clouds.get(n, ())) for n in self.views):
            return None
        return cKDTree(np.concatenate([c[::3] for c in self.clouds.values()]))

    def _stops(self, here, goal):
        """들를 자세들. 한 번에 가도 되면 [], 길 가까이에 물건이 보이면 None"""
        here, goal = np.array(here, float), np.array(goal, float)
        tree = self._tree()
        if tree is None:
            return []
        if self._clear(arm.path_points(here, goal), tree):
            return []
        for lift in LIFTS:
            middle = (here + goal) / 2 + [0, *lift, 0, 0, 0]
            if self._clear(np.concatenate([arm.path_points(here, middle), arm.path_points(middle, goal)]), tree):
                return [middle.tolist()]
        return None

    def known(self, now):
        poses = [self.home, self.wait, *self.views.values(), *self.lens.values()]
        if min(np.abs(np.subtract(now, p)).max() for p in poses) > KNOWN:
            raise Refused("로봇이 모르는 자세에 있습니다. HMI나 펜던트로 준비자세에 보낸 뒤 다시 하세요")

    def legs(self, now, goal, force=False, shifted=False):
        """goal까지 차례로 갈 관절 각도들. 전부 검사한 뒤에만 돌려준다. shifted: 기본 자세에서 우리가 옮겨 둔 자리에서 출발

        관절 이동(MoveJ)으로 바로, 막히면 직선(MoveL)으로 조금 물러난 뒤에, 그것도 막히면 다른 렌즈 자세를 거쳐 간다.
        """
        if not shifted:
            self.known(now)
        if near(now, goal, 1.0):
            return []
        try:
            stops = self._stops(now, goal)
            if stops is None and not force:
                raise Blocked("가는 길 가까이에 물건이 보입니다")
            return self._checked(now, [*(stops or []), list(goal)])
        except Refused:
            for way in self._around(now, goal):
                try:
                    return self._checked(now, way, None if force else self._tree())
                except Refused:
                    continue
            raise

    def _around(self, now, goal):
        """바로 갈 수 없을 때 해 볼 길들"""
        for far in BACKS:
            for side in BACK_WAYS:
                back = straight(now, np.multiply(side, far))
                if back is not None:
                    yield [back, list(goal)]
        if (near(goal, self.home) or near(goal, self.wait)) and any(near(now, q) for q in self.lens.values()):
            last = [] if near(goal, self.wait) else [list(goal)]
            others = [q for q in self.lens.values() if not near(now, q)]
            for q in sorted(others, key=lambda q: np.abs(np.subtract(q, self.wait)).max()):        # 많이 돌지 않는 것부터
                yield [list(q), list(self.wait), *last]

    def lens_legs(self, now, name):
        """렌즈를 보여 줄 자세까지. 준비자세에서는 먼저 위로 올라간다."""
        self.known(now)
        return self._checked(now, ([list(self.wait)] if near(now, self.home) else []) + [list(self.lens[name])])

    def _checked(self, now, legs, tree=None):
        """legs를 차례로 검사한다. tree: 본 물건들. 주면 그리퍼와의 간격도 본다."""
        at = now
        for q in legs:
            way = q.way if isinstance(q, Straight) else [at, q]
            for a, b in zip(way, way[1:]):
                self.check_arm(a, b)
            if tree is not None and not self._clear(np.concatenate([arm.path_points(a, b, 25 if len(way) == 2 else 2) for a, b in zip(way, way[1:])]), tree):
                raise Refused("가는 길 가까이에 물건이 보입니다")
            at = q
        return legs

    # ------------------------------------------------------ 위치 맞추기 ---
    def shift(self, photo, here, view, want, parts, *, jog=False):
        """카메라의 방향은 그대로 두고 want만큼, 안 되면 그 일부만큼 옮긴 관절 각도. 못 가면 Refused"""
        why = "더 옮길 수 없습니다"
        for part in parts:
            try:
                return self._shift(photo, np.array(here, float), np.array(self.views[view]), np.asarray(want, float) * part, jog)
            except Refused as e:
                why = str(e)
        raise Refused(why)

    def _shift(self, photo, here, base, move, jog):
        if np.abs(arm.tcp(here) + move - arm.tcp(base)).max() > (JOG_BOX if jog else BOX) + 10:
            raise Refused("움직일 수 있는 범위의 끝입니다")
        goal = arm.shifted(here, move)
        if goal is None:
            raise Refused("팔이 닿지 않는 곳입니다")
        if np.abs(goal - base).max() > (JOG_TURN if jog else MOST_TURN) or np.abs(goal - here).max() > MOST_TURN:
            raise Refused("관절이 너무 많이 돌아야 합니다")
        way = arm.path_points(here, goal)
        if way[:, :, 2].min() < self.look["workspace"]["lowest"]:
            raise Refused("그리퍼가 너무 낮아집니다")
        middle = way[:, :3].mean(1)
        if np.abs(middle - middle[0]).max() > np.abs(move).max() + 80:
            raise Refused("가는 길이 크게 휘어집니다")
        cloud = photo.cloud[::7]
        if len(cloud):
            gaps = cKDTree(cloud).query(way.reshape(-1, 3))[0].reshape(way.shape[:2]).min(axis=1)
            if gaps.min() < GAP and gaps.min() < gaps[0] - 2:                   # 이미 가까우면 멀어지는 쪽만
                raise Refused("물건과 너무 가까워집니다")
        self.check_arm(here, goal)
        return goal.tolist()


def to_middle(photo, spot):
    """본 곳이 사진 가운데에 오게 옮길 거리"""
    return np.clip(spot - DISTANCE * photo.T[:3, 2] - photo.T[:3, 3], -BOX, BOX)


def to_side(photo, side):
    """방향키 한 번만큼 옮길 거리"""
    return photo.T[:3, :3] @ np.array(JOG_WAY[side], float) * JOG


def to_whole(photo, thing):
    """잘린 물건이 사진 안에 다 들어오게 옮길 거리. 물건 쪽으로 다가가지 않고 사진과 나란히만 옮긴다."""
    half, (high, wide) = max(thing["span"]), photo.depth.shape                  # 안 보이는 부분도 보이는 만큼 있다고 본다
    room = min(half + CUT_ROOM, wide / 2), min(half + CUT_ROOM, high / 2), min(half + HAND_ROOM, high / 2)
    now = np.array(thing["pixel"], float)
    goal = np.array([np.clip(now[0], room[0], wide - room[0]), np.clip(now[1], room[1], high - room[2])])
    far = photo.T[:3, 2] @ (np.asarray(thing["point"]) - photo.T[:3, 3])
    return photo.T[:3, :3] @ np.array([*((now - goal) / [photo.K[0, 0], photo.K[1, 1]] * far), 0.0])
