"""로봇이 어디로 어떻게 움직일지 정하기. ~/gaze_test/follow_surface.py의 자세와 규칙을 그대로 옮긴 것

기다리는 자세(WAIT) → 본 방향의 기본 자세(VIEWS) → 본 곳이 화면 가운데에 오게 X, Y, Z로만 옮기기 → WAIT
여기서는 계산만 한다. 실제 이동과 정지는 robot_look.py가 한다.
"""
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

import direction
from arm import path_points, tool

HERE = Path(__file__).resolve().parent
# (이름, 카메라가 보는 방향의 기본 자세 J1~J6). 각도는 그대로 두고 X, Y, Z만 옮긴다
VIEWS = [
    ("아래", [-0.012, 14.787, 68.440, 0.104, 96.801, 0.004]),
    ("옆 벽", [4.203, -12.930, 127.694, 6.026, -15.327, 80.419]),
    ("앞 서랍", [-13.122, 35.101, 77.188, 65.986, 93.894, -25.283]),
]
HOME = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]         # 준비자세
WAIT = [0.0, -5.0, 60.0, 0.0, 125.0, 0.0]       # 기다리는 자세 (위로 올라간 자세)
BOX = 150.0             # 기본 자세에서 X, Y, Z로 움직여도 되는 거리 (mm)
JOG, JOG_BOX = 40.0, 200.0      # 방향키 한 번에 옮길 거리, 방향키로 기본 자세에서 벗어나도 되는 거리 (mm)
JOG_WAY = {"left": (-1, 0, 0), "right": (1, 0, 0), "up": (0, -1, 0), "down": (0, 1, 0)}     # 카메라 화면 기준 방향
DISTANCE = 450.0        # 본 곳에서 카메라까지 맞출 거리 (mm)
GAP = 100.0             # 카메라에 보이는 물체와 그리퍼 사이의 최소 간격 (mm)
LOWEST = 150.0          # 그리퍼가 이 높이보다 내려가지 않기 (로봇 기준 mm)
MOST_TURN = 60.0        # 위치를 맞출 때 한 관절이 돌아도 되는 최대 각도
JOG_TURN = 130.0        # 방향키로 여러 번 옮겼을 때 기본 자세에서 한 관절이 돌아도 되는 최대 각도
OWN_HAND = 250.0        # 카메라에서 이보다 가까운 것은 그리퍼로 보고 무시 (mm)
AROUND = HERE / "around.npz"    # 지난번 실행에서 카메라로 본 주변 물건들. 가는 길을 검사하는 데 씀
LIFTS = [(-15, 0), (-15, -15), (-20, -20), (-30, -15), (-15, -30), (0, -30)]    # 바로 갈 때 중간에 J2, J3을 더 드는 각도
PATH_GAP = 60.0         # 자세 사이를 오갈 때 물건과 그리퍼 사이의 최소 간격 (mm)
NEAR_END = 150.0        # 출발, 도착 자리에서 이 거리 안이면 물건과의 간격을 그 자리만큼만 요구 (mm)
CUT_ROOM = 60           # 잘린 물건을 다시 찍을 때 화면 끝에서 띄울 거리 (픽셀)
HAND_ROOM = 110         # 화면 아래쪽은 그리퍼가 보여서 더 띄우기 (픽셀)


def unit(v):
    return np.asarray(v) / np.linalg.norm(v)


def near(joints, pose, gap=3.0):
    return bool(np.abs(np.array(joints) - np.array(pose)).max() < gap)


def is_clear(way, tree):
    """지나갈 점들(way)이 보이는 물건들과 충분히 떨어져 있는지"""
    if way[:, :, 2].min() < LOWEST:
        return False
    gaps = tree.query(way.reshape(-1, 3))[0].reshape(way.shape[:2]).min(axis=1)
    need = np.full(len(way), PATH_GAP)
    for end in (0, -1):                 # 출발, 도착 자리는 원래 물건과 가까울 수 있음. 그 근처에서만 봐줌
        close = np.linalg.norm(way - way[end], axis=2).max(axis=1) < NEAR_END
        need[close] = np.minimum(need[close], gaps[end] - 5)
    return bool((gaps >= need).all())


def find_way(here, goal, clouds):
    """들를 자세들. []이면 한 번에 가도 됨, None이면 가는 길 가까이에 물건이 보임"""
    if not all(len(clouds.get(name, ())) for name, _ in VIEWS):     # 세 방향을 다 본 적이 없으면 검사할 수 없음
        return []
    here, goal, tree = np.array(here), np.array(goal), cKDTree(np.concatenate([c[::3] for c in clouds.values()]))
    if is_clear(path_points(here, goal), tree):
        return []
    for lift in LIFTS:
        middle = (here + goal) / 2 + [0, *lift, 0, 0, 0]
        if is_clear(np.concatenate([path_points(here, middle), path_points(middle, goal)]), tree):
            return [middle.tolist()]
    return None


def load_around():
    if not AROUND.exists():
        return {}
    with np.load(AROUND) as saved:
        return {name: saved[name] for name in saved.files}


def save_all(clouds, surfaces):
    """쓰는 도중에 꺼져도 예전 파일이 남게, 다른 이름으로 쓴 뒤 바꾸기"""
    for path, data in ((AROUND, {n: clouds[n] for n, _ in VIEWS if len(clouds.get(n, ()))}), (direction.SAVED, surfaces)):
        part = path.with_name(path.stem + "_part.npz")
        np.savez_compressed(part, **data)
        os.replace(part, path)


def choose_view(eye, way, surfaces, mount):
    """(VIEWS의 번호, 방향마다 시선과의 각도)"""
    names = [name for name, _ in VIEWS]
    centers = {name: (tool(p) @ mount @ [0, 0, DISTANCE, 1])[:3] for name, p in VIEWS}
    chosen, apart, _, _ = direction.choose(eye, way, centers, surfaces)
    return names.index(chosen), apart


class Scene:
    """로봇이 멈춘 자리에서 본 화면과, 그 안의 점들의 로봇 기준 위치"""

    def __init__(self, image, depths, k, place, camera):
        """depths: 멈춘 뒤에 찍힌 깊이 사진들(mm). 중간값을 씀.  place: 로봇이 알려준 좌표(posx),  camera: 카메라 위치(4x4)"""
        self.image, self.k, self.place, self.camera = image, k, list(place[:6]), camera
        stack = np.stack(depths).astype(np.float32)
        stack[stack == 0] = np.nan
        with np.errstate(all="ignore"):
            self.depth = np.nan_to_num(np.nanmedian(stack, axis=0)) if np.isfinite(stack).any() else stack[0] * 0
        rows, columns = np.mgrid[0:self.depth.shape[0]:4, 0:self.depth.shape[1]:4]
        far = self.depth[::4, ::4]
        jump = cv2.morphologyEx(self.depth.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((9, 9)))[::4, ::4]
        good = (far > OWN_HAND) & (far < 1500)
        self.cloud = self.to_robot(columns[good], rows[good], far[good])
        self.solid = self.cloud[jump[good] < 40]        # 이동할 길을 검사할 때 쓸 점들. 물건 가장자리의 가짜 깊이는 뺌

    def to_robot(self, x, y, far):
        spots = np.array([(x - self.k[2]) / self.k[0] * far, (y - self.k[3]) / self.k[1] * far, far])
        return (self.camera[:3, :3] @ spots).T + self.camera[:3, 3]

    def pixel(self, spot):
        """로봇 기준 위치가 화면의 어디인지. 화면 밖이면 None"""
        x, y, z = self.camera[:3, :3].T @ (spot - self.camera[:3, 3])
        if z <= 0:
            return None
        u, v = x / z * self.k[0] + self.k[2], y / z * self.k[1] + self.k[3]
        inside = 0 <= u < self.image.shape[1] and 0 <= v < self.image.shape[0]
        return (int(u), int(v)) if inside else None

    def hit(self, eye, way):
        """눈에서 시선 방향으로 가다가 처음 만나는 표면"""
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
            flat = np.linalg.svd(spots - middle, full_matrices=False)[2][2]     # 그 자리 표면의 방향
            slope = way @ flat
            far = (middle - eye) @ flat / slope if abs(slope) > 0.03 else np.median(ahead[group])
            low, high = ahead[group[0]], ahead[group[-1]]
            return eye + way * float(np.clip(far, low, high))
        return None

    def guess(self, eye, way):
        """본 곳이 화면 밖일 때: 보이는 가장 넓은 면을 늘려서 만나는 곳 어림하기"""
        if len(self.cloud) < 500:
            return None
        random = np.random.default_rng(0)
        some = self.cloud[random.choice(len(self.cloud), min(3000, len(self.cloud)), replace=False)]
        best, count = None, 0
        for _ in range(150):
            a, b, c = some[random.choice(len(some), 3, replace=False)]
            flat = np.cross(b - a, c - a)
            if np.linalg.norm(flat) < 100:
                continue
            flat = unit(flat)
            on = int((np.abs((some - a) @ flat) < 8).sum())
            if on > count:
                best, count = (a, flat), on
        if best is None or abs(way @ best[1]) < 0.1:
            return None
        far = (best[0] - eye) @ best[1] / (way @ best[1])
        spot = eye + way * far
        return spot if far > 200 and np.linalg.norm(spot - np.median(self.cloud, axis=0)) < 600 else None


def safe_joints(here, solve, scene, base, shift, box, turn=MOST_TURN):
    """카메라 각도는 그대로 두고 shift(mm)만큼 옮길 관절 각도. 안전하지 않으면 (None, 이유)
    here: 지금 관절 각도,  solve(좌표): 로봇 제어기가 계산한 관절 각도 (닿지 않으면 None)"""
    from arm import pose_matrix
    here, now = np.array(here), pose_matrix(scene.place)
    if np.abs(now[:3, 3] + shift - tool(base)[:3, 3]).max() > box + 10:
        return None, "움직일 수 있는 범위의 끝입니다"
    joints = solve([float(v) for v in np.r_[scene.place[:3] + shift, scene.place[3:]]])
    if joints is None:
        return None, "팔이 닿지 않는 곳입니다"
    joints = here + (np.array(joints) - here + 180) % 360 - 180
    made = tool(joints)
    if np.linalg.norm(made[:3, 3] - now[:3, 3] - shift) > 20 or np.abs(made[:3, :3] - now[:3, :3]).max() > 0.05:
        return None, "관절 각도 계산이 맞지 않습니다"
    if np.abs(joints - np.array(base)).max() > turn or np.abs(joints - here).max() > MOST_TURN:
        return None, "관절이 너무 많이 돌아야 합니다"
    way = path_points(here, joints)
    if way[:, :, 2].min() < LOWEST:
        return None, "그리퍼가 너무 낮아집니다"
    middle = way[:, :3].mean(1)
    if np.abs(middle - middle[0]).max() > np.abs(shift).max() + 80:
        return None, "가는 길이 크게 휘어집니다"
    cloud = scene.cloud[::7]
    if len(cloud):
        gaps = [np.linalg.norm(cloud[:, None] - points, axis=2).min() for points in way]
        if min(gaps) < GAP and min(gaps) < gaps[0] - 2:       # 이미 가까우면 멀어지는 쪽만 허용
            return None, "물건과 너무 가까워집니다"
    return joints.tolist(), ""


def to_middle(scene, spot):
    """본 곳이 화면 가운데에 오게 하려면 옮겨야 할 X, Y, Z (mm)"""
    return np.clip(spot - DISTANCE * scene.camera[:3, 2] - scene.camera[:3, 3], -BOX, BOX)


def to_whole(scene, spot, pixel, span):
    """잘린 물건이 화면 안에 다 들어오게 하려면 옮겨야 할 X, Y, Z. 물건 쪽으로 다가가지 않고 화면과 나란히만 옮긴다
    span: 화면에서 물건의 (가로, 세로) 크기 (픽셀)"""
    half = max(span)                                    # 안 보이는 부분도 보이는 만큼 있다고 보고 넉넉히
    high, wide = scene.depth.shape
    room = min(half + CUT_ROOM, wide / 2), min(half + CUT_ROOM, high / 2), min(half + HAND_ROOM, high / 2)
    now = np.array(pixel, float)
    goal = np.array([np.clip(now[0], room[0], wide - room[0]), np.clip(now[1], room[1], high - room[2])])
    far = scene.camera[:3, 2] @ (np.array(spot) - scene.camera[:3, 3])
    return scene.camera[:3, :3] @ np.array([*((now - goal) / np.array(scene.k[:2]) * far), 0.0])
