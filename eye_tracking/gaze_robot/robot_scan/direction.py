"""벽, 서랍, 바닥 중 어느 쪽을 봤는지 고르기 (moves.py가 사용. ~/gaze_test/direction.py에서 복사)

카메라로 본 실제 표면(점들) 중 시선이 가장 가까이 지나가는 쪽을 고른다. 표면을 아직 모르면 기준점과 비교한다.
본 표면은 surfaces.npz에 계속 모은다. 사진 한 장에는 책상이나 벽의 일부만 보이기 때문이다.
"""
from pathlib import Path

import numpy as np


def between(a, b):
    a, b = np.asarray(a) / np.linalg.norm(a), np.asarray(b) / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


CLOSEST = 20            # 표면마다 시선에 가장 가까운 점을 이만큼 골라 평균 (튀는 점 하나에 속지 않게)
ALIKE = 1.0             # 각도 차이가 이 안이면 비슷한 것으로 보고, 그중에서 기준점이 가까운 쪽을 고름 (도)

SAVED = Path(__file__).resolve().parent / "surfaces.npz"
GRID = 10.0             # 점을 이 간격으로 솎아서 모으기 (mm)
GONE = 40.0             # 모아 둔 점보다 이만큼 더 뒤까지 보이면, 그 자리의 물건은 치워진 것 (mm)


def load():
    if not SAVED.exists():
        return {}
    with np.load(SAVED) as saved:
        return {name: saved[name] for name in saved.files}


def save(surfaces):
    np.savez_compressed(SAVED, **surfaces)


def still_there(cloud, camera, depth, k):
    """모아 둔 점들 중 새로 찍은 깊이와 어긋나지 않는 것 (화면 밖이거나 가려진 점은 그대로 둠)"""
    x, y, z = camera[:3, :3].T @ (cloud - camera[:3, 3]).T
    front = np.maximum(z, 1.0)
    u, v = np.round(x / front * k[0] + k[2]).astype(int), np.round(y / front * k[1] + k[3]).astype(int)
    inside = (z > 0) & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    seen = np.zeros(len(cloud))
    seen[inside] = depth[v[inside], u[inside]]
    return seen <= z + GONE             # 깊이를 못 잰 곳은 0이라 그대로 남음


def add(surfaces, name, scene):
    """이번 화면에서 본 표면을 name 쪽에 더하고, 치워진 자리의 점은 모든 방향에서 지우기"""
    for other, cloud in surfaces.items():
        surfaces[other] = cloud[still_there(cloud, scene.camera, scene.depth, scene.k)]
    cloud = np.vstack([surfaces.get(name, np.zeros((0, 3))), scene.solid])
    first = np.unique(np.floor(cloud / GRID).astype(int), axis=0, return_index=True)[1]
    surfaces[name] = cloud[first].astype(np.float32)


def to_surface(cloud, eye, way):
    """시선이 표면에서 몇 도 떨어져 지나가는지. 표면에 닿으면 0에 가까움"""
    lines = np.asarray(cloud) - eye
    along = lines @ way / np.linalg.norm(lines, axis=1)
    best = np.partition(along, -CLOSEST)[-CLOSEST:]
    return float(np.degrees(np.arccos(np.clip(best, -1, 1))).mean())


def choose(eye, way, centers, clouds):
    """centers: {방향 이름: 기준점},  clouds: {방향 이름: 표면의 점들}
    돌려주는 값: 고른 방향, 방향마다의 각도, 표면으로 골랐는지, 기준점으로만 골랐을 때의 방향"""
    apart = {name: between(center - eye, way) for name, center in centers.items()}
    by_center = min(apart, key=apart.get)
    if any(len(clouds.get(name, ())) < CLOSEST for name in centers):
        return by_center, apart, False, by_center
    gaps = {name: to_surface(clouds[name], eye, way) for name in centers}
    alike = [name for name in gaps if gaps[name] <= min(gaps.values()) + ALIKE]
    return min(alike, key=apart.get), gaps, True, by_center
