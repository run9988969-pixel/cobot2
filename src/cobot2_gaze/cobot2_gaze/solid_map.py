"""3D 맵: 스캔 사진과 이동 중 사진의 깊이를 하나로 합친, 돌려 볼 수 있는 작업 공간의 모양과 색. 순수 Python, mm, base_link 기준.

보기 위한 것이다. 로봇이 어디로 가고 무엇을 피할지는 free_space.py의 20 mm 칸으로 정한다.
 1. 표면 둘레의 4 mm 칸마다 "표면까지의 거리"를 사진들로 평균 낸다 → 겹쳐 찍을수록 매끈해지고, 사진이 늘어도 커지지 않는다
 2. 거리가 0인 곳을 이어 면을 만든다
 3. 꼭짓점마다 그곳을 잘 찍은 사진의 색을 칠한다
본 적 없는 곳은 구멍으로 남는다. 사람을 찾아 지우지는 않는다. 남에게 보여 주기 전에 확인해야 한다.
    python3 -m cobot2_gaze.solid_map <스캔이나 빈 곳 촬영 폴더>       # mosaic/solid.npz를 쓴다. "progress N"을 출력한다
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .fine_picture import CALM, films, with_body
from .json_files import load_json, read_json
from .mosaic import gripper_mask
from .scan_files import load_frame, load_snaps
from .scan_plan import USER
from .scene_picture import keep

CELL, B = 4.0, 8                    # 칸의 크기(mm), 한 덩어리는 B x B x B칸
BAND = 5 * CELL                     # 표면에서 이만큼까지의 거리를 적는다
LOW, HIGH = np.array([-700.0, -340.0, -60.0]), np.array([1000.0, 1100.0, 1100.0])
NEAR, FAR = 280.0, 1800.0           # 깊이를 믿는 거리
MOST = 300                          # 이동 중 사진은 이보다 많이 쓰지 않는다
SPECK = 400                         # 면이 이보다 적은 조각은 잡음으로 보고 버린다
CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(CORNERS[a] - CORNERS[b]).sum() == 1]


class Volume:
    """표면 둘레의 덩어리에만 거리와 무게를 적는다."""

    def __init__(self, low=LOW, high=HIGH):
        self.low = np.asarray(low, float)
        self.n = np.ceil((np.asarray(high) - low) / (CELL * B)).astype(int)
        self.slot = np.full(self.n, -1, np.int32)
        self.inner = np.stack(np.meshgrid(*[np.arange(B)] * 3, indexing="ij"), -1).reshape(-1, 3)

    def cover(self, clouds):
        """점들이 있는 덩어리와 그 이웃을 연다."""
        m = np.zeros(self.n, np.uint8)
        for P in clouds:
            i = np.floor((P - self.low) / (CELL * B)).astype(int)
            m[tuple(i[((i >= 0) & (i < self.n)).all(1)].T)] = 1
        m = np.pad(m, 1)
        for axis in range(3):
            m = m | np.roll(m, 1, axis) | np.roll(m, -1, axis)
        self.blocks = np.argwhere(m[1:-1, 1:-1, 1:-1])
        self.slot[tuple(self.blocks.T)] = np.arange(len(self.blocks))
        self.dist, self.sure = np.zeros((len(self.blocks), B ** 3), np.float32), np.zeros((len(self.blocks), B ** 3), np.float32)

    def add(self, depth, K, T, weight):
        """depth: 믿지 못할 화소는 0"""
        R, t, (h, w) = T[:3, :3], T[:3, 3], depth.shape
        c = (self.low + (self.blocks + 0.5) * CELL * B - t) @ R
        z, far = c[:, 2], CELL * B
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v, r = c[:, 0] / z * K[0, 0] + K[0, 2], c[:, 1] / z * K[1, 1] + K[1, 2], far / z * K[0, 0]
        seen = np.flatnonzero((z > NEAR - far) & (z < FAR + far) & (u > -r) & (u < w + r) & (v > -r) & (v < h + r))
        for part in np.array_split(seen, max(1, len(seen) // 4000)):
            X = (self.low + (self.blocks[part][:, None] * B + self.inner + 0.5) * CELL - t).reshape(-1, 3) @ R
            z = np.maximum(X[:, 2], 1.0)
            u, v = (X[:, 0] / z * K[0, 0] + K[0, 2]).round().astype(int), (X[:, 1] / z * K[1, 1] + K[1, 2]).round().astype(int)
            ok = np.flatnonzero((u >= 0) & (u < w) & (v >= 0) & (v < h) & (X[:, 2] > NEAR))
            d = depth[v[ok], u[ok]]
            off = d - z[ok]
            good = (d > 0) & (off > -BAND)
            ok, off = ok[good], np.minimum(off[good], BAND)
            a, b = part[ok // B ** 3], ok % B ** 3
            g = weight * (500.0 / z[ok]) ** 2
            total = self.sure[a, b] + g
            self.dist[a, b] = (self.dist[a, b] * self.sure[a, b] + off * g) / total
            self.sure[a, b] = total

    def look(self, field, I, empty):
        """칸 번호 (n, 3)의 값"""
        ok = ((I >= 0) & (I < self.n * B)).all(1)
        out, J = np.full(len(I), empty, field.dtype), I[ok]
        s = self.slot[tuple((J // B).T)]
        q = J % B
        out[ok] = np.where(s >= 0, field[s, q[:, 0] * B * B + q[:, 1] * B + q[:, 2]], empty)
        return out

    def mesh(self):
        """(꼭짓점 (n, 3), 삼각형 (m, 3)). 거리의 부호가 바뀌는 칸마다 점 하나를 두고 이웃끼리 잇는다."""
        I = (self.blocks[:, None] * B + self.inner).reshape(-1, 3)
        near = (np.abs(self.dist) < BAND).ravel() & (self.sure > 0).ravel()
        I = I[near]
        value, known = [], np.ones(len(I), bool)
        for c in CORNERS:
            value.append(self.look(self.dist, I + c, 0.0))
            known &= self.look(self.sure, I + c, 0.0) > 0
        value = np.stack(value, 1)
        cut = known & (value.min(1) < 0) & (value.max(1) >= 0)
        I, value = I[cut], value[cut]
        total, count = np.zeros((len(I), 3)), np.zeros(len(I))
        for a, b in EDGES:
            m = (value[:, a] < 0) != (value[:, b] < 0)
            f = value[m, a] / (value[m, a] - value[m, b])
            total[m] += CORNERS[a] + f[:, None] * (CORNERS[b] - CORNERS[a])
            count[m] += 1
        points = self.low + (I + 0.5 + total / count[:, None]) * CELL
        number = np.full(self.dist.shape, -1, np.int32)
        q = I % B
        number[self.slot[tuple((I // B).T)], q[:, 0] * B * B + q[:, 1] * B + q[:, 2]] = np.arange(len(I))
        faces = []
        for axis in range(3):
            e = np.eye(3, dtype=int)
            m = (value[:, 0] < 0) != (value[:, [4, 2, 1][axis]] < 0)
            b, c = e[(axis + 1) % 3], e[(axis + 2) % 3]
            quad = np.stack([self.look(number, I[m] - k, -1) for k in (0 * b, b, b + c, c)], 1)
            quad = quad[(quad >= 0).all(1)]
            faces += [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]
        return points, np.concatenate(faces)


def clean_depth(s, mask):
    """믿을 수 있는 깊이만 남긴다: 그리퍼, 두 표면 사이의 가짜 깊이, 로봇 자신, 사람 자리는 0"""
    z = s.depth.astype(np.float32)
    z[mask | (z < NEAR) | (z > FAR) | (cv2.morphologyEx(z, cv2.MORPH_GRADIENT, np.ones((5, 5))) > 0.04 * z + 15)] = 0
    step = 4 if s.body is not None else 0
    if step:                                            # 팔은 두꺼우므로 성글게 보고 넓게 지운다
        P, v, u = cloud(z, s, step)
        own = np.zeros(len(P), bool)
        for c, r in zip(*s.body):
            own |= ((P - c) ** 2).sum(1) < (r + 30) ** 2
        m = np.zeros(z.shape, np.uint8)
        m[v[own], u[own]] = 1
        z[cv2.dilate(m, np.ones((2 * step + 3,) * 2, np.uint8)) > 0] = 0
    return z


def cloud(z, s, step):
    v, u = np.nonzero(z[::step, ::step])
    v, u = v * step, u * step
    d = z[v, u].astype(float)
    return np.stack([(u - s.K[0, 2]) / s.K[0, 0] * d, (v - s.K[1, 2]) / s.K[1, 1] * d, d], 1) @ s.T[:3, :3].T + s.T[:3, 3], v, u


def normals(points, faces):
    a, b, c = (points[faces[:, i]] for i in range(3))
    flat, out = np.cross(b - a, c - a), np.zeros_like(points)
    for i in range(3):
        for k in range(3):
            out[:, k] += np.bincount(faces[:, i], flat[:, k], len(points))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def paint(points, normal, views, tell):
    """꼭짓점의 색: 가까이서 똑바로 찍은 사진일수록 훨씬 크게 친다. (색, 칠해졌는지)"""
    total, weight = np.zeros((len(points), 3)), np.full(len(points), 1e-12)
    for n, get in enumerate(views):
        tell(60 + 38 * n / len(views))
        s, z, w = get()
        if s is None:
            continue
        q = (points - s.T[:3, 3]) @ s.T[:3, :3]
        d = np.maximum(q[:, 2], 1.0)
        u, v = q[:, 0] / d * s.K[0, 0] + s.K[0, 2], q[:, 1] / d * s.K[1, 1] + s.K[1, 2]
        i = np.flatnonzero((q[:, 2] > NEAR) & (u > 8) & (u < z.shape[1] - 9) & (v > 8) & (v < z.shape[0] - 9))
        i = i[np.abs(z[v[i].astype(int), u[i].astype(int)] - d[i]) < 0.01 * d[i] + 10]
        way = s.T[:3, 3] - points[i]
        far = np.linalg.norm(way, axis=1)
        g = w * (np.abs((way / far[:, None] * normal[i]).sum(1)).clip(0.05) * 500 / far) ** 4
        for k in range(0, len(i), 30000):               # remap은 한 줄에 32767개까지만 받는다
            j = i[k:k + 30000]
            col = cv2.remap(s.color, u[j].astype(np.float32)[None], v[j].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
            total[j] += col * g[k:k + 30000, None]
            weight[j] += g[k:k + 30000]
    return (total / weight[:, None]).clip(0, 255).astype(np.uint8), weight > 1e-11


def without_specks(points, faces):
    n = len(points)
    _, lab = connected_components(coo_matrix((np.ones(2 * len(faces), np.int8), (np.r_[faces[:, 0], faces[:, 0]], np.r_[faces[:, 1], faces[:, 2]])), (n, n)), directed=False)
    return faces[np.bincount(lab[faces[:, 0]], minlength=n)[lab[faces[:, 0]]] >= SPECK]


def make_solid(folder, tell=lambda percent: None):
    """folder/mosaic/solid.npz를 쓴다: points (mm), colours (RGB), faces. (꼭짓점 수, 면 수)"""
    folder = Path(folder)
    base = folder.parent / (read_json(folder / "base.json") or {}).get("scan", folder.name)
    wall_x = ((read_json(folder / "mosaic" / "mosaic.json") or {}).get("wall") or {}).get("x_mm", 927.0)
    photos = with_body([s for f in dict.fromkeys((base, folder)) for s in load_snaps(f) if not s.label.startswith(USER)])
    if len(photos) < 5:
        raise ValueError("사진이 너무 적어 3D 맵을 만들 수 없습니다")
    moving = [f for f in films(folder, base) if load_json(f)["turn_deg_s"] <= CALM]
    moving = moving[::-(-len(moving) // MOST)] if moving else []
    mask = gripper_mask(photos, NEAR)

    def still(s):
        return lambda: (s, clean_depth(s, mask), 3.0)

    def film(f):
        def get():
            s, speed = load_frame(f)
            with_body([s])
            return s, clean_depth(s, mask), 1 / (1 + (speed / 4) ** 2)
        return get
    views, clouds = [*map(still, photos), *map(film, moving)], []
    for n, get in enumerate(views):
        tell(20 * n / len(views))
        s, z, _ = get()
        P = cloud(z, s, 4)[0]
        clouds.append(P[keep(P, wall_x)])
    space = Volume()
    space.cover(clouds)
    for n, get in enumerate(views):
        tell(20 + 35 * n / len(views))
        s, z, w = get()
        space.add(z, s.K, s.T, w)
    points, faces = space.mesh()
    faces = without_specks(points, faces[keep(points, wall_x)[faces].all(1)])
    if not len(faces):
        raise ValueError("이어진 면을 만들지 못했습니다")
    tell(60)
    colour, seen = paint(points, normals(points, faces), views, tell)
    faces = faces[seen[faces].all(1)]
    used, faces = np.unique(faces, return_inverse=True)
    out = folder / "mosaic" / "solid.npz"
    out.parent.mkdir(exist_ok=True)
    fresh = out.with_name("solid_new.npz")
    np.savez_compressed(fresh, points=points[used].astype(np.float32), colours=colour[used][:, ::-1], faces=faces.reshape(-1, 3).astype(np.uint32), photos=len(photos), films=len(moving))
    fresh.replace(out)
    tell(100)
    return len(used), len(faces.reshape(-1, 3))


def main():
    try:
        n, m = make_solid(sys.argv[1], lambda percent: print(f"progress {int(percent)}", flush=True))
    except (ValueError, KeyError, OSError, cv2.error) as e:
        raise SystemExit(str(e)) from e
    print(f"3D 맵: 점 {n:,}개, 면 {m:,}개")


if __name__ == "__main__":
    main()
