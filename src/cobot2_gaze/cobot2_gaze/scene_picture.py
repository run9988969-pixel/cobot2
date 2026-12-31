"""앱의 배경 그림: 로봇이 찍은 사진으로 만든, 사람 뒤에서 본 작업 공간. 순수 Python, mm, base_link 기준.

보기 위한 그림이다. 어디로 가고 무엇을 피할지는 잰 깊이로 따로 정한다. 테이블, 벽, 옆의 박스 뚜껑은 평평하므로 진짜 사진을 눕혀 놓고
나머지는 색이 있는 점으로 채운다. 본 적 없는 곳은 흐리게 칠한다. 사람이 앉는 자리는 그리지 않지만(keep) 사람을 찾아 지우는 것은
아니므로, 다른 사람에게 보여 주기 전에 그림을 확인해야 한다. 스캔할 때 테이블에 있던 물건은 눕혀져 보인다.
    python3 -m cobot2_gaze.scene_picture <스캔 폴더>       # 예전 스캔의 그림 만들기
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

from .json_files import load_json, save_json
from .mosaic import gripper_mask
from .scan_files import load_snaps
from .scan_plan import USER

W, H = 1600, 900
EYE, LOOK, F, CY = np.array([150.0, -1750, 1800]), np.array([470.0, 90, 60]), 1930.0, 387.0      # 그림을 그리는 가상 카메라 (mm, 화소)
TABLE_Y, BACK_Y = 326.0, 1500.0           # 테이블의 먼 끝, 그 뒤에는 사람이 앉는다
EMPTY = 40                                # mosaic의 사진에서 본 적 없는 곳의 회색


def camera():
    z = (LOOK - EYE) / np.linalg.norm(LOOK - EYE)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return np.array([[F, 0, W / 2], [0, F, CY], [0, 0, 1]]) @ np.c_[R, -R @ EYE]


P = camera()


def project(M, X):
    q = np.c_[np.asarray(X, float), np.ones(len(X))] @ M.T
    return q[:, :2] / q[:, 2:], q[:, 2]


def keep(X, wall_x):
    """False: 벽 뒤, 책상 너머, 사용자 쪽. 사람이 있는 곳이다."""
    x, y, z = X.T
    return ~((x > wall_x + 50) & (z > -450)) & (y < BACK_Y) & (x < 2600) & ~((y < -330) & (z > -300)) & (y > -900)


def photo_cloud(p, mask, step=2):
    """(점, 색, 점 하나의 크기 mm)"""
    z = p.depth.astype(np.float32)
    ok = (z > 280) & (z < 2600) & ~mask & (cv2.morphologyEx(z, cv2.MORPH_GRADIENT, np.ones((5, 5))) < 0.04 * z + 15)
    v, u = np.mgrid[0:z.shape[0]:step, 0:z.shape[1]:step]
    m = ok[::step, ::step]
    u, v = u[m], v[m]
    d, K, T = z[v, u].astype(float), p.K, p.T
    pts = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], 1) @ T[:3, :3].T + T[:3, 3]
    if p.body is not None:                                    # 빈 곳 촬영에서는 팔도 찍힌다. 방의 일부가 아니다
        m = np.ones(len(pts), bool)
        for c, r in zip(*p.body):
            m &= ((pts - c) ** 2).sum(1) > (r + 30) ** 2
        pts, u, v, d = pts[m], u[m], v[m], d[m]
    return pts, p.color[v, u], d * step / K[0, 0]


def draw_points(pts, col, size):
    """가까운 점이 앞에 오게 그린다. (그림, 그려진 곳). 작은 얼룩은 뺀다."""
    uv, z = project(P, pts)
    m = (z > 150) & (uv[:, 0] > -9) & (uv[:, 0] < W + 9) & (uv[:, 1] > -9) & (uv[:, 1] < H + 9)
    uv, z, col, r = uv[m].astype(int), z[m], col[m], np.clip(size[m] * F / z[m] * 0.8, 1, 5).astype(int)
    im, near = np.zeros((H, W, 3), np.uint8), np.full(W * H, np.inf)
    for i in range(-5, 6):
        for j in range(-5, 6):
            k = np.flatnonzero(r >= max(abs(i), abs(j)))
            u, v = uv[k, 0] + i, uv[k, 1] + j
            a = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            k, at = k[a], (v * W + u)[a]
            t = np.full(W * H, np.inf)
            np.minimum.at(t, at, z[k])
            hit = (z[k] == t[at]) & (t[at] < near[at] - 4)
            im.reshape(-1, 3)[at[hit]] = col[k[hit]]
            near = np.where(t < near - 4, t, near)
    n, lab, st, _ = cv2.connectedComponentsWithStats(np.isfinite(near).reshape(H, W).astype(np.uint8))
    have = (st[lab, 4] > 300) & (lab > 0)
    gaps = (cv2.morphologyEx(have.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))) > 0) & ~have      # 점 사이의 틈
    im = cv2.inpaint(np.where(have[..., None], im, 0).astype(np.uint8), gaps.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    return im, have | gaps


def find_box(pts):
    """테이블 옆(+Y)의 평평한 윗면: (높이, 네 모서리: 먼 왼쪽, 먼 오른쪽, 가까운 오른쪽, 가까운 왼쪽) 또는 None"""
    m = (pts[:, 1] > TABLE_Y + 20) & (pts[:, 1] < 1000) & (pts[:, 2] > 30) & (pts[:, 2] < 450) & (pts[:, 0] > 150) & (pts[:, 0] < 910)
    q = pts[m]
    if len(q) < 3000:
        return None
    cell = np.unique(np.round(q / [10, 10, 5]).astype(int), axis=0)        # 여러 번 본 곳도 한 번만 센다
    h, n = np.unique(cell[:, 2], return_counts=True)
    level = np.array([n[(h >= k - 1) & (h <= k + 1)].sum() for k in h])
    top = h[int(np.argmax(level))] * 5.0
    on = np.unique(np.round(q[abs(q[:, 2] - top) < 13][:, :2] / 10).astype(int), axis=0)
    g = np.zeros(on.max(0) + 3, np.uint8)
    g[tuple(on.T)] = 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((7, 7))))
    on = on[lab[tuple(on.T)] == 1 + int(np.argmax(st[1:, 4]))]
    x, y = on.T
    if np.ptp(x) < 20 or np.ptp(y) < 15:                                 # 20 x 15 cm보다 작으면 박스가 아니다
        return None
    cols = [(c, y[x == c].min(), y[x == c].max()) for c in np.unique(x)]
    rows = [(x[y == r].min(), x[y == r].max()) for r in np.unique(y)]
    c = np.array([a for a in cols if a[2] - a[1] > 0.6 * np.ptp(y)] or cols, float)
    near, far = np.median([a[1] for a in cols]), np.median(c[:, 2])
    wide = np.array([a for a in rows if a[1] - a[0] > 0.7 * np.ptp(x)] or rows, float)
    left, right = np.median(wide[:, 0]), np.median(wide[:, 1])
    if min(right - left, far - near) < 15:
        return None
    x0, x1, y0, y1 = left * 10 - 6, right * 10 + 6, near * 10 - 6, far * 10 + 6
    return top, np.array([[x0, y1], [x1, y1], [x1, y0], [x0, y0]])


class Canvas:
    def __init__(self):
        self.im, self.have = np.zeros((H, W, 3), np.float32), np.zeros((H, W), bool)

    def under(self, im, where):
        """아직 빈 곳에만"""
        m = where & ~self.have
        self.im[m], self.have = im[m], self.have | where

    def over(self, im, mask):
        a = cv2.GaussianBlur((mask > 200).astype(np.float32), (0, 0), 0.8)[..., None]
        self.im = self.im * (1 - a) + im.astype(np.float32) * a
        self.have |= mask > 127

    def flat(self, src, mask, corners_src, corners):
        """사진을 공간 속 평평한 네모에 눕힌다."""
        M = cv2.getPerspectiveTransform(np.float32(corners_src), np.float32(project(P, corners)[0]))
        self.over(cv2.warpPerspective(src, M, (W, H), flags=cv2.INTER_AREA), cv2.warpPerspective(mask, M, (W, H)))

    def finish(self):
        """본 적 없는 곳에 둘레의 색을 흐리게 번지게 한다."""
        num, den = self.im * self.have[..., None], self.have.astype(np.float32)
        fill, w = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
        for s in (12, 30, 70, 160, 320):
            a, b = cv2.GaussianBlur(num, (0, 0), s), cv2.GaussianBlur(den, (0, 0), s)
            t = np.clip(b * 6, 0, 1) * (1 - w)
            fill += t[..., None] * a / np.maximum(b, 1e-4)[..., None]
            w += t
        fill = cv2.GaussianBlur(fill / np.maximum(w, 0.05)[..., None], (0, 0), 16) * 0.35 + np.array([48, 38, 32]) * 0.6
        e = cv2.GaussianBlur(cv2.erode(self.have.astype(np.uint8), np.ones((3, 3))).astype(np.float32), (0, 0), 1.4)[..., None]
        return np.clip(self.im * e + fill * (1 - e), 0, 255).astype(np.uint8)


def patched(im):
    """합친 사진의 구멍을 둘레의 색으로 메운다."""
    hole = (np.abs(im.astype(int) - EMPTY).max(2) <= 2).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hole)
    hole = np.isin(lab, [k for k in range(1, n) if st[k, 4] > 60]).astype(np.uint8)
    return cv2.inpaint(im, cv2.dilate(hole, np.ones((9, 9))), 9, cv2.INPAINT_TELEA)


def make_scene(session, snaps, info, *, out=None, under=None, points=None) -> dict:
    """session/mosaic/(또는 out)에 scene.png와 scene.json(화소 = P @ [x, y, z, 1])을 쓴다. info: make_mosaic의 결과, snaps: 새 사진이 뒤에 온다.

    under: 맨 먼저 깔 (그림, 그려진 곳), points: 그래도 빈 곳에 그릴 (점, 색, 크기) (fine_picture)"""
    pictures = Path(session) / "mosaic"
    out = Path(out or pictures)
    out.mkdir(parents=True, exist_ok=True)
    snaps = [p for p in snaps if not p.label.startswith(USER)]
    if not snaps or "table" not in info:
        raise ValueError("배경 그림에 쓸 사진이 없습니다")
    wall = info.get("wall") or {}
    wall_x = wall.get("x_mm", 927.0)
    canvas = Canvas()
    if under is not None:
        canvas.under(*under)
    mask = gripper_mask(snaps, 280.0) if len(snaps) >= 5 else np.zeros(snaps[0].depth.shape, bool)
    clouds = [photo_cloud(p, mask) for p in snaps]
    fresh = [p.body is not None for p in snaps]
    for new in (True, False):                                 # 새 사진이 먼저, 예전 사진은 빈 곳만 채운다
        some = [c for c, n in zip(clouds, fresh) if n == new]
        if some:
            pts, col, size = (np.concatenate([c[i] for c in some]) for i in range(3))
            m = keep(pts, wall_x)
            canvas.under(*draw_points(pts[m], col[m], size[m]))
    if points is not None:
        canvas.under(*draw_points(*points))
    box_photos = list(zip(snaps, clouds))

    # 박스: 가장 많이 담은 사진을 뚜껑과 앞면에 놓는다
    found = None
    views = [(sum((c[:, 1] > TABLE_Y + 20) & (c[:, 1] < 1000) & (c[:, 2] > 30) & (c[:, 0] > 150) & (c[:, 0] < 910)), k) for k, (_, (c, _, _)) in enumerate(box_photos)]
    if views and max(views)[0] > 3000:
        p, c = box_photos[max(views)[1]]
        found = find_box(c[0])
    if found:
        top, xy = found
        M, ok = p.K @ np.linalg.inv(p.T)[:3], (~mask).astype(np.uint8) * 255

        def lay(corners, inset):
            uv = project(M, corners)[0]
            area = np.zeros(ok.shape, np.uint8)
            cv2.fillConvexPoly(area, np.int32(np.round(uv)), 255)
            canvas.flat(p.color, cv2.erode(area, np.ones((2 * inset + 1,) * 2)) & ok, uv, corners)

        x0, x1, y0 = xy[0, 0] + 14, xy[1, 0] - 14, xy[2, 1] + 12
        lay(np.array([[x0, y0, top], [x1, y0, top], [x1, y0, -200], [x0, y0, -200]]), 1)
        lay(np.c_[xy, np.full(4, top)], 1)
        cc, col, size = photo_cloud(p, mask, 1)                           # 먼 끝 뒤에 서 있는 것
        m = keep(cc, wall_x) & (cc[:, 2] > top + 40) & (cc[:, 1] < xy[0, 1] + 60) & (cc[:, 0] > xy[0, 0]) & (cc[:, 0] < xy[1, 0]) & (cc[:, 1] > xy[2, 1])
        if m.any():
            im, where = draw_points(cc[m], col[m], size[m])
            lid = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(lid, np.int32(np.round(project(P, np.c_[xy, np.full(4, top)])[0])), 1)
            canvas.over(im, (where & (lid == 0)).astype(np.uint8) * 255)

    # 테이블, 그다음 벽
    t = info["table"]
    (x0, x1), (y0, y1) = t["x_mm"], t["y_mm"]
    pic, z = cv2.imread(str(pictures / "table_raw.png")), info.get("table_z_mm", 0.0)
    pic = patched(pic[int(max(0, y1 - TABLE_Y) * pic.shape[0] / (y1 - y0)):])
    h, w = pic.shape[:2]
    y1 = min(y1, TABLE_Y)
    canvas.flat(pic, np.full((h, w), 255, np.uint8), [[0, 0], [w, 0], [w, h], [0, h]], [[x0, y1, z], [x1, y1, z], [x1, y0, z], [x0, y0, z]])
    f = pictures / "wall_raw.png"
    if wall and f.is_file():
        pic = cv2.imread(str(f))
        (y0, y1), (z0, z1) = wall["y_mm"], wall["z_mm"]                   # 사진의 왼쪽이 +Y
        s = (y1 - y0) / pic.shape[1]
        full = (np.abs(pic.astype(int) - EMPTY).max(2) > 2)
        c = np.flatnonzero(full[: int(full.shape[0] * 0.8)].mean(0) > 0.6)
        r = np.flatnonzero(full[:, c].mean(1) > 0.6) if len(c) else c
        if len(c) > 100 and len(r) > 100:
            c0, c1, r0, r1 = c[0] + 4, c[-1] - 4, r[0] + 4, r[-1]
            pic = patched(pic[r0:r1, c0:c1])
            h, w = pic.shape[:2]
            ya, yb, za, zb = y1 - c0 * s, y1 - c1 * s, z1 - r0 * s, z1 - r1 * s
            canvas.flat(pic, np.full((h, w), 255, np.uint8), [[0, 0], [w, 0], [w, h], [0, h]],
                        [[wall_x, ya, za], [wall_x, yb, za], [wall_x, yb, zb], [wall_x, ya, zb]])
    cv2.imwrite(str(out / "scene.png"), canvas.finish())
    info = dict(size=[W, H], P=P.tolist(), covered=float(canvas.have.mean()), photos=len(snaps),
                box=dict(top_mm=found[0], corners_mm=found[1].tolist(), photo=p.name) if found else None)
    save_json(out / "scene.json", info, indent=1)
    return info


def main():
    folder = Path(sys.argv[1])
    d = make_scene(folder, load_snaps(folder), load_json(folder / "mosaic" / "mosaic.json"))
    print(f"{folder / 'mosaic' / 'scene.png'}: 화면의 {d['covered']:.0%}를 로봇이 봤습니다")


if __name__ == "__main__":
    main()
