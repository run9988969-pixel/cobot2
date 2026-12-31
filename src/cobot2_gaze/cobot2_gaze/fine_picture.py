"""정밀 맵: 스캔 사진과 이동 중에 찍은 사진으로 작업 공간 전체를 더 넓고 선명하게 그린 앱의 배경 그림. 순수 Python, mm, base_link 기준.

보기 위한 그림이다. 로봇이 어디로 가고 무엇을 피할지는 이 그림으로 정하지 않는다. 로봇도 움직이지 않는다.
 1. 이동 중 사진의 깊이를 모두 겹친다 → 주변의 모양 (5 mm 칸, 세 번 넘게 잰 곳만)
 2. 화면의 화소마다 그곳을 가장 잘 찍은 사진을 고른다 → 색
 3. 맞는 사진이 없는 곳은 색이 있는 점으로 채운다
사람 자리는 그리지 않지만(scene_picture.keep) 사람을 찾아 지우지는 않는다. 다른 사람에게 보여 주기 전에 그림을 확인해야 한다.
    python3 -m cobot2_gaze.fine_picture <스캔이나 빈 곳 촬영 폴더>       # mosaic/fine/에 쓴다. "progress N"을 출력한다
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

from . import arm_model as arm
from .free_space import Body
from .json_files import load_json, read_json
from .mosaic import gripper_mask
from .scan_files import load_frame, load_snaps, moving_frames
from .scan_plan import USER
from .scene_picture import EYE, H, keep, make_scene, P, photo_cloud, project, W

CELL, LEAST = 5.0, 3            # 칸의 크기(mm), 이만큼 잰 칸만 쓴다. 멈춰서 찍은 사진은 한 장으로 충분하다
CALM = 12.0                     # 도/초. 이보다 빨리 돌 때의 사진은 흐려서 색으로 쓰지 않는다
MOST = 300                      # 이동 중 사진을 이보다 많이 쓰지 않는다. 고르게 골라 쓴다
COLOURS = 60                    # 색으로 쓸 이동 중 사진의 수
FEWEST = 20                     # 이동 중 사진이 이보다 적으면 만들지 않는다


def source(folder):
    """정밀 맵의 바탕이 되는 스캔 폴더. 이동 중 사진이 없으면 None"""
    folder = Path(folder)
    base = folder.parent / (read_json(folder / "base.json") or {}).get("scan", folder.name)
    ready = (folder / "mosaic" / "mosaic.json").is_file() and len(films(folder, base)) >= FEWEST
    return base if ready else None


def films(folder, base):
    """이동 중 사진들. 스캔에서 이어 찍었으면 둘 다"""
    return moving_frames(base) + (moving_frames(folder) if folder != base else [])


def with_body(snaps):
    """빈 곳 촬영에서는 팔도 찍힌다. 팔이 있던 자리를 적어 둔다."""
    for s in snaps:
        if s.joints is not None:
            s.body = Body(np.linalg.inv(arm.tool0(s.joints)) @ s.T).own(s.joints)
    return snaps


def stacked(photos, frames, mask, wall_x, tell):
    """모든 사진을 겹친 (점, 색). 메모리를 적게 쓰려고 묶음으로 나눈다."""
    keys, sums, n = np.zeros(0, np.int64), np.zeros((0, 8)), 25              # 합: 무게, 무게*xyz, 무게*bgr, 잰 횟수
    items = [(p, 0.0, LEAST) for p in photos] + [(f, None, 1) for f in frames]
    for k in range(0, len(items), n):
        part = []
        for p, speed, times in items[k:k + n]:
            if speed is None:
                p, speed = load_frame(p)
                with_body([p])
            pts, col, size = photo_cloud(p, mask)
            m = keep(pts, wall_x) & (np.abs(pts) < 9000).all(1)
            w = 1 / (1 + (speed / 4) ** 2) / (size[m] * p.K[0, 0] / 2) ** 2  # 천천히 가까이서 찍은 것이 중요하다
            part.append((pts[m], col[m], w, np.full(m.sum(), times)))
        pts, col, w, times = (np.concatenate([x[i] for x in part]) for i in range(4))
        q = np.round(pts / CELL).astype(np.int64) + 4000
        new, at = np.unique(q[:, 0] * 10 ** 8 + q[:, 1] * 10 ** 4 + q[:, 2], return_inverse=True)
        s = np.stack([np.bincount(at, x, len(new)) for x in (w, *(w * pts.T), *(w * col.T), times)], 1)
        both, at = np.unique(np.r_[keys, new], return_inverse=True)
        total = np.zeros((len(both), 8))
        np.add.at(total, at, np.r_[sums, s])
        keys, sums = both, total
        tell(10 + 50 * min(1, (k + n) / len(items)))
    s = sums[sums[:, 7] >= LEAST]
    return s[:, 1:4] / s[:, :1], np.clip(s[:, 4:7] / s[:, :1], 0, 255).astype(np.uint8)


def surface(points, wall_x):
    """그림을 그리는 카메라에서 본 모양: 모양이 있는 화소의 (행, 열, 공간 속 위치, 짐작한 곳인지)"""
    uv, z = project(P, points)
    ok = (z > 150) & (np.abs(uv) < 9000).all(1)
    (x, y), z = uv[ok].round().astype(int).T, z[ok]
    D = np.full(H * W, np.inf)
    for i in range(-3, 4):
        for j in range(-3, 4):
            g = (x + i >= 0) & (x + i < W) & (y + j >= 0) & (y + j < H)
            np.minimum.at(D, (y[g] + j) * W + x[g] + i, z[g])
    D = D.reshape(H, W)
    have = np.isfinite(D)
    n, lab, st, _ = cv2.connectedComponentsWithStats(have.astype(np.uint8))
    have &= np.isin(lab, [k for k in range(1, n) if st[k, 4] > 400])
    near = cv2.morphologyEx(have.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((~near).astype(np.uint8))            # 안쪽의 작은 구멍은 메운다
    near |= np.isin(lab, [k for k in range(1, n) if st[k, 4] < 9000 and st[k, 0] > 0 and st[k, 1] > 0 and st[k, 0] + st[k, 2] < W and st[k, 1] + st[k, 3] < H])
    D = np.where(have, D, 0).astype(np.float32)
    D = np.where(have, cv2.medianBlur(D, 5), 0)
    num, den, fill, done = D, have.astype(np.float32), np.zeros_like(D), np.zeros_like(D)
    for s in (2, 5, 12, 25, 60):
        a, b = cv2.GaussianBlur(num, (0, 0), s), cv2.GaussianBlur(den, (0, 0), s)
        t = np.where(done > 0, 0, (b > 0.03).astype(np.float32))
        fill += t * a / np.maximum(b, 1e-4)
        done += t
    S = np.where(have, D, fill)
    ok = near & (S > 0)
    S = np.where(ok, cv2.bilateralFilter(S.astype(np.float32), 7, 25, 3), 0)
    v, u = np.nonzero(ok)
    z = S[v, u]
    p = (np.linalg.inv(P[:, :3]) @ (np.stack([u * z, v * z, z]) - P[:, 3:4])).T
    k = keep(p, wall_x)
    return v[k], u[k], p[k], (ok & ~have)[v[k], u[k]]


def coloured(photos, frames, mask, v, u, p, guess, tell):
    """화소마다 그곳을 가장 잘 찍은 사진(가깝고, 비슷한 쪽에서, 천천히)의 색. (그림, 그려진 곳)"""
    look = EYE - p
    look /= np.linalg.norm(look, axis=1)[:, None]
    best, out, src = np.full((H, W), 1e9, np.float32), np.zeros((H, W, 3), np.uint8), np.zeros((H, W), bool)
    views = [(s, 0.0) for s in photos] + [(f, None) for f in frames]
    for n, (s, speed) in enumerate(views):
        tell(62 + 30 * n / len(views))
        still = speed is not None
        if not still:
            s, speed = load_frame(s)
            with_body([s])
            if speed > CALM:
                continue
        K, (h, w) = s.K, s.depth.shape
        q = (p - s.T[:3, 3]) @ s.T[:3, :3]
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2], q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]
        g = (q[:, 2] > 250) & (a > 12) & (a < w - 12) & (b > 12) & (b < h - 12)
        g[g] &= ~mask[b[g].astype(int), a[g].astype(int)]
        i = np.flatnonzero(g)
        if len(i) < 500:
            continue
        # 그 사진이 잰 깊이: 앞에 무언가 있으면 가려진 곳이고, 훨씬 뒤까지 보이면 모양이 틀린 곳이다
        far = s.depth[b[i].astype(int), a[i].astype(int)].astype(float)
        hidden, wrong = q[i, 2] - far > 0.03 * q[i, 2] + 20, (far - q[i, 2] > 0.06 * q[i, 2] + 60) & ~guess[i]
        i = i[~((far > 0) & (hidden | wrong))]
        if len(i) < 500:
            continue
        way = s.T[:3, 3] - p[i]
        dist = np.linalg.norm(way, axis=1)
        side = np.degrees(np.arccos(np.clip((way / dist[:, None] * look[i]).sum(1), -1, 1)))
        score = np.full((H, W), 9.0, np.float32)
        score[v[i], u[i]] = dist / 800 + side / 35 + speed / 10 + (0 if still else 0.25)
        score = cv2.blur(score, (25, 25))                        # 한 사진에서 넓게 가져오도록
        here = np.zeros((H, W), bool)
        here[v[i], u[i]] = True
        up = here & (score < best)
        if up.sum() < 300:
            continue
        mx, my = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        mx[v[i], u[i]], my[v[i], u[i]] = a[i], b[i]
        im = cv2.remap(s.color, mx, my, cv2.INTER_LINEAR)
        both = here & src
        gain = np.clip(np.median(out[both].mean(1)) / max(np.median(im[both].mean(1)), 8), 0.8, 1.25) if both.sum() > 2000 else 1.0
        out[up], best[up] = np.clip(im[up] * gain, 0, 255), score[up]
        src |= up
    return out, src


def make_fine(folder, tell=lambda percent: None) -> dict:
    """folder/mosaic/fine/에 scene.png와 scene.json을 쓴다."""
    folder = Path(folder)
    base = source(folder)
    if base is None:
        raise ValueError("이 스캔에는 이동 중에 찍은 사진이 없습니다. '로봇이 찍으며 맵 넓히기'를 먼저 하세요")
    tell(2)
    info = load_json(folder / "mosaic" / "mosaic.json")
    wall_x = (info.get("wall") or {}).get("x_mm", 927.0)
    old = with_body([s for s in load_snaps(base) if not s.label.startswith(USER)])
    if len(old) < 5:
        raise ValueError("이 스캔에는 사진이 너무 적습니다")
    photos = old + (with_body(load_snaps(folder)) if folder != base else [])
    frames, mask = films(folder, base), gripper_mask(old, 280.0)
    frames = frames[::-(-len(frames) // MOST)]
    tell(10)
    pts, col = stacked(photos, frames, mask, wall_x, tell)
    pic = coloured(photos, frames[::max(1, len(frames) // COLOURS)], mask, *surface(pts, wall_x), tell)
    tell(93)
    done = make_scene(folder, photos, info, out=folder / "mosaic" / "fine", under=pic, points=(pts, col, np.full(len(pts), 6.0)))
    tell(100)
    return done


def main():
    try:
        d = make_fine(sys.argv[1], lambda percent: print(f"progress {int(percent)}", flush=True))
    except (ValueError, KeyError, OSError, cv2.error) as e:
        raise SystemExit(str(e)) from e
    print(f"화면의 {d['covered']:.0%}를 로봇이 봤습니다")


if __name__ == "__main__":
    main()
