"""스캔 사진을 이어 붙여 위에서 본 테이블 사진과 앞에서 본 벽 사진을 만든다. 순수 Python, mm, base_link 기준.

사진의 모든 화소를 깊이와 카메라 위치로 3D 자리에 옮긴 뒤 평평한 격자에 놓는다.
테이블: 오른쪽 = +X, 위 = +Y. 벽: 로봇에서 본 모습(오른쪽 = -Y, 위 = +Z).
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import cv2
import numpy as np

from .scan_files import turns

NEAR, FAR = 280.0, 1500.0       # 이보다 가까운 것은 그리퍼
GROW = 25                       # 그리퍼 둘레로 더 뺄 화소
TABLE_HEIGHT, WALL_DEPTH = 300.0, 60.0          # 테이블 위로, 벽에서 이만큼까지 담는다
TABLE_ANGLE, WALL_ANGLE = 75.0, 60.0            # 이보다 비스듬히 본 사진은 쓰지 않는다
FILL = 15.0                     # 이보다 좁은 틈은 둘레로 메운다


def gripper_mask(snaps, near=NEAR, grow=GROW):
    """Image area of the gripper fingers: no depth or closer than near in 60% of the photos (the fingers
    move with the camera, so they sit at the same pixels), grown by `grow` px to catch the mixed depth at
    their edges (flying pixels that would land on the table as streaks)."""
    # too close for the camera often reads as 0 (no depth), and the colour camera sees the finger where the
    # depth camera (15 mm beside it) sees the table behind it, so count "no depth" as finger too
    finger = np.mean([p.depth < near for p in snaps], axis=0) >= 0.6
    return cv2.dilate(finger.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0


def points(p, mask):
    """(3D 자리, 색, 카메라에서 본 방향)"""
    v, u = np.nonzero((p.depth > NEAR) & (p.depth < FAR) & ~mask)
    z = p.depth[v, u].astype(np.float64)
    W = np.column_stack([(u - p.K[0, 2]) * z / p.K[0, 0], (v - p.K[1, 2]) * z / p.K[1, 1], z]) @ p.T[:3, :3].T + p.T[:3, 3]
    rays = W - p.T[:3, 3]
    return W, p.color[v, u], rays / np.linalg.norm(rays, axis=1, keepdims=True)


def even(co, agree, sc, pick, H, W, soft=30.0, border=90.0):
    """One even picture out of photos that differ in brightness and tint. First every photo gets one gain per colour so that the
    places seen by several photos match. What is left (light falling off, shadows) is slow over the picture: that slow part is the
    average of all photos, each fading out towards its border; the detail comes from the best photo alone, so it stays sharp."""
    n = len(co)
    logs = np.log(co[:, ::7].astype(np.float32) + 4)
    use = agree[:, ::7] & (co[:, ::7].min(2) > 60) & (co[:, ::7].max(2) < 252)        # no black cables, nothing overexposed
    A, b = [np.eye(n) * 0.05], [np.zeros((n, 3))]
    for i in range(n):
        for j in range(i + 1, n):
            both = use[i] & use[j]
            if both.sum() > 300:
                row, w = np.zeros(n), np.sqrt(both.sum() / 1000.0)
                row[i], row[j] = w, -w
                A.append(row[None])
                b.append(-w * np.median(logs[i][both] - logs[j][both], axis=0)[None])
    gain = np.exp(np.clip(np.linalg.lstsq(np.vstack(A), np.vstack(b), rcond=None)[0], -0.7, 0.7))
    total, weight, detail = np.zeros((H, W, 3), np.float32), np.full((H, W, 1), 1e-6, np.float32), np.zeros((H * W, 3), np.float32)

    def blur(x):
        return cv2.GaussianBlur(x, (0, 0), soft)
    for i in range(n):
        on = agree[i].reshape(H, W)
        if not on.any():
            continue
        c = co[i].reshape(H, W, 3).astype(np.float32) * gain[i].astype(np.float32)
        slow = blur(c * on[..., None]) / np.maximum(blur(on.astype(np.float32)), 1e-3)[..., None]
        whole = cv2.morphologyEx(np.pad(on, 1).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))       # pinholes are no border
        fade = np.clip(cv2.distanceTransform(whole, cv2.DIST_L2, 5)[1:-1, 1:-1] / border, 0, 1) ** 2
        w = (blur(fade * on) * (on | (whole[1:-1, 1:-1] > 0)))[..., None] + 1e-5 * on[..., None]
        total += w * slow
        weight += w
        mine = pick == i
        detail[mine] = (c - slow).reshape(-1, 3)[mine]
    return np.clip(total / weight + detail.reshape(H, W, 3), 0, 255).astype(np.uint8).reshape(-1, 3)


def consensus(parts, shape, tol=10.0, px=1.0, fill_mm=15.0):
    """parts: one (keys_h, keys_v, primary, score, colours) per photo.
    Each photo gives its own surface per pixel (largest `primary`, i.e. what that photo sees on top).
    Across photos the agreed surface is the median (with 1-2 photos: the smallest, because a cable or
    finger in front of the camera only ever adds a surface above / in front). The colour comes from the
    best-scored photo whose surface agrees within `tol` mm. Things seen by only a few photos (a hanging
    cable) are dropped; things really there (objects) are seen at the same place by many photos."""
    H, W = shape
    n = len(parts)
    hm = np.full((n, H * W), np.nan, np.float32)
    sc = np.full((n, H * W), -np.inf, np.float32)
    co = np.zeros((n, H * W, 3), np.uint8)
    for i, (kh, kv, pr, s_, c_) in enumerate(parts):
        ok = (kh >= 0) & (kh < W) & (kv >= 0) & (kv < H)
        flat = (kv * W + kh)[ok]
        order = np.argsort(pr[ok])                       # highest written last = this photo's surface
        f = flat[order]
        hm[i, f] = pr[ok][order]
        sc[i, f] = s_[ok][order]
        co[i, f] = c_[ok][order]
    cnt = np.sum(~np.isnan(hm), axis=0)
    seen = cnt > 0
    ref = np.full(H * W, np.nan, np.float32)
    many = cnt >= 3
    with np.errstate(all="ignore"):
        # 'lower' median: an actual surface value, never the average of two different surfaces
        ref[many] = np.nanquantile(hm[:, many], 0.5, axis=0, method="lower")
        few = seen & ~many
        ref[few] = np.nanmin(hm[:, few], axis=0)
    dist = np.where(np.isnan(hm), np.inf, np.abs(hm - ref))
    agree = dist < tol
    pick = np.where(agree.any(axis=0), np.argmax(np.where(agree, sc, -np.inf), axis=0), np.argmin(dist, axis=0))
    img = even(co, agree, sc, pick, H, W)
    img[~seen] = 0
    img, seen = img.reshape(H, W, 3), seen.reshape(H, W)
    # fill thin gaps (pinholes between photo pixels, and the strips hidden under the gripper fingers in every
    # photo) from their surroundings; wide unseen areas stay dark
    hole = (~seen).astype(np.uint8)
    k = max(3, int(round(fill_mm / px)) | 1)
    small = hole & (cv2.morphologyEx(hole, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)) == 0)
    if small.any():
        img = cv2.inpaint(img, small.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return img, seen | small.astype(bool), cnt.reshape(H, W), small, ref.reshape(H, W)


def add_grid(img, h0, h1, v0, v1, px, h_flip, h_name, v_name, title, grid=100.0):
    H, W = img.shape[:2]
    L, B, T = 60, 34, 30
    canvas = np.full((H + B + T, W + L + 16, 3), 255, np.uint8)
    canvas[T:T + H, L:L + W] = img
    font = cv2.FONT_HERSHEY_SIMPLEX
    for g in np.arange(np.ceil(h0 / grid) * grid, h1 + 1e-6, grid):
        x = L + int(((h1 - g) if h_flip else (g - h0)) / px)
        cv2.line(canvas, (x, T + H), (x, T + H + 6), (0, 0, 0), 1)
        cv2.line(canvas, (x, T), (x, T + H), (255, 255, 255), 1) if abs(g) % 500 < 1e-6 else None
        cv2.putText(canvas, f"{g:.0f}", (x - 14, T + H + 22), font, 0.42, (0, 0, 0), 1)
    for g in np.arange(np.ceil(v0 / grid) * grid, v1 + 1e-6, grid):
        y = T + int((v1 - g) / px)
        cv2.line(canvas, (L - 6, y), (L, y), (0, 0, 0), 1)
        cv2.line(canvas, (L, y), (L + W, y), (255, 255, 255), 1) if abs(g) % 500 < 1e-6 else None
        cv2.putText(canvas, f"{g:.0f}", (4, y + 4), font, 0.42, (0, 0, 0), 1)
    right = ("-" if h_flip else "+") + h_name
    cv2.putText(canvas, f"{title}: right = {right}, up = +{v_name} (mm, robot base frame)", (L, 20), font, 0.5, (0, 0, 0), 1)
    return canvas


def common(values, low, high):
    """가장 많이 나온 값 (2 mm 간격)"""
    n, edges = np.histogram(values, bins=np.arange(low, high, 2.0))
    return float(edges[np.argmax(n)] + 1.0)


def table_picture(data, z, box, table, px):
    """(사진, 본 곳, 높이, 테이블에서 본 비율)"""
    x0, x1, y0, y1 = box
    shape = (int((y1 - y0) / px) + 1, int((x1 - x0) / px) + 1)
    parts = []
    for W, c, r in data:
        flattest = np.full(len(W), TABLE_ANGLE)
        flattest[W[:, 1] > table[3] + 20] = 85.0             # 테이블 옆의 박스는 옆에서만 보인다
        m = (W[:, 2] > z - 20) & (W[:, 2] < z + TABLE_HEIGHT) & (-r[:, 2] > np.cos(np.radians(flattest)))
        parts.append((((W[m, 0] - x0) / px).astype(int), ((y1 - W[m, 1]) / px).astype(int), W[m, 2], -r[m, 2], c[m]))
    img, seen, _, _, high = consensus(parts, shape, px=px, fill_mm=FILL)
    img[~seen] = 40
    a, b, c, d = table
    on = seen[int(max(0, y1 - d) / px):int((y1 - c) / px) + 1, int(max(0, a - x0) / px):int((b - x0) / px) + 1]
    return img, high, float(on.mean())


def wall_picture(data, z, wall_x, box, px):
    y0, y1, z0, z1 = box
    shape = (int((z1 - z0) / px) + 1, int((y1 - y0) / px) + 1)
    parts = []
    for W, c, r in data:
        m = (np.abs(W[:, 0] - wall_x) < WALL_DEPTH) & (W[:, 2] > z - 20) & (r[:, 0] > np.cos(np.radians(WALL_ANGLE)))
        parts.append((((y1 - W[m, 1]) / px).astype(int), ((z1 - W[m, 2]) / px).astype(int), -W[m, 0], r[m, 0], c[m]))
    img, seen, _, _, _ = consensus(parts, shape, px=px, fill_mm=FILL)
    img[~seen] = 40
    return img, float(seen.mean())


def look_strip(snaps):
    """팔을 들고 앞을 본 사진들을 왼쪽부터 나란히"""
    tiles = []
    for p in snaps:
        img, d = np.ascontiguousarray(np.rot90(p.color, turns(p.T))), p.T[:3, 2]
        head = float(np.degrees(np.arctan2(d[1], d[0])))
        img = cv2.copyMakeBorder(img, 34, 0, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(img, f"{p.label}  (heading {head:+.0f} deg)", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append((-head, img))
    high = max(t.shape[0] for _, t in tiles)
    return np.hstack([cv2.copyMakeBorder(t, 0, high - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                      for _, t in sorted(tiles, key=lambda t: t[0])])


def make_mosaic(session, snaps, fixed, px=1.0) -> dict:
    """session/mosaic/에 사진과 mosaic.json을 쓴다. fixed: workspace.json의 범위"""
    if not snaps:
        raise ValueError("쓸 수 있는 스캔 사진이 없습니다")
    out = Path(session) / "mosaic"
    out.mkdir(exist_ok=True)
    mask = gripper_mask(snaps)
    cv2.imwrite(str(out / "gripper_mask.png"), mask.astype(np.uint8) * 255)
    data = [points(p, mask) for p in snaps]
    W = np.concatenate([w for w, _, _ in data])
    z = common(W[np.linalg.norm(W[:, :2], axis=1) < 1200][:, 2], -300, 300)
    table = fixed["table_box_mm"]
    box = fixed.get("map_box_mm", table)
    info = dict(session=Path(session).name, px_mm=px, table_z_mm=z)
    img, high, covered = table_picture(data, z, box, table, px)
    cv2.imwrite(str(out / "table_raw.png"), img)
    np.save(out / "table_height.npy", high.astype(np.float32))
    cv2.imwrite(str(out / "table.png"), add_grid(img, *box, px, False, "X", "Y", "table, from above"))
    info["table"] = dict(x_mm=list(box[:2]), y_mm=list(box[2:]), covered=covered)
    wall_x = fixed.get("wall_x_mm")
    if wall_x is None:
        far = W[(W[:, 0] > 600) & (W[:, 2] > z + 40)]
        wall_x = common(far[:, 0], 600, 1500) if len(far) > 5000 else None
    if wall_x is not None:
        box = fixed["wall_box_mm"]
        img, covered = wall_picture(data, z, wall_x, box, px)
        cv2.imwrite(str(out / "wall_raw.png"), img)
        cv2.imwrite(str(out / "wall.png"), add_grid(img, *box, px, True, "Y", "Z", f"wall at x {wall_x:.0f} mm, seen from the robot"))
        info["wall"] = dict(x_mm=wall_x, y_mm=list(box[:2]), z_mm=list(box[2:]), covered=covered)
    looks = [p for p in snaps if p.label.startswith("look") and not re.fullmatch(r"look user \d+", p.label)]
    if looks:
        cv2.imwrite(str(out / "look.png"), look_strip(looks))
        info["look"] = dict(photos=[p.label for p in looks])
    (out / "mosaic.json").write_text(json.dumps(info, indent=1, default=float))
    return info
