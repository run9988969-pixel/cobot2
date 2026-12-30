#!/usr/bin/env python3
"""The picture of the workspace for the screen, seen from behind the user, made from what the robot photographed.

    .venv-map/bin/python robot_scan/scene_map.py                       # the newest calibration scan
    .venv-map/bin/python robot_scan/scene_map.py SESSION --add MORE     # widened with what was collected later

FOR LOOKING ONLY: where to go and what to keep away from still comes from the measured depth (mosaic/, robot_look.Seen).
Base: the calibration scan. Flat things get the real photo laid on them, so they are not torn: the table and the wall (from
photo_mosaic.py) and the lid of the box beside the table (found here, from the "box" photo). The rest is coloured points.
More data: other folders with snaps/ or an auto_map.py map.npz; by default all *_extra and *_automap made after the scan. Newer
data goes first, older only fills what is still empty. Never seen: blurred.
The table should be empty in the calibration scan: things on it lie flat in this picture, like in table.png.
Nothing is drawn of the places where people sit (keep()). That is a rule about places, not a search for people: look at the
picture before showing it to anyone else. Writes <session>/mosaic/scene.png and scene.json (pixel = P @ [x, y, z, 1] in mm).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from build_map import load_photos
from photo_mosaic import SCANS, camera_mount, gripper_mask

W, H = 1600, 900
EYE, LOOK, F, CY = np.array([150.0, -1750, 1800]), np.array([470.0, 90, 60]), 1930.0, 387.0      # the drawing camera (mm, px)
TABLE_Y, BACK_Y = 326.0, 1500.0           # far edge of the table; behind BACK_Y people sit
EMPTY = 40                                # grey of "not seen" in the pictures of photo_mosaic.py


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
    """False: behind the wall above the floor, beyond the desk, the user's side: people."""
    x, y, z = X.T
    return ~((x > wall_x + 50) & (z > -450)) & (y < BACK_Y) & (x < 2600) & ~((y < -330) & (z > -300)) & (y > -900)


def photo_view(p, X):
    """3x4 matrix: base frame (mm) -> pixels of this photo."""
    T = np.linalg.inv(p["A"] @ X)
    return p["K"] @ T[:3]


def photo_cloud(p, X, mask, step=2):
    z = p["depth"].astype(np.float32)
    ok = (z > 280) & (z < 2600) & ~mask & (cv2.morphologyEx(z, cv2.MORPH_GRADIENT, np.ones((5, 5))) < 0.04 * z + 15)
    if p.get("people") is not None:
        ok &= ~p["people"]
    v, u = np.mgrid[0:z.shape[0]:step, 0:z.shape[1]:step]
    m = ok[::step, ::step]
    u, v = u[m], v[m]
    d, K, T = z[v, u].astype(float), p["K"], p["A"] @ X
    pts = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], 1) @ T[:3, :3].T + T[:3, 3]
    if p.get("body"):                                         # photos of fill_photos.py: the robot itself is not part of the room
        m = np.ones(len(pts), bool)
        for c, r in zip(*map(np.array, p["body"])):
            m &= ((pts - c) ** 2).sum(1) > (r + 30) ** 2
        pts, u, v, d = pts[m], u[m], v[m], d[m]
    return pts, p["color"][v, u], d * step / K[0, 0]          # last: size of one sample (mm)


def draw_points(pts, col, size):
    """Points, the nearest in front. -> picture, where it has something (small spots left out)."""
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
    gaps = (cv2.morphologyEx(have.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9))) > 0) & ~have      # between the points
    im = cv2.inpaint(np.where(have[..., None], im, 0).astype(np.uint8), gaps.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    return im, have | gaps


def find_box(pts):
    """The flat top beside the table (+Y): height and its four corners (far left, far right, near right, near left), or None."""
    m = (pts[:, 1] > TABLE_Y + 20) & (pts[:, 1] < 1000) & (pts[:, 2] > 30) & (pts[:, 2] < 450) & (pts[:, 0] > 150) & (pts[:, 0] < 910)
    q = pts[m]
    if len(q) < 3000:
        return None
    cell = np.unique(np.round(q / [10, 10, 5]).astype(int), axis=0)        # every place counts once, however often it was seen
    h, n = np.unique(cell[:, 2], return_counts=True)
    level = np.array([n[(h >= k - 1) & (h <= k + 1)].sum() for k in h])
    top = h[int(np.argmax(level))] * 5.0
    on = np.unique(np.round(q[abs(q[:, 2] - top) < 13][:, :2] / 10).astype(int), axis=0)
    g = np.zeros(on.max(0) + 3, np.uint8)
    g[tuple(on.T)] = 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((7, 7))))
    on = on[lab[tuple(on.T)] == 1 + int(np.argmax(st[1:, 4]))]
    x, y = on.T
    if np.ptp(x) < 20 or np.ptp(y) < 15:                                 # under 20 x 15 cm: not a box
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
        """Only where there is nothing yet."""
        m = where & ~self.have
        self.im[m], self.have = im[m], self.have | where

    def over(self, im, mask):
        a = cv2.GaussianBlur((mask > 200).astype(np.float32), (0, 0), 0.8)[..., None]
        self.im = self.im * (1 - a) + im.astype(np.float32) * a
        self.have |= mask > 127

    def flat(self, src, mask, corners_src, corners):
        """Lay a picture on a flat rectangle in space."""
        M = cv2.getPerspectiveTransform(np.float32(corners_src), np.float32(project(P, corners)[0]))
        self.over(cv2.warpPerspective(src, M, (W, H), flags=cv2.INTER_AREA), cv2.warpPerspective(mask, M, (W, H)))

    def finish(self):
        """Blur the real colours into what was never seen."""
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
    """A stitched picture with its holes filled from around them."""
    hole = (np.abs(im.astype(int) - EMPTY).max(2) <= 2).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hole)
    hole = np.isin(lab, [k for k in range(1, n) if st[k, 4] > 60]).astype(np.uint8)
    return cv2.inpaint(im, cv2.dilate(hole, np.ones((9, 9))), 9, cv2.INPAINT_TELEA)


def sources(session, more):
    """[(name, photos, points)] newest first."""
    out = []
    for d in more:
        if (d / "snaps").is_dir():
            out.append((d.name, load_photos(d), None))
        elif (d / "map.npz").is_file():
            with np.load(d / "map.npz") as f:
                if "points" in f and "colour" in f:
                    out.append((d.name, [], (f["points"].astype(float), f["colour"], np.full(len(f["points"]), 12.0))))
    out.append((session.name, load_photos(session), None))
    return sorted(out, key=lambda s: s[0], reverse=True)               # the names start with the time


def make(session, more=(), out=None, base=None, points=None):
    """base: (picture, where) of the surroundings that goes first; points: (points, colour, size) for what is still empty (fine_map.py)."""
    out = out or session / "mosaic"
    info = json.loads((session / "mosaic" / "mosaic.json").read_text())
    X, _ = camera_mount(session)
    wall = info.get("wall") or {}
    wall_x = wall.get("x_mm", 927.0)
    canvas, used, box_photos = Canvas(), [], []
    if base is not None:
        canvas.under(*base)
    for name, photos, cloud in sources(session, more):
        photos = [p for p in photos if not p["label"].startswith("look user") and p["still"] and p["depth"] is not None and p["color"] is not None]
        mask = gripper_mask(photos, 280.0) if len(photos) >= 5 else np.zeros((720, 1280), bool)
        clouds = [photo_cloud(p, X, mask) for p in photos] + ([cloud] if cloud else [])
        if not clouds:
            continue
        pts, col, size = (np.concatenate([c[i] for c in clouds]) for i in range(3))
        m = keep(pts, wall_x)
        im, where = draw_points(pts[m], col[m], size[m])
        canvas.under(im, where)
        used.append(dict(name=name, photos=len(photos), points=cloud is not None))
        box_photos += [(p, c[0], mask) for p, c in zip(photos, clouds)]
    if points is not None:
        canvas.under(*draw_points(*points))
        used.append(dict(name="video", photos=0, points=True))
    seen = float(canvas.have.mean())

    # ---- the box: the photo that looks at it most, laid on its lid and its front
    found = None
    views = [(sum((c[:, 1] > TABLE_Y + 20) & (c[:, 1] < 1000) & (c[:, 2] > 30) & (c[:, 0] > 150) & (c[:, 0] < 910)), k) for k, (_, c, _) in enumerate(box_photos)]
    if views and max(views)[0] > 3000:
        p, c, mask = box_photos[max(views)[1]]
        found = find_box(c)
    if found:
        top, xy = found
        M, ok = photo_view(p, X), (~mask if p.get("people") is None else ~mask & ~p["people"]).astype(np.uint8) * 255
        def lay(corners, inset):
            uv = project(M, corners)[0]
            area = np.zeros(ok.shape, np.uint8)
            cv2.fillConvexPoly(area, np.int32(np.round(uv)), 255)
            canvas.flat(p["color"], cv2.erode(area, np.ones((2 * inset + 1,) * 2)) & ok, uv, corners)
        x0, x1, y0 = xy[0, 0] + 14, xy[1, 0] - 14, xy[2, 1] + 12
        lay(np.array([[x0, y0, top], [x1, y0, top], [x1, y0, -200], [x0, y0, -200]]), 1)
        lay(np.c_[xy, np.full(4, top)], 1)
        cc, col, size = photo_cloud(p, X, mask, 1)                       # what stands up behind the far edge
        m = keep(cc, wall_x) & (cc[:, 2] > top + 40) & (cc[:, 1] < xy[0, 1] + 60) & (cc[:, 0] > xy[0, 0]) & (cc[:, 0] < xy[1, 0]) & (cc[:, 1] > xy[2, 1])
        if m.any():
            im, where = draw_points(cc[m], col[m], size[m])
            lid = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(lid, np.int32(np.round(project(P, np.c_[xy, np.full(4, top)])[0])), 1)
            canvas.over(im, (where & (lid == 0)).astype(np.uint8) * 255)

    # ---- table, then the wall
    t = info["table"]
    (x0, x1), (y0, y1) = t["x_mm"], t["y_mm"]
    pic, z = cv2.imread(str(session / "mosaic" / "table_raw.png")), info.get("table_z_mm", 0.0)
    pic = patched(pic[int(max(0, y1 - TABLE_Y) * pic.shape[0] / (y1 - y0)):])
    h, w = pic.shape[:2]
    y1 = min(y1, TABLE_Y)
    canvas.flat(pic, np.full((h, w), 255, np.uint8), [[0, 0], [w, 0], [w, h], [0, h]], [[x0, y1, z], [x1, y1, z], [x1, y0, z], [x0, y0, z]])
    f = session / "mosaic" / "wall_raw.png"
    if wall and f.is_file():
        pic = cv2.imread(str(f))
        (y0, y1), (z0, z1) = wall["y_mm"], wall["z_mm"]                   # picture: left = +Y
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
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "scene.png"), canvas.finish())
    (out / "scene.json").write_text(json.dumps(dict(size=[W, H], P=P.tolist(), covered=float(canvas.have.mean()), points=seen, sources=used,
        box=dict(top_mm=found[0], corners_mm=found[1].tolist(), photo=p["name"]) if found else None), indent=1, default=float))
    print(f"scene picture: {canvas.have.mean():.0%} of the screen seen by the robot, from " + ", ".join(f"{u['name']} ({'points' if u['points'] else str(u['photos']) + ' photos'})" for u in used))
    print(f"  box: top {found[0]:.0f} mm, x {found[1][0, 0]:.0f}..{found[1][1, 0]:.0f}, y {found[1][2, 1]:.0f}..{found[1][0, 1]:.0f} (photo {p['name']})" if found else "  box: not found")
    print(f"  saved {out / 'scene.png'}")
    return canvas.have


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", type=Path, help="default: the newest scan with a finished mosaic")
    ap.add_argument("--add", nargs="*", type=Path, default=None, help="more folders (snaps/ or map.npz); default: *_extra, *_automap made after the scan")
    ap.add_argument("--out", type=Path, default=None, help="folder for scene.png (default: <session>/mosaic)")
    a = ap.parse_args()
    s = a.session or next((d for d in sorted(SCANS.glob("*_sweep"), reverse=True) if (d / "mosaic" / "table_raw.png").is_file()), None)
    if s is None:
        ap.error("no scan with a finished mosaic")
    more = a.add if a.add is not None else [d for k in ("*_extra", "*_automap") for d in SCANS.glob(k) if d.name[:15] > s.name[:15]]
    make(s, more, a.out)


if __name__ == "__main__":
    main()
