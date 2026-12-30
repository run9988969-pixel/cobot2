"""손목 카메라의 깊이로 테이블 위 물체의 위치를 찾는다. 순수 Python이며 길이는 mm, 기준은 base_link.

충돌 방지나 사람 감지에 쓰면 안 된다. 카메라가 보지 못한 곳은 마지막 값이 남는다.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

MIN_DEPTH, MAX_DEPTH = 280.0, 1300.0
MAX_HEIGHT = 300.0
LOOKS_DOWN = 0.65                  # 카메라가 이만큼 아래를 봐야 테이블을 잰다 (1 = 똑바로 아래). 벽을 보는 자세는 0.57까지, 테이블은 0.82부터
NEVER, OLD, NOW = 0, 128, 255      # freshness()의 값


class Table:
    """Height grid of the table. Row = y (up), column = x."""

    def __init__(self, box, cell=5.0, empty=None, min_height=12.0, min_area=250.0, wall_x=927.0, clutter=None):
        self.x0, self.x1, self.y0, self.y1 = [float(v) for v in box]
        self.cell, self.min_height, self.min_area = cell, min_height, min_area
        self.nx = int(round((self.x1 - self.x0) / cell))
        self.ny = int(round((self.y1 - self.y0) / cell))
        self.empty = np.zeros((self.ny, self.nx), np.float32) if empty is None else np.nan_to_num(empty)
        gx = self.x0 + (np.arange(self.nx) + 0.5) * cell
        gy = self.y0 + (np.arange(self.ny) + 0.5) * cell
        self.gx, self.gy = np.meshgrid(gx, gy)
        # the robot base with its lower links, and the strip along the wall (wall_x 927 mm)
        self.ignore = ((self.gx < 130) & (np.abs(self.gy) < 170)) | (self.gx > wall_x - 35)
        # things that always lie there (cables): their height + 15 mm around them. Something taller on top still counts
        c = np.zeros((self.ny, self.nx), np.float32) if clutter is None else clutter.astype(np.float32)
        self.clutter = cv2.dilate(c, np.ones((7, 7), np.uint8))
        self.far = cv2.distanceTransform((c <= 0).astype(np.uint8), cv2.DIST_L2, 5) * cell if c.any() else np.full(c.shape, np.inf)
        self.border = self.ignore.copy()
        self.border[0], self.border[-1], self.border[:, 0], self.border[:, -1] = True, True, True, True
        self.reset()

    def reset(self):
        self.h = np.full((self.ny, self.nx), np.nan, np.float32)
        self.t = np.full((self.ny, self.nx), -np.inf)
        self.through = np.zeros((self.ny, self.nx), np.uint8)
        self.tracks, self.next_id = [], 1

    def measure(self, depth, K, T, mask=None, step=2):
        """Height per cell from one aligned depth image (mm). T: camera -> base. NaN = not seen."""
        d = depth.astype(np.float32)
        ok = (d > MIN_DEPTH) & (d < MAX_DEPTH)
        # drop mixed pixels on the outline of things (they float between the object and the table)
        k = np.ones((3, 3), np.uint8)
        ok &= (cv2.dilate(d, k) - cv2.erode(d, k)) < 25
        if mask is not None:
            ok &= ~mask
        v, u = np.nonzero(ok[::step, ::step])
        u, v = u * step, v * step
        z = d[v, u].astype(np.float64)
        P = np.vstack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
        W = T[:3, :3] @ P + T[:3, 3:4]
        ix = np.floor((W[0] - self.x0) / self.cell).astype(int)
        iy = np.floor((W[1] - self.y0) / self.cell).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny) & (W[2] > -40) & (W[2] < MAX_HEIGHT)
        flat, zz = iy[ok] * self.nx + ix[ok], W[2][ok]
        out = np.full(self.ny * self.nx, np.nan, np.float32)
        if len(flat):
            order = np.lexsort((zz, flat))
            flat, zz = flat[order], zz[order]
            cells, first, n = np.unique(flat, return_index=True, return_counts=True)
            good = n >= 2
            out[cells[good]] = zz[(first + (0.8 * (n - 1)).astype(int))[good]]      # 80th percentile
        return self.level(out.reshape(self.ny, self.nx))

    def level(self, h):
        """Remove the small tilt / offset left by the camera mount and depth error, using the bare table."""
        d = h - self.empty
        use = np.abs(d) < 15
        if use.sum() < 1500:
            return h
        A = np.column_stack([self.gx[use] / 1000, self.gy[use] / 1000, np.ones(use.sum())])
        y = d[use]
        keep = np.ones(len(y), bool)
        for _ in range(4):
            c, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
            r = y - A @ c
            keep = np.abs(r) < max(2.0, 2.5 * np.median(np.abs(r[keep])))
        if np.hypot(c[0], c[1]) > 30:                  # more than about 1.7 deg is not a mount error
            return h
        return h - (c[0] * self.gx / 1000 + c[1] * self.gy / 1000 + c[2]).astype(np.float32)

    def look_through(self, depth, K, T, mask=None, margin=60.0):
        """Forget high cells where the camera now sees something farther away: what was there is gone. Without this one wrong
        moment (a hand before the camera) stayed as an object for good, and kept the robot from looking again (2026-12-29).
        Three heights of the cell must be in the picture with clearly more depth behind them, in two updates in a row."""
        d = depth.astype(np.float32)
        d[d <= 0] = 0                                     # no depth = says nothing
        if mask is not None:
            d[mask] = 0
        d = cv2.erode(d, np.ones((7, 7), np.uint8))       # the nearest around it; 0 = not sure
        up = self.h - self.empty
        iy, ix = np.nonzero(np.isfinite(up) & (up > self.min_height))
        gone = np.ones(len(iy), bool)
        C = np.linalg.inv(T)
        for f in (0.6, 0.8, 1.0):
            p = C[:3, :3] @ np.vstack([self.gx[iy, ix], self.gy[iy, ix], self.empty[iy, ix] + f * up[iy, ix]]) + C[:3, 3:4]
            z = np.maximum(p[2], 1.0)
            u, v = np.round(K[0, 0] * p[0] / z + K[0, 2]).astype(int), np.round(K[1, 1] * p[1] / z + K[1, 2]).astype(int)
            ok = (p[2] > 100) & (u >= 0) & (u < d.shape[1]) & (v >= 0) & (v < d.shape[0])
            gone &= ok
            gone[ok] &= d[v[ok], u[ok]] > z[ok] + margin
        n = np.zeros_like(self.through)
        n[iy[gone], ix[gone]] = np.minimum(self.through[iy[gone], ix[gone]] + 1, 2)
        self.through = n
        self.h[n >= 2], self.t[n >= 2] = np.nan, -np.inf
        return int((n >= 2).sum())

    def update(self, h, now):
        seen = np.isfinite(h)
        self.h[seen] = h[seen]
        self.t[seen] = now
        self._track(self.blobs(now), now)
        return float(seen.mean())

    def blobs(self, now):
        up = np.nan_to_num(self.h - self.empty, nan=0.0)
        occ = ((up > self.min_height + np.where(self.clutter > 0, self.clutter + 3, 0)) & ~self.ignore).astype(np.uint8)
        occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
        out = []
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] * self.cell ** 2 < self.min_area:
                continue
            m = lab == i
            near = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            pts = np.column_stack([self.gx[m], self.gy[m]]).astype(np.float32)
            (cx, cy), (a, b), ang = cv2.minAreaRect(pts)
            if a < b:
                a, b, ang = b, a, ang + 90
            top, gap = float(np.percentile(up[m], 90)), float(self.far[m].min())
            if gap < 60 and top < 35 and b + self.cell <= 32:
                continue                                 # low and thin beside a known cable: the cable has moved a little
            t = self.t[m]
            t = t[np.isfinite(t)]
            out.append(dict(x=float(cx), y=float(cy), height=top, near_cable=bool(gap < 40),
                            size=[float(a + self.cell), float(b + self.cell)], angle=float((ang + 90) % 180 - 90),
                            t_seen=float(np.median(t)) if len(t) else -math.inf,
                            at_edge=bool((near & self.border).any())))
        return out

    def _track(self, blobs, now, reach=60.0):
        pairs = sorted((math.hypot(t["x"] - b["x"], t["y"] - b["y"]), i, j)
                       for i, t in enumerate(self.tracks) for j, b in enumerate(blobs))
        ti, bj, new = set(), set(), []
        for d, i, j in pairs:
            if d < reach and i not in ti and j not in bj:
                ti.add(i); bj.add(j)
                new.append({**blobs[j], "id": self.tracks[i]["id"], "hits": self.tracks[i]["hits"] + 1})
        for j, b in enumerate(blobs):
            if j not in bj:
                new.append({**b, "id": None, "hits": 1})
        for t in new:                                  # an id only after 3 sightings: no flicker from noise
            if t["id"] is None and t["hits"] >= 3:
                t["id"], self.next_id = self.next_id, self.next_id + 1
        self.tracks = new

    def objects(self, now, stale=3.0):
        return [dict(id=t["id"], x=round(t["x"], 1), y=round(t["y"], 1), height=round(t["height"], 1),
                     size=[round(v) for v in t["size"]], angle=round(t["angle"]), age_s=round(now - t["t_seen"], 1),
                     stale=bool(now - t["t_seen"] > stale), at_edge=t["at_edge"],
                     near_cable=t["near_cable"])
                for t in sorted((t for t in self.tracks if t["id"]), key=lambda t: t["id"])]


def freshness(tab, pic, now):
    """테이블 사진의 각 화소가 얼마나 최신인지: NEVER 본 적 없음, OLD 예전 모습, NOW 지금 모습."""
    age = cv2.resize(np.flipud(now - tab.t).astype(np.float32), (pic.shape[1], pic.shape[0]), interpolation=cv2.INTER_NEAREST)
    fresh = np.where(~np.isfinite(age), NEVER, np.where(age > 3, OLD, NOW)).astype(np.uint8)
    fresh[(pic == 40).all(2)] = NEVER          # 깊이는 쟀지만 사진은 없는 곳
    return fresh


def warp_color(tab, color, K, T, scale):
    """Colour photo laid on the table plane (z = 0), same picture geometry as draw()."""
    w, h = int((tab.x1 - tab.x0) * scale), int((tab.y1 - tab.y0) * scale)
    Ti = np.linalg.inv(T)
    G = K @ np.column_stack([Ti[:3, 0], Ti[:3, 1], Ti[:3, 3]])           # table (x, y, 1) -> photo pixel
    M = G @ np.array([[1 / scale, 0, tab.x0], [0, -1 / scale, tab.y1], [0, 0, 1]])
    return cv2.warpPerspective(color, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
