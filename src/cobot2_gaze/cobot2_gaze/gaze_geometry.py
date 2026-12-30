"""시선 광선의 기하 계산: 어디에 닿는지, 어떤 물체에 가장 가까운지. 순수 Python이며 길이는 mm, 기준은 base_link."""

from __future__ import annotations

import cv2
import numpy as np

LOW = 15.0      # 테이블보다 이만큼 높지 않으면 물건이 아니라 바닥이나 잡음 (mm)


def vec(yaw, pitch):
    return np.array([-np.cos(pitch) * np.sin(yaw), -np.sin(pitch), -np.cos(pitch) * np.cos(yaw)])


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def to_pixel(point, K, T_base_camera, size):
    """(u, v, in view) of a place (base frame, mm) in the robot camera's picture. size = width, height."""
    x, y, z = np.linalg.inv(T_base_camera)[:3] @ np.array([*map(float, point), 1.0])
    if z < 50:
        return None, None, False                          # behind the camera or right at the lens
    u, v = K[0][0] * x / z + K[0][2], K[1][1] * y / z + K[1][2]
    return float(u), float(v), bool(0 <= u < size[0] and 0 <= v < size[1])


def pick(o, g, objects, max_deg, table_z=0.0):
    """Object nearest to the gaze ray, by angle from its centre at half height; the part of the angle inside the
    object's own size counts as 0. Returns (object, off_deg, ambiguous) or (None, off_deg of the nearest, False).
    ambiguous: another object is almost as near, so do not act on it without asking."""
    rows = []
    for b in objects:
        if b.get("at_edge"):
            continue                                     # may be a hand or an arm
        c = np.array([b["x"], b["y"], table_z + b["height"] / 2])
        d = np.linalg.norm(c - o)
        own = np.degrees(np.arctan2(min(b["size"]) / 2, d))
        rows.append((max(0.0, angle(c - o, g) - own), angle(c - o, g), b))
    if not rows:
        return None, None, False
    rows.sort(key=lambda r: (r[0], r[1]))
    off = rows[0][0]
    if off > max_deg:
        return None, off, False
    return rows[0][2], off, bool(len(rows) > 1 and rows[1][1] - rows[0][1] < 2.0)


class Dwell:
    """An object counts as looked at when it was picked in most frames of the last `hold` seconds."""

    def __init__(self, hold=0.6, share=0.7):
        self.hold, self.share, self.q = hold, share, []

    def add(self, now, oid):
        self.q = [(t, i) for t, i in self.q if now - t <= self.hold] + [(now, oid)]
        ids = [i for _, i in self.q]
        if now - self.q[0][0] < 0.7 * self.hold or len(ids) < 4:
            return None
        best = max(set(ids), key=ids.count)
        return best if best is not None and ids.count(best) >= self.share * len(ids) else None


class Beside:
    """The things beside the table on the map (the drawer box left of the wall), as a height picture from the scan. They are
    higher than the table, so the gaze ends on them earlier than on the table plane."""

    def __init__(self, high, map_box, px, table_box, table_z):
        self.x0, self.y1, self.px = map_box[0], map_box[3], px
        n = max(0, int((map_box[3] - table_box[3] - 20) / px))        # rows further out than the table
        self.high = high[:n].copy()
        body = (self.high > table_z + LOW).astype(np.uint8)
        body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))      # surfaces seen from the side are speckled
        body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        k, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(body, np.ones((61, 61), np.uint8)))      # rim pieces belong together
        self.found = []
        for i in range(1, k):
            m = body.astype(bool) & (lab == i)
            if m.sum() * px * px < 5000:
                continue
            v, u = np.nonzero(m)
            hull = np.zeros(m.shape, np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(np.stack([u, v], 1).astype(np.int32)), 1)
            top = float(np.nanpercentile(self.high[m], 90))              # the inside was hardly seen: as high as the rim
            self.high[(hull > 0) & ~(self.high > table_z + LOW)] = top
            self.found.append((map_box[0] + u.min() * px, map_box[0] + u.max() * px, map_box[3] - v.max() * px, map_box[3] - v.min() * px, top))
        self.high[~(self.high > table_z + LOW)] = np.nan
        self.top = float(np.nanmax(self.high)) if self.found else None

    def hit(self, o, g):
        if self.top is None or g[2] > -1e-6:
            return None
        t = np.arange(max(0.0, (self.top - o[2]) / g[2]), -o[2] / g[2], 2.0)
        p = o + t[:, None] * g
        u, v = ((p[:, 0] - self.x0) / self.px).astype(int), ((self.y1 - p[:, 1]) / self.px).astype(int)
        ok = (u >= 0) & (v >= 0) & (u < self.high.shape[1]) & (v < self.high.shape[0])
        ok[ok] = p[ok, 2] <= self.high[v[ok], u[ok]]                  # NaN = nothing there
        i = int(np.argmax(ok)) if ok.any() else None
        return None if i is None else (float(t[i]), "box", p[i])


def hit(o, g, table_z, table_box, wall_x, wall_box, beside=None):
    """Nearest of: things beside the table, table plane z = table_z inside table_box, wall plane x = wall_x inside wall_box."""
    best = beside.hit(o, g) if beside else None
    if g[2] < -1e-6:
        t = (table_z - o[2]) / g[2]
        p = o + t * g
        if t > 0 and (best is None or t < best[0]) and table_box[0] <= p[0] <= table_box[1] and table_box[2] <= p[1] <= table_box[3]:
            best = (t, "table", p)
    if wall_x is not None and g[0] > 1e-6:
        t = (wall_x - o[0]) / g[0]
        p = o + t * g
        if t > 0 and wall_box[0] <= p[1] <= wall_box[1] and wall_box[2] <= p[2] <= wall_box[3]:
            if best is None or t < best[0]:
                best = (t, "wall", p)
    return best


class LastLook:
    """The last steady look at the wall and the last chosen object, kept on the picture for a while: whoever looks at the
    screen to see the result no longer looks at the wall, so the live circle is gone by then."""
    KEEP = 15.0

    def __init__(self):
        self.run, self.wall, self.obj = [], None, None      # wall: (t, point), obj: (t, object)

    def add(self, now, kind, point, target):
        if target is not None:
            self.obj = (now, dict(target))
        if kind != "wall":
            self.run = []
            return
        self.run = [r for r in self.run if now - r[0] < 1.0] + [(now, np.asarray(point, float))]
        P = np.array([p for _, p in self.run])
        mid = np.median(P, 0)
        if len(P) >= 8 and now - self.run[0][0] > 0.7 and np.median(np.linalg.norm(P - mid, axis=1)) < 50:
            self.wall = (now, mid)

    def get(self, now):
        """(wall look, object) that are over but still worth showing"""
        return [x if x and 0.5 < now - x[0] < self.KEEP else None for x in (self.wall, self.obj)]


def to_objects(msg):
    """SceneState(SI) → 화면과 계산에 쓰는 mm, 도"""
    return [dict(id=o.id, x=1000 * o.position_m.x, y=1000 * o.position_m.y, height=1000 * o.height_m, size=(1000 * o.length_m, 1000 * o.width_m),
                 angle=np.degrees(o.yaw_rad), stale=o.stale, at_edge=o.at_edge) for o in msg.objects]
