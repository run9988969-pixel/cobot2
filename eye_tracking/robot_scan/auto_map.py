#!/usr/bin/env python3
"""The robot maps its surroundings on its own: choose a view of an empty part of the map, move, take a picture, update the
map, again. No question before each move. A PERSON WITH THE EMERGENCY STOP MUST WATCH THE WHOLE TIME.

    python3 robot_scan/auto_map.py --check                    # plan the first move only, never moves
    python3 robot_scan/auto_map.py                            # asks once, then runs until nothing new can be seen

The map is made of 20 mm cells: free (the camera looked through it), obstacle (the camera measured something there) or unknown.
UNKNOWN COUNTS AS AN OBSTACLE: the whole arm only moves through cells that were seen to be free. It starts from the photos of
the newest table scan ("테이블 촬영"), which must be fresh (--max-age), and from the space the arm itself moved through then.

Before every move: the whole way of the whole arm against the map, the table, the wall, the webcam, the user's side and the arm
itself; joint limits; the controller's own forward kinematics. While moving: robot state, tool force, and the camera: something
new near the rest of the way stops the arm. The map is only updated while the arm stands still.
NOT SAFE AGAINST: people and things that come from where the wrist camera does not look (elbow, behind the arm), thin cables,
glass and shiny things, a push on the foam board wall. Those need the emergency stop and the controller's safety limits.

Result: scans/<time>_automap/map.npz (cells and coloured points), top.png, log.jsonl. No photos are kept, and nothing is kept
of the places where people sit (behind the wall, the user's side).
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.spatial.transform import Rotation

from people import read as seen_people      # masks that fine_map.py made

HERE = Path(__file__).resolve().parent
SCANS = HERE.parent / "scans"
CELL = 20.0
LOW, HIGH = np.array([-700.0, -800.0, -60.0]), np.array([960.0, 1000.0, 1100.0])      # the map (base frame, mm)
WANT = (np.array([-500.0, -600.0, 0.0]), np.array([890.0, 950.0, 800.0]))             # what should get filled
KEEP = (np.array([-700.0, -600.0, -60.0]), np.array([940.0, 1000.0, 1100.0]))         # coloured points kept: no people
NEAR, FAR = 280.0, 1300.0            # depth the camera measures well (mm)
FREE, UNKNOWN, WEAK, SOLID = -1, 0, 1, 2                 # > 0 is an obstacle; it takes two looks through it to clear a SOLID one
GAP_SOLID, GAP_UNKNOWN = 60.0, 10.0  # free space between the arm's surface and an obstacle / an unknown cell (mm)
GAP_AGAIN = 25.0                     # a way already gone may come out this much narrower: one cell more or less is measuring noise (mm)
GAP_START = 20.0                     # the arm may already stand closer than GAP_SOLID, but not closer than this
WATCH = 150.0                        # something new this close to the rest of the way stops the arm (mm)
SHOULDER = 230.0                     # the upper arm this close to its own shoulder is not compared with the map (mm)
STEP = 2.0                           # deg between checked points of the way
SPAN = np.array([70.0, 45.0, 45.0, 70.0, 50.0, 90.0])    # largest joint change in one move (deg)


def limits():
    """The limits that robot_look.py and scan_sweep.py already use. Imported late: they need ROS."""
    import robot_look as rl
    import scan_sweep as ss
    return dict(joint=np.array(ss.JOINT_LIMIT, float) - ss.JOINT_MARGIN, j5=float(ss.J5_MIN), tcp=ss.TCP_LENGTH, keep_y=rl.KEEP_Y,
                wall=rl.WALL_FRONT, wall_clear=rl.WALL_CLEAR, wall_gap=rl.WALL_GAP, arm_r=rl.ARM_R, hand_r=rl.HAND_R,
                webcam_r=rl.WEBCAM_R, webcam_gap=rl.GAP, clear_z=200.0)


class Arm:
    """Where the whole arm is, for many joint positions at once. chain: robot_look.Arm.chain (from the robot's URDF)."""

    def __init__(self, chain, X, lim):
        self.chain, self.X, self.lim = chain, X, lim
        self.R = None
        self.tip = np.eye(4)                              # last link of the URDF -> TCP; its axes may be turned (Run sets it)
        self.tip[2, 3] = lim["tcp"]

    def frames(self, Q):
        """Q (n, 6) deg -> joint origins (n, 6, 3) and TCP pose (n, 4, 4)."""
        Q = np.radians(np.atleast_2d(np.asarray(Q, float)))
        T, J, k = np.tile(np.eye(4), (len(Q), 1, 1)), [], 0
        for M, axis in self.chain:
            T = T @ M
            if axis is not None:
                R = np.tile(np.eye(4), (len(Q), 1, 1))
                R[:, :3, :3] = Rotation.from_rotvec(Q[:, k:k + 1] * axis).as_matrix()
                T, k = T @ R, k + 1
                J.append(T[:, :3, 3].copy())
        flange = T[:, :3, 3].copy()
        return np.stack(J + [flange], 1), T @ self.tip

    def spheres(self, Q):
        """Points along the arm with its thickness there: P (n, m, 3), R (m), part (m): 0 upper arm, 1 forearm and wrist, 2 hand."""
        J, T = self.frames(Q)
        tip, cam = T[:, :3, 3], (T @ self.X[:, 3])[:, :3]
        a, h = self.lim["arm_r"], self.lim["hand_r"]
        lines = [(J[:, i], J[:, i + 1], a, 0 if i == 1 else 1) for i in range(1, J.shape[1] - 1)] + [(J[:, -1], tip, h, 2), (J[:, -1], cam, h, 2)]
        if self.R is None:                                # lengths never change: the same number of points for every position
            self.n = [max(2, int(np.linalg.norm(b[0] - s[0]) / 25) + 2) for s, b, _, _ in lines]
            self.R = np.concatenate([[r] * k for k, (_, _, r, _) in zip(self.n, lines)])
            self.part = np.concatenate([[p] * k for k, (_, _, _, p) in zip(self.n, lines)])
        P = [s[:, None] + (b - s)[:, None] * np.linspace(0, 1, k)[None, :, None] for k, (s, b, _, _) in zip(self.n, lines)]
        return np.concatenate(P, 1), self.R, self.part, T


def way(a, b, step=STEP):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a + (b - a) * np.linspace(0, 1, max(2, int(np.ceil(np.abs(b - a).max() / step)) + 1))[:, None]


class Cells:
    def __init__(self, lim=None, webcam=None):
        self.n = np.round((HIGH - LOW) / CELL).astype(int)
        self.state = np.zeros(self.n, np.int8)
        self.tries = np.zeros(self.n, np.uint8)           # looked there and still unknown
        self.centre = np.stack(np.meshgrid(*[LOW[i] + (np.arange(self.n[i]) + 0.5) * CELL for i in range(3)], indexing="ij"), -1)
        x, y, z = np.moveaxis(self.centre, -1, 0)
        fixed = (z < 0) & (x > -40) & (x < 930) & (y > -320) & (y < 330)                       # table
        fixed |= (np.hypot(x, y) < 110) & (z < 200)                                            # the robot's own foot
        if lim:
            fixed |= (x > lim["wall"]) & (y > -770) & (y < 560) & (z < 670)                    # foam board wall
        if webcam is not None and lim:
            fixed |= (np.hypot(x - webcam[0], y - webcam[1]) < lim["webcam_r"]) & (z < webcam[2] + lim["webcam_r"])
        self.fixed = fixed
        self.state[fixed] = SOLID
        self.want = np.all((self.centre > WANT[0]) & (self.centre < WANT[1]), -1) & ~fixed
        self.points = np.zeros((0, 3), np.float32)
        self.colour = np.zeros((0, 3), np.uint8)
        self.passing = None                               # cells of people in the last photo, and what was there before
        self.fresh()

    def fresh(self):
        self.to_solid = distance_transform_edt(self.state <= 0) * CELL
        self.to_unknown = distance_transform_edt(self.state != UNKNOWN) * CELL

    def index(self, P):
        i = np.floor((np.asarray(P) - LOW) / CELL).astype(int)
        return i, np.all((i >= 0) & (i < self.n), -1)

    def look(self, field, P, outside):
        i, ok = self.index(P)
        out = np.full(ok.shape, outside, field.dtype)
        out[ok] = field[tuple(i[ok].T)]
        return out

    def near(self, P, R):
        """Cells whose centre is within R of one of the points."""
        m = np.zeros(self.n, bool)
        for p, r in zip(P, R):
            a = np.clip(np.floor((p - r - LOW) / CELL).astype(int), 0, self.n)
            b = np.clip(np.ceil((p + r - LOW) / CELL).astype(int) + 1, 0, self.n)
            s = tuple(slice(i, j) for i, j in zip(a, b))
            m[s] |= ((self.centre[s] - p) ** 2).sum(-1) < r * r
        return m

    def carve(self, arm, Q):
        """The arm is or was there, so nothing else is."""
        P, R, _, _ = arm.spheres(Q)
        m = self.near(P.reshape(-1, 3), np.tile(R + 40.0, len(P))) & ~self.fixed & (self.state == UNKNOWN)
        self.state[m] = FREE

    def forget(self):
        """People of the last photo have moved on: what was known there before."""
        if self.passing is not None:
            m, old = self.passing
            m = m & (self.state > 0)
            self.state[m] = old[m]
            self.passing = None

    def add(self, depth, K, T, mask=None, colour=None, body=None, people=None):
        """One photo taken at rest. depth in mm (0 = nothing measured), T: camera -> base, mask: gripper, body: (P, R) of the arm,
        people: pixels with people; they are obstacles until the next photo only."""
        self.forget()
        h, w = depth.shape
        d = depth.astype(np.float32)
        hidden = np.zeros((h, w), bool) if mask is None else mask
        d[hidden] = 0
        # single missing pixels are camera noise; anything larger (shiny, glass, shadow of an edge) must stay unknown
        gone = ((d == 0) & ~hidden).astype(np.uint8)
        k, lab, st, _ = cv2.connectedComponentsWithStats(gone, connectivity=8)
        small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] <= 30)
        small = small[small > 0]
        if len(small):
            m = np.isin(lab, small)
            d[m] = cv2.dilate(d, np.ones((7, 7), np.uint8))[m]
        # --- obstacles: measured points
        ok = (d > NEAR) & (d < FAR)
        e = np.ones((3, 3), np.uint8)
        ok &= (cv2.dilate(d, e) - cv2.erode(d, e)) < 0.05 * d + 15                              # between two surfaces: not real
        ok[1::2], ok[:, 1::2] = False, False
        v, u = np.nonzero(ok)
        z = d[v, u].astype(np.float64)
        P = np.column_stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]) @ T[:3, :3].T + T[:3, 3]
        if body is not None and len(P):                   # the arm sees itself
            near = np.zeros(len(P), bool)
            for p, r in zip(*body):
                near |= ((P - p) ** 2).sum(1) < (r + 30) ** 2
            P, u, v, z = P[~near], u[~near], v[~near], z[~near]
        i, inside = self.index(P)
        hits = np.zeros(self.n, np.int32)
        np.add.at(hits, tuple(i[inside].T), 1)
        hit = hits >= 5
        walk = np.zeros(self.n, bool)
        if people is not None and people.any() and len(P):
            still = np.zeros(self.n, np.int32)
            m = inside & ~people[v, u]
            np.add.at(still, tuple(i[m].T), 1)
            walk = hit & (still < 5) & ~self.fixed & (self.state <= 0)       # what was solid before is a thing, not a person
        # --- free: every ray through the cell goes on behind it
        q = 4
        small_d = d[:h // q * q, :w // q * q].reshape(h // q, q, w // q, q).min((1, 3))          # 0 where anything is missing
        C = (self.centre.reshape(-1, 3) - T[:3, 3]) @ T[:3, :3]
        cz = C[:, 2]
        see = np.flatnonzero((cz > 60) & (cz < FAR - CELL))
        cu = (C[see, 0] * K[0, 0] / cz[see] + K[0, 2]) / q
        cv = (C[see, 1] * K[1, 1] / cz[see] + K[1, 2]) / q
        inn = (cu >= 0) & (cu < small_d.shape[1]) & (cv >= 0) & (cv < small_d.shape[0])
        see, cu, cv = see[inn], cu[inn].astype(int), cv[inn].astype(int)
        r = np.ceil(0.87 * CELL * K[0, 0] / cz[see] / q).astype(int) + 1
        steps = np.array([4, 5, 6, 8, 10, 13, 17, 23, 32, 45, 64, 90])
        r = np.minimum(np.searchsorted(steps, r), len(steps) - 1)
        free = np.zeros(self.state.size, bool)
        for b in np.unique(r):
            low = cv2.erode(small_d, np.ones((2 * steps[b] + 1,) * 2, np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            s = r == b
            free[see[s]] = low[cv[s], cu[s]] > cz[see[s]] + 25
        free = free.reshape(self.n) & ~hit & ~self.fixed
        before = self.state.copy()
        self.last = (hit & ~walk, free)                          # what this photo itself showed
        self.state[hit] = SOLID
        self.state[free & (before == SOLID)] = WEAK
        self.state[free & (before <= WEAK)] = FREE
        if walk.any():
            self.passing = (walk, before)
        if colour is not None and len(P):
            c = colour[v, u]
            k = np.all((P > KEEP[0]) & (P < KEEP[1]), 1) & (True if people is None else ~people[v, u])
            self.paint(P[k], c[k])
        self.fresh()
        return int(((before == UNKNOWN) & (self.state != UNKNOWN) & self.want).sum())

    def paint(self, P, c):
        """Coloured points for the picture, one per 5 mm; the newest stays. Points in cells that are free now are gone."""
        P, c = np.vstack([P.astype(np.float32), self.points]), np.vstack([c, self.colour])
        key = np.floor((P - LOW) / 5.0).astype(np.int64)
        _, first = np.unique(key @ np.array([1, 4096, 4096 * 4096]), return_index=True)
        P, c = P[first], c[first]
        k = self.look(self.state, P, UNKNOWN) != FREE
        self.points, self.colour = P[k], c[k]

    def known(self):
        return float((self.state[self.want] != UNKNOWN).mean())

    def top(self, path=None, scale=0.5):
        """Picture from above: colour of the highest obstacle, unknown share darker. Right = +X, up = +Y."""
        unknown = ((self.state == UNKNOWN) & self.want).sum(2) / np.maximum(1, self.want.sum(2))
        img = (235 - 185 * unknown[..., None]).repeat(3, -1).astype(np.uint8)
        img = cv2.resize(np.flipud(img.transpose(1, 0, 2)), None, fx=CELL * scale, fy=CELL * scale, interpolation=cv2.INTER_NEAREST)
        px = lambda P: np.column_stack([(P[:, 0] - LOW[0]) * scale, (HIGH[1] - P[:, 1]) * scale]).astype(int)
        if len(self.points):
            o = np.argsort(self.points[:, 2])
            uv = px(self.points[o])
            for a in (0, 1, 2):
                for b in (0, 1, 2):
                    img[np.clip(uv[:, 1] + a, 0, len(img) - 1), np.clip(uv[:, 0] + b, 0, img.shape[1] - 1)] = self.colour[o]
        if path is not None and len(path):
            uv = px(np.asarray(path))
            cv2.polylines(img, [uv.astype(np.int32)], False, (0, 140, 255), 2)
            for p in uv:
                cv2.circle(img, tuple(int(v) for v in p), 5, (0, 90, 255), -1)
        return img


class Planner:
    def __init__(self, cells, arm, webcam, K, size=(1280, 720), seed=None):
        self.c, self.arm, self.webcam, self.lim = cells, arm, webcam, arm.lim
        self.rng = np.random.default_rng(seed)
        u, v = np.meshgrid((np.arange(24) + 0.5) / 24 * size[0], (np.arange(14) + 0.5) / 14 * size[1])
        self.rays = np.column_stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1], np.ones(u.size)])
        self.depths = np.arange(NEAR + 20, FAR - 100, CELL)
        # room (in cells) that one ray stands for at each depth
        self.room = (size[0] / 24 / K[0, 0]) * (size[1] / 14 / K[1, 1]) * self.depths ** 2 * CELL / CELL ** 3

    def free(self, Q):
        """Smallest room left (mm, negative = too close) for every joint position, one column per reason."""
        P, R, part, T = self.arm.spheres(Q)
        L, tip, cam = self.lim, T[:, :3, 3], (T @ self.arm.X[:, 3])[:, :3]
        flange = (T @ np.array([0, 0, -L["tcp"], 1.0]))[:, :3]
        mine = (part == 0) & (np.linalg.norm(P - np.array([0, 0, 135.0]), axis=2) < SHOULDER)
        solid = np.where(mine, 999.0, self.c.look(self.c.to_solid, P, 0.0) - R)
        unknown = np.where(mine, 999.0, self.c.look(self.c.to_unknown, P, 0.0) - R)
        ends = np.stack([tip, flange, cam], 1)
        post = np.hypot(np.hypot(P[..., 0] - self.webcam[0], P[..., 1] - self.webcam[1]), np.maximum(0, P[..., 2] - self.webcam[2]))
        out = np.hypot(P[..., 0], P[..., 1]) > 250
        U, H = P[:, part == 0], P[:, part == 2]            # the hand must not come near its own upper arm
        own = np.linalg.norm(U[:, :, None] - H[:, None], axis=-1).min((1, 2)) - L["arm_r"] - L["hand_r"]
        Q = np.atleast_2d(Q)
        return {"obstacle": solid.min(1) - GAP_SOLID, "unknown": unknown.min(1) - GAP_UNKNOWN,
                "height": ends[..., 2].min(1) - L["clear_z"], "wall": np.minimum(L["wall"] - L["wall_clear"] - ends[..., 0].max(1), (L["wall"] - L["wall_gap"] - P[..., 0] - R).min(1)),
                "user": np.minimum(ends[..., 1].min(1) - L["keep_y"], (P[..., 1] - R).min(1) - (L["keep_y"] - 150)),
                "webcam": (post - R).min(1) - L["webcam_r"] - L["webcam_gap"],
                "table": np.where(out, P[..., 2] - R, 999.0).min(1) - 40.0, "own arm": own - 20.0,
                "joint limit": (L["joint"] - np.abs(Q)).min(1), "wrist": np.abs(Q[:, 4]) - L["j5"]}

    def blocked(self, a, b, again=False):
        """None when the joint move a -> b is free, else the reason. Where the arm stands now it may be a little too close
        already (GAP_START); then the way must not get worse. Never through unknown cells. again: the arm has gone this way before."""
        return self.clear(way(a, b), again)

    def clear(self, path, again=False):
        """The same for a way given as many joint positions (a straight line of the hand)."""
        F = self.free(path)
        for name, room in F.items():
            allow = -GAP_AGAIN if again and name == "obstacle" else 0.0
            if room[0] < 0 and name != "unknown":
                allow = min(allow, room[0] - 1.0)
                if name == "obstacle" and room[0] < GAP_START - GAP_SOLID:
                    return "the arm already stands too close to an obstacle: jog it away first"
            if room.min() < allow:
                return f"{name} ({room.min():.0f} mm)" if name not in ("joint limit", "wrist") else name
        return None

    def gain(self, Q):
        """How many unknown cells each view would show (weighted less where a look did not help before)."""
        _, T = self.arm.frames(Q)
        T = T @ self.arm.X
        out = np.zeros(len(T))
        for n, C in enumerate(T):
            P = C[:3, 3] + (self.rays @ C[:3, :3].T)[:, None] * self.depths[None, :, None]
            s = self.c.look(self.c.state, P, SOLID)
            seen = np.cumsum(s > 0, 1) == 0
            w = seen & (s == UNKNOWN) & (np.cumsum(seen & (s == UNKNOWN), 1) <= 15) & self.c.look(self.c.want, P, False)
            out[n] = (w * self.room * 0.25 ** self.c.look(self.c.tries, P, 0)).sum()
        return out

    def tried(self, q):
        """After the look from q: what it should have shown and is still unknown."""
        _, T = self.arm.frames([q])
        C = T[0] @ self.arm.X
        P = C[:3, 3] + (self.rays @ C[:3, :3].T)[:, None] * self.depths[None, :, None]
        s = self.c.look(self.c.state, P, SOLID)
        i, ok = self.c.index(P[(np.cumsum(s > 0, 1) == 0) & (s == UNKNOWN)])
        m = np.zeros(self.c.n, bool)
        m[tuple(i[ok].T)] = True
        m = maximum_filter(m, 3)                          # the rays are wider apart than the cells
        self.c.tries[m & (self.c.tries < 5)] += 1

    def best(self, q, jvel=10.0, least=400.0, n=1500):
        """(joints, cells it should show) of the best view that can be reached straight from q, or None."""
        q = np.asarray(q, float)
        size = self.rng.choice([0.25, 0.6, 1.0], (n, 1))
        Q = q + self.rng.uniform(-1, 1, (n, 6)) * SPAN * size
        ok = np.min(list(self.free(Q).values()), 0) >= 0
        Q = Q[ok]
        if not len(Q):
            return None
        g = self.gain(Q)
        score = np.where(g >= least, g / (np.abs(Q - q).max(1) / jvel + 5.0), 0)
        for i in np.argsort(-score)[:60]:
            if score[i] <= 0:
                break
            if self.blocked(q, Q[i]) is None:
                return Q[i], float(g[i])
        return None

    def swept(self, a, b):
        return self.around(way(a, b, 5.0))

    def around(self, path):
        """Cells near the way that is still to go, for the watch while moving."""
        P, R, _, _ = self.arm.spheres(path)
        return self.c.near(P.reshape(-1, 3), np.tile(R + WATCH, len(P)))


class Tour:
    """Views in the order they were taken; the arm only goes along ways it has already gone, or to a new view from one of them."""

    def __init__(self, planner, start):
        self.p, self.nodes, self.parent, self.at = planner, [np.asarray(start, float)], [-1], 0
        self.done = set()                                 # nothing more to see from here, as far as we know

    def back(self, i, j):
        """Nodes from i to j along the tree."""
        up = lambda k: [k] + (up(self.parent[k]) if self.parent[k] >= 0 else [])
        a, b = up(i), up(j)
        meet = next(k for k in a if k in b)
        return a[1:a.index(meet) + 1] + b[:b.index(meet)][::-1]

    def next(self, **kw):
        """Joint targets to the next new view: [..., new], or None when there is nothing left."""
        order = [self.at] + [k for k in range(len(self.nodes) - 1, -1, -1) if k != self.at]
        for k in order:
            if k in self.done:
                continue
            hops = self.back(self.at, k)
            q = [self.nodes[self.at]] + [self.nodes[h] for h in hops]
            if any(self.p.blocked(a, b, again=True) for a, b in zip(q, q[1:])):
                continue
            found = self.p.best(self.nodes[k], **kw)
            if found is None:
                self.done.add(k)
                continue
            return hops, k, found
        return None

    def add(self, k, q):
        self.nodes.append(np.asarray(q, float))
        self.parent.append(k)
        self.at = len(self.nodes) - 1
        self.done.clear() if len(self.nodes) % 5 == 0 else None    # new free space may open new views from old places


def seed(cells, arm, session, X):
    """Start the map from a table scan: its photos, and the space the arm moved through between them."""
    photos = []                                           # own reader: build_map.py needs open3d, which the ROS Python does not have
    for d in sorted((session / "snaps").iterdir()):
        pj, fj = json.loads((d / "pose.json").read_text()), json.loads((d / "frames.json").read_text())
        posx = pj.get("posx_arrived") or (pj.get("sweep_marker") or {}).get("posx")
        if posx is not None and not fj.get("missing") and pj.get("still", True):
            A = np.eye(4)
            A[:3, :3], A[:3, 3] = Rotation.from_euler("ZYZ", posx[3:6], degrees=True).as_matrix(), posx[:3]
            photos.append(dict(posx=posx, A=A, K=np.array(fj["color"]["camera_info"]["k"]).reshape(3, 3),
                               depth=cv2.imread(str(d / "depth_aligned.png"), cv2.IMREAD_UNCHANGED), color=cv2.imread(str(d / "color.png")), people=seen_people(d)))
    if len(photos) < 5:
        raise SystemExit(f"{session.name} has too few photos: take a new table scan")
    # the gripper moves with the camera: nothing or too close at the same pixels in most photos (as photo_mosaic.gripper_mask)
    mask = np.mean([p["depth"] < NEAR for p in photos], axis=0) >= 0.6
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((51, 51), np.uint8)) > 0
    ev = [json.loads(x) for x in (session / "sweep_events.jsonl").read_text().splitlines()]
    Q = [e["posj"] for e in ev if e.get("event") == "arrived" and e.get("posj")]
    if len(Q) < 2:
        raise SystemExit(f"{session.name} has no joint positions: take a new table scan")
    for a, b in zip(Q, Q[1:]):
        cells.carve(arm, way(a, b, 4.0))
    at = {tuple(np.round(e["posx"][:3], 1)): e["posj"] for e in ev if e.get("event") == "arrived" and e.get("posj")}
    for p in photos:
        near = min(at, key=lambda k: np.linalg.norm(np.array(k) - p["posx"][:3]))
        body = None
        if np.linalg.norm(np.array(near) - p["posx"][:3]) < 5:
            P, R, _, _ = arm.spheres([at[near]])
            body = (P[0], R)
        cells.add(p["depth"], p["K"], p["A"] @ X, mask, p["color"], body, p["people"])
    cells.forget()
    cells.fresh()
    return mask, photos[0]["K"], Q[-1]


class Run:
    """The real robot. Everything that moves goes through scan_sweep.Robot.move."""

    def __init__(self, args):
        import robot_look as rl
        import scan_sweep as ss
        self.rl, self.ss, self.args = rl, ss, args
        self.look = rl.Look(args.jvel)
        self.robot = self.look.robot
        self.robot.check_ready()
        self.lim = limits()
        self.arm = Arm(self.look.arm.chain, self.look.X, self.lim)
        last = self.arm.frames([[0.0] * 6])[1][0] @ np.linalg.inv(self.arm.tip)
        self.arm.tip = np.linalg.inv(last) @ ss.pose_matrix(self.robot.fkin([0.0] * 6))
        self.cells = Cells(self.lim, self.look.webcam)
        self.mask, self.K, _ = seed(self.cells, self.arm, args.session, self.look.X)
        q = self.robot.posj()
        self.cells.carve(self.arm, [q])
        self.cells.fresh()
        self.plan = Planner(self.cells, self.arm, self.look.webcam, self.K, self.mask.shape[::-1])
        self.tour = Tour(self.plan, q)
        self.log, self.folder = [], None

    def depth(self):
        m = self.look.last.get("d")
        return None if m is None else (m.header.stamp.sec + m.header.stamp.nanosec / 1e9,
                                       cv2.imdecode(np.frombuffer(bytes(m.data)[12:], np.uint8), cv2.IMREAD_UNCHANGED))

    def body(self, q):
        """(points, radii) of the robot itself: what the camera sees there is no obstacle."""
        P, R, _, _ = self.arm.spheres([q])
        return P[0], R

    def people(self, photo):
        return None

    def shoot(self):
        """Photo at rest -> map. Returns how many wanted cells became known."""
        s = self.look.picture()
        if "depth" not in s:
            raise self.ss.Stop("no depth picture")
        depth = cv2.imread(s["depth"], cv2.IMREAD_UNCHANGED)
        if depth is None or depth.shape != self.mask.shape:
            raise self.ss.Stop("the camera runs at another resolution than in the table scan")
        q = self.robot.posj()
        new = self.cells.add(depth, np.array(s["K"]).reshape(3, 3), np.array(s["T_base_camera"]), self.mask, cv2.imread(s["picture"]), self.body(q), self.people(s["picture"]))
        self.plan.tried(q)
        return new

    def watch(self, ahead):
        """Called about 10 times per second while moving: something new near the rest of the way?"""
        last = [0.0, 0]
        c = self.cells
        clear = ahead & (c.state == FREE) & (c.to_solid > 100) & (c.to_unknown > 60)       # surely empty until now

        def see(here):
            got = self.depth()
            if got is None or time.time() - got[0] > 1.0:
                raise self.ss.Stop("the camera picture stopped while moving")
            if got[0] == last[0]:
                return
            last[0] = got[0]
            d = got[1].astype(np.float64)
            d[self.mask] = 0
            d = d[::8, ::8]
            v, u = np.nonzero((d > NEAR) & (d < 1000))
            z = d[v, u]
            T = self.ss.pose_matrix(here) @ self.look.X
            P = np.column_stack([(u * 8 - self.K[0, 2]) * z / self.K[0, 0], (v * 8 - self.K[1, 2]) * z / self.K[1, 1], z]) @ T[:3, :3].T + T[:3, 3]
            P = P[c.look(clear, P, False)]
            if len(P):                                    # the arm itself
                S, R = self.body(self.robot.posj())
                P = P[(np.linalg.norm(P[:, None] - S[None], axis=2) - R).min(1) > 40]
            last[1] = last[1] + 1 if len(P) > 12 else 0
            if last[1] >= 2:                              # two pictures in a row: no camera noise
                self.saw = P                              # fill_photos.py looks at it again
                raise self.ss.Stop("something new is in the way (seen by the camera)")
        return see

    def go(self, q, again=False):
        """One joint move, checked against the newest map right before it."""
        now = self.robot.posj()
        bad = self.plan.blocked(now, q, again)
        if bad:
            raise self.ss.Stop("way not free: " + bad)
        pose = self.robot.fkin(list(map(float, q)))
        mine = self.arm.frames([q])[1][0]
        if max(self.ss.pose_gap(self.ss.matrix_pose(mine), pose)) > 3:                          # mm and deg
            raise self.ss.Stop("the controller and the arm model disagree about the target")
        self.robot.untouched()
        self.robot.check_ready(0.1)
        self.robot.move(pose, 20.0, 10.0, joints=list(map(float, q)), jvel=self.args.jvel, watch=self.watch(self.plan.swept(now, q)))

    def save(self):
        folder, log = self.folder, self.log
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "map.npz", state=self.cells.state, low=LOW, cell=CELL, points=self.cells.points, colour=self.cells.colour,
                            seed=self.args.session.name)
        cams = [(self.arm.frames([q])[1][0] @ self.look.X)[:3, 3] for q in self.tour.nodes]
        cv2.imwrite(str(folder / "top.png"), self.cells.top(cams))
        (folder / "log.jsonl").write_text("".join(json.dumps(x, default=float) + "\n" for x in log))

    def run(self):
        a, t0, why = self.args, time.time(), "done: nothing new can be seen safely"
        self.log, self.folder = [], SCANS / f"{datetime.now():%Y%m%d_%H%M%S}_automap"
        print(f"map known at the start: {self.cells.known():.0%}", flush=True)
        for shot in range(1, a.shots + 1):
            if time.time() - t0 > a.minutes * 60:
                why = "time is up"
                break
            step = self.tour.next(jvel=a.jvel)
            if step is None:
                break
            hops, k, (q, hope) = step
            for h in hops:
                self.go(self.tour.nodes[h], again=True)
                self.tour.at = h
            self.go(q)
            self.tour.add(k, q)
            new = self.shoot()
            self.log.append(dict(shot=shot, t=time.time(), joints=q.tolist(), hoped=hope, new=new, known=self.cells.known()))
            print(f"{shot:3d}  new cells {new:6d} (hoped {hope:6.0f})  known {self.cells.known():.0%}", flush=True)
        else:
            why = "all pictures taken"
        print("going back to the start", flush=True)
        for h in self.tour.back(self.tour.at, 0):
            self.go(self.tour.nodes[h], again=True)
            self.tour.at = h
        print(f"{why}. {len(self.log)} pictures, {(time.time() - t0) / 60:.1f} min, known {self.cells.known():.0%}")

    def halt(self):
        """Stop the arm. Returns what went wrong with that, or None."""
        for left in (2, 1, 0):
            if not self.robot.moving:
                return None
            try:
                self.robot.stop()
                return None
            except Exception as e:
                if left == 0:
                    return f"STOP COMMAND FAILED ({e}): PRESS THE EMERGENCY STOP"


def newest_scan(max_age):
    for s in sorted(SCANS.glob("*_sweep"), reverse=True):
        if (s / "snaps").is_dir() and len(list((s / "snaps").iterdir())) >= 8:
            age = (time.time() - max(f.stat().st_mtime for f in (s / "snaps").iterdir())) / 60
            if age > max_age:
                raise SystemExit(f"the newest table scan ({s.name}) is {age:.0f} min old. Things may have been moved since: "
                                 f"do '테이블 촬영' again, then start this within {max_age:.0f} min")
            return s
    raise SystemExit("no table scan: do '테이블 촬영' first")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="plan the first move only, never move")
    ap.add_argument("--jvel", type=float, default=10.0, help="joint speed (deg/s), at most 15")
    ap.add_argument("--shots", type=int, default=30, help="most pictures")
    ap.add_argument("--minutes", type=float, default=15.0, help="longest time")
    ap.add_argument("--max-age", type=float, default=20.0, help="oldest table scan to start from (min)")
    args = ap.parse_args()
    if not 0 < args.jvel <= 15:
        raise SystemExit("--jvel: 1 to 15")
    args.session = newest_scan(1e9 if args.check else args.max_age)
    import signal

    import rclpy
    from rclpy.signals import SignalHandlerOptions
    sys.path.insert(0, str(HERE))
    from scan_sweep import Stop
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    run = None
    try:
        run = Run(args)
        if args.check:
            step = run.tour.next(jvel=args.jvel)
            print(f"map from {args.session.name}: known {run.cells.known():.0%}")
            print("first view: none can be reached safely" if step is None else
                  f"first view: joints {np.round(step[2][0]).astype(int).tolist()}, should show {step[2][1]:.0f} new cells. Nothing was moved.")
            return 0
        print("로봇이 스스로 여러 번 움직입니다. 비상정지를 손에 들고, 로봇 주변에 사람이 없는지 확인하세요. 끝날 때까지 지켜봐야 합니다.")
        if input("시작하려면 start 를 입력하세요: ").strip() != "start":
            print("시작하지 않았습니다")
            return 0
        run.run()
        return 0
    except (Exception, KeyboardInterrupt) as e:           # whatever it is: first stop the arm, then everything else
        signal.signal(signal.SIGINT, signal.SIG_IGN)      # a second key must not cut off the stop command
        bad = run.halt() if run else None
        why = "stopped by hand" if isinstance(e, KeyboardInterrupt) else str(e)
        print(f"STOPPED: {bad or why}. The arm stays where it is.", flush=True)
        if not isinstance(e, (Stop, KeyboardInterrupt)):
            import traceback
            traceback.print_exc()
        return 1
    finally:
        if run and run.log:
            run.save()
            print(f"map saved: {run.folder}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
