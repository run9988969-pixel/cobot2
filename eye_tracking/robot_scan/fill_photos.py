#!/usr/bin/env python3
"""Photos of what the precise map (fine_map.py) still does not show, one after the other: photo -> map -> obstacles -> way -> photo.

    python3 robot_scan/fill_photos.py                 # calculate only: a preview of angles, way, time. Never moves
    python3 robot_scan/fill_photos.py --go            # drive. A PERSON WITH THE EMERGENCY STOP MUST WATCH

--go, until nothing useful can be reached, --shots or --minutes:
 1. a photo goes into the map of free space at once (auto_map.Cells): free, obstacle or unknown
 2. on this map: the view that shows most of the empty places (<scan>/mosaic/fine/goals.npz) for its time, and a way around the obstacles
 3. each part of the way is a MoveJ; when that is not free, a MoveL; when neither is, another way or another view
 4. nothing left: home. Also on the newest map; when neither move finds a way there, back the way the arm came
The preview is one tour calculated on the scan alone (MoveJ only). The real way differs, because every photo changes the map.

UNKNOWN COUNTS AS AN OBSTACLE, so the arm only goes where a photo already looked through.
The webcam: its place comes from its calibration, and the scan hardly sees that side. So the arm keeps WEBCAM_GAP from it, one
photo looks at it from a distance as soon as that is possible, and when a photo looks through the place where it should be, it was moved: the arm goes home.
Checked twice: the whole arm against that map, table, wall, webcam, box, user's side and itself (auto_map.Planner), then
robot_look.Look.way. While moving: robot state, force, camera. When the camera sees something new on the way, the arm stops and takes
a photo of it: what is there now goes into the map, and the arm goes on around it, ALSO WHEN THE THING MOVES.
People are in almost every photo (people.py finds them): obstacles until the next photo, then forgotten; the arm waits when they block
every way. Someone who is not recognised is a new thing, cleared as soon as a photo looks through its place.
NOT SAFE AGAINST: people and things that come from where the wrist camera does not look, thin cables, glass.

Needs the arm at home and a table scan of the last 20 min. The photos go to scans/<time>_extra/snaps/ and stay on this PC: nothing is
blacked out in them, so they show people. The preview is <scan>/mosaic/fine/shots.json, the way being driven live.json.
"""
import argparse
import heapq
import json
import shutil
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation

import auto_map as am
import people

SHOTS, LEAST = 10, 0.02              # most photos; a photo must show at least this share of the empty places
SHARE = 0.7                          # how much of a place one photo is counted to settle
LOOK_NEAR, LOOK_FAR = 300.0, 1700.0  # mm from the camera to the place
RANGE = np.array([[-100, 100], [-45, 65], [15, 140], [-120, 120], [-135, 135], [-150, 150]], float)      # joint positions that are tried
TURN = 80.0                          # deg: largest joint change in one move
WEBCAM_GAP = 150.0                   # mm between the arm's surface and the webcam with its holder (robot_look.py: 80)
CABLE = 80.0                         # mm: the gripper's cable hangs this far off the arm (besides the 30 that auto_map.py adds)
STOP_TIME, PHOTO_TIME = 1.5, 2.0     # s per move and per photo besides the turning
LINE_SPEED = 80.0                    # mm/s: fastest MoveL
THINK = 12.0                         # s: longest calculation of the next photo while the arm stands still
OPENS = 0.3                          # worth of looking into all unknown space, against all empty places of the picture = 1
THING_CELLS, THING_AWAY, THING_ROUND = 6, 60.0, 140.0      # a new thing: so many cells, so far from known things (mm); doubt so far around it (mm)
STOPS = 10                           # so many times stopped by something new: home (people walk by all the time)
WAIT, WAITS = 3.0, 5                 # people in the way: s until the next look, and how often


class Planner(am.Planner):
    """With the rule of robot_look.py for the box beside the table."""

    def free(self, Q):
        import robot_look as rl
        out = super().free(Q)
        P, R, _, T = self.arm.spheres(Q)
        tip, cam = T[:, :3, 3], (T @ self.arm.X[:, 3])[:, :3]
        ends = np.stack([tip, (T @ np.array([0, 0, -self.lim["tcp"], 1.0]))[:, :3], cam], 1)
        beside = np.where(ends[..., 1] > rl.SIDE_Y, np.minimum(ends[..., 0] - rl.BOX_X, ends[..., 2] - rl.SIDE_Z), 999.0).min(1)
        arm = np.where(P[..., 1] > rl.SIDE_Y, np.minimum(P[..., 0] - rl.BOX_X, P[..., 2] - R - rl.SIDE_FREE), 999.0).min(1)
        out["box"] = np.minimum(beside, arm)
        return out

    def ok(self, Q, chunk=1500):
        return np.concatenate([np.min(list(self.free(q).values()), 0) >= 0 for q in np.array_split(Q, max(1, len(Q) // chunk))])


class Views:
    """How well each camera position shows each empty place."""

    def __init__(self, planner, goals, mask):
        self.p, self.goal, self.weight, self.mask = planner, goals["points"], goals["weight"] / max(goals["weight"].sum(), 1e-9), mask
        P = goals["P"]
        eye = -np.linalg.inv(P[:, :3]) @ P[:, 3]
        self.side = eye - self.goal                              # from here the picture on the screen looks
        self.side /= np.linalg.norm(self.side, axis=1)[:, None]
        # the webcam, its stand and what is around it
        x, y, z = planner.webcam
        web = np.array([[x + r * np.cos(a), y + r * np.sin(a), h] for r in (0, 90, 180) for a in np.arange(0, 6.2, 0.8) for h in np.arange(60, z + 60, 60)])
        self.web = np.r_[np.zeros(len(self.goal), bool), np.ones(len(web), bool)]
        self.cam = np.r_[np.zeros(len(self.goal), bool), np.linalg.norm(web - planner.webcam, axis=1) < 70]      # the webcam itself
        self.goal, self.side = np.r_[self.goal, web], np.r_[self.side, np.zeros(web.shape)]
        self.weight = np.r_[self.weight, np.zeros(len(web))]     # only for the first photo

    def shows(self, Q, hidden=True):
        """(positions, places) 0..1. hidden False: as if nothing were in front."""
        c, K = self.p.c, self.K
        _, T = self.p.arm.frames(Q)
        T = T @ self.p.arm.X
        out = np.zeros((len(T), len(self.goal)), np.float32)
        h, w = self.mask.shape
        for n, C in enumerate(T):
            q = (self.goal - C[:3, 3]) @ C[:3, :3]
            far = np.linalg.norm(q, axis=1)
            i = np.flatnonzero((q[:, 2] > 200) & (far > LOOK_NEAR) & (far < LOOK_FAR))
            u, v = q[i, 0] / q[i, 2] * K[0, 0] + K[0, 2], q[i, 1] / q[i, 2] * K[1, 1] + K[1, 2]
            m = (u > 30) & (u < w - 30) & (v > 30) & (v < h - 30)
            m[m] &= ~self.mask[v[m].astype(int), u[m].astype(int)]
            i = i[m]
            if not len(i):
                continue
            if hidden:
                ray = self.goal[i] - C[:3, 3]
                t = np.linspace(0.05, 1, 28)[None] * np.maximum(0.1, 1 - 120 / far[i])[:, None]    # not the last bit: its distance is a guess
                i = i[~(c.look(c.state, C[:3, 3] + ray[:, None] * t[..., None], am.FREE) > 0).any(1)]
            back = (C[:3, 3] - self.goal[i]) / far[i][:, None]
            turned = np.degrees(np.arccos(np.clip((back * self.side[i]).sum(1), -1, 1)))
            out[n, i] = np.where(self.web[i], 1, np.clip(1.4 - turned / 75, 0.2, 1)) * np.clip(1.4 - far[i] / 2000, 0.5, 1)
        return out


class Roads:
    """Arm positions and the straight joint moves between them that are free."""

    def __init__(self, planner, start, jvel):
        self.p, self.jvel, self.Q, self.to, self.no = planner, jvel, [np.asarray(start, float)], [{}], set()

    def link(self, a, b):
        if b in self.to[a] or (a, b) in self.no:
            return
        d = np.abs(self.Q[a] - self.Q[b]).max()
        if d > TURN or self.p.blocked(self.Q[a], self.Q[b]):
            self.cut(a, b)
        else:
            self.to[a][b] = self.to[b][a] = d / self.jvel + STOP_TIME

    def cut(self, a, b):
        self.no |= {(a, b), (b, a)}
        self.to[a].pop(b, None)
        self.to[b].pop(a, None)

    def add(self, q, near=8):
        self.Q.append(np.asarray(q, float))
        self.to.append({})
        k = len(self.Q) - 1
        for j in np.argsort(np.abs(np.array(self.Q[:-1]) - q).max(1))[:near]:
            self.link(k, int(j))
        return k

    def ways(self, a):
        """Shortest times from a, and where each came from."""
        far, last, heap = {a: 0.0}, {}, [(0.0, a)]
        while heap:
            d, i = heapq.heappop(heap)
            if d > far[i]:
                continue
            for j, t in self.to[i].items():
                if d + t < far.get(j, 1e9):
                    far[j], last[j] = d + t, i
                    heapq.heappush(heap, (d + t, j))
        return far, last


def order(D):
    """Fastest round from 0 through all others and back to 0. D: times."""
    n = len(D)
    best = {(1 << k, k): (D[0][k], None) for k in range(1, n)}
    for size in range(2, n):
        for s in [s for s in range(2, 1 << n, 2) if bin(s).count("1") == size]:
            for k in range(1, n):
                if s >> k & 1:
                    r = s ^ (1 << k)
                    best[s, k] = min((best[r, j][0] + D[j][k], j) for j in range(1, n) if r >> j & 1)
    s, k, out = (1 << n) - 2, None, []
    k = min(range(1, n), key=lambda j: best[s, j][0] + D[j][0])
    while k is not None:
        out.append(k)
        s, k = s ^ (1 << k), best[s, k][1]
    return out[::-1]


def tour(planner, views, start, known, jvel=10.0, seed=1, check=None, tell=print):
    """known: positions of the scan. check(a, b): a second opinion on a move. -> (steps [(joints, shot or None)], shots, seconds) or None"""
    rng = np.random.default_rng(seed)
    # positions with free space all around the arm
    Q = rng.uniform(RANGE[:, 0], RANGE[:, 1], (60000, 6))
    Q = np.r_[known, Q[planner.ok(Q)]] if len(known) else Q[planner.ok(Q)]
    around = lambda q, n, s: np.clip(np.repeat(q, n, 0) + rng.normal(0, 1, (len(q) * n, 6)) * s, RANGE[:, 0], RANGE[:, 1])
    more = around(np.r_[[start], Q][:400], 40, [15, 10, 12, 25, 18, 25])
    Q = np.r_[Q, more[planner.ok(more)]]
    if not len(Q):
        return None
    tell("progress 30")
    S = views.shows(Q)
    top = np.argsort(-(S @ views.weight))[:150]
    more = around(Q[top], 25, [8, 6, 8, 12, 10, 15])
    more = more[planner.ok(more)]
    Q, S = np.r_[Q, more], np.r_[S, views.shows(more)]
    tell(f"{len(Q)} free positions tried")
    tell("progress 55")
    # a net of ways: well spread positions
    roads, pool = Roads(planner, start, jvel), Q[rng.permutation(len(Q))[:3000]]
    gap = np.abs(pool - start).max(1)
    for q in known:
        roads.add(q)
        gap = np.minimum(gap, np.abs(pool - q).max(1))
    for _ in range(min(220, len(pool))):
        k = int(np.argmax(gap))
        roads.add(pool[k])
        gap = np.minimum(gap, np.abs(pool - pool[k]).max(1))
    tell("progress 70")
    # the photos: always the one that adds most
    left, picked, used = views.weight.copy(), [], np.zeros(len(Q), bool)
    sees = S[:, views.web].mean(1)                               # first the webcam: at least half of what is there
    for k in np.argsort(-sees)[:400]:
        if sees[k] < 0.5:
            break
        if used[k]:
            continue
        node = roads.add(Q[k], 14)
        if node in roads.ways(0)[0]:
            used |= np.abs(Q - Q[k]).max(1) < 4
            picked.append((node, S[k], float(S[k] @ left)))
            left = left * (1 - SHARE * S[k])
            break
        used |= np.abs(Q - Q[k]).max(1) < 6
    web = picked[0][0] if picked else None
    while len(picked) < SHOTS and len(picked) < 40:
        g = np.where(used, 0, S @ left)
        k = int(np.argmax(g))
        if g[k] < LEAST:
            break
        node = roads.add(Q[k], 14)
        if node not in roads.ways(0)[0]:                         # free there, but no way to it: also not to its neighbours
            used |= np.abs(Q - Q[k]).max(1) < 6
            continue
        used |= np.abs(Q - Q[k]).max(1) < 4                      # not the same picture twice
        picked.append((node, S[k], float(g[k])))
        left = left * (1 - SHARE * S[k])
    tell("progress 80")
    while picked:
        far = {n: roads.ways(n) for n in [0] + [p[0] for p in picked]}
        lost = [p for p in picked if p[0] not in far[0][0]]
        if lost:
            picked = [p for p in picked if p not in lost]
            continue
        stops = [0] + [p[0] for p in picked]
        if web is not None and web not in stops:                 # its way was refused
            web = None
        turn = [stops[i] for i in order([[far[a][0][b] + (1e6 if a == 0 and web not in (None, b) else 0) for b in stops] for a in stops])] if len(stops) > 2 else stops[1:]
        nodes, here = [0], 0
        for b in turn + [0]:
            leg, k = [], b
            while k != here:
                leg.append(k)
                k = far[here][1][k]
            nodes += leg[::-1]
            here = b
        # leave out what is not needed on the way
        i = 1
        while i < len(nodes) - 1:
            a, k, b = nodes[i - 1:i + 2]
            if k not in turn and a != b and (roads.link(a, b) or b in roads.to[a]) and roads.to[a][b] <= roads.to[a][k] + roads.to[k][b]:
                nodes.pop(i)
            else:
                i += 1
        bad = [(a, b) for a, b in zip(nodes, nodes[1:]) if check and check(roads.Q[a], roads.Q[b])]
        if not bad:
            break
        for a, b in bad:
            roads.cut(a, b)
    if not picked:
        return None
    gain = {p[0]: p for p in picked}
    steps, shots, todo = [], [], list(turn)
    for k in nodes[1:]:
        n = None
        if todo and k == todo[0]:
            todo.pop(0)
            n = len(shots) + 1
            C = planner.arm.frames([roads.Q[k]])[1][0] @ planner.arm.X
            s = gain[k][1] * (views.web if k == web else views.weight)
            shots.append(dict(n=n, joints=roads.Q[k].tolist(), camera=C[:3, 3].tolist(), looks_at=((s @ views.goal) / s.sum()).tolist(), adds=gain[k][2], webcam=k == web))
        steps.append(dict(joints=roads.Q[k].tolist(), shot=n))
    sec = sum(roads.to[a][b] for a, b in zip(nodes, nodes[1:])) + PHOTO_TIME * len(shots)
    return steps, shots, sec, float(1 - left.sum())


def line(arm, a, b, step=(10.0, 2.0)):
    """Joint positions along the straight line of the hand from a to b (MoveL), or None: too long, or b is reached with another arm shape."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    A, B = arm.frames([a, b])[1]
    turn = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()
    n = int(np.ceil(max(np.linalg.norm(B[:3, 3] - A[:3, 3]) / step[0], np.degrees(np.linalg.norm(turn)) / step[1], 1)))
    if n > 80 or np.degrees(np.linalg.norm(turn)) > 90:
        return None
    q, out = a, [a]
    for f in np.linspace(0, 1, n + 1)[1:]:
        p, R, old = A[:3, 3] + (B[:3, 3] - A[:3, 3]) * f, A[:3, :3] @ Rotation.from_rotvec(turn * f).as_matrix(), q
        for _ in range(6):
            T = arm.frames(np.r_[[q], q + np.eye(6) * 0.05])[1]
            gap = lambda M: np.r_[(M[:3, 3] - p) / 5, Rotation.from_matrix(R.T @ M[:3, :3]).as_rotvec() * 57.3]      # 5 mm weigh as much as 1 deg
            e = gap(T[0])
            if np.abs(e).max() < 0.02:
                break
            J = np.stack([(gap(M) - e) / 0.05 for M in T[1:]], 1)
            q = q - np.linalg.lstsq(J, e, rcond=None)[0].clip(-10, 10)
        else:
            return None
        if np.abs(q - old).max() > 6:                             # near a singular place: a joint would race
            return None
        out.append(q)
    return np.array(out) if np.abs(q - b).max() < 1 else None


def spread(Q, have, n):
    """n of Q far from each other and from what is there."""
    out, gap = [], np.abs(Q[:, None] - have[None]).max(2).min(1) if len(Q) else np.zeros(0)
    for _ in range(min(n, len(Q))):
        k = int(np.argmax(gap))
        out.append(Q[k])
        gap = np.minimum(gap, np.abs(Q - Q[k]).max(1))
    return np.array(out).reshape(-1, 6)


class Pool:
    """Arm positions that keep all fixed limits. Which of them are free on the newest map is only a look into the cells."""

    def __init__(self, planner, Q, views):
        self.p = planner
        self.Q, self.at, self.mine = np.zeros((0, 6)), np.zeros((0, 0), np.int32), np.zeros((0, 0), bool)
        self.G, self.used = np.zeros((0, len(views.goal)), np.float32), np.zeros(0, bool)
        self.add(Q, views)

    def add(self, Q, views):
        """-> their numbers in the pool"""
        first = len(self.Q)
        for q in np.array_split(Q, max(1, len(Q) // 1500)):
            q = q[np.min([v for k, v in self.p.free(q).items() if k not in ("obstacle", "unknown")], 0) >= 0]
            if not len(q):
                continue
            P, R, part, _ = self.p.arm.spheres(q)
            i, ok = self.p.c.index(P)
            at = np.where(ok, np.ravel_multi_index(np.moveaxis(np.where(ok[..., None], i, 0), -1, 0), self.p.c.n), -1).astype(np.int32)
            mine = (part == 0) & (np.linalg.norm(P - np.array([0, 0, 135.0]), axis=2) < am.SHOULDER)
            old = len(self.Q) > 0
            self.Q, self.at, self.mine = np.r_[self.Q, q], np.r_[self.at, at] if old else at, np.r_[self.mine, mine] if old else mine
            self.G, self.used, self.R = np.r_[self.G, views.shows(q, False)], np.r_[self.used, np.zeros(len(q), bool)], R
        return np.arange(first, len(self.Q))

    def open(self):
        """The same rule as auto_map.Planner.free for obstacle and unknown."""
        room = lambda field, gap: (np.where(self.mine, 999.0, np.where(self.at < 0, 0.0, field.ravel()[self.at]) - self.R).min(1) >= gap)
        return room(self.p.c.to_solid, am.GAP_SOLID) & room(self.p.c.to_unknown, am.GAP_UNKNOWN)


class Run(am.Run):
    def __init__(self, args):
        super().__init__(args)
        lim, look = self.lim, self.look
        lim["webcam_gap"] = WEBCAM_GAP
        look.box = True                                          # the rules beside the table always hold here
        self.plan = Planner(self.cells, self.arm, look.webcam, self.K, self.mask.shape[::-1])
        self.scan, self.helper, self.crowd = [], None, None
        for line in (args.session / "sweep_events.jsonl").read_text().splitlines():
            e = json.loads(line)
            if e.get("event") == "arrived" and e.get("posj") and "user" not in str(e.get("label")):
                self.scan.append(e["posj"])
        for d in extras(args.session):                           # the space the photos of the round before opened
            for s in sorted((d / "snaps").iterdir()):
                p, f = json.loads((s / "pose.json").read_text()), json.loads((s / "frames.json").read_text())
                self.cells.add(cv2.imread(str(s / "depth_aligned.png"), cv2.IMREAD_UNCHANGED), np.array(f["color"]["camera_info"]["k"]).reshape(3, 3),
                               self.ss.pose_matrix(p["posx_arrived"]) @ look.X, self.mask, None, self.body(p["joints_deg"]), people.read(s))
                self.scan.append(p["joints_deg"])
        self.cells.forget()
        self.cells.fresh()
        self.start = np.array(self.rl.REST, float)
        self.at_home()

    def body(self, q):
        """With the robot's foot and the loose cable on the arm. 2026-12-29 21:32: a photo toward the robot's back showed both, they
        became obstacles beside the arm, and every way was closed. Unknown cells there stay unknown, so still closed."""
        P, R, part, _ = self.arm.spheres([q])
        foot = np.array([[0, 0, z] for z in np.arange(0, 400, 40.0)])
        return np.r_[P[0], foot], np.r_[R + np.where(part == 2, 0, CABLE), np.full(len(foot), 160.0)]

    def people(self, photo):
        self.crowd = self.helper(photo, Path(photo).with_name("eyetrack_people.png")) if self.helper else None
        return self.crowd

    def at_home(self):
        if np.abs(np.array(self.robot.posj()) - self.start).max() > 1.0:
            raise self.ss.Stop("the arm is not at home")

    def calculate(self, folder):
        with np.load(folder / "goals.npz") as f:
            goals = {k: f[k] for k in f}
        views = Views(self.plan, goals, self.mask)
        views.K = self.K
        good = np.array([q for q in self.scan if self.plan.ok(np.array([q]))[0]]).reshape(-1, 6)
        asked = {}

        def check(a, b):
            key = tuple(np.round(np.r_[a, b], 3))
            if key not in asked:
                asked[key] = self.look.way(list(map(float, a)), list(map(float, b)), 200.0)
            return asked[key]
        got = tour(self.plan, views, self.start, good, self.args.jvel, check=check, tell=lambda t: print(t, flush=True))
        (folder / "shots.json").unlink(missing_ok=True)
        if got is None:
            raise self.ss.Stop("no view of the empty places can be reached safely")
        steps, shots, sec, share = got
        ends = [self.start] + [np.array(s["joints"]) for s in steps]
        line = np.concatenate([(self.arm.frames(am.way(a, b, 5.0))[1] @ self.look.X)[:, :3, 3] for a, b in zip(ends, ends[1:])])
        (folder / "shots.json").write_text(json.dumps(dict(session=self.args.session.name, made=time.time(), jvel=self.args.jvel, start=self.start.tolist(),
                                                           seconds=sec, share=share, webcam=self.look.webcam.tolist(), webcam_free=self.lim["webcam_r"] + self.lim["webcam_gap"], rounds=len(extras(self.args.session)), shots=shots, steps=steps, line=line.round().tolist()), indent=1))
        print("photo   J1   J2   J3   J4   J5   J6    camera x    y    z")
        for s in shots:
            print(f"{s['n']:5d} " + " ".join(f"{q:4.0f}" for q in s["joints"]) + "     " + " ".join(f"{c:5.0f}" for c in s["camera"]))
        if not any(s["webcam"] for s in shots):
            print("the webcam can not be seen from a safe place: nothing checks whether it still stands where it was calibrated")
        print(f"plan: {len(shots)} photos, {len(steps)} moves, about {sec:.0f} s. The robot did not move.")

    def keep_photo(self, n):
        """In the form of the scan's own photos, so that build_map.load_photos reads it."""
        s, d = self.shot, self.folder / "snaps" / f"{n:02d}_fill"
        d.mkdir(parents=True)
        cv2.imwrite(str(d / "color.png"), cv2.imread(s["picture"]))
        shutil.copy(s["depth"], d / "depth_aligned.png")
        if self.crowd is not None:
            cv2.imwrite(str(d / "people.png"), self.crowd.astype(np.uint8) * 255)
        now = time.time_ns()
        pose = self.ss.matrix_pose(np.array(s["T_base_camera"]) @ np.linalg.inv(self.look.X))
        (d / "pose.json").write_text(json.dumps(dict(k=n, label=f"fill {n}", body=[x.tolist() for x in self.body(self.robot.posj())], still=True, posx_arrived=[float(v) for v in pose], joints_deg=list(map(float, self.robot.posj())))))
        (d / "frames.json").write_text(json.dumps(dict(color=dict(stamp_ns=now, camera_info=dict(k=s["K"])), depth_aligned=dict(stamp_ns=now))))

    def webcam_gone(self):
        """Does the photo just taken look through the place of the webcam? No depth there (black, thin) says nothing: False."""
        d = cv2.imread(self.shot["depth"], cv2.IMREAD_UNCHANGED)
        K, T = np.array(self.shot["K"]).reshape(3, 3), np.array(self.shot["T_base_camera"])
        q = (self.look.webcam - T[:3, 3]) @ T[:3, :3]
        u, v, r = K[0, 0] * q[0] / q[2] + K[0, 2], K[1, 1] * q[1] / q[2] + K[1, 2], 25 * K[0, 0] / q[2]
        if q[2] < 200 or not (r < u < d.shape[1] - r and r < v < d.shape[0] - r):
            return False
        there = d[int(v - r):int(v + r) + 1, int(u - r):int(u + r) + 1]
        return bool((there > q[2] + 100).mean() > 0.7)

    # ------------------------------------------------- photo by photo ---
    def leg(self, a, b, kind):
        """One move from a to b with everything needed to check and to drive it, or None. J: joint move, L: straight line of the hand."""
        if kind == "J":
            return dict(kind="J", path=am.way(a, b), sec=float(np.abs(np.subtract(b, a)).max()) / self.args.jvel + STOP_TIME)
        path = line(self.arm, a, b)
        if path is None:
            return None
        T = self.arm.frames(path[[0, -1]])[1]
        far, turn = self.ss.pose_gap(self.ss.matrix_pose(T[0]), self.ss.matrix_pose(T[1]))
        # so slow that no joint gets faster than in a joint move
        sec = max(far / LINE_SPEED, turn / self.args.jvel, np.abs(np.diff(path, axis=0)).max() * (len(path) - 1) / self.args.jvel, 0.5)
        return dict(kind="L", path=path, sec=sec + STOP_TIME, lin=max(far / sec, 2.0), ang=max(turn / sec, 1.0))

    def free_leg(self, a, b):
        """MoveJ when its way is free, else MoveL when that is free, else None."""
        for kind in "JL":
            leg = self.leg(a, b, kind)
            if leg is None or self.plan.clear(leg["path"]):
                continue
            # the second opinion, with the controller's own kinematics
            some = leg["path"][[0, -1]] if kind == "J" else leg["path"][np.unique(np.r_[0:len(leg["path"]):6, len(leg["path"]) - 1])]
            if not any(self.look.way(list(map(float, p)), list(map(float, q)), 200.0) for p, q in zip(some, some[1:])):
                return leg
        return None

    def road(self, here, goals, worth, end):
        """Best of the goals for its time and the free legs to it: (index, legs), or None. worth None: all the same (way home)."""
        p, open_ = self.pool, self.pool.open()
        some = p.Q[open_][self.rng.permutation(int(open_.sum()))[:2500]]
        old = np.array([l["path"][0] for l in self.gone] + [self.start])
        N = np.r_[[here], goals, old, spread(some, np.r_[[here], goals[:5], old], 220)]
        D = np.abs(N[:, None] - N[None]).max(2)
        near = np.argsort(np.argsort(D, 1), 1) <= 14
        t = np.where((near | near.T) & (D <= TURN), D / self.args.jvel + STOP_TIME, 0)
        g = np.arange(1, len(goals) + 1)
        t[0, g] = t[g, 0] = np.where(D[0, g] <= TURN, D[0, g] / self.args.jvel + STOP_TIME, 0)
        np.fill_diagonal(t, 0)
        legs = {}
        while time.time() < end:
            far, last = dijkstra(csr_matrix(t), directed=False, indices=0, return_predecessors=True)
            use = np.where(np.isfinite(far[g]), 1 / (far[g] + 1) if worth is None else worth / (far[g] + PHOTO_TIME + 5), 0)
            k = int(np.argmax(use))
            if use[k] <= 0:
                return None
            nodes = [int(g[k])]
            while nodes[-1] != 0:
                nodes.append(int(last[nodes[-1]]))
            nodes = nodes[::-1]
            for a, b in zip(nodes, nodes[1:]):
                if (a, b) not in legs:
                    legs[a, b] = self.free_leg(N[a], N[b])
                    t[a, b] = t[b, a] = legs[a, b]["sec"] if legs[a, b] else 0
                    if legs[a, b] is None:
                        break
                    if legs[a, b]["kind"] == "L":        # slower than thought: is another way better now?
                        break
            if all(legs.get(e) for e in zip(nodes, nodes[1:])):
                return k, [legs[e] for e in zip(nodes, nodes[1:])]
        return None

    def next_view(self, first):
        """(joints, legs) of the photo that shows most for its time on the newest map, or None. first: it must show the webcam."""
        v, p, end = self.views, self.pool, time.time() + (4.0 if first else THINK)
        here = np.array(self.robot.posj())
        k = np.flatnonzero(p.open() & ~p.used)
        rate = (lambda G: G[:, v.web].mean(1) * (G[:, v.cam] > 0).all(1)) if first else (lambda G: G @ self.left)
        k = k[np.argsort(-rate(p.G[k]))[:200]]           # what they would show if nothing were in front
        if not len(k):
            return None
        S = v.shows(p.Q[k])
        best = k[np.argsort(-rate(S))[:20]]
        k = np.r_[k, p.add(np.clip(np.repeat(p.Q[best], 15, 0) + self.rng.normal(0, 1, (len(best) * 15, 6)) * [8, 6, 8, 12, 10, 15], RANGE[:, 0], RANGE[:, 1]), v)]
        k = k[p.open()[k]]
        worth = rate(v.shows(p.Q[k]))
        if not first:                                     # a little for unknown space: it opens ways to places that are closed now
            c = self.cells
            worth = worth + OPENS * self.plan.gain(p.Q[k]) / max(1, int(((c.state == am.UNKNOWN) & c.want).sum()))
        good = worth >= (0.5 if first else LEAST)
        k, worth = k[good], worth[good]
        pick = []
        for i in np.argsort(-worth):
            if all(np.abs(p.Q[k[i]] - p.Q[k[j]]).max() > 5 for j in pick):
                pick.append(i)
            if len(pick) == 40:
                break
        if not pick:
            return None
        got = self.road(here, p.Q[k[pick]], worth[pick], end)
        return got and (p.Q[k[pick[got[0]]]], got[1])

    def drive_leg(self, leg):
        """True: arrived. False: the camera saw something new on the way, the arm stands still."""
        now, q = np.array(self.robot.posj()), leg["path"][-1]
        fresh = time.time() + 3.0                         # the calculation took a while: camera pictures from before it are waiting
        while time.time() < fresh and ((d := self.look.last.get("d")) is None or time.time() - d.header.stamp.sec - d.header.stamp.nanosec / 1e9 > 0.4):
            self.rclpy.spin_once(self.robot.node, timeout_sec=0.05)
        if np.abs(now - leg["path"][0]).max() > 1.0:
            raise self.ss.Stop("way not free: the arm is not where this way starts")
        bad = leg.get("rule", self.plan.clear)(leg["path"])
        if bad:
            raise self.ss.Stop("way not free: " + bad)
        pose = self.robot.fkin(list(map(float, q)))
        if max(self.ss.pose_gap(self.ss.matrix_pose(self.arm.frames([q])[1][0]), pose)) > 3:      # mm and deg
            raise self.ss.Stop("the controller and the arm model disagree about the target")
        self.robot.untouched()
        self.robot.check_ready(0.1)
        self.saw = None
        watch = self.watch(self.plan.around(leg["path"][np.unique(np.r_[0:len(leg["path"]):2, len(leg["path"]) - 1])]))
        try:
            if leg["kind"] == "J":
                self.robot.move(pose, 20.0, 10.0, joints=list(map(float, q)), jvel=self.args.jvel, watch=watch)
            else:
                self.robot.move(pose, leg["lin"], leg["ang"], watch=watch)
        except self.ss.Stop:
            if self.saw is None:
                raise
            bad = self.halt()
            if bad:
                raise self.ss.Stop(bad)
            self.robot.check_ready(1.0)                   # stands still, robot state is fine
            self.gone.append(leg)
            return False
        self.gone.append(leg)
        if np.abs(np.array(self.robot.posj()) - q).max() > 2.0:
            raise self.ss.Stop("the arm reached the place with other joint angles than calculated")
        return True

    def home(self, why):
        """Home on the newest map; when neither MoveJ nor MoveL finds a way, back the way the arm came."""
        print(f"{why}. Going home", flush=True)
        here = np.array(self.robot.posj())
        if np.abs(here - self.start).max() <= 1.0:
            return
        waits = 0
        for _ in range(STOPS):
            got = self.road(np.array(self.robot.posj()), self.start[None], None, time.time() + THINK)
            if not got:
                waits += 1
                if self.wait(waits - 1):
                    continue
                break
            self.show(got[1])
            if all(self.drive_leg(l) for l in got[1]):
                return
            self.snap("stop")
        print("no free way on the map: back the way the arm came", flush=True)
        # The arm was there a moment ago, so what the photos added beside it since is mostly the robot itself. Not checked again
        # against the map; all fixed limits, robot state, force and camera still stop it.
        def fixed(path):
            return next((n for n, room in self.plan.free(path).items() if n not in ("obstacle", "unknown") and room.min() < min(0, room[0] - 1)), None)
        for old in list(self.gone)[::-1]:
            for left in range(STOPS - 1, -1, -1):
                back = self.leg(self.robot.posj(), old["path"][0], old["kind"])
                if back is None:
                    raise self.ss.Stop("way not free: no line back")
                if self.drive_leg(back | dict(rule=fixed)):
                    break
                if not left:
                    raise self.ss.Stop("something new is in the way (seen by the camera)")
                self.snap("stop")

    def doubt(self, before, far):
        """The photo shows a thing where the map was free: it came after the scan. Only its front was seen, so what the scan called free
        beside, behind and under it is unknown again, except what this photo saw to be free and where the arm is and just was."""
        c = self.cells
        hit, free = c.last
        new = hit & (before == am.FREE) & (far > THING_AWAY)
        lab, n = label(new, np.ones((3, 3, 3)))
        size = np.bincount(lab.ravel())
        new = (size[lab] >= THING_CELLS) & (lab > 0)
        if not new.any():
            return False
        near = distance_transform_edt(~new) * am.CELL < THING_ROUND
        under = np.maximum.accumulate(near[:, :, ::-1], 2)[:, :, ::-1]
        beside = (near | under) & ~free & (c.state == am.FREE)
        c.state[beside] = am.UNKNOWN
        c.state[new] = am.WEAK                            # one look through it clears it: maybe a person that was not recognised
        self.things.append((new, beside))
        c.carve(self.arm, [self.robot.posj()])
        c.fresh()
        return True

    def gone_again(self):
        """New things that the last photo looked through: what the scan said about their surroundings holds again."""
        c, left = self.cells, []
        hit, free = c.last
        for new, beside in self.things:
            if (free & new).sum() > 0.5 * new.sum() and (hit & new).sum() < 0.2 * new.sum():
                c.state[((new & (c.state > 0)) | (beside & (c.state == am.UNKNOWN))) & ~hit] = am.FREE
            else:
                left.append((new, beside))
        if len(left) < len(self.things):
            self.things = left
            c.fresh()

    def wait(self, tries):
        """Nothing is free while people stand there: a little later there may be. True: looked again."""
        if self.cells.passing is None or tries >= WAITS:
            return False
        print("people in the way: waiting", flush=True)
        time.sleep(WAIT)
        self.snap("again")
        return True

    def snap(self, what):
        """view: a photo for the picture. Others are only for the map."""
        self.cells.forget()
        self.cells.fresh()
        before, far = self.cells.state.copy(), self.cells.to_solid.copy()
        self.shoot()
        self.gone_again()
        if self.doubt(before, far):
            print("something that was not there in the scan: the space around it counts as unknown again", flush=True)
        if what == "view":
            self.count += 1
            self.keep_photo(self.count)
        depth, K, T = cv2.imread(self.shot["depth"], cv2.IMREAD_UNCHANGED), np.array(self.shot["K"]).reshape(3, 3), np.array(self.shot["T_base_camera"])
        q = (self.views.goal - T[:3, 3]) @ T[:3, :3]
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2], q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]
        i = np.flatnonzero((q[:, 2] > 200) & (u > 5) & (u < depth.shape[1] - 5) & (v > 5) & (v < depth.shape[0] - 5))
        i = i[~self.mask[v[i].astype(int), u[i].astype(int)]]
        d = depth[v[i].astype(int), u[i].astype(int)].astype(float)
        # what the photo really showed: the place itself or behind it / nothing measured / something in front
        walk = np.zeros(len(i), bool) if self.crowd is None else self.crowd[v[i].astype(int), u[i].astype(int)]
        self.left[i] *= np.where(walk, 0.9, np.where(d > q[i, 2] - 150, 0.15, np.where(d == 0, 0.5, 0.6)))      # people: look there again
        self.log.append(dict(photo=self.count, what=what, t=time.time(), joints=list(map(float, self.robot.posj())), known=self.cells.known(), left=float(self.left.sum())))

    def show(self, legs, view=None):
        """For the app: way so far, what comes next."""
        eye = lambda path: (self.arm.frames(path[np.unique(np.r_[0:len(path):4, len(path) - 1])])[1] @ self.look.X)[:, :3, 3]
        if view is not None:
            C = self.arm.frames([view])[1][0] @ self.look.X
            s = self.views.shows(view[None])[0] * (self.left + 1e-6)
            at = (s @ self.views.goal) / s.sum() if s.sum() > 0 else C[:3, 3] + 600 * C[:3, 2]
            self.shots = self.shots[:self.count] + [dict(n=self.count + 1, joints=view.tolist(), camera=C[:3, 3].tolist(), looks_at=at.tolist())]
        way = np.concatenate([eye(l["path"]) for l in self.gone + legs])
        new = self.fine / "live.json.new"
        new.write_text(json.dumps(dict(session=self.args.session.name, most=self.args.shots, done=self.count, shots=self.shots, webcam=self.look.webcam.tolist(),
                                       webcam_free=self.lim["webcam_r"] + self.lim["webcam_gap"], line=way.round().tolist())))
        new.replace(self.fine / "live.json")

    def prepare(self, folder):
        """Everything slow, before the countdown."""
        import rclpy
        with np.load(folder / "goals.npz") as f:
            goals = {k: f[k] for k in f}
        self.rclpy, self.fine, self.rng = rclpy, folder, np.random.default_rng(1)
        self.views = Views(self.plan, goals, self.mask)
        self.views.K = self.K
        self.left = self.views.weight.copy()
        self.gone, self.count, self.shots, self.log, self.saw, self.things = [], 0, [], [], None, []
        self.helper = people.Helper()
        if self.helper.p is None:
            print("people can not be told from things: no model or no .venv-map", flush=True)
        self.pool = Pool(self.plan, np.r_[np.array(self.scan, float).reshape(-1, 6), self.rng.uniform(RANGE[:, 0], RANGE[:, 1], (60000, 6))], self.views)
        near = self.pool.Q[self.pool.open()][:400]
        self.pool.add(np.clip(np.repeat(np.r_[[self.start], near], 30, 0) + self.rng.normal(0, 1, ((len(near) + 1) * 30, 6)) * [15, 10, 12, 25, 18, 25], RANGE[:, 0], RANGE[:, 1]), self.views)
        self.first = self.next_view(True)
        self.asks_webcam = self.first is None             # still to do: when more space is known it may be possible
        if self.asks_webcam:
            print("the webcam can not be seen from a safe place yet: nothing checks whether it still stands where it was calibrated", flush=True)
            self.first = self.next_view(False)
        if self.first is None:
            raise self.ss.Stop("no view of the empty places can be reached safely")

    def drive(self):
        """Photo -> map -> is the way free -> next photo. Every photo is chosen, and its way calculated, on the map with all photos before it."""
        picture = self.look.picture

        def remember():
            self.shot = picture()
            return self.shot
        self.look.picture = remember
        self.folder = am.SCANS / f"{datetime.now():%Y%m%d_%H%M%S}_extra"
        self.folder.mkdir()
        (self.folder / "meta.json").write_text(json.dumps(dict(session=self.args.session.name)))
        t0, stops, waits, why, job, trouble = time.time(), 0, 0, "all photos taken", self.first, None
        try:
            while self.count < self.args.shots:
                if time.time() - t0 > self.args.minutes * 60:
                    why = "time is up"
                    break
                if job is None:
                    think = time.time()
                    job = self.next_view(True) if self.asks_webcam else None
                    self.asks_webcam &= job is None
                    job = job or self.next_view(False)
                    print(f"next view calculated in {time.time() - think:.1f} s", flush=True)
                if job is None and self.wait(waits):
                    waits += 1
                    continue
                if job is None:
                    why = "nothing more can be seen safely: neither MoveJ nor MoveL finds a free way to a useful place"
                    break
                q, legs = job
                job, waits = None, 0
                self.show(legs, q)
                print(f"to photo {self.count + 1}: " + " ".join("Move" + l["kind"] for l in legs), flush=True)
                if not all(self.drive_leg(l) for l in legs):      # all() stops at the first False
                    stops += 1
                    print("the camera saw something new: the arm stopped, one more photo and another way", flush=True)
                    self.snap("stop")                     # also when the thing moved meanwhile: go on with what is there now (user, 2026-12-30)
                    self.show([])
                    if stops >= STOPS:
                        why = trouble = "new things were in the way too often"
                        break
                    continue
                self.pool.used |= np.abs(self.pool.Q - q).max(1) < 4
                self.snap("view")
                print(f"[{self.count}/{self.args.shots}] photo taken, {1 - self.left.sum():.0%} of the empty places looked at", flush=True)
                if self.webcam_gone():
                    why = trouble = "the webcam is not where it was calibrated"
                    break
            self.home(why)
        finally:
            (self.folder / "log.json").write_text(json.dumps(dict(photos=self.log, legs=[l["kind"] for l in self.gone]), default=float))
        self.at_home()
        if trouble:
            raise self.ss.Stop(trouble + ". The arm went home; the photos taken so far are kept")
        print(f"done: {self.count} photos in {self.folder}, {time.time() - t0:.0f} s, " + ", ".join(f"Move{k} {sum(l['kind'] == k for l in self.gone)}" for k in "JL"), flush=True)


def extras(session):
    return [d for d in sorted(am.SCANS.glob("*_extra")) if (d / "snaps").is_dir() and (d / "meta.json").is_file()
            and json.loads((d / "meta.json").read_text()).get("session") == session.name]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="drive, photo by photo (default: only calculate a preview)")
    ap.add_argument("--jvel", type=float, default=10.0, help="joint speed (deg/s), at most 15")
    ap.add_argument("--shots", type=int, default=SHOTS, help="--go: most photos")
    ap.add_argument("--minutes", type=float, default=8.0, help="--go: no new photo after this time")
    ap.add_argument("--max-age", type=float, default=20.0, help="--go: oldest table scan (min)")
    ap.add_argument("--countdown", type=int, default=5, help="--go: seconds before the first move")
    args = ap.parse_args()
    if not 0 < args.jvel <= 15:
        ap.error("--jvel: 1 to 15")
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from scan_sweep import Stop
    run = None
    try:
        try:
            args.session = am.newest_scan(args.max_age if args.go else 1e9)
        except SystemExit as e:
            raise Stop(str(e))
        folder = args.session / "mosaic" / "fine"
        if not (folder / "goals.npz").is_file():
            raise Stop("no precise map of the newest scan: make it first")
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        run = Run(args)
        if not args.go:
            run.calculate(folder)
            return 0
        run.prepare(folder)
        for k in range(args.countdown, 0, -1):
            print(f"moving in {k} s", flush=True)
            time.sleep(1)
        run.at_home()
        run.drive()
        return 0
    except (Exception, KeyboardInterrupt) as e:                  # whatever it is: first stop the arm, then everything else
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        bad = run.halt() if run else None
        print(f"STOP: {bad or ('stopped by hand' if isinstance(e, KeyboardInterrupt) else e)}", flush=True)
        if not isinstance(e, (Stop, KeyboardInterrupt)):
            import traceback
            traceback.print_exc()
        return 1
    finally:
        if run and run.helper:
            run.helper.close()


if __name__ == "__main__":
    sys.exit(main())
