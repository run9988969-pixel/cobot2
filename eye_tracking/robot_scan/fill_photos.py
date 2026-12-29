#!/usr/bin/env python3
"""Photos of what the precise map (fine_map.py) still does not show: which camera angles are needed, and one tour through all of them.

    python3 robot_scan/fill_photos.py                 # calculate only: angles, way, time. Never moves
    python3 robot_scan/fill_photos.py --go            # drive the calculated tour. A PERSON WITH THE EMERGENCY STOP MUST WATCH

 1. The empty places of the picture come from <scan>/mosaic/fine/goals.npz.
 2. Many arm positions are tried; the few that together show most of the empty places are kept.
 3. Between them: ways through positions that are free, in the order that takes the least time, from home to home.
The webcam: its place comes from its calibration, and the scan hardly sees that side. So the arm keeps WEBCAM_GAP from it, the first
photo looks at it from a distance (what is seen there, stand or cable, is an obstacle from then on), and when the photo looks
through the place where it should be, it was moved: the arm goes home. If it can not be seen, the plan says so.
The map of free space is that of auto_map.py: UNKNOWN COUNTS AS AN OBSTACLE, so the arm only goes where the scan already looked
through. What cannot be reached like that is left out. New photos open more space: calculate again for a second round.
Checked twice: the whole arm against that map, table, wall, webcam, box, user's side and itself (auto_map.Planner), then every part
of the way with robot_look.Look.way. With --go again right before each move, and while moving: robot state, force, camera.
NOT SAFE AGAINST: people and things that come from where the wrist camera does not look, thin cables, glass.

Needs the arm at home. The plan is <scan>/mosaic/fine/shots.json, the photos go to scans/<time>_extra/snaps/ and stay on this PC:
nothing is blacked out in them, so they may show people.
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

import auto_map as am

SHOTS, LEAST = 10, 0.02              # most photos; a photo must show at least this share of the empty places
SHARE = 0.7                          # how much of a place one photo is counted to settle
LOOK_NEAR, LOOK_FAR = 300.0, 1700.0  # mm from the camera to the place
RANGE = np.array([[-100, 100], [-45, 65], [15, 140], [-120, 120], [-135, 135], [-150, 150]], float)      # joint positions that are tried
TURN = 80.0                          # deg: largest joint change in one move
WEBCAM_GAP = 150.0                   # mm between the arm's surface and the webcam with its holder (robot_look.py: 80)
CABLE = 80.0                         # mm: the gripper's cable hangs this far off the arm (besides the 30 that auto_map.py adds)
STOP_TIME, PHOTO_TIME = 1.5, 2.0     # s per move and per photo besides the turning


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
        self.goal, self.side = np.r_[self.goal, web], np.r_[self.side, np.zeros(web.shape)]
        self.weight = np.r_[self.weight, np.zeros(len(web))]     # only for the first photo

    def shows(self, Q):
        """(positions, places) 0..1"""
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
            ray = self.goal[i] - C[:3, 3]
            t = np.linspace(0.05, 1, 28)[None] * np.maximum(0.1, 1 - 120 / far[i])[:, None]        # not the last bit: its distance is a guess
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


class Run(am.Run):
    def __init__(self, args):
        super().__init__(args)
        lim, look = self.lim, self.look
        lim["webcam_gap"] = WEBCAM_GAP
        look.box = True                                          # the rules beside the table always hold here
        self.plan = Planner(self.cells, self.arm, look.webcam, self.K, self.mask.shape[::-1])
        self.scan = []
        for line in (args.session / "sweep_events.jsonl").read_text().splitlines():
            e = json.loads(line)
            if e.get("event") == "arrived" and e.get("posj") and "user" not in str(e.get("label")):
                self.scan.append(e["posj"])
        for d in extras(args.session):                           # the space the photos of the round before opened
            for s in sorted((d / "snaps").iterdir()):
                p, f = json.loads((s / "pose.json").read_text()), json.loads((s / "frames.json").read_text())
                self.cells.add(cv2.imread(str(s / "depth_aligned.png"), cv2.IMREAD_UNCHANGED), np.array(f["color"]["camera_info"]["k"]).reshape(3, 3),
                               self.ss.pose_matrix(p["posx_arrived"]) @ look.X, self.mask, None, self.body(p["joints_deg"]))
                self.scan.append(p["joints_deg"])
        self.start = np.array(self.rl.REST, float)
        self.at_home()

    def body(self, q):
        """With the robot's foot and the loose cable on the arm. 2026-12-29 21:32: a photo toward the robot's back showed both, they
        became obstacles beside the arm, and every way was closed. Unknown cells there stay unknown, so still closed."""
        P, R, part, _ = self.arm.spheres([q])
        foot = np.array([[0, 0, z] for z in np.arange(0, 400, 40.0)])
        return np.r_[P[0], foot], np.r_[R + np.where(part == 2, 0, CABLE), np.full(len(foot), 160.0)]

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

    def home_again(self, gone, why):
        print(f"{why}. Going back the same way", flush=True)
        # The arm came this way a moment ago, so what the photos added beside it since is mostly the robot itself. Not checked again
        # against the map; all fixed limits, robot state, force and camera still stop it.
        blocked = self.plan.blocked
        fixed = lambda a, b, again=False: next((n for n, room in self.plan.free(am.way(a, b)).items() if n not in ("obstacle", "unknown") and room.min() < min(0, room[0] - 1)), None)
        self.plan.blocked = fixed
        try:
            for h in gone[-2::-1]:
                self.go(h, again=True)
        finally:
            self.plan.blocked = blocked

    def drive(self, plan):
        picture = self.look.picture

        def remember():
            self.shot = picture()
            return self.shot
        self.look.picture = remember
        self.folder = am.SCANS / f"{datetime.now():%Y%m%d_%H%M%S}_extra"
        self.folder.mkdir()
        (self.folder / "meta.json").write_text(json.dumps(dict(session=self.args.session.name, plan=plan["made"])))
        gone, total = [self.start], len(plan["shots"])
        for s in plan["steps"]:
            q = np.array(s["joints"])
            now = self.robot.posj()
            bad = self.plan.blocked(now, q) or self.look.way(now, list(map(float, q)), 200.0)
            if bad:                                              # a new photo showed something there: back the way it came
                self.home_again(gone, f"way not free any more: {bad}")
                raise self.ss.Stop("a photo showed something in the way. The arm went home; the photos taken so far are kept")
            self.go(q)
            gone.append(q)
            if s["shot"]:
                self.shoot()
                self.keep_photo(s["shot"])
                print(f"[{s['shot']}/{total}] photo taken", flush=True)
                if plan["shots"][s["shot"] - 1]["webcam"] and self.webcam_gone():
                    self.home_again(gone, "the webcam is not where it was calibrated")
                    raise self.ss.Stop("the webcam is not where it was calibrated. The arm went home")
        self.at_home()
        print(f"done: {total} photos in {self.folder}", flush=True)


def extras(session):
    return [d for d in sorted(am.SCANS.glob("*_extra")) if (d / "snaps").is_dir() and (d / "meta.json").is_file()
            and json.loads((d / "meta.json").read_text()).get("session") == session.name]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="drive the calculated tour (default: only calculate)")
    ap.add_argument("--jvel", type=float, default=10.0, help="joint speed (deg/s), at most 15")
    ap.add_argument("--max-age", type=float, default=20.0, help="--go: oldest table scan and oldest plan (min)")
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
        plan = None
        if args.go:
            plan = json.loads((folder / "shots.json").read_text()) if (folder / "shots.json").is_file() else {}
            if plan.get("session") != args.session.name or time.time() - plan["made"] > args.max_age * 60 or plan["rounds"] != len(extras(args.session)):
                raise Stop("the plan is old: calculate again")
            args.jvel = plan["jvel"]
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        run = Run(args)
        if not args.go:
            run.calculate(folder)
            return 0
        for k in range(args.countdown, 0, -1):
            print(f"moving in {k} s", flush=True)
            time.sleep(1)
        run.at_home()
        run.drive(plan)
        return 0
    except (Exception, KeyboardInterrupt) as e:                  # whatever it is: first stop the arm, then everything else
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        bad = run.halt() if run else None
        print(f"STOP: {bad or ('stopped by hand' if isinstance(e, KeyboardInterrupt) else e)}", flush=True)
        if not isinstance(e, (Stop, KeyboardInterrupt)):
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
