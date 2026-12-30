#!/usr/bin/env python3
"""The finer screen picture: scene_map.py with real photos laid on the surroundings too, made from the video of the scan.

    .venv-map/bin/python robot_scan/fine_map.py [SESSION]        # default: the newest scan with a finished mosaic and a recording

FOR LOOKING ONLY, like scene_map.py. The robot does not move: everything comes from the recording (bag/) of the calibration scan.
 1. all depth frames of the recording on top of each other -> the shape of the surroundings (5 mm cells, seen at least 3 times)
 2. for every pixel of the screen the photo or video frame that shows this place best -> its colour
 3. where no picture fits: the points of the video
Frames from "look user" on are not used: a person stands there. scene_map.keep() cuts the places where people sit. That is a
rule about places. People in the photos and frames themselves are found and left out (people.py), but not every hand or leg:
look at the picture before showing it to anyone else.
Photos that fill_photos.py took for this scan (scans/*_extra with this scan in meta.json) are used too.
Writes <session>/mosaic/fine/scene.png, scene.json and goals.npz (the places that are still empty, for fill_photos.py); the plain
picture stays. Prints "progress N" for gaze_app.py.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import build_map as bm
import people
import scene_map as sm

CELL, LEAST = 5.0, 3                     # mm; a cell needs this many measurements
EVERY = 4                                # use every n-th depth frame for the shape, every 5th of those for colour
CALM = 12.0                              # deg/s: faster frames are too blurred for colour
W, H = sm.W, sm.H


class Video:
    """The frames of the recording with the camera pose of each."""

    def __init__(self, session, more=()):
        self.b = b = bm.read_bag(session)
        if not b["depth_raw"] or not b["color"] or b["T_color_depth"] is None or b["info_raw"] is None:
            raise SystemExit("STOP: this scan has no usable recording")
        self.X, _ = sm.camera_mount(session)
        self.photos = [p for p in bm.load_photos(session) if not p["label"].startswith("look user") and p["still"] and p["depth"] is not None and p["color"] is not None]
        if len(self.photos) < 5:
            raise SystemExit("STOP: too few photos in this scan")
        self.tf = bm.TfLookup(b["tf"], b["tf_static"])
        names = {t.child_frame_id for m in b["tf"] + b["tf_static"] for t in m.transforms}
        self.tool = next(n for n in ("tool0", "link_6") if n in names)
        self.extra = [p for d in more for p in bm.load_photos(d) if p["depth"] is not None and p["color"] is not None]
        self.crowd = {}
        try:
            self.find = people.Finder()
        except Exception as e:
            self.find = None
            print(f"people stay in the picture: {e}", flush=True)
        for d in (session, *more):
            for p in self.photos if d == session else self.extra:
                f = d / "snaps" / p["name"]
                if p["people"] is None and self.find and f.is_dir():
                    p["people"] = self.find(p["color"])
                    cv2.imwrite(str(f / "people.png"), p["people"].astype(np.uint8) * 255)       # for the map of free space too
        # tool -> TCP from the photos, where both the TF and the robot's own TCP pose are known
        T = [np.linalg.inv(self.tf.T("base_link", self.tool, p["stamp"])) @ p["A"] for p in self.photos]
        self.tcp = np.eye(4)
        self.tcp[:3, 3] = np.mean([t[:3, 3] for t in T], 0)
        self.tcp[:3, :3] = Rotation.from_matrix([t[:3, :3] for t in T]).mean().as_matrix()
        self.Kd, self.Kc, self.Tcd = np.array(b["info_raw"].k).reshape(3, 3), self.photos[0]["K"], b["T_color_depth"]
        moves = [json.loads(line) for line in (session / "sweep_events.jsonl").open()]
        moves = [e for e in moves if e.get("event") == "move_start"]
        start = moves[0]["t_ns"]
        end = next((e["t_ns"] for e in moves if str(e.get("label")).startswith("look user")), max(p["stamp"] for p in self.photos))
        self.color_t = np.array(sorted(b["color"]))
        t = np.array(sorted(b["depth_raw"]))
        self.t = t[(t > start) & (t < end)][::EVERY]
        near = [p["depth_raw"] < 280 for p in self.photos if p["depth_raw"] is not None]
        m = np.mean(near, 0) >= 0.6 if near else np.zeros((720, 1280), bool)
        self.hand = cv2.dilate(m.astype(np.uint8), np.ones((41, 41))) > 0          # the gripper in the depth picture
        self.speed = np.array([self.turning(x) for x in self.t])

    def pose(self, t):
        return self.tf.T("base_link", self.tool, t) @ self.tcp @ self.X

    def turning(self, t):
        a, b = (self.tf.T("base_link", self.tool, t + d)[:3, :3] for d in (-50_000_000, 50_000_000))
        return np.degrees(np.linalg.norm(Rotation.from_matrix(a.T @ b).as_rotvec())) * 10

    def depth(self, t):
        return bm.decode_depth(self.b["depth_raw"][t]).astype(np.float32)

    def color(self, t):
        return bm.decode_color(self.b["color"][self.color_t[np.argmin(abs(self.color_t - t))]])

    def people(self, t):
        """Pixels of the video frame with people, or None."""
        if self.find is None:
            return None
        if t not in self.crowd:
            self.crowd[t] = np.packbits(self.find(self.color(t)))
        return np.unpackbits(self.crowd[t], count=720 * 1280).reshape(720, 1280) > 0

    def cloud(self, t, step=2):
        """(points in the base frame, colours, distances) of one frame"""
        z, c, K = self.depth(t), self.color(t), self.Kd
        z[self.hand] = 0
        ok = (z > 280) & (z < 2600) & (cv2.morphologyEx(z, cv2.MORPH_GRADIENT, np.ones((5, 5))) < 0.04 * z + 15)
        v, u = np.nonzero(ok[::step, ::step])
        v, u = v * step, u * step
        q = z[v, u].astype(float)
        p = np.stack([(u - K[0, 2]) / K[0, 0] * q, (v - K[1, 2]) / K[1, 1] * q, q], 1) @ self.Tcd[:3, :3].T + self.Tcd[:3, 3]
        uv = p @ self.Kc.T
        a, b = (uv[:, :2] / uv[:, 2:]).round().astype(int).T
        g = (a >= 0) & (a < c.shape[1]) & (b >= 0) & (b < c.shape[0])
        walk = self.people(t)
        if walk is not None:
            g[g] &= ~walk[b[g], a[g]]
        A = self.pose(t)
        return p[g] @ A[:3, :3].T + A[:3, 3], c[b[g], a[g]], q[g]


def stacked(video, wall_x, tell):
    """All frames on one another -> (points, colours). In bundles, so that memory stays small."""
    keys, sums = np.zeros(0, np.int64), np.zeros((0, 8))         # sums: weight, w*xyz, w*bgr, count
    n = 25
    for k in range(0, len(video.t), n):
        part = []
        for t, v in zip(video.t[k:k + n], video.speed[k:k + n]):
            p, c, z = video.cloud(t)
            m = sm.keep(p, wall_x) & (np.abs(p) < 9000).all(1)
            w = 1 / (1 + (v / 4) ** 2) / z[m] ** 2               # calm and near counts more
            part.append((p[m], c[m], w))
        p, c, w = (np.concatenate([x[i] for x in part]) for i in range(3))
        q = np.round(p / CELL).astype(np.int64) + 4000
        u, at = np.unique(q[:, 0] * 10 ** 8 + q[:, 1] * 10 ** 4 + q[:, 2], return_inverse=True)
        s = np.stack([np.bincount(at, x, len(u)) for x in (w, *(w * p.T), *(w * c.T), np.ones(len(w)))], 1)
        both, at = np.unique(np.r_[keys, u], return_inverse=True)
        new = np.zeros((len(both), 8))
        np.add.at(new, at, np.r_[sums, s])
        keys, sums = both, new
        tell(15 + 45 * min(1, (k + n) / len(video.t)))
    s = sums[sums[:, 7] >= LEAST]
    pts, col = s[:, 1:4] / s[:, :1], np.clip(s[:, 4:7] / s[:, :1], 0, 255).astype(np.uint8)
    if video.extra:                                              # taken at rest: one look is enough
        mask = sm.gripper_mask(video.photos, 280.0)
        got = [sm.photo_cloud(p, video.X, mask) for p in video.extra]
        p, c = np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])
        m = sm.keep(p, wall_x) & (np.abs(p) < 9000).all(1)
        _, i = np.unique(np.round(p[m] / CELL).astype(np.int32), axis=0, return_index=True)
        pts, col = np.r_[pts, p[m][i]], np.r_[col, c[m][i]]
    return pts, col


def surface(points, wall_x):
    """The shape as seen from the drawing camera: (row, column, place in space, guessed) of every pixel that has one."""
    uv, z = sm.project(sm.P, points)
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
    n, lab, st, _ = cv2.connectedComponentsWithStats((~near).astype(np.uint8))            # small holes inside are closed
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
    p = (np.linalg.inv(sm.P[:, :3]) @ (np.stack([u * z, v * z, z]) - sm.P[:, 3:4])).T
    k = sm.keep(p, wall_x)
    return v[k], u[k], p[k], (ok & ~have)[v[k], u[k]]


def coloured(video, v, u, p, guess, tell):
    """For every pixel the picture that shows its place best: near, from a similar side, calm. -> (picture, where)"""
    mask = sm.gripper_mask(video.photos, 280.0)
    views = [(q["A"] @ video.X, q, None, 0.0) for q in video.photos + video.extra]
    views += [(video.pose(t), None, t, s) for t, s in list(zip(video.t, video.speed))[::5] if s <= CALM]
    look = sm.EYE - p
    look /= np.linalg.norm(look, axis=1)[:, None]
    best, out, src = np.full((H, W), 1e9, np.float32), np.zeros((H, W, 3), np.uint8), np.zeros((H, W), bool)
    K = video.Kc
    for n, (C, photo, t, speed) in enumerate(views):
        tell(62 + 30 * n / len(views))
        q = (p - C[:3, 3]) @ C[:3, :3]
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2], q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]
        g = (q[:, 2] > 250) & (a > 12) & (a < 1268) & (b > 12) & (b < 708)
        g[g] &= ~mask[b[g].astype(int), a[g].astype(int)]
        walk = photo["people"] if photo is not None else video.people(t)
        if walk is not None:
            g[g] &= ~walk[b[g].astype(int), a[g].astype(int)]
        i = np.flatnonzero(g)
        if len(i) < 500:
            continue
        # what this picture measured there: something in front hides the place; far behind it = the shape is wrong there
        if photo is not None:
            d, r, k = photo["depth"].astype(np.float32), q[i], K
        else:
            d, r, k = video.depth(t), (q[i] - video.Tcd[:3, 3]) @ video.Tcd[:3, :3], video.Kd
        x, y = r[:, 0] / r[:, 2] * k[0, 0] + k[0, 2], r[:, 1] / r[:, 2] * k[1, 1] + k[1, 2]
        m = (r[:, 2] > 200) & (x >= 0) & (x < d.shape[1] - 1) & (y >= 0) & (y < d.shape[0] - 1)
        far = np.zeros(len(i))
        far[m] = d[y[m].astype(int), x[m].astype(int)]
        hidden, wrong = r[:, 2] - far > 0.03 * r[:, 2] + 20, (far - r[:, 2] > 0.06 * r[:, 2] + 60) & ~guess[i]
        i = i[~((far > 0) & (hidden | wrong))]
        if len(i) < 500:
            continue
        way = C[:3, 3] - p[i]
        dist = np.linalg.norm(way, axis=1)
        side = np.degrees(np.arccos(np.clip((way / dist[:, None] * look[i]).sum(1), -1, 1)))
        s = np.full((H, W), 9.0, np.float32)
        s[v[i], u[i]] = dist / 800 + side / 35 + speed / 10 + (0 if photo is not None else 0.25)
        s = cv2.blur(s, (25, 25))                                # larger patches from one picture
        here = np.zeros((H, W), bool)
        here[v[i], u[i]] = True
        up = here & (s < best)
        if up.sum() < 300:
            continue
        mx, my = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        mx[v[i], u[i]], my[v[i], u[i]] = a[i], b[i]
        im = cv2.remap(photo["color"] if photo is not None else video.color(t), mx, my, cv2.INTER_LINEAR)
        both = here & src
        gain = np.clip(np.median(out[both].mean(1)) / max(np.median(im[both].mean(1)), 8), 0.8, 1.25) if both.sum() > 2000 else 1.0
        out[up], best[up] = np.clip(im[up] * gain, 0, 255), s[up]
        src |= up
    return out, src


def goals(have, pts, wall_x, block=20):
    """The empty parts of the screen as places in space: (points, weights). How far away they are is a guess from what is beside them."""
    uv, z = sm.project(sm.P, pts)
    ok = (z > 150) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    D = np.full(H * W, np.inf)
    np.minimum.at(D, uv[ok].astype(int) @ [1, W], z[ok])
    D = D.reshape(H, W)
    away, lab = cv2.distanceTransformWithLabels((~np.isfinite(D)).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    near = np.zeros(lab.max() + 1)
    near[lab[np.isfinite(D)]] = D[np.isfinite(D)]
    v, u = np.mgrid[block // 2:H:block, block // 2:W:block]
    empty = 1 - cv2.resize(have.astype(np.float32), (W // block, H // block), interpolation=cv2.INTER_AREA)
    m = (empty > 0.5) & (v < 740)                                # lower down the app's own fields cover the picture
    u, v, w, far, z = u[m], v[m], empty[m], away[v[m], u[m]], near[lab[v[m], u[m]]]
    p = (np.linalg.inv(sm.P[:, :3]) @ (np.stack([u * z, v * z, z]) - sm.P[:, 3:4])).T
    k = sm.keep(p, wall_x)
    return p[k], (w * np.exp(-far / 200.0))[k]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <session>/mosaic/fine")
    a = ap.parse_args()
    s = a.session or next((d for d in sorted(sm.SCANS.glob("*_sweep"), reverse=True) if (d / "mosaic/table_raw.png").is_file() and any((d / "bag").glob("*.mcap"))), None)
    if s is None:
        ap.error("no scan with a finished mosaic and a recording")
    t0 = time.time()

    def tell(x):
        print(f"progress {int(x)}", flush=True)
    tell(2)
    wall_x = (json.loads((s / "mosaic/mosaic.json").read_text()).get("wall") or {}).get("x_mm", 927.0)
    more = [d for d in sorted(sm.SCANS.glob("*_extra")) if (d / "meta.json").is_file() and json.loads((d / "meta.json").read_text()).get("session") == s.name]
    video = Video(s, more)
    print(f"{len(video.t)} depth frames of {s.name}, read in {time.time() - t0:.0f} s", flush=True)
    tell(15)
    pts, col = stacked(video, wall_x, tell)
    print(f"{len(pts)} cells, {time.time() - t0:.0f} s", flush=True)
    pic, where = coloured(video, *surface(pts, wall_x), tell)
    print(f"photos laid on {where.mean():.0%} of the screen, {time.time() - t0:.0f} s", flush=True)
    tell(93)
    out = a.out or s / "mosaic" / "fine"
    have = sm.make(s, more, out, base=(pic, where), points=(pts, col, np.full(len(pts), 6.0)))
    p, w = goals(have, pts, wall_x)
    np.savez(out / "goals.npz", points=p, weight=w, P=sm.P)
    tell(100)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
