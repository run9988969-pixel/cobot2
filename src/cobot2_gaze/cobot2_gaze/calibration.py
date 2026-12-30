"""사람별 시선 보정. 로봇 카메라 렌즈를 본 기록으로 웹캠 방향을 로봇 방향으로 돌리고, 확정한 물체로 계속 다듬는다.

 1. 렌즈를 본 기록(웹캠의 시선 방향, 눈에서 렌즈까지의 실제 방향)으로 회전을 구한다.
 2. 렌즈를 볼 때와 물건을 볼 때는 사람마다 1~3도 다르다. 이 차이(shift)를 미리 알고 있으면 더한다.
 3. 확정한 물체를 기록에 더해, 쓸수록 정확해진다.

숫자만 저장한다. 파일 위치는 data_store.py가 정한다.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data_store import fits
from .gaze_geometry import angle, vec

SOFT = 100.0             # how carefully the stretch is used (larger = weaker)
ENOUGH = 8               # real places needed before a stretch is tried
LENS = 0.1               # weight of a lens look while the shift is unknown (a real place: 1)
LENS_ODD = 3.0           # one lens look this far off the others: looked somewhere else (deg)
LEARN_MAX = 6.0          # a confirmed place further off than this is not used: probably looked elsewhere (deg)
SHIFT_LEAST = 6          # confirmed places needed to work out the shift of a new person
KEEP = 40                # newest confirmed places that are used



def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def to_angles(v):
    """Robot-frame direction -> sideways, up (deg)."""
    return np.degrees([np.arctan2(v[0], v[1]), np.arctan2(v[2], np.hypot(v[0], v[1]))])


def to_way(a):
    s, u = np.radians(a)
    return np.array([np.sin(s) * np.cos(u), np.cos(s) * np.cos(u), np.sin(u)])


def solve(ways, truth, weights, stretch):
    """Rotation, and with stretch a little scaling sideways and up."""
    ways, truth, weights = np.asarray(ways), np.asarray(truth), np.asarray(weights, float)
    u, _, vt = np.linalg.svd((truth * weights[:, None]).T @ ways)
    turn = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    seen = np.array([to_angles(turn @ w) for w in ways])
    middle, more = np.average(seen, axis=0, weights=weights), np.zeros((3, 2))
    if stretch:
        A = np.c_[np.ones(len(seen)), seen - middle]
        left, heavy = np.array([to_angles(t) for t in truth]) - seen, (A * weights[:, None]).T
        more = np.linalg.solve(heavy @ A + np.diag([1e-6, SOFT, SOFT]), heavy @ left)
    return dict(turn=turn.tolist(), middle=middle.tolist(), more=more.tolist())


def apply(model, way):
    """Webcam-frame gaze direction -> robot-frame direction."""
    a = to_angles(np.array(model["turn"]) @ np.asarray(way))
    return to_way(a + np.r_[1, a - model["middle"]] @ np.array(model["more"]))


def left_out(ways, truth, weights, stretch):
    """Error (deg) of every look, predicted from the others."""
    return [angle(apply(solve(np.delete(ways, i, 0), np.delete(truth, i, 0), np.delete(weights, i), stretch), ways[i]), truth[i])
            for i in range(len(ways))]


def fit(ways, truth, lens, shift=None):
    """(model, error of every look)"""
    ways, truth, lens = np.asarray(ways), np.asarray(truth), np.asarray(lens, bool)
    if shift is not None:
        truth = np.array([to_way(to_angles(t) + shift) if at else t for t, at in zip(truth, lens)])
        w = np.ones(len(lens))
        return solve(ways, truth, w, False), left_out(ways, truth, w, False)
    w = np.where(lens, LENS, 1.0)
    stretch, errors = False, left_out(ways, truth, w, False)
    if (~lens).sum() >= ENOUGH:
        other = left_out(ways, truth, w, True)
        if np.average(other, weights=w) < np.average(errors, weights=w):
            stretch, errors = True, other
    return solve(ways, truth, w, stretch), errors


def measure_shift(ways, truth, lens):
    """How far looks at real places are off when only the lens looks are used (sideways, up; deg)."""
    ways, truth, lens = np.asarray(ways), np.asarray(truth), np.asarray(lens, bool)
    m = solve(ways[lens], truth[lens], np.ones(lens.sum()), False)
    return np.mean([to_angles(t) - to_angles(apply(m, w)) for w, t in zip(ways[~lens], truth[~lens])], axis=0)


class Zero:
    """The calibration in use, and what it learns from confirmed places."""

    def __init__(self, store, user, session, hfov):
        self.store = store
        self.user, self.session, self.hfov = user, session, hfov
        old = next((v for k, v in sorted(store.shifts().items(), reverse=True) if fits(k, user)), None)       # with the same glasses first
        self.shift = old["shift"] if old and abs(old["hfov"] - hfov) < 1.0 else None      # another field of view: other angles
        self.names, self.ways, self.truth, self.lens = [], [], [], []
        self.model, self.errors, self.file = None, [], None

    @classmethod
    def load(cls, store, f, hfov):
        d = json.loads(Path(f).read_text())
        z = cls(store, d["user"], d["session"], hfov)
        z.names, z.ways, z.truth, z.lens, z.file = d["names"], d["ways"], d["truth"], d["lens"], Path(f)
        z.shift = d["shift"]
        z.refit()
        return z

    def add(self, name, way, truth, lens):
        self.names.append(name)
        self.ways.append(unit(way).tolist())
        self.truth.append(unit(truth).tolist())
        self.lens.append(bool(lens))

    def refit(self):
        self.model, self.errors = fit(self.ways, self.truth, self.lens, self.shift)

    def odd(self):
        """Number of the lens look that does not fit the others, or None."""
        i = [k for k, at in enumerate(self.lens) if at]
        e = left_out(np.array(self.ways)[i], np.array(self.truth)[i], np.ones(len(i)), False)
        return i[int(np.argmax(e))] if max(e) > LENS_ODD else None

    def learn(self, sample, point):
        """A confirmed place: sample = the logged look (gaze_live.py). Returns its error before learning (deg) and whether it is used."""
        way = np.array(sample["Rn"]).reshape(3, 3).T @ vec(sample["yaw"], sample["pitch"])
        true = np.asarray(point, float) - np.array(sample["eye"])
        off = angle(apply(self.model, way), true)
        if off > LEARN_MAX:
            return off, False
        self.add("confirmed", way, true, False)
        real = [i for i, at in enumerate(self.lens) if not at]
        if len(real) > KEEP:
            for x in (self.names, self.ways, self.truth, self.lens):
                del x[real[0]]
        if self.shift is None and len(real) >= SHIFT_LEAST:                                # a new person: known from now on
            self.shift = np.round(measure_shift(self.ways, self.truth, self.lens), 2).tolist()
            self.store.save_shift(self.user, dict(shift=self.shift, hfov=round(self.hfov, 2), looks=len(real), time=time.strftime("%Y-%m-%d %H:%M")))
        self.refit()
        self.save()
        return off, True

    def save(self):
        if self.file is None:
            self.store.calibrations.mkdir(parents=True, exist_ok=True)
            self.file = self.store.calibrations / (time.strftime("%Y%m%d_%H%M%S") + ".json")
        d = dict(kind="lens", user=self.user, session=self.session, shift=self.shift, names=self.names, ways=self.ways, truth=self.truth, lens=self.lens,
                 result=dict(model=self.model, bias_yaw_deg=0.0, bias_pitch_deg=0.0, deg_mean=float(np.mean(self.errors)),
                             deg_max=float(np.max(self.errors)), errors=np.round(self.errors, 2).tolist()))
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(self.file)
