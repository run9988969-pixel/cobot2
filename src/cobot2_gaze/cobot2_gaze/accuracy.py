"""시선 정확도 검사: 소리에 맞춰 테이블의 점을 차례로 보고, 계산한 시선이 얼마나 벗어나는지 잰다. 순수 Python.

숫자(눈 위치, 시선 각도)만 남기고 얼굴 사진은 저장하지 않는다. 검사는 재기만 하고 렌즈 보정을 바꾸지 않는다.
"""

from __future__ import annotations

import numpy as np

from .dots import LEAST
from .gaze_geometry import angle, vec

LEAD_S, SETTLE_S, COLLECT_S = 6.0, 1.3, 2.0
ENOUGH = 10                     # 점 하나에 필요한 사진 수


def yaw_pitch(v):
    """vec()의 반대"""
    return np.array([np.arctan2(-v[0], -v[2]), np.arcsin(-v[1] / np.linalg.norm(v))])


class AccuracyTest:
    def __init__(self, dots, table_z, now, beep):
        """dots: table_points()의 목록"""
        self.targets, self.beep = [np.array([*d["pos"], table_z], float) for d in dots], beep
        self.new_row = {i for i in range(1, len(dots)) if dots[i]["row"] != dots[i - 1]["row"]}
        self.start, self.k, self.taking, self.samples, self.over = now + LEAD_S, -1, False, [], False

    def step(self, now):
        """k: 지금 볼 점 (-1 = 시작 전), taking: 기록하는 중"""
        if now < self.start or self.over:
            return
        k, r = divmod(now - self.start, SETTLE_S + COLLECT_S)
        k, self.taking = int(k), r >= SETTLE_S
        if k >= len(self.targets):
            self.k, self.taking, self.over = len(self.targets), False, True
            self.beep("end")
        elif k != self.k:
            self.k = k
            if k:                       # 1번은 이미 보며 기다리고 있으므로 소리가 없다
                self.beep("ready" if k in self.new_row else "done")

    def add(self, look):
        """look: 보정하지 않은 시선 (gaze_model.Look)"""
        if self.taking:
            self.samples.append((self.k, *map(float, look.eye), *map(float, np.ravel(look.Rn)), float(look.yaw), float(look.pitch)))

    def banner(self):
        n = len(self.targets)
        return "정확도 검사: 가까운 줄 왼쪽의 1번 점을 보고 기다리세요" if self.k < 0 else \
            f"정확도 검사: {min(self.k + 1, n)}번 점" + ("을 계속 보세요" if self.taking else "으로 눈을 옮기세요")


def _summary(errors):
    deg, mm, right = (np.array(x, float) for x in zip(*errors))
    return dict(deg_median=float(np.median(deg)), deg_p90=float(np.percentile(deg, 90)), deg_max=float(deg.max()), mm_median=float(np.nanmedian(mm)),
                mm_p90=float(np.nanpercentile(mm, 90)), right_hole=float(right.mean()))


def _error(o, g, k, targets):
    """(각도, 테이블에서의 거리 mm, 그 점이 가장 가까운지, 닿은 자리)"""
    t = (targets[k][2] - o[2]) / g[2] if g[2] < -1e-3 else np.nan
    p = o + t * g
    return angle(g, targets[k] - o), float(np.linalg.norm(p - targets[k])), int(np.argmin([angle(g, h - o) for h in targets])) == k, p[:2].tolist()


def _measure(samples, targets, T_bw):
    S, Rwb, rows = np.array(samples, float).reshape(-1, 15), T_bw[:3, :3].T, []
    for k, target in enumerate(targets):
        s = S[S[:, 0] == k]
        if len(s) < ENOUGH:
            continue
        need = np.array([yaw_pitch(r[4:13].reshape(3, 3) @ Rwb @ (target - r[1:4])) - r[13:15] for r in s])     # 모델 출력에 더해야 할 값
        middle = np.median(need, 0)
        r = s[np.argmin(np.linalg.norm(need - middle, axis=1))]
        rows.append(dict(k=k, n=len(s), need=middle, eye=r[1:4], Rn=r[4:13].reshape(3, 3), jitter=float(np.degrees(np.sqrt(((need - middle) ** 2).sum(1).mean()))),
                         seen=yaw_pitch(r[4:13].reshape(3, 3) @ Rwb @ (target - r[1:4])) - middle))
    if len(rows) < LEAST:
        return None
    need = np.array([r["need"] for r in rows])

    def error(r, add):
        return _error(r["eye"], T_bw[:3, :3] @ r["Rn"].T @ vec(*(r["seen"] + add)), r["k"], targets)
    raw = [error(r, np.zeros(2)) for r in rows]
    fixed = [error(r, np.median(np.delete(need, i, 0), 0)) for i, r in enumerate(rows)]      # 자기 자신은 빼고 구한 치우침
    bias = np.degrees(np.median(need, 0))
    return dict(holes_used=len(rows), holes_total=len(targets), bias_yaw_deg=float(bias[0]), bias_pitch_deg=float(bias[1]),
                jitter_deg_median=float(np.median([r["jitter"] for r in rows])), raw=_summary([e[:3] for e in raw]), corrected=_summary([e[:3] for e in fixed]),
                eye_mm=np.median([r["eye"] for r in rows], 0).round().tolist(), order_shift=0,
                holes=[dict(x=float(targets[r["k"]][0]), y=float(targets[r["k"]][1]), k=r["k"], n=r["n"], jitter_deg=r["jitter"], raw_deg=a[0], raw_mm=a[1],
                            corrected_deg=b[0], corrected_mm=b[1], raw_point=a[3], corrected_point=b[3]) for r, a, b in zip(rows, raw, fixed)])


def evaluate(samples, targets, T_bw):
    """보정 전과 치우침을 뺀 뒤의 오차. 얼굴이 보인 점이 너무 적으면 None.

    내내 소리보다 한 칸 앞이나 뒤를 보았으면 당겨서 계산하고 order_shift에 적는다 (훨씬 잘 맞을 때만).
    """
    best = _measure(samples, targets, T_bw)
    if best is None:
        return None
    base = best["corrected"]["deg_p90"]
    for shift in (1, -1):
        e = _measure([(s[0] + shift, *s[1:]) for s in samples if 0 <= s[0] + shift < len(targets)], targets, T_bw)
        if e and e["corrected"]["deg_p90"] < min(0.4 * base, best["corrected"]["deg_p90"]):
            best = dict(e, order_shift=shift)
    return best


def check(samples, targets, T_bw, way, shift=0):
    """지금 쓰는 보정의 오차. way(Rn, yaw, pitch) → 로봇 기준 방향. 검사 자료로 만들지 않은 보정이므로 정직한 값이다."""
    S, holes = np.array(samples, float).reshape(-1, 15), []
    for k in range(len(targets)):
        s = S[S[:, 0] == k - shift]
        if len(s) < ENOUGH:
            continue
        middle = np.median(s[:, 13:15], 0)
        r = s[np.argmin(np.linalg.norm(s[:, 13:15] - middle, axis=1))]
        o, Rn = r[1:4], r[4:13].reshape(3, 3)
        a, b = _error(o, T_bw[:3, :3] @ Rn.T @ vec(*middle), k, targets), _error(o, way(Rn, *middle), k, targets)
        holes.append(dict(x=float(targets[k][0]), y=float(targets[k][1]), k=k, raw_deg=a[0], raw_mm=a[1], raw_hit=a[2], raw_point=a[3],
                          corrected_deg=b[0], corrected_mm=b[1], corrected_hit=b[2], corrected_point=b[3]))
    if not holes:
        return None
    return dict(holes=holes, order_shift=shift, **{n: _summary([(h[n + "_deg"], h[n + "_mm"], h[n + "_hit"]) for h in holes]) for n in ("raw", "corrected")})


def report(res) -> str:
    if res is None:
        return "정확도 검사: 얼굴이 보인 점이 너무 적어 계산하지 못했습니다"
    out = [f"정확도 검사: 점 {res['holes_used']}/{res['holes_total']}개, 한 점을 보는 동안의 흔들림 {res['jitter_deg_median']:.1f}도"]
    for name, words in (("raw", "보정 전"), ("corrected", "치우침을 뺀 뒤")):
        s = res[name]
        out.append(f"{words}: 보통 {s['deg_median']:.1f}도 / {s['mm_median']:.0f}mm, 90%가 {s['deg_p90']:.1f}도 / {s['mm_p90']:.0f}mm 안, 맞힌 비율 {s['right_hole']:.0%}")
    if res["order_shift"]:
        out.append(f"소리보다 한 칸 {'앞을' if res['order_shift'] > 0 else '뒤를'} 본 것으로 보여 당겨서 계산했습니다. 다시 검사해 보세요")
    out.append(f"치우침: 좌우 {res['bias_yaw_deg']:+.1f}도, 상하 {res['bias_pitch_deg']:+.1f}도")
    return "\n".join(out)
