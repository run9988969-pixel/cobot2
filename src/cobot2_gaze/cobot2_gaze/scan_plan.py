"""스캔할 때 거칠 자세를 정하고, 움직이기 전에 길 전체를 검사한다. 순수 Python, 도와 mm.

테이블 위의 물건은 모른다. 검사하는 것은 바닥 높이, 벽, 사람 쪽, 웹캠, 관절 한계다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from . import arm_model as arm
from .look_plan import near, Refused

PARTS = ("table", "wall", "webcam")
USER = "look user"              # 사람이 웹캠을 볼 때의 자세
MOST_TURN = 90.0                # 시작 자세로 갈 때 관절 하나가 이보다 많이 돌면 가지 않는다
PATH_STEP = 3.0                 # 길을 검사하는 간격 (도)
PHOTO_S = 3.0                   # 사진 한 장에 걸리는 시간


def load_scan(path) -> dict:
    d = yaml.safe_load(Path(path).read_text())
    names = [n for order in d["order"].values() for n in order]
    if missing := set(names) - set(d["poses"]):
        raise ValueError(f"자세가 없습니다: {sorted(missing)}")
    if any(len(q) != 6 for q in [d["home"], *d["poses"].values()]):
        raise ValueError("관절 각도는 6개여야 합니다")
    return d


class ScanPlan:
    def __init__(self, scan, webcam=None, look=None):
        """webcam: 전에 구한 웹캠 위치. 처음이면 None. look: LookPlan. 있으면 시선 보정 자세에서도 시작 자세로 돌아갈 수 있다"""
        self.look = look
        self.scan, self.webcam = scan, None if webcam is None else np.asarray(webcam, float)
        self.home, self.speed = [float(v) for v in scan["home"]], float(scan["speed_deg_s"])

    def rows(self, parts):
        """[(자세 이름, 관절)]. 필요한 자세를 한 번씩만 지난다."""
        if not parts or set(parts) - set(PARTS):
            raise Refused("스캔할 항목이 없습니다")
        order = self.scan["order"]
        names = [*order["table"], *(order["wall"] if "wall" in parts else [])] if "table" in parts else order["wall_only"] if "wall" in parts else []
        names = [*names, *(order["webcam"] if "webcam" in parts else [])]
        return [(n, [float(v) for v in self.scan["poses"][n]]) for n in names]

    def check_way(self, a, b):
        """a에서 b로 가는 길에 문제가 있으면 Refused"""
        lim = self.scan["limits"]
        if (np.abs(b) > arm.LIMIT).any():
            raise Refused("관절 한계에 너무 가깝습니다")
        P = arm.path_points(a, b, max(9, int(np.abs(np.subtract(b, a)).max() / PATH_STEP) + 2))
        first = P[0]                                # 이미 가까이 있으면 더 다가가지만 않으면 된다
        for bad, what in ((P[..., 2].min() < min(lim["lowest"], first[:, 2].min() - 1), "테이블에 너무 가까워집니다"),
                          (P[..., 0].max() > max(lim["wall_front"], first[:, 0].max() + 1), "벽에 너무 가까워집니다"),
                          (P[..., 1].min() < min(lim["user_side"], first[:, 1].min() - 1), "사람 쪽으로 너무 나갑니다")):
            if bad:
                raise Refused(what)
        if self.webcam is not None:
            gap = np.linalg.norm(P - self.webcam, axis=2)
            if gap.min() < min(lim["webcam"], gap[0].min() - 1):
                raise Refused("웹캠에 너무 가까워집니다")

    def home_legs(self, now):
        """시작 자세까지 차례로 갈 관절 각도들. 갈 수 없으면 Refused"""
        if self.look is not None and any(near(now, q) for q in self.look.lens.values()):
            try:
                return self.look.legs(now, self.home)
            except Refused as e:
                raise Refused(f"시작 자세로 가는 길: {e}. 펜던트로 팔을 안전한 곳에 옮긴 뒤 다시 하세요") from e
        self._check_home(now)
        return [self.home]

    def _check_home(self, now):
        turn = float(np.abs(np.subtract(self.home, now)).max())
        if turn > MOST_TURN:
            raise Refused(f"시작 자세까지 관절이 {turn:.0f}도나 돌아야 합니다. 펜던트로 팔을 안전한 곳에 옮긴 뒤 다시 하세요")
        try:
            self.check_way(now, self.home)
        except Refused as e:
            raise Refused(f"시작 자세로 가는 길: {e}. 펜던트로 팔을 안전한 곳에 옮긴 뒤 다시 하세요") from e

    def check(self, now, parts):
        """지금 자리에서 시작 자세로 가서 다 찍고 돌아올 때까지. 문제가 없으면 rows()"""
        rows = self.rows(parts)
        self.home_legs(now)
        at = self.home
        for name, q in [*rows, ("시작 자세", self.home)]:
            try:
                self.check_way(at, q)
            except Refused as e:
                raise Refused(f"'{name}'(으)로 가는 길: {e}") from e
            at = q
        return rows

    def at_home(self, now):
        return near(now, self.home, 0.5)

    def seconds(self, parts):
        """걸리는 시간 (초). 창에서 미리 알려 준다."""
        if not parts:
            return 0.0
        at, total = self.home, 0.0
        for _, q in [*self.rows(parts), ("", self.home)]:
            total, at = total + np.abs(np.subtract(q, at)).max() / self.speed + 1.0 + PHOTO_S, q
        return total + (12.0 if "webcam" in parts else 0.0)
