"""시선에 더하는 각도와, 정확도 검사를 돌리는 부분. 순수 Python."""

from __future__ import annotations

import numpy as np

from .accuracy import AccuracyTest, check, evaluate, report
from .dot_pictures import draw_guide, draw_result
from .dots import table_points


class Tuning:
    """렌즈 보정이 없을 때 시선에 더할 각도 (도)"""

    def __init__(self, yaw=0.0, pitch=0.0):
        self.yaw, self.pitch = yaw, pitch

    def shift(self, yaw, pitch):
        return yaw + np.radians(self.yaw), pitch + np.radians(self.pitch)

    @property
    def used(self):
        return self.yaw != 0 or self.pitch != 0


class DotTest:
    """정확도 검사 한 번: 점을 찾아 볼 순서를 보여 주고, 끝나면 결과를 저장한다."""

    def __init__(self, maps, store, beep):
        self.maps, self.store, self.beep = maps, store, beep
        self.dots, self.problem = table_points(maps.table_img, maps.picture_box, maps.table_box)
        self.run = None

    def start(self, now):
        """시작했으면 True. 점이 없으면 False (이유는 problem)"""
        if not self.problem:
            self.run = AccuracyTest(self.dots, self.maps.table_z, now, self.beep)
        return self.run is not None

    def draw(self):
        """점을 보는 순서와 지금 볼 점"""
        r = self.run
        return draw_guide(self.dots, self.maps.picture_box, r.banner(), max(r.k, 0), r.taking)

    def finish(self, way, user, calibrated):
        """(결과 그림 또는 None, 결과, 기록에 남길 글). way(Rn, yaw, pitch) → 로봇 기준 방향"""
        run, self.run = self.run, None
        T = self.maps.T_base_webcam
        res = evaluate(run.samples, run.targets, T)
        now = check(run.samples, run.targets, T, way, res["order_shift"]) if res and calibrated else None
        picture = None if res is None else draw_result(now or res, self.maps.picture_box)
        name = self.store.save_test(dict(session=self.maps.session, user=user, kind="test", calibration_in_use=now, result=res,
                                         T_base_webcam=T.tolist(), table_z_mm=self.maps.table_z, samples=run.samples), picture)
        text = report(res) + (f"\n지금 쓰는 보정의 오차: 보통 {now['corrected']['mm_median']:.0f}mm" if now else "")
        return picture, res, f"{text}\n저장: {name} (숫자와 결과 그림만)"
