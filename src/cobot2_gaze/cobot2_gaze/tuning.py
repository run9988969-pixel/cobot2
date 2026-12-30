"""시선 창에서 손으로 바꾸는 것(방향 조절, 부호, 흔들림 줄이기)과 정확도 검사를 돌리는 부분. 순수 Python."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .accuracy import AccuracyTest, check, evaluate, report
from .dot_pictures import draw_guide, draw_result
from .dots import table_points

STEP_DEG = 0.5
MOVES = dict(left=(1, 0), right=(-1, 0), up=(0, 1), down=(0, -1))


class Tuning:
    def __init__(self, yaw=0.0, pitch=0.0):
        """yaw, pitch: 시선에 더할 각도 (도)"""
        self.yaw, self.pitch, self.signs, self.smooth = yaw, pitch, [1, 1], True

    def turn(self, look):
        """부호 확인 (Y, P): 눈을 따라 점이 반대로 움직이면 뒤집는다."""
        return look if self.signs == [1, 1] else replace(look, yaw=self.signs[0] * look.yaw, pitch=self.signs[1] * look.pitch)

    def shift(self, yaw, pitch):
        return yaw + np.radians(self.yaw), pitch + np.radians(self.pitch)

    def nudge(self, arrow):
        a, b = MOVES[arrow]
        self.yaw, self.pitch = self.yaw + a * STEP_DEG, self.pitch + b * STEP_DEG

    @property
    def used(self):
        return self.yaw != 0 or self.pitch != 0

    def words(self, calibrated):
        return (f"보정 {'사용 중' if calibrated else '없음'}  조절 좌우 {self.yaw:+.1f} 상하 {self.pitch:+.1f}도 (화살표, 0 = 보정과 조절 지우기)    "
                f"부호 {'+' if self.signs[0] > 0 else '-'}{'+' if self.signs[1] > 0 else '-'} (Y, P)    흔들림 줄이기 {'켬' if self.smooth else '끔'} (S)")


class DotTest:
    """정확도 검사 한 번: 점을 찾아 순서를 보여 주고, 끝나면 결과를 저장한다."""

    def __init__(self, maps, store, beep):
        self.maps, self.store, self.beep = maps, store, beep
        self.dots, self.problem = table_points(maps.table_img, maps.picture_box, maps.table_box)
        self.run = None

    def start(self, now):
        """점을 보는 순서 그림. 점이 없으면 None (이유는 problem)"""
        if self.problem:
            return None
        self.run = AccuracyTest(self.dots, self.maps.table_z, now, self.beep)
        return draw_guide(self.dots, self.maps.picture_box)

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
