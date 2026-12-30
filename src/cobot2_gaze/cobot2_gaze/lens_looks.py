"""로봇 카메라 렌즈를 네 자리에서 보고 시선 보정을 새로 만드는 순서와 화면. 창과 ROS를 모르는 순수 Python이다.

로봇은 렌즈가 어디 있는지 늘 알고 있으므로 테이블에 아무것도 놓지 않아도 된다. 다음 자리로는 사람이 시킬 때만 간다.
"""

from __future__ import annotations

import cv2
import numpy as np

from .calibration import left_out, unit
from .gaze_geometry import angle, vec
from .korean_text import put

POSES = [("left_bottom", "왼쪽 아래"), ("right_bottom", "오른쪽 아래"), ("right_high", "오른쪽 위"), ("left_high", "왼쪽 위")]
WORST = 3.0              # 쓸 수 있는 보정의 평균 오차 (도)
WAIT, COLLECT = 0.5, 2.0        # 스페이스를 누른 뒤 기다리는 시간, 모으는 시간 (초)
MIN, JITTER = 12, 1.8           # 필요한 시선 수, 눈이 흔들린 것으로 볼 각도
SPACE, ESC = (32, 13, 10), (27, ord("q"), ord("Q"))
BLUE, ORANGE, RED, GREEN = (150, 90, 30), (0, 90, 200), (0, 0, 190), (40, 130, 40)


class LensLooks:
    """매 장면마다 step(). over면 끝났고 answer는 새 보정(Zero) 또는 None"""

    def __init__(self, robot, zero, beep, log, now):
        """zero: 비어 있는 Zero. log: 기록을 숫자로 남기는 함수"""
        self.robot, self.zero, self.beep, self.log = robot, zero, beep, log
        self.todo, self.looks, self.redone = [n for n, _ in POSES], {}, 0
        self.phase, self.note, self.t0, self.taken, self.last = "start", "", now, [], None
        self.over, self.answer, self.each = False, None, ""

    def _to(self, phase, now, note=""):
        self.phase, self.note, self.t0 = phase, note, now

    def _go(self, now):
        self._to("go", now)
        if not self.robot.send("lens", name=self.todo[0]):
            self._to("stopped", now, "로봇이 아직 앞의 일을 하고 있습니다")

    def _leave(self, now, note=""):
        """로봇을 대기 자세로 보내고 끝낸다."""
        if not self.robot.away:
            self.over = True
            return
        self._to("back", now, note)
        if not self.robot.send("back"):
            self._to("far", now, "로봇이 아직 앞의 일을 하고 있습니다")

    def add(self, look, now):
        if self.phase == "record" and now - self.t0 >= WAIT:
            self.taken.append(look)

    def step(self, now, key, face):
        d, old = self.robot.status, now - self.t0 > 0.7             # 앞 단계를 끝낸 키가 다음 단계에 듣지 않게
        space, esc = key in SPACE and old, key in ESC and old
        if self.phase in ("go", "back"):
            if key != -1 and (d["state"] == "moving" or key == 27):
                self.robot.stop()
            if d["state"] == "failed":
                self._to("stopped" if self.phase == "go" else "far", now, d["why"])
            elif self.phase == "go" and d["state"] == "arrived":
                self.beep("ready")
                self._to("look", now)
            elif self.phase == "back" and d["state"] == "back":
                self.over = True
        elif self.phase == "start":
            if esc:
                self.over = True
            elif space:
                self._go(now)
        elif self.phase == "stopped":
            if space and now - self.t0 > 1.5:
                self._go(now)
            elif esc:
                self._to("far", now, "보정을 그만둡니다")
        elif self.phase == "far":
            if space and now - self.t0 > 1.5:
                self._leave(now)
            elif esc:
                self.over = True
        elif self.phase == "look":
            if space and face:
                self.taken = []
                self._to("record", now)
            elif esc:
                self._leave(now)
        elif self.phase == "record":
            if now - self.t0 > WAIT + COLLECT:
                self._record(d, now)
        elif self.phase == "next":
            if space:
                self._go(now)
            elif key in (ord("b"), ord("B")) and old:               # 팔이 아직 그 자리에 있다: 한 번 더 본다
                self.todo.insert(0, self.last)
                self._to("look", now)
            elif esc:
                self._leave(now)
        elif self.phase == "bad":
            if space:
                self.todo, self.looks, self.redone = [n for n, _ in POSES], {}, 0
                self._go(now)
            elif esc:
                self._leave(now)

    def _record(self, d, now):
        if len(self.taken) < MIN:
            return self._to("look", now, "얼굴이 웹캠에 잘 안 보였습니다. 다시 봐 주세요")
        W = np.array([x.Rn.T @ vec(x.yaw, x.pitch) for x in self.taken])
        way = unit(np.median(W, axis=0))
        off = [angle(w, way) for w in W]
        if np.sqrt(np.mean(np.square(off))) > JITTER:
            return self._to("look", now, "눈이 움직였습니다. 렌즈를 다시 봐 주세요")
        eye, lens, name = np.median([x.eye for x in self.taken], axis=0), np.array(d["lens"]), self.todo.pop(0)
        self.log(place=name, way=np.round(way, 5).tolist(), eye=np.round(eye, 1).tolist(), lens=np.round(lens, 1).tolist(), samples=len(W),
                 head=np.round(np.median([x.Rn for x in self.taken], axis=0), 5).tolist(), shake=round(float(np.median(off)), 2))
        self.last, self.looks[name] = name, (way, lens - eye)
        self.beep("done" if self.todo else "end")
        return self._to("next", now) if self.todo else self._finish(now)

    def _finish(self, now):
        z = self.zero
        z.names, z.ways, z.truth, z.lens = [], [], [], []
        for n, (w, t) in self.looks.items():
            z.add(n, w, t, True)
        z.refit()
        i, each = z.odd(), left_out(np.array(z.ways), np.array(z.truth), np.ones(len(z.ways)), False)
        names = dict(POSES)
        self.each = "자리별 오차:  " + ",  ".join(f"{names[n]} {e:.1f}도" for n, e in zip(z.names, each))
        self.log(result={n: round(float(e), 2) for n, e in zip(z.names, each)}, shift=z.shift)
        if i is not None and self.redone < 2:                       # 한 곳만 다른 데를 본 것: 그 자리만 다시
            self.redone += 1
            self.todo = [z.names[i]]
            return self._to("next", now, "이곳만 다른 곳들과 맞지 않습니다. 한 번 더 봐 주세요")
        if np.mean(z.errors) > WORST:
            return self._to("bad", now, f"오차가 평균 {np.mean(z.errors):.1f}도로 큽니다")
        z.save()
        self.answer = z
        self._leave(now, f"보정했습니다 (오차 평균 {np.mean(z.errors):.1f}도)")

    def draw(self, face):
        img, state = np.full((700, 1200, 3), 255, np.uint8), self.robot.state
        name = dict(POSES).get(self.todo[0] if self.todo else "", "")
        moving = "아무 키나 누르면 바로 멈춥니다. 비상정지를 손에 들고 계세요"
        a, b, color = {
            "start": ("스페이스 = 시작 (로봇이 움직입니다)", "비상정지를 손에 들고, 웹캠 앞 평소 자리에 서세요     Esc = 취소", BLUE),
            "go": ("로봇이 움직입니다!" if state == "moving" else "안전한 길을 계산하는 중입니다" if state == "planning" else "도착했습니다. 잠깐만요",
                   moving if state == "moving" else "키를 누르지 말고 기다리세요     Esc = 취소", ORANGE),
            "back": ("로봇이 대기 자세로 갑니다", moving, ORANGE),
            "look": ("화면 말고, 로봇 카메라 렌즈를 보면서 스페이스", "소리가 날 때까지 2초쯤 계속 봅니다     Esc = 그만하기", BLUE),
            "record": ("기록 중! 렌즈를 계속 보세요", "", RED),
            "next": (f"스페이스 = 다음 자리로 ({name}).  로봇이 움직입니다", "B = 방금 것 다시 보기     Esc = 그만하기", BLUE),
            "bad": ("보정하지 못했습니다", "스페이스 = 처음부터 다시 (로봇이 움직입니다)     Esc = 그만하기", RED),
            "stopped": ("로봇이 멈췄습니다", "스페이스 = 이어서 하기 (로봇이 움직입니다)     Esc = 그만하기", RED),
            "far": ("로봇이 대기 자세가 아닙니다", "스페이스 = 대기 자세로 (로봇이 움직입니다)     Esc = 그대로 두기", RED)}[self.phase]
        img[:120] = color
        put(img, 24, 14, a, 38, (255, 255, 255))
        put(img, 24, 74, b, 23, (255, 255, 255))
        if self.note:
            put(img, 24, 140, self.note, 26, GREEN if self.answer else RED)
        grey, dark = (165, 165, 165), (50, 50, 50)
        at = dict(start=0, next=0, go=0, look=1, record=2).get(self.phase, -1)
        if at >= 0:                                                 # 할 일을 글로만 보여 준다. 동그라미는 볼 곳처럼 보인다
            done = sum(n in self.looks and n not in self.todo for n, _ in POSES)
            put(img, 40, 190, f"네 번 중 {min(done + 1, 4)}번째", 34, dark)
            for k, t in enumerate(("스페이스를 누르면 로봇이 카메라를 옮기고 멈춥니다", "화면 말고 로봇 손목의 카메라 렌즈를 보면서 스페이스", "소리가 날 때까지 2초쯤 렌즈를 계속 봅니다")):
                y = 262 + 62 * k
                if k == at:
                    cv2.rectangle(img, (28, y - 10), (790, y + 44), (225, 240, 255), -1)
                put(img, 44, y, f"{k + 1}. {t}", 27, ORANGE if k == at else grey)
            cv2.rectangle(img, (850, 200), (1150, 270), (90, 90, 90), -1)               # 카메라와 그것을 보는 눈
            for x, r in ((880, 13), (950, 9), (1050, 13), (1108, 15)):
                cv2.circle(img, (x, 235), r, (30, 30, 30), -1, cv2.LINE_AA)
            cv2.circle(img, (1108, 235), 24, ORANGE, 4, cv2.LINE_AA)
            put(img, 850, 160, "맨 끝 렌즈 (둘이 붙은 쪽)", 24, dark)
            cv2.ellipse(img, (1000, 440), (62, 32), 0, 0, 360, dark, 4, cv2.LINE_AA)
            cv2.circle(img, (1004, 434), 17, dark, -1, cv2.LINE_AA)
            cv2.arrowedLine(img, (1014, 398), (1096, 266), ORANGE, 4, cv2.LINE_AA, tipLength=0.14)
            put(img, 950, 482, "내 눈 (고개는 편하게)", 22, dark)
        put(img, 40, 530, "진행", 22, grey)
        for k, (n, w) in enumerate(POSES):
            ok, x = n in self.looks and n not in self.todo, 110 + 190 * k
            cv2.rectangle(img, (x, 524), (x + 176, 564), GREEN if ok else ORANGE if self.todo and n == self.todo[0] else (215, 215, 215), -1 if ok else 3)
            put(img, x + 12, 531, w + (" 끝" if ok else ""), 21, (255, 255, 255) if ok else dark)
        put(img, 40, 578, "로봇 카메라가 멈추는 자리입니다. 화면에서 볼 곳이 아닙니다", 20, grey)
        if self.each:
            put(img, 40, 616, self.each, 21, dark)
        if not face:
            put(img, 24, 650, "얼굴이 안 보입니다. 웹캠 앞에 서 주세요", 26, RED)
        return img
