"""스페이스 한 번의 흐름: 로봇이 보러 가기 → 질문 → 기다리는 자세로 돌아오기. 창과 ROS를 모르는 순수 Python이다.

로봇이 멈춘 뒤에는 사람이 다시 시킬 때만 움직인다. 멈춘 키가 곧바로 다음 이동을 시키지 않게 잠시 기다린다.
"""

from __future__ import annotations

ORANGE, RED = (0, 90, 200), (0, 0, 190)
ESC, SPACE = 27, 32


class LookFlow:
    """phase: go, ask, near, stopped, end, back. over면 끝났고 answered는 확정한 질문(없으면 None), sent는 그것을 알려도 되는지"""

    def __init__(self, robot, make, now):
        """make(사진, 이전 질문, 다시 찍는 잘린 물건) → Question"""
        self.robot, self.make, self.t0 = robot, make, now
        self.phase, self.note, self.over, self.refused = "go", "", False, ""
        self.question, self.answered, self.whole, self.sent = None, None, None, True
        self.last = {}
        self.stay = False                                       # 확정한 뒤 돌아오지 않고, 다음 명령(집기)을 그 자리에서 기다린다

    def send(self, phase, now, **c):
        self.phase, self.last, self.t0 = phase, c, now
        if not self.robot.send(**c):
            self.over, self.refused = True, "로봇이 아직 앞의 일을 하고 있습니다. 잠시 뒤에 다시 하세요"

    @property
    def asking(self):
        return self.phase == "ask" and not self.over

    @property
    def small(self):
        return self.last.get("cmd") in ("jog", "whole")

    def step(self, key, now, held=False):
        """held: 누르고 있는 방향키처럼 멈추라는 뜻이 아닌 키"""
        r, d = self.robot, self.robot.status
        if self.phase == "ask":
            self._ask(now)
        elif self.phase in ("go", "back"):
            # 움직이기 전에는 Esc만 취소한다. 급해서 한 번 더 누른 스페이스가 취소하지 않게
            if key != -1 and not (held and self.small) and (d["state"] == "moving" or key == ESC):
                r.stop()
            if d["state"] == "failed":
                self._failed(d, now)
            elif self.phase == "go" and d["state"] == "arrived":
                self._arrived(d, now)
            elif self.phase == "back" and d["state"] in ("back", "home"):
                self.over = True
        elif self.phase == "near":
            if key == SPACE and now - self.t0 > 1.0:
                self.send("go" if self.last["cmd"] == "look" else "back", now, **{**self.last, "force": True})
            elif key == ESC:
                self.over = True
        elif self.phase == "stopped":
            if key == SPACE and now - self.t0 > 1.5:
                self.send("back", now, cmd="back")
            elif key == ESC and now - self.t0 > 0.7:
                self.over = True
        elif self.phase == "end":
            self.over = key != -1 and now - self.t0 > 0.7

    def go_back(self, now):
        """말로 "대기 자세로": 질문은 그만두고, 멈춘 뒤라면 다시 움직인다. 움직이거나 사람이 길을 봐야 할 때는 듣지 않는다."""
        if self.phase == "ask":
            self.question.over, self.question.answer = True, None
        elif self.phase == "stopped":
            self.send("back", now, cmd="back")
        else:
            return False
        return True

    @property
    def stage(self):
        """질문 말고의 상태를 GazeStatus의 말로"""
        return {"near": "keyboard", "stopped": "stopped", "end": "keyboard"}.get(self.phase, "moving")

    def _failed(self, d, now):
        self.t0, self.note = now, d["why"]
        if d["blocked"] and self.last["cmd"] in ("look", "back", "home"):
            self.phase = "near"
        elif d["stopped"]:
            self.phase, self.sent = "stopped", False            # 사람이 멈췄거나 이상이 있었다: 확정한 곳도 알리지 않는다
        elif self.phase == "go" and self.question is None:
            self.over, self.refused = True, f"로봇이 가지 않았습니다: {self.note}"
        else:
            self.phase, self.sent = "end", False

    def _arrived(self, d, now):
        self.phase, self.t0 = "ask", now
        if not d["shifted"]:                                    # 더 옮길 수 없었다: 보고 있던 질문으로 돌아간다
            self.question.resume(d["note"], now, whole=self.whole is not None)
        else:
            self.question = self.make(d["photo"], self.question, self.whole)
        self.whole = None

    def _ask(self, now):
        q = self.question
        if q.request:
            c, q.request = q.request, None
            self.whole = c.get("thing")
            self.send("go", now, **c)
        elif q.over:
            self.answered = q if q.answer is not None else None
            if self.stay and self.answered is not None and q.surface == "table":
                self.robot.leave()
                self.over = True
                return
            self.send("back", now, cmd="back")

    def banner(self):
        """실시간 화면 맨 위의 글과 배경색"""
        if self.phase == "stopped":
            return f"로봇이 멈췄습니다: {self.note}.   스페이스 = 대기 자세로 (로봇이 움직입니다)   Esc = 그대로 두기", RED
        if self.phase == "near":
            return "가는 길 가까이에 물건이 보입니다.   길이 비었으면 스페이스 = 이동 (로봇이 움직입니다)   Esc = 그만두기", RED
        if self.phase == "end":
            return f"{self.note}.   로봇 상태를 확인한 뒤 아무 키나 누르세요", RED
        d = self.robot.status
        if d["state"] == "failed":
            return "로봇을 멈추는 중입니다", RED
        where = "카메라를 조금 옮깁니다" if self.small else f"'{d['view']}' 쪽을 보러 갑니다" if d.get("view") else "보러 갑니다"
        if self.phase == "back":
            where = "준비자세로 갑니다" if self.last["cmd"] == "home" else "대기 자세로 돌아갑니다"
        return {"moving": f"로봇이 {where}!   아무 키나 누르면 바로 멈춥니다. 비상정지를 손에 드세요",
                "settling": "로봇이 도착했습니다. 잠깐 기다리세요"}.get(d["state"], f"곧 로봇이 {where}. 비상정지를 손에 드세요   Esc = 취소"), ORANGE
