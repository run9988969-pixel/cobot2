"""'이거 맞나요?' 질문 하나: 사진 속 물건에 번호를 붙여 보여 주고 사람이 고른다. 창과 로봇을 모르는 순수 Python이다."""

from __future__ import annotations

import cv2
import numpy as np

from .korean_text import put
from .thing_finder import MOST
from .wrist_photo import UprightView

THINGS = [(80, 220, 80), (255, 160, 60), (90, 120, 255), (230, 90, 230), (60, 220, 230),
          (200, 200, 90), (120, 200, 255), (180, 130, 255), (160, 230, 160)]      # 물건마다의 색 (BGR)
YELLOW, ORANGE = (0, 220, 255), (90, 200, 255)
HEAD = 90                   # 사진 위 글자 칸의 높이
WAIT = 0.7                  # 질문이 뜬 뒤 이만큼은 확정 키를 받지 않는다 (질문을 연 스페이스가 답이 되지 않게)
FAR_DEG = 10.0              # 가장 가까운 물건도 시선에서 이보다 멀면 알려 준다
REACH = 1100.0              # 로봇 중심에서 수평으로 이보다 먼 것은 고를 수 없다 (mm). 팔이 닿는 끝이다
CUT_TRIES = 2               # 잘린 물건을 다시 찍어 보는 횟수
ESC, ENTER, SPACE = 27, (10, 13), 32
SIDES = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


def too_far(point):
    """고를 수 없을 만큼 먼지. 뒤쪽 배경이 물건 대신 확정되지 않게 한다. 카메라가 보러 가는 것은 막지 않는다."""
    return float(np.hypot(point[0], point[1])) > REACH


def beside(spots, now, side):
    """화면에서 now번째 물건의 그쪽 옆에 있는 물건의 순서. 없으면 None. spots: [(x, y) 또는 None]"""
    (dx, dy), best = SIDES[side], None
    for i, p in enumerate(spots):
        if i == now or p is None:
            continue
        x, y = float(p[0] - spots[now][0]), float(p[1] - spots[now][1])
        along, across = x * dx + y * dy, abs(x * dy - y * dx)
        if along > 10 and across < 2.0 * along and (best is None or along + across < best[0]):
            best = along + across, i
    return None if best is None else best[1]


class Question:
    """phase: finding (SAM 2를 기다림), ask, cut (잘린 물건을 다시 찍을지). over면 끝났고 answer가 고른 것(없으면 None)이다.

    movable이면 로봇이 카메라를 옮길 수 있다. 옮기고 싶을 때 request에 할 일을 적는다.
    """

    def __init__(self, photo, eye, way, sample, now, *, movable=False, whole=None, tries=0):
        """whole: 잘려서 다시 찍은 물건, tries: 다시 찍은 횟수"""
        self.movable, self.whole, self.tries, self.request = movable, whole, tries, None
        self.photo, self.sample, self.t0 = photo, sample, now
        self.view, self.hit = UprightView(photo), photo.hit(eye, way)
        self.surface = photo.surface
        self.found, self.sel, self.note = [], 0, ""
        self.problem = ""                               # 말로 답할 때 알려 줄 문제 (GazeStatus.problem)
        self.phase, self.over, self.answer = "finding", False, None

    def result(self, things, now):
        """things: thing_finder.things()의 목록, 또는 찾지 못한 이유."""
        self.phase, self.t0 = "ask", now
        if isinstance(things, str):
            self.note, self.problem = things + ". 물건을 직접 클릭하세요", "segment_failed"
            return
        near = [x for x in things if not too_far(x["point"])]
        only_far, things = bool(things) and not near, near
        if self.whole is not None:                      # 앞에서 본 자리를 덮는 조각이 같은 물건이다
            at = tuple(map(float, self.photo.pixel(self.whole["point"])))
            same = [x for x in things if cv2.pointPolygonTest(np.array(x["outline"], np.int32), at, False) >= 0]
            things = [min(same, key=lambda x: x["size"])] if same else things
        self.found = [dict(x, kind="thing", name=f"물건 {x['size'] / 10:.0f}cm") for x in things[:MOST]]
        if self.whole is not None:
            self.note = "다시 찍었습니다. 이 물건이 맞나요?" if same else "다시 찍은 사진에서 같은 물건을 찾지 못했습니다. 번호나 클릭으로 고르세요"
            return
        if not self.found:
            why = f"로봇에서 {REACH / 10:.0f}cm 안에는 물건이 없습니다" if only_far else "이 사진에서 물건을 찾지 못했습니다"
            self.note, self.problem = why + ". 물건을 클릭하세요", "not_found"
        elif self.found[0]["off"] > FAR_DEG:
            self.note = "본 곳 가까이에는 물건이 없습니다. 맞는 번호를 누르거나 클릭하세요"

    def resume(self, note, now, whole=False):
        """카메라를 더 옮길 수 없었다. 같은 사진으로 이어서 묻는다."""
        self.phase, self.t0, self.note = "ask", now, note
        self.tries = CUT_TRIES if whole else self.tries

    def move(self, side):
        """화면의 방향(up, right, down, left)으로 카메라를 옮겨 달라고 하기"""
        if self.movable and self.phase == "ask":
            self.request = dict(cmd="jog", to=self.view.way(side))

    def click(self, x, y):
        y -= HEAD
        if self.phase != "ask" or not 0 <= y < self.view.img.shape[0]:
            return
        u, v = self.view.raw(x, y)
        point = self.photo.place(u, v)
        if point is None:
            self.note = "깊이를 잴 수 없는 곳입니다. 바로 옆을 클릭하세요"
            return
        if too_far(point):
            self.note = f"로봇에서 {np.hypot(*point[:2]) / 10:.0f}cm 떨어진 곳이라 고를 수 없습니다 ({REACH / 10:.0f}cm까지)"
            return
        self.found = [q for q in self.found if q["kind"] == "thing"] + [dict(kind="point", name="클릭한 곳", point=point, pixel=(u, v), cut=False)]
        self.sel, self.note = len(self.found) - 1, ""

    def key(self, key, now):
        if self.phase == "cut":
            if key == SPACE and now - self.t0 > WAIT:
                self.tries += 1
                self.request = dict(cmd="whole", thing=self.found[self.sel])
            elif key in (ESC, ord("n"), ord("N")):
                self.phase, self.t0 = "ask", now
        elif key in (ESC, ord("n"), ord("N"), ord("q")):
            self.over = True
        elif self.phase != "ask" or not self.found:
            return
        elif ord("1") <= key < ord("1") + len(self.found):
            self.sel, self.note = key - ord("1"), ""
        elif key in (*ENTER, SPACE, ord("y"), ord("Y")) and now - self.t0 > WAIT:
            q = self.found[self.sel]
            if q["cut"] and self.movable and self.tries < CUT_TRIES:
                self.phase, self.t0 = "cut", now
            elif q["cut"]:            # 보이는 부분의 가운데는 물건의 가운데가 아니다
                self.problem = "cut"
                self.note = "화면 끝에서 잘려 위치를 보낼 수 없습니다. 로봇을 조금 옮긴 뒤 다시 하세요"
            else:
                self.answer, self.over = q, True

    def hear(self, action, now, number=0, side=""):
        """말로 한 답. 키와 같은 일을 하지만, 말로는 번호가 붙은 물건만 고른다. action: YES, NUMBER, DIRECTION, CANCEL, KEEP"""
        self.problem = ""
        things = [q if q["kind"] == "thing" else None for q in self.found]
        if action == "CANCEL":
            self.over = True
        elif self.phase == "cut" and action in ("YES", "KEEP"):
            self.t0 = min(self.t0, now - 1.0)           # 질문을 듣고 한 답이라 기다릴 필요가 없다
            self.key(SPACE if action == "YES" else ESC, now)
        elif self.phase != "ask" or not self.found:
            return
        elif action == "YES" and things[self.sel]:
            self.t0 = min(self.t0, now - 1.0)
            self.key(SPACE, now)
        elif action == "NUMBER":
            if 1 <= number <= len(things) and things[number - 1]:
                self.sel, self.note = number - 1, ""
            else:
                self.note, self.problem = f"{number}번 물건은 없습니다", "no_number"
        elif action == "DIRECTION" and side in SIDES and things[self.sel]:
            i = beside([q and self.view.seen(*q["pixel"]) for q in things], self.sel, side)
            if i is None:
                self.note, self.problem = "그쪽에는 다른 물건이 없습니다", "no_neighbor"
            else:
                self.sel, self.note = i, ""

    def state(self):
        """음성 노드에 알릴 지금 상태 (GazeStatus의 stage부터 note까지)"""
        count = sum(q["kind"] == "thing" for q in self.found)
        chosen = count and self.found[self.sel]["kind"] == "thing"
        return dict(stage={"finding": "masking"}.get(self.phase, self.phase), number=self.sel + 1 if chosen else 0, count=count,
                    problem=self.problem, note=self.note)

    def draw(self):
        img = self.view.img.copy()

        def line(c):
            return np.array([self.view.seen(*p) for p in c], np.int32)

        shapes = {}
        for i, q in enumerate(self.found):
            if q["kind"] == "thing":
                m = cv2.drawContours(np.zeros(img.shape[:2], np.uint8), [line(c) for c in q["rims"]], -1, 1, -1)
                shapes[i] = cv2.drawContours(m, [line(c) for c in q["holes"]], -1, 0, -1) > 0
                img[shapes[i]] = (img[shapes[i]] * 0.6 + np.array(THINGS[i % len(THINGS)]) * 0.4).astype(np.uint8)
        for i, shape in shapes.items():
            u, v = map(int, self.view.seen(*self.found[i]["pixel"]))
            rows, columns = np.nonzero(shape.any(axis=1))[0], np.nonzero(shape.any(axis=0))[0]
            if not len(rows):
                continue
            small = max(np.ptp(rows), np.ptp(columns)) < 80        # 버튼: 위의 글자나 옆 버튼을 가리지 않게
            if i == self.sel:
                edge = [line(c) for c in self.found[i]["rims"]]
                cv2.drawContours(img, edge, -1, (0, 0, 0), 9, cv2.LINE_AA)
                cv2.drawContours(img, edge, -1, YELLOW, 5, cv2.LINE_AA)
                if not small:
                    cv2.circle(img, (u, v), 9, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(img, (u, v), 7, YELLOW, -1, cv2.LINE_AA)
            at = (u - 9, int(rows[0]) - 10 if rows[0] > 40 else int(rows[-1]) + 34)
            if small and columns[0] > 40:
                at = int(columns[0]) - 30, v + 11
            for color, thick in (((0, 0, 0), 7), ((255, 255, 255), 2)):
                cv2.putText(img, str(i + 1), at, cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, thick, cv2.LINE_AA)
        chosen = self.found[self.sel] if self.found else None
        mark = (chosen["point"], (80, 220, 80)) if chosen and chosen["kind"] == "point" else \
            (self.hit, YELLOW) if self.phase == "ask" and not shapes and self.hit is not None else None
        if mark:
            u, v = map(int, np.clip(self.view.seen(*self.photo.pixel(mark[0])), -9999, 9999))
            cv2.drawMarker(img, (u, v), (0, 0, 0), cv2.MARKER_CROSS, 46, 6, cv2.LINE_AA)
            cv2.drawMarker(img, (u, v), mark[1], cv2.MARKER_CROSS, 44, 2, cv2.LINE_AA)
        if self.phase == "finding":
            text = "물건을 나누는 중 (약 3초)", "이제 눈을 움직여도 됩니다     Esc = 취소"
        elif self.phase == "cut":
            text = "이 물건은 화면 끝에서 잘렸습니다.   스페이스 = 카메라를 옮겨 다시 찍기 (로봇이 움직입니다)", "Esc = 다른 물건 고르기"
        else:
            name = "클릭한 곳" if chosen and chosen["kind"] == "point" else f"{self.sel + 1}번"
            text = self.note or (f"{name}, 이거 맞나요?   Y 또는 스페이스 = 맞음" if chosen else "실제로 본 물건을 클릭하세요"), \
                "숫자 = 그 번호   클릭 = 직접 고르기   " + ("방향키 = 카메라 옮기기 (로봇이 움직입니다)   " if self.movable else "") + "N 또는 Esc = 없음"
        head = np.full((HEAD, img.shape[1], 3), 20, np.uint8)
        for i, t in enumerate(text):
            put(head, 12, 5 + 40 * i, t, 26, ORANGE)
        return np.vstack([head, img])
