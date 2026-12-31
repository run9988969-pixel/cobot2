"""'여기에 내려놓을까요?' 질문: 사진 속 테이블에 점 하나를 찍어 보여 준다. 물건을 나누지 않는다. 창과 로봇을 모르는 순수 Python이다.

로봇이 물건을 들고 있는 동안 쓰므로 카메라를 옮기지 않는다. 지금 자리의 사진에서 비어 있는 테이블 위만 고를 수 있다.
`question.Question`과 같은 이름으로 답을 받아 화면과 음성이 똑같이 다룬다.
"""

from __future__ import annotations

import cv2
import numpy as np

from .korean_text import put
from .question import ENTER, ESC, HEAD, ORANGE, SIDES, SPACE, WAIT
from .wrist_photo import UprightView

ROOM_MM = 80.0              # 점에서 이 거리 안이 비어 있어야 한다: 물건의 절반, 손가락, 놓을 때 벌리는 폭
STEP_MM = 30.0              # "왼쪽"이라고 할 때마다 옮기는 거리
FLAT_MM = 25.0              # 테이블 높이에서 이만큼까지는 테이블로 본다
HAND_MM = 150.0             # 테이블에서 이보다 높은 것은 그리퍼와 들고 있는 물건으로 본다. 그 아래는 보이지 않는 곳이다
HIDDEN, THINGS = 0.3, 0.03  # 둘레에서 안 보이는 곳과 다른 물건이 이 비율을 넘으면 거절한다
GREEN, RED = (80, 220, 80), (70, 70, 255)
WHY = {"out_of_view": "보신 곳이 로봇 카메라에 보이지 않습니다", "hidden": "그곳은 가려져서 비었는지 알 수 없습니다",
       "not_free": "그 자리에는 다른 물건이 있습니다", "edge": "테이블 끝에 너무 가깝습니다"}


class PlaceQuestion:
    """phase는 늘 ask이다. over면 끝났고 answer가 고른 점(없으면 None)이다."""

    def __init__(self, photo, eye, way, sample, now, table_z, table_box):
        """table_box: (x0, x1, y0, y1). 길이는 mm, 기준은 base_link"""
        self.photo, self.sample, self.t0 = photo, sample, now
        self.table_z, self.box, self.view = float(table_z), table_box, UprightView(photo)
        self.phase, self.over, self.answer, self.request, self.whole = "ask", False, None, None, None
        self.found, self.sel, self.note, self.problem = [], 0, "", ""
        self.surface = photo.surface
        self._set(self._on_table(np.asarray(eye, float), np.asarray(way, float)))

    def _on_table(self, start, way):
        """start에서 way로 가다가 테이블 높이와 만나는 곳, 없으면 None"""
        if abs(way[2]) < 1e-3:
            return None
        far = (self.table_z - start[2]) / way[2]
        return start + way * far if far > 0 else None

    def _set(self, spot):
        height, self.problem = self.look(spot)
        self.note = WHY.get(self.problem, "")
        self.found = [] if spot is None else [dict(kind="place", name="내려놓을 곳", point=np.array([spot[0], spot[1], height]), cut=False)]

    def look(self, spot):
        """그 점의 둘레를 사진으로 살펴본다: (테이블 높이, 문제)"""
        x0, x1, y0, y1 = self.box
        if spot is None or self.photo.surface != "table" or not (x0 <= spot[0] <= x1 and y0 <= spot[1] <= y1):
            return self.table_z, "out_of_view"
        side = np.arange(-ROOM_MM, ROOM_MM + 1, 10.0)
        dx, dy = (a.ravel() for a in np.meshgrid(side, side))
        near = np.hypot(dx, dy) <= ROOM_MM
        points = np.column_stack([spot[0] + dx[near], spot[1] + dy[near], np.full(near.sum(), self.table_z)])
        T, (rows, columns) = self.photo.T, self.photo.depth.shape
        q = (points - T[:3, 3]) @ T[:3, :3] @ self.photo.K.T
        u, v = (np.round(q[:, i] / q[:, 2]).astype(int) for i in (0, 1))
        inside = (q[:, 2] > 0) & (u >= 0) & (u < columns) & (v >= 0) & (v < rows)
        if not inside.all():
            return self.table_z, "out_of_view"
        far = self.photo.depth[v, u]
        high = self.photo.to_base(u, v, far)[:, 2] - self.table_z
        seen = (far > 0) & (high < HAND_MM)
        if (seen & (high > FLAT_MM)).mean() > THINGS:
            return self.table_z, "not_free"
        if (seen & (high < -FLAT_MM)).mean() > THINGS:
            return self.table_z, "edge"
        if (~seen).mean() > HIDDEN:
            return self.table_z, "hidden"
        return self.table_z + float(np.median(high[seen])), ""

    # ------------------------------------------------------------ 답 ---
    def move(self, side):
        """화면의 방향으로 점을 조금 옮기기. 테이블 사진은 늘 base의 +y가 위쪽이다"""
        if self.found:
            dx, dy = SIDES[side]
            self._set(self.found[0]["point"] + [dx * STEP_MM, -dy * STEP_MM, 0.0])

    def click(self, x, y):
        y -= HEAD
        if not 0 <= y < self.view.img.shape[0]:
            return
        u, v = self.view.raw(x, y)
        K, T = self.photo.K, self.photo.T
        self._set(self._on_table(T[:3, 3], T[:3, :3] @ [(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]))

    def key(self, key, now):
        if key in (ESC, ord("n"), ord("N"), ord("q")):
            self.over = True
        elif key in (*ENTER, SPACE, ord("y"), ord("Y")) and now - self.t0 > WAIT and self.found and not self.problem:
            self.answer, self.over = self.found[0], True

    def hear(self, action, now, number=0, side=""):
        if action == "CANCEL":
            self.over = True
        elif action == "YES":
            self.t0 = min(self.t0, now - 1.0)           # 질문을 듣고 한 답이라 기다릴 필요가 없다
            self.key(SPACE, now)
        elif action == "DIRECTION" and side in SIDES:
            self.move(side)

    def state(self):
        good = bool(self.found) and not self.problem
        return dict(stage="point", number=0, count=int(good), problem=self.problem, note=self.note)

    # ---------------------------------------------------------- 그림 ---
    def draw(self):
        img, color = self.view.img.copy(), RED if self.problem else GREEN
        if self.found and self.photo.surface == "table":
            spot = self.found[0]["point"]
            turn = np.linspace(0, 2 * np.pi, 49)
            ring = [self.view.seen(*self.photo.pixel(spot + [ROOM_MM * np.cos(a), ROOM_MM * np.sin(a), 0])) for a in turn]
            ring = np.clip(np.array(ring), -9999, 9999).astype(np.int32)
            u, v = map(int, np.clip(self.view.seen(*self.photo.pixel(spot)), -9999, 9999))
            for paint, thick in (((0, 0, 0), 7), (color, 3)):
                cv2.polylines(img, [ring], True, paint, thick, cv2.LINE_AA)
                cv2.drawMarker(img, (u, v), paint, cv2.MARKER_CROSS, 44, thick, cv2.LINE_AA)
        text = (self.note + ".   다른 곳을 고르세요") if self.problem else "여기에 내려놓을까요?   Y 또는 스페이스 = 네 (로봇이 움직입니다)", \
            "방향키 = 점을 3cm 옮기기   클릭 = 직접 고르기   N 또는 Esc = 그만두기"
        head = np.full((HEAD, img.shape[1], 3), 20, np.uint8)
        for i, t in enumerate(text):
            put(head, 12, 5 + 40 * i, t, 26, ORANGE)
        return np.vstack([head, img])
