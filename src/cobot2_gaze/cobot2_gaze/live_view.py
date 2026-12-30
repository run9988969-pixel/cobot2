"""실시간 시선 화면: 테이블과 벽 사진 위에 지금 보는 곳을 그린다. 순수 Python이다."""

from __future__ import annotations

import cv2
import numpy as np

from .korean_text import legend, put
from .table_map import NEVER, NOW

RED, BLUE, GREEN, BROWN, ORANGE = (60, 40, 200), (150, 90, 30), (70, 120, 30), (20, 100, 170), (0, 90, 200)
VIOLET = (200, 40, 160)
NAMES = dict(table="테이블", wall="벽", box="박스")


def advice(face, h, target, objs, problem, old_webcam, calibrated, seen):
    """지금 알아야 할 것 한 줄과 배경색."""
    if not face:
        return "얼굴이 안 보입니다. 웹캠 앞에 서서 얼굴을 웹캠 쪽으로 두세요", RED
    if old_webcam:
        return "예전 웹캠 위치를 쓰고 있습니다. 웹캠을 옮겼다면 웹캠 위치를 다시 보정하세요", RED
    if not calibrated:
        return "이 사람의 시선 보정이 없어 위치가 많이 어긋납니다", BROWN
    if target:
        return f"{target['id']}번 물체를 보고 있습니다", GREEN
    if h is None:
        return "테이블과 벽이 아닌 곳을 보고 있습니다", BLUE
    if h[0] != "table":
        return "벽을 보고 있습니다" if h[0] == "wall" else "벽 왼쪽 박스를 보고 있습니다", BLUE
    if problem:
        return f"테이블을 보고 있습니다. 물체 위치를 받지 못하고 있습니다 ({problem})", BROWN
    if seen < 0.05:
        return "로봇 카메라가 테이블을 보고 있지 않아 물체가 표시되지 않습니다", BROWN
    return "테이블을 보고 있습니다. " + ("물체를 1초쯤 바라보면 골라집니다" if objs else "찾은 물체가 없습니다"), BLUE


class LiveView:
    def __init__(self, maps, height=640):
        f = maps.size[0] / 2 / np.tan(np.radians(maps.hfov / 2))
        self.K = np.array([[f, 0, maps.size[0] / 2], [0, f, maps.size[1] / 2], [0, 0, 1]])
        self.maps = maps
        x0, x1, y0, y1 = maps.picture_box
        img = maps.table_img
        k = height / img.shape[0]
        self.scan = cv2.resize(img, None, fx=k, fy=k)
        self.kx, self.ky = self.scan.shape[1] / (x1 - x0), self.scan.shape[0] / (y1 - y0)
        a, b, c, d = maps.table_box
        self.part = slice(round((y1 - d) * self.ky), round((y1 - c) * self.ky)), slice(round((a - x0) * self.kx), round((b - x0) * self.kx))
        grey = cv2.cvtColor(cv2.cvtColor(self.scan, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        self.pale = (0.35 * grey + 0.35 * self.scan + 0.3 * 255 * 0.45).astype(np.uint8)
        self.table, self.live = self.scan, False
        self.wall = None
        if maps.wall_img is not None:
            k = height / maps.wall_img.shape[0]
            self.wall = cv2.resize(maps.wall_img, None, fx=k, fy=k)
            wy0, wy1, wz0, wz1 = maps.wall_box
            self.wx, self.wz = self.wall.shape[1] / (wy1 - wy0), self.wall.shape[0] / (wz1 - wz0)

    def show_table(self, picture):
        """table_scene_node의 사진(BGR + 얼마나 최신인지). None이면 스캔 사진으로 돌아간다."""
        self.live = picture is not None
        if not self.live:
            self.table = self.scan
            return
        out = self.pale.copy()
        part = out[self.part]                    # 같은 메모리라 여기에 칠하면 out에 칠해진다
        size = part.shape[1::-1]
        fresh = cv2.resize(picture[:, :, 3], size, interpolation=cv2.INTER_NEAREST)
        part[fresh != NEVER] = cv2.resize(picture[:, :, :3], size)[fresh != NEVER]
        part[cv2.morphologyEx((fresh == NOW).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = (255, 200, 0)
        self.table = out

    def table_px(self, p):
        return int((p[0] - self.maps.picture_box[0]) * self.kx), int((self.maps.picture_box[3] - p[1]) * self.ky)

    def wall_px(self, p):
        return int((self.maps.wall_box[1] - p[1]) * self.wx), int((self.maps.wall_box[3] - p[2]) * self.wz)

    def _at(self, tv, wv, kind, p):
        """(그릴 사진, 화소). 벽 사진이 없으면 (None, None)"""
        if kind not in ("wall", "drawer"):
            return tv, self.table_px(p)
        return (wv, self.wall_px(p)) if kind == "wall" and wv is not None else (None, None)

    def thumbnail(self, frame, eye=None, way=None):
        """작은 웹캠 화면. 눈에서 시선 쪽으로 화살표를 그린다."""
        small = cv2.resize(frame, (320, 180))
        if eye is not None:
            T = self.maps.T_base_webcam
            a, b = (self.K @ (T[:3, :3].T @ (np.asarray(p, float) - T[:3, 3])) for p in (eye, eye + 150 * way))
            if a[2] > 0 and b[2] > 0:
                k = 320 / self.maps.size[0]
                a, b = (tuple(int(v) for v in np.clip(p[:2] / p[2] * k, -999, 999)) for p in (a, b))
                cv2.arrowedLine(small, a, b, (0, 0, 255), 2, tipLength=0.25)
        return small

    def draw(self, *, text, trail, spot, objects, target, was, sure, webcam, info, keys, dot=None, more=""):
        """trail: 지난 점들 [(종류, 위치)], spot: 지금 점, was: 방금 본 (벽, 물체), sure: 확정한 (종류, 위치), keys: 키 설명, dot: 정확도 검사에서 볼 (점, 기록 중인지)"""
        tv, wv = self.table.copy(), None if self.wall is None else self.wall.copy()
        for kind, p in trail:
            img, at = self._at(tv, wv, kind, p)
            if img is not None:
                cv2.circle(img, at, 3, (0, 200, 255), -1)
        if spot:
            img, at = self._at(tv, wv, *spot)
            if img is not None:
                cv2.circle(img, at, 14, (0, 0, 255), 3)
        for o in objects:
            on = target is not None and o["id"] == target["id"]
            color = (0, 0, 255) if on else (140, 140, 140) if o["stale"] or o["at_edge"] else (0, 200, 0)
            box = cv2.boxPoints(((o["x"], o["y"]), tuple(o["size"]), o["angle"]))
            cv2.polylines(tv, [np.array([self.table_px(q) for q in box], np.int32)], True, color, 4 if on else 2)
            put(tv, *self.table_px((o["x"] + 25, o["y"] + 40)), f"{o['id']}번", 19, (255, 255, 255), edge=tuple(int(c * 0.5) for c in color))
        wall_look, object_look = was
        for kind, look, what in (("wall", wall_look, "곳"), ("table", None if target else object_look, "물체")):
            if look is None:
                continue
            age, p = look
            img, at = self._at(tv, wv, kind, p)
            if img is not None:
                cv2.circle(img, at, 26, VIOLET, 4)
                put(img, at[0] + 32, at[1] - 14, f"{age:.0f}초 전에 본 {what}", 20, (255, 255, 255), edge=VIOLET)
        if sure:
            img, at = self._at(tv, wv, *sure)
            if img is not None:
                cv2.drawMarker(img, at, (0, 170, 0), cv2.MARKER_TILTED_CROSS, 30, 6)
                put(img, at[0] + 22, at[1] + 8, "확정한 곳", 20, (255, 255, 255), edge=(0, 110, 0))
        if dot:
            cv2.circle(tv, self.table_px(dot[0]), 20, (255, 0, 255) if dot[1] else (255, 180, 255), 4)
        put(tv, 10, 8, "테이블: 하늘색 선 안쪽 = 지금 카메라에 보이는 곳" if self.live else "테이블: 스캔 사진 (실시간 아님)", 19,
            (255, 255, 255), edge=(30, 110, 30) if self.live else (60, 60, 60))
        if wv is not None:
            put(wv, 10, 8, "벽: 스캔 사진 (실시간 아님)", 19, (255, 255, 255), edge=(60, 60, 60))
        top = tv if wv is None else np.hstack([tv, np.full((tv.shape[0], 12, 3), 255, np.uint8), wv])
        bar = np.full((190, top.shape[1], 3), 255, np.uint8)
        if webcam is not None:
            bar[5:185, 5:325] = webcam
        legend(bar, 345, 14, [((0, 0, 255), "빨간 원 = 보고 있는 곳, 빨간 상자 = 보고 있는 물체"), (VIOLET, "보라 원 = 방금 본 곳 (15초)")], 19)
        legend(bar, 345, 48, [((0, 200, 0), "지금 보이는 물체"), ((140, 140, 140), "가려졌거나 가장자리에 있는 물체")], 19)
        put(bar, 345, 100, keys, 19, (60, 60, 60))
        put(bar, 345, 134, info, 15, (130, 130, 130))
        put(bar, 345, 160, more, 14, (130, 130, 130))
        head = np.full((52, top.shape[1], 3), text[1], np.uint8)
        put(head, 14, 9, text[0], 23, (255, 255, 255))
        return np.vstack([head, top, bar])
