#!/usr/bin/env python3
"""The app "아이트래킹": the live gaze on the picture of the workspace, with the calibration window inside it (menu).

    python3 robot_scan/gaze_app.py          # system python, NOT inside .venv (needs PyQt5)

This file only draws and passes on keys. The gaze, the questions and every robot check stay in gaze_live.py, robot_look.py and
scan_sweep.py; the calibration is calib_ui.py unchanged (it also still runs alone). gaze_live.py is started through app_link.py.
"로봇 정지" is NOT a safety function and does not replace the emergency stop.
Voice and grasping are not connected yet, and the screen says so.
"""
import argparse
import fcntl
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtGui, QtNetwork, QtWidgets
from PyQt5.QtCore import QPointF, QRectF, Qt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calib_ui as cu  # noqa: E402
import person  # noqa: E402

NAME = "아이트래킹"
RUN = Path(os.environ.get("XDG_RUNTIME_DIR") or "/dev/shm")
LIVE = RUN / "eyetrack_live_table.npy"   # written by live_table.py --share: BGR + how current each place is
SAVED = cu.ROOT / "results" / "gaze_app.json"
W, H = 1600, 900                         # everything is drawn in these units and scaled to the window
OLD = 20.0                               # min, the same as --max-age of fill_photos.py
HALF = 3.0                               # deg: half opening of the drawn gaze cone, about the worst error of a usable calibration
SIGMA = HALF / 2                         # deg: how fast the score falls off from the middle of the gaze
CYAN, INK, SOFT, CARD, EDGE = "#40e0ff", "#f0f4fa", "#a9b4c8", "#1c222e", "#3a4458"
GREEN, YELLOW, GREY = "#4ade80", "#facc15", "#6b7688"
ROBOT = {None: ("로봇 안 씀", GREY), "starting": ("로봇 준비 중", YELLOW), "planning": ("길 계산 중", YELLOW), "moving": ("로봇 이동 중", YELLOW),
         "settling": ("로봇 도착", YELLOW), "failed": ("로봇 멈춤", "#f87171"), "off": ("로봇 연결 끊김", "#f87171")}
KEYS = {Qt.Key_Space: 32, Qt.Key_Return: 13, Qt.Key_Enter: 13, Qt.Key_Escape: 27}
ONLY_MOD = {Qt.Key_Shift, Qt.Key_Control, Qt.Key_Alt, Qt.Key_AltGr, Qt.Key_Meta, Qt.Key_Hangul, Qt.Key_CapsLock}
DARK = f"""
QWidget#dark {{ background: #0f131b; }}
QWidget#dark QLabel {{ color: {INK}; font-size: 17px; }}
QWidget#dark QLabel#big {{ font-size: 30px; font-weight: 700; }}
QPushButton#b {{ background: #2a3140; color: {INK}; border: none; border-radius: 14px; padding: 14px 26px; font-size: 21px; font-weight: 700; }}
QPushButton#b:hover {{ background: #364056; }}
QPushButton#yes {{ background: {CYAN}; color: #07202a; border: none; border-radius: 14px; padding: 14px 26px; font-size: 21px; font-weight: 700; }}
QPushButton#red {{ background: #dc2626; color: white; border: none; border-radius: 14px; padding: 14px 26px; font-size: 21px; font-weight: 700; }}
QPushButton#red:disabled {{ background: #2a3140; color: {SOFT}; }}
QMenu {{ background: {CARD}; border: 1px solid {EDGE}; border-radius: 10px; padding: 8px; font-size: 18px; color: {INK}; }}
QMenu::item {{ padding: 11px 30px; border-radius: 7px; }}
QMenu::item:selected {{ background: #30405a; }}
QMenu::item:disabled {{ color: {SOFT}; }}
QMenu::separator {{ height: 1px; background: {EDGE}; margin: 7px 12px; }}
"""


def font(size, bold=False):
    f = QtGui.QFont("Noto Sans CJK KR")
    f.setPixelSize(size)
    f.setBold(bold)
    return f


def newest_scene():
    """(folder of the newest usable table scan, folder with the newest screen picture)"""
    scans = sorted(cu.SCANS.glob("*_sweep"), reverse=True)
    table = next((d for d in scans if ((cu.read_json(d / "mosaic/mosaic.json") or {}).get("table") or {}).get("covered", 0) >= cu.GOOD["table"]), None)
    return table, next((d for d in scans if (d / "mosaic/scene.png").exists() and (d / "mosaic/scene.json").exists()), None)


def scan_age(table):
    """Minutes since the photos of this scan. fill_photos.py does not move the robot when it is more than OLD."""
    return (time.time() - max((f.stat().st_mtime for f in (table / "snaps").iterdir()), default=0)) / 60


def scores(eye, way, objs, table_z):
    """[(share, off deg, object)] of the things the gaze cone touches, best first. A rule of thumb, not a measured probability."""
    out = []
    for x in objs:
        to = np.array([x["x"], x["y"], table_z + x["height"] / 2]) - eye
        far = np.linalg.norm(to)
        off = np.degrees(np.arccos(np.clip(to @ way / far, -1, 1)))
        if off - np.degrees(np.arctan(max(x["size"]) / 2 / far)) <= HALF:
            out.append((float(np.exp(-0.5 * (off / SIGMA) ** 2)), float(off), x))
    whole = sum(s for s, _, _ in out) or 1.0
    return sorted(((s / whole, off, x) for s, off, x in out), key=lambda a: -a[0])


class Scene(QtWidgets.QWidget):
    """The workspace picture with the gaze on it, drawn from what gaze_live.py tells."""
    start, stop, off, look, menu, table = (QtCore.pyqtSignal() for _ in range(6))

    def __init__(self):
        super().__init__()
        self.d, self.live, self.kind, self.said, self.show_scores = None, False, None, "", False
        self.ready, self.P, self.back, self.at, self.quad = False, None, None, None, None
        self.over, self.stamp, self.seen = None, None, None
        self.fine, self.note = False, ""                  # the finer picture is shown; one line about making it
        self.plan = None                                  # what fill_photos.py calculated, drawn on the picture
        self.moved = 0.0                                  # when the robot was last seen moving
        self.hot = {}                                     # name -> rectangle that can be clicked
        self.setMouseTracking(True)
        self.setMinimumSize(960, 540)
        self.timer = QtCore.QTimer(self, interval=300, timeout=self.table_now)
        self.timer.start()

    # ------------------------------------------------------------ picture ---
    def load(self, folder, fine=False):
        if folder is None:
            return
        for fine in ((True, False) if fine else (False,)):         # without a finer picture: the plain one
            at = folder / ("mosaic/fine" if fine else "mosaic")
            d, pic = cu.read_json(at / "scene.json"), QtGui.QPixmap(str(at / "scene.png"))
            if d and not pic.isNull():
                break
        else:
            return
        self.P, self.back, self.at, self.fine = np.array(d["P"]), pic, folder, fine
        x0, x1, y0, y1 = (cu.read_json(HERE / "workspace.json") or {}).get("table_box_mm", (-40, 930, -320, 330))
        self.quad = QtGui.QPolygonF([QPointF(*self.px(p)) for p in ((x0, y1, 0), (x1, y1, 0), (x1, y0, 0), (x0, y0, 0))])
        self.update()

    def px(self, p):
        q = self.P @ np.r_[np.asarray(p, float), 1.0]
        return q[:2] / q[2]

    def table_now(self):
        """What the robot camera has seen of the table since the start, laid on the picture."""
        if not self.live:
            return
        try:
            t = LIVE.stat().st_mtime
            if t == self.stamp or time.time() - t > 3:
                return
            a = np.load(LIVE)
        except (OSError, ValueError, EOFError):
            return
        self.stamp = t
        if self.seen is None or self.seen.shape != a.shape:
            self.seen = np.zeros_like(a)
        new = a[:, :, 3] > 0
        self.seen[new] = a[new]
        self.seen[new, 3] = 255
        self.keep = np.ascontiguousarray(self.seen)       # QImage does not copy
        h, w = self.keep.shape[:2]
        self.over = QtGui.QImage(self.keep.data, w, h, 4 * w, QtGui.QImage.Format_ARGB32).copy()
        self.update()

    def set_live(self, on, kind=None):
        self.live, self.kind = on, kind if on else None
        self.d = self.over = self.seen = self.stamp = None
        self.update()

    # -------------------------------------------------------------- mouse ---
    def frame(self):
        s = min(self.width() / W, self.height() / H)
        return s, (self.width() - s * W) / 2, (self.height() - s * H) / 2

    def under(self, e):
        s, x, y = self.frame()
        p = QPointF((e.x() - x) / s, (e.y() - y) / s)
        return next((n for n, r in self.hot.items() if r.contains(p)), None)

    def mouseMoveEvent(self, e):
        self.setCursor(Qt.PointingHandCursor if self.under(e) else Qt.ArrowCursor)

    def mousePressEvent(self, e):
        name = self.under(e) if e.button() == Qt.LeftButton else None
        if name:
            dict(start=self.start, stop=self.stop, off=self.off, look=self.look, menu=self.menu, table=self.table)[name].emit()

    # --------------------------------------------------------------- draw ---
    def paintEvent(self, _):
        g = QtGui.QPainter(self)
        g.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform | QtGui.QPainter.TextAntialiasing)
        g.fillRect(self.rect(), QtGui.QColor("#0b0f17"))
        s, x, y = self.frame()
        g.translate(x, y)
        g.scale(s, s)
        g.setClipRect(0, 0, W, H)
        self.hot, d = {}, self.d or {}
        if self.back:
            g.drawPixmap(QRectF(0, 0, W, H), self.back, QRectF(self.back.rect()))
            if self.over is not None:
                r = QRectF(self.over.rect())
                t = QtGui.QTransform()
                if QtGui.QTransform.quadToQuad(QtGui.QPolygonF([r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft()]), self.quad, t):
                    g.save()
                    g.setTransform(t, True)
                    g.drawImage(0, 0, self.over)
                    g.restore()
        shade = QtGui.QLinearGradient(0, 0, 0, H)
        for at, alpha in ((0, 235), (0.21, 0), (0.62, 0), (0.85, 245), (1, 250)):
            shade.setColorAt(at, QtGui.QColor(11, 15, 23, alpha))
        g.fillRect(QRectF(0, 0, W, H), shade)
        if self.back and d:
            self.draw_gaze(g, d)
        if self.back and self.plan:
            self.draw_plan(g)
        self.draw_top(g, d)
        self.draw_bottom(g, d)
        if self.show_scores and self.live and self.kind != "fill":
            self.draw_scores(g, d)

    def text(self, g, x, y, w, h, words, size, colour=INK, bold=False, flags=Qt.AlignLeft | Qt.AlignVCenter):
        """One line, made smaller when it does not fit."""
        while size > 14 and QtGui.QFontMetrics(font(size, bold)).horizontalAdvance(words) > w:
            size -= 1
        g.setFont(font(size, bold))
        g.setPen(QtGui.QColor(colour))
        g.drawText(QRectF(x, y, w, h), int(flags), words)

    def panel(self, g, r, fill=CARD, edge=EDGE, radius=18, alpha=242):
        c = QtGui.QColor(fill)
        c.setAlpha(alpha)
        g.setBrush(c)
        g.setPen(QtGui.QPen(QtGui.QColor(edge), 1.5) if edge else Qt.NoPen)
        g.drawRoundedRect(r, radius, radius)

    def draw_plan(self, g):
        """Way of the camera, where each photo looks, and the webcam with the room that is kept free around it."""
        p = self.plan
        at = lambda x: QPointF(*self.px(x))
        g.setBrush(Qt.NoBrush)
        g.setPen(QtGui.QPen(QtGui.QColor(CYAN), 2))
        g.drawPolyline(QtGui.QPolygonF([at(x) for x in p["line"]]))
        x, y, z = p["webcam"]
        g.setPen(QtGui.QPen(QtGui.QColor("#ff5a5a"), 3))
        g.drawLine(at((x, y, 0)), at((x, y, z)))
        for h in (0, z):
            g.drawPolygon(QtGui.QPolygonF([at((x + p["webcam_free"] * np.cos(t), y + p["webcam_free"] * np.sin(t), h)) for t in np.linspace(0, 2 * np.pi, 40)]))
        q = at((x, y, z))
        self.text(g, q.x() + 12, q.y() - 18, 120, 34, "웹캠", 20, "#ff8a8a", True)
        for s in p["shots"]:
            a, b = at(s["camera"]), at(s["looks_at"])
            done = s["n"] <= p.get("done", 0)
            g.setPen(QtGui.QPen(QtGui.QColor(GREY if done else GREEN), 2, Qt.DashLine))
            g.drawLine(a, b)
            r = QRectF(b.x() - 17, b.y() - 17, 34, 34)
            self.panel(g, r, GREY if done else GREEN, None, 17, 255)
            self.text(g, r.x(), r.y(), 34, 34, str(s["n"]), 20, "#07202a", True, Qt.AlignCenter)

    def draw_gaze(self, g, d):
        z0, objs = d.get("table_z") or 0.0, [x for x in d.get("objects") or [] if not x.get("stale")]
        for x in objs:                                    # what live_table.py found
            a = np.radians(x["angle"])
            u, v = np.array([np.cos(a), np.sin(a)]) * x["size"][0] / 2, np.array([-np.sin(a), np.cos(a)]) * x["size"][1] / 2
            c = np.array([x["x"], x["y"]])
            g.setBrush(Qt.NoBrush)
            g.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 150), 2))
            g.drawPolygon(QtGui.QPolygonF([QPointF(*self.px([*(c + i * u + j * v), z0 + x["height"]])) for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]))
        if d.get("eye") and d.get("hit"):
            eye, way, (kind, p) = np.array(d["eye"]), np.array(d["way"]), d["hit"]
            i, far = (0, p[0]) if kind == "wall" else (2, p[2])
            u = np.cross(way, [0, 0, 1.0])
            u /= np.linalg.norm(u)
            v, reach = np.cross(way, u), abs((far - eye[i]) / way[i])

            def ring(deg):
                out = []
                for t in np.linspace(0, 2 * np.pi, 60, endpoint=False):
                    w = way + np.tan(np.radians(deg)) * (np.cos(t) * u + np.sin(t) * v)
                    k = (far - eye[i]) / w[i] if abs(w[i]) > 1e-6 else -1
                    out.append(QPointF(*self.px(eye + w * (k if 0 < k < 1.6 * reach else 1.6 * reach))))
                return QtGui.QPolygonF(out)
            x, y = self.px(eye)
            tip = QPointF(np.clip(x, 60, W - 60), min(y, 706.0)) if np.isfinite([x, y]).all() else QPointF(W / 2, 706)
            spot = ring(HALF)
            path = QtGui.QPainterPath()                   # from the eye to the spot, round the outside
            path.addPolygon(self.hull([tip, *spot]))
            fill = QtGui.QLinearGradient(tip, QPointF(*self.px(p)))
            fill.setColorAt(0, QtGui.QColor(64, 224, 255, 150))
            fill.setColorAt(1, QtGui.QColor(64, 224, 255, 35))
            g.setPen(Qt.NoPen)
            g.fillPath(path, fill)
            g.setBrush(QtGui.QColor(64, 224, 255, 26))
            for deg in np.linspace(HALF, 0.3, 8):         # brighter towards the middle
                g.drawPolygon(ring(deg))
            g.setBrush(Qt.NoBrush)
            g.setPen(QtGui.QPen(QtGui.QColor(64, 224, 255, 150), 2))
            g.drawPolygon(spot)
            g.setPen(Qt.NoPen)
            for r, c in (((28, 18), "#ffffff"), ((14, 14), "#186096"), ((6, 6), "#0b1118")):
                g.setBrush(QtGui.QColor(c))
                g.drawEllipse(tip, *r)
        hit = next((x for x in objs if x["id"] == d.get("target")), None)
        if hit:
            p = QPointF(*self.px([hit["x"], hit["y"], z0 + hit["height"] / 2]))
            g.setBrush(Qt.NoBrush)
            g.setPen(QtGui.QPen(QtGui.QColor(CYAN), 7))
            g.drawEllipse(p, 46, 46)
            r = QRectF(p.x() + 66 if p.x() < 1100 else p.x() - 306, p.y() - 38, 240, 76)
            self.panel(g, r, radius=14)
            self.text(g, r.x() + 18, r.y() + 8, 210, 34, "보고 있는 물건", 23, bold=True)
            self.text(g, r.x() + 18, r.y() + 41, 210, 26, f"테이블 위, 높이 {max(hit['height'], 0) / 10:.0f}cm", 17, "#c3ccdb")
        if d.get("sure"):
            p = QPointF(*self.px(d["sure"][1]))
            g.setPen(QtGui.QPen(QtGui.QColor(GREEN), 7, Qt.SolidLine, Qt.RoundCap))
            for i in (1, -1):
                g.drawLine(p + QPointF(-16, -16 * i), p + QPointF(16, 16 * i))

    @staticmethod
    def hull(points):
        P = sorted((p.x(), p.y()) for p in points)

        def half(P):
            out = []
            for p in P:
                while len(out) > 1 and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) <= (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]):
                    out.pop()
                out.append(p)
            return out[:-1]
        return QtGui.QPolygonF([QPointF(*p) for p in half(P) + half(P[::-1])])

    def draw_top(self, g, d):
        self.text(g, 40, 30, 700, 60, "빈 곳 촬영" if self.kind == "fill" else "원하는 물건을 바라보세요", 42, bold=True)
        if self.at:
            old = "" if self.ready else "    새 스캔으로 그리는 중"
            self.text(g, 42, 92, 700, 30, f"배경: {cu.when(self.at.name)} 스캔 사진{' (정밀 맵)' if self.fine else ''}{old}", 18, SOFT)
        self.text(g, 42, 122, 700, 30, self.note, 18, YELLOW)
        robot = d.get("robot") if self.live else None
        words, col = ROBOT.get(robot, ("로봇 대기", GREEN))
        if d.get("away") and robot not in ("planning", "moving", "settling", "starting"):
            words, col = "로봇이 홈이 아님", YELLOW
        eyes = ("시선 꺼짐", GREY) if self.kind == "fill" else ("시선", GREEN) if d.get("face") else ("얼굴 안 보임" if d else "여는 중", YELLOW) if self.live else ("시선 꺼짐", GREY)
        x = W - 40
        for name, label, dot in (("menu", "☰  설정", None), (None, words, col), (None, "음성 연결 전", GREY), (None, *eyes), ("table", "점수표", "switch")):
            g.setFont(font(20))
            w = QtGui.QFontMetrics(font(20)).horizontalAdvance(label) + {None: 44, "switch": 104}.get(dot, 66)
            r = QRectF(x - w, 36, w, 50)
            self.panel(g, r, edge=None, radius=25)
            left = r.x() + 22
            if dot not in (None, "switch"):
                g.setBrush(QtGui.QColor(dot))
                g.drawEllipse(QPointF(left + 6, 61), 6, 6)
                left += 22
            self.text(g, left, 36, w, 50, label, 20)
            if dot == "switch":
                on, b = self.show_scores, QRectF(r.right() - 66, 48, 46, 26)
                self.panel(g, b, CYAN if on else "#4a5468", None, 13, 255)
                g.setBrush(QtGui.QColor("white"))
                g.drawEllipse(QPointF(b.right() - 13 if on else b.x() + 13, 61), 10, 10)
            if name:
                self.hot[name] = r
            x -= w + 12

    def draw_bottom(self, g, d):
        card, stop = QRectF(40, 752, 1230, 112), QRectF(1290, 752, 270, 112)
        moving = self.live and d.get("robot") in ("planning", "moving", "settling")
        self.panel(g, card)
        if not self.live:
            b = QRectF(card.right() - 250, card.y() + 18, 230, 76)
            self.text(g, 70, 768, 900, 28, "시선 보기가 꺼져 있습니다", 18, SOFT)
            self.text(g, 70, 798, 900, 50, self.said or "'시작'을 누르세요", 27, bold=True)
            self.panel(g, b, CYAN, None, 16, 255)
            self.text(g, b.x(), b.y(), b.width(), b.height(), "시작", 28, "#07202a", True, Qt.AlignCenter)
            self.hot["start"] = b
        else:
            b, g_, r_ = d.get("colour") or (120, 90, 60)
            g.setBrush(QtGui.QColor(int(r_), int(g_), int(b)))
            g.setPen(Qt.NoPen)
            g.drawRoundedRect(QRectF(58, 776, 10, 64), 5, 5)
            can = bool(d) and not d.get("asking") and not moving
            words = (d.get("text") or self.said or "여는 중입니다. 처음에는 조금 걸립니다").split("   ", 1)
            wide = 900 if can else 1150
            self.text(g, 90, 764 if len(words) > 1 else 782, wide, 48, words[0].strip(), 27, bold=True)
            if len(words) > 1:
                self.text(g, 90, 812, wide, 36, words[1].strip(), 20, "#c3ccdb")
            if can:
                b = QRectF(card.right() - 250, card.y() + 18, 230, 76)
                self.panel(g, b, CYAN, None, 16, 255)
                self.text(g, b.x(), b.y() + 8, b.width(), 34, "홈 위치로" if d.get("away") else "여기 확인하기", 23, "#07202a", True, Qt.AlignCenter)
                self.text(g, b.x(), b.y() + 41, b.width(), 24, "스페이스", 17, "#07202a", False, Qt.AlignCenter)
                self.hot["look"] = b
        # one place, two uses: red = stop the robot; while it stands still = end the gaze view. Not in the first second after a move:
        # a late press of "stop" must not close the view
        if moving:
            self.moved = time.time()
        off = self.live and not moving and time.time() - self.moved > 1.0
        big, small, col = (("로봇 정지", "아무 키나 눌러도 멈춤", "white") if moving else ("시선 보기 끄기", "로봇은 멈춰 있음", INK) if off else
                           ("로봇 정지", "지금은 멈춰 있음", SOFT))
        self.panel(g, stop, "#dc2626" if moving else "#2a3140", EDGE if off else None, 18, 255)
        self.text(g, stop.x() + 10, stop.y() + 20, 250, 44, big, 31, col, True, Qt.AlignCenter)
        self.text(g, stop.x() + 10, stop.y() + 66, 250, 26, small, 17, "white" if moving else SOFT, False, Qt.AlignCenter)
        if moving or off:
            self.hot["stop" if moving else "off"] = stop

    def draw_scores(self, g, d):
        got = scores(np.array(d["eye"]), np.array(d["way"]), [x for x in d.get("objects") or [] if not x.get("stale")], d.get("table_z") or 0.0)[:4] if d.get("eye") else []
        r = QRectF(1180, 440, 380, 78 + 44 * max(1, len(got)))
        self.panel(g, r)
        self.text(g, r.x() + 24, r.y() + 14, 330, 34, "보고 있을 가능성 (어림값)", 21, bold=True)
        if not got:
            self.text(g, r.x() + 24, r.y() + 56, 330, 34, "시선 안에 물건이 없습니다", 19, SOFT)
        for k, (share, _, x) in enumerate(got):
            y = r.y() + 58 + 44 * k
            self.text(g, r.x() + 24, y, 60, 34, f"{x['id']}번", 20, bold=True)
            self.panel(g, QRectF(r.x() + 90, y + 8, 200, 18), "#2a3140", None, 9, 255)
            if share > 0.03:
                self.panel(g, QRectF(r.x() + 90, y + 8, 200 * share, 18), CYAN, None, min(9, 100 * share), 255)
            self.text(g, r.x() + 300, y, 60, 34, f"{share:.0%}", 20, bold=True, flags=Qt.AlignRight | Qt.AlignVCenter)


class Picture(QtWidgets.QLabel):
    """A picture of gaze_live.py (the question about a place, the lens calibration); a click goes back in its own pixels."""
    clicked = QtCore.pyqtSignal(int, int)

    def __init__(self):
        super().__init__(alignment=Qt.AlignCenter)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.pic = QtGui.QPixmap()

    def put(self, data):
        self.pic.loadFromData(data)
        self.fit()

    def fit(self):
        if not self.pic.isNull():
            self.setPixmap(self.pic.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, _):
        self.fit()

    def mousePressEvent(self, e):
        if not self.pic.isNull() and e.button() == Qt.LeftButton:
            s = self.pic.size().scaled(self.size(), Qt.KeepAspectRatio)
            x, y = (e.x() - (self.width() - s.width()) / 2) / s.width(), (e.y() - (self.height() - s.height()) / 2) / s.height()
            if 0 <= x < 1 and 0 <= y < 1:
                self.clicked.emit(int(x * self.pic.width()), int(y * self.pic.height()))


class Calibration(cu.Window):
    """calib_ui.py inside the app. Only new: gaze_live.py runs through app_link.py, and the app hears what is said."""

    def __init__(self, args, app):
        self.app = app
        super().__init__(args)
        self.setWindowFlags(Qt.Widget)
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet(cu.STYLE)

    def launch(self, kind, cmds):
        out = []
        for c in cmds:
            c = [str(x) for x in c]
            i = next((i for i, x in enumerate(c) if x.endswith("gaze_live.py")), None)
            out.append(c if i is None else [*c[:i], str(HERE / "app_link.py"), self.app.listen(), *c[i:]])
        self.app.started(kind)
        super().launch(kind, out)

    def on_line(self, text):
        super().on_line(text)
        self.app.fill_says(text.strip())

    def on_end(self, runner, code):
        kind = self.kind
        super().on_end(runner, code)
        if not self.busy():
            self.app.ended(kind)
            if kind in ("plan", "fill"):
                self.app.fill_ended(kind, code == 0)

    def say(self, text, kind="info"):
        super().say(text, kind)
        self.app.said(text, kind)


class App(QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.server = self.link = self.folder = self.calib = self.maker = self.finer = None
        self.plan_next = False
        self.data, self.state = b"", {}
        self.setWindowTitle(NAME)
        self.setStyleSheet(DARK)
        self.pages = QtWidgets.QStackedWidget()
        self.setCentralWidget(self.pages)
        self.scene = Scene()
        self.pages.addWidget(self.scene)

        self.ask = QtWidgets.QWidget(objectName="dark")   # a picture of gaze_live.py with what can be answered
        lay = QtWidgets.QVBoxLayout(self.ask)
        lay.setContentsMargins(30, 22, 30, 26)
        self.title = QtWidgets.QLabel(objectName="big")
        self.pic = Picture()
        self.pic.clicked.connect(lambda x, y: self.send(click=[x, y]))
        row = QtWidgets.QHBoxLayout()
        self.yes, self.no = self.button("", "yes", lambda: self.send(key=32)), self.button("", "b", lambda: self.send(key=27))
        self.halt = self.button("로봇 정지", "red", self.stop_robot)
        for b, wide in ((self.yes, 3), (self.no, 2), (self.halt, 2)):
            row.addWidget(b, wide)
        lay.addWidget(self.title)
        lay.addWidget(self.pic, 1)
        lay.addLayout(row)
        self.pages.addWidget(self.ask)

        self.calib = Calibration(args, self)
        self.calib_page = QtWidgets.QWidget(objectName="dark")
        lay = QtWidgets.QVBoxLayout(self.calib_page)
        lay.setContentsMargins(24, 18, 24, 18)
        row = QtWidgets.QHBoxLayout()
        self.home = self.button("←  시선 화면으로", "b", self.show_scene)
        row.addWidget(self.home)
        row.addStretch(1)
        lay.addLayout(row)
        area = QtWidgets.QScrollArea(widgetResizable=True, frameShape=QtWidgets.QFrame.NoFrame)
        area.setStyleSheet("QScrollArea { background: #0f131b; }")
        middle = QtWidgets.QWidget(objectName="dark")
        side = QtWidgets.QHBoxLayout(middle)
        side.addStretch(1)
        side.addWidget(self.calib, 6)
        side.addStretch(1)
        self.calib.setMinimumWidth(760)
        area.setWidget(middle)
        lay.addWidget(area, 1)
        self.pages.addWidget(self.calib_page)

        s = self.scene
        s.start.connect(self.begin)
        s.stop.connect(lambda: self.calib.stop() if self.calib.kind == "fill" else self.stop_robot())
        s.off.connect(self.calib.stop)
        s.look.connect(lambda: self.send(key=32))
        s.menu.connect(self.menu)
        s.table.connect(self.switch_scores)
        saved = cu.read_json(SAVED) or {}
        s.show_scores, self.want_fine = bool(saved.get("scores")), bool(saved.get("fine"))
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.new_picture()
        self.calib.suggest()

    def button(self, words, name, do):
        b = QtWidgets.QPushButton(words, objectName=name)
        b.clicked.connect(do)
        b.setFocusPolicy(Qt.NoFocus)                      # a stray space must not press it
        return b

    # -------------------------------------------------------------- pages ---
    def show_scene(self):
        self.pages.setCurrentWidget(self.scene)

    def open_calibration(self, tick=None):
        if tick and not self.calib.busy():
            for k, b in self.calib.box.items():
                b.setChecked(k in tick)
        self.pages.setCurrentWidget(self.calib_page)

    def switch_scores(self):
        self.scene.show_scores = not self.scene.show_scores
        self.scene.update()
        self.save()

    def save(self):
        try:
            SAVED.parent.mkdir(exist_ok=True)
            SAVED.write_text(json.dumps(dict(scores=self.scene.show_scores, fine=self.want_fine)) + "\n")
        except OSError:
            pass

    def menu(self):
        c, m = self.calib, QtWidgets.QMenu(self)
        idle, s = not c.busy(), c.now
        good = dict(table=bool(s["table"]), wall=bool(s["wall"]), webcam=bool(s["webcam"] and not s["failed"] and not s["unconfirmed"]), gaze=c.gaze_ok)
        m.addAction("캘리브레이션").setEnabled(False)
        for key, name, _ in cu.ITEMS:
            m.addAction(f"{name}      {'완료' if good[key] else '필요함'}", lambda k=key: self.open_calibration([k])).setEnabled(idle)
        m.addAction("여러 개 골라 한 번에 하기", self.open_calibration).setEnabled(idle)
        m.addSeparator()
        table, shown = newest_scene()
        m.addAction("정밀 맵핑").setEnabled(False)
        if self.finer:
            m.addAction(f"만드는 중 {self.done}%      그만하기", self.stop_fine)
        else:
            made = table and table / "mosaic/fine/scene.json"
            state = "스캔이 없음" if not table else "이 스캔은 녹화가 없음" if not any((table / "bag").glob("*.mcap")) else ""
            words = state or (f"만들어 둠 ({time.strftime('%H:%M', time.localtime(made.stat().st_mtime))}), 다시 만들기" if made.exists() else "아직 없음, 약 1분")
            m.addAction(f"정밀 맵 만들기      {words}", self.make_fine).setEnabled(idle and not state)
        can = bool(table and (table / "mosaic/fine/goals.npz").exists())
        bag = bool(table and any((table / "bag").glob("*.mcap")))
        m.addAction(f"빈 곳 찍을 각도·경로 미리 보기      {'약 20초' if can else '정밀 맵도 함께 만듦, 약 1분'}", self.plan_photos).setEnabled(idle and (can or bag) and not self.finer)
        ready = can and (cu.read_json(table / "mosaic/fine/shots.json") or {}).get("shots")
        old = f", 테이블 촬영을 다시 해야 함 ({scan_age(table):.0f}분 지남)" if ready and scan_age(table) > OLD else ""
        m.addAction(f"로봇으로 빈 곳 촬영      {f'예상 {len(ready)}장{old}' if ready else '각도 계산을 먼저'}", self.show_plan).setEnabled(bool(idle and ready and not self.finer))
        a = m.addAction("정밀 맵으로 보기", self.switch_fine)
        a.setCheckable(True)
        a.setChecked(self.scene.fine)
        a.setEnabled(bool(shown and (shown / "mosaic/fine/scene.json").exists()))
        m.addSeparator()
        who = m.addMenu(f"보는 사람: {person.words(person.key())}")
        who.setEnabled(idle)
        for code in person.read()["codes"]:
            for glasses, words in ((False, "안경 안 씀"), (True, "안경 씀")):
                who.addAction(f"{code}, {words}", lambda a=code, b=glasses: self.choose(a, b))
        m.addAction("점수표 끄기" if self.scene.show_scores else "점수표 켜기", self.switch_scores)
        m.addAction("사용 방법 (캘리브레이션)", c.show_help)
        m.addSeparator()
        if not idle and c.kind == "live":
            m.addAction("시선 보기 끝내기", c.stop)
        m.addAction("앱 끄기", self.close)
        s, x, y = self.scene.frame()
        size = m.sizeHint()
        m.exec_(self.scene.mapToGlobal(QtCore.QPoint(int(x + s * (W - 40)) - size.width(), int(y + s * 94))))

    def choose(self, code, glasses):
        if not self.calib.busy():
            person.write(code, glasses)
            self.calib.fill_who()
            self.calib.refresh()
            self.calib.suggest()

    # ------------------------------------------------------------ running ---
    def begin(self):
        """The checks and the question about the robot are those of the calibration window."""
        c = self.calib
        c.refresh()
        c.live()
        if not c.busy() and not c.gaze_ok:
            self.open_calibration()

    def started(self, kind):
        self.home.setEnabled(kind in ("live", "gaze"))
        if kind == "fill":
            self.scene.set_live(True, kind)
            self.scene.d = dict(robot="moving", text="준비하는 중입니다. 곧 로봇이 움직입니다   비상정지를 잡으세요. 멈추려면 아무 키나 누르세요")
            self.show_scene()
        if kind in ("live", "gaze"):
            self.scene.set_live(True, kind)
            self.scene.said = "여는 중입니다. 처음에는 조금 걸립니다"
            self.show_scene()

    def ended(self, kind):
        self.home.setEnabled(True)
        self.close_link()
        self.scene.set_live(False)
        self.new_picture()
        if kind == "gaze" or kind == "live" and self.calib.reason:
            self.open_calibration()
        elif kind == "live":
            self.show_scene()

    def said(self, text, kind):
        """On the gaze page: what went wrong, or what is happening; otherwise what to do next here."""
        c = self.calib
        if kind != "bad" and c is not None and not c.busy():
            need = [n for k, n, _ in cu.ITEMS if c.box[k].isChecked()]
            text = f"먼저 '설정'에서 캘리브레이션을 하세요: {', '.join(need)}" if need else "준비됐습니다. '시작'을 누르세요"
        self.scene.said = " ".join(text.split("\n"))
        self.scene.update()

    def new_picture(self):
        """Show the newest picture; make it first when the newest scan has none (only calculates, about 15 s)."""
        table, scene = newest_scene()
        self.scene.ready = table is None or (table / "mosaic/scene.png").exists()
        self.scene.load(scene, self.want_fine)
        if self.scene.ready or self.maker or getattr(self, "tried", None) == table or not (cu.ROOT / ".venv-map/bin/python").exists():
            return
        self.tried = table
        self.maker = QtCore.QProcess(self)
        self.maker.finished.connect(self.made)
        self.maker.errorOccurred.connect(lambda _: self.made())
        self.maker.start(str(cu.ROOT / ".venv-map/bin/python"), [str(HERE / "scene_map.py"), str(table)])

    def made(self, *_):
        self.maker = None
        self.scene.load(newest_scene()[1], self.want_fine)
        self.scene.ready = True
        self.scene.update()

    # ----------------------------------------------------- the finer picture ---
    def make_fine(self):
        """fine_map.py on the recording of the newest scan. Low priority, so that a gaze view started meanwhile is not slowed down."""
        table = newest_scene()[0]
        if self.finer or not table:
            return
        self.done, self.words = 0, ""
        self.finer = p = QtCore.QProcess(self)
        p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        p.readyRead.connect(self.fine_says)
        p.finished.connect(lambda code, how: self.fine_done(code == 0 and how == QtCore.QProcess.NormalExit))
        p.errorOccurred.connect(lambda e: self.fine_done(False) if e == QtCore.QProcess.FailedToStart else None)
        # reading the recording needs the ROS packages
        p.start("bash", ["-c", 'source /opt/ros/jazzy/setup.bash; exec nice -n 15 "$@"', "fine", str(cu.ROOT / ".venv-map/bin/python"), "-u", str(HERE / "fine_map.py"), str(table)])
        self.fine_note("정밀 맵 만드는 중 0%")

    def fine_note(self, text):
        self.scene.note = text
        self.scene.update()

    def fine_says(self):
        self.words = (self.words + bytes(self.finer.readAll()).decode(errors="replace"))[-4000:]
        got = [x.split()[1] for x in self.words.split("\n")[:-1] if x.startswith("progress ")]
        if got:
            self.done = int(got[-1])
            self.fine_note(f"정밀 맵 만드는 중 {self.done}%")

    def fine_done(self, good):
        if not self.finer:                                # stopped by the user
            return
        self.finer = None
        if good:
            self.want_fine = True
            self.save()
            self.scene.load(newest_scene()[1], True)
            self.fine_note("")
            if self.plan_next and not self.calib.busy():
                QtCore.QTimer.singleShot(0, self.plan_photos)
        else:
            why = [x for x in self.words.strip().split("\n") if x and not x.startswith("progress ")][-1:]
            self.calib.log.appendPlainText("정밀 맵: " + "".join(why))
            self.fine_note("정밀 맵을 만들지 못했습니다. 전의 그림을 그대로 씁니다")
        self.plan_next = False

    # ------------------------------------------- photos of the empty places ---
    def fill(self, *more):
        """fill_photos.py like the scans: with the team's messages, to share the robot with the HMI's task executor."""
        team = f'f={cu.TEAM}; [ ! -f "$f" ] || source "$f"; exec "$@"'
        return ["/usr/bin/bash", "-c", team, "bash", "/usr/bin/python3", str(HERE / "fill_photos.py"), *more]

    def plan_photos(self):
        c = self.calib
        if c.busy() or c.blocked(True):
            return None if c.busy() else self.trouble(c.banner.text())
        table = newest_scene()[0]
        if not (table / "mosaic/fine/goals.npz").exists():
            self.plan_next = True                         # fine_done() goes on from there
            return self.make_fine()
        self.scene.plan, c.keys = None, []
        self.fine_note("빈 곳을 찍을 각도와 경로를 계산하는 중입니다. 로봇은 움직이지 않습니다")
        c.launch("plan", [self.fill()])

    def show_plan(self):
        """The calculated tour on the picture, its angles in a table, and the question before the robot moves."""
        c, table = self.calib, newest_scene()[0]
        p = cu.read_json(table / "mosaic/fine/shots.json") if table else None
        if not p or c.busy():
            return
        self.scene.plan = p
        self.show_scene()
        self.fine_note(f"빈 곳 촬영 예상: 사진 {len(p['shots'])}장, 약 {cu.clock(p['seconds'])}")
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("로봇으로 빈 곳 촬영")
        d.setStyleSheet(cu.STYLE)
        lay = QtWidgets.QVBoxLayout(d)
        lay.addWidget(QtWidgets.QLabel(f"예상: 사진 {len(p['shots'])}장, 약 {cu.clock(p['seconds'])}. 홈에서 출발해 홈으로 돌아옵니다.\n"
                                       "실제로는 한 장 찍을 때마다 맵에 넣고, 장애물을 피해 다음 자세와 길을 새로 정합니다.\n"
                                       "그래서 아래 각도와 뒤의 그림은 예상이고, 순서와 자세가 달라집니다. 갈 길이 없으면 홈으로 갑니다.\n"
                                       "빨간 원 안(웹캠 둘레)으로는 가지 않습니다.\n"
                                       + ("1번 사진으로 웹캠이 제자리에 있는지 먼저 확인합니다." if any(s["webcam"] for s in p["shots"]) else
                                          "주의: 안전한 자세에서 웹캠이 보이지 않아, 제자리에 있는지 확인하지 못합니다.")))
        t = QtWidgets.QTableWidget(len(p["shots"]), 6)
        t.setHorizontalHeaderLabels([f"{k}축 (도)" for k in range(1, 7)])
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for i, s in enumerate(p["shots"]):
            for k, q in enumerate(s["joints"]):
                x = QtWidgets.QTableWidgetItem(f"{q:.0f}")
                x.setTextAlignment(Qt.AlignCenter)
                t.setItem(i, k, x)
        t.setMinimumSize(660, 300)
        lay.addWidget(t)
        old = scan_age(table)
        go = QtWidgets.QPushButton("로봇 시작" if old <= OLD else "테이블 촬영하러 가기", objectName="go")
        go.setEnabled(old > OLD)
        go.setAutoDefault(False)
        boxes = [QtWidgets.QCheckBox(w) for w in ("비상정지를 잡은 사람이 있고, 끝날 때까지 지켜봄", "팔이 지나갈 곳에 사람과 물건이 없음",
                                                  "테이블 촬영 뒤로 물건과 웹캠을 옮기지 않았음", "찍히는 쪽(로봇 뒤, 책상 쪽)에 사람이 없음")]
        if old > OLD:
            boxes = []
            warn = QtWidgets.QLabel(f"지금은 로봇이 출발할 수 없습니다. 테이블을 촬영한 지 {old:.0f}분이 지났습니다.\n그 사이 물건이 옮겨졌으면 부딪힐 수 있어서, {OLD:.0f}분 안에 촬영한 것만 씁니다.\n"
                                    "순서: 테이블 촬영 → 빈 곳 찍을 각도·경로 미리 보기 → 로봇 시작")
            warn.setStyleSheet("background:#fde7e9; color:#9c1c26; border-radius:8px; padding:10px; font-weight:700;")
            lay.addWidget(warn)
        for b in boxes:
            b.toggled.connect(lambda _: go.setEnabled(all(x.isChecked() for x in boxes)))
            lay.addWidget(b)
        no = QtWidgets.QPushButton("닫기")
        no.setDefault(True)
        go.clicked.connect(d.accept)
        no.clicked.connect(d.reject)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(no, 1)
        row.addWidget(go, 1)
        lay.addLayout(row)
        if d.exec_() != QtWidgets.QDialog.Accepted or c.busy():
            return
        if old > OLD:
            return self.open_calibration(["table"])
        if c.blocked(True):
            return self.trouble(c.banner.text())
        if not cu.camera_on():
            return self.trouble("로봇 손목 카메라(RealSense) 프로그램이 꺼져 있습니다. 카메라를 켠 뒤 다시 하세요")
        c.keys = []
        c.launch("fill", [self.fill("--go", "--countdown", "5")])

    def fill_says(self, t):
        """One line of fill_photos.py."""
        s, p = self.scene, self.scene.plan
        if self.calib.kind in ("plan", "fill"):
            try:
                with (cu.ROOT / "results/fill_photos_log.txt").open("a") as f:      # why it stopped is needed later
                    f.write(f"{time.strftime('%m-%d %H:%M:%S')} {self.calib.kind}: {t}\n")
            except OSError:
                pass
        if self.calib.kind != "fill" or not s.live or not p:
            return
        if t.startswith("moving in"):
            words = f"{t.split()[2]}초 뒤 로봇이 움직입니다. 비상정지를 잡으세요"
        elif t.startswith("to photo"):
            table = newest_scene()[0]
            new = cu.read_json(table / "mosaic/fine/live.json") if table else None
            s.plan = p = new or p                         # the way really driven instead of the preview
            words = f"{t.split()[2].rstrip(':')}번 사진을 찍으러 가는 중입니다 (최대 {p.get('most', len(p['shots']))}장)"
        elif t.startswith("[") and "photo taken" in t:
            p["done"] = int(t[1:t.index("/")])
            words = f"{p['done']}번 사진을 맵에 넣고 다음 길을 찾는 중입니다. 로봇이 곧 다시 움직입니다"
        elif t.startswith("the camera saw something new"):
            words = "길에 새 물건이 보여 멈췄습니다. 다시 찍어 보고 피해서 곧 다시 움직입니다"
        elif t.startswith("people in the way"):
            words = "길에 사람이 있어 잠깐 기다립니다. 비켜 주면 로봇이 곧 다시 움직입니다"
        elif t.startswith("no free way on the map"):
            words = "빈 길을 찾지 못해 왔던 길로 홈에 돌아가는 중입니다"
        elif t.endswith("Going home"):
            words = ("웹캠이 보정한 자리에 없어" if t.startswith("the webcam") else "길에 새 물건이 자꾸 보여" if t.startswith("new things") else "다 찍었습니다." if t.startswith("all photos") else
                     "시간이 다 되어" if t.startswith("time") else "더 갈 수 있는 곳이 없어") + " 홈으로 돌아가는 중입니다"
        else:
            return
        s.d = dict(robot="moving", text=words + "   로봇 가까이 가지 마세요. 멈추려면 아무 키나 누르세요")
        s.update()

    def trouble(self, why):
        """In a window of its own: the yellow line alone was overlooked (2026-12-29)."""
        self.fine_note(why.replace("\n", " "))
        QtCore.QTimer.singleShot(0, lambda: QtWidgets.QMessageBox.warning(self, NAME, why))

    def fill_ended(self, kind, good):
        c = self.calib
        why = "정지했습니다. 팔은 멈춘 자리에 있습니다. 설정에서 '테이블 촬영'을 하면 먼저 홈으로 갑니다" if c.reason == "stopped by hand" else c.explain(c.reason).replace("\n", " ") if c.reason else "이유는 캘리브레이션 창의 '기록 보기'에 있습니다"
        if "PRESS THE EMERGENCY STOP" in c.reason:
            why = "정지 명령이 실패했습니다. 비상정지를 누르세요!"
        if kind == "plan":
            if good:
                return QtCore.QTimer.singleShot(0, self.show_plan)
            return self.trouble("로봇은 움직이지 않았습니다. " + why)
        self.scene.plan = None
        if not good:
            return self.trouble(why)
        self.fine_note("")
        self.make_fine()                              # the new photos go into the picture

    def stop_fine(self):
        p, self.finer, self.plan_next = self.finer, None, False
        if p:
            p.kill()
            p.waitForFinished(2000)
        self.fine_note("")

    def switch_fine(self):
        self.want_fine = not self.scene.fine
        self.save()
        self.scene.load(newest_scene()[1], self.want_fine)

    # --------------------------------------------------- link to gaze_live ---
    def listen(self):
        self.close_link()
        self.folder = tempfile.TemporaryDirectory(prefix="gaze_app_", dir=str(RUN))
        self.server = QtNetwork.QLocalServer(self)
        self.server.newConnection.connect(self.connected)
        self.server.listen(f"{self.folder.name}/s")
        return f"{self.folder.name}/s"

    def connected(self):
        self.link, self.data = self.server.nextPendingConnection(), b""
        self.link.readyRead.connect(self.read)

    def close_link(self):
        self.state = {}
        if self.server:
            self.server.close()
            self.folder.cleanup()
            self.server = self.link = self.folder = None

    def read(self):
        """Only the newest of each kind is shown when more have come in."""
        self.data += bytes(self.link.readAll())
        last, order = {}, None
        while len(self.data) >= 5:
            n, kind = struct.unpack("!Ic", self.data[:5])
            if len(self.data) < 5 + n:
                break
            last[kind], self.data, order = self.data[5:5 + n], self.data[5 + n:], kind
        if b"J" in last:
            self.state = self.scene.d = json.loads(last[b"J"])
            self.scene.update()
        if b"P" in last:
            p = last[b"P"]
            self.show_picture(p[1:1 + p[0]].decode(), p[1 + p[0]:])
        if order == b"J" and self.pages.currentWidget() is self.ask:
            self.show_scene()

    def show_picture(self, name, data):
        self.name = name
        title, yes, no = {"confirm place": ("여기가 맞나요?", "네, 맞아요  (스페이스)", "아니요  (Esc)")}.get(
            name, ("시선 보정", "계속  (스페이스)", "그만하기  (Esc)"))
        self.title.setText(title)
        self.yes.setText(yes)
        self.no.setText(no)
        self.pic.put(data)
        if self.pages.currentWidget() is not self.calib_page:
            self.pages.setCurrentWidget(self.ask)

    def send(self, **e):
        if self.link and self.link.state() == QtNetwork.QLocalSocket.ConnectedState:
            self.link.write((json.dumps(e) + "\n").encode())
            self.link.flush()

    def stop_robot(self):
        self.send(stop=True)

    def eventFilter(self, target, e):
        """Keys go to gaze_live.py wherever the focus is, but only those that mean something on the page shown."""
        if self.calib.busy() and self.calib.kind == "fill" and e.type() == QtCore.QEvent.KeyPress and not e.isAutoRepeat() and e.key() not in ONLY_MOD:
            self.calib.stop()                             # the robot takes photos: every key stops it
            return True
        if e.type() not in (QtCore.QEvent.KeyPress, QtCore.QEvent.ShortcutOverride) or not self.link or not isinstance(target, QtWidgets.QWidget) or target.window() is not self:
            return False
        page, k = self.pages.currentWidget(), e.key()
        if page is self.calib_page or k in ONLY_MOD:
            return False
        e.accept()
        if e.type() == QtCore.QEvent.ShortcutOverride or e.isAutoRepeat():
            return True
        key = KEYS.get(k, ord(e.text()) if e.text() and ord(e.text()[0]) < 128 and len(e.text()) == 1 else 0)
        if page is self.ask or self.state.get("robot") == "moving":
            self.send(key=key)                            # while the robot moves every key stops it
        elif key == 32 or key == 27 and self.state.get("asking"):
            self.send(key=key)
        return True

    def closeEvent(self, e):
        c = self.calib
        if c.robot_running():
            c.say("로봇을 쓰는 동안에는 닫을 수 없습니다. 먼저 '시선 보기 끝내기'나 '정지'를 누르세요.", "bad")
            QtWidgets.QMessageBox.information(self, NAME, "로봇을 쓰는 동안에는 닫을 수 없습니다.\n먼저 설정에서 '시선 보기 끝내기'를 누르거나, 캘리브레이션을 정지하세요.")
            e.ignore()
            return
        c.cam.stop()
        for r in c.runs:
            r.interrupt()
        if self.maker:
            self.maker.kill()
        self.stop_fine()
        e.accept()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan-script", default=str(HERE / "scan_sweep.py"), help="for tests without a robot")
    args = ap.parse_args()
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName(NAME)
    lock = open(RUN / "eyetrack_app.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        QtWidgets.QMessageBox.information(None, NAME, "이미 켜져 있습니다.")
        return
    w = App(args)
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):       # Ctrl+C, or its terminal was closed
        signal.signal(s, lambda *_: w.calib.stop() if w.calib.busy() else app.quit())
    w.resize(1440, 860)
    w.showMaximized()
    app.exec_()


if __name__ == "__main__":
    main()
