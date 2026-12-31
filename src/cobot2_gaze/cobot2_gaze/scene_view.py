"""앱의 시선 화면: 작업 공간 그림 위에 지금 보는 곳을 원뿔로 그린다. 받은 숫자를 그리고 누른 곳을 알릴 뿐, ROS도 로봇도 모른다."""

from __future__ import annotations

import time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import QPointF, QRectF, Qt

from . import arm_model as arm

W, H = 1600, 900                # 이 크기로 그리고 창에 맞춰 늘린다
HALF = 3.0                      # 도: 그리는 시선 원뿔의 반폭. 쓸 만한 보정의 큰 오차쯤이다
SIGMA = HALF / 2                # 도: 시선 가운데에서 멀어질 때 점수가 줄어드는 정도
FEED_S = 3.0                    # 소식이 이만큼 끊기면 오래된 것으로 본다
CYAN, INK, SOFT, CARD, EDGE = "#40e0ff", "#f0f4fa", "#a9b4c8", "#1c222e", "#3a4458"
GREEN, YELLOW, GREY = "#4ade80", "#facc15", "#6b7688"
LEVEL = dict(info="#1e5a96", good="#1e7846", warn="#b45a14", bad="#c8283c")
BUSY = ("planning", "moving", "settling")
ROBOT = {"": ("로봇 안 씀", GREY), "starting": ("로봇 준비 중", YELLOW), "planning": ("길 계산 중", YELLOW), "moving": ("로봇 이동 중", YELLOW),
         "settling": ("로봇 도착", YELLOW), "failed": ("로봇 멈춤", "#f87171")}
VOICE = dict(starting=("음성 준비 중", YELLOW), waiting=("음성: '로키'라고 부르세요", GREEN), listening=("듣는 중", CYAN), working=("알아듣는 중", YELLOW),
             mic_error=("마이크 오류", "#f87171"))


def font(size, bold=False):
    f = QtGui.QFont("Noto Sans CJK KR")
    f.setPixelSize(size)
    f.setBold(bold)
    return f


def scores(eye, way, objs, table_z):
    """시선 원뿔에 닿는 물건 [(몫, 벗어난 각도, 물건)], 큰 것부터. 어림값이며 잰 확률이 아니다."""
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
    """작업 공간 그림과 시선"""
    start, stop, off, look, menu, table, home = (QtCore.pyqtSignal() for _ in range(7))

    def __init__(self):
        super().__init__()
        self.d, self.live, self.said, self.show_scores = None, False, "", False      # d: 시선 노드가 알린 것
        self.objects, self.table_z, self.voice = [], 0.0, None                          # voice: (VoiceStatus.state, 받은 시각)
        self.P, self.back, self.quad, self.words, self.over, self.seen = None, None, None, "", None, None
        self.rings, self.show_reach = {}, dict(far=True, down=True)       # 로봇이 닿는 범위: 이름 → (그림 위의 점들, 설명)
        self.job = None                                   # 정밀 맵을 만드는 동안: (제목, 지금 하는 일, 버튼 글, 로봇이 움직이는지)
        self.moved = 0.0                                  # 로봇이 마지막으로 움직인 때
        self.hot = {}                                     # 이름 → 누를 수 있는 네모
        self.setMouseTracking(True)
        self.setMinimumSize(960, 540)

    # ------------------------------------------------------------ 그림 ---
    def load(self, picture, d, table_box, words, wall_x=927.0):
        """배경 그림. d: scene.json, table_box: 테이블 x0, x1, y0, y1, words: 언제 찍은 것인지, wall_x: 벽의 자리"""
        self.P, self.back, self.words = np.array(d["P"]), picture, words
        x0, x1, y0, y1 = table_box
        self.quad = QtGui.QPolygonF([QPointF(*self.px(p)) for p in ((x0, y1, 0), (x1, y1, 0), (x1, y0, 0), (x0, y0, 0))])
        turn = np.radians(np.arange(0, 361, 2))
        self.rings = {}
        for key, down, name in (("far", False, "로봇 손끝(TCP)이 닿는 끝"), ("down", True, "수직으로 내려서 닿는 끝")):
            r = arm.reach(0.0, down)
            P = np.column_stack([np.minimum(r * np.cos(turn), wall_x), r * np.sin(turn), np.zeros(len(turn)), np.ones(len(turn))])      # 벽에서 끊는다
            q = P @ self.P.T
            seen = q[:, 2] > 1e-6 * np.abs(q[:, 2]).max()
            self.rings[key] = [QPointF(*(a[:2] / a[2])) if ok else None for a, ok in zip(q, seen)], name
        self.update()

    def px(self, p):
        q = self.P @ np.r_[np.asarray(p, float), 1.0]
        return q[:2] / q[2]

    def show_table(self, a):
        """켠 뒤로 로봇 카메라가 본 테이블(BGR + 얼마나 최신인지)을 그림 위에 겹친다."""
        if not self.live:
            return
        if self.seen is None or self.seen.shape != a.shape:
            self.seen = np.zeros_like(a)
        new = a[:, :, 3] > 0
        self.seen[new] = a[new]
        self.seen[new, 3] = 255
        h, w = self.seen.shape[:2]
        self.over = QtGui.QImage(np.ascontiguousarray(self.seen).data, w, h, 4 * w, QtGui.QImage.Format_ARGB32).copy()
        self.update()

    def set_live(self, on):
        self.live, self.d, self.over, self.seen, self.objects = on, None, None, None, []
        self.update()

    # ---------------------------------------------------------- 마우스 ---
    def frame(self):
        s = min(self.width() / W, self.height() / H)
        return s, (self.width() - s * W) / 2, (self.height() - s * H) / 2

    def under(self, e):
        s, x, y = self.frame()
        p = QPointF((e.x() - x) / s, (e.y() - y) / s)
        return next((n for n, r in self.hot.items() if r.contains(p)), None)

    def mouseMoveEvent(self, e):  # noqa: N802
        self.setCursor(Qt.PointingHandCursor if self.under(e) else Qt.ArrowCursor)

    def mousePressEvent(self, e):  # noqa: N802
        name = self.under(e) if e.button() == Qt.LeftButton else None
        if name:
            dict(start=self.start, stop=self.stop, off=self.off, look=self.look, menu=self.menu, table=self.table, home=self.home)[name].emit()

    # ---------------------------------------------------------- 그리기 ---
    def paintEvent(self, _):  # noqa: N802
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
        if self.back:
            self.draw_reach(g)
        if self.back and d:
            self.draw_gaze(g, d)
        self.draw_top(g, d)
        self.draw_bottom(g, d)
        if self.show_scores and self.live:
            self.draw_scores(g, d)

    def text(self, g, x, y, w, h, words, size, colour=INK, bold=False, flags=Qt.AlignLeft | Qt.AlignVCenter):
        """한 줄. 칸을 넘으면 작게 쓴다."""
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

    def draw_gaze(self, g, d):
        z0, objs = self.table_z, [x for x in self.objects if not x["stale"]]
        for x in objs:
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
            path = QtGui.QPainterPath()                   # 눈에서 보는 곳까지의 바깥선
            path.addPolygon(self.hull([tip, *spot]))
            fill = QtGui.QLinearGradient(tip, QPointF(*self.px(p)))
            fill.setColorAt(0, QtGui.QColor(64, 224, 255, 150))
            fill.setColorAt(1, QtGui.QColor(64, 224, 255, 35))
            g.setPen(Qt.NoPen)
            g.fillPath(path, fill)
            g.setBrush(QtGui.QColor(64, 224, 255, 26))
            for deg in np.linspace(HALF, 0.3, 8):         # 가운데로 갈수록 밝게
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
            p = QPointF(*self.px(d["sure"]))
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

    def draw_reach(self, g):
        """로봇이 닿는 범위의 경계를 테이블 높이에 점선으로 긋는다."""
        for key, (points, name) in self.rings.items():
            if not self.show_reach[key]:
                continue
            colour, wide, dash = ("#ff3b30", 5, [3, 2.4]) if key == "far" else ("#e8453c", 3.5, [2, 2])       # 바깥은 굵고 길게, 안쪽은 가늘고 짧게
            pen = QtGui.QPen(QtGui.QColor(colour), wide, Qt.CustomDashLine, Qt.FlatCap, Qt.RoundJoin)
            pen.setDashPattern(dash)
            g.setPen(pen)
            g.setBrush(Qt.NoBrush)
            path, drawing = QtGui.QPainterPath(), False
            for p in points:
                if p is not None:
                    path.lineTo(p) if drawing else path.moveTo(p)
                drawing = p is not None
            g.drawPath(path)
            inside = [p for p in points if p is not None and 40 < p.x() < W - 330 and 250 < p.y() < 700]
            if inside:
                p = max(inside, key=lambda p: p.y())
                r = QRectF(p.x() + 10, p.y() + 8, 26 + QtGui.QFontMetrics(font(16)).horizontalAdvance(name), 30)
                self.panel(g, r, edge=None, radius=8, alpha=200)
                self.text(g, r.x() + 13, r.y(), r.width(), 30, name, 16, colour)

    def draw_top(self, g, d):
        self.text(g, 40, 30, 700, 60, "원하는 물건을 바라보세요", 42, bold=True)
        self.text(g, 42, 92, 700, 30, self.words or "아직 배경 그림이 없습니다. 테이블을 스캔하면 생깁니다", 18, SOFT)
        robot = d.get("robot", "") if self.live else ""
        words, col = ROBOT.get(robot, ("로봇 대기", GREEN))
        if d.get("away") and robot not in (*BUSY, "starting"):
            words, col = "로봇이 대기 자세가 아님", YELLOW
        if self.job and self.job[3]:
            words, col = "로봇 이동 중", YELLOW
        voice = VOICE.get(self.voice[0]) if self.voice and time.monotonic() - self.voice[1] < FEED_S else None
        eyes = ("시선", GREEN) if d.get("face") else ("얼굴 안 보임" if d else "여는 중", YELLOW) if self.live else ("시선 꺼짐", GREY)
        x = W - 40
        for name, label, dot in (("menu", "☰  설정", None), (None, words, col), (None, *(voice or ("음성 꺼짐", GREY))), (None, *eyes), ("table", "점수표", "switch")):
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
        moving = self.live and d.get("robot") in BUSY
        self.panel(g, card)
        if self.job:
            head, now, button, robot = self.job
            self.text(g, 70, 762, 1170, 44, head, 27, bold=True)
            self.text(g, 70, 808, 1170, 44, now, 22, YELLOW if robot else "#c3ccdb")
            self.panel(g, stop, "#dc2626" if robot else "#2a3140", EDGE if button and not robot else None, 18, 255)
            self.text(g, stop.x() + 10, stop.y() + 20, 250, 44, button or "그리는 중", 31, "white" if robot else INK if button else SOFT, True, Qt.AlignCenter)
            self.text(g, stop.x() + 10, stop.y() + 66, 250, 26, "아무 키나 눌러도 멈춤" if robot else "로봇은 멈춰 있음", 17, "white" if robot else SOFT, False, Qt.AlignCenter)
            if button:
                self.hot["off"] = stop
            return
        if not self.live:
            b = QRectF(card.right() - 250, card.y() + 18, 230, 76)
            self.text(g, 70, 768, 900, 28, "시선 보기가 꺼져 있습니다", 18, SOFT)
            self.text(g, 70, 798, 900, 50, self.said or "'시작'을 누르세요", 27, bold=True)
            self.panel(g, b, CYAN, None, 16, 255)
            self.text(g, b.x(), b.y(), b.width(), b.height(), "시작", 28, "#07202a", True, Qt.AlignCenter)
            self.hot["start"] = b
        else:
            g.setBrush(QtGui.QColor(LEVEL.get(d.get("level"), LEVEL["info"])))
            g.setPen(Qt.NoPen)
            g.drawRoundedRect(QRectF(58, 776, 10, 64), 5, 5)
            can = bool(d) and not d["asking"] and not moving
            words = (d.get("text") or self.said or "여는 중입니다. 처음에는 조금 걸립니다").split("   ", 1)
            wide = 900 if can else 1150
            self.text(g, 90, 764 if len(words) > 1 else 782, wide, 48, words[0].strip(), 27, bold=True)
            if len(words) > 1:
                self.text(g, 90, 812, wide, 36, words[1].strip(), 20, "#c3ccdb")
            if can:
                b = QRectF(card.right() - 250, card.y() + 18, 230, 76)
                self.panel(g, b, CYAN, None, 16, 255)
                self.text(g, b.x(), b.y() + 8, b.width(), 34, "대기 자세로" if d.get("away") else "여기 확인하기", 23, "#07202a", True, Qt.AlignCenter)
                self.text(g, b.x(), b.y() + 41, b.width(), 24, "스페이스", 17, "#07202a", False, Qt.AlignCenter)
                self.hot["look"] = b
        if not self.live:
            self.panel(g, stop, "#2a3140", EDGE, 18, 255)
            self.text(g, stop.x() + 10, stop.y() + 20, 250, 44, "시작 자세로", 31, INK, True, Qt.AlignCenter)
            self.text(g, stop.x() + 10, stop.y() + 66, 250, 26, "확인한 뒤 로봇이 움직임", 17, SOFT, False, Qt.AlignCenter)
            self.hot["home"] = stop
            return
        # 한자리를 둘로 쓴다: 움직이면 로봇 정지, 서 있으면 시선 보기 끄기. 멈춘 직후 1초는 늦게 누른 정지가 화면을 끄지 않게 둘 다 받지 않는다
        if moving:
            self.moved = time.monotonic()
        off = self.live and not moving and time.monotonic() - self.moved > 1.0
        big, small, col = (("로봇 정지", "아무 키나 눌러도 멈춤", "white") if moving else ("시선 보기 끄기", "로봇은 멈춰 있음", INK) if off else
                           ("로봇 정지", "지금은 멈춰 있음", SOFT))
        self.panel(g, stop, "#dc2626" if moving else "#2a3140", EDGE if off else None, 18, 255)
        self.text(g, stop.x() + 10, stop.y() + 20, 250, 44, big, 31, col, True, Qt.AlignCenter)
        self.text(g, stop.x() + 10, stop.y() + 66, 250, 26, small, 17, "white" if moving else SOFT, False, Qt.AlignCenter)
        if moving or off:
            self.hot["stop" if moving else "off"] = stop

    def draw_scores(self, g, d):
        got = scores(np.array(d["eye"]), np.array(d["way"]), [x for x in self.objects if not x["stale"]], self.table_z)[:4] if d.get("eye") else []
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
    """시선 노드가 보낸 그림(물건 질문, 렌즈 보정). 누른 곳은 그 그림의 화소로 알린다."""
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

    def resizeEvent(self, _):  # noqa: N802
        self.fit()

    def mousePressEvent(self, e):  # noqa: N802
        if not self.pic.isNull() and e.button() == Qt.LeftButton:
            s = self.pic.size().scaled(self.size(), Qt.KeepAspectRatio)
            x, y = (e.x() - (self.width() - s.width()) / 2) / s.width(), (e.y() - (self.height() - s.height()) / 2) / s.height()
            if 0 <= x < 1 and 0 <= y < 1:
                self.clicked.emit(int(x * self.pic.width()), int(y * self.pic.height()))
