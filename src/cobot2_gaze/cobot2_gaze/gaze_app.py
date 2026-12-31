"""아이트래킹 앱: 작업 공간 그림 위의 시선 화면과, 설정 안의 캘리브레이션 창.

그리고 키를 전할 뿐이다. 시선 계산과 질문은 `gaze_node`, 학습 자료는 `collect_node`, 스캔은 `scan_node`가 하고 로봇은 작업 실행기만 움직인다.
"로봇 정지"는 비상정지를 대신하지 않는다. 앱이 사라지면 두 노드가 스스로 로봇을 멈춘다.
"""

from __future__ import annotations

import signal
import sys
import time

from cobot2_msgs.msg import GazeInput
import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt
import rclpy
from rclpy.signals import SignalHandlerOptions

from .app_link import AppLink
from .calibration_window import GAPS, HOME, use_own_qt, when, Window
from .calibration_words import ITEMS, STYLE
from .data_store import DataStore, in_korean
from .fine_picture import source
from .gaze_geometry import to_objects
from .json_files import read_json, save_json
from .scene_view import CARD, CYAN, EDGE, H, INK, Picture, Scene, SOFT, W
from .solid_view import read_solid, SolidView

NAME = "아이트래킹"
TABLE_BOX, WALL_X = (-40, 930, -320, 330), 927.0       # workspace.json에 없을 때의 테이블과 벽
KEYS = {Qt.Key_Space: 32, Qt.Key_Return: 13, Qt.Key_Enter: 13, Qt.Key_Escape: 27}
ARROWS = {Qt.Key_Left: "left", Qt.Key_Up: "up", Qt.Key_Right: "right", Qt.Key_Down: "down"}
ONLY_MOD = {Qt.Key_Shift, Qt.Key_Control, Qt.Key_Alt, Qt.Key_AltGr, Qt.Key_Meta, Qt.Key_Hangul, Qt.Key_CapsLock, Qt.Key_NumLock}
# 노드가 보낸 그림의 이름: (제목, 스페이스 버튼, Esc 버튼, 로봇을 쓰는지)
TITLES = dict(question=("여기가 맞나요?", "네, 맞아요  (스페이스)", "아니요  (Esc)", True), lens=("시선 보정", "계속  (스페이스)", "그만하기  (Esc)", True),
              test=("정확도 검사", "", "그만하기  (Esc)", False), result=("정확도 검사 결과", "", "닫기  (Esc)", False),
              collect=("학습 자료 모으기", "보고 있어요  (스페이스)", "그만하기  (Esc)", False))
MADE = dict(fine_picture="정밀 맵", solid_map="3D 맵")          # 만드는 프로그램: 이름
SHOWN = ("live", "gaze", "test", "collect")     # 앱에 그림을 보내는 일
DARK = f"""
QWidget#dark {{ background: #0f131b; }}
QWidget#dark QLabel#big {{ color: {INK}; font-size: 30px; font-weight: 700; }}
QWidget#dark QLabel#small {{ color: {SOFT}; font-size: 17px; }}
QPushButton#b {{ background: #2a3140; color: {INK}; border: none; border-radius: 14px; padding: 14px 26px; font-size: 21px; font-weight: 700; }}
QPushButton#b:hover {{ background: #364056; }}
QPushButton#b:disabled {{ color: {SOFT}; }}
QPushButton#yes {{ background: {CYAN}; color: #07202a; border: none; border-radius: 14px; padding: 14px 26px; font-size: 21px; font-weight: 700; }}
QPushButton#red {{ background: #dc2626; color: white; border: none; border-radius: 14px; padding: 14px 26px; font-size: 21px; font-weight: 700; }}
QMenu {{ background: {CARD}; border: 1px solid {EDGE}; border-radius: 10px; padding: 8px; font-size: 18px; color: {INK}; }}
QMenu::item {{ padding: 11px 30px; border-radius: 7px; }}
QMenu::item:selected {{ background: #30405a; }}
QMenu::item:disabled {{ color: {SOFT}; }}
QMenu::separator {{ height: 1px; background: {EDGE}; margin: 7px 12px; }}
"""


class Calibration(Window):
    """앱 안의 캘리브레이션 창. 하는 일을 앱에 알린다."""

    def __init__(self, link, store, python, app):
        self.app = app
        super().__init__(link, store, python)
        self.setWindowFlags(Qt.Widget)
        self.setStyleSheet(STYLE + "QMainWindow { border-radius: 10px; }")

    def run(self, kind, *cmds):
        super().run(kind, *cmds)
        if self.busy():
            self.app.started(kind)

    def on_end(self, program, code):
        kind = self.kind
        super().on_end(program, code)
        if not self.busy():
            self.app.ended(kind, code)

    def on_result(self, r):
        mapping = self.kind if self.keys == [GAPS] else None
        super().on_result(r)
        self.app.new_picture()
        if mapping == "robot":
            self.app.photographed(r)

    def say(self, text, kind="info"):
        super().say(text, kind)
        self.app.said(text, kind)


class App(QtWidgets.QMainWindow):
    def __init__(self, link, store, python):
        super().__init__()
        self.link, self.store, self.calib, self.shown, self.state = link, store, None, None, None
        self.saved = store.results / "gaze_app.json"
        self.setWindowTitle(NAME)
        self.setStyleSheet(DARK)
        self.pages = QtWidgets.QStackedWidget()
        self.setCentralWidget(self.pages)
        self.scene = Scene()
        self.pages.addWidget(self.scene)
        self.pages.addWidget(self.build_ask())
        self.calib = Calibration(link, store, python, self)
        self.pages.addWidget(self.build_calibration())
        self.pages.addWidget(self.build_solid())
        s = self.scene
        s.start.connect(self.begin)
        s.stop.connect(self.stop_robot)
        s.off.connect(self.calib.stop)
        s.home.connect(self.go_home)
        s.look.connect(lambda: self.key(32))
        s.menu.connect(self.menu)
        s.table.connect(self.switch_scores)
        saved = read_json(self.saved) or {}
        s.show_scores, self.want_fine, s.show_reach = bool(saved.get("scores")), bool(saved.get("fine")), {**s.show_reach, **(saved.get("reach") or {})}
        self.maker, self.making, self.heard, self.at, self.words, self.job_from = None, "", "", None, "", 0.0       # maker: 맵을 그리는 프로그램(making), at: 지금 배경의 폴더
        link.view.connect(self.on_view)
        link.scene.connect(self.on_scene)
        link.table.connect(self.on_table)
        link.picture.connect(self.on_picture)
        link.voice.connect(self.on_voice)
        self.alive = QtCore.QTimer(self, interval=200, timeout=self.tick)
        self.alive.start()
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.new_picture()
        self.calib.refresh()
        self.calib.suggest()

    # ------------------------------------------------------------ 화면 ---
    def button(self, words, name, do):
        b = QtWidgets.QPushButton(words)
        b.setObjectName(name)
        b.clicked.connect(lambda _: do())
        b.setFocusPolicy(Qt.NoFocus)                      # 잘못 누른 스페이스가 버튼을 누르지 않게
        return b

    def dark(self):
        w = QtWidgets.QWidget()
        w.setObjectName("dark")
        w.setAttribute(Qt.WA_StyledBackground)
        return w

    def build_ask(self):
        """노드가 보낸 그림(질문, 렌즈 보정, 정확도 검사, 학습 자료)과 대답"""
        self.ask = self.dark()
        lay = QtWidgets.QVBoxLayout(self.ask)
        lay.setContentsMargins(30, 22, 30, 26)
        self.title = QtWidgets.QLabel()
        self.title.setObjectName("big")
        self.pic = Picture()
        self.pic.clicked.connect(lambda x, y: self.link.tell(GazeInput.CLICK, picture=self.shown or "", x=x, y=y))
        row = QtWidgets.QHBoxLayout()
        self.yes, self.no = self.button("", "yes", lambda: self.key(32)), self.button("", "b", lambda: self.key(27))
        self.halt = self.button("로봇 정지", "red", self.stop_robot)
        for b, wide in ((self.yes, 3), (self.no, 2), (self.halt, 2)):
            row.addWidget(b, wide)
        lay.addWidget(self.title)
        lay.addWidget(self.pic, 1)
        lay.addLayout(row)
        return self.ask

    def build_calibration(self):
        self.calib_page = self.dark()
        lay = QtWidgets.QVBoxLayout(self.calib_page)
        lay.setContentsMargins(24, 18, 24, 18)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.button("←  시선 화면으로", "b", self.show_scene))
        row.addStretch(1)
        lay.addLayout(row)
        area, middle = QtWidgets.QScrollArea(widgetResizable=True, frameShape=QtWidgets.QFrame.NoFrame), self.dark()
        area.setStyleSheet("QScrollArea { background: #0f131b; }")
        side = QtWidgets.QHBoxLayout(middle)
        side.addStretch(1)
        side.addWidget(self.calib, 6)
        side.addStretch(1)
        self.calib.setMinimumWidth(760)
        area.setWidget(middle)
        lay.addWidget(area, 1)
        return self.calib_page

    def build_solid(self):
        """3D 맵을 돌려 보는 화면. 그리는 것은 처음 열 때 만든다."""
        self.solid_page, self.solid, self.solid_from = self.dark(), None, None
        lay = QtWidgets.QVBoxLayout(self.solid_page)
        lay.setContentsMargins(24, 18, 24, 18)
        row, self.solid_words = QtWidgets.QHBoxLayout(), QtWidgets.QLabel(objectName="small")
        row.addWidget(self.button("←  맵 화면으로", "b", self.show_scene))
        row.addSpacing(16)
        row.addWidget(self.solid_words, 1)
        row.addWidget(self.button("처음 자리에서 보기", "b", lambda: self.solid.reset()))
        lay.addLayout(row)
        return self.solid_page

    def show_solid(self):
        """있으면 바로 보여 주고, 없으면 지금 사진으로 만든 뒤 보여 준다. 로봇은 움직이지 않는다."""
        if self.at is None or self.maker:
            return
        file = self.at / "mosaic" / "solid.npz"
        if not file.is_file():
            self.make("solid_map")
            return
        mark = file, file.stat().st_mtime
        if self.solid_from != mark:
            try:
                shape, words = read_solid(file)
            except (OSError, ValueError, KeyError) as e:
                self.scene.said = f"3D 맵을 읽지 못했습니다: {e}"
                self.show_scene()
                self.scene.update()
                return
            if self.solid is None:
                self.solid = SolidView()
                self.solid_page.layout().addWidget(self.solid, 1)
            self.solid.load(shape)
            self.solid.reset()
            self.solid_from = mark
            self.solid_words.setText(f"{when(self.at.name)} · {words}\n끌기: 돌리기  ·  오른쪽 버튼으로 끌기: 옮기기  ·  휠: 확대  ·  빈 곳은 아직 찍지 않은 곳")
        self.pages.setCurrentWidget(self.solid_page)

    def show_scene(self):
        self.pages.setCurrentWidget(self.scene)

    def open_calibration(self, keys=None):
        if keys and not self.calib.busy():
            self.calib.tick(keys)
        self.pages.setCurrentWidget(self.calib_page)

    def switch_scores(self):
        self.scene.show_scores = not self.scene.show_scores
        self.scene.update()
        self.save()

    def switch_reach(self, key):
        self.scene.show_reach[key] = not self.scene.show_reach[key]
        self.scene.update()
        self.save()

    def save(self):
        try:
            self.saved.parent.mkdir(exist_ok=True)
            save_json(self.saved, dict(scores=self.scene.show_scores, fine=self.want_fine, reach=self.scene.show_reach))
        except OSError:
            pass

    def new_picture(self):
        """가장 새로운 배경 그림"""
        folders = sorted((d for k in ("*_sweep", "*_gaps") for d in (self.store.root / "scans").glob(k)), key=lambda d: d.name, reverse=True)
        for d in folders:
            for fine in ((True, False) if self.want_fine else (False,)):
                at = d / "mosaic" / "fine" if fine else d / "mosaic"
                info, pic = read_json(at / "scene.json"), QtGui.QPixmap(str(at / "scene.png"))
                if info and not pic.isNull():
                    fixed = self.store.workspace()
                    self.at = d
                    self.words = f"배경: {when(d.name)} {'로봇이 넓힌' if d.name.endswith('gaps') else '스캔'} 사진{' (정밀 맵)' if fine else ''}"
                    self.scene.load(pic, info, fixed.get("table_box_mm", TABLE_BOX), self.words, fixed.get("wall_x_mm") or WALL_X)
                    return

    # ----------------------------------------------------------- 정밀 맵 ---
    def fine_note(self, text):
        self.scene.words = f"{self.words}   {text}"
        self.scene.update()

    def make_fine(self):
        self.make("fine_picture")

    def make(self, program):
        """지금 배경의 스캔으로 정밀 맵이나 3D 맵을 만든다. 로봇은 움직이지 않는다. 시선 화면이 느려지지 않게 낮은 순위로 돌린다."""
        if self.maker or self.at is None:
            return
        self.show_scene()
        self.making, self.heard, self.maker = program, "", QtCore.QProcess(self)
        p = self.maker
        p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        p.readyRead.connect(self.fine_says)
        p.finished.connect(lambda code, how: self.fine_done(code == 0 and how == QtCore.QProcess.NormalExit))
        p.errorOccurred.connect(lambda e: self.fine_done(False) if e == QtCore.QProcess.FailedToStart else None)
        p.start("nice", ["-n", "15", sys.executable, "-m", f"cobot2_gaze.{program}", str(self.at)])
        self.fine_note(f"{MADE[program]} 만드는 중 0%")
        self.tick()

    def fine_says(self):
        self.heard = (self.heard + bytes(self.maker.readAll()).decode(errors="replace"))[-4000:]
        got = [x.split()[1] for x in self.heard.split("\n")[:-1] if x.startswith("progress ")]
        if got:
            self.fine_note(f"{MADE[self.making]} 만드는 중 {got[-1]}%")

    def fine_done(self, good):
        if self.maker is None:
            return
        self.maker = None
        if good and self.making == "solid_map":
            self.fine_note("")
            self.scene.said = "3D 맵을 만들었습니다. '설정'에서 다시 열 수 있습니다"
            if self.pages.currentWidget() is self.scene and not self.scanning() and not self.gaze_on():
                self.show_solid()
        elif good:
            self.want_fine = True
            self.save()
            self.new_picture()
            self.scene.said = f"정밀 맵을 만들었습니다. {''.join([x for x in self.heard.strip().split(chr(10)) if '%를' in x][-1:])}"
        else:
            why = [x for x in self.heard.strip().split("\n") if x and not x.startswith("progress ")][-1:]
            self.fine_note(f"{MADE[self.making]}을 만들지 못했습니다. {''.join(why)[:60]}")
            self.scene.said = f"{MADE[self.making]}을 그리지 못했습니다. 찍은 사진은 남아 있습니다"
        self.tick()

    def switch_fine(self):
        self.want_fine = not self.want_fine
        self.save()
        self.new_picture()

    def menu(self):
        c, m = self.calib, QtWidgets.QMenu(self)
        idle, s = not c.busy(), c.now
        good = dict(table=bool(s["table"]), wall=bool(s["wall"]), webcam=bool(s["webcam"] and not s["failed"] and not s["unconfirmed"]), gaze=c.gaze_ok)
        m.addAction("캘리브레이션").setEnabled(False)
        for key, name, _ in ITEMS:
            m.addAction(f"{name}      {'완료' if good[key] else '필요함'}", lambda k=key: self.open_calibration([k])).setEnabled(idle)
        m.addAction("여러 개 골라 한 번에 하기", self.open_calibration)
        m.addAction("로봇을 시작 자세로 보내기", self.go_home).setEnabled(idle and not self.maker)
        m.addSeparator()
        m.addAction("정밀 맵").setEnabled(False)
        m.addAction("정밀 맵 만들기      로봇이 찍으며 넓힘, 많아야 30분", self.fill_gaps).setEnabled(idle and not self.maker)
        have, can = bool(self.at and (self.at / "mosaic" / "fine" / "scene.png").is_file()), bool(self.at and source(self.at))
        state = "만드는 중" if self.maker else "약 1분, 로봇은 안 움직임" if can else "이동 중에 찍은 사진이 없음"
        m.addAction(f"지금 사진으로 정밀 맵 다시 그리기      {state}", self.make_fine).setEnabled(can and not self.maker)
        m.addAction("보통 맵으로 보기" if self.want_fine and have else "정밀 맵으로 보기", self.switch_fine).setEnabled(have)
        ready = bool(self.at and (self.at / "mosaic" / "solid.npz").is_file())
        m.addAction(f"3D 맵 돌려 보기      {'' if ready else '처음에는 만드는 데 약 1분, 로봇은 안 움직임'}".rstrip(), self.show_solid).setEnabled(bool(self.at) and not self.maker and idle)
        if ready:
            m.addAction("3D 맵 다시 만들기", lambda: self.make("solid_map")).setEnabled(not self.maker and idle)
        m.addSeparator()
        who = m.addMenu(f"보는 사람: {in_korean(self.store.user())}")
        who.setEnabled(idle)
        for code in self.store.person()["codes"]:
            for glasses, words in ((False, "안경 안 씀"), (True, "안경 씀")):
                who.addAction(f"{code}, {words}", lambda a=code, b=glasses: self.choose(a, b))
        m.addAction("정확도 검사 (테이블에 점을 그려 두었을 때)", c.test).setEnabled(idle)
        m.addAction("점수표 끄기" if self.scene.show_scores else "점수표 켜기", self.switch_scores)
        m.addSeparator()
        m.addAction("로봇이 닿는 범위 (테이블 높이)").setEnabled(False)
        for key, words in (("far", "바깥 선: 손끝(TCP)이 닿는 끝"), ("down", "안쪽 선: 수직으로 내려서 닿는 끝")):
            on = self.scene.show_reach[key]
            m.addAction(f"{'☑' if on else '☐'}  {words}", lambda k=key: self.switch_reach(k))
        m.addSeparator()
        m.addAction("사용 방법 (캘리브레이션)", c.show_help)
        m.addSeparator()
        m.addAction("앱 끄기", self.close)
        k, x, y = self.scene.frame()
        m.exec_(self.scene.mapToGlobal(QtCore.QPoint(int(x + k * (W - 40)) - m.sizeHint().width(), int(y + k * H * 0.105))))

    def choose(self, code, glasses):
        if not self.calib.busy():
            self.store.set_person(code, glasses)
            self.calib.fill_who()
            self.calib.refresh()
            self.calib.suggest()

    def fill_gaps(self):
        """정밀 맵 만들기: 로봇이 찍으며 넓히고, 끝나면 그 사진으로 그린다. 맵 화면에서 그대로 보여 준다."""
        self.show_scene()
        self.calib.fill_gaps()
        self.tick()

    def photographed(self, r):
        """로봇의 촬영이 끝났다. 잘 끝났으면 바로 그린다. 아니면 이유가 화면에 남고 '시작 자세로'를 누를 수 있다."""
        if r is None or not r.success:
            return
        if source(self.at):
            self.make_fine()
        else:
            self.scene.said = f"{r.message} 이동 중에 찍은 사진이 적어 보통 맵으로 보여 줍니다"

    def go_home(self):
        """시작 자세로 보내기. 확인을 받고, 길이 안전하지 않으면 움직이지 않고 이유를 알린다."""
        if not self.maker:
            self.show_scene()
            self.calib.go_back()
            self.tick()

    def scanning(self):
        """스캔 노드에 일을 시킨 동안: "check"(계산만), "robot", 아니면 None"""
        return self.calib.kind if self.calib.kind in ("check", "robot") else None

    def tick(self):
        """0.2초마다: 시선 노드에 앱이 살아 있음을 알리고, 정밀 맵의 진행을 맵 화면에 적는다."""
        if self.gaze_on():
            self.link.tell(GazeInput.ALIVE)
        now, job, keys = self.scanning() or ("draw" if self.maker else None), None, self.calib.keys
        self.job_from = (self.job_from or time.monotonic()) if now else 0.0
        if now:
            spent = f"{time.monotonic() - self.job_from:.0f}초째"
            got = [x.split()[1] for x in self.heard.split("\n") if x.startswith("progress ")] if now == "draw" else []
            fine = keys == [GAPS]
            job = dict(check=(f"{'정밀 맵 1/3  ·  ' if fine else ''}안전 검사 중  ·  {spent}", "로봇은 아직 움직이지 않습니다. 끝나면 확인 창이 나옵니다", "그만하기", False),
                       robot=(f"{'정밀 맵 2/3  ·  로봇이 찍는 중' if fine else '시작 자세로 가는 중' if keys == [HOME] else '로봇이 촬영 중'}  ·  {spent}", self.scene.said, "로봇 정지", True),
                       draw=(f"{'3D 맵' if self.making == 'solid_map' else '정밀 맵 3/3'}  ·  그리는 중 {got[-1] if got else 0}%", f"로봇은 움직이지 않습니다. 끝나면 {'3D 맵이 열립니다' if self.making == 'solid_map' else '배경이 바뀝니다'}", "", False))[now]
        if job != self.scene.job:
            self.scene.job = job
            self.scene.update()

    # ------------------------------------------------------------ 하는 일 ---
    def gaze_on(self):
        """그림을 보내는 노드를 켜 둔 동안"""
        return self.calib.kind in SHOWN

    def begin(self):
        """검사와 로봇을 쓸지 묻는 것은 캘리브레이션 창의 것이다."""
        c = self.calib
        c.refresh()
        c.live()
        if not c.busy() and not c.gaze_ok:
            self.open_calibration()

    def started(self, kind):
        if kind in SHOWN:
            self.state = self.shown = None
            self.scene.set_live(True)
            self.scene.said = "여는 중입니다. 처음에는 조금 걸립니다"
            self.show_scene()

    def ended(self, kind, code):
        if kind in SHOWN:
            self.state = self.shown = None
            self.scene.set_live(False)
            self.open_calibration() if kind in ("gaze", "collect") or code != 0 else self.show_scene()

    def said(self, text, kind):
        """시선 화면의 아래 칸: 잘못된 것이나 지금 하는 일, 아니면 여기서 다음에 할 일"""
        c = self.calib
        if c is None:                                     # 캘리브레이션 창을 만드는 중
            return
        if kind != "bad" and not c.busy():
            need = [n for k, n, _ in ITEMS if c.box[k].isChecked()]
            text = f"먼저 '설정'에서 캘리브레이션을 하세요: {', '.join(need)}" if need else "준비됐습니다. '시작'을 누르세요"
        self.scene.said = " ".join(text.split("\n"))
        self.scene.update()

    # ------------------------------------------------- 시선 노드의 소식 ---
    def on_view(self, m):
        if not self.gaze_on():                            # 끝낸 뒤 늦게 온 소식
            return

        def mm(p):
            return [1000 * p.x, 1000 * p.y, 1000 * p.z]
        self.state = self.scene.d = dict(
            face=m.face, eye=mm(m.eye_m) if m.face else None, way=[m.direction.x, m.direction.y, m.direction.z], hit=(m.surface, mm(m.hit_m)) if m.surface else None,
            target=m.target_id, robot=m.robot, away=m.away, asking=m.asking, text=m.text, level=m.level, sure=mm(m.confirmed_m) if m.confirmed else None)
        self.scene.update()
        self.shown = None
        if self.pages.currentWidget() is self.ask:        # 질문이 끝나고 다시 실시간 화면이다
            self.show_scene()

    def on_scene(self, m):
        self.scene.objects = to_objects(m)

    def on_table(self, data):
        a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if a is not None and a.ndim == 3 and a.shape[2] == 4:
            self.scene.show_table(a)

    def on_voice(self, state):
        self.scene.voice = state, time.monotonic()

    def on_picture(self, name, data):
        if not self.gaze_on() or name not in TITLES:
            return
        if name != self.shown:
            self.shown = name
            for w, text in zip((self.title, self.yes, self.no), TITLES[name]):
                w.setText(text)
                w.setVisible(bool(text))
            self.halt.setVisible(TITLES[name][3])
        self.pic.put(data)
        if self.pages.currentWidget() is self.scene:
            self.pages.setCurrentWidget(self.ask)

    # -------------------------------------------------------------- 키 ---
    def key(self, key):
        self.link.tell(GazeInput.KEY, key=key)

    def stop_robot(self):
        self.link.tell(GazeInput.STOP)

    def eventFilter(self, target, e):  # noqa: N802  Qt가 부르는 이름
        """시선 노드가 켜져 있으면 키를 그쪽으로 보낸다. 지금 화면에서 뜻이 있는 것만 보낸다."""
        kinds = QtCore.QEvent.KeyPress, QtCore.QEvent.ShortcutOverride
        if e.type() in kinds and self.scanning() == "robot" and self.pages.currentWidget() in (self.scene, self.solid_page) and isinstance(target, QtWidgets.QWidget) and target.window() is self and e.key() not in ONLY_MOD:
            e.accept()                                    # 맵 화면을 보는 동안에는 어떤 키든 멈춘다
            self.calib.stop()
            return True
        if e.type() not in kinds or not self.gaze_on() or not isinstance(target, QtWidgets.QWidget) or target.window() is not self:
            return False
        page, k, d = self.pages.currentWidget(), e.key(), self.state or {}
        moving = d.get("robot") == "moving"
        if k in ONLY_MOD or page is self.calib_page and not moving:
            return False
        e.accept()
        if e.type() == QtCore.QEvent.ShortcutOverride:
            return True
        if k in ARROWS and page is self.ask:
            if not e.isAutoRepeat():
                self.link.tell(GazeInput.ARROW, direction=ARROWS[k])
            return True
        if e.isAutoRepeat():
            return True
        key = KEYS.get(k, ord(e.text()) if len(e.text()) == 1 and ord(e.text()) < 128 else 0)
        if page is self.ask or moving or d.get("asking"):       # 로봇이 움직이는 동안에는 어떤 키든 멈춘다
            self.key(key)
        elif key == 32 or key == 27 and d.get("robot") == "planning":
            self.key(key)
        return True

    def closeEvent(self, e):  # noqa: N802  Qt가 부르는 이름
        c = self.calib
        if c.robot_running():
            QtWidgets.QMessageBox.information(self, NAME, "로봇을 쓰는 동안에는 닫을 수 없습니다.\n먼저 '시선 보기 끄기'를 누르거나 캘리브레이션을 정지하세요.")
            e.ignore()
            return
        if self.maker:
            p, self.maker = self.maker, None
            p.kill()
            p.waitForFinished(2000)
        c.stop()
        c.cam.stop()
        self.alive.stop()
        c.guard.stop()
        e.accept()


def main(args=None):
    use_own_qt()
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName(NAME)
    link, code = AppLink(), 1
    try:
        store = DataStore(link.node.declare_parameter("data_dir", "").value)
        w = App(link, store, link.node.declare_parameter("python", "python3").value)

        def leave(*_):
            """Ctrl+C나 launch의 종료: 하던 일을 멈추고, 끝나면 닫는다."""
            w.calib.stop()
            QtCore.QTimer(w, interval=100, timeout=lambda: None if w.calib.busy() else app.quit()).start()
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, leave)
        w.resize(1440, 860)
        w.showMaximized()
        code = app.exec_()
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    finally:
        link.close()
        rclpy.try_shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
