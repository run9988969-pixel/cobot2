"""아이트래킹 앱: 작업 공간 그림 위의 시선 화면과, 설정 안의 캘리브레이션 창, 아래의 음성 칸.

그리고 키를 전할 뿐이다. 시선 계산과 질문은 `gaze_node`, 학습 자료는 `collect_node`, 스캔은 `scan_node`가 하고 로봇은 작업 실행기만 움직인다.
"로봇 정지"는 비상정지를 대신하지 않는다. 앱이 사라지면 두 노드가 스스로 로봇을 멈춘다.
"""

from __future__ import annotations

import faulthandler
import os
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
from .calibration_window import GAPS, use_own_qt, when, Window
from .calibration_words import ITEMS, STYLE
from .camera_views import CameraViews
from .data_store import DataStore, in_korean
from .fine_picture import source
from .gaze_geometry import to_objects
from .json_files import read_json, save_json
from .scene_view import CARD, CYAN, EDGE, H, INK, Picture, Scene, SOFT, W
from .voice_bar import VoiceBar
from .voice_guide import VoiceGuide

NAME = "아이트래킹"
STATUS_S = 3.0                  # 시선 노드의 상태가 이만큼 끊기면 꺼진 것으로 본다
CHOSEN_S = 25.0                 # "무엇을 할까요?" 뒤에 음성 노드가 명령을 기다리는 시간
SETUP_S = 60.0                  # "헬로 로키" 뒤에 설정할 것이 있는지 묻고 기다리는 시간
TABLE_BOX = (-40, 930, -320, 330)       # workspace.json이 없을 때의 테이블
KEYS = {Qt.Key_Space: 32, Qt.Key_Return: 13, Qt.Key_Enter: 13, Qt.Key_Escape: 27}
ARROWS = {Qt.Key_Left: "left", Qt.Key_Up: "up", Qt.Key_Right: "right", Qt.Key_Down: "down"}
ONLY_MOD = {Qt.Key_Shift, Qt.Key_Control, Qt.Key_Alt, Qt.Key_AltGr, Qt.Key_Meta, Qt.Key_Hangul, Qt.Key_CapsLock, Qt.Key_NumLock}
# 노드가 보낸 그림의 이름: (제목, 스페이스 버튼, Esc 버튼, 로봇을 쓰는지)
TITLES = dict(question=("여기가 맞나요?", "네, 맞아요  (스페이스)", "아니요  (Esc)", True), lens=("시선 보정", "계속  (스페이스)", "그만하기  (Esc)", True),
              test=("정확도 검사", "", "그만하기  (Esc)", False), result=("정확도 검사 결과", "", "닫기  (Esc)", False),
              collect=("학습 자료 모으기", "보고 있어요  (스페이스)", "그만하기  (Esc)", False))
SHOWN = ("live", "gaze", "test", "collect")     # 앱에 그림을 보내는 일
DARK = f"""
QWidget#dark {{ background: #0f131b; }}
QWidget#dark QLabel#big {{ color: {INK}; font-size: 30px; font-weight: 700; }}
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
        self.app, self.voice_moves = app, True          # voice_moves: "헬로 로키"로 켜면 로봇도 움직인다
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
        widened = self.kind == "robot" and self.keys == [GAPS]
        super().on_result(r)
        self.app.new_picture()
        if widened and r is not None and r.success and source(self.app.at):
            self.app.make_fine()                        # 넓힌 맵은 바로 정밀 맵으로 만든다

    def next_step(self):
        super().next_step()
        if not self.busy() and "gaze" not in self.keys:
            self.app.setup_done()

    def ask_motion(self, gaze=False):
        good = super().ask_motion(gaze)
        self.app.setting = self.app.setting and good
        return good

    def stop(self):
        self.app.setting = False
        super().stop()

    def say(self, text, kind="info"):
        super().say(text, kind)
        if kind == "bad":
            self.app.setting = False
        self.app.said(text, kind)


class App(QtWidgets.QMainWindow):
    def __init__(self, link, store, python):
        super().__init__()
        self.link, self.store, self.calib, self.shown, self.state = link, store, None, None, None
        self.saved = store.results / "gaze_app.json"
        self.setting = False                            # "헬로 로키" 뒤의 설정을 하는 중. 잘 끝나면 다시 묻는다
        self.setWindowTitle(NAME)
        self.setStyleSheet(DARK)
        self.pages = QtWidgets.QStackedWidget()
        self.voice = VoiceBar(link.voice_dir, lambda: not link.running(("voice_window",)))
        whole = self.dark()
        self.cameras = CameraViews(dict(webcam=self.no_webcam, robot=lambda: "로봇 카메라 영상이 없습니다" if link.camera_on() else "로봇 카메라가 꺼져 있습니다"))
        lay, row = QtWidgets.QVBoxLayout(whole), QtWidgets.QHBoxLayout()
        for x in (lay, row):
            x.setContentsMargins(0, 0, 0, 0)
            x.setSpacing(0)
        row.addWidget(self.pages, 1)
        self.guide, self.side = VoiceGuide(), self.dark()
        self.question = ""                              # 음성 노드가 한 번 더 묻는 중인 명령
        self.stage, self.stage_t, self.chosen_t = None, 0.0, -CHOSEN_S          # 시선 노드의 GazeStatus, 받은 때, 물건을 고른 때
        side = QtWidgets.QVBoxLayout(self.side)
        side.setContentsMargins(14, 14, 14, 14)
        side.setSpacing(12)
        side.addWidget(self.cameras, 100)
        side.addWidget(self.guide)
        side.addStretch(1)
        row.addWidget(self.side)
        lay.addLayout(row, 1)
        lay.addWidget(self.voice)
        self.setCentralWidget(whole)
        self.scene = Scene()
        self.pages.addWidget(self.scene)
        self.pages.addWidget(self.build_ask())
        self.pages.addWidget(self.build_setup())
        self.setup_timer, self.setup_end = QtCore.QTimer(self, interval=500, timeout=self.keep_asking), 0.0
        self.calib = Calibration(link, store, python, self)
        self.pages.addWidget(self.build_calibration())
        s = self.scene
        s.start.connect(self.begin)
        s.stop.connect(self.stop_robot)
        s.off.connect(self.calib.stop)
        s.look.connect(lambda: self.key(32))
        s.menu.connect(self.menu)
        s.table.connect(self.switch_scores)
        saved = read_json(self.saved) or {}
        s.show_scores, self.want_fine, self.want_cameras = bool(saved.get("scores")), bool(saved.get("fine")), bool(saved.get("cameras", True))
        self.calib.voice_moves = bool(saved.get("voice_moves", True))
        self.maker, self.heard, self.at, self.words = None, "", None, ""       # maker: 정밀 맵을 만드는 프로그램, at: 지금 배경의 폴더
        link.view.connect(self.on_view)
        link.scene.connect(self.on_scene)
        link.table.connect(self.on_table)
        link.picture.connect(self.on_picture)
        link.webcam.connect(lambda data: self.gaze_on() and self.cameras.put("webcam", data))
        link.camera.connect(lambda data: self.cameras.put("robot", data))
        self.pages.currentChanged.connect(self.show_cameras)
        link.asked_live.connect(self.ask_setup)
        link.asked_setup.connect(self.answer_setup)
        self.show_cameras()
        link.voice.connect(self.on_voice)
        link.sentence.connect(self.voice.on_sentence)
        link.sentence.connect(self.on_sentence)
        link.status.connect(self.on_status)
        self.guide_timer = QtCore.QTimer(self, interval=500, timeout=self.show_guide)
        self.guide_timer.start()
        self.show_guide()
        link.voice_said.connect(self.voice.said)
        self.voice.listen.connect(link.listen)
        self.voice.halt.connect(link.halt)
        self.alive = QtCore.QTimer(self, interval=200, timeout=lambda: self.gaze_on() and link.tell(GazeInput.ALIVE))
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

    def build_setup(self):
        """"헬로 로키" 뒤의 첫 물음. 말로도 버튼으로도 답한다."""
        self.setup_page = self.dark()
        lay = QtWidgets.QVBoxLayout(self.setup_page)
        lay.setContentsMargins(60, 40, 60, 40)
        lay.setSpacing(18)
        title, note = QtWidgets.QLabel("환경 설정 또는 초점 설정을 진행하시겠습니까?"), QtWidgets.QLabel("말로 답하거나 누르세요. 환경 설정과 초점 설정은 화면에서 안전 확인을 한 뒤에 로봇이 움직입니다.")
        title.setObjectName("big")
        note.setStyleSheet(f"color: {SOFT}; font-size: 18px;")
        self.setup_no = self.button("", "yes", lambda: self.answer_setup("no"))
        buttons = (self.button("환경 설정\n테이블과 벽을 찍어 맵을 다시 만듭니다", "b", lambda: self.answer_setup("map")),
                   self.button("초점 설정\n지금 보는 사람의 눈에 다시 맞춥니다", "b", lambda: self.answer_setup("eyes")), self.setup_no)
        lay.addStretch(1)
        for w in (title, note, *buttons):
            w.setMinimumHeight(110 if w in buttons else 0)
            lay.addWidget(w)
        title.setWordWrap(True)
        note.setWordWrap(True)
        lay.addStretch(1)
        return self.setup_page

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

    def show_scene(self):
        self.pages.setCurrentWidget(self.scene)

    def open_calibration(self, keys=None):
        if keys and not self.calib.busy():
            self.calib.tick(keys)
        self.pages.setCurrentWidget(self.calib_page)

    def show_cameras(self, *_):
        """오른쪽의 두 카메라와 말 안내. 캘리브레이션 창에는 카메라가 따로 있으므로 접는다. 안 보일 때는 받지도 않는다."""
        self.side.setVisible(self.pages.currentWidget() is not self.calib_page)
        on = self.want_cameras and self.pages.currentWidget() is not self.calib_page
        self.cameras.setVisible(on)
        self.link.watch_webcam(on)
        self.link.watch_camera(on, "app")

    # --------------------------------------------------- "헬로 로키" ---
    def ask_setup(self):
        """먼저 설정할 것이 있는지 묻는다. 묻는 말은 음성 노드가 하고, 여기서는 묻는 중이라고 알린다."""
        if QtWidgets.QApplication.activeModalWidget() is not None or self.calib.busy():
            return
        self.setting = False
        self.setup_no.setText("아니요\n" + ("로봇이 대기 자세로 가고 시선 화면을 켭니다" if self.calib.voice_moves else "바로 시선 화면을 켭니다 (로봇 안 움직임)"))
        self.setup_end = time.monotonic() + SETUP_S
        self.pages.setCurrentWidget(self.setup_page)
        self.link.tell_setup()
        self.setup_timer.start()

    def asking_setup(self):
        return self.setup_timer.isActive() and self.pages.currentWidget() is self.setup_page and not self.calib.busy()

    def keep_asking(self):
        if not self.asking_setup():                       # 다른 화면으로 갔다
            self.end_setup()
        elif time.monotonic() > self.setup_end:
            self.end_setup()
            self.show_scene()
        else:
            self.link.tell_setup()

    def end_setup(self):
        self.setup_timer.stop()
        self.stage = None
        self.show_guide()

    def answer_setup(self, answer):
        """answer: map, eyes, no. 묻지 않은 답은 듣지 않는다."""
        if not self.asking_setup() or QtWidgets.QApplication.activeModalWidget() is not None:
            return
        self.end_setup()
        c = self.calib
        c.refresh()
        if answer == "no":
            self.show_scene()
            c.live(c.voice_moves, wait=True)
            if not c.busy() and not c.gaze_ok:
                self.open_calibration()
            return
        need = c.now["webcam"] is None or c.now["failed"]
        self.open_calibration(["gaze"] if answer == "eyes" else ["table", "wall", *(["webcam"] if need else [])])
        self.setting = True
        c.start()

    def setup_done(self):
        """설정이 잘 끝났다. 더 설정할 것이 있는지, 시작할지 다시 묻는다."""
        if self.setting:
            self.ask_setup()

    def switch_cameras(self):
        self.want_cameras = not self.want_cameras
        self.save()
        self.show_cameras()

    def switch_voice_moves(self):
        self.calib.voice_moves = not self.calib.voice_moves
        self.save()

    def no_webcam(self):
        return "웹캠을 여는 중입니다" if self.calib is not None and self.gaze_on() else "'시작'을 누르면 보입니다"

    def resizeEvent(self, e):  # noqa: N802  Qt가 부르는 이름
        super().resizeEvent(e)
        wide = min(520, max(320, self.width() * 26 // 100))
        self.side.setFixedWidth(wide)
        self.cameras.set_width(wide - 28)

    # ---------------------------------------------------------- 말 안내 ---
    def on_status(self, m):
        if m.stage == "setup" and not self.asking_setup():          # 방금 끝난 물음
            return
        old, self.stage, self.stage_t = self.stage, m, time.monotonic()
        if old is not None and m.result_id != old.result_id:
            self.chosen_t = time.monotonic() if m.result == "confirmed" and old.stage != "point" else -CHOSEN_S
        self.show_guide()

    def on_sentence(self, m):
        if m.status in ("sent", "no_receiver"):           # 고른 물건에 시킬 일을 이미 말했다
            self.chosen_t = -CHOSEN_S
            self.show_guide()

    def show_guide(self):
        now, m = time.monotonic(), self.stage
        on = m is not None and now - self.stage_t < STATUS_S
        self.guide.show_state(m.stage if on else "off", self.voice.state, robot=self.calib.voice_moves if m is not None and m.stage == "setup" else bool((self.state or {}).get("robot")) or m is not None and m.stage in ("moving", "stopped"),
                              count=m.count if on else 0, problem=m.problem if on else "", chosen=now - self.chosen_t < CHOSEN_S, busy=self.calib is not None and self.calib.busy(), question=self.question)

    def switch_scores(self):
        self.scene.show_scores = not self.scene.show_scores
        self.scene.update()
        self.save()

    def save(self):
        try:
            self.saved.parent.mkdir(exist_ok=True)
            save_json(self.saved, dict(scores=self.scene.show_scores, fine=self.want_fine, cameras=self.want_cameras, voice_moves=self.calib.voice_moves))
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
                    self.at = d
                    self.words = f"배경: {when(d.name)} {'로봇이 넓힌' if d.name.endswith('gaps') else '스캔'} 사진{' (정밀 맵)' if fine else ''}"
                    self.scene.load(pic, info, self.store.workspace().get("table_box_mm", TABLE_BOX), self.words)
                    return

    # ----------------------------------------------------------- 정밀 맵 ---
    def fine_note(self, text):
        self.scene.words = f"{self.words}   {text}"
        self.scene.update()

    def make_fine(self):
        """지금 배경의 스캔으로 정밀 맵을 만든다. 로봇은 움직이지 않는다. 시선 화면이 느려지지 않게 낮은 순위로 돌린다."""
        if self.maker or self.at is None:
            return
        self.heard, self.maker = "", QtCore.QProcess(self)
        p = self.maker
        p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        p.readyRead.connect(self.fine_says)
        p.finished.connect(lambda code, how: self.fine_done(code == 0 and how == QtCore.QProcess.NormalExit))
        p.errorOccurred.connect(lambda e: self.fine_done(False) if e == QtCore.QProcess.FailedToStart else None)
        p.start("nice", ["-n", "15", sys.executable, "-m", "cobot2_gaze.fine_picture", str(self.at)])
        self.fine_note("정밀 맵 만드는 중 0%")

    def fine_says(self):
        self.heard = (self.heard + bytes(self.maker.readAll()).decode(errors="replace"))[-4000:]
        got = [x.split()[1] for x in self.heard.split("\n")[:-1] if x.startswith("progress ")]
        if got:
            self.fine_note(f"정밀 맵 만드는 중 {got[-1]}%")

    def fine_done(self, good):
        if self.maker is None:
            return
        self.maker = None
        if good:
            self.want_fine = True
            self.save()
            self.new_picture()
        else:
            why = [x for x in self.heard.strip().split("\n") if x and not x.startswith("progress ")][-1:]
            self.fine_note(f"정밀 맵을 만들지 못했습니다. {''.join(why)[:60]}")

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
        m.addSeparator()
        m.addAction("정밀 맵").setEnabled(False)
        m.addAction("로봇이 찍으며 맵 넓히기      테이블 스캔 없이도 됨, 많아야 10분", self.fill_gaps).setEnabled(idle)
        have, can = bool(self.at and (self.at / "mosaic" / "fine" / "scene.png").is_file()), bool(self.at and source(self.at))
        state = "만드는 중" if self.maker else "완료, 다시 만들기" if have and can else "약 1분, 로봇은 안 움직임" if can else "먼저 맵 넓히기나 테이블 스캔을 하세요"
        m.addAction(f"정밀 맵 만들기      {state}", self.make_fine).setEnabled(can and not self.maker)
        m.addAction("보통 맵으로 보기" if self.want_fine and have else "정밀 맵으로 보기", self.switch_fine).setEnabled(have)
        m.addSeparator()
        who = m.addMenu(f"보는 사람: {in_korean(self.store.user())}")
        who.setEnabled(idle)
        for code in self.store.person()["codes"]:
            for glasses, words in ((False, "안경 안 씀"), (True, "안경 씀")):
                who.addAction(f"{code}, {words}", lambda a=code, b=glasses: self.choose(a, b))
        m.addAction("정확도 검사 (테이블에 점을 그려 두었을 때)", c.test).setEnabled(idle)
        m.addAction("점수표 끄기" if self.scene.show_scores else "점수표 켜기", self.switch_scores)
        m.addAction("카메라 화면 끄기" if self.want_cameras else "카메라 화면 켜기", self.switch_cameras)
        m.addAction(f"'헬로 로키'로 켤 때      {'로봇 움직임' if c.voice_moves else '로봇 안 움직임'}", self.switch_voice_moves)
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
        self.open_calibration()
        self.calib.fill_gaps()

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
            c = self.calib
            if kind == "gaze" and c.gaze_ok and c.now["gaze"] != c.before:
                self.setup_done()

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

    def on_voice(self, m):
        self.scene.voice = m.state, time.monotonic()
        self.voice.on_status(m)
        if m.question != self.question:
            self.question = m.question
            self.show_guide()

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
        self.link.watch_webcam(False)
        self.link.watch_camera(False, "app")
        self.alive.stop()
        c.guard.stop()
        e.accept()


def main(args=None):
    use_own_qt()
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName(NAME)
    link, code, crash = AppLink(), 1, None
    try:
        store = DataStore(link.node.declare_parameter("data_dir", "").value)
        try:
            store.results.mkdir(exist_ok=True)
            crash = open(store.results / "gaze_app_crash.txt", "a", encoding="utf-8")     # 갑자기 죽으면 어디였는지 남는다
            faulthandler.enable(crash)
        except OSError:
            pass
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
        link.blockSignals(True)                         # 닫는 동안 ROS 스레드가 사라지는 창을 부르지 않게
        w.hide()
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    finally:
        link.close()
        rclpy.try_shutdown()
        if crash is not None:
            faulthandler.disable()
            crash.close()
    # 할 일은 모두 끝났다. 파이썬이 남은 Qt 부품을 아무 순서로 치우다 가끔 죽으므로(exit code -11) 여기서 바로 끝낸다
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    sys.exit(main())
