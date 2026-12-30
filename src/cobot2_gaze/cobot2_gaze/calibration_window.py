"""캘리브레이션 창: 할 것을 고르고, 시작하고, 멈춘다. 계산도 로봇 이동도 하지 않는다.

테이블·벽·웹캠 위치는 `scan_node`에 시키고(scan_link), 시선 보정·실시간 보기·학습 자료는 그 프로그램의 창을 켠다.
정지 버튼은 비상정지를 대신하지 않는다. 로봇이 움직이는 동안에는 창을 닫을 수 없다.
"""

from __future__ import annotations

from datetime import datetime
import os
import signal
import subprocess
import sys
import threading
import time

from ament_index_python.packages import get_package_share_directory
from cobot2_msgs.action import RunScan
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt
import rclpy
from rclpy.signals import SignalHandlerOptions

from .calibration_words import FACE, HELP, ITEMS, STYLE
from .data_store import DataStore, GOOD, in_korean, read_json
from .scan_link import ScanLink
from .scan_plan import load_scan, ScanPlan
from .webcam_frames import webcam_problem

CHECK_VALID_S = 600             # 안전 검사는 10분 동안만 믿는다
GAZE_S = 120
GOAL = RunScan.Goal
# 로봇이나 웹캠을 함께 쓸 수 없는 프로그램 {노드: 이름}. gaze_live부터는 이 패키지로 옮기기 전의 프로그램
OTHERS = dict(gaze_node="시선 화면", gaze_app="아이트래킹 앱", calibration_window="캘리브레이션 창", gaze_live="예전 시선 화면", scan_sweep="예전 스캔", live_table="예전 실시간 테이블")
LOST_S = 3
HOME, GAPS = "home", "gaps"
COLORS = dict(info=("#e8f0fe", "#174ea6"), good=("#e3f5e8", "#17663a"), bad=("#fde7e9", "#9c1c26"), look=("#ffd43b", "#1d2330"))
Box = QtWidgets.QMessageBox


def clock(sec):
    sec = int(round(sec / 10.0) * 10)
    return " ".join(x for x in (f"{sec // 60}분" if sec >= 60 else "", f"{sec % 60}초" if sec % 60 else "") if x)


def when(name):
    """'20261228_084255...' → '12-28 08:42'"""
    try:
        return datetime.strptime(name[:15], "%Y%m%d_%H%M%S").strftime("%m-%d %H:%M")
    except ValueError:
        return name


class Program(QtCore.QObject):
    """창이 켠 프로그램 하나"""

    line, ended = QtCore.pyqtSignal(str), QtCore.pyqtSignal(object, int)

    def __init__(self, cmd):
        super().__init__()
        # 따로 된 세션: 터미널의 Ctrl+C가 이 창을 거쳐 한 번만 가게 한다
        self.proc = subprocess.Popen(cmd, env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for text in self.proc.stdout:
            self.line.emit(text.rstrip("\n"))
        self.ended.emit(self, self.proc.wait())

    def interrupt(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)


class CameraPanel(QtWidgets.QWidget):
    """로봇 카메라가 보는 것. 오래된 사진을 지금 것처럼 보이지 않는다."""

    WIDTH = 640

    def __init__(self, link):
        super().__init__()
        self.link, self.last = link, 0.0
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 16, 20, 14)
        title = QtWidgets.QLabel("로봇 카메라")
        title.setObjectName("title")
        lay.addWidget(title)
        self.view = QtWidgets.QLabel()
        self.view.setFixedSize(self.WIDTH, self.WIDTH * 9 // 16)
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setStyleSheet("background:#1d2330; color:#ffffff; border-radius:8px; font-size:17px;")
        lay.addWidget(self.view)
        lay.addStretch(1)
        link.camera.connect(self.show_picture)
        self.timer = QtCore.QTimer(self, interval=500, timeout=self.watch)

    def start(self):
        self.last = time.monotonic()
        self.view.setText("영상을 기다리는 중입니다")
        self.link.watch_camera(True)
        self.timer.start()

    def stop(self):
        self.timer.stop()
        self.link.watch_camera(False)

    def show_picture(self, data):
        pic = QtGui.QPixmap()
        if self.timer.isActive() and pic.loadFromData(data):
            self.last = time.monotonic()
            self.view.setPixmap(pic.scaled(self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def watch(self):
        if time.monotonic() - self.last > 2:
            self.view.setText("로봇 카메라 영상이 없습니다" if self.link.camera_on() else "로봇 카메라가 꺼져 있습니다")


class Picture(QtWidgets.QLabel):
    clicked = QtCore.pyqtSignal(float, float)

    def __init__(self, path, height):
        super().__init__()
        full = QtGui.QPixmap(str(path))
        self.k = height / max(1, full.height())
        self.setPixmap(full.scaledToHeight(height, Qt.SmoothTransformation))
        self.setFixedSize(self.pixmap().size())
        self.setCursor(Qt.CrossCursor)

    def mousePressEvent(self, e):  # noqa: N802  Qt가 부르는 이름
        self.clicked.emit(e.x() / self.k, e.y() / self.k)


class WebcamDialog(QtWidgets.QDialog):
    """표시가 웹캠 위에 있는지 사람에게 묻는다. 30 cm 틀려도 계산한 오차는 멀쩡해서 프로그램은 알 수 없다."""

    def __init__(self, parent, folder):
        super().__init__(parent)
        self.setWindowTitle("웹캠 위치 확인")
        self.pixel, self.info = None, read_json(folder / "where.json")
        good, found = (folder / "webcam_calib.json").exists(), self.info["found"]
        lay = QtWidgets.QHBoxLayout(self)
        pic = Picture(folder / "where.png", min(860, QtWidgets.QApplication.primaryScreen().availableGeometry().height() - 120))
        pic.clicked.connect(self.click)
        lay.addWidget(pic)
        side = QtWidgets.QVBoxLayout()
        lay.addLayout(side)
        head = QtWidgets.QLabel("초록 표시가 웹캠 위에 있나요?" if found else "웹캠을 찾지 못했습니다")
        head.setObjectName("head")
        side.addWidget(head)
        side.addWidget(QtWidgets.QLabel(("웹캠 위에 있으면 '맞음'을 누르세요.\n\n다른 곳에 있으면 " if found else "")
                                        + "사진에서 웹캠의\n몸통 가운데를 클릭하세요.\n그 자리에서 위치를 다시 잽니다."))
        if found and not good:
            warn = QtWidgets.QLabel("얼굴 점의 오차가 커서 이 결과는 쓸 수 없습니다.\n웹캠을 클릭해 다시 계산하거나,\n'웹캠 위치'를 다시 하세요.")
            warn.setStyleSheet("color:#b3261e; font-weight:600;")
            side.addWidget(warn)
        side.addStretch(1)
        self.yes = None
        if found and good:
            self.yes = QtWidgets.QPushButton("맞음")
            self.yes.setObjectName("go")
            self.yes.clicked.connect(self.accept)
            side.addWidget(self.yes)
        no = QtWidgets.QPushButton("나중에")
        no.setAutoDefault(False)
        no.clicked.connect(self.reject)
        side.addWidget(no)

    def click(self, x, y):
        o, dx, dy = (self.info[k] for k in ("origin", "dx", "dy"))
        self.pixel = round(o[0] + dx[0] * x + dy[0] * y), round(o[1] + dx[1] * x + dy[1] * y)
        self.accept()


class MotionDialog(QtWidgets.QDialog):
    """로봇을 움직이기 전의 마지막 확인. 모두 체크해야 시작할 수 있다."""

    def __init__(self, parent, title, what, items):
        super().__init__(parent)
        self.setWindowTitle("로봇을 움직입니다")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)
        head = QtWidgets.QLabel(title)
        head.setObjectName("head")
        lay.addWidget(head)
        lay.addWidget(QtWidgets.QLabel(what))
        self.ok, no = QtWidgets.QPushButton("로봇 시작"), QtWidgets.QPushButton("취소")
        self.ok.setObjectName("go")
        self.ok.setEnabled(False)
        self.ok.setAutoDefault(False)
        no.setDefault(True)
        self.boxes = [QtWidgets.QCheckBox(i) for i in items]
        for b in self.boxes:
            b.toggled.connect(lambda _: self.ok.setEnabled(all(x.isChecked() for x in self.boxes)))
            lay.addWidget(b)
        self.ok.clicked.connect(self.accept)
        no.clicked.connect(self.reject)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(no, 1)
        row.addWidget(self.ok, 1)
        lay.addLayout(row)


class Window(QtWidgets.QMainWindow):
    """kind: 지금 하는 일. check, robot, webcam, cables는 scan_node가, gaze, live, collect는 다른 프로그램이 한다."""

    def __init__(self, link, store, python):
        super().__init__()
        self.link, self.store, self.python = link, store, python
        self.plan = ScanPlan(load_scan(os.path.join(get_package_share_directory("cobot2_gaze"), "config", "scan.yaml")))
        self.kind, self.keys, self.session, self.programs = None, [], None, []
        self.stopping, self.check_time, self.live_robot, self.face_failed, self.before = False, 0.0, False, False, None
        self.setWindowTitle("캘리브레이션")
        self.build()
        link.feedback.connect(self.on_feedback)
        link.ended.connect(self.on_result)
        link.face.connect(self.show_face)
        link.said.connect(self.write)
        link.asked_live.connect(self.live_by_voice)
        self.missing = 0
        self.guard = QtCore.QTimer(self, interval=1000, timeout=self.watch_node)
        self.guard.start()
        self.refresh()
        self.suggest()

    # ------------------------------------------------------------ 화면 ---
    def button(self, text, do, name=""):
        b = QtWidgets.QPushButton(text)
        b.setObjectName(name)
        b.clicked.connect(lambda _: do())
        return b

    def build(self):
        root, both = QtWidgets.QWidget(), QtWidgets.QWidget()
        side = QtWidgets.QHBoxLayout(both)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(0)
        self.cam = CameraPanel(self.link)
        self.cam.hide()
        side.addWidget(root, 1)
        side.addWidget(self.cam)
        self.setCentralWidget(both)
        lay = QtWidgets.QVBoxLayout(root)
        lay.setContentsMargins(20, 16, 20, 14)
        lay.setSpacing(12)

        row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("캘리브레이션")
        title.setObjectName("title")
        self.cam_btn = self.button("로봇 카메라 보기", lambda: self.show_cam(self.cam.isHidden()))
        self.help_btn = self.button("사용 방법", self.show_help)
        self.all_btn = self.button("전체 선택", self.toggle_all)
        row.addWidget(title)
        row.addStretch(1)
        for b in (self.cam_btn, self.help_btn, self.all_btn):
            row.addWidget(b)
        lay.addLayout(row)

        row = QtWidgets.QHBoxLayout()                   # 지도와 웹캠 위치는 모두의 것이고, 시선 보정만 사람마다 다르다
        self.who, self.glasses = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for text, value in (("안경: 고르세요", None), ("안경 안 씀", False), ("안경 씀", True)):
            self.glasses.addItem(text, value)
        self.fill_who()
        self.who.activated.connect(self.pick_who)
        self.glasses.activated.connect(self.pick_who)
        hint = QtWidgets.QLabel("보정은 사람과 안경마다 따로 저장됩니다")
        hint.setObjectName("small")
        for w in (QtWidgets.QLabel("시선을 쓸 사람"), self.who, self.glasses, hint):
            row.addWidget(w)
        row.addStretch(1)
        lay.addLayout(row)

        card = QtWidgets.QFrame()
        card.setObjectName("card")
        grid = QtWidgets.QGridLayout(card)
        grid.setContentsMargins(18, 12, 18, 12)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(0, 1)
        self.box, self.state = {}, {}
        for n, (key, name, text) in enumerate(ITEMS):
            if n:
                line = QtWidgets.QFrame()
                line.setObjectName("line")
                grid.addWidget(line, 3 * n - 1, 0, 1, 2)
            b, d, st = QtWidgets.QCheckBox(name), QtWidgets.QLabel(text), QtWidgets.QLabel()
            self.box[key], self.state[key] = b, st
            b.toggled.connect(self.buttons)
            d.setObjectName("small")
            d.setContentsMargins(34, 0, 0, 4)
            st.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(b, 3 * n, 0)
            grid.addWidget(d, 3 * n + 1, 0)
            grid.addWidget(st, 3 * n, 1, 2, 1)
        lay.addWidget(card)

        self.banner = QtWidgets.QLabel()
        self.banner.setWordWrap(True)
        self.banner.setMinimumHeight(84)
        self.banner.setAlignment(Qt.AlignCenter)
        self.face = QtWidgets.QLabel()                  # 자리를 맞추는 동안의 두 카메라
        self.face.setAlignment(Qt.AlignCenter)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setFormat("%v / %m 자세")
        for w in (self.banner, self.face, self.bar):
            lay.addWidget(w)

        row = QtWidgets.QHBoxLayout()
        self.go_btn, self.stop_btn = self.button("시작", self.start, "go"), self.button("정지 (Esc)", self.stop, "stop")
        for b in (self.go_btn, self.stop_btn):
            b.setMinimumHeight(62)
            row.addWidget(b, 1)
        lay.addLayout(row)
        note = QtWidgets.QLabel("정지 버튼은 비상정지를 대신하지 않습니다.")
        note.setObjectName("small")
        note.setAlignment(Qt.AlignCenter)
        lay.addWidget(note)

        row = QtWidgets.QHBoxLayout()
        self.live_btn, self.collect_btn = self.button("실시간 보기", self.live, "flat"), self.button("학습 자료 모으기", self.collect, "flat")
        self.where_btn, self.back_btn = self.button("웹캠 위치 확인", self.confirm_webcam, "flat"), self.button("시작 자세로 복귀", self.go_back, "flat")
        self.gaps_btn = self.button("빈 곳 더 찍기", self.fill_gaps, "flat")
        self.log_btn = self.button("기록 보기", lambda: self.show_log(self.log.isHidden()), "flat")
        for b in (self.live_btn, self.collect_btn, self.gaps_btn, self.where_btn):
            row.addWidget(b)
        row.addStretch(1)
        for b in (self.back_btn, self.log_btn):
            row.addWidget(b)
        lay.addLayout(row)
        self.log = QtWidgets.QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(4000)
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.log.setMinimumHeight(240)
        lay.addWidget(self.log, 1)
        for b in root.findChildren(QtWidgets.QAbstractButton):
            b.setFocusPolicy(Qt.NoFocus)                # 잘못 눌린 스페이스나 Enter가 아무것도 시작하지 않게
        QtWidgets.QShortcut(QtGui.QKeySequence(Qt.Key_Escape), self, activated=self.stop)
        for w in (self.face, self.bar, self.back_btn, self.log):
            w.hide()
        self.say("보정할 항목을 고르세요.")

    def fit(self, width=None):
        QtCore.QTimer.singleShot(0, lambda: self.resize(width or self.width(), self.minimumSizeHint().height()))

    def show_help(self):
        """켜 둔 채로도 정지를 누를 수 있다."""
        if not hasattr(self, "help"):
            self.help = QtWidgets.QDialog(self)
            self.help.setWindowTitle("사용 방법")
            text = QtWidgets.QLabel(HELP)
            text.setWordWrap(True)
            text.setFixedSize(640, text.heightForWidth(640) + 8)
            lay = QtWidgets.QVBoxLayout(self.help)
            lay.setContentsMargins(24, 10, 24, 18)
            lay.addWidget(text)
        self.help.show()
        self.help.raise_()

    def show_cam(self, on):
        if on != self.cam.isHidden():
            return
        wide = self.cam.sizeHint().width()
        width = self.width() + (wide if on else -wide)
        self.cam.setVisible(on)
        self.cam.start() if on else self.cam.stop()
        self.cam_btn.setText("로봇 카메라 닫기" if on else "로봇 카메라 보기")
        for part in (self.centralWidget(), self):       # 예전 최소 너비를 잊게
            part.layout().activate()
        self.fit(width)

    def show_log(self, on):
        self.log.setVisible(on)
        self.log_btn.setText("기록 닫기" if on else "기록 보기")
        self.fit()

    def write(self, text):
        self.log.appendPlainText(text)

    def show_face(self, data):
        pic = QtGui.QPixmap()
        if self.kind == "robot" and not self.stopping and pic.loadFromData(data):
            self.face.setPixmap(pic.scaled(700, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.face.show()

    def end_face(self):
        if not self.face.isHidden():
            self.face.hide()
            self.fit()

    def say(self, text, kind="info"):
        bg, fg = COLORS[kind]
        self.banner.setText(text)
        self.banner.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:8px; padding:10px; font-weight:700; font-size:{26 if kind == 'look' else 17}px;")

    # ------------------------------------------------------------ 상태 ---
    def fill_who(self):
        p = self.store.person()
        self.who.clear()
        self.who.addItems([*p["codes"], "새 사람 추가"])
        self.who.setCurrentText(p["code"])
        self.glasses.setCurrentIndex(self.glasses.findData(p["glasses"]))

    def pick_who(self, _=0):
        old = self.store.person()
        code, glasses = self.who.currentText(), self.glasses.currentData()
        if self.who.currentIndex() == self.who.count() - 1:       # 다음 번호를 준다. 이름은 적지 않는다
            code, glasses = f"P{max(int(c[1:]) for c in old['codes']) + 1:02d}", None
        elif code != old["code"]:                       # 앞사람의 안경을 물려받지 않게
            glasses = None
        self.store.set_person(code, glasses)
        self.fill_who()
        self.refresh()
        self.suggest()

    def who_ready(self):
        p = self.store.person()
        if p["glasses"] is None:
            self.say(f"맨 위에서 {p['code']}의 안경 여부를 먼저 고르세요.", "bad")
        return p["glasses"] is not None

    def picked(self):
        return [k for k, *_ in ITEMS if self.box[k].isChecked()]

    def tick(self, keys):
        for k, b in self.box.items():
            b.setChecked(k in keys)

    def toggle_all(self):
        self.tick([] if len(self.picked()) == len(ITEMS) else self.box)

    def refresh(self):
        s, who = self.store.status(), in_korean(self.store.user())
        self.now, g = s, s["gaze"]

        def put(key, text, good):
            self.state[key].setText(text)
            self.state[key].setStyleSheet(f"color:{'#17663a' if good else '#b3261e'}; font-weight:600; font-size:14px;")
        for k in GOOD:
            put(k, f"완료  {when(s[k])}" if s[k] else "필요함", bool(s[k]))
        if s["webcam"] is None:
            put("webcam", "필요함", False)
        elif s["failed"]:
            put("webcam", f"{when(s['failed'])} 실패\n({when(s['webcam'])} 값 사용 중)", False)
        elif s["unconfirmed"]:
            put("webcam", "사진 확인 필요", False)
        else:
            put("webcam", f"완료  {when(s['webcam'])}", True)
        self.gaze_ok = bool(g and g["lens"] and s["webcam"] and g["session"] == s["webcam"])
        if self.gaze_ok and not s["failed"]:
            put("gaze", f"완료  {when(g['file'])}  ({who})\n렌즈 보기", True)
        else:
            put("gaze", ("다시 필요" if g else "필요함") + f"\n({who})", False)
        self.review = next((d for d in (s["failed"], s["unconfirmed"]) if d and (self.webcam_folder(d) / "where.json").exists()), None)
        self.buttons()

    def webcam_folder(self, session):
        return self.store.scan(session) / "webcam_calib"

    def suggest(self):
        """없거나 오래된 것을 미리 골라, 처음 쓰는 사람은 시작만 누르면 되게 한다."""
        s = self.now
        need = [k for k in GOOD if not s[k]] + (["webcam"] if s["webcam"] is None or s["failed"] else [])
        need += ["gaze"] if not self.gaze_ok or "webcam" in need else []
        self.tick(need)
        if s["unconfirmed"] and "webcam" not in need:
            self.say("먼저 아래 '웹캠 위치 확인'을 누르세요.")
        elif need:
            self.say("필요한 항목을 미리 체크해 두었습니다. '시작'을 누르세요.\n할 일은 그때그때 여기에 나옵니다.")
        else:
            self.say("모두 완료되어 있습니다. '실시간 보기'를 눌러 보세요.\n무언가 옮겼다면 그 항목을 체크하고 '시작'을 누르세요.", "good")

    def busy(self):
        return self.kind is not None

    def robot_running(self):
        return self.kind in ("robot", "gaze") or self.kind == "live" and self.live_robot

    def seconds(self, keys):
        return self.plan.seconds([k for k in keys if k in ("table", "wall", "webcam")]) + (GAZE_S if "gaze" in keys else 0)

    def buttons(self, _=False):
        idle, keys = not self.busy(), self.picked()
        for w in (*self.box.values(), self.all_btn, self.who, self.glasses, self.live_btn, self.collect_btn, self.gaps_btn, self.where_btn, self.back_btn):
            w.setEnabled(idle)
        self.all_btn.setText("전체 해제" if len(keys) == len(ITEMS) else "전체 선택")
        self.go_btn.setEnabled(idle and bool(keys))
        self.go_btn.setText(f"시작  ·  약 {clock(self.seconds(keys))}" if keys else "시작")
        self.stop_btn.setEnabled(not idle and not self.stopping)
        self.where_btn.setVisible(getattr(self, "review", None) is not None)

    # ------------------------------------------------------------ 시작 ---
    def begin(self, kind):
        self.kind, self.stopping = kind, False
        self.bar.setMaximum(1)
        self.bar.setValue(0)
        self.bar.setVisible(kind == "robot" and self.keys != [HOME])
        self.buttons()

    def ask(self, kind, job, **more):
        """scan_node에 일을 시킨다."""
        self.begin(kind)
        self.link.send(job, **more)

    def run(self, kind, *cmds):
        """다른 프로그램의 창을 켠다."""
        self.begin(kind)
        for c in cmds:
            self.write("\n$ " + " ".join(c))
            try:
                p = Program(c)
            except OSError as e:
                self.write(str(e))
                continue
            p.line.connect(self.write)
            p.ended.connect(self.on_end)
            self.programs.append(p)
        if len(self.programs) < len(cmds):
            self.say("프로그램을 켜지 못했습니다. '기록 보기'를 누르세요.", "bad")
            if self.programs:
                self.stop()
            else:
                self.kind = None
                self.buttons()

    def gaze_cmd(self, *params):
        out = [self.python, "-m", "cobot2_gaze.gaze_node", "--ros-args"]
        for p in (f"data_dir:='{self.store.root}'", *params):
            out += ["-p", p]
        return out

    def blocked(self):
        names = [OTHERS[n] for n in self.link.running(OTHERS) if n != self.link.node.get_name()]
        if names:
            self.say(f"먼저 꺼 주세요: {', '.join(names)}", "bad")
        return bool(names)

    def robot_keys(self):
        return [k for k in self.keys if k not in ("gaze", HOME, GAPS)]

    def start(self):
        if self.busy() or not self.picked() or "gaze" in self.picked() and not self.who_ready():
            return
        self.keys = self.picked()
        self.log.clear()
        self.start_check() if self.robot_keys() else self.start_gaze()

    def go_back(self):
        if self.busy() or self.blocked():
            return
        self.keys = [HOME]
        if not self.link.scan_ready():
            self.say("스캔 노드(scan_node)가 꺼져 있습니다. 이 창을 launch로 다시 켜세요.", "bad")
        elif self.ask_motion():
            self.say("곧 로봇이 움직입니다. 비상정지를 잡으세요.", "look")
            self.ask("robot", GOAL.HOME)

    def fill_gaps(self):
        """방금 한 스캔에서 못 본 곳을 로봇이 스스로 찾아가 찍는다. 스캔처럼 먼저 계산만 해 본다."""
        if not self.busy():
            self.keys = [GAPS]
            self.log.clear()
            self.start_check()

    def start_check(self):
        if self.blocked():
            return
        problem = webcam_problem() if "webcam" in self.keys else ""
        if not problem and not self.link.scan_ready():
            problem = "스캔 노드(scan_node)가 꺼져 있습니다. 이 창을 launch로 다시 켜세요."
        if not problem and not self.link.camera_on():
            problem = "로봇 손목 카메라(RealSense) 프로그램이 꺼져 있습니다.\n카메라를 켠 뒤 다시 시작하세요."
        if problem:
            self.say(problem, "bad")
            return
        self.say("1단계: 안전 검사 중입니다. 로봇은 움직이지 않습니다.")
        if self.keys == [GAPS]:
            self.ask("check", GOAL.CHECK_GAPS)
        else:
            self.ask("check", GOAL.CHECK, parts=self.robot_keys())

    def start_robot(self):
        """같은 선택의 안전 검사를 통과했을 때만 온다."""
        if not self.ask_motion():
            self.say("취소했습니다. 로봇은 움직이지 않았습니다.")
        elif self.busy() or self.blocked():
            return
        elif time.time() - self.check_time > CHECK_VALID_S:
            self.say("검사한 지 10분이 지났습니다. 다시 시작하세요.", "bad")
        else:
            self.say("곧 로봇이 움직입니다. 비상정지를 잡으세요.", "look")
            self.face_failed = False
            if self.keys == [GAPS]:
                self.ask("robot", GOAL.GAPS)
            else:
                self.ask("robot", GOAL.SCAN, parts=self.robot_keys())

    def ask_motion(self, gaze=False):
        keys = ["gaze"] if gaze else self.robot_keys()
        items = ["비상정지를 잡은 사람이 있음", "팔이 지나갈 곳에 사람과 물건이 없음"]
        if gaze:
            items += [f"지금 볼 사람은 {in_korean(self.store.user())}", "볼 사람이 웹캠 앞 평소 자리에 서 있음", "웹캠을 옮기지 않았음 (옮겼으면 '웹캠 위치'부터)"]
        elif "webcam" in keys:
            items.append("웹캠 앞에 사람이 서 있음")
        what = " + ".join(n for k, n, _ in ITEMS if k in keys) + f"  ·  로봇 약 {clock(self.seconds(keys))}" if keys else "시작 자세로 복귀"
        if self.keys == [GAPS]:
            room = self.plan.scan["gaps"]
            what = f"빈 곳 더 찍기  ·  많아야 {room['photos']}장, {room['minutes']}분쯤"
            items += ["로봇이 갈 곳을 스스로 정함을 알고 있음", "스캔한 뒤로 물건과 웹캠을 옮기지 않았음", "끝날 때까지 로봇을 지켜봄"]
        title = "길은 움직이기 직전마다 검사합니다" if gaze or not keys else "안전 검사를 통과했습니다"
        return MotionDialog(self, title, what, items).exec_() == QtWidgets.QDialog.Accepted

    def ready_to_look(self):
        """시선 프로그램에는 웹캠 위치와 테이블 사진이 있어야 한다."""
        s = self.now
        problem = "먼저 '테이블'과 '웹캠 위치'를 보정하세요." if s["webcam"] is None or s["table"] is None else \
            "먼저 아래 '웹캠 위치 확인'을 누르세요." if s["unconfirmed"] else ""
        if not problem and self.blocked():
            return False
        problem = problem or webcam_problem()
        if problem:
            self.say(problem, "bad")
            return False
        return not s["failed"] or Box.question(self, "예전 웹캠 위치", f"{when(s['webcam'])}의 웹캠 위치를 씁니다.\n그 뒤 웹캠을 옮겼다면 결과가 틀립니다. 계속할까요?",
                                               Box.Yes | Box.No, Box.No) == Box.Yes

    def start_gaze(self):
        if self.busy() or not self.ready_to_look():
            return
        if not self.ask_motion(gaze=True):
            self.say("취소했습니다. 로봇은 움직이지 않았습니다.")
            return
        self.say("시선 보정 창을 여는 중입니다. 할 일은 그 창에 나옵니다.\n비상정지를 손에 드세요.", "look")
        self.before = self.now["gaze"]
        self.run("gaze", self.gaze_cmd("move_robot:=true", "start:=calibrate"))

    def collect(self):
        if self.busy() or not self.who_ready() or not self.ready_to_look():
            return
        self.say("창을 여는 중입니다. 서는 자리와 할 일은 그 창에 나옵니다. 로봇은 움직이지 않습니다.")
        self.run("collect", [self.python, "-m", "cobot2_gaze.collect", "--data-dir", str(self.store.root)])

    def live(self):
        if self.busy() or not self.who_ready() or not self.ready_to_look():
            return
        if not self.gaze_ok:
            self.say(f"{in_korean(self.store.user())}: 이 웹캠 위치에서 한 시선 보정이 없습니다.\n먼저 '시선'을 골라 보정하세요.", "bad")
            return
        moves = self.ask_live()
        if moves is None:
            return
        self.live_robot = moves
        self.log.clear()
        self.say("창을 여는 중입니다. 할 일은 그 창의 맨 위에 나옵니다.\n끝내려면 '정지'를 누르세요." if not moves else
                 "창을 여는 중입니다. 스페이스 키나 '로키'라는 말에 로봇이 움직입니다.\n비상정지를 손에 들고 로봇 주변을 비우세요. 끝내려면 '정지'를 누르세요.")
        self.run("live", [sys.executable, "-m", "cobot2_gaze.table_scene_node", "--ros-args", "-p", f"data_dir:='{self.store.root}'"],
                 self.gaze_cmd(f"move_robot:={str(moves).lower()}", "voice:=true"))

    def live_by_voice(self):
        """"헬로 로키"라고 했다: '실시간 보기'를 누른 것과 같다. 로봇을 움직일지는 화면에서 고른다."""
        if QtWidgets.QApplication.activeModalWidget() is None and not self.busy():
            self.raise_()
            self.live()

    def ask_live(self):
        """로봇도 움직일지. 취소하면 None"""
        box = Box(Box.Question, "로봇도 움직일까요?",
                  "스페이스 키로 '지금 보는 곳'을 확인할 때, 로봇이 카메라로 그곳을 보러 가게 할까요?\n\n"
                  "움직이게 하려면: 비상정지를 손에 들고, 로봇 주변을 비우세요.\n"
                  "전선, 새로 놓은 물체, 사람은 로봇이 모릅니다. 웹캠을 옮겼다면 먼저 '웹캠 위치'를 다시 보정하세요.", parent=self)
        still = box.addButton("움직이지 않음", Box.AcceptRole)
        moves = box.addButton("로봇 움직임", Box.DestructiveRole)
        cancel = box.addButton("취소", Box.RejectRole)
        box.setDefaultButton(still)
        box.setEscapeButton(cancel)
        box.exec_()
        return {moves: True, still: False}.get(box.clickedButton())

    def stop(self):
        if not self.busy() or self.stopping:
            return
        self.stopping = True
        for p in self.programs:
            p.interrupt()
        if not self.programs:
            self.link.cancel()
        moving = self.robot_running()
        self.say("정지 신호를 보냈습니다. 로봇이 바로 멈추지 않으면 비상정지를 누르세요!" if moving else "끝내는 중입니다.", "bad" if moving else "info")
        self.buttons()

    # -------------------------------------------------------- 진행 상황 ---
    def on_feedback(self, f):
        if self.kind != "robot" or self.stopping:
            return
        user = "webcam" in self.keys
        if f.stage not in ("FACE", "READY"):
            self.end_face()
        if f.total:
            self.bar.setMaximum(f.total)
            self.bar.setValue(f.step - (f.stage == "MOVING"))
        if f.stage == "COUNTDOWN":
            what = "시작 자세로 돌아갑니다" if f.word == "back" or self.keys == [HOME] else "시작 자세로 움직입니다" if f.word == "home" else "움직여 촬영을 시작합니다"
            self.say(f"{f.seconds}초 뒤 로봇이 {what}\n비상정지를 잡으세요. 막으려면 정지를 누르세요.", "look")
        elif f.stage == "HOMING" or f.stage == "MOVING" and f.step == 1:
            self.say("로봇이 움직입니다! 팔 가까이 가지 마세요.", "look")
        elif f.stage == "HOMED":
            self.say("시작 자세에 도착했습니다. 로봇이 곧 다시 움직입니다.", "look")
        elif f.stage in ("MOVING", "PHOTO") and f.word == "gap":
            self.say(f"못 본 곳을 찾아가 찍고 있습니다 ({f.step}번째). 팔 가까이 가지 마세요.", "look")
        elif f.stage == "MOVING":
            left = f.total - f.step
            if not user:
                self.say("로봇이 촬영 중입니다. 팔 가까이 가지 마세요.")
            elif left:
                self.say(f"로봇이 촬영 중입니다. {left}자세 뒤에 웹캠을 볼 차례입니다.\n아직은 편하게 계세요. 차례가 되면 '삐삐' 소리가 납니다.")
            else:
                self.say("다음이 웹캠 차례입니다. 웹캠 앞에 서세요.", "look")
        elif f.stage == "READY":
            self.say("곧 웹캠 촬영입니다. 웹캠 앞에 서세요.\n'긴 삐' 소리가 나면 웹캠을 보고 가만히", "look")
        elif f.stage == "FACE":
            self.say(f"로봇은 멈춰 있습니다. {FACE.get(f.word, '좋습니다. 그대로 계세요')}\n양쪽 네모가 초록색이 되면 웹캠을 보세요", "look")
        elif f.stage == "HOLD":
            self.say("웹캠을 보고 가만히 있으세요", "look")
        elif f.stage == "RETURNING":
            self.say("촬영이 끝났습니다. 로봇이 돌아가는 중입니다.")
        elif f.stage == "COMPUTING":
            self.say(f"촬영이 끝났습니다. 움직여도 됩니다. {f.message}입니다.")

    def watch_node(self):
        """scan_node가 도중에 죽으면 결과가 오지 않는다. 창이 끝없이 기다리지 않게 한다."""
        waiting = self.busy() and not self.programs
        self.missing = self.missing + 1 if waiting and not self.link.scan_ready() else 0
        if self.missing >= LOST_S:
            self.kind, self.stopping, self.missing = None, False, 0
            self.end_face()
            self.bar.hide()
            self.refresh()
            self.say("스캔 노드가 꺼졌습니다. 로봇이 아직 움직이면 비상정지를 누르세요!\n이 창을 닫고 launch로 다시 켜세요.", "bad")

    def on_result(self, r):
        """scan_node의 일이 끝났다. r: RunScan.Result 또는 None (받지 않음)"""
        if not self.busy() or self.programs:            # 잃어버린 줄 알았던 일의 늦은 결과
            return
        kind, stopped, self.kind, self.stopping = self.kind, self.stopping, None, False
        self.end_face()
        self.bar.hide()
        self.refresh()
        after = None
        if r is None:
            self.say("스캔 노드가 다른 일을 하고 있습니다. 잠시 뒤에 다시 하세요.", "bad")
            return
        self.write(f"결과: {'성공' if r.success else r.error_code} {r.message}")
        if kind == "check":
            if stopped:
                self.say("중단했습니다. 로봇은 움직이지 않았습니다.")
            elif r.success:
                self.check_time, after = time.time(), self.start_robot
            else:
                self.say("안전 검사 실패: " + r.message, "bad")
        elif kind == "robot":
            self.back_btn.setVisible(r.away)
            if r.error_code == "CANCELED":
                self.say("정지했습니다. 팔은 멈춘 자리에 있습니다.\n아래 '시작 자세로 복귀'를 누르거나 펜던트로 옮기세요." if r.away else "정지했습니다.", "bad")
            elif not r.success:
                self.say(f"끝까지 하지 못했습니다: {r.message}" + ("\n로봇은 그 자리에 있습니다. 주변을 확인하세요." if r.away else ""), "bad")
            elif self.keys == [HOME]:
                self.say("시작 자세로 돌아왔습니다.", "good")
            elif self.keys == [GAPS]:
                self.say(f"{r.message}\n시작 자세로 돌아왔습니다.", "good")
            else:
                self.session, self.face_failed, after = r.session, r.face_failed, self.after_scan
        elif kind == "cables":
            if r.success:
                after = self.scan_done
            else:
                self.say("전선 위치를 갱신하지 못했습니다. 예전 것을 계속 씁니다.\n테이블 사진은 저장되었습니다. '기록 보기'를 확인하세요.", "bad")
        elif kind == "webcam":
            if r.success:
                after = self.after_webcam
            else:
                self.say("웹캠 위치를 다시 계산하지 못했습니다: " + r.message, "bad")
        if after:
            QtCore.QTimer.singleShot(0, after)

    def on_end(self, program, code):
        """다른 프로그램이 끝났다. 실시간 보기는 둘 중 하나가 끝나면 다른 것도 끝낸다."""
        self.programs.remove(program)
        if self.programs:
            self.stop()
            return
        kind, stopped, self.kind, self.stopping = self.kind, self.stopping, None, False
        self.refresh()
        if kind == "gaze":
            g = self.now["gaze"]
            if g and g != self.before and self.gaze_ok:
                self.say(f"시선 보정을 마쳤습니다. 네 곳이 서로 평균 {g['mean']:.1f}도 안에서 맞습니다."
                         + ("\n'실시간 보기'로 확인하세요." if g["shift"] else "\n처음 하는 사람입니다. '실시간 보기'에서 6곳을 확인하면 더 정확해집니다."), "good")
                self.tick([])
            elif stopped or code == 0:
                self.say("시선 보정을 저장하지 않고 끝냈습니다.")
            else:
                self.say("시선 보정이 오류로 끝났습니다. '기록 보기'를 누르세요.", "bad")
        elif not stopped and code != 0:
            self.say("프로그램이 오류로 끝났습니다. '기록 보기'를 누르세요.", "bad")
        else:
            self.say("보정할 항목을 고르세요.")

    # -------------------------------------------------------- 스캔한 뒤 ---
    def after_scan(self):
        """스캔이 실제로 준 것을 보고, 좋을 때만 이어서 한다."""
        for k, name, _ in ITEMS[:2]:
            seen = self.store.covered(self.session, k)
            if k in self.keys and seen < GOOD[k]:
                self.say(f"{name} 사진이 부족합니다 (보인 부분 {seen:.0%}, 기준 {GOOD[k]:.0%}).\n이전 사진을 계속 씁니다. 다시 해 보세요.", "bad")
                return
        if "table" in self.keys and Box.question(
                self, "테이블이 비어 있었나요?", "방금 촬영할 때 테이블에 전선만 있고 물건은 없었나요?\n\n"
                "예: 전선 위치를 새로 기억해, 전선을 물체로 잘못 보지 않게 합니다.\n"
                "아니요: 전선 위치는 예전 것을 그대로 씁니다. (물건이 있었는데 '예'를 누르면 그 물건을 못 찾게 됩니다)", Box.Yes | Box.No, Box.No) == Box.Yes:
            self.say("전선 위치를 기억하는 중입니다. 로봇은 움직이지 않습니다.")
            self.ask("cables", GOAL.CABLES, session=self.session)
            return
        self.scan_done()

    def scan_done(self):
        self.after_webcam() if "webcam" in self.keys else self.next_step()

    def after_webcam(self):
        if self.face_failed:
            self.say("웹캠 위치를 구하지 못했습니다. 얼굴이 두 카메라에 함께 들어오지\n않았습니다. 선 자리를 바꾸고 '웹캠 위치'만 다시 하세요.", "bad")
        elif (self.webcam_folder(self.session) / "where.json").exists():
            self.check_webcam(self.session)
        else:
            self.say("웹캠 위치를 구하지 못했습니다. 얼굴이 웹캠과 로봇 카메라에\n모두 보여야 합니다. '웹캠 위치'를 다시 하세요.", "bad")

    def next_step(self):
        self.refresh()
        if "gaze" in self.keys:
            self.start_gaze()
        else:
            self.say("선택한 보정을 마쳤습니다." + ("" if self.gaze_ok else "\n다음은 '시선'입니다."), "good")
            self.tick([])

    def confirm_webcam(self):
        if self.review and not self.busy():
            self.keys, self.face_failed = ["webcam"], False
            self.check_webcam(self.review)

    def check_webcam(self, session):
        d = WebcamDialog(self, self.webcam_folder(session))
        if d.exec_() != QtWidgets.QDialog.Accepted:
            self.say("웹캠 위치를 아직 확인하지 않았습니다.\n아래 '웹캠 위치 확인'을 누르세요.", "bad")
            self.refresh()
        elif d.pixel:
            self.session = session
            self.say("클릭한 곳에서 웹캠 위치를 다시 계산합니다.")
            self.ask("webcam", GOAL.WEBCAM, session=session, webcam_pixel=list(d.pixel))
        else:
            self.store.confirm_webcam(session)
            self.next_step()

    def closeEvent(self, e):  # noqa: N802  Qt가 부르는 이름
        if self.robot_running():
            self.say("로봇이 움직이는 동안에는 닫을 수 없습니다. 먼저 정지를 누르세요.", "bad")
            e.ignore()
            return
        self.stop()
        self.cam.stop()
        e.accept()


def use_own_qt():
    """OpenCV를 불러오면 자기 Qt 경로를 환경변수에 넣는데, 그대로 두면 PyQt5 창이 켜지다 죽는다."""
    for name in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "cv2" in os.environ.get(name, ""):
            del os.environ[name]


def main(args=None):
    use_own_qt()
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyleSheet(STYLE)
    link = ScanLink()
    try:
        store = DataStore(link.node.declare_parameter("data_dir", "").value)
        w = Window(link, store, link.node.declare_parameter("python", "python3").value)

        def leave(*_):
            """Ctrl+C나 launch의 종료: 하던 일을 멈추고, 끝나면 닫는다."""
            w.stop()
            timer = QtCore.QTimer(w, interval=100, timeout=lambda: None if w.busy() else app.quit())
            timer.start()
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, leave)
        awake = QtCore.QTimer(interval=200, timeout=lambda: None)      # 파이썬이 신호를 처리할 틈
        awake.start()
        room = app.primaryScreen().availableGeometry()
        w.resize(min(760, room.width()), 10)
        w.show()
        if room.width() >= 760 + CameraPanel.WIDTH + 40:
            w.show_cam(True)
        code = app.exec_()
        w.cam.stop()
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    finally:
        link.close()
        rclpy.try_shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
