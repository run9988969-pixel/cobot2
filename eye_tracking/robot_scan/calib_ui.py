#!/usr/bin/env python3
"""Calibration window: tick what to calibrate, start, stop. For the PC that has command authority (MSI).

    python3 robot_scan/calib_ui.py          # system python, NOT inside .venv (needs ROS and PyQt5)

Start runs, one after the other: scan_sweep.py --check (the robot stays still) -> confirmation by a person at the
emergency stop -> the scan with the poses the ticked calibrations need (shared poses once) -> is the mark on the
webcam? -> gaze calibration. Every motion check stays in scan_sweep.py; this window only starts the programs.

STOP sends the same signal as Ctrl+C: scan_sweep.py sends the robot's stop command and stays there. This is NOT a safety
function and does not replace the emergency stop. The window can not be closed while the robot part runs.
"""
import argparse
import json
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import person  # noqa: E402

ROOT = HERE.parent
SCANS = ROOT / "scans"
RESULTS = ROOT / "results" / "gaze_table_test"
GOOD = {"table": 0.9, "wall": 0.35}      # share of the picture that must have been seen (same as gaze_live.py)
CHECK_VALID_S = 600

# key, title, when it is needed. All move the robot: table / wall / webcam with scan_sweep.py --parts, gaze with robot_look.py
ITEMS = [("table", "테이블 촬영", "로봇이 테이블을 촬영해 지도를 만듭니다. 박스까지 함께 찍습니다.\n물건을 치우고 하면 전선 위치도 갱신합니다.  다시 할 때: 테이블이나 전선을 옮김"),
         ("wall", "벽 촬영", "로봇이 앞쪽 벽을 촬영해 지도를 만듭니다.\n다시 할 때: 로봇이나 벽을 옮김, 벽에 붙인 것이 바뀜"),
         ("webcam", "웹캠 위치", "웹캠이 어디에 있는지 찾습니다. 사람이 웹캠 앞에 서야 합니다.\n다시 할 때: 웹캠을 옮기거나 돌림"),
         ("gaze", "시선 (로봇 카메라 렌즈 보기)", "보는 사람의 눈에 맞춥니다. 로봇이 카메라를 네 곳에서 보여 줍니다.\n다시 할 때: 사람이 바뀜, 웹캠 위치를 다시 보정함")]
# seconds per block for the one-stroke order of 2026-12-29: computed moves + about 3 s per photo, not yet timed on the robot
BLOCKS = {"table": 45, "wall": 25, "look": 16, "user": 18, "back": 7}
NEEDS = {"table": ("table", "wall", "back"), "wall": ("wall", "look", "back"), "webcam": ("user", "back")}


def seconds(keys):
    blocks = {b for k in keys for b in NEEDS.get(k, ())}
    return sum(BLOCKS[b] for b in blocks) + (120 if "gaze" in keys else 0)


def clock(sec):
    sec = int(round(sec / 10.0) * 10)
    return (f"{sec // 60}분 " if sec >= 60 else "") + (f"{sec % 60}초" if sec % 60 else "")


TEAM = "~/co_op_2_ws/cobot2/install/setup.bash"
# programs that must not run at the same time: (pattern in the command line, name shown)
OTHERS = [("scan_sweep.py", "다른 스캔"), ("robot_look.py", "로봇으로 보기"), ("scan_record.py", "스캔 녹화"), ("gaze_live.py", "시선 화면"), ("gaze_collect.py", "학습 자료 모으기"),
          ("live_table.py", "실시간 테이블"), ("record_poses", "자세 기록"),
          ("fill_photos.py", "빈 곳 촬영"), ("pick_lift", "집기 프로그램")]          # the HMI, its task executor and the jog window may run: see executor_free() and untouched() in scan_sweep.py
# text in "STOP: ..." -> what to do
HINTS = [("the arm is not at home", "로봇이 홈 위치가 아닙니다. 설정에서 '테이블 촬영'을 하면 먼저 홈으로 갑니다."),
         ("min old", "테이블 촬영이 오래됐습니다(20분 넘음). 물건이 옮겨졌을 수 있으니 '테이블'부터 다시 촬영하세요."),
         ("the webcam is not where", "웹캠이 보정한 자리에 없습니다. 로봇은 홈으로 돌아왔습니다. '웹캠 위치'부터 다시 보정하세요."),
         ("way not free", "갈 길이 막힌 것으로 나와 멈췄습니다. 로봇은 그 자리에 있습니다. 주변을 확인한 뒤 '테이블' 촬영을 하면 먼저 홈으로 갑니다."),
         ("the plan is old", "계산한 지 오래됐거나 그 뒤에 새로 찍었습니다. 각도와 경로를 다시 계산하세요."),
         ("no view of the empty places", "안전하게 갈 수 있는 자세 중에 빈 곳이 보이는 자세가 없습니다."),
         ("showed something in the way", "찍어 보니 길에 물건이 있어서 홈으로 돌아왔습니다. 그때까지 찍은 사진은 남아 있습니다."),
         ("something new is in the way", "이동 중에 카메라에 새 물건이 보여 멈췄습니다. 로봇은 그 자리에 있습니다. 주변을 확인하세요."),
         ("alarm: collision", "로봇이 충돌을 감지해 멈췄습니다. 로봇은 그 자리에 있습니다. 주변을 확인하세요."),
         ("alarm: connection", "로봇과 연결이 끊겼습니다. 움직이고 있으면 비상정지를 누르세요."),
         ("robot alarm", "로봇 경보가 떠서 멈췄습니다. 펜던트를 확인하세요. 기록: results/robot_alarms.txt"),
         ("moved from outside", "다른 곳(조그 창, HMI, 펜던트)에서 로봇을 움직여서 멈췄습니다. 로봇은 그 자리에 있습니다. 주변을 확인하고 처음부터 다시 하세요."),
         ("short of the target", "이동 중에 멈췄습니다(조그 창이나 펜던트의 정지). 로봇은 그 자리에 있습니다. 주변을 확인하고 다시 하세요."),
         ("not in autonomous", "티칭펜던트에서 자동(Auto) 모드로 바꾸세요."),
         ("not standby", "로봇이 대기 상태가 아닙니다. 펜던트의 알람과 서보를 확인하세요."),
         ("active TCP", "티칭펜던트에서 TCP를 GripperDA_v2로 바꾸세요."),
         ("another robot program", "로봇을 직접 움직이는 다른 프로그램을 끄고 다시 하세요."),
         ("task executor is busy", "HMI(작업 실행기)가 로봇을 쓰는 중입니다. 그 작업이 끝난 뒤 다시 하세요."),
         ("holds an object", "그리퍼가 물건을 잡고 있습니다. 물건을 내려놓은 뒤 다시 하세요."),
         ("ended the move", "작업 실행기가 이동을 끝냈습니다(HMI 정지 또는 오류)."),
         ("did not confirm the stop", "정지를 확인하지 못했습니다. 비상정지를 누르세요!"),
         ("cobot2_msgs is missing", "팀 메시지(cobot2_msgs)를 찾지 못했습니다. ~/co_op_2_ws/cobot2를 빌드하세요."),
         ("two task executors", "작업 실행기가 두 개 켜져 있습니다. 하나만 남기세요."),
         ("task executor", "작업 실행기가 응답하지 않습니다. HMI 쪽을 다시 켜거나 모두 끄세요."),
         ("two robot bringups", "브링업이 두 개 켜져 있습니다. 하나만 남기세요."),
         ("service missing", "로봇 브링업이 켜져 있는지, 같은 ROS 설정(도메인 4)인지 확인하세요."),
         ("did not answer", "로봇이 응답하지 않습니다. 브링업과 네트워크를 확인하세요."),
         ("home move", "홈까지 가는 길에 문제가 있습니다. 펜던트로 팔을 안전한 곳에 옮긴 뒤 다시 하세요."),
         ("problem(s)", "안전 검사에 걸렸습니다. 아래 기록에서 '<-' 표시된 줄을 보세요."),
         ("camera stream", "카메라 영상이 끊겼습니다. 카메라를 다시 켜고 해 보세요."),
         ("recorder", "녹화가 시작되지 않았습니다. 카메라가 켜져 있는지 확인하세요."),
         ("something was touched", "무언가에 닿아 멈췄습니다. 주변을 확인하세요.")]
# word from face_check.py -> what the person should do (right / left = the person's own)
FACE = {"right": "오른쪽으로 조금 움직이세요  →", "left": "←  왼쪽으로 조금 움직이세요", "back": "뒤로 조금 물러나세요",
        "closer": "앞으로 조금 오세요", "lower": "자세를 조금 낮추세요", "higher": "자세를 조금 높이세요",
        "rs-none": "로봇 카메라에 얼굴이 안 보입니다. 아래 화면을 보며 움직이세요", "wc-none": "웹캠에 얼굴이 안 보입니다. 웹캠 앞에 서세요",
        "none": "얼굴이 안 보입니다. 웹캠 앞에 서세요", "no-image": "카메라 영상을 기다리는 중입니다"}
STYLE = """
* { font-family: 'Noto Sans CJK KR', 'NanumGothic', sans-serif; font-size: 15px; color: #1d2330; }
QMainWindow, QDialog, QMessageBox { background: #f3f5f8; }
QFrame#card { background: white; border: 1px solid #d9dee7; border-radius: 10px; }
QLabel#title { font-size: 24px; font-weight: 700; }
QLabel#head { font-size: 17px; font-weight: 700; }
QLabel#small { color: #5b6578; font-size: 13px; }
QCheckBox { font-size: 17px; font-weight: 600; spacing: 10px; }
QCheckBox::indicator { width: 22px; height: 22px; }
QFrame#line { background: #e6eaf0; max-height: 1px; border: none; }
QPushButton { background: white; border: 1px solid #b9c2d0; border-radius: 8px; padding: 11px; font-weight: 600; }
QPushButton:hover { background: #eef2f8; }
QPushButton:disabled { color: #a3abb8; background: #eceff3; border-color: #dde2ea; }
QPushButton#go { background: #1f6feb; color: white; border: none; font-size: 20px; }
QPushButton#flat { border: none; background: transparent; color: #1f6feb; padding: 4px 8px; }
QPushButton#go:disabled { background: #b9cdee; color: white; }
QPushButton#stop { background: #d1242f; color: white; border: none; font-size: 20px; }
QPushButton#stop:disabled { background: #e7c3c6; color: white; }
QPlainTextEdit { background: #11151c; color: #d7dde8; font-family: 'DejaVu Sans Mono', monospace; font-size: 12px; border-radius: 8px; }
QProgressBar { border: 1px solid #c8d0dc; border-radius: 6px; text-align: center; background: white; height: 22px; }
QProgressBar::chunk { background: #8db8f5; border-radius: 5px; }
"""


def read_json(f):
    try:
        return json.loads(Path(f).read_text())
    except (OSError, ValueError):
        return None


def when(name):
    """'20261228_084255...' -> '12-28 08:42'"""
    try:
        return datetime.strptime(name[:15], "%Y%m%d_%H%M%S").strftime("%m-%d %H:%M")
    except ValueError:
        return name


def running_others(robot=True):
    """Names of programs that would fight over the camera or the webcam, and (robot=True) over the robot. The jog
    window may stay open: scan_sweep.py stops when the arm was moved from there between two of its moves."""
    found = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit() and int(d.name) != os.getpid():
            try:
                argv = (d / "cmdline").read_bytes().decode(errors="ignore").split("\0")
            except OSError:
                continue
            # the program itself, not an editor or a shell that has the name in its text
            if not argv or not re.search(r"python|ros2|cobot2", os.path.basename(argv[0])):
                continue
            for key, label in OTHERS if robot else OTHERS[:4]:
                if any(key in a and len(a) < 200 for a in argv) and label not in found:
                    found.append(label)
    return found


def camera_on():
    """Is the RealSense program running on this PC? Checked first: the scan would only notice after moving home."""
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if "realsense2_camera_node" in (d / "cmdline").read_bytes().decode(errors="ignore").split("\0")[0]:
                    return True
            except OSError:
                pass
    return False


def webcam_problem(name="C270"):
    """'' when the webcam is there and free, else what to do. Only one program can read it at a time."""
    devs = set()
    for f in Path("/sys/class/video4linux").glob("video*/name"):
        try:
            if name.lower() in f.read_text().lower():
                devs.add(f"/dev/{f.parent.name}")
        except OSError:
            pass
    if not devs:
        return "웹캠(C270)이 연결되어 있지 않습니다. USB를 확인하세요."
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if any(os.readlink(f) in devs for f in (d / "fd").iterdir()):
                argv = [a for a in (d / "cmdline").read_bytes().decode(errors="ignore").split("\0") if a]
                script = next((os.path.basename(a) for a in argv if a.endswith(".py")), os.path.basename(argv[0]) if argv else "?")
                return f"다른 프로그램이 웹캠을 쓰고 있습니다: {script}\n그 프로그램을 끈 뒤 다시 시작하세요."
        except OSError:                                            # ended meanwhile, or another user's program
            pass
    return ""


def status(who):
    """What is calibrated now, from the files the programs saved. who: whose gaze (person.key)."""
    s = dict(webcam=None, failed=None, unconfirmed=None, table=None, wall=None, gaze=None)
    for d in sorted(SCANS.glob("*_sweep"), reverse=True):
        good = read_json(d / "webcam_calib" / "webcam_calib.json")
        if s["webcam"] is None and good:
            s["webcam"] = d
            if (d / "webcam_calib" / "where.json").exists() and not good.get("confirmed"):
                s["unconfirmed"] = d
        elif s["webcam"] is None and s["failed"] is None and (any(d.glob("snaps/*look_user*")) or (d / "face" / "failed.txt").exists()):
            s["failed"] = d
        m = read_json(d / "mosaic" / "mosaic.json") or {}
        for k in ("table", "wall"):
            if s[k] is None and (m.get(k) or {}).get("covered", 0) >= GOOD[k]:
                s[k] = d
    for f in sorted(RESULTS.glob("*.json"), reverse=True):
        r = read_json(f)
        if r and (r.get("result") or {}).get("model") and person.fits(r.get("user"), who):             # a calibration, not an accuracy test
            s["gaze"] = (f, r.get("session"), r.get("kind") == "lens")
            break
    return s


class Runner(QtCore.QObject):
    """One child process; its output lines arrive as signals in the window's thread."""
    line = QtCore.pyqtSignal(str)
    ended = QtCore.pyqtSignal(object, int)

    def __init__(self, cmd):
        super().__init__()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        env.pop("VIRTUAL_ENV", None)
        # no console: scan_sweep.py asks nothing in the modes used here. Own session: a Ctrl+C in the terminal of
        # this window must reach the program once (through stop()), not twice
        self.proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                     start_new_session=True)
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for text in self.proc.stdout:
            self.line.emit(text.rstrip("\n"))
        self.ended.emit(self, self.proc.wait())

    def interrupt(self):
        """Same as Ctrl+C in its terminal."""
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)


class CameraPanel(QtWidgets.QWidget):
    """What the robot camera sees, beside the window. cam_view.py reads the camera in its own process."""
    WIDTH = 640
    picture = QtCore.pyqtSignal(object, bytes)

    def __init__(self):
        super().__init__()
        self.proc, self.last, self.started = None, 0.0, 0.0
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
        self.picture.connect(self.show_picture)
        self.timer = QtCore.QTimer(self, interval=500, timeout=self.watch)

    def start(self):
        self.timer.start()
        self.view.setText("영상을 기다리는 중입니다")
        self.run()

    def run(self):
        self.started = time.monotonic()
        try:
            self.proc = subprocess.Popen([sys.executable, str(HERE / "cam_view.py")], stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            self.proc = None
            return
        threading.Thread(target=self.read, args=(self.proc,), daemon=True).start()

    def read(self, proc):
        while True:
            head = proc.stdout.read(4)
            data = proc.stdout.read(struct.unpack(">I", head)[0]) if len(head) == 4 else b""
            if not data:
                break
            try:
                self.picture.emit(proc, data)
            except RuntimeError:                                   # the window is gone
                break
        proc.wait()

    def show_picture(self, proc, data):
        pic = QtGui.QPixmap()
        if proc is self.proc and pic.loadFromData(data, "JPG"):
            self.last = time.monotonic()
            self.view.setPixmap(pic.scaled(self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def watch(self):
        """An old picture must not look like a live one."""
        now = time.monotonic()
        if now - max(self.last, self.started) > 2:
            self.view.setText("로봇 카메라 영상이 없습니다" if camera_on() else "로봇 카메라가 꺼져 있습니다")
        if (self.proc is None or self.proc.poll() is not None) and now - self.started > 5:
            self.run()

    def stop(self):
        self.timer.stop()
        proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            proc.terminate()


class Picture(QtWidgets.QLabel):
    clicked = QtCore.pyqtSignal(float, float)

    def __init__(self, path, height):
        super().__init__()
        full = QtGui.QPixmap(str(path))
        self.k = height / max(1, full.height())
        self.setPixmap(full.scaledToHeight(height, Qt.SmoothTransformation))
        self.setFixedSize(self.pixmap().size())

    def mousePressEvent(self, e):
        self.clicked.emit(e.x() / self.k, e.y() / self.k)


class WebcamDialog(QtWidgets.QDialog):
    """Is the mark on the webcam? The program can not tell (30 cm off gave a normal error), a person can."""

    def __init__(self, parent, session):
        super().__init__(parent)
        self.setWindowTitle("웹캠 위치 확인")
        self.pixel = None
        folder = session / "webcam_calib"
        self.info = read_json(folder / "where.json")
        good = (folder / "webcam_calib.json").exists()
        lay = QtWidgets.QHBoxLayout(self)
        room = QtWidgets.QApplication.primaryScreen().availableGeometry().height() - 120
        pic = Picture(folder / "where.png", min(860, room))
        pic.setCursor(Qt.CrossCursor)
        pic.clicked.connect(self.click)
        lay.addWidget(pic)
        side = QtWidgets.QVBoxLayout()
        lay.addLayout(side)
        head = QtWidgets.QLabel("초록 표시가 웹캠 위에 있나요?" if self.info["found"] else "웹캠을 찾지 못했습니다")
        head.setObjectName("head")
        text = QtWidgets.QLabel(("웹캠 위에 있으면 '맞음'을 누르세요.\n\n다른 곳에 있으면 " if self.info["found"] else "")
                                + "사진에서 웹캠의\n몸통 가운데를 클릭하세요.\n그 자리에서 위치를 다시 잽니다.")
        side.addWidget(head)
        side.addWidget(text)
        if self.info["found"] and not good:
            warn = QtWidgets.QLabel("얼굴 점의 오차가 커서 이 결과는 쓸 수 없습니다.\n웹캠을 클릭해 다시 계산하거나,\n'웹캠 위치'를 다시 하세요.")
            warn.setStyleSheet("color:#b3261e; font-weight:600;")
            side.addWidget(warn)
        side.addStretch(1)
        if self.info["found"] and good:
            yes = QtWidgets.QPushButton("맞음")
            yes.setObjectName("go")
            yes.clicked.connect(self.accept)
            side.addWidget(yes)
        no = QtWidgets.QPushButton("나중에")
        no.setAutoDefault(False)
        no.clicked.connect(self.reject)
        side.addWidget(no)

    def click(self, x, y):
        o, dx, dy = (self.info[k] for k in ("origin", "dx", "dy"))
        self.pixel = (o[0] + dx[0] * x + dy[0] * y, o[1] + dx[1] * x + dy[1] * y)
        self.accept()


HELP = """
<p style="color:#b3261e; font-weight:600;">위험하면 이 창의 '정지'가 아니라 비상정지를 누르세요.</p>
<h3>순서</h3>
<ol>
<li>맨 위에서 <b>시선을 쓸 사람</b>(코드)과 <b>안경</b>을 고릅니다. 시선 보정은 사람과 안경마다 따로 저장됩니다.</li>
<li>필요한 항목은 미리 체크되어 있습니다. <b>시작</b>을 누릅니다.</li>
<li>로봇이 안전하게 움직일 수 있는지 먼저 계산합니다. 이때 로봇은 움직이지 않습니다.</li>
<li>확인 창에 체크하고 <b>로봇 시작</b>을 누르면 로봇이 촬영합니다. 비상정지를 잡고 계세요.</li>
<li>사진의 <b>초록 표시가 웹캠 위에</b> 있는지 확인합니다. 아니면 사진에서 웹캠을 클릭합니다.</li>
<li>시선 보정 창이 열립니다.</li>
</ol>
<h3>웹캠 위치: 사람이 할 일</h3>
<p>웹캠 앞에 서 있다가 소리에 맞춥니다. 로봇이 멈추면 이 창에 두 카메라의 화면이 나옵니다.
얼굴 네모가 <b>둘 다 초록색</b>이 되도록 자리를 맞춥니다. 화면은 거울처럼 보입니다. 30초 안에 안 되면 촬영을 건너뜁니다.<br>
<b>삐삐</b> = 준비 &nbsp;&nbsp; <b>낮은 삐</b> = 자리를 옮기세요<br>
<b>긴 삐</b> = 웹캠을 보고 가만히 &nbsp;&nbsp; <b>삐삐삐</b> = 끝</p>
<h3>시선: 사람이 할 일</h3>
<ol>
<li>비상정지를 들고 웹캠 앞 평소 자리에 섭니다. 새 창에서 <b>스페이스</b>를 누르면 로봇이 카메라를 보여 줍니다.</li>
<li>화면이 아니라 <b>로봇 카메라의 렌즈</b>를 보면서 스페이스를 누르고, <b>소리가 날 때까지</b> 2초쯤 계속 봅니다.</li>
<li>스페이스를 누르면 다음 자리로 갑니다. 모두 <b>네 곳</b>입니다. 움직이는 동안 아무 키나 누르면 멈춥니다.</li>
<li>끝나면 로봇이 홈 위치로 가고 저장됩니다. 실시간 보기에서 "맞나요?"에 답한 곳도 보정에 더해져 점점 잘 맞습니다.</li>
</ol>
<h3>안 될 때</h3>
<p>"먼저 꺼 주세요"가 나오면 그 프로그램을 끕니다. 로봇은 자동(Auto) 모드여야 합니다.</p>
<p>조그 창은 켜 두어도 됩니다. 대신 스캔 중에는 <b>누르지 마세요.</b> 로봇이 움직이면 스캔이 멈춥니다. 스캔을 멈출 때는 이 화면의 <b>정지</b>를 누르세요.</p>
"""


class Window(QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.runs, self.kind, self.keys, self.session = [], None, [], None
        self.reason, self.ok_text, self.stopping, self.check_time = "", False, False, 0.0
        self.setWindowTitle("캘리브레이션")
        self.build()
        self.refresh()
        self.suggest()

    # ------------------------------------------------------------ layout ---
    def build(self):
        root = QtWidgets.QWidget()
        both = QtWidgets.QWidget()
        side = QtWidgets.QHBoxLayout(both)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(0)
        self.cam = CameraPanel()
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
        self.all_btn = QtWidgets.QPushButton("전체 선택")
        self.all_btn.clicked.connect(self.toggle_all)
        row.addWidget(title)
        row.addStretch(1)
        self.help_btn = QtWidgets.QPushButton("사용 방법")
        self.help_btn.clicked.connect(self.show_help)
        self.cam_btn = QtWidgets.QPushButton("로봇 카메라 보기")
        self.cam_btn.clicked.connect(lambda: self.show_cam(self.cam.isHidden()))
        row.addWidget(self.cam_btn)
        row.addWidget(self.help_btn)
        row.addWidget(self.all_btn)
        lay.addLayout(row)

        row = QtWidgets.QHBoxLayout()                              # whose gaze: maps and webcam position are for everybody
        ask = QtWidgets.QLabel("시선을 쓸 사람")
        self.who, self.glasses = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for text, value in (("안경: 고르세요", None), ("안경 안 씀", False), ("안경 씀", True)):
            self.glasses.addItem(text, value)
        self.fill_who()
        self.who.activated.connect(self.pick_who)
        self.glasses.activated.connect(self.pick_who)
        for w in (ask, self.who, self.glasses):
            row.addWidget(w)
        hint = QtWidgets.QLabel("보정은 사람과 안경마다 따로 저장됩니다")
        hint.setObjectName("small")
        row.addWidget(hint)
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
            b = self.box[key] = QtWidgets.QCheckBox(name)
            b.toggled.connect(self.buttons)
            d = QtWidgets.QLabel(text)
            d.setObjectName("small")
            d.setContentsMargins(34, 0, 0, 4)
            st = self.state[key] = QtWidgets.QLabel()
            st.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(b, 3 * n, 0)
            grid.addWidget(d, 3 * n + 1, 0)
            grid.addWidget(st, 3 * n, 1, 2, 1)
        lay.addWidget(card)

        self.banner = QtWidgets.QLabel()
        self.banner.setWordWrap(True)
        self.banner.setMinimumHeight(84)
        self.banner.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.banner)
        self.face = QtWidgets.QLabel()                             # both cameras while the user finds the right place
        self.face.setAlignment(Qt.AlignCenter)
        self.face.hide()
        lay.addWidget(self.face)
        self.face_timer = QtCore.QTimer(self, interval=100, timeout=self.show_face)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setFormat("%v / %m 자세")
        lay.addWidget(self.bar)

        row = QtWidgets.QHBoxLayout()
        self.go_btn = QtWidgets.QPushButton("시작")
        self.go_btn.setObjectName("go")
        self.go_btn.clicked.connect(self.start)
        self.stop_btn = QtWidgets.QPushButton("정지 (Esc)")
        self.stop_btn.setObjectName("stop")
        self.stop_btn.clicked.connect(self.stop)
        for b in (self.go_btn, self.stop_btn):
            b.setMinimumHeight(62)
            row.addWidget(b, 1)
        lay.addLayout(row)
        note = QtWidgets.QLabel("정지 버튼은 비상정지를 대신하지 않습니다.")
        note.setObjectName("small")
        note.setAlignment(Qt.AlignCenter)
        lay.addWidget(note)

        row = QtWidgets.QHBoxLayout()
        self.live_btn = QtWidgets.QPushButton("실시간 보기")
        self.live_btn.clicked.connect(self.live)
        self.where_btn = QtWidgets.QPushButton("웹캠 위치 확인")
        self.where_btn.clicked.connect(self.confirm_webcam)
        self.collect_btn = QtWidgets.QPushButton("학습 자료 모으기")
        self.collect_btn.clicked.connect(self.collect)
        self.back_btn = QtWidgets.QPushButton("시작 자세로 복귀")
        self.back_btn.clicked.connect(self.go_back)
        self.back_btn.hide()
        self.log_btn = QtWidgets.QPushButton("기록 보기")
        self.log_btn.setCheckable(True)
        self.log_btn.toggled.connect(self.show_log)
        for b in (self.live_btn, self.collect_btn, self.where_btn, self.back_btn, self.log_btn):
            b.setObjectName("flat")
            row.addWidget(b)
        row.insertStretch(3, 1)
        lay.addLayout(row)
        self.log = QtWidgets.QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(4000)
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.log.setMinimumHeight(240)
        self.log.hide()
        lay.addWidget(self.log, 1)
        lay.addStretch(0)
        for b in root.findChildren(QtWidgets.QAbstractButton):
            b.setFocusPolicy(Qt.NoFocus)                           # a stray space or Enter must not start anything
        QtWidgets.QShortcut(QtGui.QKeySequence(Qt.Key_Escape), self, activated=self.stop)
        self.bar.hide()
        self.say("보정할 항목을 고르세요.")

    def show_help(self):
        """Not modal: it can stay open beside the window, and STOP stays reachable."""
        if not hasattr(self, "help"):
            self.help = QtWidgets.QDialog(self)
            self.help.setWindowTitle("사용 방법")
            text = QtWidgets.QLabel(HELP)
            text.setWordWrap(True)
            text.setFixedSize(640, text.heightForWidth(640) + 8)       # else Qt cuts off the last lines
            lay = QtWidgets.QVBoxLayout(self.help)
            lay.setContentsMargins(24, 10, 24, 18)
            lay.addWidget(text)
        self.help.show()
        self.help.raise_()

    def show_cam(self, on):
        if on == self.cam.isHidden():
            wide = self.cam.sizeHint().width()
            width = self.width() + (wide if on else -wide)         # before the layout widens the window by itself
            self.cam.setVisible(on)
            self.cam.start() if on else self.cam.stop()
            self.cam_btn.setText("로봇 카메라 닫기" if on else "로봇 카메라 보기")
            for part in (self.centralWidget(), self):              # else the old minimum width still holds
                part.layout().activate()
            QtCore.QTimer.singleShot(0, lambda: self.resize(width, self.minimumSizeHint().height()))

    def show_log(self, on):
        self.log.setVisible(on)
        self.log_btn.setText("기록 닫기" if on else "기록 보기")
        QtCore.QTimer.singleShot(0, lambda: self.resize(self.width(), self.minimumSizeHint().height()))

    def show_face(self):
        f = self.session / "face" / "view.jpg" if self.session else None
        pic = QtGui.QPixmap(str(f)) if f and f.exists() else QtGui.QPixmap()
        if not pic.isNull():
            self.face.setPixmap(pic.scaled(700, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.face.show()

    def end_face(self):
        self.face_timer.stop()
        if not self.face.isHidden():
            self.face.hide()
            QtCore.QTimer.singleShot(0, lambda: self.resize(self.width(), self.minimumSizeHint().height()))

    def say(self, text, kind="info"):
        bg, fg = dict(info=("#e8f0fe", "#174ea6"), good=("#e3f5e8", "#17663a"), bad=("#fde7e9", "#9c1c26"),
                      look=("#ffd43b", "#1d2330"))[kind]
        size = 26 if kind == "look" else 17
        self.banner.setText(text)
        self.banner.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:8px; padding:10px; font-weight:700; font-size:{size}px;")

    # ------------------------------------------------------------- state ---
    def fill_who(self):
        p = person.read()
        self.who.clear()
        self.who.addItems(p["codes"] + ["새 사람 추가"])
        self.who.setCurrentText(p["code"])
        self.glasses.setCurrentIndex(self.glasses.findData(p["glasses"]))

    def pick_who(self):
        old = person.read()
        code, glasses = self.who.currentText(), self.glasses.currentData()
        if self.who.currentIndex() == self.who.count() - 1:       # a new one: the next free number, nobody types a name
            code, glasses = f"P{max(int(c[1:]) for c in old['codes']) + 1:02d}", None
        elif code != old["code"]:                                 # do not keep the glasses of the person before
            glasses = None
        person.write(code, glasses)
        self.fill_who()
        self.refresh()
        self.suggest()

    def who_ready(self):
        """Looking belongs to one person; ask before anything is stored under the wrong one."""
        if person.read()["glasses"] is None:
            self.say(f"맨 위에서 {person.read()['code']}의 안경 여부를 먼저 고르세요.", "bad")
            return False
        return True

    def picked(self):
        return [k for k, *_ in ITEMS if self.box[k].isChecked()]

    def toggle_all(self):
        on = len(self.picked()) < len(ITEMS)
        for b in self.box.values():
            b.setChecked(on)

    def refresh(self):
        s = self.now = status(person.key())

        def put(key, text, good):
            self.state[key].setText(text)
            self.state[key].setStyleSheet(f"color:{'#17663a' if good else '#b3261e'}; font-weight:600; font-size:14px;")
        for k in ("table", "wall"):
            put(k, f"완료  {when(s[k].name)}" if s[k] else "필요함", bool(s[k]))
        if s["webcam"] is None:
            put("webcam", "필요함", False)
        elif s["failed"]:
            put("webcam", f"{when(s['failed'].name)} 실패\n({when(s['webcam'].name)} 값 사용 중)", False)
        elif s["unconfirmed"]:
            put("webcam", "사진 확인 필요", False)
        else:
            put("webcam", f"완료  {when(s['webcam'].name)}", True)
        self.gaze_ok = bool(s["gaze"] and s["webcam"] and s["gaze"][1] == s["webcam"].name)
        if self.gaze_ok and not s["failed"]:
            put("gaze", f"완료  {when(s['gaze'][0].name)}  ({person.words(person.key())})\n" + ("렌즈 보기" if s["gaze"][2] else "예전 방식 (점, 스티커)"), True)
        else:
            put("gaze", ("다시 필요" if s["gaze"] else "필요함") + f"\n({person.words(person.key())})", False)
        self.review = next((d for d in (s["failed"], s["unconfirmed"])
                            if d and (d / "webcam_calib" / "where.json").exists()), None)
        self.buttons()

    def suggest(self):
        """Tick what is missing or out of date, so that a first-time user only has to press start."""
        s = self.now
        need = [k for k in ("table", "wall") if not s[k]]
        if s["webcam"] is None or s["failed"]:
            need.append("webcam")
        if not self.gaze_ok or "webcam" in need:
            need.append("gaze")
        for k, b in self.box.items():
            b.setChecked(k in need)
        if s["unconfirmed"] and "webcam" not in need:
            self.say("먼저 아래 '웹캠 위치 확인'을 누르세요.")
        elif need:
            self.say("필요한 항목을 미리 체크해 두었습니다. '시작'을 누르세요.\n할 일은 그때그때 여기에 나옵니다.")
        else:
            self.say("모두 완료되어 있습니다. '실시간 보기'를 눌러 보세요.\n무언가 옮겼다면 그 항목을 체크하고 '시작'을 누르세요.", "good")

    def busy(self):
        return bool(self.runs)

    def robot_running(self):
        return self.busy() and (self.kind in ("robot", "gaze", "fill") or self.kind == "live" and self.live_robot)

    def buttons(self):
        idle, keys = not self.busy(), self.picked()
        for b in self.box.values():
            b.setEnabled(idle)
        self.all_btn.setEnabled(idle)
        self.who.setEnabled(idle)
        self.glasses.setEnabled(idle)
        self.all_btn.setText("전체 해제" if len(keys) == len(ITEMS) else "전체 선택")
        self.go_btn.setEnabled(idle and bool(keys))
        self.go_btn.setText(f"시작  ·  약 {clock(seconds(keys))}" if keys else "시작")
        self.stop_btn.setEnabled(not idle and not self.stopping)
        for b in (self.live_btn, self.collect_btn, self.where_btn, self.back_btn):
            b.setEnabled(idle)
        self.where_btn.setVisible(getattr(self, "review", None) is not None)

    # --------------------------------------------------------------- run ---
    def launch(self, kind, cmds):
        self.face_failed = False
        self.kind, self.session, self.reason, self.ok_text, self.stopping = kind, None, "", False, False
        self.bar.setMaximum(1)
        self.bar.setValue(0)
        self.bar.setVisible(kind == "robot" and "return" not in self.keys)
        for c in cmds:
            self.log.appendPlainText("\n$ " + " ".join(str(x) for x in c))
            try:
                r = Runner(c)
            except OSError as e:
                self.say(f"실행하지 못했습니다: {e}", "bad")
                continue
            r.line.connect(self.on_line)
            r.ended.connect(self.on_end)
            self.runs.append(r)
        self.buttons()

    def blocked(self, robot):
        names = running_others(robot)
        if names:
            self.say(f"먼저 꺼 주세요: {', '.join(names)}", "bad")
        return bool(names)

    def robot_keys(self):
        return [k for k in self.keys if k != "gaze"]

    def scan_cmd(self, check):
        ws = read_json(HERE / "workspace.json") or {}
        wall = ["--wall-x", f"{ws['wall_x_mm']:g}"] if ws.get("wall_x_mm") else []
        what = ["--go-start", "last"] if self.keys == ["return"] else ["--home", "--parts", ",".join(self.robot_keys())]
        # bash adds the team's messages (to share the robot with the HMI's task executor) and becomes the program itself
        team = f'f={TEAM}; [ ! -f "$f" ] || source "$f"; exec "$@"'
        return ["/usr/bin/bash", "-c", team, "bash", "/usr/bin/python3", self.args.scan_script, *what, *wall] + (["--check"] if check else ["--countdown", "5"])

    def start(self):
        if self.busy() or not self.picked():
            return
        if "gaze" in self.picked() and not self.who_ready():
            return
        self.keys = self.picked()
        self.log.clear()
        if self.robot_keys():
            self.start_check()
        else:
            self.start_gaze()

    def go_back(self):
        if not self.busy():
            self.keys = ["return"]
            self.start_check()

    def start_check(self):
        if self.blocked(True):
            return
        problem = webcam_problem() if "webcam" in self.keys else ""
        if problem:
            self.say(problem, "bad")
            return
        if self.keys != ["return"] and not camera_on():
            self.say("로봇 손목 카메라(RealSense) 프로그램이 꺼져 있습니다.\n카메라를 켠 뒤 다시 시작하세요.", "bad")
            return
        self.say("1단계: 안전 검사 중입니다. 로봇은 움직이지 않습니다.")
        self.launch("check", [self.scan_cmd(True)])

    def start_robot(self):
        """Only reached from a passed check of the same choice."""
        if not self.ask_motion():
            self.say("취소했습니다. 로봇은 움직이지 않았습니다.")
            return
        if self.busy() or self.blocked(True):
            return
        if time.time() - self.check_time > CHECK_VALID_S:
            self.say("검사한 지 10분이 지났습니다. 다시 시작하세요.", "bad")
            return
        self.say("곧 로봇이 움직입니다. 비상정지를 잡으세요.", "look")   # the seconds follow: countdown()
        self.launch("robot", [self.scan_cmd(False)])

    def ask_motion(self, gaze=False):
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("로봇을 움직입니다")
        lay = QtWidgets.QVBoxLayout(d)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)
        back = self.keys == ["return"]
        names = "시작 자세로 복귀" if back else " + ".join(n for k, n, _ in ITEMS if k in (["gaze"] if gaze else self.robot_keys()))
        t = QtWidgets.QLabel("길은 움직이기 직전마다 검사합니다" if gaze else "안전 검사를 통과했습니다")
        t.setObjectName("head")
        lay.addWidget(t)
        lay.addWidget(QtWidgets.QLabel(names + ("" if back else f"  ·  로봇 약 {clock(seconds(["gaze"] if gaze else self.robot_keys()))}")))
        items = ["비상정지를 잡은 사람이 있음", "팔이 지나갈 곳에 사람과 물건이 없음"]
        if gaze:
            items.append(f"지금 볼 사람은 {person.words(person.key())}")
            items += ["볼 사람이 웹캠 앞 평소 자리에 서 있음", "웹캠을 옮기지 않았음 (옮겼으면 '웹캠 위치'부터)"]
        elif "webcam" in self.keys:
            items.append("웹캠 앞에 사람이 서 있음")
        ok = QtWidgets.QPushButton("로봇 시작")
        ok.setObjectName("go")
        ok.setEnabled(False)
        ok.setAutoDefault(False)
        boxes = [QtWidgets.QCheckBox(i) for i in items]
        for b in boxes:
            b.toggled.connect(lambda _: ok.setEnabled(all(x.isChecked() for x in boxes)))
            lay.addWidget(b)
        no = QtWidgets.QPushButton("취소")
        no.setDefault(True)
        ok.clicked.connect(d.accept)
        no.clicked.connect(d.reject)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(no, 1)
        row.addWidget(ok, 1)
        lay.addLayout(row)
        return d.exec_() == QtWidgets.QDialog.Accepted

    def ready_to_look(self):
        """The gaze programs need a webcam position and a table picture."""
        s = self.now
        if s["webcam"] is None or s["table"] is None:
            self.say("먼저 '테이블'과 '웹캠 위치'를 보정하세요.", "bad")
        elif s["unconfirmed"]:
            self.say("먼저 아래 '웹캠 위치 확인'을 누르세요.", "bad")
        elif self.blocked(False):
            pass
        elif webcam_problem():
            self.say(webcam_problem(), "bad")
        else:
            return not s["failed"] or QtWidgets.QMessageBox.question(
                self, "예전 웹캠 위치", f"{when(s['webcam'].name)}의 웹캠 위치를 씁니다.\n그 뒤 웹캠을 옮겼다면 결과가 틀립니다. 계속할까요?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No) == QtWidgets.QMessageBox.Yes
        return False

    def start_gaze(self):
        if self.busy() or not self.ready_to_look() or self.blocked(True):
            return
        if not self.ask_motion(gaze=True):
            self.say("취소했습니다. 로봇은 움직이지 않았습니다.")
            return
        if self.busy() or self.blocked(True):
            return
        self.say("시선 보정 창을 여는 중입니다. 할 일은 그 창에 나옵니다.\n비상정지를 손에 드세요.", "look")
        self.launch("gaze", [[ROOT / ".venv/bin/python", HERE / "gaze_live.py", "--calibrate"]])

    def collect(self):
        """Looks with face pictures, to train the gaze model (gaze_collect.py). The robot does not move."""
        if self.busy() or not self.who_ready() or not self.ready_to_look():
            return
        self.keys = []
        self.say("창을 여는 중입니다. 서는 자리와 할 일은 그 창에 나옵니다. 로봇은 움직이지 않습니다.")
        self.launch("collect", [[ROOT / ".venv/bin/python", HERE / "gaze_collect.py"]])

    def live(self):
        if self.busy() or not self.who_ready() or not self.ready_to_look():
            return
        if not self.gaze_ok:
            self.say(f"{person.words(person.key())}: 이 웹캠 위치에서 한 시선 보정이 없습니다.\n먼저 '시선'을 골라 보정하세요.", "bad")
            return
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, "로봇도 움직일까요?",
                                    "스페이스 키로 '지금 보는 곳'을 확인할 때, 로봇이 카메라로 그곳을 보러 가게 할까요?\n\n"
                                    "움직이게 하려면: 비상정지를 손에 들고, 로봇 주변을 비우세요.\n"
                                    "전선, 새로 놓은 물체, 사람은 로봇이 모릅니다. 웹캠을 옮겼다면 먼저 '웹캠 위치'를 다시 보정하세요.", parent=self)
        still = box.addButton("움직이지 않음 (스캔 사진으로 확인)", QtWidgets.QMessageBox.AcceptRole)
        moves = box.addButton("로봇 움직임", QtWidgets.QMessageBox.DestructiveRole)
        cancel = box.addButton("취소", QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(still)
        box.setEscapeButton(cancel)
        box.exec_()
        if box.clickedButton() is cancel or box.clickedButton() is None:
            return
        self.live_robot = box.clickedButton() is moves
        if self.live_robot and self.blocked(True):
            return
        self.keys = []
        self.log.clear()
        self.say("창을 여는 중입니다. 할 일은 그 창의 맨 위에 나옵니다.\n끝내려면 '정지'를 누르세요.")
        self.launch("live", [[ROOT / ".venv-map/bin/python", HERE / "live_table.py", "--share", "--no-window", "--hz", "3"],
                             [ROOT / ".venv/bin/python", HERE / "gaze_live.py"] + (["--bias", "last"] if self.gaze_ok else [])
                             + (["--robot"] if self.live_robot else [])])

    def stop(self):
        """One signal only: a second one could cut off scan_sweep.py while it is sending the robot's stop command."""
        if not self.busy() or self.stopping:
            return
        self.stopping = True
        for r in self.runs:
            r.interrupt()
        self.say("정지 신호를 보냈습니다. 로봇이 바로 멈추지 않으면 비상정지를 누르세요!" if self.robot_running() else "끝내는 중입니다.",
                 "bad" if self.robot_running() else "info")
        self.buttons()

    def on_line(self, text):
        self.log.appendPlainText(text)
        t = text.strip()
        if t.startswith("face check: ") and self.kind == "robot":
            word = t[12:]
            if word == "ok" or word.startswith("FAILED"):
                self.end_face()
            elif not self.stopping:
                self.face_timer.start()
                self.say("로봇은 멈춰 있습니다. " + FACE.get(word, word) + "\n양쪽 네모가 초록색이 되면 웹캠을 보세요", "look")
            if word.startswith("FAILED"):
                self.face_failed = True
                self.say("얼굴이 두 카메라에 함께 들어오지 않았습니다.\n로봇이 돌아가는 중입니다.", "bad")
            return
        m = re.match(r"\[(\d+)/(\d+)\]", t)
        if m and t.endswith(" skipped"):                           # look user without a face: keep that message
            return
        if m and self.kind == "robot":
            self.bar.setMaximum(int(m[2]))
            self.bar.setValue(int(m[1]))
            if not self.stopping:
                left = int(m[2]) - int(m[1]) - 1                   # the last row is only the way back
                if "webcam" not in self.keys:
                    self.say("로봇이 촬영 중입니다. 팔 가까이 가지 마세요.")
                elif left > 1:
                    self.say(f"로봇이 촬영 중입니다. {left}자세 뒤에 웹캠을 볼 차례입니다.\n아직은 편하게 계세요. 차례가 되면 '삐삐' 소리가 납니다.")
                elif left == 1:
                    self.say("다음이 웹캠 차례입니다. 웹캠 앞에 서세요.", "look")
                else:
                    self.say("웹캠 촬영이 끝났습니다. 로봇이 돌아가는 중입니다.")
        elif t.startswith("session ") and self.kind in ("check", "robot"):
            self.session = Path(t[8:].strip())
        elif t.startswith("STOP:"):
            self.reason = t[5:].strip()
            if self.kind == "robot" and not self.stopping:
                self.say("멈췄습니다: " + self.explain(self.reason), "bad")
        elif "PRESS THE EMERGENCY STOP" in t:
            self.say("정지 명령이 실패했습니다. 비상정지를 누르세요!", "bad")
        elif self.stopping:
            return
        elif re.match(r"moving (HOME )?in \d+ s", t) and self.kind == "robot":
            self.countdown(int(re.search(r"\d+", t)[0]), "HOME" in t)
        elif t == "at the home pose" and self.kind == "robot":
            self.say("시작 자세에 도착했습니다. 촬영할 길을 확인하는 중입니다.\n로봇이 곧 다시 움직입니다.", "look")
        elif "returning to the start pose" in t:
            self.say("로봇이 곧 시작 자세로 스스로 돌아갑니다. 막으려면 정지를 누르세요.", "look")
        elif "LOOK AT THE WEBCAM" in t:
            self.say("곧 웹캠 촬영입니다. 웹캠 앞에 서세요.\n'긴 삐' 소리가 나면 웹캠을 보고 가만히", "look")
        elif "LOOK at the webcam now" in t:
            self.say("웹캠을 보고 가만히 있으세요", "look")
        elif t.startswith("done. back at start") or t.startswith("back at the start pose"):
            self.ok_text = True
            self.say("촬영이 끝났습니다. 움직여도 됩니다. 계산 중입니다.")
        elif t.startswith("check only: the robot did not move"):
            self.ok_text = True
        elif t.startswith("webcam /dev/") and self.kind == "gaze":
            self.say("새 창의 안내대로 로봇 카메라의 렌즈를 보세요.\n로봇이 움직입니다. 비상정지를 손에 드세요.")
        elif "the measured bias is now used" in t:
            self.ok_text = True
            self.say("시선 보정을 저장했습니다.", "good")

    def countdown(self, left, home):
        """scan_sweep.py prints one line per second; after the last one it moves without another line."""
        back = bool(self.reason) or self.keys == ["return"]        # after a STOP it goes back to the start pose by itself
        what = "시작 자세로 돌아갑니다" if back else "시작 자세로 움직입니다" if home else "움직여 촬영을 시작합니다"
        self.say(f"{left}초 뒤 로봇이 {what}\n비상정지를 잡으세요. 막으려면 정지를 누르세요.", "look")
        if left == 1:
            shown = self.banner.text()

            def moving():
                if self.robot_running() and not self.stopping and self.banner.text() == shown:
                    self.say("로봇이 움직입니다! 팔 가까이 가지 마세요.", "look")
            QtCore.QTimer.singleShot(1000, moving)

    @staticmethod
    def explain(reason):
        return next((h for k, h in HINTS if k in reason), reason) or "이유를 알 수 없습니다. '기록 보기'를 누르세요."

    def on_end(self, runner, code):
        if runner in self.runs:
            self.runs.remove(runner)
        if self.busy():                                            # live view: one window closed, close the other too
            self.stop()
            return
        kind, stopped, self.stopping = self.kind, self.stopping, False
        good = self.ok_text and not self.reason
        self.end_face()
        self.bar.hide()
        self.refresh()
        after = None
        if kind == "check":
            if good and not stopped:
                self.check_time = time.time()
                after = self.start_robot
            elif stopped:
                self.say("중단했습니다. 로봇은 움직이지 않았습니다.")
            else:
                self.say("안전 검사 실패: " + self.explain(self.reason), "bad")
        elif kind == "robot":
            self.back_btn.setVisible(not self.ok_text)
            if stopped and not self.ok_text:
                self.say("정지했습니다. 팔은 멈춘 자리에 있습니다.\n아래 '시작 자세로 복귀'를 누르거나 펜던트로 옮기세요.", "bad")
            elif not good:
                self.say("끝까지 하지 못했습니다: " + self.explain(self.reason), "bad")
            elif self.keys == ["return"]:
                self.say("시작 자세로 돌아왔습니다.", "good")
            elif stopped:
                self.say("촬영은 끝났지만 계산을 중단했습니다. 다시 하세요.", "bad")
            else:
                after = self.after_scan
        elif kind == "cables":
            if stopped or code != 0:
                self.say("전선 위치를 갱신하지 못했습니다. 예전 것을 계속 씁니다.\n테이블 사진은 저장되었습니다. '기록 보기'를 확인하세요.", "bad")
            else:
                after = self.after_cables
        elif kind == "webcam":
            after = self.after_webcam
        elif kind == "gaze":
            if self.ok_text:
                self.gaze_result()
                self.clear_ticks()
            elif stopped or code == 0:
                self.say("시선 보정을 저장하지 않고 끝냈습니다.")
            else:
                self.say("시선 보정이 오류로 끝났습니다. '기록 보기'를 누르세요.", "bad")
        elif not stopped and code != 0:
            self.say("프로그램이 오류로 끝났습니다. '기록 보기'를 누르세요.", "bad")
        else:
            self.say("보정할 항목을 고르세요.")
        if after:
            QtCore.QTimer.singleShot(0, after)

    def gaze_result(self):
        """The result in plain words."""
        d = read_json(self.now["gaze"][0])
        text = f"시선 보정을 마쳤습니다. 네 곳이 서로 평균 {d['result']['deg_mean']:.1f}도 안에서 맞습니다."
        self.say(text + ("\n'실시간 보기'로 확인하세요." if d.get("shift") else
                         "\n처음 하는 사람입니다. '실시간 보기'에서 6곳을 확인하면 더 정확해집니다."), "good")

    def clear_ticks(self):
        for b in self.box.values():
            b.setChecked(False)

    # -------------------------------------------------------- after a scan ---
    def after_scan(self):
        """Look at what the scan really gave; go on only when it is good."""
        m = read_json(self.session / "mosaic" / "mosaic.json") or {}
        for k, name, _ in ITEMS[:2]:
            seen = (m.get(k) or {}).get("covered", 0)
            if k in self.keys and seen < GOOD[k]:
                self.say(f"{name} 사진이 부족합니다 (보인 부분 {seen:.0%}, 기준 {GOOD[k]:.0%}).\n이전 사진을 계속 씁니다. 다시 해 보세요.", "bad")
                return
        if "table" in self.keys and QtWidgets.QMessageBox.question(
                self, "테이블이 비어 있었나요?", "방금 촬영할 때 테이블에 전선만 있고 물건은 없었나요?\n\n"
                "예: 전선 위치를 새로 기억해, 전선을 물체로 잘못 보지 않게 합니다.\n"
                "아니요: 전선 위치는 예전 것을 그대로 씁니다. (물건이 있었는데 '예'를 누르면 그 물건을 못 찾게 됩니다)",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No) == QtWidgets.QMessageBox.Yes:
            self.scanned = self.session, self.face_failed
            self.say("전선 위치를 기억하는 중입니다. 로봇은 움직이지 않습니다.")
            self.launch("cables", [[ROOT / ".venv-map/bin/python", HERE / "live_table.py", "--clutter", self.session]])
            return
        self.scan_done()

    def after_cables(self):
        self.session, self.face_failed = self.scanned     # launch() forgot them
        self.scan_done()

    def scan_done(self):
        if "webcam" in self.keys:
            self.after_webcam()
        else:
            self.next_step()

    def after_webcam(self):
        if self.face_failed:
            self.say("웹캠 위치를 구하지 못했습니다. 얼굴이 두 카메라에 함께 들어오지\n않았습니다. 선 자리를 바꾸고 '웹캠 위치'만 다시 하세요.", "bad")
        elif (self.session / "webcam_calib" / "where.json").exists():
            self.check_webcam(self.session)
        else:
            self.say("웹캠 위치를 구하지 못했습니다. 얼굴이 웹캠과 로봇 카메라에\n모두 보여야 합니다. '웹캠 위치'를 다시 하세요.", "bad")

    def next_step(self):
        self.refresh()
        if "gaze" in self.keys:
            self.start_gaze()
        else:
            self.say("선택한 보정을 마쳤습니다." + ("" if self.gaze_ok else "\n다음은 '시선'입니다."), "good")
            self.clear_ticks()

    def confirm_webcam(self):
        if self.review and not self.busy():
            self.keys = ["webcam"]
            self.check_webcam(self.review)

    def check_webcam(self, session):
        d = WebcamDialog(self, session)
        if d.exec_() != QtWidgets.QDialog.Accepted:
            self.say("웹캠 위치를 아직 확인하지 않았습니다.\n아래 '웹캠 위치 확인'을 누르세요.", "bad")
            self.refresh()
        elif d.pixel:
            self.say("클릭한 곳에서 웹캠 위치를 다시 계산합니다.")
            self.launch("webcam", [[ROOT / ".venv/bin/python", HERE / "webcam_calib.py", session,
                                    "--webcam-pixel", f"{d.pixel[0]:.0f},{d.pixel[1]:.0f}"]])
            self.session = session
        else:
            f = session / "webcam_calib" / "webcam_calib.json"
            f.write_text(json.dumps(dict(read_json(f), confirmed=True), indent=1))
            self.next_step()

    def closeEvent(self, e):
        if self.robot_running():
            self.say("로봇이 움직이는 동안에는 닫을 수 없습니다. 먼저 정지를 누르세요.", "bad")
            e.ignore()
            return
        self.cam.stop()
        for r in self.runs:
            r.interrupt()
        e.accept()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan-script", default=str(HERE / "scan_sweep.py"), help="for tests without a robot")
    args = ap.parse_args()
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyleSheet(STYLE)
    w = Window(args)
    # also gives the child programs a normal Ctrl+C handler when this window was started in the background
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):       # Ctrl+C, or its terminal was closed
        signal.signal(s, lambda *_: w.stop() if w.busy() else app.quit())
    room = app.primaryScreen().availableGeometry()
    w.resize(min(760, room.width()), 10)
    w.show()
    if room.width() >= 760 + CameraPanel.WIDTH + 40:
        w.show_cam(True)
    code = app.exec_()
    w.cam.stop()                                                   # Ctrl+C does not go through closeEvent
    return code


if __name__ == "__main__":
    sys.exit(main())
