"""gaze_robot 화면. 음성 프로그램 창의 오른쪽에 탭으로 들어간다.

받은 보정 창(robot_scan/calib_ui.py)을 그대로 탭 안에 넣고, 거기서 여는 OpenCV 창(gaze_live.py 등)은
in_window.py 로 켜서 같은 자리에 보여 준다. 받은 파일은 고치지 않는다.
실제 로봇이 움직이는 프로그램이라, 사람이 "시작"을 누르고 확인 창에서 한 번 더 답해야만 움직인다.
"""
import argparse
import importlib
import importlib.util
import json
import logging
import os
import runpy
import shlex
import struct
import sys
import tempfile
import time
from pathlib import Path

from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtNetwork import QLocalServer
from PyQt5.QtWidgets import (
    QApplication, QBoxLayout, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
    QStackedWidget, QVBoxLayout, QWidget)

log = logging.getLogger("voice.gaze")       # 음성 화면의 로그 칸과 로그 파일에 함께 남는다
KEYS = {Qt.Key_Left: 65361, Qt.Key_Up: 65362, Qt.Key_Right: 65363, Qt.Key_Down: 65364,
        Qt.Key_Space: 32, Qt.Key_Return: 13, Qt.Key_Enter: 13, Qt.Key_Escape: 27}
MODIFIERS = {Qt.Key_Shift, Qt.Key_Control, Qt.Key_Alt, Qt.Key_AltGr, Qt.Key_Meta, Qt.Key_Hangul, Qt.Key_CapsLock}
CLOSE_SECONDS = 25                          # 끝낼 때 로봇 정지와 정리를 기다리는 시간
IN_WINDOW = ("gaze_live.py", "gaze_collect.py")     # OpenCV 창을 여는 프로그램
MOUNT = "scans/20261224_210933_sweep/map/T_tcp_camera_refined.npy"      # scan_sweep.py 가 찾는 이름


def _source_dir():
    """gaze_robot 원본 폴더. 빌드해서 설치된 곳에서 실행해도 ~/ws/src 안의 원본을 찾는다."""
    here = Path(__file__).resolve().parent
    for parent in here.parents:
        folder = parent / "src" / "VoiceProcessing" / "gaze_robot"
        if (folder / "robot_scan/calib_ui.py").exists():
            return folder
    return here


SOURCE = _source_dir()


def read_config():
    return runpy.run_path(str(SOURCE / "gaze_config.py"))       # 고친 값이 바로 적용되게 매번 새로 읽기


def short(path):
    """화면에 보여 줄 짧은 경로: VoiceProcessing 폴더나 홈 폴더 기준"""
    voice = SOURCE.parent
    for folder, name in ((voice, voice.name), (Path.home(), "~")):
        if path.is_relative_to(folder):
            return str(Path(name) / path.relative_to(folder))
    return str(path)


def missing_things():
    """실행하려면 더 준비해야 하는 것들. 모두 있으면 빈 목록"""
    c = read_config()
    webcams = [p.read_text().strip() for p in Path("/sys/class/video4linux").glob("video*/name")]
    python = c["GAZE_PYTHON"]
    face, shape = c["EYETRACK"] / "face_landmarker.task", c["EYETRACK"] / "models/face_geometry/canonical_face_model.obj"
    checks = [
        ((SOURCE / "robot_scan/calib_ui.py").exists(), f"gaze_robot 코드: {short(SOURCE / 'robot_scan')}"),
        (face.exists(), f"얼굴 찾기 모델: {short(face)}"),
        (shape.exists(), f"얼굴 모양 파일: {short(shape)}"),
        (python.exists(), f"시선 모델을 돌리는 파이썬: {short(python)}"),
        (c["SAM2_MODEL"].exists(), f"SAM 2 모델 파일: {short(c['SAM2_MODEL'])}"),
        (any(c["GAZE_MODELS"].glob("models--UniGaze--UniGaze-models/snapshots/*/unigaze_b16_joint.safetensors")),
         f"시선 모델 가중치 unigaze_b16_joint.safetensors: {short(c['GAZE_MODELS'])}"),
    ]
    if python.exists():
        checks += [(any((python.parent.parent / "lib").glob(f"python3*/site-packages/{name}")),
                    f"파이썬 패키지 {name}: {short(python.parent.parent)}") for name in ("unigaze", "mediapipe", "ultralytics")]
    checks += [(importlib.util.find_spec(name), f"파이썬 패키지 {name}") for name in ("scipy", "open3d")]
    checks += [(c["ROBOT_SETUP"], "로봇 메시지 dsr_msgs2 (두산 로봇 패키지를 빌드한 워크스페이스)"),
               (any(c["WEBCAM"] in name for name in webcams), f"웹캠 {c['WEBCAM']} (USB 연결)")]
    return [text for good, text in checks if not good]


def connect_files():
    """받은 프로그램이 자기 폴더 안에서 찾는 것들을 이미 있는 파일로 이어 주기. 있는 것은 건드리지 않는다."""
    c = read_config()
    links = {".venv": c["GAZE_PYTHON"].parent.parent, ".venv-map/bin/python": SOURCE / "map_python.sh",
             "face_landmarker.task": c["EYETRACK"] / "face_landmarker.task", "models": c["EYETRACK"] / "models",
             MOUNT: SOURCE / "robot_scan/T_tcp_camera_refined.npy"}
    for name, target in links.items():
        link = SOURCE / name
        if link.is_symlink() and not link.exists():     # 폴더를 옮겨서 끊긴 링크
            link.unlink()
        if not link.exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(os.path.relpath(target, link.parent))   # 폴더째 옮겨도 이어지게 상대 경로로
    (SOURCE / "results").mkdir(exist_ok=True)


def make_calibration(panel):
    """받은 보정 창을 탭에 맞춘 것. 로봇을 움직이는 순서와 확인 창은 원래 것을 그대로 쓴다."""
    folder = str(SOURCE / "robot_scan")
    sys.path.insert(0, folder)
    try:
        ui = importlib.import_module("calib_ui")
    finally:
        while folder in sys.path:                       # 다른 모듈이 이 폴더의 파일을 잘못 읽지 않게
            sys.path.remove(folder)
    ui.TEAM = shlex.quote(str(SOURCE / "ros_env.sh"))    # 로봇 메시지도 함께 읽는다

    class Calibration(ui.Window):
        closing = False

        def ask_motion(self, gaze=False):
            return not self.closing and super().ask_motion(gaze)

        def launch(self, kind, cmds):
            if self.closing:
                return
            log.info("gaze_robot 실행: %s", kind)
            super().launch(kind, [panel.wrap([str(x) for x in c]) for c in cmds])

        def buttons(self):
            super().buttons()
            panel.show_buttons()

        def on_line(self, text):
            if text.strip():
                log.info("%s", text.strip())
            super().on_line(text)

    window = Calibration(argparse.Namespace(scan_script=str(SOURCE / "in_app_scan_sweep.py")))
    window.setWindowFlags(Qt.Widget)
    window.setAttribute(Qt.WA_StyledBackground)
    window.setStyleSheet(ui.STYLE)
    window.centralWidget().layout().setDirection(QBoxLayout.TopToBottom)    # 로봇 카메라는 옆이 아니라 아래에
    return window


class GazeView(QLabel):
    """받은 그림을 비율대로 보여 주고, 클릭한 곳을 원래 그림의 위치로 바꿔 알려 준다."""

    def __init__(self, on_click=None):
        super().__init__(alignment=Qt.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.picture, self.on_click = QPixmap(), on_click

    def show_picture(self, image):
        self.picture = QPixmap.fromImage(image)
        self.fit()

    def fit(self):
        if not self.picture.isNull():
            self.setPixmap(self.picture.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def mousePressEvent(self, event):
        if self.picture.isNull() or event.button() != Qt.LeftButton or not self.on_click:
            return
        shown = self.picture.size().scaled(self.size(), Qt.KeepAspectRatio)
        x = (event.x() - (self.width() - shown.width()) / 2) / shown.width()
        y = (event.y() - (self.height() - shown.height()) / 2) / shown.height()
        if 0 <= x < 1 and 0 <= y < 1:
            self.on_click(int(x * self.picture.width()), int(y * self.picture.height()))


class GazePanel(QWidget):
    def __init__(self):
        super().__init__()
        self.calib = self.server = self.link = self.folder = self.side = None
        self.data = b""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages)

        # 1. 준비물이 빠졌을 때
        self.need_page = QFrame(objectName="card")
        inside = QVBoxLayout(self.need_page)
        inside.setContentsMargins(24, 20, 24, 20)
        self.need = QLabel(wordWrap=True, alignment=Qt.AlignCenter)
        self.check_button = QPushButton("다시 확인", clicked=self.check)
        self.check_button.setFocusPolicy(Qt.NoFocus)
        inside.addWidget(QLabel("바라본 물건 고르기  ·  gaze_robot", objectName="caption"))
        inside.addWidget(self.need, 1)
        inside.addWidget(self.check_button, 0, Qt.AlignRight)
        self.pages.addWidget(self.need_page)

        # 2. 보정 창
        self.calib_page = QScrollArea(widgetResizable=True, frameShape=QFrame.NoFrame)
        self.pages.addWidget(self.calib_page)

        # 3. 시선 화면
        self.live_page = QFrame(objectName="card")
        inside = QVBoxLayout(self.live_page)
        inside.setContentsMargins(14, 12, 14, 12)
        row = QHBoxLayout()
        row.addWidget(QLabel("시선 화면  ·  키와 클릭이 모두 여기로 갑니다", objectName="caption"))
        row.addStretch()
        self.end_button = QPushButton("끝내기", clicked=self.finish)
        self.end_button.setFocusPolicy(Qt.NoFocus)
        row.addWidget(self.end_button)
        self.view = GazeView(lambda x, y: self.send(click=[x, y]))
        inside.addLayout(row)
        inside.addWidget(self.view, 1)
        self.pages.addWidget(self.live_page)

        # 어느 탭을 보고 있어도 누를 수 있게 main 이 탭 줄 끝에 붙인다.
        self.stop_button = QPushButton("로봇 정지", objectName="stop", clicked=self.stop_robot)
        self.stop_button.setFocusPolicy(Qt.NoFocus)
        self.stop_button.hide()
        self.check()

    def running(self):
        return self.calib is not None and self.calib.busy()

    def check(self):
        """준비물 확인. 로봇이나 카메라에는 연결하지 않는다."""
        if self.running():
            return
        missing = missing_things()
        if missing:
            self.need.setText("아직 시작할 수 없습니다. 다음을 준비해 주세요.\n\n"
                              + "\n".join(f"·  {text}" for text in missing)
                              + "\n\n모델과 파이썬 패키지는 VoiceProcessing 폴더에서\n./install.sh --vision 을 실행하면 준비됩니다."
                              "\n그다음 “다시 확인”을 누르세요.")
            self.pages.setCurrentWidget(self.need_page)
            return
        if self.calib is None:
            connect_files()
            self.calib = make_calibration(self)
            self.calib_page.setWidget(self.calib)
        self.pages.setCurrentWidget(self.calib_page)

    def show_buttons(self):
        self.stop_button.setVisible(self.running())
        if not self.running():
            self.close_view()

    def wrap(self, command):
        """켤 명령을 이 창에 맞게 바꾸기: OpenCV 창을 여는 것은 in_window.py 로, 나머지는 이 창이 꺼지면 함께 꺼지게"""
        name = next((Path(x).name for x in command if x.endswith(".py")), "")
        if name in IN_WINDOW:
            return [command[0], str(SOURCE / "in_window.py"), self.open_view(), *command[1:]]
        if name == "live_table.py":
            return ["/usr/bin/setpriv", "--pdeathsig", "INT", *command]
        return command

    def open_view(self):
        self.close_view()
        self.folder = tempfile.TemporaryDirectory(prefix="gaze_robot_")
        self.server = QLocalServer(self, newConnection=self.connected)
        if not self.server.listen(f"{self.folder.name}/screen"):
            log.error("화면 연결을 열지 못함: %s", self.server.errorString())
        self.data = b""
        QApplication.instance().installEventFilter(self)
        return f"{self.folder.name}/screen"

    def close_view(self):
        if self.server is None:
            return
        QApplication.instance().removeEventFilter(self)
        self.server.close()
        self.server.deleteLater()
        self.folder.cleanup()
        self.server = self.link = self.folder = None
        self.view.picture = QPixmap()
        if self.side:
            self.side.close()
            self.side = None
        self.pages.setCurrentWidget(self.calib_page)

    def connected(self):
        self.link = self.server.nextPendingConnection()
        self.link.readyRead.connect(self.read_picture)
        self.link.disconnected.connect(lambda: self.pages.setCurrentWidget(self.calib_page))

    def read_picture(self):
        """[길이 4바이트][옆 창인지 1바이트][JPEG] 가 이어서 온다. 밀렸으면 마지막 그림만 보여 준다."""
        self.data += bytes(self.link.readAll())
        latest = {}
        while len(self.data) >= 5:
            size, side = struct.unpack("!I?", self.data[:5])
            if len(self.data) < 5 + size:
                break
            latest[side], self.data = self.data[5:5 + size], self.data[5 + size:]
        if False in latest:
            self.view.show_picture(QImage.fromData(latest[False], "JPG"))
            self.pages.setCurrentWidget(self.live_page)
        if True in latest:
            self.show_side(QImage.fromData(latest[True], "JPG"))

    def show_side(self, image):
        """정확도 검사의 순서와 결과처럼 본 화면과 함께 봐야 하는 그림은 작은 창으로"""
        if self.side is None:
            self.side = QDialog(self, windowTitle="gaze_robot 안내")
            self.side.setAttribute(Qt.WA_ShowWithoutActivating)
            self.side.view = GazeView()
            QVBoxLayout(self.side).addWidget(self.side.view)
            self.side.resize(800, 600)
        self.side.view.show_picture(image)
        self.side.show()

    def send(self, **event):
        if self.link:
            self.link.write((json.dumps(event) + "\n").encode())
            self.link.flush()

    def stop_robot(self):
        """시선 화면이 켜져 있으면 로봇만 멈추고 화면은 남긴다. 촬영 중이면 촬영을 멈춘다."""
        log.info("로봇 정지 누름")
        if self.link and self.link.state() == self.link.ConnectedState:
            self.send(stop=True)
        else:
            self.finish()

    def finish(self):
        """Ctrl+C 와 같다. 움직이는 중이면 로봇에 정지 명령을 보내고 끝난다."""
        if self.running():
            self.calib.stop()

    def eventFilter(self, target, event):
        """시선 화면이 켜져 있으면 창 어디를 누르고 있었든 키를 그쪽으로 보낸다. 정지할 때 놓치지 않게 하기 위해서다."""
        if (event.type() not in (QEvent.KeyPress, QEvent.ShortcutOverride) or self.link is None
                or self.pages.currentWidget() is not self.live_page
                or not isinstance(target, QWidget) or target.window() is not self.window()):
            return False
        key, seen = event.key(), self.isVisible()
        if not seen and key in KEYS and key not in (Qt.Key_Escape, Qt.Key_Return, Qt.Key_Enter):
            return False                    # 사진 탭을 보는 중이면 화살표와 Space 는 사진 넘기기에 쓴다
        event.accept()
        if event.type() == QEvent.ShortcutOverride or key in MODIFIERS:
            return True
        if not seen:                        # 화면을 안 보고 누른 키로 고르거나 움직이지 않게 정지로만
            self.send(stop=True)
        elif key in KEYS:
            if not (event.isAutoRepeat() and KEYS[key] in (13, 27, 32)):
                self.send(key=KEYS[key])
        elif Qt.Key_0 <= key <= Qt.Key_9 or Qt.Key_A <= key <= Qt.Key_Z:
            self.send(key=ord(chr(key).lower()))
        else:
            self.send(stop=True)
        return True

    def close_process(self):
        """프로그램을 끌 때. 로봇 정지와 정리가 끝날 때까지 기다린다."""
        if self.calib is None:
            return
        self.calib.closing = True
        self.calib.cam.stop()
        self.finish()
        end = time.monotonic() + CLOSE_SECONDS
        while self.running() and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.02)
        if self.running():
            log.error("gaze_robot이 끝나지 않음. 로봇이 움직이면 비상정지 버튼을 누르세요")
        self.close_view()
