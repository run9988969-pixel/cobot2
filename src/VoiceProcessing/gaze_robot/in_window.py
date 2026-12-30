"""gaze_live.py 처럼 OpenCV 창을 여는 프로그램을 음성 프로그램 오른쪽 화면 안에서 실행 (gaze_panel.py 가 켠다)

실행:  python3 in_window.py <소켓> <프로그램.py> [옵션...]
OpenCV 창 함수만 바꿔서 그림은 소켓으로 보내고 키와 클릭은 소켓에서 받는다. 원래 파일은 고치지 않는다.
"로봇 정지"는 화면이 무엇을 하고 있든 로봇 프로그램(robot_look.py)에 바로 전한다.
화면 쪽과 연결이 끊기면 Ctrl+C 를 누른 것과 같게 처리해, 로봇이 멈춘 뒤 끝나게 한다.
"""
import json
import os
import queue
import runpy
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

FRAME_GAP = 1 / 30      # 그림을 보내는 가장 짧은 간격 (초)
SEND_TIMEOUT = 3        # 화면 쪽이 이보다 오래 그림을 받지 않으면 끊긴 것으로 봄 (초)
OLD_KEY = 0.5           # 바쁜 동안 눌린 지 이보다 오래된 키는 버림. 나중에 저절로 로봇이 움직이지 않게 (초)
STOP_GAP, STOP_WAIT = 0.5, 3.0      # 정지 신호를 다시 보낼 수 있는 간격, 정지 답을 기다리는 시간 (초)
ARROWS = {65361, 65362, 65363, 65364}
SIDE_WINDOWS = ("accuracy result", "look order")    # 본 화면과 나란히 봐야 하는 창


class Output:
    """화면 쪽이 먼저 꺼져도 print 때문에 정지 과정이 끊기지 않게 하기"""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        try:
            self.stream.write(text)
            self.stream.flush()
        except (OSError, ValueError):
            pass
        return len(text)

    def flush(self):
        pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


class Remote:
    def __init__(self, address):
        self.socket = socket.socket(socket.AF_UNIX)
        self.socket.connect(address)
        self.events = queue.Queue()
        self.robot = None                       # gaze_confirm.RobotLook
        self.mouse, self.shown = {}, None       # 창마다 클릭을 받을 함수, 지금 보이는 창
        self.pictures, self.sent = {}, 0.0
        threading.Thread(target=self.read, daemon=True).start()

    def stop_robot(self):
        if self.robot:
            self.robot.stop()

    def read(self):
        try:
            for line in self.socket.makefile("r"):
                event = json.loads(line)
                moving = self.robot is not None and self.robot.state == "moving"
                if "stop" in event or moving and event.get("key", 65361) not in ARROWS:
                    self.stop_robot()           # 화면이 그림을 그리느라 바빠도 기다리지 않는다
                    self.clear()
                else:
                    self.events.put((time.time(), event))
        except (OSError, ValueError):
            pass
        os.kill(os.getpid(), signal.SIGINT)

    def clear(self):
        """정지하기 전에 눌린 키로 다시 움직이지 않게 비우기"""
        try:
            while True:
                self.events.get_nowait()
        except queue.Empty:
            pass

    def set_mouse(self, name, callback, param=None):
        self.mouse[name] = lambda x, y: callback(cv2.EVENT_LBUTTONDOWN, x, y, 0, param)

    def show(self, name, image):
        side = name in SIDE_WINDOWS
        self.pictures[side] = image
        if not side:
            self.shown = name

    def close(self, name):
        self.mouse.pop(name, None)

    def send(self):
        if not self.pictures or time.time() - self.sent < FRAME_GAP:
            return
        pictures, self.pictures, self.sent = self.pictures, {}, time.time()
        try:
            # 보낼 때만 시간 제한을 둔다 (settimeout 은 받는 쪽에도 걸림)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", SEND_TIMEOUT, 0))
            for side, picture in pictures.items():
                data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                self.socket.sendall(struct.pack("!I?", len(data), side) + data)
        except OSError:
            raise KeyboardInterrupt from None

    def key(self, delay=0):
        """그림을 보내고 눌린 키를 돌려주기. 없으면 -1"""
        self.send()
        try:
            when, event = self.events.get(timeout=max(delay, 1) / 1000)
        except queue.Empty:
            return -1
        if time.time() - when > OLD_KEY:
            return -1
        if "click" in event:
            if self.shown in self.mouse:
                self.mouse[self.shown](*event["click"])
            return -1
        return event["key"]


def first_signal_only(*_):
    """정지하는 도중에 신호가 또 와도 정지 과정이 끊기지 않게, 처음 한 번만 받기"""
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, signal.SIG_IGN)
    raise KeyboardInterrupt


def start_robot(_, **options):
    """받은 코드는 로봇 메시지를 정해진 폴더(~/cobot2_ws)에서만 찾는다. 대신 gaze_config.py 가 찾은 곳을 쓴다."""
    here = Path(__file__).resolve().parent
    look = Path(sys.modules["gaze_confirm"].__file__).with_name("robot_look.py")
    command = f"source {shlex.quote(str(here / 'ros_env.sh'))} && exec /usr/bin/python3 {shlex.quote(str(look))}"
    return subprocess.Popen(["bash", "-c", command], **options)


def main():
    global cv2
    address, script, *options = sys.argv[1:]
    here, folder = Path(__file__).resolve().parent, Path(script).resolve().parent
    config = runpy.run_path(str(here / "gaze_config.py"))
    os.environ.update(HF_HUB_OFFLINE="1", YOLO_OFFLINE="true",      # 없는 모델을 몰래 내려받지 않게
                      HF_HUB_CACHE=str(config["GAZE_MODELS"]), SAM2_MODEL=str(config["SAM2_MODEL"]))
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, first_signal_only)
    sys.stdout, sys.stderr = Output(sys.stdout), Output(sys.stderr)
    import cv2
    remote = Remote(address)
    cv2.namedWindow = cv2.resizeWindow = cv2.moveWindow = cv2.setWindowTitle = cv2.destroyAllWindows = lambda *_: None
    cv2.destroyWindow, cv2.setMouseCallback, cv2.imshow = remote.close, remote.set_mouse, remote.show
    cv2.waitKey = cv2.waitKeyEx = remote.key
    sys.path[:0] = [str(folder), str(here)]
    import gaze_confirm
    gaze_confirm.gaze_sam.Sam.LIMIT = config["SAM_LIMIT"]
    gaze_confirm.subprocess = SimpleNamespace(Popen=start_robot, PIPE=subprocess.PIPE,
                                              TimeoutExpired=subprocess.TimeoutExpired)

    class RobotLook(gaze_confirm.RobotLook):
        stopped = 0.0

        def __init__(self):
            super().__init__()
            remote.robot = self

        def stop(self):
            """정지 신호가 잇달아 가면 로봇 프로그램이 정지 명령을 보내다 끊길 수 있어, 잠깐은 한 번만 보낸다"""
            if time.time() - self.stopped > STOP_GAP:
                self.stopped = time.time()
                super().stop()

        def close(self):
            """입력이 닫히면 로봇 프로그램이 스스로 로봇을 멈추고 끝난다"""
            while self.state == "moving" and time.time() - self.stopped < STOP_WAIT:
                time.sleep(0.02)
            super().close()

    gaze_confirm.RobotLook = RobotLook
    sys.argv = [script, *options]
    try:
        runpy.run_path(script, run_name="__main__")
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        if remote.robot:
            remote.robot.close()                # 다른 정리보다 먼저 멈추고, 로봇 프로그램이 끝날 때까지 기다린다


if __name__ == "__main__":
    main()
