#!/usr/bin/env python3
"""Runs gaze_live.py inside the app (gaze_app.py starts this, in the gaze venv): app_link.py SOCKET gaze_live.py [options]

Its OpenCV windows are not opened: their pictures go to the app over the socket, keys and clicks come back. For the live view
only numbers are sent (gaze_confirm.TELL), the app draws it itself. gaze_live.py keeps deciding everything about the robot.
"Stop" goes straight to robot_look.py from the reading thread, also while a picture is being computed. The app gone = Ctrl+C:
gaze_live.py ends, the pipe to robot_look.py closes and that stops the robot.
To the app: [length 4][kind 1] + JSON (kind J) or [name length 1][name] JPEG (kind P). From the app: one JSON per line.
"""
import json
import os
import queue
import runpy
import signal
import socket
import struct
import sys
import threading
import time
from pathlib import Path

MAIN = "gaze on table / wall"            # drawn by the app itself
OLD_KEY = 0.5                            # s: a key pressed while busy is not used later, or the robot might start by surprise
STOP_GAP = 0.5                           # s: a second signal could cut off robot_look.py while it sends the stop command


class Link:
    def __init__(self, address):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect(address)
        self.keys, self.robot, self.stopped = queue.Queue(), None, 0.0
        self.mouse, self.shown, self.out = {}, None, {}
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        try:
            for line in self.sock.makefile("r"):
                e = json.loads(line)
                if "stop" in e or "key" in e and self.robot is not None and self.robot.state == "moving":
                    self.stop()
                else:
                    self.keys.put((time.time(), e))
        except (OSError, ValueError):
            pass
        os.kill(os.getpid(), signal.SIGINT)               # the app is gone

    def stop(self):
        while not self.keys.empty():                      # keys from before must not start it again
            self.keys.get_nowait()
        if self.robot is not None and time.time() - self.stopped > STOP_GAP:
            self.stopped = time.time()
            self.robot.stop()

    def tell(self, d):
        self.out["J"] = json.dumps(d, ensure_ascii=False, default=lambda a: a.tolist() if hasattr(a, "tolist") else str(a)).encode()

    def show(self, name, img):
        self.shown = name
        if name != MAIN:
            n = name.encode()
            self.out["P"] = bytes([len(n)]) + n + cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    def key(self, wait=1):
        out, self.out = self.out, {}
        try:
            for kind, data in out.items():
                self.sock.sendall(struct.pack("!Ic", len(data), kind.encode()) + data)
        except OSError:
            raise KeyboardInterrupt from None
        try:
            t, e = self.keys.get(timeout=max(wait, 1) / 1000)
        except queue.Empty:
            return -1
        if time.time() - t > OLD_KEY:
            return -1
        if "click" in e:
            if self.shown in self.mouse:
                self.mouse[self.shown](cv2.EVENT_LBUTTONDOWN, *e["click"], 0, None)
            return -1
        return int(e["key"])


def main():
    global cv2
    import cv2
    script = Path(sys.argv[2]).resolve()
    sys.path[:0] = [str(script.parent), str(script.parent.parent)]
    link = Link(sys.argv[1])
    cv2.namedWindow = cv2.resizeWindow = cv2.moveWindow = cv2.setWindowTitle = cv2.destroyAllWindows = lambda *_: None
    cv2.destroyWindow = lambda name: link.mouse.pop(name, None)
    cv2.setMouseCallback = lambda name, f, *_: link.mouse.__setitem__(name, f)
    cv2.imshow, cv2.waitKey, cv2.waitKeyEx = link.show, link.key, link.key
    import gaze_confirm

    class RobotLook(gaze_confirm.RobotLook):
        def __init__(self):
            super().__init__()
            link.robot = self
    gaze_confirm.RobotLook, gaze_confirm.TELL = RobotLook, link.tell
    sys.argv = [str(script), *sys.argv[3:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        if link.robot is not None:
            link.robot.close()                            # stops the robot when it still moves


if __name__ == "__main__":
    main()
