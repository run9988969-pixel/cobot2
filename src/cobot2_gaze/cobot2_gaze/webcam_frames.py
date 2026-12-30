"""웹캠을 계속 읽어 최근 사진을 시각과 함께 메모리에 둔다. 로봇 카메라와 같은 때의 사진을 고르려고 쓴다. 파일로 저장하지 않는다."""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import threading
import time

import cv2

SIZE = (1280, 720)
KEEP = 60                       # 약 2초


def webcam_problem(name="C270") -> str:
    """웹캠을 쓸 수 없는 이유와 할 일. 쓸 수 있으면 빈 글. 웹캠은 한 번에 한 프로그램만 읽을 수 있다."""
    devices = set()
    for f in Path("/sys/class/video4linux").glob("video*/name"):
        try:
            if name.lower() in f.read_text().lower():
                devices.add(f"/dev/{f.parent.name}")
        except OSError:
            pass
    if not devices:
        return f"웹캠({name})이 연결되어 있지 않습니다. USB를 확인하세요"
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            if any(os.readlink(f) in devices for f in (d / "fd").iterdir()):
                words = [a for a in (d / "cmdline").read_bytes().decode(errors="ignore").split("\0") if a]
                who = next((os.path.basename(a) for a in words[1:] if a.endswith(".py") or a.startswith("cobot2_")), os.path.basename(words[0]) if words else "?")
                return f"다른 프로그램이 웹캠을 쓰고 있습니다: {who}\n그 프로그램을 끈 뒤 다시 시작하세요"
        except OSError:                                 # 그사이 끝났거나 다른 사용자의 프로그램
            pass
    return ""


class WebcamFrames:
    def __init__(self, device, intrinsics, cap=None):
        """intrinsics: camera_intrinsics.json의 내용. 화각을 모르는 웹캠이면 RuntimeError"""
        self.device = device
        try:
            self.name = Path("/sys/class/video4linux", Path(device).name, "name").read_text().strip()
        except OSError:
            self.name = device
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2) if cap is None else cap
        for what, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, SIZE[0]),
                            (cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1]), (cv2.CAP_PROP_BUFFERSIZE, 1)):
            self.cap.set(what, value)
        ok, first = self.cap.read()
        if not ok:
            self.cap.release()
            raise RuntimeError("웹캠에서 사진이 나오지 않습니다")
        self.size = list(first.shape[1::-1])
        self.lens = next((dict(v, key=k) for k, v in intrinsics.items() if self.name.split(":")[0] in k and list(v["resolution"]) == self.size), None)
        if self.lens is None:
            self.cap.release()
            raise RuntimeError(f"이 웹캠의 화각을 모릅니다 (camera_intrinsics.json): {self.name} {self.size[0]}x{self.size[1]}")
        self.frames, self.running = deque([(time.time(), first)], maxlen=KEEP), True
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                self.frames.append((time.time(), frame))
            else:
                time.sleep(0.02)

    def newest(self):
        """1초 안의 사진 또는 None"""
        t, frame = self.frames[-1]
        return frame if time.time() - t < 1.0 else None

    def at(self, t):
        """(t와 가장 가까운 사진, webcam.json에 쓸 정보)"""
        end = time.time() + 0.3
        while time.time() < end and self.frames[-1][0] < t:
            time.sleep(0.01)
        when, frame = min(list(self.frames), key=lambda f: abs(f[0] - t))
        return frame, dict(device=self.device, name=self.name, size=self.size, arrived_ns=int(when * 1e9),
                           minus_color_stamp_ms=1000 * (when - t), intrinsics=self.lens)

    def close(self):
        self.running = False
        self.thread.join(timeout=2.0)
        self.cap.release()
