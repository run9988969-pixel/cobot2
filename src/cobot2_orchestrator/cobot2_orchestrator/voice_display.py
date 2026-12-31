"""음성 창(`cobot2_hmi`의 voice_window)에 보여 줄 것을 모은다. 순수 Python이며 창이 없으면 거의 아무것도 하지 않는다."""

from __future__ import annotations

import re
import threading
import time

import numpy as np

RATE, BARS = 16000, 56
EVERY_S = 0.08                  # 막대는 이보다 자주 보내지 않는다


def spectrum(frame):
    """낮은 음부터 높은 음까지의 세기를 0~1 사이 막대 BARS개로 만든다."""
    n = len(frame)
    size = np.abs(np.fft.rfft(frame / 32768.0 * np.hanning(n), n * 2)) / (n / 4)
    edges = np.geomspace(90, 6000, BARS + 1)
    bars = np.interp(np.sqrt(edges[:-1] * edges[1:]), np.fft.rfftfreq(n * 2, 1 / RATE), size)
    return np.clip((20 * np.log10(bars + 1e-6) + 75) / 55, 0, 1).tolist()


def hide_keys(text):
    """API 키처럼 보이는 글자를 가린다."""
    return re.sub(r"sk-[\w*-]{6,}", "sk-(가림)", text)


class VoiceDisplay:
    def __init__(self, send_status, send_sentence, watched, clock=time.monotonic):
        """send_status(dict), send_sentence(dict): 내보내기. watched(): 보는 창이 있는지"""
        self.send_status, self.send_sentence, self.watched, self.clock = send_status, send_sentence, watched, clock
        self.now = dict(state="off", speaking=False, bars=[], live_text="")
        self.t, self.number, self.lock = -EVERY_S, 0, threading.Lock()

    def _change(self, **new):
        if any(self.now[k] != v for k, v in new.items()):
            self.now.update(new)
            self.send()

    def send(self):
        """지금 상태. 창이 늦게 켜져도 알 수 있게 노드가 1초마다도 부른다."""
        if self.watched():
            self.send_status(dict(self.now))

    def state(self, name):
        self._change(state=name)

    def live(self, text):
        self._change(live_text=text)

    def sound(self, frame, speaking):
        if speaking and (not self.watched() or self.clock() - self.t < EVERY_S / 2):
            return
        self.t = self.clock()
        self._change(speaking=bool(speaking), bars=spectrum(frame) if speaking else [])

    def sentence(self, number, text, source, status, events=(), error=""):
        """문장 하나의 소식. number가 None이면 새 문장이다. 문장 번호를 돌려준다."""
        with self.lock:
            if number is None:
                self.number += 1
                number = self.number
        self.send_sentence(dict(id=number, text=hide_keys(text), source=source, status=status, events=list(events), error=error))
        return number
