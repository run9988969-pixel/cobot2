"""정해진 안내 문장을 미리 만든 소리 파일로 들려준다. 파일이 없으면 짧은 알림음을 내고 문장은 로그에 남긴다. 인터넷은 쓰지 않는다."""

from __future__ import annotations

import logging
from pathlib import Path
import queue
import re
import threading
import time
import wave

import numpy as np

log = logging.getLogger("cobot2.voice.speaker")
RATE = 24000
TAIL_S = 0.4                    # 말이 끝나고 이만큼은 듣지 않는다. 자기 목소리를 사람 말로 듣지 않게 한다


def file_name(text):
    """ "1번, 이 물체가 맞나요?" → "1번 이 물체가 맞나요.wav" """
    return " ".join(re.sub(r"[^\w\s]", " ", text).split()) + ".wav"


def chime():
    """부드러운 두 음 (0.4초)"""
    t = np.arange(int(0.4 * RATE)) / RATE
    sound = np.zeros_like(t)
    for start, tone in ((0.0, 660), (0.12, 880)):
        s = np.clip(t - start, 0, None)
        sound += np.sin(2 * np.pi * tone * s) * np.exp(-s * 12) * np.clip(s / 0.01, 0, 1)
    return (sound * 0.2 * 32767).astype(np.int16)


class Speaker:
    def __init__(self, folder, play=None):
        """folder: 소리 파일 폴더. play(파일 또는 None): 시험용"""
        self.folder, self.play = Path(folder).expanduser() if folder else None, play or self._play
        self.jobs, self.until, self.chime = queue.Queue(), 0.0, chime()
        self.waiting, self.lock = 0, threading.Lock()
        threading.Thread(target=self._run, name="voice_speaker", daemon=True).start()

    def say(self, text):
        with self.lock:
            self.waiting += 1
        self.jobs.put(text)

    def talking(self):
        """말하는 중이거나 막 끝났는지"""
        return self.waiting > 0 or time.monotonic() < self.until

    def _run(self):
        while True:
            text = self.jobs.get()
            path = self.folder / file_name(text) if self.folder else None
            found = path is not None and path.is_file()
            log.info("안내%s: %s", "" if found else "(소리 파일 없음)", text)
            try:
                self.play(path if found else None)
            except Exception as error:                      # 소리 장치가 없어도 대화는 이어 간다
                log.warning("소리를 내지 못함: %s: %s", type(error).__name__, error)
            finally:
                with self.lock:
                    self.waiting -= 1
                    self.until = time.monotonic() + TAIL_S

    def _play(self, path):
        import sounddevice as sd
        sound, rate = (self.chime, RATE) if path is None else read(path)
        with sd.OutputStream(samplerate=rate, channels=1, dtype="int16") as out:
            out.write(sound)                        # 끝날 때까지 기다린다


def read(path):
    """한 채널 16비트 WAV → (소리, 초당 샘플 수)"""
    with wave.open(str(path)) as w:
        if (w.getnchannels(), w.getsampwidth()) != (1, 2):
            raise ValueError(f"한 채널 16비트 소리가 아닙니다: {path.name}")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16), w.getframerate()
