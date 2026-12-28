"""말소리 판정 모듈. 잡음이 아니라 사람이 말하는 중인지 판단하고, 주파수 막대를 계산한다."""
from collections import deque

import numpy as np
from openwakeword.vad import VAD

from voice_processing.settings import (
    FRAME, FRAME_SECONDS, KEEP_RATIO, MAX_RECORD_SECONDS, SAMPLE_RATE, SPEECH_HOLD_SECONDS,
    SPEECH_THRESHOLD, START_RATIO)

BARS = 56
_EDGES = np.geomspace(90, 6000, BARS + 1)
_FREQS = np.fft.rfftfreq(FRAME * 2, 1 / SAMPLE_RATE)
_WINDOW = np.hanning(FRAME)


class SpeechDetector:
    """사람 목소리일 확률과 소리 크기를 함께 본다."""

    def __init__(self):
        self.vad = VAD()
        self.quiet = SPEECH_HOLD_SECONDS
        self.levels = deque(maxlen=round(8 / FRAME_SECONDS))  # 최근 8초의 소리 크기
        self.noise = 0.0  # 주변 소음 크기
        self.level = 0.0  # 지금 소리 크기
        self.chance = 0.0  # 지금 소리가 목소리일 확률
        self.talking = 0.0

    def is_speech(self, frame):
        self.level = float(np.std(frame))
        # 내 목소리를 소음으로 세지 않는다. 너무 오래 이어지면 소음이 커진 것으로 본다.
        self.talking = self.talking + FRAME_SECONDS if self.quiet < SPEECH_HOLD_SECONDS else 0.0
        if not self.talking or self.talking > MAX_RECORD_SECONDS:
            self.levels.append(self.level)
        self.noise = float(np.percentile(self.levels, 20))
        # 640 샘플로 나누면 큰 잡음을 말소리로 잘못 판정해서 통째로 넣는다.
        self.chance = float(self.vad.predict(frame, frame_size=FRAME))
        ratio = KEEP_RATIO if self.quiet < SPEECH_HOLD_SECONDS else START_RATIO
        if self.chance > SPEECH_THRESHOLD and self.level > self.noise * ratio:
            self.quiet = 0.0
        else:
            before, self.quiet = self.quiet, self.quiet + FRAME_SECONDS
            # VAD 는 소음을 계속 들으면 둔해져서 말소리도 놓친다. 1초 조용할 때마다 되돌린다.
            if int(self.quiet) > int(before):
                self.vad.reset_states()
        return self.quiet < SPEECH_HOLD_SECONDS


def spectrum(frame):
    """낮은 음부터 높은 음까지의 세기를 0~1 사이 막대 BARS 개로 만든다."""
    size = np.abs(np.fft.rfft(frame / 32768.0 * _WINDOW, FRAME * 2)) / (FRAME / 4)
    bars = np.interp(np.sqrt(_EDGES[:-1] * _EDGES[1:]), _FREQS, size)
    decibel = 20 * np.log10(bars + 1e-6)
    return np.clip((decibel + 75) / 55, 0, 1).tolist()
