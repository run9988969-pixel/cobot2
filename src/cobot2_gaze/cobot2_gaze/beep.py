"""짧은 알림 소리. 화면을 보지 않을 때(로봇 렌즈를 볼 때) 다음 순서를 알린다. 소리 장치가 없으면 조용히 넘어간다."""

from __future__ import annotations

import io
import subprocess
import threading
import wave

import numpy as np

RATE, TIMES = 22050, dict(ready=2, done=1, end=3)


def _sound(times) -> bytes:
    t = np.arange(int(RATE * 0.12)) / RATE
    tone = np.sin(2 * np.pi * 880 * t) * np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
    s = np.concatenate([np.r_[tone, np.zeros(int(RATE * 0.08))] for _ in range(times)])
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((s * 20000).astype("<i2").tobytes())
    return out.getvalue()


def _play(times):
    try:
        subprocess.run(["aplay", "-q", "-"], input=_sound(times), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        pass


def beep(kind):
    threading.Thread(target=_play, args=(TIMES[kind],), daemon=True).start()
