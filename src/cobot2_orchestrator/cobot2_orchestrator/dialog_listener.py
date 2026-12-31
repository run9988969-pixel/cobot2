"""시선 대화용 듣기: 호출어, 말소리 판정, 짧은 말 바로 알아듣기, 문장 녹음. ROS를 모르는 순수 Python이다.

`voice_audio.MicCaptureWorker`는 모든 소리를 STT로 보낸다. 시선 대화는 로봇을 움직이는 짧은 말을 바로, 틀리지 않게 들어야 해서 따로 듣는다.
  - 호출어("헬로 로키")를 들은 뒤, 또는 시선 대화가 답을 기다릴 때만 문장을 STT로 보낸다. "로키..."로 시작하는 말과,
    로봇이 움직이는 동안 "멈춰"처럼 들린 말은 호출어 없이도 보낸다.
  - "멈춰", "맞아" 같은 짧은 말은 이 컴퓨터 안(Vosk)에서 알아듣고 밖으로 보내지 않는다.
  - 멀리서 난 작은 소리와 안내 음성은 듣지 않는다.
"""

from __future__ import annotations

from collections import deque
import json
import logging
from pathlib import Path
import queue
import re
import threading
import time

import numpy as np

from .gaze_words import QUICK, is_stop, split_end, sure_stop
from .voice_audio import pcm_float32_to_wav_bytes, UtteranceSegment

log = logging.getLogger("cobot2.voice.listen")

RATE, FRAME = 16000, 1280       # 한 번에 0.08초
FRAME_S = FRAME / RATE
WAKE_SCORE = 0.3
WAKE_TAIL_S = 0.3               # 호출어 끝소리가 문장에 섞이지 않게 건너뛰는 시간
SPEECH_CHANCE = 0.5             # 말소리일 확률이 이 값을 넘으면 말하는 중
START_RATIO, KEEP_RATIO = 3.0, 2.0      # 주변 소음의 몇 배로 커야 말을 시작한 것으로, 이어진 것으로 보는지
NEAR_PEAK = 4500                # 가장 큰 소리(최대 32767)가 이보다 작으면 멀리서 난 소리로 보고 버린다
HOLD_S = 0.3                    # 단어 사이의 짧은 틈은 말하는 중으로 본다
MIN_SPEECH_S = 0.09
PRE_ROLL_S = 0.5                # 첫소리가 잘리지 않게 말하기 직전부터 녹음한다
END_SILENCE_S = 1.2
MAX_RECORD_S = 15.0
TAIL_S = 0.25                   # 말이 끝난 뒤의 소음은 이만큼만 남긴다. 길면 Whisper가 없는 말을 지어낸다
LISTEN_S = 60.0                 # 듣는 중에 이만큼 말이 없으면 멈춘다
CALL_S = 10.0                   # "로키, ..."로 이어 말할 때 받는 가장 긴 말
RETRY_S = 3.0


def frames(seconds):
    return round(seconds / FRAME_S)


# ------------------------------------------------------------ 듣는 부품 ---
class Ears:
    """마이크와 모델. 켤 때만 불러온다. 모델을 내려받지 않는다."""

    def __init__(self, wake_model, live_model, device=""):
        for what, path in (("호출어", wake_model), ("짧은 말", live_model)):
            if not path or not Path(path).expanduser().exists():
                raise FileNotFoundError(f"{what} 모델이 없습니다: {path or '(위치를 정하지 않음)'}")
        from openwakeword.model import Model as WakeModel
        from openwakeword.vad import VAD
        import sounddevice as sd
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        self.wake_name = Path(wake_model).stem
        self.wake_model = WakeModel(wakeword_models=[str(Path(wake_model).expanduser())])
        self.detector = SpeechDetector(VAD())
        model = Model(str(Path(live_model).expanduser()))
        self.quick = QuickWords(KaldiRecognizer(model, RATE, json.dumps(QUICK, ensure_ascii=False)), KaldiRecognizer(model, RATE))
        self.stream = sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=FRAME, device=self.pick(sd, device))
        self.stream.start()

    @staticmethod
    def pick(sd, device):
        """정한 장치, 16 kHz 마이크, 시스템 기본 장치 순서"""
        if device:
            return int(device) if device.isdigit() else device
        return next((i for i, d in enumerate(sd.query_devices())
                     if d["max_input_channels"] > 0 and round(d["default_samplerate"]) == RATE), None)

    def read(self):
        sound, lost = self.stream.read(FRAME)
        if lost:
            log.warning("마이크 소리 일부를 놓침 (컴퓨터가 바쁨)")
        return sound.ravel().copy()

    def woken(self, frame):
        return float(self.wake_model.predict(frame)[self.wake_name]) > WAKE_SCORE

    def forget_wake(self):
        """같은 호출어를 두 번 감지하지 않게 한다."""
        self.wake_model.reset()

    def close(self):
        self.stream.close()


class SpeechDetector:
    """사람 목소리일 확률과 소리 크기를 함께 본다."""

    def __init__(self, vad):
        self.vad, self.quiet, self.talking = vad, HOLD_S, 0.0
        self.levels = deque(maxlen=frames(8))

    def is_speech(self, frame):
        level = float(np.std(frame))
        # 내 목소리를 소음으로 세지 않는다. 너무 오래 이어지면 소음이 커진 것으로 본다.
        self.talking = self.talking + FRAME_S if self.quiet < HOLD_S else 0.0
        if not self.talking or self.talking > MAX_RECORD_S:
            self.levels.append(level)
        noise = float(np.percentile(self.levels, 20))
        chance = float(self.vad.predict(frame, frame_size=FRAME))
        if chance > SPEECH_CHANCE and level > noise * (KEEP_RATIO if self.quiet < HOLD_S else START_RATIO):
            self.quiet = 0.0
        else:
            before, self.quiet = self.quiet, self.quiet + FRAME_S
            if int(self.quiet) > int(before):       # VAD는 소음을 계속 들으면 둔해진다. 1초 조용할 때마다 되돌린다
                self.vad.reset_states()
        return self.quiet < HOLD_S


class QuickWords:
    """정해 둔 짧은 말만 아는 쪽과 모든 말을 아는 쪽이 함께 듣는다. 앞쪽은 다른 말도 억지로 아는 말로 듣기 때문이다."""

    def __init__(self, known, free):
        self.known, self.free = known, free

    def add(self, frame):
        self.free.AcceptWaveform(frame.tobytes())
        self.known.AcceptWaveform(frame.tobytes())
        return json.loads(self.known.PartialResult())["partial"]

    def everything(self):
        return clean(json.loads(self.free.PartialResult())["partial"])

    def finish(self):
        """(짧은 말만 아는 쪽, 모든 말을 아는 쪽)이 들은 글자"""
        heard = []
        for r in (self.known, self.free):
            heard.append(clean(json.loads(r.FinalResult())["text"]))
            r.Reset()
        return heard


def clean(text):
    """Vosk 모델이 잡음에 붙이는 [4] 같은 표시를 지운다."""
    return " ".join(re.sub(r"\[\d*\]", " ", text).split())


class Recorder:
    """말이 시작되고 끝나는 지점을 찾아 한 문장을 모은다."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.frames, self.speech, self.silence = [], 0.0, 0.0

    def add(self, frame, speaking):
        """한 문장이 끝나면 True"""
        self.frames.append(frame)
        if speaking:
            self.speech, self.silence = self.speech + FRAME_S, 0.0
        else:
            self.silence += FRAME_S
        if not self.speech:
            self.frames = self.frames[-frames(PRE_ROLL_S):]
            return False
        if self.silence >= END_SILENCE_S:
            if self.has_sentence():
                return True
            self.clear()                            # 짧은 잡음
        return len(self.frames) * FRAME_S >= MAX_RECORD_S

    def has_sentence(self):
        return self.speech >= MIN_SPEECH_S + HOLD_S         # speech에는 말이 끝난 뒤의 여유 시간도 들어 있다

    def take(self):
        extra = round((self.silence - TAIL_S) / FRAME_S)
        sound = np.concatenate(self.frames[:-extra] if extra > 0 else self.frames)
        self.clear()
        return sound


# ---------------------------------------------------------------- 순서 ---
class DialogListener:
    def __init__(self, open_ears, dialog, transcribe, forward, talking, *, near_peak=NEAR_PEAK, clock=time.time, show=None):
        """open_ears() → Ears. transcribe(UtteranceSegment) → 문장. forward(문장): 시선 대화가 아닌 로봇 명령 넘기기.
        talking(): 안내 음성이 나오는 중인지. show: 화면에 알리는 곳 (voice_display.VoiceDisplay), 없으면 알리지 않는다"""
        self.show = show
        self.open_ears, self.dialog, self.transcribe, self.forward = open_ears, dialog, transcribe, forward
        self.talking, self.near_peak, self.clock = talking, near_peak, clock
        self.ears, self.recorder, self.jobs = None, Recorder(), queue.Queue()
        self.wanted, self.stopping, self.busy, self.enough = (threading.Event() for _ in range(4))
        self.listening, self.session, self.ended_session = False, 0, 0
        self.threads, self.number, self.text = [], None, ""
        self._reset()

    def _reset(self):
        self.was_speaking = self.hearing = False
        self.before, self.whole = deque(maxlen=frames(PRE_ROLL_S)), []
        self.quiet, self.skip = 0.0, 0
        self.speech_at, self.quick_text = 0.0, ""

    def start(self):
        self.threads = [threading.Thread(target=f, name=n, daemon=True) for f, n in ((self._listen, "voice_listen"), (self._work, "voice_stt"))]
        for t in self.threads:
            t.start()

    def stop(self):
        self.stopping.set()
        self.jobs.put(None)
        for t in self.threads:
            t.join(timeout=2.0)

    def wake(self):
        """호출어 없이 이어서 듣기"""
        self.wanted.set()

    def finish(self):
        """듣기를 멈춘다. 말하던 문장까지는 알아듣는다."""
        self.enough.set()

    def _listen(self):
        while not self.stopping.is_set():
            try:
                if self.show:
                    self.show.state("starting")
                self.ears = self.open_ears()
                self._reset()
                log.info("마이크로 듣기 시작")
                while not self.stopping.is_set():
                    self.hear(self.ears.read())
            except Exception as error:
                log.error("마이크로 듣지 못함, %.0f초 뒤 다시 시도: %s: %s", RETRY_S, type(error).__name__, error)
                self.listening = False
                if self.show:
                    self.show.state("mic_error")
                self.stopping.wait(RETRY_S)
            finally:
                if self.ears is not None:
                    self.ears.close()
                    self.ears = None

    def near(self, sound):
        return int(np.abs(np.asarray(sound, int)).max(initial=0)) >= self.near_peak

    def hear(self, frame):
        """소리 0.08초"""
        speaking = self.ears.detector.is_speech(frame)
        if self.show:
            self.show.sound(frame, speaking and not self.talking())
            self.show.state("listening" if self.listening else "working" if self.busy.is_set() else "waiting")
        if self.talking():                                          # 자기 목소리는 듣지 않는다
            if self.hearing:
                self.ears.quick.finish()
            self.was_speaking = self.hearing = False
            self.quiet = 0.0
            self.before.clear()
            self.recorder.clear()
            return
        self.before.append(frame)
        if speaking and not self.was_speaking:
            self.speech_at, self.quick_text = self.clock() - FRAME_S, ""
        self.was_speaking = speaking
        if (self.dialog.active or self.hearing or self.listening) and (speaking or self.hearing) and self._quick(frame, speaking):
            self.recorder.clear()
            self.was_speaking = False
            return
        if self.listening:
            self._record(frame, speaking)
        elif not self.busy.is_set():
            called = self.wanted.is_set()
            if called or self.ears.woken(frame):
                self.wanted.clear()
                self.enough.clear()
                if not called:
                    self.dialog.hello()
                log.info("듣기 시작 (%s)", "이어서" if called else "호출어")
                self.listening, self.quiet, self.skip = True, 0.0, frames(WAKE_TAIL_S)
                self.session += 1

    def _quick(self, frame, speaking):
        """시선 대화의 짧은 말. 처리했으면 True이고, 그 소리는 녹음하지 않는다."""
        quick, text = self.ears.quick, ""
        self.whole = self.whole if self.hearing else []
        for piece in [frame] if self.hearing else self.before:
            text = quick.add(piece)
            self.whole.append(piece)
        self.hearing = True
        if self.show:
            self.show.live(quick.everything() if speaking else "")
        if speaking:
            # 로봇을 멈추는 말은 작게 들려도 받는다
            if self.dialog.urgent(text, quick.everything() if is_stop(text) else ""):
                quick.finish()
                self.hearing = False
                self.recorder.clear()
            return False
        self.hearing = False                                        # 말소리가 끊긴 지 0.3초
        self.quick_text, free = quick.finish()
        sound = np.concatenate(self.whole)
        if not self.listening and self.dialog.stage == "moving" and sure_stop(self.quick_text, free) == "only":
            self._send("stop", sound)                               # 멈추라는 말인지 애매하다: 문장으로 한 번 더 확인한다
            return True
        if not self.near(sound):
            self.quick_text = ""
        if not self.quick_text:
            return False
        if self.dialog.quick(self.quick_text, self.speech_at, free):
            log.info("시선 대화: %s", self.quick_text)
            return True
        if not self.listening and self.dialog.called(self.quick_text) and len(self.whole) * FRAME_S < CALL_S:
            self._send("call", sound)                               # "로키, 이거 옮겨줘"처럼 이어 말한 것
            return True
        return False

    def _record(self, frame, speaking):
        self.wanted.clear()
        self.quiet = 0.0 if speaking else self.quiet + FRAME_S
        if self.skip:
            self.skip -= 1
        elif self.recorder.add(frame, speaking):
            self._take()
        said, enough = self.ended_session == self.session, self.enough.is_set()
        if said or enough or self.quiet >= LISTEN_S:
            if not said and self.recorder.has_sentence():
                self._take()
            log.info("듣기 멈춤 (%s)", "스톱" if said else "멈추기" if enough else "말이 없음")
            self.listening = False
            self.recorder.clear()
            self.ears.forget_wake()

    def _take(self):
        sound = self.recorder.take()
        if self.near(sound) or self.dialog.stage == "moving":
            self._send("mic", sound)
        else:
            log.info("작은 소리라 버림")

    def _send(self, kind, sound):
        self.busy.set()
        self.jobs.put((kind, sound, self.session, self.speech_at, self.quick_text))

    # ------------------------------------------------------------ 문장 ---
    def _work(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                self.sentence(*job)
            except Exception as error:                              # 오류 글에는 키의 일부가 섞일 수 있어 종류만 남긴다
                log.error("문장으로 바꾸거나 넘기지 못함: %s", type(error).__name__)
                self._tell(job[0], "error", error=type(error).__name__)
            if self.jobs.empty():
                self.busy.clear()

    def sentence(self, kind, sound, session, heard, quick_text):
        if kind == "mic" and session == self.ended_session:
            return                                                  # "스톱" 뒤에 녹음된 소리
        loud = np.asarray(sound, np.float32) / 32768
        self.text = ""
        self._tell(kind, "writing", new=True)
        text = self.text = self.transcribe(UtteranceSegment(pcm_float32_to_wav_bytes(loud, RATE), len(loud) / RATE, float(np.abs(loud).max(initial=0)))).strip()
        log.info("들은 문장 (%s): %s", kind, text)
        if kind == "stop":
            if is_stop(text):
                self.dialog.sentence(text, heard, quick_text)
            self._tell(kind, "gaze" if is_stop(text) else "ignored")
            return
        if kind == "call":
            good = self.dialog.called(text) and self.dialog.sentence(text, heard, quick_text)
            if not good:
                log.info("로키라고 부른 말이 아니라 버림")
            self._tell(kind, "gaze" if good else "ignored")
            return
        if self.dialog.stage == "moving" and self.dialog.sentence(text, heard, quick_text):
            self._tell(kind, "gaze")
            return                                                  # 움직이는 동안의 "스톱"은 로봇을 멈추라는 말이다
        text, end = split_end(text)
        if end:
            self.ended_session = session
        if not text:
            self._tell(kind, "gaze" if end else "ignored")
        elif self.dialog.sentence(text, heard, quick_text):
            self._tell(kind, "gaze")
        else:
            events = self.forward(text)
            self._tell(kind, "sent" if events else "no_command", events=events or ())

    def _tell(self, kind, status, new=False, **more):
        if self.show:
            self.number = self.show.sentence(None if new else self.number, self.text, kind, status, **more)
