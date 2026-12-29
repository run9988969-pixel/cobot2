"""실시간 글자 모듈. 말하는 도중에 임시 글자를 만들고, 대기 중에 "스타트" 를 알아듣는다.

Vosk 가 이 컴퓨터 안에서 처리하므로 소리가 밖으로 나가지 않는다.
빠른 대신 정확하지 않아서, 로봇 명령과 키워드는 STT.py 의 문장으로만 판단한다.
"""
import json
import logging
import queue
import re
import threading

from vosk import KaldiRecognizer, Model, SetLogLevel

from voice_processing.settings import LIVE_MODEL, SAMPLE_RATE, START_WORDS, resource_path

log = logging.getLogger("voice.live")


class LiveText:
    """녹음이 끊기지 않도록 별도 스레드에서 처리한다."""

    def __init__(self, on_text):
        """on_text: 지금까지 들은 글자를 넘겨줄 함수. 글자가 바뀔 때마다 부른다."""
        SetLogLevel(-1)
        self.on_text = on_text
        self.recognizer = KaldiRecognizer(Model(resource_path(LIVE_MODEL)), SAMPLE_RATE)
        self.frames = queue.Queue()
        self.turn = 0  # reset 할 때마다 늘어난다. 지난 말의 글자가 늦게 나오지 않게 한다.
        threading.Thread(target=self._run, name="live", daemon=True).start()

    def add(self, frame):
        self.frames.put((self.turn, frame))

    def reset(self):
        self.turn += 1

    def _run(self):
        turn, done, shown = 0, "", ""
        while True:
            frame_turn, frame = self.frames.get()
            if frame_turn != self.turn:
                continue
            try:
                if frame_turn != turn:
                    turn, done, shown = frame_turn, "", ""
                    self.recognizer.Reset()
                if self.recognizer.AcceptWaveform(frame.tobytes()):
                    done = f"{done} {json.loads(self.recognizer.Result())['text']}".strip()
                    text = done
                else:
                    partial = json.loads(self.recognizer.PartialResult())["partial"]
                    text = f"{done} {partial}".strip()
                text = clean(text)
                if text != shown and turn == self.turn:
                    shown = text
                    self.on_text(text)
            except Exception as error:
                log.exception("실시간 글자 처리 실패: %s", error)


def heard_start(text):
    """들은 말이 "스타트" 로 끝나는지"""
    # Vosk 가 "스 타트" 처럼 띄어 쓰기도 해서 붙여서 비교한다.
    return text.lower().replace(" ", "").endswith(tuple(START_WORDS))


def clean(text):
    """Vosk 모델이 잡음에 붙이는 [4] 같은 표시를 지운다."""
    return " ".join(re.sub(r"\[\d*\]", " ", text).split())
