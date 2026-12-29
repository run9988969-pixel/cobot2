"""연결 모듈. 각 모듈을 순서대로 실행한다.

듣기 스레드: 마이크 -> 말소리 판정 -> 호출어 -> 멈출 때까지 문장마다 녹음
실시간 스레드: 말하는 도중의 임시 글자, 대기 중 "스타트"와 방향 감지 (live_text.py)
처리 스레드: 음성 인식 -> 명령 번호 전송 -> 키워드 전송 -> 기록
"""
import logging
import queue
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np

from voice_processing import settings
from voice_processing.direction_word import SELECT, find_live_moves, find_moves, move_text, remove_moves
from voice_processing.robot_command import find_commands, is_only_commands
from voice_processing.this_word import find_this, remove_this
from voice_processing.voice_command import split_command
from voice_processing.voice_log import History

log = logging.getLogger("voice.pipeline")

LIVE_DELAY_FRAMES = 4     # 말이 끝나고 실시간 글자가 마저 나올 때까지 기다리는 프레임 수

STARTING, WAITING, LISTENING, WORKING, MIC_ERROR = (
    "starting", "waiting", "listening", "working", "mic_error")


class Recorder:
    """말이 시작되고 끝나는 지점을 찾아 한 문장을 모은다."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.frames = []
        self.speech = 0.0
        self.silence = 0.0

    def add(self, frame, speaking):
        """한 문장이 끝나면 True"""
        self.frames.append(frame)
        if speaking:
            self.speech += settings.FRAME_SECONDS
            self.silence = 0.0
        else:
            self.silence += settings.FRAME_SECONDS
        if not self.speech:
            keep = round(settings.PRE_ROLL_SECONDS / settings.FRAME_SECONDS)
            self.frames = self.frames[-keep:]
            return False
        if self.silence >= settings.END_SILENCE_SECONDS:
            if self.has_sentence():
                return True
            self.clear()  # 짧은 잡음
        return len(self.frames) * settings.FRAME_SECONDS >= settings.MAX_RECORD_SECONDS

    def has_sentence(self):
        # speech 에는 말이 끝난 뒤의 여유 시간도 들어 있다.
        return self.speech >= settings.MIN_SPEECH_SECONDS + settings.SPEECH_HOLD_SECONDS

    def take(self):
        extra = round((self.silence - settings.TAIL_SECONDS) / settings.FRAME_SECONDS)
        audio = np.concatenate(self.frames[:-extra] if extra > 0 else self.frames)
        self.clear()
        return audio


def explain(error):
    """자주 나는 오류를 화면에 보여 줄 말로 바꾼다."""
    reasons = {
        "AuthenticationError": "OpenAI API 키가 올바르지 않습니다. .env 를 확인해 주세요.",
        "RateLimitError": "OpenAI 사용 한도를 넘었습니다. 요금제와 잔액을 확인해 주세요.",
        "APIConnectionError": "OpenAI 서버에 연결하지 못했습니다. 인터넷을 확인해 주세요.",
        "APITimeoutError": "OpenAI 응답이 너무 늦습니다. 잠시 뒤 다시 말해 주세요.",
    }
    for kind in type(error).__mro__:
        for name, reason in reasons.items():
            if kind.__name__.endswith(name):
                return reason
    return str(error)


class Pipeline:
    def __init__(self, on_state, on_sound, on_live, on_submit, on_text,
                 on_command, on_this, on_direction, on_select, on_record):
        """화면에 알릴 함수들.

        on_state(상태), on_sound(막대, 말하는 중), on_live(말하는 도중의 임시 글자),
        on_submit(문장 번호, 출처), on_text(문장 번호, 인식된 문장),
        on_command(보낸 명령 이름), on_this(보낸 지시어), on_direction(방향 이름, 횟수),
        on_select(객체 번호), on_record(처리가 끝난 기록)
        """
        self.on_state, self.on_sound = on_state, on_sound
        self.on_live, self.on_submit = on_live, on_submit
        self.on_text, self.on_command = on_text, on_command
        self.on_this, self.on_direction = on_this, on_direction
        self.on_select, self.on_record = on_select, on_record
        self.history = History()
        self.sender = None
        self.jobs = queue.Queue()
        self.busy = threading.Event()
        self.start_pressed = threading.Event()
        self.stop_pressed = threading.Event()
        self.start_spoken = threading.Event()
        self.listening = False
        self.live = None
        self.live_text = ""       # 지금 말의 실시간 글자
        self.session = 0          # 듣기를 시작할 때마다 1씩 늘어난다
        self.stopped_session = 0  # "스톱" 이라고 말해서 끝난 듣기
        self.stopping = threading.Event()
        past = self.history.load(1)
        self.number = past[-1].get("id", 0) if past else 0
        self.lock = threading.Lock()
        self.threads = [
            threading.Thread(target=self._listen_forever, name="listen", daemon=True),
            threading.Thread(target=self._work_forever, name="work", daemon=True)]

    def start(self, sender):
        self.sender = sender
        for thread in self.threads:
            thread.start()

    def stop(self):
        self.stopping.set()
        self.jobs.put(None)
        for thread in self.threads:
            if thread.is_alive():
                thread.join(timeout=2)

    def submit(self, source, content, session=None, live_text=""):
        """content: 녹음한 소리 배열 또는 문장. live_text: 같은 말의 실시간 글자"""
        with self.lock:
            self.number += 1
            number = self.number
        self.busy.set()
        self.on_submit(number, source)
        self.jobs.put((number, source, content, session, live_text))

    def _submit_recording(self, recorder):
        audio = recorder.take()
        log.info("녹음 끝: %.1f초", len(audio) / settings.SAMPLE_RATE)
        live_text = self.live_text
        self._reset_live()
        self.submit("mic", audio, self.session, live_text)

    def _reset_live(self):
        self.live_text = ""
        if self.live:
            self.live.reset()

    def _forget_live(self):
        self._reset_live()
        self.on_live("")

    def _move(self, name, number):
        """사진에서만 쓰고 ROS2로 보내지 않는다."""
        if name == SELECT:
            self.on_select(number)
        else:
            self.on_direction(name, number)

    def _move_by_live_text(self, reason):
        """문장으로 보내지 않는 소리도 방향 말이면 사진의 포인트를 옮긴다. 소리는 밖으로 나가지 않는다."""
        text = self.live_text
        self._reset_live()
        for move in find_live_moves(text):
            log.info("%s 이동: %s (들은 말: %s)", reason, move_text(*move), text)
            self._move(*move)

    def _stop_reason(self, quiet):
        if self.stop_pressed.is_set():
            return "버튼"
        if self.stopped_session == self.session:
            return "스톱"
        if quiet >= settings.LISTEN_TIMEOUT_SECONDS:
            return f"{settings.LISTEN_TIMEOUT_SECONDS:.0f}초 동안 말이 없음"
        return None

    def _open_live(self):
        """실시간 글자는 없어도 나머지 기능은 쓸 수 있다."""
        if self.live is None:
            try:
                from voice_processing.live_text import LiveText
                self.live = LiveText(self._heard_live)
            except Exception as error:
                log.exception("실시간 글자와 \"스타트\" 기능을 켜지 못함: %s", error)

    def _heard_live(self, text):
        self.live_text = text
        if self.listening:
            self.on_live(text)
        else:
            from voice_processing.live_text import heard_start
            log.debug("대기 중 들은 말: %s", text)
            if heard_start(text):
                self.start_spoken.set()

    # 듣기
    def _listen_forever(self):
        while not self.stopping.is_set():
            try:
                self._listen()
            except Exception as error:
                log.exception("마이크 처리 실패, %.0f초 뒤 다시 시도: %s",
                              settings.RETRY_SECONDS, error)
                self.listening = False
                self.on_state(MIC_ERROR)
                self.on_sound(None, False)
                self.stopping.wait(settings.RETRY_SECONDS)

    def _listen(self):
        from voice_processing.microphone import Microphone
        from voice_processing.speech_detector import SpeechDetector, spectrum
        from voice_processing.wakeup_word import WakeupWord

        self.on_state(STARTING)
        wakeup, detector, microphone = WakeupWord(), SpeechDetector(), Microphone()
        recorder, state, was_speaking, peak = Recorder(), None, False, 0
        heard, ended = False, 0
        quiet, skip, unheard = 0.0, 0, deque(maxlen=round(
            settings.PRE_ROLL_SECONDS / settings.FRAME_SECONDS))
        measured = []
        self._open_live()
        try:
            microphone.open()
            log.info("마이크 열림: %s", microphone.name)
            while not self.stopping.is_set():
                frame, overflowed = microphone.read()
                if overflowed:
                    log.warning("마이크 소리 일부를 놓침 (컴퓨터가 바쁨)")
                speaking = detector.is_speech(frame)
                if speaking:
                    peak = max(peak, int(np.abs(frame.astype(int)).max()))
                if speaking != was_speaking:
                    if speaking:
                        log.debug("말소리 시작")
                        if not self.listening:
                            self._reset_live()
                        ended = 0
                    else:
                        ended = LIVE_DELAY_FRAMES
                        log.debug("말소리 끝 (최대 크기 %d / 32767)", peak)
                        peak = 0
                    was_speaking = speaking
                elif ended:
                    ended -= 1
                    if not ended and not self.listening:
                        self._move_by_live_text("대기 중")
                self.on_sound(spectrum(frame) if speaking else None, speaking)
                measured.append((detector.level, detector.chance))
                if len(measured) * settings.FRAME_SECONDS >= 10:
                    level, chance = np.max(measured, axis=0)
                    log.debug("10초 동안 소리: 주변 소음 %.0f, 최대 크기 %.0f, 최대 목소리 확률 %.2f",
                              detector.noise, level, chance)
                    measured.clear()

                unheard.append(frame)
                if self.live and speaking and not skip:
                    # 첫소리가 빠지지 않게 말하기 직전의 소리부터 넣는다.
                    for piece in unheard:
                        self.live.add(piece)
                    unheard.clear()

                if self.listening:
                    quiet = 0.0 if speaking else quiet + settings.FRAME_SECONDS
                    heard = heard or speaking
                    if skip:
                        skip -= 1
                    else:
                        had_speech = recorder.speech > 0
                        if recorder.add(frame, speaking):
                            self._submit_recording(recorder)
                        elif had_speech and not recorder.speech:
                            log.info("너무 짧은 소리라 버림 (실시간 글자: %s)", self.live_text or "없음")
                            self._move_by_live_text("짧은 소리")
                            self._forget_live()
                    reason = self._stop_reason(quiet)
                    if reason:
                        # 말로 멈췄을 때는 그 뒤에 들린 소리를 버린다.
                        if reason != "스톱" and recorder.has_sentence():
                            self._submit_recording(recorder)
                        log.info("듣기 멈춤 (%s)", reason)
                        if not heard:
                            log.warning("말소리를 듣지 못했습니다. 마이크 가까이에서 더 크게 말해 주세요")
                        self.listening = False
                        self._forget_live()
                        recorder.clear()
                        self.start_spoken.clear()
                        wakeup.reset()
                elif not self.busy.is_set():
                    pressed = self.start_pressed.is_set()
                    spoken = self.start_spoken.is_set()
                    if pressed or spoken or wakeup.is_wakeup(frame):
                        log.info("듣기 시작 (%s)",
                                 "버튼" if pressed else "스타트" if spoken else "호출어")
                        self._reset_live()
                        unheard.clear()
                        self.listening, quiet, heard = True, 0.0, False
                        skip = 0 if pressed else round(
                            settings.WAKEUP_TAIL_SECONDS / settings.FRAME_SECONDS)
                        self.session += 1
                self.start_pressed.clear()
                self.start_spoken.clear()
                self.stop_pressed.clear()

                new_state = (LISTENING if self.listening else
                             WORKING if self.busy.is_set() else WAITING)
                if new_state != state:
                    state = new_state
                    self.on_state(state)
        finally:
            microphone.close()

    # 처리
    def _work_forever(self):
        tools = {}
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                self._work(tools, *job)
            except Exception as error:
                log.exception("#%d 기록 실패: %s", job[0], error)
            if self.jobs.empty():
                self.busy.clear()

    def _work(self, tools, number, source, content, session, live_text=""):
        if session is not None and session == self.stopped_session:
            log.info("#%d 멈춘 뒤에 녹음된 소리라 버림", number)
            self.on_text(number, "")
            return
        record = {"id": number, "time": datetime.now().isoformat(timespec="seconds"),
                  "source": source, "text": "", "this": None, "commands": [], "directions": [],
                  "objects": [], "destinations": [],
                  "status": "error", "receivers": 0, "error": "", "seconds": {}}
        step = "준비"
        try:
            if source == "mic":
                step, started = "음성 인식", time.monotonic()
                if "stt" not in tools:
                    from voice_processing.STT import STT
                    tools["stt"] = STT()
                record["text"] = tools["stt"].speech2text(content)
                record["seconds"]["stt"] = round(time.monotonic() - started, 2)
            else:
                record["text"] = content.strip()
            log.info("#%d 문장 (%s): %s", number, source, record["text"])
            if live_text:
                log.debug("#%d 실시간 글자: %s", number, live_text)
            # 키워드 추출을 기다리지 않고 문장부터 보여 준다.
            if record["text"]:
                self.on_text(number, record["text"])

            sentence, stop = record["text"], False
            if source == "mic":
                sentence, stop = split_command(record["text"])
                if stop:
                    self.stopped_session = session

            moves = find_moves(sentence)
            if not moves and not stop and not find_commands(sentence) and not find_this(sentence):
                # 짧은 말은 Whisper 가 엉뚱한 문장으로 바꾸기도 해서 실시간 글자도 본다.
                moves = find_live_moves(live_text)
                if moves:
                    log.info("#%d 실시간 글자에서 이동을 찾음: %s", number, live_text)
                    sentence = record["text"] = ", ".join(move_text(*move) for move in moves)
                    self.on_text(number, sentence)
            for move in moves:
                record["directions"].append(move_text(*move))
                self._move(*move)
                log.info("#%d 이동: %s", number, record["directions"][-1])

            word = find_this(sentence)
            if word:
                step = "ROS2 지시어 전송"
                receivers = self.sender.send_this(number, word, sentence)
                record["this"] = {"word": word, "receivers": receivers}
                self.on_this(word)
                log.info("#%d 지시어: %s -> true", number, word)

            # 번호는 OpenAI 키워드 추출을 기다리지 않고 바로 보낸다.
            step = "ROS2 명령 전송"
            for word, command in find_commands(sentence):
                receivers = self.sender.send_command(number, word, sentence)
                record["commands"].append(
                    {"word": word, "number": command, "receivers": receivers})
                self.on_command(word)
                log.info("#%d 명령: %s -> %d", number, word, command)

            if sentence and not is_only_commands(remove_this(remove_moves(sentence))):
                step, started = "키워드 추출", time.monotonic()
                if "keyword" not in tools:
                    from voice_processing.keyword_extraction import ExtractKeyword
                    tools["keyword"] = ExtractKeyword()
                objects, destinations = tools["keyword"].extract_keyword(sentence)
                record["objects"], record["destinations"] = objects, destinations
                record["seconds"]["keyword"] = round(time.monotonic() - started, 2)
                log.info("#%d 키워드: 도구 %s, 목적지 %s", number, objects, destinations)

            if record["objects"] or record["destinations"]:
                step = "ROS2 키워드 전송"
                record["receivers"] = self.sender.send(
                    sentence, record["objects"], record["destinations"])
                record["status"] = "sent"
            elif record["commands"] or record["this"]:
                record["status"] = "sent"
            elif record["text"] and not sentence:
                record["status"] = "command"
            elif record["directions"]:
                record["status"] = "direction"
            else:
                record["status"] = "no_keyword"
                log.warning("#%d 명령이나 키워드가 없어 보내지 않음", number)
        except Exception as error:
            record["error"] = f"{step} 실패: {explain(error)}"
            log.exception("#%d %s", number, record["error"])
        self.on_record(record)
        self.history.add(record)
        log.info("#%d 끝: %s, 걸린 시간 %s", number, record["status"], record["seconds"])
