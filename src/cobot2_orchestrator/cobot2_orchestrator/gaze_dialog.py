"""시선 대화: 말로 바라본 물건을 확인하고, 확인이 끝난 뒤에만 시킨 일을 넘긴다. ROS와 마이크를 모르는 순수 Python이다.

"헬로 로키"        꺼져 있는 시선 화면 켜 달라고 하기. 앱이 받으면 먼저 설정할 것이 있는지 묻는다
"환경 설정", "초점 설정", "아니요"   그 물음의 답: 맵 만들기, 눈 보정, 대기 자세로 가서 시작하기
"로키"             바라본 곳을 로봇 카메라로 다시 보고 "이 물체가 맞나요?" 하고 묻기
"맞아"             그 물건으로 정하고, 미리 말한 명령이 있으면 넘기기. 없으면 무엇을 할지 묻기
"왼쪽", "3번"      다른 물건으로 바꾸고 다시 묻기
"대기 자세"        로봇을 대기 자세로 돌려보내기
"눌러줘", "집어줘"  보내기 전에 "정말로 눌러줍니까?" 하고 한 번 더 묻고, "응"일 때만 넘기기

물건을 집으면 로봇이 든 채로 기다리고, 어디에 내려놓을지 묻는다. 답이 없으면 계속 들고 30초마다 다시 묻는다.
"여기에 내려줘"     말하면서 본 테이블 위의 점을 사진에 표시하고 "여기에 내려놓을까요?" 하고 묻기
"다른 곳에 내려줘"  내려놓을 곳을 보면서 "로키"라고 부르게 하기
"정해진 자리에", "원래 자리에", "취소"(원래 자리)   한 번 더 묻고 내려놓기
"취소", "멈춰"     그만두기, 카메라를 보내는 로봇 멈추기 (비상정지를 대신하지 않는다)

길 가까이에 물건이 보일 때는 말로 답할 수 없고 키보드로만 답한다. 멈춘 뒤에는 "대기 자세로"만 받는다.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

from . import gaze_words as words

log = logging.getLogger("cobot2.voice.gaze")

GAZE_ALIVE_SECONDS = 3.0        # 상태가 이만큼 안 오면 꺼진 것으로 본다
GAZE_COMMAND_SECONDS = 90.0     # "로키, 이거 옮겨줘"의 명령을 확인이 끝날 때까지 기억하는 시간
GAZE_HELD_SECONDS = 25.0        # "무엇을 할까요?" 하고 물은 뒤 답을 기다리는 시간. 오케스트레이터는 고른 물건을 30초 동안 쓴다
REALLY_SECONDS = 25.0           # "정말로 눌러줍니까?"의 답을 기다리는 시간
HELD_AGAIN_SECONDS = 30.0       # 물건을 든 채로 답이 없으면 이만큼마다 다시 묻는다
TASK_ALIVE_SECONDS = 3.0        # 오케스트레이터의 상태가 이만큼 안 오면 꺼진 것으로 본다
OFF_SECONDS = 20.0              # 꺼져 있다는 안내를 되풀이하지 않는 시간
SETUP_GAP_SECONDS = 2.0         # 설정 물음에 답한 뒤 이 동안 온 "묻는 중" 소식은 늦게 온 것으로 본다
STOP_FRAMES = 3                 # "멈춰" 만 이만큼 이어서 들리면 멈춘다. 다른 말이 잠깐 그렇게 들리는 것을 거른다
ASK = "이 물체가 맞나요?"
SAY = {
    "start": "시선 프로그램을 켭니다. 비상정지를 손에 들어 주세요.",
    "setup": "환경 설정 또는 초점 설정을 진행하시겠습니까?",
    "setup_again": "환경 설정, 초점 설정, 아니요 중에서 말해 주세요.",
    "setup_map": "환경 설정을 시작합니다. 화면에서 안전 확인을 해 주세요.",
    "setup_eyes": "초점 설정을 시작합니다. 화면에서 안전 확인을 해 주세요.",
    "closed": "시선 프로그램이 꺼져 있습니다.",
    "ready": "준비됐습니다. 물건을 보고 로키라고 불러 주세요.",
    "look": "네, 볼게요.",
    "none": "물체를 찾지 못했습니다. 다시 보려면 로키라고 불러 주세요.",
    "sam": "사진에서 물체를 나누지 못했습니다. 화면의 안내를 확인해 주세요.",
    "other": "왼쪽, 오른쪽, 위, 아래나 번호를 말해 주세요.",
    "again": "다시 말해 주세요.",
    "way": "그쪽에는 다른 물체가 없습니다.",
    "number": "그 번호는 없습니다.",
    "cut": "물체가 화면 끝에서 잘렸습니다. 카메라를 옮겨 다시 찍을까요?",
    "keyboard": "화면을 확인하고 키보드로 답해 주세요.",
    "stopped": "멈췄습니다. 주변을 확인하고, 대기 자세로 라고 말해 주세요.",
    "what": "골랐습니다. 집을까요, 누를까요?",
    "press": "정말로 눌러줍니까?",
    "pick": "정말로 집을까요?",
    "held": "집었습니다. 어디에 내려놓을까요? 다른 곳, 정해진 자리, 원래 자리 중에서 말해 주세요.",
    "held_again": "물건을 들고 있습니다. 어디에 내려놓을까요?",
    "where": "내려놓을 곳을 보면서 로키라고 불러 주세요.",
    "point": "여기에 내려놓을까요?",
    "point_other": "왼쪽, 오른쪽, 위, 아래로 옮기거나, 다른 곳을 보고 로키라고 불러 주세요.",
    "out_of_view": "그곳은 카메라에 보이지 않습니다. 테이블 위 다른 곳을 보고 로키라고 불러 주세요.",
    "hidden": "그곳은 가려져 있습니다. 다른 곳을 보고 로키라고 불러 주세요.",
    "not_free": "그 자리에는 다른 물건이 있습니다. 다른 곳을 보고 로키라고 불러 주세요.",
    "edge": "테이블 끝에 너무 가깝습니다. 다른 곳을 보고 로키라고 불러 주세요.",
    "fixed": "정해진 자리에 내려놓을까요?",
    "origin": "원래 자리에 내려놓을까요?",
    "placed": "내려놓았습니다.",
    "place_no": "그곳에는 내려놓을 수 없습니다. 다른 곳을 보고 로키라고 불러 주세요.",
    "pick_no": "집지 못했습니다. 다시 하려면 로키라고 불러 주세요.",
    "operator": "로봇 작업이 멈췄습니다. 화면과 로봇을 확인해 주세요.",
    "yes_or_no": "응이나 아니요로 답해 주세요.",
    "late": "시간이 지나서 보내지 않았습니다. 다시 말해 주세요.",
    "sent": "명령을 보냈습니다.",
    "off": "팀 로봇 작업 프로그램이 꺼져 있어 보내지 못했습니다.",
    "cut_end": "물체가 잘려 있어 고를 수 없습니다. 다른 물체를 말해 주세요.",
    "cancelled": "취소했습니다.",
    "home": "대기 자세로 갑니다.",
    "home_end": "대기 자세로 돌아왔습니다.",
    "busy": "로봇이 움직이는 중입니다.",
    "no_camera": "로봇 카메라 사진이 오지 않습니다. 카메라를 다시 켜 주세요.",
    "refused": "보러 가지 못했습니다. 화면을 확인해 주세요.",
}


class GazeDialog:
    def __init__(self, request, say, send_team, wake, clock=time.time, launch=None):
        """request(동작, number, direction, heard): 시선 프로그램에 보내기. say(문장): 말하기.
        send_team(문장): 로봇 작업에 넘기고 받는 곳이 있었는지 돌려받기. wake(): 호출어 없이 이어서 듣기
        launch(): 시선 화면을 켜 달라고 부탁하고 들어 줄 프로그램이 있는지 돌려받기"""
        self.request, self.say, self.send_team = request, say, send_team
        self.wake, self.clock, self.launch = wake, clock, launch
        self.lock = threading.RLock()
        self.status, self.seen = None, 0.0
        self.pending, self.pending_at = "", 0.0       # 확인이 끝나면 보낼 명령
        self.what_until = 0.0                         # "무엇을 할까요?" 하고 물은 뒤 답을 기다리는 때
        self.result_id, self.mine = None, False       # mine: 말로 시작한 확인인지
        self.asked, self.greeted, self.told_off = None, False, -OFF_SECONDS
        self.stops = 0                                # "멈춰" 가 이어서 들린 횟수
        self.redo_at, self.puzzled = None, False      # 물체를 바꾸라고 한 뒤 다시 물을 때, "다시 말해 주세요" 를 했는지
        self.setup_at, self.starting = -SETUP_GAP_SECONDS, False     # 설정 물음에 답한 때, 답이 "아니요"라 대기 자세로 가며 시작하는지
        self.really = None                            # 한 번 더 묻는 중: (press나 pick, 명령, 언제까지)
        self.task, self.task_seen = None, -TASK_ALIVE_SECONDS      # 오케스트레이터의 상태
        self.doing = None                             # 결과를 기다리는 일: (PICK_HOLD나 PLACE_HELD, 보내기 전의 발화 번호, 보낸 때)
        self.held_before, self.ask_held_at = False, 0.0            # 들고 있는 것을 이미 알렸는지, 다음에 다시 물을 때
        self.placing = False                          # True: 내려놓을 곳을 묻는 중, "left": 그 질문을 그만두라고 했다
        self.events = queue.Queue()

    def start(self):
        threading.Thread(target=self._run, name="gaze_dialog", daemon=True).start()

    def _run(self):
        while True:
            try:
                job = self.events.get(timeout=1.0)
            except queue.Empty:
                job = self.tick
            try:
                job()
            except Exception as error:
                log.exception("시선 대화 처리 실패: %s", error)

    def run_waiting(self):
        """기다리는 일을 지금 모두 하기 (시험용)"""
        while not self.events.empty():
            self.events.get()()

    @property
    def active(self):
        return self.status is not None and self.clock() - self.seen < GAZE_ALIVE_SECONDS

    @property
    def stage(self):
        return self.status["stage"] if self.active else "off"

    # 로봇 작업(오케스트레이터)에서 온 상태
    def on_task(self, task):
        """task: state, holding, action, error, utterance"""
        self.events.put(lambda: self._task(task))

    @property
    def holding(self):
        """로봇이 물건을 든 채로 다음 말을 기다리는지. 이상이 생겨 멈춘 채로 들고 있으면(NEED_OPERATOR) 아니다"""
        return self.task is not None and self.clock() - self.task_seen < TASK_ALIVE_SECONDS \
            and self.task["holding"] and self.task["state"] == "WATCHING_IDLE" and self.doing is None

    def _task(self, new):
        with self.lock:
            self.task, self.task_seen = new, self.clock()
            if new["state"] in ("PRE_CHECK", "EXECUTING", "RETRY"):
                return
            if self.doing is not None:
                kind, before, sent = self.doing
                if new["utterance"] == before and self.clock() - sent < TASK_ALIVE_SECONDS:
                    return                            # 아직 받지 않았다
                self.doing = None
                if new["state"] == "NEED_OPERATOR":
                    self.say(SAY["operator"])
                elif kind == "PICK_HOLD" and not new["holding"]:
                    self.say(SAY["pick_no"])
                elif kind == "PLACE_HELD" and not new["holding"]:
                    self.say(SAY["placed"])
                elif kind == "PLACE_HELD":
                    self._ask_held("place_no")
            if self.holding and not self.held_before:
                self._ask_held("held")
            self.held_before = self.holding

    def _ask_held(self, words="held_again"):
        """들고 있는 물건을 어떻게 할지 묻기"""
        self.held_before, self.puzzled, self.ask_held_at = True, False, self.clock() + HELD_AGAIN_SECONDS
        self.say(SAY[words])
        self.wake()

    def tick(self):
        """1초마다: 물건을 든 채로 오래 답이 없으면 다시 묻는다."""
        with self.lock:
            if not self.holding or self.clock() < self.ask_held_at or self.stage in ("moving", "masking"):
                return
            if self.stage == "point":
                self.asked, self.redo_at, self.ask_held_at = None, None, self.clock() + HELD_AGAIN_SECONDS
                self._ask_point(self.status)
                return
            self.really = None
            self._ask_held()

    def _held(self, text, heard):
        """물건을 들고 있을 때 한 말. 여기서 모두 처리한다."""
        kind, asking = words.put_answer(text), self.stage == "point"
        look = words.split_look(text)[0]
        self.ask_held_at = self.clock() + HELD_AGAIN_SECONDS
        if kind == "cancel" and asking:
            self.request("CANCEL", heard=heard)
        elif kind in ("fixed", "origin", "cancel"):
            if asking:
                self.placing = "left"                 # 점을 묻던 것은 그만두고 다른 질문을 한다
                self.request("CANCEL", heard=heard)
            self._send(words.PUT["fixed" if kind == "fixed" else "origin"])
        elif kind == "here" or look and not kind:
            self._look_place(heard)
        elif kind == "other":
            self.say(SAY["where"])
            self.wake()
        elif not self.puzzled:
            self.puzzled = True
            self.say(SAY["again" if asking else "held_again"])
            self.wake()
        return True

    def _look_place(self, heard):
        if self.stage not in ("idle", "point"):
            self.say(SAY["closed" if self.stage == "off" else "busy"])
            return
        with self.lock:
            self._forget()
            self.mine, self.placing, self.asked, self.redo_at = True, True, None, self.clock()
        self.request("LOOK_PLACE", heard=heard)

    def _ask_point(self, new):
        about, redo = (new["count"], new["problem"]), self.redo_at is not None and self.clock() > self.redo_at
        if about == self.asked and not redo:
            return
        self.asked, self.redo_at, self.puzzled = about, None, False
        self.say(SAY["point"] if new["count"] else SAY.get(new["problem"], SAY["out_of_view"]))
        self.wake()

    def _point_answer(self, text, heard, short_yes):
        """ "여기에 내려놓을까요?"의 답이면 처리하고 True"""
        kind, value = words.point_answer(text, short_yes)
        if not kind:
            return False
        self.ask_held_at = self.clock() + HELD_AGAIN_SECONDS
        if kind == "yes":
            self.request("YES", heard=heard)
        elif kind == "way":
            self.redo_at = self.clock() + 0.4
            self.request("DIRECTION", direction=value, heard=heard)
        elif kind == "cancel":
            self.request("CANCEL", heard=heard)
        else:
            self.say(SAY["point_other"])
            self.wake()
        return True

    # 시선 프로그램에서 온 상태
    def on_status(self, status):
        self.events.put(lambda: self._status(status))

    def _status(self, new):
        with self.lock:
            if new["stage"] == "setup" and self.clock() - self.setup_at < SETUP_GAP_SECONDS:
                return
            fresh = not self.active
            old = {} if fresh else self.status
            self.status, self.seen = new, self.clock()
            if fresh:
                self.result_id, self.greeted, self.asked = new["result_id"], False, None
                self._forget()
            if new["stage"] not in ("idle", "point"):                # 그새 다른 일을 시작했다
                self.really = None
            if new["result_id"] != self.result_id:
                self.result_id = new["result_id"]
                self._result(new["result"])
            stage = new["stage"]
            if stage == "idle" and not self.greeted:
                self.greeted = True
                self.say(SAY["ready"])
            if stage == "moving" and self.starting:
                self.say(SAY["home"])
            if stage in ("moving", "idle", "setup"):
                self.starting = False
            if stage != old.get("stage"):
                self.asked = None
                if stage == "setup":
                    self._ask_setup()
                if stage == "stopped" or stage in ("cut", "keyboard") and self.mine:
                    self.say(SAY[stage])
                    self.wake()
            if stage == "ask" and self.mine:
                self._ask(new)
            if stage == "point" and self.placing is True:
                self._ask_point(new)

    def _ask(self, new):
        about = (new["number"], new["count"], new["problem"])
        redo = self.redo_at is not None and self.clock() > self.redo_at
        if about == self.asked and not redo:
            return
        before, self.asked, self.redo_at, self.puzzled = self.asked, about, None, False
        if not new["count"]:
            log.info("고를 물체가 없음: %s", new["note"] or "이유 없음")
            self.say(SAY["sam" if new["problem"] == "segment_failed" else "none"])
        elif before and new["problem"] in ("no_number", "no_neighbor", "cut"):      # 바꾸거나 정하지 못함
            self.say(SAY[{"no_number": "number", "no_neighbor": "way", "cut": "cut_end"}[new["problem"]]])
        elif new["number"]:
            self.say(f"{new['number']}번, {ASK}" if new["count"] > 1 else ASK)
        self.wake()

    def _ask_setup(self):
        self.puzzled = False
        self.say(SAY["setup"])
        self.wake()

    def _setup(self, text):
        """설정할 것이 있는지 물었을 때의 답"""
        kind = words.setup_answer(text)
        with self.lock:
            if kind:
                self.status, self.setup_at, self.starting = None, self.clock(), kind == "no"      # 같은 답을 두 번 보내지 않는다
        if kind:
            self.request({"map": "SETUP_MAP", "eyes": "SETUP_GAZE", "no": "SETUP_SKIP"}[kind])
            self.say(SAY["start" if kind == "no" else "setup_" + kind])
        elif not self.puzzled:
            self.puzzled = True
            self.say(SAY["setup_again"])
            self.wake()
        return True

    def _result(self, result):
        mine, self.mine = self.mine, False
        placing, self.placing = self.placing, False
        if placing == "left":
            return
        if placing:
            if result == "confirmed":                 # "여기에 내려놓을까요?"가 마지막 확인이다
                if self.holding:
                    self._send_now(words.PUT["here"])
                else:
                    self.say(SAY["off"])
            elif self.holding and result != "cancelled":
                self._ask_held("no_camera" if result == "no_camera" else "where")
            elif self.holding:
                self._ask_held()
        elif result == "confirmed" and self.pending and self.clock() - self.pending_at < GAZE_COMMAND_SECONDS:
            command = self.pending
            self._forget()
            self.what_until = self.clock() + GAZE_HELD_SECONDS
            self._send(command)
        elif result == "confirmed" and mine:
            self._forget()
            self.what_until = self.clock() + GAZE_HELD_SECONDS
            self.say(SAY["what"])
            self.wake()
        else:
            self._forget()
            if mine:
                self.say(SAY[{"cancelled": "cancelled", "no_camera": "no_camera", "home": "home_end"}.get(result, "refused")])

    @property
    def question(self):
        """한 번 더 묻는 중이면 press, pick, fixed, origin. 물건을 들고 다음 말을 기다리면 held (화면용)"""
        really = self.really
        return really[0] if really and self.clock() < really[2] else "held" if self.holding and self.stage in ("idle", "off") else ""

    def _send(self, command):
        """눌러줘와 집어줘는 한 번 더 묻고, 나머지는 바로 보낸다."""
        kind, now = next((k for k in ("fixed", "origin") if command == words.PUT[k]), "") or words.really(command), self.clock()
        if not kind:
            self._send_now(command)
            return
        # 고른 물건은 오케스트레이터가 30초만 쓰므로, 고른 뒤라면 그 안에 끝나게 한다
        self.really, self.puzzled = (kind, command, self.what_until + 3 if now < self.what_until else now + REALLY_SECONDS), False
        self.say(SAY[kind])
        self.wake()

    def _really(self, text, short_yes):
        """한 번 더 물은 것의 답이면 처리하고 True. 다른 명령이나 "로키"면 묻던 것을 버리고 False"""
        with self.lock:
            if self.really is None:
                return False
            kind, command, until = self.really
            answer, late = words.really_answer(text, kind, short_yes), self.clock() > until
            other = late or words.commands(text) or kind in ("fixed", "origin") and words.put_answer(text) or words.is_hello(text) or words.split_look(text)[0] or words.is_home(text)
            if answer or other:
                self.really = None
            if answer == "no":
                self._forget()
        if answer == "no" and self.holding:
            self._ask_held()
        elif answer == "no":
            self.say(SAY["cancelled"])
        elif answer:
            self.say(SAY["late"]) if late else self.events.put(lambda: self._send_now(command))
        elif other:
            return False
        elif not self.puzzled:                        # 잡음에 자꾸 대답하지 않게 한 번만
            self.puzzled = True
            self.say(SAY["yes_or_no"])
            self.wake()
        return True

    def _direct(self, text):
        """시선으로 고르지 않고 한 말. 한 번 더 물을 명령이면 붙잡는다."""
        if not words.really(text):
            return False
        self.events.put(lambda: self._send(text))
        return True

    def _send_now(self, command):
        self.what_until = 0.0
        kind = "PLACE_HELD" if command in words.PUT.values() else "PICK_HOLD" if words.really(command) == "pick" else ""
        if kind and self.task is not None and self.clock() - self.task_seen < TASK_ALIVE_SECONDS:
            self.doing = kind, self.task["utterance"], self.clock()
        good = self.send_team(command)
        if not good:
            self.doing = None
        log.info("확인한 물건에 시킴: %s (%s)", command, "넘김" if good else "받는 곳이 없음")
        self.say(SAY["sent" if good else "off"])

    def _forget(self):
        self.pending, self.what_until, self.really = "", 0.0, None

    def _keep(self, command):
        self.pending, self.pending_at = command, self.clock()
        log.info("확인이 끝나면 보낼 명령: %s", command)

    # 사람의 말
    def hello(self):
        """호출어 "헬로 로키". 앱이 받으면 "setup" 상태가 되고, 그때 설정할 것이 있는지 묻는다."""
        if self.stage == "setup":                     # 답을 듣지 못하고 다시 불렀다
            self._ask_setup()
        if self.active or self.launch is not None and self.launch():
            return
        with self.lock:
            if self.clock() - self.told_off < OFF_SECONDS:
                return
            self.told_off = self.clock()
        self.say(SAY["closed"])

    def called(self, text):
        """지금 "로키" 나 "대기 자세" 를 받을 수 있고, 말이 그것으로 시작하는지"""
        return self.stage in ("idle", "ask", "stopped", "point") and (words.split_look(text)[0] or text.startswith("대기") or words.is_home(text))

    def urgent(self, text, free=""):
        """말하는 도중의 글자에서 멈추라는 말을 찾으면 바로 보낸다."""
        sure = words.sure_stop(text, free) if self.stage == "moving" else ""
        self.stops = self.stops + 1 if sure else 0
        if sure == "both" or self.stops >= STOP_FRAMES:
            log.info("멈추라는 말로 들음: %s (모든 말: %s)", text, free)
            self.stops = 0
            self._stop()
            return True
        return False

    def _stop(self):
        with self.lock:
            self._forget()
        log.warning("말로 로봇 정지를 요청함")
        self.request("STOP")

    def quick(self, text, heard, free=None):
        """이 컴퓨터 안에서 알아들은 짧은 말. 처리했으면 True 이고, 그 소리는 밖으로 보내지 않는다.

        free: 같은 소리를 실시간 글자(Vosk)가 들은 것. 둘이 다르면 처리하지 않고 Whisper 에 맡긴다."""
        text = text.strip()
        if self.really is not None:
            heard_too = set("응네예음그맞") & set(text if free is None else free)
            if not words.sure(text, text if free is None else free):
                return False
            answer = words.really_answer(text, self.really[0], bool(heard_too))
            if answer == "no" or answer and heard_too:
                return self._really(text, True)
        if not self.active or not words.sure(text, text if free is None else free):
            return False
        stage = self.stage
        if stage == "point" and self._point_answer(text, heard, bool(set("응네예그") & set(text if free is None else free))):
            return True
        if self.holding and stage in ("idle", "point"):
            return words.split_look(text)[0] and self._held(text, heard)
        if stage == "setup":                          # 로봇이 움직이는 답이므로 두 방법 모두 "아니"로 들었을 때만
            return words.setup_answer(text) == "no" and bool(set("아니") & set(text if free is None else free)) and self._setup(text)
        if words.is_hello(text):
            self.events.put(lambda: self.say(SAY["ready"]) if self.stage == "idle" else None)
            return True
        if words.is_stop(text):                       # 말하는 도중에 urgent 가 이미 살펴봤다
            return False
        if words.is_home(text):
            return self._home(heard)
        look, rest = words.split_look(text)
        if look and not rest:
            return self._look(heard)
        if stage in ("ask", "cut"):
            kind, value = words.find_answer(text)
            return self._answer(kind, value, heard) if kind else False
        return stage == "masking" and words.find_answer(text)[0] == "cancel" and self._answer("cancel", None, heard)

    def sentence(self, text, heard, quick_text=""):
        """Whisper 가 알아들은 문장. 시선 대화에서 처리했으면 True"""
        if self._really(text, words.find_answer(quick_text, True)[0] == "yes"):      # "응"은 두 방법 모두 그렇게 들었을 때만
            return True
        if self.stage == "point" and self._point_answer(text, heard, words.find_answer(quick_text, True)[0] == "yes"):
            return True
        if self.holding and self.stage in ("idle", "off", "point") and not words.is_hello(text):
            return self._held(text, heard)
        if not self.active:
            if words.is_hello(text):
                self.hello()
                return True
            return self._direct(text)
        stage = self.stage
        if words.is_hello(text):
            return True
        if stage == "setup":
            return self._setup(text)
        if stage == "moving" and words.is_stop(text):
            self._stop()
            return True
        if stage == "idle" and self.clock() < self.what_until:
            text = words.what_answer(text) or text    # "집기요" → "이거 집어줘"
        command = words.team_command(text)
        look, rest = words.split_look(text)
        if words.is_home(rest):                       # "대기 자세로 돌아가", "로키, 대기 자세로"
            return self._home(heard)
        if look:
            if rest and not command and stage != "ask":
                log.info("로키 다음 말을 알아듣지 못함: %s", rest)
            return self._look(heard, command)
        if stage in ("ask", "cut"):
            both = words.find_answer(quick_text, True)[0] == "yes"        # "네" 는 두 방법 모두 그렇게 들었을 때만
            kind, value = words.find_answer(text, both)
            if command:
                self._keep(command)
            if kind:
                return self._answer(kind, value, heard)
            if command:
                self.events.put(self._ask_again)
            elif not self.puzzled:                    # 잡음에 자꾸 대답하지 않게 물음마다 한 번만
                self.puzzled = True
                self.say(SAY["again"])
            return True
        if command and stage in ("moving", "masking", "keyboard", "stopped"):
            self._keep(command)                       # 확인이 끝난 다음에 보낸다
            return True
        if command and stage == "idle" and self.clock() < self.what_until:
            self.events.put(lambda: self._send(command))
            return True
        return stage in ("moving", "masking", "keyboard", "stopped") or self._direct(text)

    def _ask_again(self):
        with self.lock:
            if self.stage in ("ask", "cut"):
                number = self.status["number"]
                self.say(SAY["cut"] if self.stage == "cut" else f"{number}번, {ASK}" if number and self.status["count"] > 1
                         else ASK if number else SAY["none"])
                self.wake()

    def _home(self, heard):
        if self.stage == "keyboard":
            self.say(SAY["keyboard"])
        elif self.stage not in ("idle", "masking", "ask", "cut", "stopped"):
            self.say(SAY["busy"])
        else:
            with self.lock:
                self._forget()
                self.mine = True
            self.request("HOME", heard=heard)
            self.say(SAY["home"])
        return True

    def _look(self, heard, command=""):
        if self.stage not in ("idle", "ask"):
            log.info("지금은 보러 갈 수 없음 (%s)", self.stage)
            return True
        with self.lock:
            self._forget()
            if command:
                self._keep(command)
            self.mine, self.asked, self.redo_at = True, None, None
        self.request("LOOK", heard=heard)
        self.say(SAY["look"])
        self.wake()
        return True

    def _answer(self, kind, value, heard):
        stage = self.stage
        self.mine = True
        if stage == "cut":
            action = {"yes": "YES", "no": "KEEP", "cancel": "CANCEL"}.get(kind)
            if action:
                self.request(action, heard=heard)
            return True
        if kind == "no":
            self.say(SAY["other"])
            self.wake()
        elif kind == "number" or kind == "yes" and value not in (None, self.status["number"]):
            self.redo_at = self.clock() + 0.4
            self.request("NUMBER", number=value, heard=heard)
        elif kind == "way":
            self.redo_at = self.clock() + 0.4
            self.request("DIRECTION", direction=value, heard=heard)
        else:
            if kind == "cancel":
                with self.lock:
                    self._forget()
            self.request("YES" if kind == "yes" else "CANCEL", heard=heard)
        return True
