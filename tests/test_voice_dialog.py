"""시선 대화 검증: 말 → 물어보기 → 확정 → `/voice/events`. 마이크, OpenAI, 실제 로봇은 쓰지 않는다."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from cobot2_orchestrator.dialog_listener import DialogListener, FRAME, FRAME_S, frames, QuickWords, Recorder
from cobot2_orchestrator.gaze_dialog import ASK, GazeDialog, SAY
from cobot2_orchestrator.gaze_words import commands, find_answer, is_home, is_stop, split_end, split_look, sure, team_command, to_team
from cobot2_orchestrator.speaker import file_name, Speaker
from test_gaze_robot import robot  # noqa: F401  가짜 팔을 끼운 작업 실행기

SRC = Path(__file__).resolve().parents[1] / "src/cobot2_orchestrator/cobot2_orchestrator"
PURE = ("gaze_dialog", "gaze_words", "dialog_listener", "speaker", "make_speech")


# ------------------------------------------------------------------ 구조 ---
def test_layers():
    for name in PURE:
        text = (SRC / f"{name}.py").read_text(encoding="utf-8")
        for bad in ("/dev/shm", "/home/", ".venv", "sys.path", "ExecuteTask", "ManualMove", "emergency_stop\"", "sk-"):
            assert bad not in text, f"{name}: {bad}"
        assert "subprocess" not in text
        tree = ast.parse(text)
        roots = {n.name.split(".")[0] for x in ast.walk(tree) if isinstance(x, ast.Import) for n in x.names}
        roots |= {(x.module or "").split(".")[0] for x in ast.walk(tree) if isinstance(x, ast.ImportFrom)}
        assert not roots & {"rclpy", "cobot2_msgs", "std_msgs", "PyQt5", "cobot2_gaze"}, name


# ------------------------------------------------------------------ 대화 ---


class World:
    def __init__(self, team=True):
        self.now, self.sent, self.said, self.team, self.woken = 100.0, [], [], [], 0
        self.dialog = GazeDialog(
            lambda action, number=0, direction="", heard=None: self.sent.append((action, number or direction or None)),
            self.said.append, lambda text: (self.team.append(text), team)[1],
            self.wake, clock=lambda: self.now)
        self.id = 0

    def wake(self):
        self.woken += 1

    def status(self, stage, number=0, count=0, problem="", result=None):
        if result:
            self.id += 1
            self.result = result
        self.now += 0.5
        self.dialog.on_status(dict(stage=stage, number=number, count=count, problem=problem, note="",
                                   result_id=self.id, result=getattr(self, "result", "")))
        self.dialog.run_waiting()

    def quick(self, text):
        done = self.dialog.quick(text, self.now)
        self.dialog.run_waiting()
        return done

    def sentence(self, text, quick=""):
        done = self.dialog.sentence(text, self.now, quick)
        self.dialog.run_waiting()
        return done

    def asking(self, *command):
        self.status("idle")
        assert self.sentence(*command) if command else self.quick("로 키")
        self.status("moving")
        self.status("masking")
        self.said.clear()
        self.status("ask", 1, 3)
        self.sent.clear()


def test_hello_says_when_the_gaze_window_is_closed():
    world = World()
    world.dialog.hello()
    world.dialog.hello()
    assert world.said == [SAY["closed"]]
    world.status("start")
    world.status("idle")
    world.dialog.hello()
    assert world.said[1:] == [SAY["ready"]]


def pressing(text="눌러줘"):
    """물건을 고른 뒤 "눌러줘"라고 해서 한 번 더 묻는 때"""
    world = World()
    world.asking()
    world.quick("맞아")
    world.status("idle", result="confirmed")
    assert world.sentence(text) and world.team == []
    world.said.clear()
    return world


@pytest.mark.parametrize("text, kind, command", [("눌러줘", "press", "이거 눌러줘"), ("눌러 주세요", "press", "이거 눌러 주세요"), ("집어줘", "pick", "이거 집어줘"), ("이거 집어 주세요", "pick", "이거 집어 주세요")])
def test_press_and_pick_are_asked_once_more(text, kind, command):
    world = World()
    world.asking("로키, " + text)                                      # 부르면서 미리 말한 명령도 똑같이 묻는다
    world.quick("맞아")
    world.said.clear()
    world.status("idle", result="confirmed")
    assert world.said == [SAY[kind]] and world.team == [] and world.dialog.question == kind
    assert world.quick("응") and world.team == [command] and world.said[1:] == [SAY["sent"]] and not world.dialog.question
    assert not world.quick("응") and world.team == [command]           # 한 번만 보낸다
    from cobot2_orchestrator.voice_parser import parse_utterance
    events = parse_utterance(command, utterance_id=1)
    assert [e.canonical for e in events] == ["THIS", dict(press="PRESS", pick="PICK_HOLD")[kind], "END"]


@pytest.mark.parametrize("answer", ["아니", "아니요.", "취소", "누르지 마", "안 눌러", "멈춰", "안 할래"])
def test_no_to_the_second_question_sends_nothing(answer):
    world = pressing()
    assert world.sentence(answer) and world.said == [SAY["cancelled"]] and world.team == []
    world.sentence("응", "응")
    assert world.team == []


def test_other_words_at_the_second_question():
    world = pressing()
    assert not world.dialog.quick("응", world.now, "저거")              # 다른 말을 억지로 "응"으로 들은 것
    assert world.sentence("네.", "") and world.sentence("안녕하세요") and world.said == [SAY["yes_or_no"]] and world.team == []
    assert world.sentence("눌러줘") and world.team == [] and world.said[-1] == SAY["press"]      # 같은 말만 되풀이하면 다시 묻는다
    assert world.sentence("응, 눌러줘") and world.team == ["이거 눌러줘"]
    world = pressing()
    assert world.sentence("아니 옮겨줘") and world.team == ["이거 아니 옮겨줘"]      # 다른 명령으로 바꿈
    world = pressing()
    assert world.quick("로 키") and world.sent[-1][0] == "LOOK" and not world.dialog.question
    world.quick("응")
    assert world.team == []
    world = pressing()
    world.now += 40
    world.dialog.seen = world.now
    assert world.sentence("응", "응") and world.said == [SAY["late"]] and world.team == []


@pytest.mark.parametrize("stage", ["", "idle"])
def test_press_without_choosing_is_also_asked(stage):
    world = World()
    if stage:
        world.status(stage)
    world.said.clear()
    assert world.sentence("버튼 눌러줘") and world.team == [] and world.said == [SAY["press"]]
    assert world.sentence("맞아") and world.team == ["버튼 눌러줘"]
    assert not world.sentence("해머 가져다줘")                           # 나머지 명령은 전처럼 바로 간다


# ------------------------------------------------- 집은 다음 ---
class Holding(World):
    """오케스트레이터까지 흉내 낸다. 물건을 골라 "집어줘"라고 해서 로봇이 들고 있는 때부터 시작한다."""

    def __init__(self, picked=True):
        super().__init__()
        self.uid = 7
        self.orch("WATCHING_IDLE", False)
        self.asking()
        self.quick("맞아")
        self.status("idle", result="confirmed")
        assert self.said[-1] == SAY["what"] == "골랐습니다. 집을까요, 누를까요?"
        assert self.sentence("집기요") and self.said[-1] == SAY["pick"] and self.sentence("응", "응") and self.team == ["이거 집어줘"]
        self.said.clear()
        self.orch("WATCHING_IDLE", False)                               # 아직 받기 전의 소식
        self.uid += 1
        self.orch("PRE_CHECK", False)
        self.orch("EXECUTING", True)
        assert self.said == [] and not self.dialog.holding
        self.orch("WATCHING_IDLE", picked, "" if picked else "GRASP_MISSED")
        self.team.clear()
        self.sent.clear()

    def orch(self, state, holding, error=""):
        self.dialog.on_task(dict(state=state, holding=holding, action="", error=error, utterance=self.uid))
        self.dialog.run_waiting()

    def later(self, seconds):
        self.now += seconds
        self.dialog.seen = self.dialog.task_seen = self.now
        self.dialog.tick()

    def pointing(self, **problem):
        assert self.sentence("로키") and self.sent == [("LOOK_PLACE", None)]
        self.said.clear()
        self.sent.clear()
        self.status("point", 0, 0 if problem else 1, **problem)
        self.orch("WATCHING_IDLE", True)


def test_after_picking_asks_where_to_put_it_and_never_gives_up():
    world = Holding()
    assert world.said == [SAY["held"]] and world.dialog.question == "held" and world.woken
    world.orch("WATCHING_IDLE", True)
    world.later(20)
    assert len(world.said) == 1
    for n in range(2, 5):                                               # 답이 없으면 계속 들고 다시 묻는다
        world.later(31)
        assert len(world.said) == n and world.said[-1] == SAY["held_again"]
    assert world.team == [] and world.sent == []
    world = Holding(picked=False)
    assert world.said == [SAY["pick_no"]] and not world.dialog.question
    world.later(40)
    assert len(world.said) == 1


@pytest.mark.parametrize("text", ["여기에 내려줘", "저기에 놔줘", "로키", "로키, 여기", "이쪽에다 내려놔"])
def test_look_at_the_place_then_yes(text):
    world = Holding()
    assert world.sentence(text) and world.sent == [("LOOK_PLACE", None)] and world.team == []
    world.said.clear()
    world.status("point", 0, 1)
    assert world.said == [SAY["point"]]
    assert world.sentence("왼쪽으로 조금 옮겨줘") and world.sent[-1] == ("DIRECTION", "left")
    world.status("point", 0, 1)
    world.status("point", 0, 1)
    assert world.said == [SAY["point"]] * 2 and world.team == []        # 옮긴 다음 다시 묻는다
    assert world.quick("맞아") and world.sent[-1] == ("YES", None) and world.team == []
    world.status("idle", result="confirmed")
    assert world.team == ["본 곳에 내려놔"] and not world.dialog.holding
    world.uid += 1
    world.orch("EXECUTING", True)
    world.orch("WATCHING_IDLE", False)
    assert world.said[-1] == SAY["placed"] and not world.dialog.question


def test_other_answers_at_the_point():
    for text in ("네", "응, 여기에 내려놔", "내려놔", "여기 맞아"):
        world = Holding()
        world.pointing()
        assert world.sentence(text, text) and world.sent == [("YES", None)], text
    world = Holding()
    world.pointing()
    assert world.sentence("네", "") and world.sent == []                 # 짧은 "네"는 두 방법 모두 들어야 한다
    for text, said in (("아니", "point_other"), ("음 글쎄", "again"), ("다른 곳에", "where")):
        world = Holding()
        world.pointing()
        assert world.sentence(text) and world.said[-1] == SAY[said] and world.sent == [] and world.team == [], text
    world = Holding()
    world.pointing()
    assert world.sentence("취소") and world.sent == [("CANCEL", None)]
    world.status("idle", result="cancelled")
    assert world.said[-1] == SAY["held_again"] and world.team == []
    world = Holding()                                                   # 점 대신 정해진 자리로 바꾸기
    world.pointing()
    assert world.sentence("그냥 정해진 자리에 놔줘") and world.sent == [("CANCEL", None)] and world.said[-1] == SAY["fixed"]
    world.status("point", 0, 1)
    world.status("idle", result="cancelled")
    assert world.said[-1] == SAY["fixed"] and world.sentence("응", "응") and world.team == ["정해진 자리에 내려놔"]
    world = Holding()
    world.pointing(problem="not_free")
    assert world.said == [SAY["not_free"]]
    world.later(31)
    assert world.said == [SAY["not_free"]] * 2


@pytest.mark.parametrize("text, kind, command", [
    ("정해진 자리에 놓아줘", "fixed", "정해진 자리에 내려놔"), ("원래 자리에 내려놔", "origin", "원래 자리에 내려놔"), ("제자리에", "origin", "원래 자리에 내려놔"),
    ("취소", "origin", "원래 자리에 내려놔")])
def test_put_down_without_looking_is_asked_once_more(text, kind, command):
    from cobot2_orchestrator.voice_parser import parse_utterance
    world = Holding()
    assert world.sentence(text) and world.said[-1] == SAY[kind] and world.team == [] and world.dialog.question == kind
    assert world.sentence("아니") and world.said[-1] == SAY["held_again"] and world.team == []
    assert world.sentence(text) and world.quick("응") and world.team == [command]
    events = [e.canonical for e in parse_utterance(command, utterance_id=1)]
    assert events == [dict(fixed="place_default", origin="origin")[kind], "PLACE_HELD", "END"]


def test_words_that_do_nothing_while_holding():
    world = Holding()
    for text in ("이거 눌러줘", "로키 이거 가져다줘", "내려놓지 마", "대기 자세로", "안녕하세요", "멈춰", "환경 설정"):
        world.sentence(text)
    assert world.team == [] and all(a == "LOOK_PLACE" for a, _ in world.sent)
    world = Holding()
    assert world.sentence("다른 곳에 내려줘") and world.said[-1] == SAY["where"] and world.sent == []
    world.sentence("로키")
    world.status("idle", result="refused")
    assert world.said[-1] == SAY["where"]


def test_place_refused_or_stopped():
    world = Holding()
    world.sentence("정해진 자리에")
    world.sentence("응", "응")
    world.uid += 1
    world.orch("EXECUTING", True)
    world.orch("WATCHING_IDLE", True, "PLACE_REJECTED")
    assert world.said[-1] == SAY["place_no"] and world.dialog.holding
    world.sentence("정해진 자리에")
    world.sentence("응", "응")
    world.uid += 1
    world.orch("NEED_OPERATOR", True, "CANCELED")
    n = len(world.said)
    assert world.said[-1] == SAY["operator"] and not world.dialog.holding
    world.later(40)
    assert len(world.said) == n                                          # 사람이 확인할 때까지 묻지도 움직이지도 않는다


def asked():
    """앱이 "헬로 로키"를 받아 설정할 것이 있는지 묻는 때"""
    world, opened = World(), []
    world.dialog.launch = lambda: opened.append(1) or True
    world.dialog.hello()
    assert opened and world.said == []                              # 묻는 말은 앱이 받은 다음에 한다
    world.status("setup")
    world.status("setup")
    assert world.said == [SAY["setup"]] and world.woken == 1
    world.said.clear()
    return world


@pytest.mark.parametrize("text, action, said", [
    ("환경 설정", "SETUP_MAP", "setup_map"), ("환경설정이요.", "SETUP_MAP", "setup_map"), ("맵 설정 해줘", "SETUP_MAP", "setup_map"),
    ("초점 설정", "SETUP_GAZE", "setup_eyes"), ("초첨설정 할게", "SETUP_GAZE", "setup_eyes"), ("눈 보정 다시 해줘", "SETUP_GAZE", "setup_eyes"),
    ("아니", "SETUP_SKIP", "start"), ("아니요.", "SETUP_SKIP", "start"), ("아니오", "SETUP_SKIP", "start"), ("괜찮아", "SETUP_SKIP", "start"), ("안 할래", "SETUP_SKIP", "start")])
def test_setup_question(text, action, said):
    world = asked()
    assert world.sentence(text) and world.sent == [(action, None)] and world.said == [SAY[said]] and world.team == []
    world.now += 0.3
    world.status("setup")                                           # 늦게 온 소식에 다시 묻거나 답하지 않는다
    assert len(world.said) == 1 and not world.dialog.active


def test_unclear_setup_answers_do_nothing():
    world = asked()
    for text in ("네", "이거 옮겨줘", "환경 설정 아니 초점 설정", "환경 설정 안 할게", "안녕하세요"):
        assert world.sentence(text)
    assert world.sent == [] and world.team == [] and world.said == [SAY["setup_again"]]      # 되묻는 것은 한 번만
    assert not world.dialog.quick("아니", world.now, "환경 설정")            # 다른 말을 억지로 "아니"로 들은 것
    assert not world.dialog.quick("맞아", world.now, "맞아") and world.sent == []
    world.dialog.hello()
    assert world.said[1:] == [SAY["setup"]]
    assert world.dialog.quick("아니", world.now, "아니") and world.sent == [("SETUP_SKIP", None)]


def test_starting_after_no_tells_before_the_robot_moves():
    world = asked()
    world.sentence("아니요")
    world.said.clear()
    world.now += 5
    world.status("start")
    world.status("moving")
    assert world.said == [SAY["home"]]
    world.sentence("멈춰")
    assert world.sent[-1] == ("STOP", None)
    world.status("idle")
    assert world.said[1:] == [SAY["ready"]]
    world.status("moving")                                          # 다음 이동부터는 말하지 않는다
    assert len(world.said) == 2
    world = asked()                                                 # 설정을 마치면 앱이 다시 묻는다
    world.sentence("초점 설정")
    world.now += 60
    world.status("setup")
    assert world.said[1:] == [SAY["setup"]]


def test_command_is_sent_only_after_yes():
    world = World()
    world.asking("로키, 이거 옮겨줘")
    assert world.said == [f"1번, {ASK}"] and world.team == []
    world.quick("맞아")
    assert world.sent == [("YES", None)] and world.team == []       # 로봇이 돌아온 다음에 보낸다
    world.status("moving")
    assert world.team == []
    world.status("idle", result="confirmed")
    assert world.team == ["이거 옮겨줘"] and world.said[-1] == SAY["sent"]


def test_command_can_follow_later():
    world = World()
    world.asking()
    world.quick("맞아")
    world.status("moving")
    world.status("idle", result="confirmed")
    assert world.said[-1] == SAY["what"] and world.team == []
    assert world.sentence("눌러줘") and world.team == [] and world.said[-1] == SAY["press"]
    assert world.sentence("응", "응") and world.team == ["이거 눌러줘"]
    assert not world.sentence("이거 옮겨줘")            # 그다음 말은 평소처럼 처리한다


def test_change_the_thing():
    world = World()
    world.asking()
    for said, sent, number in [("왼쪽", ("DIRECTION", "left"), 2), ("삼 번", ("NUMBER", 3), 3), ("아니 오른쪽", ("DIRECTION", "right"), 1)]:
        assert world.quick(said) and world.sent[-1] == sent
        world.status("ask", number, 3)
        assert world.said[-1] == f"{number}번, {ASK}"
    world.quick("아니")
    assert world.said[-1] == SAY["other"]
    world.quick("왼쪽")
    world.status("ask", 1, 3, "no_neighbor")
    assert world.said[-1] == SAY["way"]
    world.quick("왼쪽")
    count = len(world.said)
    world.status("ask", 1, 3, "no_neighbor")       # 같은 대답이라도 다시 알려 준다
    assert len(world.said) == count + 1
    world.sentence("2번 맞아")
    assert world.sent[-1] == ("NUMBER", 2)
    world.status("ask", 2, 3)
    world.sentence("2번 맞아")
    assert world.sent[-1] == ("YES", None)


@pytest.mark.parametrize("result", ["cancelled", "refused", "no_camera"])
def test_nothing_is_sent_without_yes(result):
    world = World()
    world.asking("로키, 이거 옮겨줘")
    world.status("idle", result=result)
    world.status("idle", result="confirmed")        # 나중에 키보드로 확정한 것에 옛 명령을 쓰지 않는다
    assert world.team == []


def test_old_command_is_forgotten():
    world = World()
    world.asking("로키, 이거 옮겨줘")
    for _ in range(200):
        world.status("ask", 1, 3)
    world.status("idle", result="confirmed")
    assert world.team == []


def test_go_back_to_the_waiting_pose():
    world = World()
    world.status("idle")
    assert world.quick("대기 자세") and world.sent == [("HOME", None)] and world.said[-1] == SAY["home"]
    world.status("moving")
    assert world.sentence("대기 자세로 가줘") and len(world.sent) == 1 and world.said[-1] == SAY["busy"]
    world.status("idle", result="home")
    assert world.said[-1] == SAY["home_end"]
    world.asking("로키, 이거 옮겨줘")
    world.sentence("대기 자세로 돌아가.")
    assert world.sent == [("HOME", None)]
    world.status("idle", result="home")
    assert world.team == []
    world.status("keyboard")
    world.sentence("대기 자세")
    assert world.sent == [("HOME", None)] and world.said[-1] == SAY["keyboard"]


def test_home_words():
    for text in ("대기 자세", "대기자세로 돌아가줘.", "대기 자세로 가", "제자리로 돌아가", "로봇 대기 자세로 이동해줘", "원위치", "돌아가"):
        assert is_home(text), text
    for text in ("", "대기 자세가 뭐야?", "제자리에 놔줘", "이거 제자리로 옮겨줘", "집에 돌아가고 싶다", "대기", "가"):
        assert not is_home(text), text
    assert sure("대기 자세", "대기 자세") and not sure("대기 자세", "기분") and not sure("대기 자세", "")


def test_stop_while_moving():
    world = World()
    world.status("idle")
    world.sentence("로키, 이거 옮겨줘")
    world.status("moving")
    assert world.dialog.urgent("멈춰", "넘침") and world.sent[-1] == ("STOP", None)
    world.status("stopped")
    assert world.said[-1] == SAY["stopped"]
    for text in ("맞아", "로 키", "일 번"):
        world.quick(text)
    assert world.sent[-1] == ("STOP", None)
    world.quick("대기 자세로")                    # 멈춘 뒤에는 이 말만 받는다
    assert world.sent[-1] == ("HOME", None)
    world.status("idle", result="confirmed")
    assert world.team == []


def test_noise_does_not_stop_the_robot():
    world = World()
    world.status("moving")
    for text, free in [("멈춰", ""), ("멈춰", ""), ("오 육 정지 멈춰", "어휴 저"), ("멈춰", "저희"), ("멈춰", "저희"), ("위 멈춰", "")] * 3:
        assert not world.dialog.urgent(text, free)
    assert [world.dialog.urgent("멈춰", "") for _ in range(3)] == [False, False, True]
    world.sentence("멈춰.")                    # 바로 듣지 못했으면 Whisper 문장으로라도
    assert [x[0] for x in world.sent] == ["STOP", "STOP"]


def test_dangerous_questions_need_the_keyboard():
    world = World()
    world.status("idle")
    world.quick("로 키")
    world.status("keyboard")
    world.sent.clear()
    for text in ("맞아", "네", "로 키", "왼쪽", "일 번"):
        world.quick(text)
        world.sentence(text, text)
    assert world.sent == [] and world.said.count(SAY["keyboard"]) == 1


def test_short_yes_needs_both():
    world = World()
    world.asking()
    world.sentence("네.")                      # Whisper 는 잡음을 "네" 로 듣기도 한다
    assert world.sent == []
    assert not world.quick("네")
    world.sentence("네.", "네")
    assert world.sent == [("YES", None)]


def test_cut_thing():
    world = World()
    world.asking()
    world.quick("맞아")
    world.status("cut", 1, 3)
    assert world.said[-1] == SAY["cut"]
    world.quick("아니")
    assert world.sent[-1] == ("KEEP", None)


def test_nothing_happens_while_the_program_is_off():
    world = World()
    assert not world.quick("로 키") and not world.sentence("이거 옮겨줘") and not world.sentence("맞아")
    world.status("idle")
    world.now += 10                           # 상태가 끊기면 꺼진 것으로 본다
    assert not world.quick("로 키")
    assert world.sent == []


@pytest.mark.parametrize("quick, free, good", [
    ("맞아", "맞아", True), ("로 키", "록 이", True), ("왼쪽", "", True), ("삼 번", "3번", True),
    ("맞아", "", False), ("맞아", "밥 와", False), ("로 키", "", False), ("로 키", "오늘 점심 로비", False),
    ("이 로 키 그래 맞아 육", "이 물체가 맞나요", False), ("번 로 키 구 이 사", "그건 노트북 옆에 있어", False)])
def test_quick_words_are_checked_twice(quick, free, good):
    assert sure(quick, free) is good


@pytest.mark.parametrize("text", ["이 물체가 맞나요?", "맞나요", "오른쪽 맞아", "고맙습니다", "위로가 필요해", "3번으로 옮겨줘"])
def test_not_an_answer(text):
    assert find_answer(text) == (None, None)


def test_words():
    assert all(split_look(text) == (True, "") for text in ("로킹", "아 로킴", "로켓이야", "로키."))        # 실제로 받아쓴 것
    assert not any(split_look(text)[0] for text in ("로켓을 발사해", "로킹 체어 가져와", "키스", "MBC 뉴스 이덕영입니다."))
    assert split_look("로키산맥")[0] is False and split_look("헬로 로키")[0] is False
    assert team_command("맞아 해머 가져와줘") == "이거 해머 가져와줘"
    assert team_command("저거 치워줘") == "저거 치워줘" and team_command("이거 맞아") == ""
    assert is_stop("멈춰") and not is_stop("정지선")


def test_every_sentence_has_its_own_file():
    from cobot2_orchestrator.make_speech import SENTENCES
    names = [file_name(text) for text in SENTENCES]
    assert len(set(names)) == len(names) and file_name(f"1번, {ASK}") == "1번 이 물체가 맞나요.wav"


def test_says_when_the_photo_could_not_be_separated():
    world = World()
    world.status("idle")
    world.quick("로 키")
    world.status("masking")
    world.status("ask", problem="segment_failed")
    assert world.said[-1] == SAY["sam"]


def test_cut_thing_that_cannot_be_moved():
    world = World()
    world.asking()
    world.quick("맞아")
    world.status("ask", 1, 3, "cut")
    assert world.said[-1] == SAY["cut_end"] and world.team == []


def test_nobody_takes_the_command():
    world = World(team=False)
    world.asking("로키, 이거 옮겨줘")
    world.quick("맞아")
    world.status("idle", result="confirmed")
    assert world.said[-1] == SAY["off"]


# -------------------------------------------------------------------- 말 ---
@pytest.mark.parametrize("text", ["멈춰줘", "이거 멈춰줘", "이거 안 옮겨줘", "이거 안옮겨줘", "이거 못 가져와", "이거 옮기지 마", "이거 가져오지 말아줘",
                                  "두 번째", "맞아 두 번째", "다시 말해줘", "오른쪽으로 이동해줘", "왼쪽 거 줘", "이거 뭐야", "", "안녕하세요"])
def test_not_a_command_for_the_robot(text):
    assert commands(text) == [] and team_command(text) == "" and not to_team(text)


@pytest.mark.parametrize("text, wanted", [("이거 옮겨줘", "PLACE_AT"), ("이거 3번으로 옮겨줘", "PLACE_AT"), ("이거 눌러줘", "PRESS"), ("저거 가져와", "HANDOVER"),
                                          ("저거 집어줘", "PICK_HOLD"), ("해머 가져다줘", "HANDOVER"), ("이거 안으로 옮겨줘", "PLACE_AT")])
def test_commands(text, wanted):
    assert commands(text)[:1] == [wanted] and to_team(text) and team_command(text)


def test_return_command_and_end_word():
    assert to_team("복귀") and team_command("복귀") == ""
    assert split_end("해머 옮겨줘, 스톱") == ("해머 옮겨줘", True) and split_end("이거 옮겨줘") == ("이거 옮겨줘", False)


# ------------------------------------------------------------------ 듣기 ---
class FakeEars:
    """소리 크기로 말소리를 정하고, 짧은 말은 words에 넣어 둔 것을 들은 것으로 한다."""

    def __init__(self):
        self.detector = self.quick = self
        self.words, self.wake, self.resets = ("", ""), False, 0

    def is_speech(self, frame):
        return bool(np.abs(frame.astype(int)).max() > 500)

    def add(self, frame):
        return self.words[0]

    def everything(self):
        return self.words[1]

    def finish(self):
        return self.words

    def woken(self, frame):
        wake, self.wake = self.wake, False
        return wake

    def forget_wake(self):
        self.resets += 1


class Hearing:
    def __init__(self, *texts):
        self.world, self.texts, self.sounds, self.forwarded, self.said = World(), list(texts), [], [], False
        self.listener = DialogListener(None, self.world.dialog, self.transcribe, self.forwarded.append, lambda: self.said, clock=lambda: self.world.now)
        self.world.wake = self.listener.wake
        self.ears = self.listener.ears = FakeEars()

    def transcribe(self, segment):
        self.sounds.append(segment)
        return self.texts.pop(0)

    def say(self, seconds=0.8, loud=9000, quick="", free=None, after=1.6):
        self.ears.words = quick, quick if free is None else free
        for _ in range(frames(seconds)):
            self.listener.hear(np.full(FRAME, loud, np.int16))
        for _ in range(frames(after)):
            self.listener.hear(np.zeros(FRAME, np.int16))
        while not self.listener.jobs.empty():
            self.listener.sentence(*self.listener.jobs.get())
        self.listener.busy.clear()
        self.world.dialog.run_waiting()


def test_nothing_leaves_this_computer_before_the_wake_word():
    h = Hearing()
    h.world.status("idle")
    h.say(quick="맞아 왼쪽", free="점심에 뭐 먹을까")
    h.say(quick="", free="")
    assert h.sounds == [] and h.world.sent == []


def test_short_words_are_done_here():
    h = Hearing()
    h.world.status("idle")
    h.say(quick="로 키")
    assert h.world.sent == [("LOOK", None)] and h.sounds == []
    h.world.status("moving")
    h.world.status("ask", 1, 3)
    h.say(loud=2000, quick="맞아")                      # 멀리서 난 소리
    assert len(h.world.sent) == 1 and h.sounds == []
    h.say(quick="맞아")
    assert h.world.sent[-1] == ("YES", None) and h.sounds == []


def test_call_with_a_command():
    h = Hearing("로키, 이거 옮겨줘", "그건 저기 있어")
    h.world.status("idle")
    h.say(quick="로 키 이 네", free="록 이 이거 옮겨 줘")
    assert h.world.sent == [("LOOK", None)] and len(h.sounds) == 1 and h.sounds[0].wav_bytes[:4] == b"RIFF"
    h = Hearing("그건 저기 있어")
    h.world.status("idle")
    h.say(quick="로 키 이 네", free="그건 저기 있어")       # Whisper가 로키를 듣지 못하면 버린다
    assert h.world.sent == [] and h.forwarded == []


def test_stop_is_sent_while_still_speaking_and_from_far():
    h = Hearing()
    h.world.status("moving")
    h.ears.words = "멈춰", "멈춰"
    h.listener.hear(np.full(FRAME, 1000, np.int16))
    assert h.world.sent == [("STOP", None)]


@pytest.mark.parametrize("text, sent", [("멈춰.", [("STOP", None)]), ("뭐 해", [])])
def test_unclear_stop_is_checked_again(text, sent):
    h = Hearing(text)
    h.world.status("moving")
    h.ears.words = "멈춰", "저희"
    h.listener.hear(np.full(FRAME, 9000, np.int16))
    for _ in range(6):
        h.listener.hear(np.zeros(FRAME, np.int16))
    assert h.world.sent == [] and h.listener.jobs.qsize() == 1
    h.listener.sentence(*h.listener.jobs.get())
    assert h.world.sent == sent and h.forwarded == []


def test_wake_word_session_and_end_word():
    h = Hearing("해머 가져와줘", "이거 옮겨줘, 스톱", "이거 눌러줘")
    h.ears.wake = True
    h.listener.hear(np.zeros(FRAME, np.int16))
    assert h.listener.listening and h.world.said == [SAY["closed"]]
    h.say(after=2.0)
    h.say(loud=2000)                                   # 작은 소리는 보내지 않는다
    h.say(after=2.0)
    h.listener.hear(np.zeros(FRAME, np.int16))
    assert h.forwarded == ["해머 가져와줘", "이거 옮겨줘"] and len(h.sounds) == 2 and not h.listener.listening
    h.say()
    assert len(h.sounds) == 2 and h.ears.resets == 1


def test_own_voice_is_not_heard_and_silence_ends_listening():
    h = Hearing()
    h.world.status("idle")
    h.said = True
    h.say(quick="로 키")
    assert h.world.sent == []
    h.said = False
    h.listener.wake()
    h.say(seconds=0.0, after=61.0)
    assert not h.listener.listening and h.listener.session == 1


def test_wake_is_not_lost_while_a_sentence_is_read():
    h = Hearing()
    h.listener.busy.set()
    h.listener.wake()
    h.listener.hear(np.zeros(FRAME, np.int16))
    assert not h.listener.listening
    h.listener.busy.clear()
    h.listener.hear(np.zeros(FRAME, np.int16))
    assert h.listener.listening


def test_recorder():
    loud, quiet, r = np.full(FRAME, 9000, np.int16), np.zeros(FRAME, np.int16), Recorder()
    assert not any(r.add(quiet, False) for _ in range(50)) and len(r.frames) == frames(0.5)
    assert not any(r.add(loud, True) for _ in range(6))
    done = [r.add(quiet, False) for _ in range(20)]
    assert done.index(True) == frames(1.2) - 1
    assert not r.has_sentence() or len(r.take()) * FRAME_S / FRAME < 3.0


def test_microphone_error_is_retried_and_stopped(monkeypatch):
    from cobot2_orchestrator import dialog_listener as d
    monkeypatch.setattr(d, "RETRY_S", 0.05)
    tries = []

    def broken():
        tries.append(1)
        raise OSError("마이크 없음")
    listener = DialogListener(broken, World().dialog, None, None, lambda: False)
    listener.start()
    time.sleep(0.4)
    listener.stop()
    assert len(tries) > 2 and not any(t.is_alive() for t in listener.threads)


def test_quick_words_clean():
    class R:
        text = '{"text": "로 키 [4]", "partial": "로 [4] 키"}'
        AcceptWaveform = Reset = lambda *_: None
        FinalResult = PartialResult = lambda self: self.text
    q = QuickWords(R(), R())
    assert q.finish() == ["로 키", "로 키"] and q.everything() == "로 키"


def test_speaker_uses_the_file_or_a_chime(tmp_path):
    (tmp_path / file_name(ASK)).write_bytes(b"x")
    played = []
    s = Speaker(tmp_path, play=played.append)
    s.say(ASK)
    s.say("없는 문장")
    assert s.talking()
    end = time.time() + 3
    while len(played) < 2 and time.time() < end:
        time.sleep(0.01)
    assert played == [tmp_path / file_name(ASK), None]


def test_speech_file_round_trip(tmp_path):
    from cobot2_orchestrator.make_speech import save
    from cobot2_orchestrator.speaker import read
    save(tmp_path / "a.wav", np.sin(np.arange(4410) / 10), 44100)
    sound, rate = read(tmp_path / "a.wav")
    assert rate == 44100 and len(sound) == 4410 and 22000 < np.abs(sound).max() < 23500


# ------------------------------------------------------------ 시선 쪽 순서 ---
def test_answers_by_voice_in_the_question():
    from test_gaze_package import ask
    q, found = ask()
    q.hear("YES", 0.1)
    assert q.phase == "finding" and not q.over
    q.result(found, 1.0)
    assert q.state()["stage"] == "ask" and q.state()["number"] == 1 and q.state()["count"] == len(found)
    q.hear("NUMBER", 1.1, number=9)
    assert q.state()["problem"] == "no_number" and q.sel == 0
    q.hear("NUMBER", 1.1, number=2)
    assert q.sel == 1 and q.state()["problem"] == ""
    a, b = (q.view.seen(*x["pixel"]) for x in q.found[:2])
    side = ("right" if a[0] > b[0] else "left") if abs(a[0] - b[0]) > abs(a[1] - b[1]) else ("down" if a[1] > b[1] else "up")
    q.hear("DIRECTION", 1.2, side=side)
    assert q.sel == 0
    q.hear("DIRECTION", 1.2, side=dict(left="right", right="left", up="down", down="up")[side])
    q.hear("DIRECTION", 1.2, side="bad")
    q.movable, q.found[0]["cut"], q.sel = True, True, 0
    q.hear("YES", 1.3)
    assert q.state()["stage"] == "cut"
    q.hear("KEEP", 1.4)
    assert q.phase == "ask" and not q.over
    q.hear("YES", 1.5)
    q.hear("YES", 1.6)
    assert q.request["cmd"] == "whole"
    q.request, q.phase, q.tries = None, "ask", 2
    q.hear("YES", 1.7)
    assert q.state()["problem"] == "cut" and not q.over
    q.sel = 1
    q.found[1]["cut"] = False
    q.hear("YES", 1.8)
    assert q.over and q.answer is q.found[1]
    q, found = ask()
    q.hear("CANCEL", 0.1)
    assert q.over and q.answer is None


# --------------------------------------------------------------- ROS까지 ---
@pytest.fixture
def ros():
    os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    import rclpy
    rclpy.init()
    yield rclpy
    rclpy.try_shutdown()


def gateway(**params):
    from cobot2_orchestrator.voice_gateway_node import VoiceGatewayNode
    from rclpy.parameter import Parameter
    make = VoiceGatewayNode.__bases__[0].__init__

    def init(self, name, **kw):
        make(self, name, parameter_overrides=[Parameter(k, value=v) for k, v in params.items()], **kw)
    VoiceGatewayNode.__bases__[0].__init__ = init
    try:
        return VoiceGatewayNode()
    finally:
        VoiceGatewayNode.__bases__[0].__init__ = make


def test_dialog_is_off_by_default_and_needs_no_microphone(ros):
    node = gateway()
    try:
        assert node._dialog is None and node._listener is None and node._mic_worker is None
    finally:
        node.destroy_node()
    node = gateway(gaze_dialog=True)
    try:
        assert node._dialog is not None and node._listener is None
    finally:
        node.destroy_node()


class Talk:
    """실제 음성 노드, 실제 시선 노드, 실제 작업 실행기(가짜 팔)를 이은 것. 말은 CLI 입력 서비스로 넣는다."""

    def __init__(self, world, back, gaze, node):
        from cobot2_msgs.msg import GazeSelection, GazeStatus, VoiceEvent
        from cobot2_msgs.srv import SubmitUtterance
        self.world, self.back, self.gaze, self.node, self.log, self.stages, self.said = world, back, gaze, node, [], [], []
        n, self.Srv = world["node"], SubmitUtterance
        n.create_subscription(GazeSelection, "/cobot2/gaze_selection", lambda m: m.source == "gaze_confirmed" and self.log.append("selection"), 10)
        n.create_subscription(VoiceEvent, "/voice/events", lambda m: self.log.append(m.canonical), 30)
        n.create_subscription(GazeStatus, "/cobot2/gaze_status", lambda m: self.stages.append((m.stage, m.number, m.result_id, m.result)), 50)
        self.client = n.create_client(SubmitUtterance, "/voice/submit_utterance")
        node._speaker.play = lambda path: None
        say = node._dialog.say
        node._dialog.say = lambda text: (self.said.append(text), say(text))
        assert self.client.wait_for_service(timeout_sec=5.0)

    def say(self, text):
        done = threading.Event()
        future = self.client.call_async(self.Srv.Request(text=text))
        future.add_done_callback(lambda _: done.set())
        assert done.wait(3.0)
        return future.result()

    def wait(self, what, seconds=15.0):
        end = time.time() + seconds
        while not what():
            assert time.time() < end, (self.stages[-5:], self.said, self.log, self.gaze.hint)
            time.sleep(0.02)


@pytest.fixture
def talk(robot):  # noqa: F811
    import cv2
    from cobot2_gaze import gaze_node
    from cobot2_msgs.action import SegmentAll
    from rclpy.action import ActionServer
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import CompressedImage
    from test_gaze_robot import FakeScreen, H, LOOK, Tracker, W
    _, back, world, control, _ = robot
    world["control"] = control

    def segment(handle):
        masks = []
        for left in (180, 280, 400):                                   # 사진 가운데의 물건과 양옆
            m = np.zeros((H, W), np.uint8)
            m[200:280, left:left + 80] = 255
            masks.append(CompressedImage(data=cv2.imencode(".png", m)[1].tobytes()))
        handle.succeed()
        return SegmentAll.Result(success=True, masks=masks)
    server = ActionServer(world["node"], SegmentAll, "/cobot2/segment_all", segment)
    params = [Parameter(k, value=v) for k, v in dict(data_dir=str(world["folder"]), move_robot=True, voice=True, look_config=str(LOOK)).items()]
    keys = []
    gaze, node = gaze_node.GazeNode(Tracker(), FakeScreen(lambda: keys.pop() if keys else -1), parameter_overrides=params), gateway(gaze_dialog=True)
    for n in (gaze, node):
        world["executor"].add_node(n)
    window = threading.Thread(target=gaze_node.run_screen, args=(gaze,), daemon=True)
    t = Talk(world, back, gaze, node)
    t.keys = keys
    window.start()                                                     # 첫 안내("준비됐습니다")를 놓치지 않게 들을 준비를 한 뒤에
    try:
        t.wait(lambda: SAY["ready"] in t.said and t.stages and len(gaze.voice.past) > 40)
        yield t
    finally:
        keys.append(27)
        end = time.time() + 10
        while window.is_alive() and time.time() < end:                 # 질문이나 멈춤 화면이면 Esc가 여러 번 필요하다
            time.sleep(0.8)
            keys.append(27)
        gaze.robot.close()
        for n in (gaze, node):
            world["executor"].remove_node(n)
            n.destroy_node()
        server.destroy()
        assert not window.is_alive()


def test_talk_command_goes_out_only_after_yes_and_return(talk):
    t = talk
    answer = t.say("로키, 이거 옮겨줘")
    assert answer.accepted and answer.event_count == 0
    t.wait(lambda: t.stages[-1][0] == "ask")
    t.wait(lambda: any(ASK in s for s in t.said))
    assert t.log == [] and t.gaze.robot.away
    first = t.stages[-1][1]
    t.say("3번")
    t.wait(lambda: t.stages[-1][1] == 3)
    t.say("9번")
    t.wait(lambda: SAY["number"] in t.said)
    assert first == 1
    t.say("맞아")
    t.wait(lambda: "END" in t.log)
    assert t.log == ["selection", "THIS", "PLACE_AT", "END"]           # 고른 물건이 먼저, 명령이 나중
    assert t.gaze.robot.away and t.gaze.flow is None                   # 이어서 집을 수 있게 본 자리에서 기다린다
    t.wait(lambda: SAY["sent"] in t.said)                              # 명령을 보낸 다음에 말한다
    t.say("대기 자세로")
    t.wait(lambda: np.allclose(t.back.joints, t.gaze.robot.plan.wait, atol=0.5))


@pytest.mark.parametrize("together", [True, False])
def test_talk_goes_through_the_team_orchestrator(talk, together):
    """말 → 시선 확정 → task_orchestrator_node → 집는 자세 계산(가짜) → 작업 실행기까지. 늘 카메라 화소로 재게 한다."""
    from cobot2_msgs.msg import GraspTarget, OrchestratorState
    from cobot2_msgs.srv import EstimateGrasp
    from cobot2_orchestrator.task_orchestrator_node import TaskOrchestratorNode
    from rclpy.callback_groups import ReentrantCallbackGroup
    t, asked, states = talk, [], []

    def estimate(req, res):
        asked.append((req.mode, req.u, req.v))
        res.success, res.target = True, GraspTarget(grasp_ok=True, name="x", width_m=0.04, height_m=0.05)
        res.target.header.frame_id = res.target.grasp_pose.header.frame_id = "base_link"
        p = res.target.grasp_pose.pose
        p.position.x, p.position.z, p.orientation.x, p.orientation.w = 0.45, 0.1, 1.0, 0.0
        return res
    n = t.world["node"]
    n.create_service(EstimateGrasp, "/cobot2/estimate_grasp", estimate, callback_group=ReentrantCallbackGroup())
    n.create_subscription(OrchestratorState, "/cobot2/orchestrator_state", lambda m: states.append((m.last_action, m.message)), 50)
    team = TaskOrchestratorNode()
    t.world["executor"].add_node(team)
    try:
        t.wait(lambda: states)
        t.say("로키, 이거 옮겨줘" if together else "로키")
        t.wait(lambda: t.stages[-1][0] == "ask")
        t.wait(lambda: any(ASK in s for s in t.said))
        assert not asked
        t.say("맞아")
        if not together:
            t.wait(lambda: SAY["what"] in t.said)
            t.say("이거 옮겨줘")
        t.wait(lambda: ("PLACE_AT", "SUCCEEDED") in states, 20.0)
        assert [mode for mode, *_ in asked] == ["click"] and asked[0][1] > 0
    finally:
        team.shutdown_worker()
        t.world["executor"].remove_node(team)
        team.destroy_node()


def test_talk_pick_hold_look_and_put_down(talk):
    """집기 → 들고 묻기 → 본 곳에 점 찍기 → 옮기기 → 확인 → 그 점에 내려놓기. 시선 쪽은 든 채로 로봇을 움직이지 않는다."""
    from cobot2_msgs.msg import GraspTarget
    from cobot2_msgs.srv import EstimateGrasp
    from cobot2_orchestrator.task_orchestrator_node import TaskOrchestratorNode
    from rclpy.callback_groups import ReentrantCallbackGroup
    t, goals = talk, []

    def estimate(req, res):
        res.success, res.target = True, GraspTarget(grasp_ok=True, name="x", width_m=0.045, height_m=0.05)
        res.target.header.frame_id = res.target.grasp_pose.header.frame_id = "base_link"
        p = res.target.grasp_pose.pose
        p.position.x, p.position.z, p.orientation.x, p.orientation.w = 0.45, 0.1, 1.0, 0.0
        return res
    t.world["node"].create_service(EstimateGrasp, "/cobot2/estimate_grasp", estimate, callback_group=ReentrantCallbackGroup())
    send = t.back.send_move_line
    t.back.send_move_line = lambda goal, *a, **k: (goals.append(list(goal)), send(goal, *a, **k))[1]
    team = TaskOrchestratorNode()
    t.world["executor"].add_node(team)
    engine = t.world["control"].executor_engine
    try:
        t.wait(lambda: t.node._dialog.task is not None)
        t.say("로키")
        t.wait(lambda: any(ASK in s for s in t.said))
        t.say("맞아")
        t.wait(lambda: SAY["what"] in t.said)
        t.say("집어줘")
        t.wait(lambda: SAY["pick"] in t.said)
        assert not goals
        t.say("응")
        t.wait(lambda: SAY["held"] in t.said, 25.0)
        assert engine.holding_object and np.allclose(t.back.joints, engine.zone_config.lookout_joints_deg, atol=1.0)
        moves, n = len(t.world["moves"]), len(goals)
        eye = t.gaze.voice.past[-1][0].eye
        way = np.array([330.0, 90.0, 0.0]) - eye
        t.gaze.way = lambda look: way / np.linalg.norm(way)              # 테이블의 그 점을 본다
        time.sleep(1.2)
        t.say("여기에 내려줘")
        t.wait(lambda: SAY["point"] in t.said)
        spot = t.gaze.question.found[0]["point"].copy()
        assert np.allclose(spot[:2], [330.0, 90.0], atol=5)
        t.say("오른쪽")
        t.wait(lambda: abs(t.gaze.question.found[0]["point"][0] - spot[0] - 30) < 1)
        assert len(t.world["moves"]) == moves and len(goals) == n and engine.holding_object
        t.wait(lambda: t.said.count(SAY["point"]) == 2)
        t.say("맞아")
        t.wait(lambda: SAY["placed"] in t.said, 25.0)
        low = min(goals[n:], key=lambda p: p[2])
        assert np.allclose(low[:2], spot[:2] + [30, 0], atol=2) and not engine.holding_object
        assert t.log[-3:] == ["gaze_point", "PLACE_HELD", "END"] and t.log.count("selection") == 2
    finally:
        team.shutdown_worker()
        t.world["executor"].remove_node(team)
        team.destroy_node()


def test_talk_stop_then_only_home(talk):
    t = talk
    t.world["pace"] = 0.05
    t.say("로키, 이거 옮겨줘")
    t.wait(lambda: t.back._target_joints is not None)
    t.wait(lambda: t.node._dialog.stage == "moving")
    t.say("멈춰")
    t.wait(lambda: t.back._target_joints is None, 2.0)
    t.wait(lambda: t.stages[-1][0] == "stopped")
    q, moves = list(t.back.joints), len(t.world["moves"])
    for text in ("맞아", "로키", "이거 옮겨줘"):
        t.say(text)
    time.sleep(0.6)
    assert t.back.joints == q and len(t.world["moves"]) == moves and t.log == []
    t.world["pace"] = 1.0
    t.say("대기 자세로 돌아가줘")
    t.wait(lambda: t.stages[-1][3] == "home")
    assert np.allclose(t.back.joints, t.gaze.robot.plan.wait, atol=0.5)
    time.sleep(0.3)
    assert t.log == []                                                 # 멈추기 전에 말한 명령은 잊는다


def test_talk_call_again_and_cancel(talk):
    t = talk
    t.say("로키")
    t.wait(lambda: t.stages[-1][0] == "ask")
    photo = t.gaze.question.photo
    t.wait(lambda: any(ASK in s for s in t.said))
    t.say("로키")                                                      # 다른 곳을 보고 다시: 돌아왔다가 다시 간다
    t.wait(lambda: t.gaze.question is not None and t.gaze.question.photo is not photo and t.stages[-1][0] == "ask")
    assert any(np.allclose(q, t.gaze.robot.plan.wait) for q, _ in t.world["moves"])
    t.wait(lambda: t.node._dialog.stage == "ask")
    t.say("취소")
    t.wait(lambda: t.stages[-1][3] == "cancelled")
    assert t.log == [] and np.allclose(t.back.joints, t.gaze.robot.plan.wait, atol=0.5)
    t.wait(lambda: t.node._dialog.stage == "idle" and SAY["cancelled"] in t.said)
    t.gaze.voice.past.clear()                                          # 얼굴이 안 보일 때
    t.gaze.voice.seen = lambda *_: None
    n = len(t.world["moves"])
    t.say("로키")
    t.wait(lambda: t.stages[-1][3] == "refused")
    assert len(t.world["moves"]) == n and SAY["refused"] in t.said


def test_old_requests_are_dropped_but_stop_is_not(ros):
    from cobot2_gaze.voice_link import VoiceLink
    from cobot2_msgs.msg import GazeRequest
    node, stops = ros.create_node("link"), []
    try:
        link, now = VoiceLink(node, lambda: stops.append(1)), int(time.time())

        def make(action, ago):
            m = GazeRequest(action=action)
            m.header.stamp.sec = now - ago
            return m
        link._got(make(GazeRequest.LOOK, 10))
        assert link.take() is None
        link._got(make(GazeRequest.LOOK, 0))
        link._got(make(GazeRequest.STOP, 10))
        assert stops == [1] and link.take() is None                    # 멈추라고 하면 앞의 요청도 없어진다
    finally:
        node.destroy_node()
