"""음성 창 검증. 화면 없는 Qt와 실제 음성 노드를 쓴다. 마이크, 소리, OpenAI, 실제 로봇은 쓰지 않는다."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
QtWidgets = pytest.importorskip("PyQt5.QtWidgets")

from cobot2_orchestrator.dialog_listener import FRAME, frames  # noqa: E402
from cobot2_orchestrator.gaze_dialog import SAY  # noqa: E402
from cobot2_orchestrator.voice_display import hide_keys, spectrum, VoiceDisplay  # noqa: E402
from test_voice_dialog import gateway, Hearing, ros, World  # noqa: E402, F401

ROOT = Path(__file__).resolve().parents[1]


def test_window_only_shows():
    text = (ROOT / "src/cobot2_hmi/cobot2_hmi/voice_window.py").read_text(encoding="utf-8")
    for bad in ("/dev/shm", "/home/", ".venv", "sys.path", "subprocess", "ManualMove", "ExecuteTask", "cobot2_orchestrator.", "cobot2_gaze."):
        assert bad not in text, bad
    pure = (ROOT / "src/cobot2_orchestrator/cobot2_orchestrator/voice_display.py").read_text(encoding="utf-8")
    assert not [n for n in ast.walk(ast.parse(pure)) if isinstance(n, ast.ImportFrom) and n.module != "__future__"]


def test_display():
    now, status, rows, watched = [0.0], [], [], [False]
    d = VoiceDisplay(status.append, rows.append, lambda: watched[0], clock=lambda: now[0])
    tone = (9000 * np.sin(np.arange(FRAME) * 2 * np.pi * 440 / 16000)).astype(np.int16)
    bars = spectrum(tone)
    assert len(bars) == 56 and 0.5 < max(bars) <= 1 and 15 < int(np.argmax(bars)) < 28 and max(spectrum(np.zeros(FRAME, np.int16))) == 0
    d.state("waiting"), d.sound(tone, True)
    assert not status                                   # 보는 창이 없으면 보내지 않는다
    watched[0] = True
    d.sound(tone, True), d.sound(tone, True)
    assert len(status) == 1 and status[0]["speaking"] and status[0]["state"] == "waiting"
    d.sound(tone, False)
    assert status[-1]["bars"] == [] and not status[-1]["speaking"]
    n = d.sentence(None, "열쇠 sk-abcdefghijk", "mic", "writing")
    assert d.sentence(n, "a", "mic", "sent") == n and d.sentence(None, "b", "mic", "gaze") == n + 1
    assert "abcdef" not in rows[0]["text"] and hide_keys("그냥") == "그냥"


def hearing(*texts):
    h, status, rows = Hearing(*texts), [], []
    h.listener.show = VoiceDisplay(status.append, rows.append, lambda: True, clock=lambda: h.world.now)
    return h, status, rows


def test_listener_tells_the_window():
    h, status, rows = hearing("사과 옮겨줘", "그냥 하는 말")
    h.say(quick="", free="옆 사람 말")                   # 호출어 전: 상태만
    assert status[-1]["state"] == "waiting" and not rows
    h.listener.wake()                                   # 말하기 버튼
    h.say(quick="", free="사과 옮겨줘")
    assert "listening" in [s["state"] for s in status] and "사과 옮겨줘" in [s["live_text"] for s in status]
    assert [(r["id"], r["status"]) for r in rows] == [(1, "writing"), (1, "no_command")] and rows[1]["text"] == "사과 옮겨줘"
    assert h.forwarded == ["사과 옮겨줘"]
    h.listener.finish()                                 # 멈추기 버튼
    h.say(seconds=0, after=0.2)
    assert not h.listener.listening and status[-1]["state"] == "waiting"


def test_stop_button_keeps_the_last_words():
    h, _, rows = hearing("이거 옮겨줘")
    h.listener.wake()
    h.say(seconds=0, after=0.6)
    for _ in range(frames(1.0)):
        h.listener.hear(np.full(FRAME, 9000, np.int16))
    h.listener.finish()
    h.say(seconds=0, after=0.2)
    assert h.forwarded == ["이거 옮겨줘"] and rows[-1]["text"] == "이거 옮겨줘"


def test_error_is_shown():
    h, _, rows = hearing()
    h.listener.transcribe = lambda _: 1 / 0
    h.listener.jobs.put(("mic", np.zeros(FRAME, np.int16), 1, 0.0, "")), h.listener.jobs.put(None)
    h.listener._work()
    assert rows[-1]["status"] == "error" and rows[-1]["error"] == "ZeroDivisionError" and rows[-1]["id"] == rows[0]["id"]


def test_hello_rokey_asks_for_the_gaze_window():
    w, asked = World(), []
    w.dialog.launch = lambda: asked.append(1) or True
    w.dialog.hello()
    w.dialog.hello()
    assert asked == [1, 1] and w.said == []             # 묻는 말은 앱이 받아 "setup" 상태가 된 다음에 한다
    w.status("idle")
    w.dialog.hello()
    assert asked == [1, 1]                              # 이미 켜져 있다
    w = World()
    w.dialog.launch = lambda: False                     # 켜 줄 창이 없다
    w.dialog.hello()
    assert w.said == [SAY["closed"]]


@pytest.fixture
def window(ros, tmp_path):  # noqa: F811
    import rclpy
    from cobot2_hmi import voice_window as vw
    from cobot2_msgs.msg import VoiceEvent
    from cobot2_msgs.srv import SubmitUtterance
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.parameter import Parameter
    import threading
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["test"])
    (tmp_path / "history_2020-01-01.jsonl").write_text(json.dumps(dict(
        id=9, time="2020-01-01T10:00:00", text="지난 말", source="mic", status="sent", receivers=1, error="", this=["이거"], commands=[["옮겨줘", "PLACE_AT"]],
        objects=[], destinations=[])) + "\n{깨진 줄\n")
    voice, other = gateway(gaze_dialog=True), rclpy.create_node("listener_for_test")
    voice._speaker.play = lambda path: None
    client = other.create_client(SubmitUtterance, "/voice/submit_utterance")
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(voice), ex.add_node(other)
    threading.Thread(target=ex.spin, daemon=True).start()
    bridge = vw.VoiceBridge(parameter_overrides=[Parameter("data_dir", value=str(tmp_path))])
    w = vw.Window(bridge)
    w.show()

    def wait(what, seconds=10.0):
        end = time.monotonic() + seconds
        while not what():
            assert time.monotonic() < end, (w.state, w.result.text(), w.table.rowCount())
            app.processEvents()
            time.sleep(0.01)
    wait(lambda: w.state == "off" and client.service_is_ready())

    def say(text):
        client.call_async(SubmitUtterance.Request(text=text))
    yield w, voice, other, say, wait, tmp_path, VoiceEvent, vw
    w.timer.stop()
    w.close()
    bridge.close()
    ex.shutdown()
    voice.destroy_node(), other.destroy_node()


def test_window_with_the_real_node(window):
    w, voice, other, say, wait, folder, VoiceEvent, vw = window
    assert w.table.rowCount() == 1 and w.table.item(0, 1).text() == "지난 말" and "PLACE_AT" in w.table.item(0, 2).text()
    assert not w.start_button.isEnabled()
    say("이거 옮겨줘")
    wait(lambda: w.table.rowCount() == 2)
    assert w.table.item(0, 5).text() == "받는 노드 없음"            # 이 창 자신은 받는 곳으로 세지 않는다
    other.create_subscription(VoiceEvent, "/voice/events", lambda m: None, 10)
    wait(lambda: voice._pub_events.get_subscription_count() == 1)
    say("사과 옮겨줘")
    wait(lambda: w.table.rowCount() == 3)
    assert "1곳" in w.table.item(0, 5).text() and w.table.item(0, 3).text() == "사과" and w.sentence.text() == "사과 옮겨줘"
    assert w.tiles["PLACE_AT"].count == 2 and w.tiles[vw.THIS].count == 1
    say("안녕하세요")
    wait(lambda: w.table.rowCount() == 4)
    assert "없음" in w.result.text()
    saved = [json.loads(x) for f in folder.glob("history_*.jsonl") if "2020" not in f.name for x in f.read_text().splitlines()]
    assert [r["text"] for r in saved] == ["이거 옮겨줘", "사과 옮겨줘", "안녕하세요"]
    wait(lambda: "사과" in w.log_view.toPlainText())                # /rosout

    voice._display.state("listening"), voice._display.live("이거 옮")
    wait(lambda: w.sentence.text() == "이거 옮" and w.stop_button.isEnabled())
    n = voice._display.sentence(None, "", "mic", "writing")
    wait(lambda: "바꾸는 중" in w.result.text())            # 두 토픽의 순서는 정해져 있지 않다
    voice._display.live("")
    assert w.sentence.text() == "이거 옮"
    voice._display.sentence(n, "이거 옮겨줘", "mic", "gaze")
    wait(lambda: "시선" in w.result.text())
    voice._display.state("waiting")
    wait(lambda: w.start_button.isEnabled())
    w.start_button.click()                                          # 마이크를 쓰지 않는 노드라 거절한다
    wait(lambda: "말하기" in w.log_view.toPlainText())
    w.robot_button.click()                                          # 작업 실행기가 꺼져 있다
    wait(lambda: "비상정지" in w.log_view.toPlainText())
    voice._display.send = lambda: None
    w.seen -= 10
    w.check()
    assert w.state == "" and not w.start_button.isEnabled()


def test_buttons_and_robot_stop(window):
    from std_srvs.srv import Trigger
    w, voice, other, _, wait, _, _, _ = window

    class Listener:
        def __init__(self):
            self.did = []

        def wake(self):
            self.did.append("wake")

        def finish(self):
            self.did.append("finish")

        def stop(self):
            pass
    voice._listener, stops = Listener(), []

    def stop(_req, res):
        stops.append(1)
        res.success = True
        return res
    other.create_service(Trigger, "/cobot2/emergency_stop", stop)
    wait(lambda: w.bridge.stop_client.service_is_ready())
    w.bridge.listen(True)
    wait(lambda: voice._listener.did == ["wake"])
    w.bridge.listen(False)
    w.robot_button.click()
    wait(lambda: stops and voice._listener.did == ["wake", "finish"])
