"""아이트래킹 앱 검증. 화면 없는 Qt와 실제 `GazeNode`, 작업 실행기, 가짜 팔을 토픽으로 잇는다. 실제 로봇과 웹캠은 쓰지 않는다."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
QtWidgets = pytest.importorskip("PyQt5.QtWidgets")

from cobot2_msgs.action import SegmentAll  # noqa: E402
from cobot2_msgs.msg import GazeInput, GazeSelection  # noqa: E402
from PyQt5 import QtCore, QtGui, QtTest  # noqa: E402
from rclpy.action import ActionServer  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import CompressedImage  # noqa: E402

from cobot2_gaze import calibration_window as cw, gaze_app, gaze_node, scene_view  # noqa: E402
from cobot2_gaze.data_store import DataStore  # noqa: E402
from test_gaze_robot import H, LOOK, robot, Tracker, W  # noqa: E402, F401

PACKAGE = Path(__file__).resolve().parents[1] / "src/cobot2_gaze"
Qt = QtCore.Qt


@pytest.fixture(scope="session")
def qt():
    yield QtWidgets.QApplication.instance() or QtWidgets.QApplication(["test"])


@pytest.fixture
def app(qt, robot, monkeypatch):  # noqa: F811
    """앱과, 앱이 켠 것처럼 도는 시선 노드"""
    _, back, world, _, _ = robot
    monkeypatch.setattr(cw, "get_package_share_directory", lambda _: str(PACKAGE))

    def segment(handle):
        m = np.zeros((H, W), np.uint8)
        m[200:280, 280:360] = 255
        handle.succeed()
        return SegmentAll.Result(success=True, masks=[CompressedImage(data=cv2.imencode(".png", m)[1].tobytes())])
    server, got = ActionServer(world["node"], SegmentAll, "/cobot2/segment_all", segment), []
    world["node"].create_subscription(GazeSelection, "/cobot2/gaze_selection", lambda m: got.append((m, list(back.joints))), 10)
    link = gaze_app.AppLink()
    w = gaze_app.App(link, DataStore(str(world["folder"])), "python3")
    w.resize(1280, 720)
    w.show()
    params = [Parameter(k, value=v) for k, v in dict(data_dir=str(world["folder"]), move_robot=True, look_config=str(LOOK)).items()]
    gaze, ended = gaze_node.GazeNode(Tracker(), parameter_overrides=params), []
    world["executor"].add_node(gaze)

    def run():
        try:
            gaze_node.run_screen(gaze)
        except KeyboardInterrupt:
            ended.append("lost")
        ended.append("end")
        gaze.robot.close()

    def wait(what, seconds=30.0):
        end = time.monotonic() + seconds
        while not what():
            assert time.monotonic() < end, (w.state, w.scene.said, gaze.hint, gaze.flow and gaze.flow.phase)
            qt.processEvents()
            time.sleep(0.005)
    w.calib.kind, w.calib.live_robot, w.calib.programs = "live", True, [SimpleNamespace(interrupt=lambda: None)]
    w.started("live")
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        wait(lambda: w.state and w.state["robot"] == "ready" and w.state["face"])
        yield w, gaze, wait, world, back, got, ended
    finally:
        gaze.screen.lost = True
        gaze.robot.close()
        thread.join(timeout=5)
        w.calib.kind, w.calib.programs = None, []
        w.close()
        QtWidgets.QApplication.instance().removeEventFilter(w)
        world["executor"].remove_node(gaze)
        gaze.destroy_node()
        server.destroy()
        link.close()


def press(w, key):
    QtTest.QTest.keyClick(w.pages.currentWidget(), key)


def test_look_ask_and_answer_through_the_app(app):
    w, gaze, wait, world, back, got, _ = app
    w.scene.grab()                                                          # 그리면서 누를 수 있는 곳이 정해진다
    assert "look" in w.scene.hot and "off" in w.scene.hot
    time.sleep(0.3)
    press(w, Qt.Key_T)                                                      # 뜻이 없는 키와 조절 키는 아무것도 하지 않는다
    press(w, Qt.Key_0)
    wait(lambda: len(gaze.looks) > 10)
    assert not world["moves"] and gaze.test.run is None
    press(w, Qt.Key_Space)
    wait(lambda: w.state["robot"] == "moving")
    w.scene.grab()
    assert "stop" in w.scene.hot and "look" not in w.scene.hot
    wait(lambda: w.pages.currentWidget() is w.ask and gaze.question and gaze.question.phase == "ask" and time.time() - gaze.question.t0 > 0.8)
    assert not w.pic.pic.isNull() and "맞나요" in w.title.text()
    press(w, Qt.Key_Space)
    wait(lambda: any(m.source == "gaze_confirmed" for m, _ in got))
    m, q = next(x for x in got if x[0].source == "gaze_confirmed")
    assert np.allclose(q, gaze.robot.plan.wait, atol=0.5) and abs(m.point_m.x - 0.52) < 0.09
    wait(lambda: w.pages.currentWidget() is w.scene and w.state["sure"])
    w.scene.grab()


def test_stop_button_and_any_key_stop_at_once(app):
    w, gaze, wait, world, back, _, _ = app
    world["pace"] = 0.2
    wait(lambda: len(gaze.looks) > 10)
    press(w, Qt.Key_Space)
    wait(lambda: w.state["robot"] == "moving" and np.abs(np.subtract(back.joints, gaze.robot.plan.wait)).max() > 4)
    w.stop_robot()
    wait(lambda: back._target_joints is None, 2.0)
    wait(lambda: w.state["asking"])
    moves = len(world["moves"])
    w.scene.grab()
    assert "look" not in w.scene.hot                                        # 스페이스가 하는 일이 다를 때는 '여기 확인하기'를 보이지 않는다
    time.sleep(1.6)
    press(w, Qt.Key_Space)                                                  # 사람이 다시 시켜야 돌아간다
    wait(lambda: len(world["moves"]) == moves + 1 and w.state["robot"] == "moving")
    press(w, Qt.Key_X)
    wait(lambda: back._target_joints is None, 2.0)


def test_stop_in_the_voice_strip(app):
    """음성 칸의 '로봇 정지'는 시선 노드를 거치지 않고 작업 실행기를 멈춘다. 물건을 집는 중에도 쓸 수 있어야 한다."""
    w, gaze, wait, world, back, _, _ = app
    world["pace"] = 0.2
    wait(lambda: len(gaze.looks) > 10 and w.link.halter.service_is_ready())
    press(w, Qt.Key_Space)
    wait(lambda: back._target_joints is not None)
    w.voice.stop.click()
    wait(lambda: back._target_joints is None, 2.0)
    wait(lambda: "로봇 정지" in w.voice.note.text())


def test_lost_app_stops_the_robot(app):
    w, gaze, wait, world, back, _, ended = app
    world["pace"] = 0.05
    wait(lambda: len(gaze.looks) > 10)
    press(w, Qt.Key_Space)
    wait(lambda: back._target_joints is not None)
    w.alive.stop()
    wait(lambda: back._target_joints is None and ended, 5.0)
    assert ended[0] == "lost"


def test_old_keys_are_dropped(app):
    _, gaze, wait, _, _, _, _ = app
    m = GazeInput(kind=GazeInput.KEY, key=32)
    gaze.screen.inputs.put((time.monotonic() - 1.0, m))
    wait(lambda: gaze.screen.inputs.empty())
    assert gaze.flow is None


def test_scene_draws_everything(qt):
    s = scene_view.Scene()
    s.resize(1280, 720)
    from cobot2_gaze.scene_picture import P
    pic = QtGui.QPixmap(1600, 900)
    pic.fill(Qt.gray)
    s.load(pic, dict(P=P.tolist()), (-40, 930, -320, 330), "배경")
    s.set_live(True)
    s.show_table(np.full((65, 97, 4), 200, np.uint8))
    things = [dict(id=str(k), x=x, y=0.0, height=60.0, size=(80.0, 40.0), angle=20.0, stale=False, at_edge=False) for k, x in enumerate((400.0, 520.0))]
    s.objects, s.show_scores, s.voice = things, True, ("listening", time.monotonic())
    eye = np.array([300.0, -900.0, 600.0])
    way = np.array([400.0, 0.0, 30.0]) - eye
    d = dict(face=True, eye=eye.tolist(), way=(way / np.linalg.norm(way)).tolist(), hit=("table", [420.0, 60.0, 0.0]), target="0", robot="ready", away=False,
             asking=False, text="앞.   뒤", level="info", sure=[400.0, 0.0, 0.0])
    for hit in (d["hit"], ("wall", [927.0, 100.0, 300.0]), None):
        s.d = dict(d, hit=hit)
        assert not s.grab().isNull()
    got = scene_view.scores(eye, np.array(d["way"]), things, 0.0)
    assert got[0][2]["id"] == "0" and abs(sum(g[0] for g in got) - 1) < 1e-6


def test_background_picture_from_a_scan(tmp_path):
    """평평한 테이블을 위에서 찍은 사진으로 만든 그림에서 테이블이 제자리에 있다."""
    from cobot2_gaze.mosaic import make_mosaic
    from cobot2_gaze.scan_files import load_snaps, save_snap
    from cobot2_gaze.scene_picture import H as PH, make_scene, project, W as PW
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])

    class Photo:
        image, depth, t = np.full((480, 640, 3), (40, 160, 90), np.uint8), np.full((480, 640), 700.0), 0.0
    Photo.K = K
    for k, x in enumerate((300.0, 450.0, 600.0)):
        Photo.T = np.array([[1.0, 0, 0, x], [0, -1, 0, 0], [0, 0, -1, 700], [0, 0, 0, 1]])
        save_snap(tmp_path, k, f"p{k}", Photo, joints=[0.0] * 6 if k == 2 else None)
    snaps = load_snaps(tmp_path)
    assert snaps[0].joints is None and snaps[2].joints == [0.0] * 6
    fixed = dict(table_box_mm=[100, 800, -250, 250], wall_box_mm=[-300, 300, 0, 300], wall_x_mm=927)
    make_scene(tmp_path, snaps, make_mosaic(tmp_path, snaps, fixed, px=4.0))
    d, img = json.loads((tmp_path / "mosaic/scene.json").read_text()), cv2.imread(str(tmp_path / "mosaic/scene.png"))
    u, v = project(np.array(d["P"]), [[450.0, 0.0, 0.0]])[0][0]
    assert img.shape == (PH, PW, 3) and np.abs(img[int(v), int(u)].astype(int) - (40, 160, 90)).max() < 25


def flat_scan(folder, moving=True):
    """평평한 테이블을 찍은 스캔과 이동 중 사진"""
    from cobot2_gaze.mosaic import make_mosaic
    from cobot2_gaze.scan_files import load_snaps, save_frame, save_snap
    from cobot2_gaze.scene_picture import make_scene
    image, depth, K = np.full((480, 640, 3), (40, 160, 90), np.uint8), np.full((480, 640), 700, np.uint16), np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])

    def at(x):
        return np.array([[1.0, 0, 0, x], [0, -1, 0, 0], [0, 0, -1, 700], [0, 0, 0, 1]])
    for k, x in enumerate((250.0, 350.0, 450.0, 550.0, 650.0)):
        save_snap(folder, k, f"p{k}", SimpleNamespace(image=image, depth=depth.astype(float), t=0.0, K=K, T=at(x)))
    if moving:
        jpg, png = (cv2.imencode(e, im)[1].tobytes() for e, im in ((".jpg", image), (".png", depth)))
        for k in range(24):
            save_frame(folder, (10 ** 9 + k, jpg, png, K, at(200 + 20.0 * k), 6.0))
    snaps = load_snaps(folder)
    fixed = dict(table_box_mm=[100, 800, -250, 250], wall_box_mm=[-300, 300, 0, 300], wall_x_mm=927)
    make_scene(folder, snaps, make_mosaic(folder, snaps, fixed, px=4.0))


def test_fine_map_from_photos_taken_on_the_way(tmp_path):
    from cobot2_gaze.fine_picture import make_fine, source
    from cobot2_gaze.scene_picture import project
    s, gaps = tmp_path / "20260101_000000_sweep", tmp_path / "20260101_001000_gaps"
    s.mkdir()
    flat_scan(s)
    before = (s / "mosaic/scene.png").read_bytes()
    told = []
    d = make_fine(s, told.append)
    img = cv2.imread(str(s / "mosaic/fine/scene.png"))
    u, v = project(np.array(d["P"]), [[450.0, 0.0, 0.0]])[0][0]
    assert np.abs(img[int(v), int(u)].astype(int) - (40, 160, 90)).max() < 25
    assert told == sorted(told) and told[-1] == 100 and (s / "mosaic/scene.png").read_bytes() == before      # 보통 맵은 그대로
    (gaps / "mosaic").mkdir(parents=True)                                # 빈 곳 촬영은 바탕이 된 스캔의 이동 중 사진을 쓴다
    (gaps / "mosaic/mosaic.json").write_text((s / "mosaic/mosaic.json").read_text())
    (gaps / "base.json").write_text(json.dumps(dict(scan=s.name)))
    assert source(gaps) == source(s) == s
    old = tmp_path / "20251231_000000_sweep"                             # 이동 중 사진이 없는 예전 스캔
    old.mkdir()
    flat_scan(old, moving=False)
    with pytest.raises(ValueError, match="맵 넓히기"):
        make_fine(old)


def test_fine_map_button(app):
    w, _, wait, world, *_ = app
    s = world["folder"] / "scans/20990101_000000_sweep"
    s.mkdir()
    flat_scan(s)
    w.new_picture()
    assert w.at == s and "정밀" not in w.scene.words
    w.make_fine()
    assert w.maker and "만드는 중" in w.scene.words
    wait(lambda: w.maker is None, 90)
    assert w.want_fine and w.scene.words.endswith("(정밀 맵)") and not world["moves"], (w.scene.words, w.heard)
    w.switch_fine()
    assert not w.want_fine and "정밀" not in w.scene.words
    (s / "mosaic/mosaic.json").write_text("{}")                          # 만들지 못하면 전의 그림을 그대로 쓴다
    w.make_fine()
    wait(lambda: w.maker is None, 90)
    assert "만들지 못했습니다" in w.scene.words and w.scene.back


def test_widened_map_becomes_a_fine_map_by_itself(app):
    """로봇이 맵을 넓히고 돌아오면 정밀 맵을 이어서 만든다. 실패했거나 검사만 했을 때는 만들지 않는다."""
    w, _, wait, world, *_ = app
    s = world["folder"] / "scans/20990101_000000_gaps"
    s.mkdir()
    flat_scan(s)
    r = SimpleNamespace(success=False, away=False, error_code="STOPPED", message="", session=s.name, face_failed=False)
    w.calib.keys, w.calib.kind = [cw.GAPS], "robot"
    w.calib.on_result(r)
    assert w.at == s and w.maker is None
    r.success, w.calib.kind = True, "robot"
    w.calib.on_result(r)
    assert w.maker
    wait(lambda: w.maker is None, 90)
    assert w.scene.words.endswith("(정밀 맵)") and not world["moves"], w.scene.words


def test_fine_map_stays_on_the_map_screen_and_any_key_stops(app, monkeypatch):
    """누르면 맵 화면에 그대로 있고, 진행과 정지 버튼이 보인다. 로봇이 찍는 동안에는 아무 키나 멈춘다."""
    w, _, wait, _, *_ = app
    c, sent, stopped = w.calib, [], []
    c.kind, c.programs = None, []
    w.scene.set_live(False)
    monkeypatch.setattr(c, "blocked", lambda: False)
    monkeypatch.setattr(w.link, "scan_ready", lambda: True)
    monkeypatch.setattr(w.link, "camera_on", lambda: True)
    monkeypatch.setattr(w.link, "send", lambda job, **k: sent.append(job))
    monkeypatch.setattr(w.link, "cancel", lambda: stopped.append(1))
    w.fill_gaps()
    assert sent == [cw.GOAL.CHECK_GAPS] and w.pages.currentWidget() is w.scene and "안전 검사" in w.scene.job[0] and not w.scene.job[3]
    QtTest.QTest.keyClick(w, Qt.Key_A)
    assert not stopped                                    # 계산만 할 때는 키가 뜻이 없다
    c.kind = "robot"
    w.tick()
    w.scene.repaint()
    assert w.scene.job[2:] == ("로봇 정지", True) and "off" in w.scene.hot
    QtTest.QTest.keyClick(w, Qt.Key_A)
    assert stopped == [1]
    c.on_result(SimpleNamespace(success=False, away=True, error_code="CANCELED", message="정지했습니다", session="", face_failed=False))
    w.tick()
    w.scene.repaint()
    assert w.scene.job is None and w.pages.currentWidget() is w.scene and "home" in w.scene.hot      # 되돌리는 버튼이 보인다
    w.switch_reach("far")                                 # 닿는 범위의 두 선을 따로 켜고 끈다
    assert w.scene.show_reach == json.loads(w.saved.read_text())["reach"] == dict(far=False, down=True)
    asked = []
    monkeypatch.setattr(c, "ask_motion", lambda gaze=False: asked.append(1) or len(asked) > 1)
    w.scene.home.emit()
    assert asked == [1] and len(sent) == 1                # 확인하지 않으면 움직이지 않는다
    w.scene.home.emit()
    assert sent[-1] == cw.GOAL.HOME and "시작 자세로" in w.scene.job[0] and w.scene.job[3]
    c.on_result(SimpleNamespace(success=True, away=False, error_code="", message="", session="", face_failed=False))
    w.tick()
    assert w.scene.job is None


def test_launching_the_gaze_node_for_the_app(qt, robot, monkeypatch):  # noqa: F811
    """'시작'이 켜는 명령. 끝나면 시선 화면이 꺼진다."""
    _, _, world, _, _ = robot
    monkeypatch.setattr(cw, "get_package_share_directory", lambda _: str(PACKAGE))
    monkeypatch.setattr(cw, "webcam_problem", lambda: "")
    run = []

    class Fake(QtCore.QObject):
        line, ended = QtCore.pyqtSignal(str), QtCore.pyqtSignal(object, int)

        def __init__(self, cmd):
            super().__init__()
            run.append((cmd, self))

        def interrupt(self):
            QtCore.QTimer.singleShot(0, lambda: self.ended.emit(self, 0))
    monkeypatch.setattr(cw, "Program", Fake)
    link = gaze_app.AppLink()
    w = gaze_app.App(link, DataStore(str(world["folder"])), "python3")
    try:
        c = w.calib
        monkeypatch.setattr(c, "ask_live", lambda: True)
        monkeypatch.setattr(c, "who_ready", lambda: True)
        monkeypatch.setattr(c, "ready_to_look", lambda: True)
        monkeypatch.setattr(c, "refresh", lambda: None)
        c.gaze_ok = True
        w.begin()
        gaze = " ".join(run[1][0])
        assert "move_robot:=true" in gaze and w.scene.live
        c.stop()
        end = time.monotonic() + 5
        while c.busy() and time.monotonic() < end:
            qt.processEvents()
        assert not c.busy() and not w.scene.live
    finally:
        w.calib.kind = None
        w.close()
        qt.removeEventFilter(w)
        link.close()


def test_pictures_without_the_robot(qt, robot, monkeypatch):  # noqa: F811
    """학습 자료와 정확도 검사의 그림: 로봇 정지 버튼을 감추고, 키를 그대로 보낸다. 첫 그림은 앱이 들을 때까지 기다려 보낸다."""
    from cobot2_gaze.screen import AppScreen
    _, _, world, _, _ = robot
    monkeypatch.setattr(cw, "get_package_share_directory", lambda _: str(PACKAGE))
    link = gaze_app.AppLink()
    w = gaze_app.App(link, DataStore(str(world["folder"])), "python3")
    w.resize(1280, 720)
    w.show()
    try:
        w.calib.kind, w.calib.programs = "collect", [SimpleNamespace(interrupt=lambda: None)]
        w.started("collect")
        screen, keys = AppScreen(world["node"]), []

        def wait(what):
            end = time.monotonic() + 10
            while not what():
                assert time.monotonic() < end
                qt.processEvents()
                got = screen.key(1)
                if got != (-1, None):
                    keys.append(got)
        screen.open("collect", lambda x, y: keys.append("click"))
        for name, yes in (("collect", True), ("test", False), ("result", False)):
            screen.show(name, np.zeros((90, 160, 3), np.uint8))
            wait(lambda: w.shown == name and w.pages.currentWidget() is w.ask)
            assert w.halt.isHidden() and w.yes.isHidden() is not yes and not w.no.isHidden()
        press(w, Qt.Key_Space), press(w, Qt.Key_B), press(w, Qt.Key_Backspace), press(w, Qt.Key_Escape)
        wait(lambda: len(keys) == 4)
        assert [k for k, _ in keys] == [32, ord("b"), 8, 27] and not screen.lost
        w.alive.stop()
        with pytest.raises(KeyboardInterrupt):                              # 앱이 사라지면 끝난다
            wait(lambda: False)
    finally:
        w.calib.kind, w.calib.programs = None, []
        w.close()
        qt.removeEventFilter(w)
        link.close()


def test_voice_strip(qt, tmp_path):
    """음성 칸: 임시 글자 → 문장 → 결과, 버튼, 음성 노드가 꺼졌을 때"""
    from cobot2_gaze import voice_bar
    from cobot2_msgs.msg import VoiceEvent, VoiceSentence, VoiceStatus
    asked = []
    w = voice_bar.VoiceBar(str(tmp_path))
    w.listen.connect(asked.append)
    w.resize(1280, 90)
    w.show()
    assert not w.talk.isEnabled() and "꺼짐" in w.badge.text()
    w.on_status(VoiceStatus(state="waiting"))
    w.talk.click()
    w.on_status(VoiceStatus(state="listening", speaking=True, bars=[0.5] * 56, live_text="이거 옮"))
    assert w.words.text() == "이거 옮" and w.talk.text() == "멈추기"
    w.talk.click()
    assert asked == [True, False]
    w.on_sentence(VoiceSentence(id=1, status="writing"))
    w.on_sentence(VoiceSentence(id=1, text="이거 옮겨줘", status="sent", receivers=1, events=[VoiceEvent(kind=VoiceEvent.KIND_COMMAND, canonical="PLACE_AT", raw_text="옮겨줘")]))
    w.on_status(VoiceStatus(state="waiting"))
    assert w.words.text() == "이거 옮겨줘" and "옮겨줘 전송" in w.note.text() and "이거 옮겨줘" in w.past.toPlainText()
    wide = w.minimumSizeHint().width()
    w.on_sentence(VoiceSentence(id=2, text="아주 긴 문장 " * 60, status="ignored"))
    assert w.minimumSizeHint().width() == wide                              # 긴 문장이 창을 넓히지 않는다
    assert len(voice_bar.VoiceBar(str(tmp_path)).history.load()) == 2       # 다시 켜도 남아 있다
    w.seen -= 10
    w.check()
    assert "꺼짐" in w.badge.text() and not w.talk.isEnabled()
    silent = voice_bar.VoiceBar(str(tmp_path), lambda: False)               # 음성 창이 이미 남기고 있다
    silent.on_sentence(VoiceSentence(id=3, text="또", status="ignored"))
    assert len(silent.history.load()) == 2


def test_voice_reaches_the_app_on_every_page(app):
    """실제 음성 노드(마이크 없음)의 문장이 앱에 나오고, 음성 칸은 질문 화면에서도 보인다."""
    from cobot2_msgs.srv import SubmitUtterance
    from cobot2_orchestrator.voice_gateway_node import VoiceGatewayNode
    w, gaze, wait, world, _, _, _ = app
    w.voice.writes = lambda: False
    voice = VoiceGatewayNode()
    world["executor"].add_node(voice)
    try:
        wait(lambda: w.voice.state == "off")
        c = world["node"].create_client(SubmitUtterance, "/voice/submit_utterance")
        wait(c.service_is_ready)
        time.sleep(0.5)
        c.call_async(SubmitUtterance.Request(text="그냥 하는 말", source="test"))
        wait(lambda: w.voice.words.text() == "그냥 하는 말")
        w.link.listen(True)                                                 # 마이크가 없으면 이유를 보여 준다
        wait(lambda: "듣는 중이 아닙니다" in w.voice.note.text())
        for page in (w.scene, w.ask, w.calib_page):
            w.pages.setCurrentWidget(page)
            assert w.voice.isVisible() and w.voice.height() < 130
    finally:
        world["executor"].remove_node(voice)
        voice.destroy_node()


def test_webcam_and_robot_camera_in_the_app(app):
    """웹캠(시선 화살표)과 로봇 카메라가 앱에 나오고, 안 볼 때는 얼굴 그림을 보내지 않는다."""
    w, gaze, wait, world, _, _, _ = app
    c = w.cameras
    wait(lambda: all(not v.pic.isNull() for v in c.views.values()))
    pic = c.views["webcam"].pic
    assert pic.width() == 480 and pic.height() == 270
    wait(lambda: len(gaze.looks) > 10)
    press(w, Qt.Key_Space)                                                  # 질문 화면에서도 보인다
    wait(lambda: w.pages.currentWidget() is w.ask)
    assert c.isVisible()
    w.pages.setCurrentWidget(w.calib_page)                                  # 캘리브레이션 창에는 카메라가 따로 있다
    assert not c.isVisible() and w.link.sub is None
    wait(lambda: gaze.screen.face.get_subscription_count() == 0)
    w.pages.setCurrentWidget(w.scene)
    assert c.isVisible()
    w.switch_cameras()
    assert not c.isVisible() and w.link.webcam_sub is None and w.link.sub is None
    w.link.watch_camera(True)                                               # 캘리브레이션과 앱이 함께 보면 한쪽이 꺼도 남는다
    w.link.watch_camera(True, "app")
    w.link.watch_camera(False)
    assert w.link.sub is not None
    w.link.watch_camera(False, "app")
    assert w.link.sub is None
    c.last = dict.fromkeys(c.last, time.monotonic() - 5)
    c.check()
    assert all(v.pic.isNull() and v.text() for v in c.views.values())       # 오래된 사진은 치운다


def test_arrow_points_where_the_user_looks():
    from cobot2_gaze.live_view import webcam_picture
    maps = SimpleNamespace(hfov=52.0, T_base_webcam=np.eye(4))
    frame, eye = np.zeros((720, 1280, 3), np.uint8), np.array([0.0, 0, 700])
    assert webcam_picture(frame, maps).max() == 0 and webcam_picture(frame, maps).shape == (270, 480, 3)
    for way, side in (((1.0, 0, 0), 1), ((-1.0, 0, 0), -1)):
        red = np.argwhere(webcam_picture(frame, maps, eye, np.array(way))[:, :, 2] > 128)
        assert side * (red[:, 1].mean() - 240) > 20 and abs(red[:, 0].mean() - 135) < 3


@pytest.fixture
def setup(app, monkeypatch):
    """시선 화면이 꺼져 있는 앱. ran: 켠 노드, tried: 시작한 캘리브레이션, stages: 음성 노드가 받은 상태"""
    from cobot2_msgs.msg import GazeStatus
    w, _, wait, world, _, _, _ = app
    c, ran, tried, stages = w.calib, [], [], []
    c.kind, c.programs, c.gaze_ok = None, [], True
    monkeypatch.setattr(c, "who_ready", lambda: True)
    monkeypatch.setattr(c, "ready_to_look", lambda: True)
    monkeypatch.setattr(c, "refresh", lambda: None)
    monkeypatch.setattr(c, "ask_live", lambda: pytest.fail("묻는 창"))
    monkeypatch.setattr(c, "run", lambda kind, *cmds: ran.append(cmds[-1]))
    monkeypatch.setattr(c, "start", lambda: tried.append(c.picked()))
    world["node"].create_subscription(GazeStatus, "/cobot2/gaze_status", lambda m: stages.append(m.stage), 10)
    wait(lambda: w.link.stage.get_subscription_count() >= 2)
    w.show_scene()
    return w, c, wait, world, ran, tried, stages


def test_hello_rokey_asks_what_to_set_up_first(setup):
    w, c, wait, world, ran, tried, stages = setup
    w.voice.state = "waiting"
    w.link.asked_setup.emit("no")                                           # 묻지 않은 답은 듣지 않는다
    w.link.asked_live.emit()
    assert w.pages.currentWidget() is w.setup_page
    wait(lambda: stages.count("setup") >= 2 and w.stage is not None)       # 묻는 동안 계속 알린다
    assert "환경 설정" in w.guide.words.text() and "로봇이 움직입니다" in w.guide.more.text() and not ran and not tried
    w.link.asked_setup.emit("no")
    assert "move_robot:=true" in ran[0] and "start:=wait" in ran[0] and not w.setup_timer.isActive()
    w.link.asked_setup.emit("no")                                           # 같은 답이 또 와도 한 번만 켠다
    w.switch_voice_moves()                                                  # '로봇 안 움직임'이면 대기 자세로도 가지 않는다
    w.link.asked_live.emit()
    w.setup_no.click()
    assert len(ran) == 2 and "move_robot:=false" in ran[1] and "start:=wait" not in ran[1]
    w.switch_voice_moves()
    w.link.asked_live.emit()
    w.show_scene()                                                          # 다른 화면으로 가면 그만 묻는다
    wait(lambda: not w.setup_timer.isActive())
    w.link.asked_live.emit()
    w.setup_end = 0.0                                                       # 답이 없으면 닫는다
    wait(lambda: not w.setup_timer.isActive())
    assert w.pages.currentWidget() is w.scene and len(ran) == 2 and not tried and not world["moves"]


def test_setup_by_voice_starts_the_calibration_and_asks_again(setup, monkeypatch):
    w, c, wait, world, ran, tried, _ = setup
    c.now.update(webcam="20260101_000000", failed=None)
    w.link.asked_live.emit()
    w.link.asked_setup.emit("map")
    assert tried == [["table", "wall"]] and w.pages.currentWidget() is w.calib_page and w.setting
    c.keys = ["table", "wall"]
    c.next_step()                                                           # 스캔이 잘 끝났다
    assert w.pages.currentWidget() is w.setup_page and not w.setting
    c.now["webcam"] = None
    w.link.asked_setup.emit("map")
    assert tried[1] == ["table", "wall", "webcam"]
    c.say("안전 검사 실패", "bad")                                           # 잘못되면 그 화면에 남는다
    c.next_step()
    assert w.pages.currentWidget() is w.calib_page
    w.link.asked_live.emit()
    w.link.asked_setup.emit("eyes")
    assert tried[2] == ["gaze"]
    c.before, c.now["gaze"] = dict(file="old"), dict(file="new")
    w.ended("gaze", 0)
    assert w.pages.currentWidget() is w.setup_page
    w.link.asked_setup.emit("eyes")
    monkeypatch.setattr(cw.MotionDialog, "exec_", lambda self: QtWidgets.QDialog.Rejected)       # 안전 확인을 취소했다
    c.keys = ["gaze"]
    assert not c.ask_motion(gaze=True) and not w.setting
    w.ended("gaze", 0)
    assert w.pages.currentWidget() is w.calib_page
    c.kind = "robot"                                                        # 로봇이 일하는 동안에는 묻지 않는다
    w.link.asked_live.emit()
    assert w.pages.currentWidget() is w.calib_page and not world["moves"] and not ran


@pytest.mark.parametrize("stop", ["", "key", "voice"])
def test_start_goes_to_the_waiting_pose_first(robot, monkeypatch, stop):  # noqa: F811
    """"아니요" 뒤에 켜지는 시선 노드: 알린 뒤 대기 자세로 간다. 그 사이 키나 "멈춰"로 막을 수 있다."""
    from cobot2_msgs.msg import GazeStatus
    from test_gaze_robot import FakeScreen
    _, back, world, _, _ = robot
    monkeypatch.setattr(gaze_node, "WAIT_S", 1.0)
    params = [Parameter(k, value=v) for k, v in dict(data_dir=str(world["folder"]), move_robot=True, look_config=str(LOOK), voice=True, start="wait").items()]
    goal = list(back.joints)
    start = back.joints = [goal[0] + 6.0, *goal[1:]]                        # 노드를 켜기 전부터 다른 자세에 있다
    keys, stages = [], []
    world["node"].create_subscription(GazeStatus, "/cobot2/gaze_status", lambda m: stages.append(m.stage), 50)
    node = gaze_node.GazeNode(Tracker(), FakeScreen(lambda: keys.pop() if keys else -1), parameter_overrides=params)
    assert np.allclose(goal, node.robot.plan.wait)
    world["executor"].add_node(node)
    thread = threading.Thread(target=gaze_node.run_screen, args=(node,), daemon=True)
    thread.start()

    def wait(what, seconds=15.0):
        end = time.monotonic() + seconds
        while not what():
            assert time.monotonic() < end, (stages[-5:], node.hint, node.leaving_at, node.first)
            time.sleep(0.005)
    try:
        wait(lambda: node.leaving_at is not None)
        assert np.allclose(back.joints, start) and not world["moves"]       # 알리는 동안에는 움직이지 않는다
        if stop == "key":
            keys.append(27)
        elif stop:
            node.voice.stops += 1
        wait(lambda: "idle" in stages)
        assert "idle" not in stages[:stages.index("moving")]                # 가기 전에 준비됐다고 하지 않는다
        assert np.allclose(back.joints, start if stop else goal, atol=0.5) and bool(world["moves"]) == (not stop) and thread.is_alive()
    finally:
        keys.append(27)
        thread.join(timeout=5)
        node.robot.close()
        world["executor"].remove_node(node)
        node.destroy_node()


def test_every_word_of_the_guide_works():
    """안내에 적은 말을 실제 시선 대화에 넣으면 그 일이 된다."""
    from cobot2_gaze.voice_words import guide
    from test_voice_dialog import World
    does = {"로키": "LOOK", "대기 자세로": "HOME", "맞아": "YES", "취소": "CANCEL", "2번": "NUMBER", "멈춰": "STOP"}
    does |= {"환경 설정": "SETUP_MAP", "초점 설정": "SETUP_GAZE", "아니요": "SETUP_SKIP"}
    seen = set()
    for stage, count, chosen in (("off", 0, False), ("setup", 0, False), ("idle", 0, False), ("idle", 0, True), ("moving", 0, False), ("masking", 0, False),
                                 ("ask", 0, False), ("ask", 1, False), ("ask", 3, False), ("cut", 1, False), ("stopped", 0, False)):
        title, words, _ = guide(stage, count=count, chosen=chosen)
        assert title and words
        for phrase, _ in words:
            for word in phrase.split(" · "):
                w = World()
                asked = []
                w.dialog.launch = lambda asked=asked: asked.append(1) or True
                if chosen:                                                  # 말로 고른 직후
                    w.asking()
                    w.status("idle", result="confirmed")
                    w.sent.clear()
                elif stage != "off":
                    w.status("idle" if stage != "setup" else "off")
                    w.status(stage, 1 if count else 0, count)
                w.quick({"로키": "로 키", "2번": "이 번"}.get(word, word)) or w.sentence(word)      # 짧은 말은 컴퓨터 안에서 먼저 알아듣는다
                got = [a for a, _ in w.sent]
                seen.add(word)
                if word == "헬로 로키":
                    assert asked
                elif word.endswith("줘"):
                    if chosen and word in ("집어줘", "눌러줘"):                # 한 번 더 묻는다
                        assert not w.team and [x for x, _ in guide(stage, question=w.dialog.question)[1]] == ["응", "아니요"]
                        w.quick("응")
                    assert w.team if chosen else got == ["LOOK"] and w.dialog.pending, (stage, word)
                elif word == "아니":
                    assert got == ["KEEP"]
                elif "쪽" in word:
                    assert got == ["DIRECTION"], (stage, word)
                else:
                    assert got == [does[word]], (stage, word, got)
    assert {"왼쪽", "아래쪽", "옮겨줘", "로키, 이거 가져다줘", "눌러줘"} <= seen
    for stage in ("start", "keyboard", "other"):
        assert guide(stage)[1] == []
    assert guide("idle", voice="mic_error")[1] == [] and guide("off", busy=True)[1] == []
    assert "대기 자세로" not in [w for w, _ in guide("idle", robot=False)[1]]


def test_every_word_works_while_holding():
    """물건을 들고 있을 때와 내려놓을 점을 물을 때의 안내도 모두 통한다."""
    from cobot2_gaze.voice_words import guide, POINT
    from test_voice_dialog import Holding, SAY
    says = {"다른 곳에": SAY["where"], "정해진 자리에": SAY["fixed"], "원래 자리에": SAY["origin"]}
    sends = {"로키": "LOOK_PLACE", "맞아": "YES", "취소": "CANCEL", "왼쪽": "DIRECTION", "오른쪽": "DIRECTION", "위쪽": "DIRECTION", "아래쪽": "DIRECTION"}
    seen = set()
    for stage, question in (("idle", "held"), ("point", "")):
        for phrase, _ in guide(stage, count=1, question=question)[1]:
            for word in phrase.split(" · "):
                w = Holding()
                assert w.dialog.question == "held"
                if stage == "point":
                    w.pointing()
                assert w.quick({"로키": "로 키"}.get(word, word)) or w.sentence(word)
                assert w.said[-1] == says[word] if word in says else [a for a, _ in w.sent] == [sends[word]], (stage, word)
                seen.add(word)
    assert seen == {*says, *sends}
    for question in ("fixed", "origin"):
        assert [w for w, _ in guide("idle", question=question)[1]] == ["응", "아니요"]
    for problem, title in POINT.items():
        words = guide("point", count=0, problem=problem)
        assert words[0] == title and "맞아" not in [w for w, _ in words[1]]


def test_guide_follows_the_state(app):
    from cobot2_msgs.msg import GazeStatus, VoiceSentence, VoiceStatus
    w, _, _, _, _, _, _ = app
    w.stage = None
    assert "음성이 꺼져" in w.guide.state.text() and w.guide.isVisible()
    w.on_voice(VoiceStatus(state="waiting"))
    w.on_status(GazeStatus(stage="idle"))
    assert "로키, 이거 옮겨줘" in w.guide.words.text()
    w.on_status(GazeStatus(stage="ask", number=1, count=3))
    assert "맞아" in w.guide.words.text() and "왼쪽" in w.guide.words.text()
    w.on_status(GazeStatus(stage="idle", result_id=1, result="confirmed"))
    assert "집을까요, 누를까요" in w.guide.state.text()
    w.on_sentence(VoiceSentence(status="sent"))
    assert "집을까요, 누를까요" not in w.guide.state.text()
    w.on_voice(VoiceStatus(state="listening", question="press"))
    assert "정말로 눌러줍니까" in w.guide.state.text() and "응" in w.guide.words.text()
    w.on_voice(VoiceStatus(state="listening", question="held"))
    assert "들고 있습니다" in w.guide.state.text()
    w.on_voice(VoiceStatus(state="waiting"))
    w.on_status(GazeStatus(stage="point", count=0, problem="edge", result_id=1))
    assert "테이블 끝" in w.guide.state.text()
    w.on_status(GazeStatus(stage="idle", result_id=2, result="confirmed"))      # 놓을 곳을 정한 것은 물건을 고른 것이 아니다
    assert "집을까요" not in w.guide.state.text()
    w.stage_t -= 10
    w.calib.kind = None
    w.show_guide()
    assert "헬로 로키" in w.guide.words.text()
    w.calib.kind = "live"
    w.switch_cameras()                                                      # 카메라를 꺼도 안내는 남는다
    assert w.guide.isVisible() and not w.cameras.isVisible()
    w.pages.setCurrentWidget(w.calib_page)
    assert not w.guide.isVisible()
