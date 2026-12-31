"""캘리브레이션 창 검증. 화면 없는 Qt, 실제 `scan_node`와 작업 실행기, 가짜 팔만 쓴다. 실제 로봇, 웹캠, 소리는 쓰지 않는다."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
QtWidgets = pytest.importorskip("PyQt5.QtWidgets")

from cobot2_gaze import calibration_window as cw  # noqa: E402
from cobot2_gaze.scan_link import ScanLink  # noqa: E402
from test_gaze_robot import robot  # noqa: E402, F401
from test_gaze_scan import plan, scan  # noqa: E402, F401

PACKAGE = Path(__file__).resolve().parents[1] / "src/cobot2_gaze"
OLD = "20260101_000000_sweep"


@pytest.fixture(scope="session")
def app():
    yield QtWidgets.QApplication.instance() or QtWidgets.QApplication(["test"])


@pytest.fixture
def window(app, scan, monkeypatch):  # noqa: F811
    _, node, back, world, control, _, face, _, _, _ = scan
    monkeypatch.setattr(cw, "get_package_share_directory", lambda _: str(PACKAGE))
    monkeypatch.setattr(cw, "webcam_problem", lambda: "")
    asked = []
    said = dict(motion=True, empty=cw.Box.Yes, where=[])

    class Motion:
        def __init__(self, parent, title, what, items):
            asked.append((what, items))

        def exec_(self):
            return int(said["motion"])
    monkeypatch.setattr(cw, "MotionDialog", Motion)
    monkeypatch.setattr(cw.Box, "question", lambda *a: asked.append(a[1]) or said["empty"])

    class Where(cw.WebcamDialog):
        def exec_(self):
            asked.append(("where", self.info["found"], self.yes is not None))
            do = said["where"].pop(0) if said["where"] else None
            if isinstance(do, tuple):
                self.click(*do)
            return int(do is not None)
    monkeypatch.setattr(cw, "WebcamDialog", Where)
    link = ScanLink()
    w = cw.Window(link, node.store, sys.executable)
    w.show()
    texts, real = [], w.say
    monkeypatch.setattr(w, "say", lambda text, kind="info": texts.append(text) or real(text, kind))
    ends = time.monotonic() + 8
    while not (link.scan_ready() and link.camera_on()) and time.monotonic() < ends:
        time.sleep(0.05)

    def wait(what, seconds=60.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            app.processEvents()
            if what():
                return
            time.sleep(0.01)
        raise AssertionError(f"시간 초과: {texts[-5:]}")
    yield w, wait, world, back, texts, asked, said, face, node, control
    w.kind = None
    w.close()
    link.close()


def test_table_and_wall_from_start_to_end(window):
    w, wait, world, back, texts, asked, said, _, node, _ = window
    world["pace"] = 6.0
    assert w.picked() == ["gaze"] and "필요함" in w.state["gaze"].text()
    w.tick(["table", "wall"])
    assert "약" in w.go_btn.text()
    said["motion"] = False
    w.start()
    wait(lambda: not w.busy() and asked)
    wait(lambda: "취소" in texts[-1])
    assert not world["moves"]
    said["motion"] = True
    w.start()
    wait(lambda: w.kind == "robot")
    assert not w.close() and "닫을 수 없습니다" in texts[-1] and not w.go_btn.isEnabled() and w.stop_btn.isEnabled()
    wait(lambda: not w.busy() and w.session and any("부족" in t or "마쳤" in t for t in texts))
    assert np.allclose(back.joints, plan().home, atol=0.1) and any("초 뒤 로봇이" in t for t in texts) and any("촬영 중" in t for t in texts)
    assert w.bar.isHidden() and "table" in "".join(asked[-1][0:1]) or "부족" in texts[-1] or "테이블이 비어 있었나요?" in asked


def test_after_a_good_scan_cables_then_webcam(window, monkeypatch):
    w, wait, world, _, texts, asked, said, _, node, _ = window
    world["pace"] = 6.0
    monkeypatch.setattr(node.store, "covered", lambda *_: 1.0)
    w.tick(["table", "webcam"])
    said["where"] = [(200, 200), None]                  # 사진에서 한 곳을 누르고, 다음에는 나중에
    w.start()
    wait(lambda: not w.busy() and "아직 확인하지" in texts[-1])
    assert "테이블이 비어 있었나요?" in asked and (world["folder"] / "live_table_clutter.npz").exists()
    where = [a for a in asked if a[0] == "where"]
    assert len(where) == 2 and not where[0][1] and any("다시 계산" in t for t in texts) and any("긴 삐" in t for t in texts)
    assert w.where_btn.isVisibleTo(w) and "실패" in w.state["webcam"].text()


def test_stop_and_return(window):
    w, wait, world, back, texts, _, _, _, _, control = window
    w.tick(["wall"])
    w.start()
    wait(lambda: back._target_joints is not None)
    w.stop()
    wait(lambda: not w.busy())
    assert "멈춘 자리" in texts[-1] and w.back_btn.isVisibleTo(w) and back._target_joints is None and not control._busy
    world["pace"] = 6.0
    w.go_back()
    wait(lambda: not w.busy())
    assert "돌아왔습니다" in texts[-1] and not w.back_btn.isVisibleTo(w) and np.allclose(back.joints, plan().home, atol=0.1)


def test_no_face_and_lost_camera(window):
    w, wait, world, back, texts, _, _, face, node, _ = window
    world["pace"], face["ok"] = 6.0, False
    w.tick(["webcam"])
    w.start()
    wait(lambda: not w.busy() and "선 자리를" in texts[-1])
    assert any("웹캠 앞에 서세요" in t for t in texts)
    w.link.camera_on = lambda: False
    w.tick(["table"])
    w.start()
    assert "카메라를 켠 뒤" in texts[-1] and not w.busy()


def test_people_confirm_and_programs(window, monkeypatch):
    w, wait, world, _, texts, asked, said, _, node, _ = window
    store = node.store
    w.who.setCurrentIndex(w.who.count() - 1)
    w.pick_who()
    assert store.person() == dict(code="P02", glasses=None, codes=["P01", "P02"])
    w.tick(["gaze"])
    w.start()
    assert "안경" in texts[-1] and not w.busy()
    w.glasses.setCurrentIndex(1)
    w.pick_who()
    assert store.user() == "P02-glasses"
    cal = world["folder"] / "scans" / OLD / "webcam_calib"
    cv2.imwrite(str(cal / "where.png"), np.zeros((300, 200, 3), np.uint8))
    (cal / "where.json").write_text(json.dumps(dict(found=True, size=[200, 300], origin=[0, 0], dx=[1, 0], dy=[0, 1])))
    w.refresh()
    assert "확인 필요" in w.state["webcam"].text()
    said["where"] = [True]
    w.confirm_webcam()
    assert json.loads((cal / "webcam_calib.json").read_text())["confirmed"] and store.status()["unconfirmed"] is None

    calls = []
    real = cw.Program
    code = "import json,sys,pathlib; print('hello'); f=pathlib.Path(sys.argv[1]); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(sys.argv[2])"
    good = json.dumps(dict(kind="lens", user="P02-glasses", session=OLD, shift=None, result=dict(model=dict(a=1), deg_mean=0.8)))

    def program(cmd):
        calls.append(cmd)
        if "start:=calibrate" in cmd:
            return real([sys.executable, "-c", code, str(store.calibrations / "20260103_000000.json"), good])
        return real([sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(cw, "Program", program)
    w.tick(["gaze"])
    w.start()
    wait(lambda: not w.busy(), 10)
    assert "마쳤습니다" in texts[-1] and "6곳" in texts[-1] and "move_robot:=true" in calls[0] and "hello" in w.log.toPlainText()
    assert "P02, 안경 안 씀" in asked[-1][1][2]
    monkeypatch.setattr(w, "ask_live", lambda: False)
    w.live()
    assert len(w.programs) == 2 and "move_robot:=false" in calls[2] and not w.robot_running()
    w.stop()
    wait(lambda: not w.busy(), 10)
    w.collect()
    assert calls[-1][2] == "cobot2_gaze.collect_node" and w.busy() and not w.robot_running()
    w.stop()
    wait(lambda: not w.busy(), 10)
    w.test()
    assert calls[-1][2] == "cobot2_gaze.gaze_node" and "start:=test" in calls[-1] and not w.robot_running()
    w.stop()
    wait(lambda: not w.busy(), 10)


def test_hello_rokey_opens_the_live_view(window, monkeypatch):
    from cobot2_msgs.msg import GazeRequest
    w, wait, _, _, texts, _, _, _, node, _ = window
    opened, box = [], cw.QtWidgets.QApplication
    monkeypatch.setattr(w, "live", opened.append)
    pub = node.create_publisher(GazeRequest, "/cobot2/gaze_request", 10)

    def ask(action, age=0.0):
        m, t = GazeRequest(action=action), time.time() - age
        m.header.stamp.sec, m.header.stamp.nanosec = int(t), int(t % 1 * 1e9)
        pub.publish(m)
    wait(lambda: pub.get_subscription_count() == 1, 10)
    ask(GazeRequest.LOOK), ask(GazeRequest.OPEN, age=5)
    ask(GazeRequest.OPEN)
    wait(lambda: opened, 10)
    monkeypatch.setattr(box, "activeModalWidget", staticmethod(lambda: w))          # 확인 창이 떠 있는 동안에는 켜지 않는다
    ask(GazeRequest.OPEN)
    end = time.monotonic() + 0.5
    wait(lambda: time.monotonic() > end)
    assert opened == [True]                                                # 묻지 않고 로봇 움직임으로 켠다


def test_camera_panel_and_lost_node(window):
    w, wait, world, _, texts, _, _, _, node, _ = window
    w.show_cam(True)
    wait(lambda: w.cam.view.pixmap() is not None, 10)
    w.show_cam(False)
    assert w.link.sub is None
    w.show_help(), w.show_log(True)
    w.kind = "robot"
    w.link.scan_ready = lambda: False
    wait(lambda: not w.busy(), 10)
    assert "비상정지" in texts[-1]


def test_dialogs(app, tmp_path):
    m = cw.MotionDialog(None, "a", "b", ["1", "2"])
    m.boxes[0].setChecked(True)
    assert not m.ok.isEnabled()
    m.boxes[1].setChecked(True)
    assert m.ok.isEnabled()
    cv2.imwrite(str(tmp_path / "where.png"), np.zeros((300, 200, 3), np.uint8))
    (tmp_path / "where.json").write_text(json.dumps(dict(found=False, size=[200, 300], origin=[199, 0], dx=[0, 1], dy=[-1, 0])))
    d = cw.WebcamDialog(None, tmp_path)
    d.click(10, 20)
    assert d.yes is None and d.pixel == (179, 10) and cw.clock(118) == "2분" and cw.clock(75) == "1분 20초"


def test_opencv_does_not_break_the_window(monkeypatch):
    from cobot2_gaze import calibration_window
    monkeypatch.setenv("QT_QPA_PLATFORM_PLUGIN_PATH", "/x/site-packages/cv2/qt/plugins")
    monkeypatch.setenv("QT_QPA_FONTDIR", "/x/fonts")
    calibration_window.use_own_qt()
    assert "QT_QPA_PLATFORM_PLUGIN_PATH" not in os.environ and os.environ["QT_QPA_FONTDIR"] == "/x/fonts"
