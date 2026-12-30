"""gaze_robot 화면 테스트. 로봇과 카메라는 켜지 않는다.

받은 코드를 임시 폴더에 복사하고, 로봇을 움직이는 scan_sweep.py 와 robot_look.py 는 가짜로 바꿔서 본다.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PyQt5.QtCore import QPoint, Qt, QTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QCheckBox, QDialog, QPushButton, QTabWidget, QWidget

from gaze_robot import gaze_panel

REAL = Path(gaze_panel.__file__).resolve().parent
# 가짜 로봇 프로그램: 명령을 받으면 30초 동안 움직이는 척한다. 움직이다 멈추면 halted 파일에 남긴다.
FAKE_ROBOT = '''
import json, os, signal, sys, threading, time
from pathlib import Path
LOG = Path(__file__).with_name("halted")
def say(**d): print(json.dumps(d), flush=True)
todo, alive = [], [True]
def listen():
    for line in sys.stdin: todo.append(json.loads(line))
    alive[0] = False
    os.kill(os.getpid(), signal.SIGINT)
threading.Thread(target=listen, daemon=True).start()
say(state="ready", away=False)
while alive[0]:
    moving = False
    try:
        time.sleep(0.02)
        if todo:
            print_cmd = todo.pop(0)
            say(state="moving", cmd=print_cmd["cmd"], away=True); moving = True
            time.sleep(30)
    except KeyboardInterrupt:
        if moving:
            with LOG.open("a") as f: f.write("halt\\n")
        try: say(state="failed", why="stopped by hand", stopped=moving, away=True)
        except OSError: pass
'''
# 가짜 시선 화면: 진짜 gaze_confirm.py 로 로봇을 부른다.
FAKE_LIVE = '''
import sys, cv2, numpy as np
import gaze_confirm as gc
print("limit", gc.gaze_sam.Sam.LIMIT, "args", *sys.argv[1:], flush=True)
robot = gc.RobotLook()
cv2.namedWindow("live", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("live", lambda e, x, y, *_: print("click", x, y, flush=True))
ask = None
while True:
    cv2.imshow("live", np.full((400, 800, 3), 200, np.uint8))
    k = cv2.waitKeyEx(10)
    if ask:
        ask.step([], k)
        if ask.over: ask = None
        continue
    if k >= 0: print("key", k, flush=True)
    if k == 32 and robot.state == "ready":
        ask = gc.Confirm("table", [], {}, None, robot, home="back")
    if k == ord("t"): cv2.imshow("look order", np.zeros((100, 200, 3), np.uint8))
    if k == ord("q"): break
robot.close()
'''
FAKE_SCAN = '''
import sys, time
from pathlib import Path
here = Path(__file__).parent
print("session /tmp/none")
with (here / "scans_run").open("a") as f: f.write(" ".join(sys.argv[1:]) + "\\n")
if "--check" in sys.argv:
    print("check only: the robot did not move"); sys.exit()
try:
    print("[1/9] first", flush=True)
    time.sleep(30)
except KeyboardInterrupt:
    print("STOP: interrupted")
    (here / "halted").write_text("halt")
'''


def until(check, seconds=15):
    end = time.time() + seconds
    while not check() and time.time() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert check()


@pytest.fixture
def source(tmp_path, monkeypatch):
    folder = tmp_path / "gaze_robot"
    shutil.copytree(REAL if (REAL / "robot_scan").exists() else gaze_panel.SOURCE, folder,
                    ignore=shutil.ignore_patterns(".venv*", "scans", "results", "models", "__pycache__", "*.task"))
    scan = folder / "robot_scan"
    for name, text in (("robot_look.py", FAKE_ROBOT), ("gaze_live.py", FAKE_LIVE), ("scan_sweep.py", FAKE_SCAN)):
        (scan / name).write_text(text)
    (scan / "live_table.py").write_text("import time\nprint('table on', flush=True)\ntime.sleep(60)\n")
    monkeypatch.setattr(gaze_panel, "SOURCE", folder)
    for name in ("calib_ui", "person"):
        sys.modules.pop(name, None)
    yield folder
    for name in ("calib_ui", "person"):
        sys.modules.pop(name, None)


@pytest.fixture
def panel(source, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(gaze_panel, "missing_things", lambda: [])
    monkeypatch.setattr(gaze_panel, "connect_files", lambda: (source / "results").mkdir(exist_ok=True))
    app = QApplication.instance() or QApplication([])
    panel, tabs, lines = gaze_panel.GazePanel(), QTabWidget(), []
    tabs.addTab(QWidget(), "사진")
    tabs.addTab(panel, "gaze_robot")
    tabs.setCornerWidget(panel.stop_button)
    tabs.resize(900, 700)
    tabs.setCurrentWidget(panel)
    tabs.show()
    monkeypatch.setattr(gaze_panel.log, "info", lambda text, *args: lines.append(text % args))
    ui = sys.modules["calib_ui"]
    monkeypatch.setattr(ui, "running_others", lambda robot=True: [])
    monkeypatch.setattr(ui, "camera_on", lambda: True)
    panel.tabs, panel.lines, panel.app, panel.scan = tabs, lines, app, source / "robot_scan"
    yield panel
    panel.close_process()
    tabs.close()


@pytest.fixture
def live(panel):
    panel.calib.live_robot = True
    panel.calib.launch("live", [["/usr/bin/python3", panel.scan / "live_table.py"],
                                ["/usr/bin/python3", panel.scan / "gaze_live.py", "--robot"]])
    until(lambda: panel.pages.currentWidget() is panel.live_page and any("'ready'" in x for x in panel.lines))
    return panel


def answer(accept, seen):
    """로봇을 움직이기 전에 나오는 확인 창에 답하기"""
    def act():
        box = QApplication.activeModalWidget()
        if not isinstance(box, QDialog):
            return QTimer.singleShot(50, act)
        go = next(b for b in box.findChildren(QPushButton) if b.text() == "로봇 시작")
        seen.append(go.isEnabled())
        for tick in box.findChildren(QCheckBox) if accept else []:
            tick.setChecked(True)
        go.click() if accept else box.reject()
    QTimer.singleShot(50, act)


def scans(panel):
    file = panel.scan / "scans_run"
    return file.read_text().splitlines() if file.exists() else []


def choose_table(panel):
    for key, box in panel.calib.box.items():
        box.setChecked(key == "table")


def test_opening_never_starts_anything(panel):
    panel.check()
    QTest.qWait(200)
    assert panel.pages.currentWidget() is panel.calib_page
    assert not panel.running() and not panel.stop_button.isVisible() and not scans(panel)


def test_robot_moves_only_after_the_second_answer(panel):
    choose_table(panel)
    seen = []
    answer(False, seen)
    panel.calib.go_btn.click()
    until(lambda: seen and not panel.running())
    QTest.qWait(200)
    assert seen == [False] and len(scans(panel)) == 1 and "--check" in scans(panel)[0]      # 계산만 했음


def test_stop_button_stops_the_scan_from_the_other_tab(panel):
    choose_table(panel)
    answer(True, [])
    panel.calib.go_btn.click()
    until(lambda: len(scans(panel)) == 2 and any("[1/9]" in x for x in panel.lines))
    panel.tabs.setCurrentIndex(0)
    assert panel.stop_button.isVisible()
    panel.stop_button.click()
    until(lambda: not panel.running())
    assert (panel.scan / "halted").exists() and not panel.stop_button.isVisible()


def test_keys_and_clicks_reach_the_live_view(live):
    assert any(x.startswith("limit 180.0 args --robot") for x in live.lines)
    for key, code in ((Qt.Key_Y, 121), (Qt.Key_3, 51), (Qt.Key_Left, 65361), (Qt.Key_Return, 13), (Qt.Key_Escape, 27)):
        live.lines.clear()
        QTest.keyClick(live, key)
        until(lambda: f"key {code}" in live.lines)
    assert live.running()                            # Esc 가 보정 창의 정지로 새지 않음
    live.view.resize(400, 400)                       # 그림 800x400 이 400x200 으로 가운데에 보임
    QTest.mouseClick(live.view, Qt.LeftButton, pos=QPoint(100, 150))
    until(lambda: "click 200 100" in live.lines)
    QTest.keyClick(live, Qt.Key_T)
    until(lambda: live.side is not None and live.side.isVisible())


def moving(live):
    QTest.keyClick(live, Qt.Key_Space)
    until(lambda: any("'moving'" in x for x in live.lines))


def test_stop_button_stops_only_the_robot(live):
    moving(live)
    live.tabs.setCurrentIndex(0)
    start = time.time()
    live.stop_button.click()
    until((live.scan / "halted").exists)
    assert time.time() - start < 1 and live.running()


def test_any_key_stops_a_moving_robot(live):
    moving(live)
    QTest.keyClick(live, Qt.Key_F5)
    until((live.scan / "halted").exists)


def test_key_on_the_other_tab_only_stops(live):
    moving(live)
    live.tabs.setCurrentIndex(0)
    QTest.keyClick(live.tabs, Qt.Key_Right)         # 사진 넘기기에 쓰는 키
    QTest.qWait(300)
    assert not (live.scan / "halted").exists()
    QTest.keyClick(live.tabs, Qt.Key_Return)
    until((live.scan / "halted").exists)
    assert "key 13" not in live.lines


def test_closing_the_program_stops_the_robot(live):
    moving(live)
    live.close_process()
    assert not live.running() and (live.scan / "halted").read_text() == "halt\n"


def test_lost_screen_stops_the_robot(live):
    """음성 프로그램이 갑자기 꺼져 연결이 끊겨도 로봇을 멈춘다."""
    moving(live)
    live.link.abort()
    until((live.scan / "halted").exists)
    until(lambda: not live.running())
    assert live.pages.currentWidget() is live.calib_page


def test_killed_program_stops_the_scan(source):
    """음성 프로그램이 강제로 꺼지면 촬영도 멈춘다 (글을 받을 곳이 없어도)."""
    parent = subprocess.Popen([sys.executable, "-c", f"""
import subprocess, time
subprocess.Popen(["/usr/bin/python3", {str(source / "in_app_scan_sweep.py")!r}], stdout=subprocess.PIPE,
                 stderr=subprocess.STDOUT, start_new_session=True)
time.sleep(60)
"""])
    until((source / "robot_scan/scans_run").exists)
    time.sleep(0.5)
    parent.kill()
    parent.wait()
    until((source / "robot_scan/halted").exists)


def test_missing_things_are_shown_and_block_start(source, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gaze_panel, "missing_things", lambda: ["SAM 2 모델 파일: /없음/sam.pt"])
    panel = gaze_panel.GazePanel()
    assert app and "/없음/sam.pt" in panel.need.text()
    assert panel.calib is None and panel.pages.currentWidget() is panel.need_page
    panel.close_process()


def test_missing_list_reads_config(source, monkeypatch):
    config = source / "gaze_config.py"
    config.write_text(config.read_text() + "\nEYETRACK = Path('/none')\nWEBCAM = '없는 웹캠'\n")
    text = "\n".join(gaze_panel.missing_things())
    assert "/none/face_landmarker.task" in text and "없는 웹캠" in text and "robot_scan" not in text


def test_links_are_made_once_and_nothing_is_replaced(source):
    (source / "face_landmarker.task").write_text("mine")
    gaze_panel.connect_files()
    gaze_panel.connect_files()
    assert (source / "face_landmarker.task").read_text() == "mine"
    assert (source / gaze_panel.MOUNT).is_file() and (source / ".venv-map/bin/python").is_symlink()


def workspace(folder, package):
    (folder / package / "share" / package).mkdir(parents=True)
    (folder / "setup.bash").write_text("")
    return folder / "setup.bash"


def test_robot_packages_are_found_anywhere(source, tmp_path, monkeypatch):
    """사용자 이름과 워크스페이스 위치가 달라도 찾고, 여러 개면 팀이 정한 위치가 먼저다."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("AMENT_PREFIX_PATH", "GAZE_ROBOT_SETUP", "GAZE_TEAM_SETUP"):
        monkeypatch.delenv(name, raising=False)
    find = lambda: gaze_panel.read_config()["ROBOT_SETUP"]
    assert find() is None and any("dsr_msgs2" in text for text in gaze_panel.missing_things())
    other = workspace(tmp_path / "home/work/robot/install", "dsr_msgs2")
    assert find() == other
    loaded = workspace(tmp_path / "elsewhere/install", "dsr_msgs2")
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(loaded.parent / "dsr_msgs2"))
    assert find() == loaded
    team = workspace(tmp_path / "home/cobot2_ws/install", "dsr_msgs2")
    assert find() == team
    monkeypatch.setenv("GAZE_ROBOT_SETUP", str(other))
    assert find() == other


def test_links_still_work_after_moving_the_folder(source, tmp_path):
    gaze_panel.connect_files()
    moved = source.rename(tmp_path / "moved")
    assert (moved / gaze_panel.MOUNT).is_file()


def test_screen_shows_short_paths(source):
    assert gaze_panel.short(source.parent / "model/a.pt") == f"{source.parent.name}/model/a.pt"
    assert gaze_panel.short(Path.home() / "a") == "~/a"
