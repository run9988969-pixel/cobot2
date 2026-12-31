"""`cobot2_gaze`의 정확도 검사, 학습 자료 모으기, 하루 정리 검증. 웹캠, 소리, 창, 로봇은 쓰지 않는다."""

from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np
import pytest

from cobot2_gaze import accuracy, collect
from cobot2_gaze.accuracy import AccuracyTest, check, evaluate, report, yaw_pitch
from cobot2_gaze.daily_report import measure, write
from cobot2_gaze.dot_pictures import draw_guide, draw_look_here, draw_result
from cobot2_gaze.dots import find_stickers, table_points
from cobot2_gaze.gaze_geometry import vec
from cobot2_gaze.gaze_model import Look
from cobot2_gaze.tuning import Tuning
from test_gaze_package import EYE, FakeScreen, live, make_data  # noqa: F401  live는 pytest가 쓴다

BOX, PLACES = (0, 900, -300, 300), [(x, y) for y in (-200, 0, 200) for x in (200, 450, 700)]


def table_picture(places=PLACES):
    img = np.full((600, 900, 3), 235, np.uint8)
    for i, (x, y) in enumerate(places):
        cv2.circle(img, (x, 300 - y), 5, [(0, 0, 220), (200, 60, 0), (0, 160, 0)][i % 3], -1)
    return img


def look(target, bias=(0.0, 0.0), t=0.0, eye=EYE):
    g = np.asarray(target, float) - eye
    y, p = yaw_pitch(g) - np.radians(bias)
    return Look(t, np.asarray(eye, float), np.eye(3), y, p, np.zeros(3))


def test_dots_and_stickers():
    dots, why = table_points(table_picture(), BOX, BOX)
    assert not why and np.allclose([d["pos"] for d in dots], PLACES, atol=1.5) and dots[3]["row"] == 1 and "맨 앞줄" in dots[0]["words"]
    assert table_points(table_picture([]), BOX, BOX)[1] and "몰려" in table_points(table_picture([(200, 0), (240, 0), (280, 0), (320, 0)]), BOX, BOX)[1]
    assert not table_points(table_picture(), BOX, (0, 900, 100, 300))[0]          # 테이블 옆 박스의 점은 세지 않는다
    wall = np.full((600, 1200, 3), 230, np.uint8)
    for u in (300, 600, 900):
        cv2.circle(wall, (u, 200), 12, (0, 200, 0), -1)
    s = find_stickers(wall, (-700, 500, 0, 600), 927)
    assert np.allclose([x["pos"] for x in s], [(927, y, 400) for y in (200, -100, -400)], atol=1.5) and "오른쪽 끝" in s[-1]["words"]
    assert draw_look_here(10, [0, 9], dots, s, BOX, busy=False, face=True, problem="").shape[2] == 3


@pytest.mark.parametrize("ahead", [0, 1])
def test_accuracy_finds_the_bias(ahead):
    dots, _ = table_points(table_picture(), BOX, BOX)
    sounds, bias = [], (4.0, -3.0)
    t = AccuracyTest(dots, 0.0, 0.0, sounds.append)
    rng = np.random.default_rng(0)
    for now in np.arange(0, 60, 0.05):
        t.step(now)
        if t.over:
            break
        k = min(max(t.k, 0) + ahead, 8)
        t.add(look(t.targets[k] + rng.normal(0, 2, 3), bias))
    assert t.over and sounds == ["done", "done", "ready", "done", "done", "ready", "done", "done", "end"] and not t.samples[0][0]
    res = evaluate(t.samples, t.targets, np.eye(4))
    assert abs(res["bias_yaw_deg"] - 4) < 0.6 and abs(res["bias_pitch_deg"] + 3) < 0.6 and abs(res["order_shift"]) == ahead
    assert res["raw"]["mm_median"] > 40 > 15 > res["corrected"]["mm_median"] and "치우침" in report(res)
    now = check(t.samples, t.targets, np.eye(4), lambda Rn, y, p: Rn.T @ vec(y + np.radians(4), p - np.radians(3)), res["order_shift"])
    assert now["corrected"]["mm_median"] < 15 and now["corrected"]["right_hole"] == 1.0
    assert draw_guide(dots, BOX, '1번 점', 0, True).shape == draw_result(now, BOX).shape == draw_result(res, BOX).shape
    assert evaluate(t.samples[:30], t.targets, np.eye(4)) is None and "못했습니다" in report(None)


def test_tuning():
    t = Tuning()
    assert not t.used and t.shift(0.1, 0.2) == (0.1, 0.2)
    t.yaw, t.pitch = 0.5, 1.0
    assert t.used and np.allclose(np.degrees(t.shift(0, 0)), (0.5, 1.0))


def test_accuracy_test_through_the_screen(live, monkeypatch):  # noqa: F811
    """점이 있으면 재고 저장하고, 없으면 이유를 보여 준다. 결과는 사람이 닫을 때까지 남는다."""
    from cobot2_gaze import gaze_node
    gaze, _, folder = live
    for name, v in dict(LEAD_S=0.3, SETTLE_S=0.05, COLLECT_S=0.35).items():
        monkeypatch.setattr(accuracy, name, v)
    screen, start = gaze.screen, time.time()
    gaze.first, gaze.test.beep = "test", lambda kind: None
    screen.press = lambda: 27 if "result" in screen.shown else -1
    assert gaze.test.problem
    gaze_node.run_screen(gaze)
    assert screen.shown == ["result"] and not list((folder / "results/gaze_table_test").glob("*.json"))

    gaze.test.dots, gaze.test.problem = table_points(table_picture(), BOX, BOX)
    screen.shown.clear()

    def key():
        assert time.time() - start < 20
        run = gaze.test.run
        if run is not None and 0 <= run.k < 9:
            gaze.tracker.target = run.targets[run.k]
        return 27 if "result" in screen.shown else -1
    screen.press = key
    gaze_node.run_screen(gaze)
    assert set(screen.shown) == {"test", "result"} and screen.shown.count("test") >= 18
    f = sorted((folder / "results/gaze_table_test").glob("*.json"))[-1]
    d = json.loads(f.read_text())
    assert d["kind"] == "test" and d["result"]["raw"]["mm_median"] < 5 and f.with_suffix(".png").exists()
    assert gaze.store.latest_calibration(gaze.user) is None and gaze.store.status()["gaze"] is None        # 보정으로 쓰이지 않는다
    assert np.allclose(gaze.store.tested_bias(gaze.user), 0, atol=0.3)


def test_collect_node(tmp_path, monkeypatch):
    """앱이 보여 줄 그림을 보내고, 앱의 키로 한 바퀴를 한다. 얼굴 사진은 자료 폴더에만 남는다."""
    os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    import rclpy
    from cobot2_gaze import collect_node
    from rclpy.parameter import Parameter
    make_data(tmp_path)
    monkeypatch.setattr(collect, "beep", lambda kind: None)
    monkeypatch.setattr(collect, "WAIT_S", 0.02)
    monkeypatch.setattr(collect, "COLLECT_S", 0.3)
    monkeypatch.setattr(collect_node, "find_stickers", lambda *a: [])

    class Tracker:
        face, scale, target = np.full((224, 224, 3), 128, np.uint8), 1.0, (450, 0, 0)

        def read(self, now):
            time.sleep(0.005)
            return np.zeros((720, 1280, 3), np.uint8), look(self.target, t=now)
    rclpy.init()
    node = None
    try:
        params = [Parameter("data_dir", value=str(tmp_path))]
        with pytest.raises(RuntimeError):                                  # 테이블에 점이 없다
            collect_node.CollectNode(Tracker(), FakeScreen(), parameter_overrides=params)
        monkeypatch.setattr(collect_node, "table_points", lambda *a: table_points(table_picture(), BOX, BOX))
        node = collect_node.CollectNode(Tracker(), FakeScreen(), parameter_overrides=params)
        start, training = time.time(), node.store.training
        node.screen.press = lambda: 27 if collect.finished(training) or time.time() - start > 30 else 32
        collect_node.run_screen(node)
        assert len(collect.finished(training)) == 1 and len(list(training.glob("*/look_*.npz"))) == 9 and set(node.screen.shown) == {"collect"}
        (training / "empty").mkdir()
        node.clean()
        assert not (training / "empty").exists() and "1바퀴 끝" in collect.status(training)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def test_collect_round(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "beep", lambda kind: None)
    dots, _ = table_points(table_picture(), BOX, BOX)
    c = collect.Round(dots, [], 0.0, np.eye(4), lambda Rn, y, p: Rn.T @ vec(y, p), tmp_path, seed=1)
    face, now = np.full((224, 224, 3), 128, np.uint8), 0.0

    def see(target, n=20, shake=0.0):
        nonlocal now
        c.press(now)
        for i in range(n):
            now += 2.0 / n
            c.add(look(np.add(target, [shake * (i % 2), 0, 0]), (2.0, 0.0)), face, now)
            c.step(now)
    see((0, 0, 0), n=3)
    assert "얼굴" in c.problem and len(c.todo) == 9
    see(c.targets[c.todo[0]], shake=150)
    assert "눈이" in c.problem
    first = c.todo[0]
    see(c.targets[first])
    assert c.done == [first] and not c.problem
    d = np.load(c.last)
    assert 0.3 < float(d["off_deg"]) < 2.1 and len(collect.faces(c.last)) == len(d["yaw"]) and np.allclose(np.degrees(d["want"][:, 0] - d["yaw"]), 2, atol=0.1)
    c.back()
    assert c.todo[0] == first and not list(tmp_path.glob("*.npz"))
    while c.todo:
        see(c.targets[c.todo[0]])
    c.finish(place="평소 자리", how="편하게")
    data = tmp_path.parent
    assert "9곳" in collect.status(data) and collect.draw_intro(0, True).shape == collect.draw_intro(99, False).shape


def test_daily_report(tmp_path):
    store = make_data(tmp_path)
    store.set_person("P01", None)
    for i in range(6):
        point = np.array([300 + 50 * i, 0, 0])
        store.log_confirmed(user="P01", session="20260101_000000_sweep", surface="table", kind="thing", name="물건", point=point.tolist(), measured=True, cut=False,
                            off_deg=2.0, first=i > 0, offered=True, eye=EYE.tolist())
    store.log_confirmed(user="P02", session="", surface="table", kind="thing", name="남의 것", point=[0, 0, 0], measured=True, cut=False, off_deg=9, eye=[1, 1, 1])
    store.log_confirmed(user="P01", session="", surface="wall", kind="thing", name="예전 기록", point=[927, 0, 300], measured=False, cut=False, gaze_point=[927, 40, 300], eye=EYE.tolist())
    for cmd, state, hand, why in (("look", "arrived", False, ""), ("back", "back", False, ""), ("look", "failed", True, "멈췄습니다"), ("look", "failed", False, "벽")):
        store.log_robot(cmd=cmd, state=state, moved=True, seconds=8.0, by_hand=hand, why=why)
    day = time.strftime("%Y%m%d")
    table, test, total, _ = measure(store, day, store.user())
    assert total == len(test) == 7 and table["first_guess"]["value"] == 5 / 6 and abs(table["wall_median_mm"]["value"] - 40) < 1e-6
    assert table["trips_ok"]["value"] == 2 / 3 and table["stops_ok"]["ok"] and table["wait_s"]["value"] == 8
    text = write(day, table, test, total, None)
    assert "| 첫 후보가 맞은 비율 | 83% | 90% 이상 | 미달 | 6 |" in text and "남의 것" not in text


def test_bias_of_a_test_is_only_used_without_a_calibration(tmp_path):
    store = make_data(tmp_path)
    assert store.tested_bias("P01") is None
    store.save_test(dict(user="P01", kind="test", result=dict(bias_yaw_deg=1.0, bias_pitch_deg=2.0)))
    assert store.tested_bias("P01+glasses") == (1.0, 2.0) and store.tested_bias("P02") is None
