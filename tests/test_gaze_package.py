"""`cobot2_gaze` 검증. 웹캠, 시선 모델, 로봇 없이 가짜 카메라와 로봇 위치(TF)로 확인한다. 실제 사람의 자료는 쓰지 않는다."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import threading
import time

import cv2
import numpy as np
import pytest

from cobot2_gaze import calibration as cal
from cobot2_gaze.data_store import DataStore, fits
from cobot2_gaze.gaze_geometry import angle, Dwell, hit, pick, to_pixel, vec
from cobot2_gaze.question import HEAD, Question, too_far
from cobot2_gaze.table_map import Table
from cobot2_gaze.thing_finder import things
from cobot2_gaze.wrist_photo import UprightView, WristPhoto

SRC = Path(__file__).resolve().parents[1] / "src/cobot2_gaze/cobot2_gaze"
PURE = ("accuracy", "arm_model", "beep", "calibration_words", "collect", "daily_report", "dot_pictures", "dots", "face_frame", "mosaic", "scan_files", "scan_plan",
        "json_files", "table_learning", "tuning", "webcam_pose", "calibration", "data_store", "gaze_geometry", "gaze_model", "korean_text", "lens_looks", "live_view", "voice_words", "look_flow", "look_plan",
        "question", "table_map", "thing_finder", "wrist_photo")
ONLY = {"import json": ("json_files",), "imshow": (), "namedWindow": (), "waitKey": (), "PyQt5": ("app_link", "calibration_window", "camera_views", "gaze_app", "scan_link", "scene_view", "solid_view", "voice_bar", "voice_guide")} | dict(subprocess=("beep", "calibration_window"), ManualMove=("arm_mover",), emergency_stop=("arm_mover", "app_link"))      # 이 말은 이 파일에만 있어야 한다: JSON 파일, 창, 소리 재생, 로봇 이동과 정지
W, H, F = 640, 480, 400.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
CAMERA = np.array([[1, 0, 0, 500.0], [0, -1, 0, 0.0], [0, 0, -1, 500.0], [0, 0, 0, 1]])      # 테이블 위 500 mm에서 아래를 본다
BLOCKS = [(420.0, 60.0, 40.0), (600.0, -50.0, 40.0)]                                         # x, y, 높이. 한 변 60 mm
EYE = np.array([500.0, -700.0, 450.0])


class FakeScreen:
    """앱 대신 쓰는 화면. press() → 누른 글자의 번호 (-1 = 없음) 또는 방향키 이름"""

    def __init__(self, press=lambda: -1):
        self.press, self.shown, self.told, self.clicks = press, [], [], {}

    def open(self, name, click=None):
        self.clicks[name] = click

    def close(self, name):
        self.clicks.pop(name, None)

    def show(self, name, picture):
        assert picture.ndim == 3
        self.shown.append(name)

    def webcam(self, draw):
        assert draw().ndim == 3

    def tell(self, **d):
        self.told.append(d)

    def key(self, ms):
        time.sleep(0.01)
        k = self.press()
        return (0, k) if isinstance(k, str) else (k, None)


def scene():
    """(사진, 깊이, 조각들)"""
    image, depth, masks = np.full((H, W, 3), 200, np.uint8), np.full((H, W), 500.0, np.float32), []
    for (x, y, z), color in zip(BLOCKS, ((40, 40, 220), (220, 80, 40))):
        far = 500 - z
        u, v, r = F * (x - 500) / far + W / 2, F * -y / far + H / 2, F * 30 / far
        box = slice(round(v - r), round(v + r)), slice(round(u - r), round(u + r))
        image[box], depth[box] = color, far
        masks.append(np.zeros((H, W), bool))
        masks[-1][box] = True
    return image, depth, masks


def toward(point):
    g = np.asarray(point, float) - EYE
    return g / np.linalg.norm(g)


# ------------------------------------------------------------------ 구조 ---
def test_layers_and_no_shortcuts():
    for f in SRC.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        for bad in ("/dev/shm", "/home/", ".venv", "std_msgs", "sys.path", "ExecuteTask", "dsr_msgs2", "dsr01", "onrobot"):
            assert bad not in text, f"{f.name}: {bad}"
        for word, owner in ONLY.items():
            assert word not in text or f.stem in owner, f"{f.name}: {word}"
        if f.stem in PURE:
            names = [n.name for x in ast.walk(ast.parse(text)) if isinstance(x, ast.Import) for n in x.names]
            names += [x.module or "" for x in ast.walk(ast.parse(text)) if isinstance(x, ast.ImportFrom)]
            assert not [n for n in names if re.match(r"rclpy|cobot2_msgs|sensor_msgs|tf2_ros", n)], f.name


# ------------------------------------------------------------------ 계산 ---
def test_gaze_hits_table_and_wall():
    kind, p = hit(EYE, toward((400, 100, 0)), 0.0, (0, 900, -300, 300), 927, (-700, 500, 0, 600))[1:]
    assert kind == "table" and np.allclose(p, (400, 100, 0), atol=1e-6)
    kind, p = hit(EYE, toward((927, 200, 300)), 0.0, (0, 900, -300, 300), 927, (-700, 500, 0, 600))[1:]
    assert kind == "wall" and np.allclose(p, (927, 200, 300), atol=1e-6)
    assert hit(EYE, np.array([0, -1.0, 0]), 0.0, (0, 900, -300, 300), 927, (-700, 500, 0, 600)) is None


def test_pick_and_dwell():
    objs = [dict(id="1", x=420, y=60, height=40, size=(60, 60)), dict(id="2", x=600, y=-50, height=40, size=(60, 60), at_edge=True)]
    assert pick(EYE, toward((420, 60, 20)), objs, 5.0)[0]["id"] == "1"
    assert pick(EYE, toward((600, -50, 20)), objs, 5.0)[0] is None          # 가장자리의 것은 손일 수 있다
    d = Dwell()
    assert [d.add(0.1 * i, "1") for i in range(8)][-1] == "1" and d.add(0.8, None) == "1"


def test_to_pixel_behind_camera():
    assert to_pixel((500, 0, 900), K, CAMERA, (W, H)) == (None, None, False)
    u, v, inside = to_pixel((500, 0, 0), K, CAMERA, (W, H))
    assert inside and np.allclose((u, v), (W / 2, H / 2))


def make_data(root):
    scan = root / "scans" / "20260101_000000_sweep"
    for d in ("webcam_calib", "mosaic"):
        (scan / d).mkdir(parents=True)
    (scan / "webcam_calib/webcam_calib.json").write_text(json.dumps(dict(T_base_webcam=np.eye(4).tolist(), K=[[900, 0, 640], [0, 900, 360], [0, 0, 1]])))
    (scan / "mosaic/mosaic.json").write_text(json.dumps(dict(px_mm=1.0, table=dict(x_mm=[0, 900], y_mm=[-300, 300], covered=1.0),
                                                             wall=dict(x_mm=927, y_mm=[-700, 500], z_mm=[0, 600], covered=1.0))))
    cv2.imwrite(str(scan / "mosaic/table_raw.png"), np.full((600, 900, 3), 120, np.uint8))
    cv2.imwrite(str(scan / "mosaic/wall_raw.png"), np.full((600, 1200, 3), 150, np.uint8))
    np.savez(root / "live_table_setup.npz", empty=np.zeros((120, 180), np.float32), mask=np.zeros((H, W), bool), T_tool0_camera=np.eye(4), box=[0, 900, -300, 300])
    return DataStore(root)


def test_data_store(tmp_path):
    with pytest.raises(FileNotFoundError):
        DataStore(tmp_path / "none")
    store = make_data(tmp_path)
    m = store.maps()
    assert m.table_box == (0, 900, -300, 300) and m.wall_x == 927 and not m.old_webcam and store.user() == "P01"
    assert fits("P01", "P01+glasses") and not fits("P01+glasses", "P01-glasses") and fits(None, "P01") and not fits(None, "P02")
    store.log_confirmed(name="물건")
    assert json.loads((tmp_path / "results/gaze_confirmed.jsonl").read_text())["name"] == "물건"


def test_calibration_learns_and_reloads(tmp_path):
    store, rng = make_data(tmp_path), np.random.default_rng(1)
    turn = cv2.Rodrigues(np.array([0.3, 2.0, 0.4]))[0]
    z = cal.Zero(store, "P01", "s", 70.0)
    z.shift = [0.0, 0.0]
    for i in range(4):
        true = toward((300 + 150 * (i % 2), 200, 100 + 200 * (i // 2)))
        z.add(str(i), turn.T @ true, true, True)
    z.refit()
    z.save()
    assert store.latest_calibration("P01+glasses") == z.file and store.latest_calibration("P02") is None
    again = cal.Zero.load(store, z.file, 70.0)
    for _ in range(5):
        p = rng.uniform((200, -200, 0), (800, 300, 100))
        way = turn.T @ toward(p)
        assert angle(cal.apply(again.model, way), toward(p)) < 0.1
        yaw, pitch = np.arctan2(-way[0], -way[2]), np.arcsin(-way[1])
        off, used = again.learn(dict(Rn=np.eye(3).ravel(), yaw=yaw, pitch=pitch, eye=EYE), p)
        assert used and off < 0.1
    assert again.learn(dict(Rn=np.eye(3).ravel(), yaw=0.0, pitch=0.0, eye=EYE), EYE + (0, 100, 0))[1] is False
    assert len(cal.Zero.load(store, z.file, 70.0).names) == 9


# ------------------------------------------------------------ 사진과 질문 ---
def test_things_nearest_to_gaze_first():
    image, depth, masks = scene()
    whole = np.ones((H, W), bool)
    for i, (x, y, z) in enumerate(BLOCKS):
        out = things([*masks, whole], image, depth, K, CAMERA, EYE, toward((x, y, z)))
        assert len(out) == 2 and np.allclose(out[0]["point"], (x, y, z), atol=2.0), i
        assert out[0]["off"] < 0.5 < out[1]["off"] and not out[0]["cut"]


def test_parts_of_a_panel():
    image, depth = np.full((H, W, 3), 200, np.uint8), np.full((H, W), 500.0)
    panel = np.zeros((H, W), bool)
    panel[140:340, 250:390] = True
    image[panel] = 90
    buttons = []
    for v in (180, 240, 300):
        b = cv2.circle(np.zeros((H, W), np.uint8), (320, v), 16, 1, -1) > 0
        image[b] = (40, 200, 220)
        buttons.append(b)
    args = [panel, *buttons], image, depth, K, CAMERA, EYE, toward((500, 0, 0))
    assert len(things(*args)) == 1                       # 보통은 판 하나
    assert len(things(*args, parts=True)) == 3           # 벽에서는 버튼마다


def test_photo_and_every_turn():
    image, depth, _ = scene()
    photo = WristPhoto(image, depth, K, CAMERA)
    x, y, z = BLOCKS[0]
    assert photo.surface == "table" and photo.sees(EYE, toward((x, y, z))) and not photo.sees(EYE, toward((927, 0, 500)))
    assert np.allclose(photo.hit(EYE, toward((x, y, z))), (x, y, z), atol=6.0)
    assert np.allclose(photo.place(*photo.pixel((x, y, z))), (x, y, z), atol=1.0)
    for a in (0, 90, 180, 270):
        T = CAMERA.copy()
        T[:3, :3] = CAMERA[:3, :3] @ cv2.Rodrigues(np.array([0, 0, math.radians(a)]))[0]
        view = UprightView(WristPhoto(image, depth, K, T))
        assert np.allclose(view.raw(*view.seen(100, 50)), (100, 50))
        up, down = view.seen(*view_pixel(T, (500, 100, 0))), view.seen(*view_pixel(T, (500, -100, 0)))
        assert up[1] < down[1]                           # +Y가 위


def view_pixel(T, p):
    q = K @ (T[:3, :3].T @ (np.asarray(p, float) - T[:3, 3]))
    return q[:2] / q[2]


def ask():
    image, depth, masks = scene()
    g = toward(BLOCKS[0])
    return Question(WristPhoto(image, depth, K, CAMERA), EYE, g, {}, 0.0), things(masks, image, depth, K, CAMERA, EYE, g)


def test_question_keys_click_and_cut():
    q, found = ask()
    assert q.draw() is not None
    q.key(32, 5.0)
    assert not q.over                                    # 아직 나누는 중
    q.result(found, 5.0)
    q.key(32, 5.1)
    assert not q.over                                    # 질문을 연 스페이스가 답이 되지 않는다
    q.key(ord("2"), 5.2)
    q.draw()
    q.key(ord("y"), 6.0)
    assert q.over and np.allclose(q.answer["point"], BLOCKS[1], atol=2.0)
    q, found = ask()
    q.result("SAM 2 서버가 꺼져 있습니다", 1.0)
    q.key(32, 3.0)
    assert not q.over and "꺼져" in q.note
    a, b = q.view.seen(*q.photo.pixel(BLOCKS[0]))
    q.click(a, b + HEAD)
    q.draw()
    q.key(32, 3.1)
    assert np.allclose(q.answer["point"], BLOCKS[0], atol=2.0)
    q, found = ask()
    q.result([dict(found[0], off=17.0)], 1.0)
    assert "가까이에는 물건이 없습니다" in q.note
    q, found = ask()
    q.result([dict(found[0], cut=True)], 1.0)
    q.key(32, 3.0)
    assert not q.over and "잘려" in q.note                # 잘린 물건의 위치는 보내지 않는다
    q.key(27, 3.1)
    assert q.over and q.answer is None


def test_question_refuses_the_far_background():
    image, depth, masks = scene()
    far = depth.copy()
    far[:, W // 2:] = 5500.0                             # 오른쪽 절반은 5.5 m 뒤의 배경
    side = CAMERA.copy()
    side[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]   # 앞(+X)을 본다
    q = Question(WristPhoto(image, far, K, side), EYE, toward(BLOCKS[0]), {}, 0.0)
    q.result([], 1.0)
    q.click(*np.add(q.view.seen(500, 200), (0, HEAD)))
    assert not q.found and "고를 수 없습니다" in q.note
    q.draw()
    q.key(32, 3.0)
    assert not q.over                                    # 확정할 것이 없다
    q.click(*np.add(q.view.seen(320 - 60, 200), (0, HEAD)))
    q.key(32, 3.1)
    assert q.over and np.hypot(*q.answer["point"][:2]) < 1100
    assert not too_far((927, 5, 700)) and too_far((1000, 500, 0))       # 벽 위쪽 스티커는 된다. 높이는 거리에 넣지 않는다


def test_question_leaves_out_far_things():
    q, found = ask()
    away = dict(found[0], point=np.array([1500.0, 0.0, 300.0]))
    q.result([away, found[1]], 1.0)
    assert len(q.found) == 1 and np.allclose(q.found[0]["point"], BLOCKS[1], atol=2.0)
    q, _ = ask()
    q.result([away], 1.0)
    assert not q.found and q.problem == "not_found" and "110cm" in q.note
    q.hear("YES", 3.0)
    assert not q.over


def test_table_finds_blocks():
    _, depth, _ = scene()
    t = Table((0, 900, -300, 300))
    for i in range(3):
        t.update(t.measure(depth, K, CAMERA), 10.0 + i)
    out = sorted(t.objects(12.0), key=lambda o: o["x"])
    assert len(out) == 2
    for o, (x, y, z) in zip(out, BLOCKS):
        assert abs(o["x"] - x) < 6 and abs(o["y"] - y) < 6 and abs(o["height"] - z) < 3 and not o["stale"]
    assert all(o["stale"] for o in t.objects(20.0))


def test_table_forgets_what_is_gone():
    """카메라 앞을 지나간 손처럼 잠깐 높게 잰 곳은, 그 뒤가 보이면 잊는다."""
    _, depth, _ = scene()
    t = Table((0, 900, -300, 300))
    t.update(t.measure(depth, K, CAMERA), 10.0)
    hand = (np.abs(t.gx - 500) < 40) & (np.abs(t.gy) < 40)
    t.h[hand] = 200.0
    assert t.look_through(depth, K, CAMERA) == 0 and t.look_through(depth, K, CAMERA) > 100      # 두 번 이어서 봐야 잊는다
    assert np.isnan(t.h[hand]).mean() > 0.9 and all(np.nanmax(t.h[(np.abs(t.gx - x) < 20) & (np.abs(t.gy - y) < 20)]) > z - 3 for x, y, z in BLOCKS)
    t.h[hand] = 200.0
    for _ in range(3):
        t.look_through(np.zeros_like(depth), K, CAMERA)                                         # 깊이가 없으면 아무 말도 하지 않는다
    assert np.isfinite(t.h[hand]).all()


# ---------------------------------------------------------------- ROS 전체 ---
class Tracker:
    """웹캠 대신: 정해진 곳을 보는 사람"""
    target = BLOCKS[0]

    def read(self, now):
        from cobot2_gaze.gaze_model import Look
        g = toward(self.target)
        return np.zeros((720, 1280, 3), np.uint8), Look(now, EYE, np.eye(3), np.arctan2(-g[0], -g[2]), np.arcsin(-g[1]), np.zeros(3))

    def close(self):
        pass


def until(what, seconds=6.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        out = what()
        if out:
            return out
        time.sleep(0.02)
    raise AssertionError("시간 초과")


@pytest.fixture
def live(tmp_path):
    os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    import rclpy
    from cobot2_gaze.gaze_node import GazeNode
    from cobot2_gaze.table_scene_node import TableSceneNode
    from cobot2_msgs.action import SegmentAll
    from cobot2_msgs.msg import GazeSelection
    from geometry_msgs.msg import TransformStamped
    from rclpy.action import ActionServer
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import CameraInfo, CompressedImage
    from tf2_msgs.msg import TFMessage

    make_data(tmp_path)
    rclpy.init()
    data = [Parameter("data_dir", value=str(tmp_path))]
    fake, world = Node("fake_robot_camera"), dict(x=0.5, on=True, got=[], images=0)
    image, depth, masks = scene()
    jpg, png = cv2.imencode(".png", image)[1].tobytes(), bytes(12) + cv2.imencode(".png", depth.astype(np.uint16))[1].tobytes()
    tf = fake.create_publisher(TFMessage, "/tf", 50)
    out = [fake.create_publisher(t, n, 5) for t, n in ((CompressedImage, "/camera/color/image_raw/compressed"),
                                                       (CompressedImage, "/camera/aligned_depth_to_color/image_raw/compressedDepth"),
                                                       (CameraInfo, "/camera/aligned_depth_to_color/camera_info"))]

    def robot():
        m = TransformStamped()
        m.header.stamp, m.header.frame_id, m.child_frame_id = fake.get_clock().now().to_msg(), "base_link", "tool0"
        m.transform.translation.x, m.transform.translation.z, m.transform.rotation.x = world["x"], 0.5, 1.0
        m.transform.rotation.w = 0.0
        tf.publish(TFMessage(transforms=[m]))

    def camera():
        if not world["on"]:
            return
        for p, m in zip(out, (CompressedImage(data=jpg), CompressedImage(data=png), CameraInfo(width=W, height=H, k=K.ravel().tolist()))):
            m.header.stamp = fake.get_clock().now().to_msg()
            p.publish(m)

    def segment(handle):
        world["images"] += 1
        res = SegmentAll.Result(success=True)
        res.masks = [CompressedImage(data=cv2.imencode(".png", m.astype(np.uint8) * 255)[1].tobytes()) for m in masks]
        handle.succeed()
        return res

    fake.create_timer(0.01, robot)
    fake.create_timer(0.05, camera)
    fake.create_subscription(GazeSelection, "/cobot2/gaze_selection", lambda m: world["got"].append(m), 10)
    server = ActionServer(fake, SegmentAll, "/cobot2/segment_all", segment)
    table, gaze = TableSceneNode(parameter_overrides=data), GazeNode(Tracker(), FakeScreen(), parameter_overrides=data)
    executor = MultiThreadedExecutor(num_threads=4)
    for n in (fake, table, gaze):
        executor.add_node(n)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        yield gaze, world, tmp_path
    finally:
        executor.shutdown()
        spin.join(timeout=2.0)
        server.destroy()
        for n in (gaze, table, fake):
            n.destroy_node()
        rclpy.try_shutdown()


def test_live_look_confirm_publish(live):
    gaze, world, folder = live

    def watch(n=12):
        for _ in range(n):
            gaze.step(time.time())
            time.sleep(0.03)
        return gaze.screen.told[-1]

    until(lambda: gaze.scene is not None and len(gaze.scene.objects) == 2 and gaze.scene.seen_ratio > 0.3)
    o = min(gaze.scene.objects, key=lambda o: o.position_m.x)
    assert abs(o.position_m.x - 0.42) < 0.006 and abs(o.height_m - 0.04) < 0.003 and gaze.scene.header.frame_id == "base_link"
    told = watch(30)
    assert told["target"] == o.id and told["spot"][0] == "table" and told["text"][1] == "warn"      # 시선 보정이 없다고 알린다
    assert gaze.dwell.add(time.time(), o.id) == o.id                       # 보고 있는 물체

    gaze.ask(time.time())
    assert gaze.question is not None, gaze.hint
    until(lambda: gaze.step_question(-1, [], time.time()) or gaze.question.phase == "ask")
    assert not world["got"]                                                # 확정 전에는 아무것도 보내지 않는다
    time.sleep(0.8)
    gaze.step_question(ord("y"), [], time.time())
    first = until(lambda: next((m for m in world["got"] if m.source == "gaze_confirmed"), None))
    assert first.confirmed and np.allclose((first.point_m.x, first.point_m.y, first.point_m.z), np.array(BLOCKS[0]) / 1000, atol=0.003)
    m = until(lambda: next((m for m in world["got"] if m.source == "gaze_pixel"), None))
    u, v = view_pixel(CAMERA, BLOCKS[0])
    assert m.has_pixel and m.in_view and not m.arm_moving and not m.problem and abs(m.u - u) <= 2 and abs(m.v - v) <= 2
    saved = json.loads((folder / "results/gaze_confirmed.jsonl").read_text())
    assert saved["surface"] == "table" and "picture" not in saved

    world["x"] = 0.55                                                      # 팔이 움직이면 화소도 따라 바뀐다
    moved = until(lambda: next((k for k in world["got"][::-1] if k.has_pixel and k.u < m.u - 20 and not k.arm_moving), None))
    assert abs(moved.point_m.x - first.point_m.x) < 1e-9
    world["x"] = 0.5
    time.sleep(1.5)

    gaze.tracker.target = (900, 250, 400)                                  # 카메라에 안 찍힌 곳: 묻지 않는다
    gaze.looks.clear()
    watch()
    gaze.ask(time.time())
    assert gaze.question is None and "화면 밖" in gaze.hint[1]

    world["on"] = False                                                    # 카메라가 꺼지면 오래된 사진을 쓰지 않는다
    until(lambda: gaze.scene.problem)
    until(lambda: world["got"][-1].problem)
    watch()
    gaze.ask(time.time())
    assert gaze.question is None and "카메라" in gaze.hint[1]


def test_live_keys(live):
    from cobot2_gaze import gaze_node
    gaze, world, _ = live
    until(lambda: gaze.scene is not None and gaze.scene.objects)
    start = time.time()

    def key():
        assert time.time() - start < 10
        if gaze.sure:
            return ord("q")
        if gaze.question is None:
            return 32 if len(gaze.looks) > 10 else -1
        return ord("y") if gaze.question.phase == "ask" and time.time() - gaze.question.t0 > 0.8 else -1
    gaze.screen.press = key
    gaze_node.run_screen(gaze)
    assert set(gaze.screen.shown) == {"question"} and gaze.screen.told and world["images"] == 1
    assert until(lambda: [m for m in world["got"] if m.source == "gaze_confirmed"])


def test_live_moving_arm_and_cancel(live):
    gaze, world, _ = live
    until(lambda: gaze.scene is not None and gaze.scene.objects)
    for _ in range(12):
        gaze.step(time.time())
        time.sleep(0.03)
    gaze.ask(time.time())
    gaze.step_question(27, [], time.time())
    assert gaze.question is None and gaze.selection.place is None
    stop = threading.Event()

    def sway():
        while not stop.wait(0.02):
            world["x"] += 0.002
    t = threading.Thread(target=sway)
    t.start()
    try:
        until(lambda: gaze.scene.arm_moving)
        for _ in range(12):
            gaze.step(time.time())
            time.sleep(0.03)
        gaze.ask(time.time())
        assert gaze.question is None and "움직이는" in gaze.hint[1]
    finally:
        stop.set()
        t.join()
    assert not world["got"]
