"""`cobot2_gaze`의 로봇 이동 검증. 실제 `TaskExecutorNode`에 가짜 팔을 끼워 `ManualMove`와 정지를 확인한다. 실제 로봇에는 닿지 않는다."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cobot2_gaze import arm_model as arm, look_plan
from cobot2_gaze.calibration import Zero
from cobot2_gaze.gaze_model import Look
from cobot2_gaze.lens_looks import LensLooks, POSES
from cobot2_gaze.look_flow import LookFlow
from cobot2_gaze.look_plan import Blocked, load_look, LookPlan, Refused, straight, Straight, to_side, to_whole
from cobot2_gaze.wrist_photo import UprightView, WristPhoto
from test_gaze_package import FakeScreen, K, make_data, until

LOOK = Path(__file__).resolve().parents[1] / "src/cobot2_gaze/config/look.yaml"
MOUNT = np.linalg.inv(arm.FLANGE_TOOL0) @ np.array([[-1, 0, 0, 31.0], [0, -1, 0, 82.0], [0, 0, 1, 29.0], [0, 0, 0, 1.0]])
WEBCAM = np.array([450.0, -1100.0, 400.0])
EYE = np.array([500.0, -700.0, 650.0])
H, W = 480, 640


def plan(**more):
    return LookPlan(load_look(LOOK), MOUNT, WEBCAM, **more)


def seen_from(q):
    """그 자세의 카메라가 보는 빈 테이블(z=0)과 벽(x=927)"""
    T = arm.tool0(q) @ MOUNT
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], -1) @ T[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        far = np.stack([-T[2, 3] / rays[..., 2], (927 - T[0, 3]) / rays[..., 0]])
    far = np.where((far > 0) & (far < 3000), far, np.inf).min(axis=0)
    return np.where(np.isfinite(far), far, 0.0), T


def photo_at(q):
    depth, T = seen_from(q)
    return WristPhoto(np.full((H, W, 3), 180, np.uint8), depth, K, T)


# ------------------------------------------------------------------ 계산 ---
def test_arm_shift_keeps_direction_and_limits():
    p, rng = plan(), np.random.default_rng(0)
    for q in p.views.values():
        for _ in range(10):
            move = rng.uniform(-30, 30, 3)
            to = arm.shifted(q, move)
            assert to is not None
            a, b = arm.flange(q), arm.flange(to)
            assert np.allclose(b[:3, 3] - a[:3, 3], move, atol=0.1) and np.allclose(a[:3, :3], b[:3, :3], atol=1e-3)
    assert arm.shifted(p.wait, (0, 0, 3000)) is None


def test_every_way_of_the_config_is_free():
    p = plan()
    for q in p.views.values():
        assert p.legs(p.wait, q) == [q] and p.legs(q, p.wait) == [p.wait]
    assert p.legs(p.home, p.wait) and p.legs(p.wait, p.wait) == []
    at = p.home
    for name, _ in POSES:
        legs = p.lens_legs(at, name)
        assert len(legs) == (2 if at is p.home else 1)                 # 준비자세에서는 먼저 위로
        at = legs[-1]


def test_dangerous_ways_are_refused():
    p = plan()
    with pytest.raises(Refused, match="모르는 자세"):
        p.legs([170, 0, 90, 0, 90, 0], p.wait)
    with pytest.raises(Refused, match="벽"):
        p.check_arm(p.wait, [0, 60, 20, 0, 60, 0])
    with pytest.raises(Refused, match="테이블"):
        p.check_arm(p.wait, [0, 45, 110, 0, 25, 0])
    hand = arm.tcp(p.views["아래"])
    p.webcam = hand + [0, 0, 50.0]
    with pytest.raises(Refused, match="웹캠"):
        p.legs(p.wait, p.views["아래"])


NEAR_WEBCAM = [422.65, -355.93, 419.97]                                # 12-31에 로봇이 못 돌아온 때의 웹캠 위치


def test_comes_back_from_the_lens_when_the_straight_joint_way_is_blocked(monkeypatch):
    """웹캠이 3 cm 가까워지면 '왼쪽 위' 렌즈 자세에서 MoveJ로 바로는 못 온다. MoveL로 물러난 뒤에, 안 되면 다른 렌즈 자세를 거쳐 온다."""
    p = LookPlan(load_look(LOOK), MOUNT, NEAR_WEBCAM)
    for name, here in p.lens.items():
        for goal in (p.wait, p.home):
            assert np.allclose(p.legs(here, goal)[-1], goal), name
    here = p.lens["left_high"]
    with pytest.raises(Refused, match="웹캠"):
        p.check_arm(here, p.wait)
    back, end = p.legs(here, p.wait)
    assert isinstance(back, Straight) and end == p.wait
    assert np.allclose(arm.tcp(back) - arm.tcp(here), back.move, atol=0.5) and np.allclose(arm.tool0(back)[:3, :3], arm.tool0(here)[:3, :3], atol=1e-3)
    assert min(p.free(q)["webcam"] for q in [*back.way, *arm.between(back, end, 60)]) >= 60
    p.clouds = {n: arm.path_points(back.way[7], back.way[8], 2).reshape(-1, 3) for n in p.views}     # 물러날 자리에 물건이 있으면 그쪽으로 가지 않는다
    with pytest.raises(Refused):
        p._checked(here, [back, end], p._tree())
    p.clouds = {}
    monkeypatch.setattr(look_plan, "BACKS", ())
    for goal, end in ((p.wait, [p.wait]), (p.home, [p.wait, p.home])):
        assert np.allclose(p.legs(here, goal), [p.lens["left_bottom"], *end])
    p.webcam = p.webcam + [0, 100, 0]                                  # 어느 길도 안전하지 않으면 그대로 거절한다
    with pytest.raises(Refused, match="웹캠"):
        p.legs(here, p.wait)


def test_things_near_the_way():
    p = plan()
    goal = p.views["아래"]
    p.clouds = {n: photo_at(q).solid for n, q in p.views.items()}
    assert p.legs(p.wait, goal) == [goal]
    middle = arm.path_points(p.wait, goal)[12]
    p.clouds["아래"] = np.vstack([p.clouds["아래"], np.repeat(middle, 40, axis=0) + np.random.default_rng(0).normal(0, 15, (480, 3))])
    try:
        assert len(p.legs(p.wait, goal)) == 2                          # 위로 돌아서 간다
    except Blocked:
        pass                                                           # 돌아갈 길도 없으면 사람에게 묻는다
    p.clouds["아래"] = np.vstack([p.clouds["아래"], np.random.default_rng(1).uniform([100, -300, 150], [800, 300, 900], (60000, 3))])
    with pytest.raises(Blocked):
        p.legs(p.wait, goal)
    assert p.legs(p.wait, goal, force=True) == [goal]


def test_shift_box_and_directions():
    p = plan()
    q = p.views["아래"]
    photo = photo_at(q)
    to = p.shift(photo, q, "아래", (40, 0, 0), (1.0,))
    assert np.allclose(arm.tcp(to) - arm.tcp(q), (40, 0, 0), atol=0.2)
    with pytest.raises(Refused, match="범위의 끝"):
        p.shift(photo, q, "아래", (0, 300, 0), (1.0,))
    with pytest.raises(Refused):
        p.shift(photo, q, "아래", (0, 0, -140), (1.0,))                # 테이블에 다가가지 않는다
    view = UprightView(photo)
    a, b = photo.pixel(photo.T[:3, 3] + 400 * photo.T[:3, 2]), photo.pixel(photo.T[:3, 3] + 400 * photo.T[:3, 2] + to_side(photo, view.way("right")))
    assert view.seen(*b)[0] > view.seen(*a)[0] + 10                    # 화면 오른쪽 키는 카메라를 화면 오른쪽으로
    spot = photo.place(630, 240)
    want = to_whole(photo, dict(span=[60, 60], pixel=(630, 240), point=spot))
    T = photo.T.copy()
    T[:3, 3] += want
    assert WristPhoto(photo.image, photo.depth, K, T).pixel(spot)[0] < 560


# ------------------------------------------------------------------ 순서 ---
class Robot:
    """status만 바꾸는 가짜"""
    away = False

    def __init__(self):
        self.status, self.sent, self.stops = dict(state="ready"), [], 0

    state = property(lambda self: self.status["state"])

    def send(self, cmd, **c):
        self.sent.append((cmd, c))
        self.status = dict(state="planning", cmd=cmd)
        return True

    def stop(self):
        self.stops += 1

    def put(self, state, **d):
        self.status = dict(state=state, cmd=self.status.get("cmd"), **d)


class Asked:
    request, over, answer = None, False, None


def flow():
    r = Robot()
    f = LookFlow(r, lambda *_: Asked(), 0.0)
    f.send("go", 0.0, cmd="look", eye=1, way=2)
    return r, f


def test_flow_never_moves_again_by_itself():
    r, f = flow()
    f.step(32, 0.1)
    assert r.stops == 0                                                # 움직이기 전에 또 누른 스페이스는 취소가 아니다
    r.put("moving", view="아래")
    assert "아무 키나" in f.banner()[0]
    f.step(ord("x"), 0.5)
    assert r.stops == 1
    r.put("failed", why="멈췄습니다", blocked=False, stopped=True)
    f.step(-1, 1.0)
    f.step(32, 1.2)                                                    # 멈춘 키를 계속 눌러도 다시 움직이지 않는다
    assert f.phase == "stopped" and len(r.sent) == 1
    f.step(32, 3.0)
    assert r.sent[-1][0] == "back"
    r.put("back")
    f.step(-1, 4.0)
    assert f.over and not f.sent and f.answered is None


def test_flow_blocked_way_needs_a_person():
    r, f = flow()
    r.put("failed", why="물건", blocked=True, stopped=False)
    f.step(-1, 1.0)
    f.step(32, 1.5)
    assert f.phase == "near" and len(r.sent) == 1
    f.step(32, 2.5)
    assert r.sent[-1] == ("look", dict(eye=1, way=2, force=True))


def test_flow_refused_and_not_sent_after_a_stop():
    r, f = flow()
    r.put("failed", why="바쁨", blocked=False, stopped=False)
    f.step(-1, 1.0)
    assert f.over and "바쁨" in f.refused
    r, f = flow()
    r.put("arrived", photo=None, shifted=True)
    f.step(-1, 1.0)
    f.question.over, f.question.answer = True, dict(point=1)
    f.step(-1, 2.0)
    assert r.sent[-1][0] == "back" and f.answered and not f.over       # 돌아온 뒤에 알린다
    r.put("failed", why="멈췄습니다", blocked=False, stopped=True)
    f.step(-1, 3.0)
    f.step(27, 4.0)
    assert f.over and not f.sent


def test_flow_waits_over_the_table_for_the_next_spoken_command():
    for surface, answer, stays in (("table", dict(point=1), True), ("table", None, False), ("wall", dict(point=1), False)):
        r, f = flow()
        f.stay, left = True, []
        r.leave = lambda: left.append(1)
        r.put("arrived", photo=None, shifted=True)
        f.step(-1, 1.0)
        f.question.over, f.question.answer, f.question.surface = True, answer, surface
        f.step(-1, 2.0)
        assert f.over is stays and len(left) == stays and (r.sent[-1][0] == "back") is not stays
        if stays:
            assert f.sent and f.answered is f.question


@pytest.mark.parametrize("odd", [False, True])
def test_lens_looks_make_a_calibration(tmp_path, odd):
    store, robot, logs = make_data(tmp_path), Robot(), []
    turn = cv2.Rodrigues(np.array([0.3, 2.0, 0.4]))[0]
    zero = Zero(store, "P01", "s", 70.0)
    zero.shift = [0.0, 0.0]
    c, now, seen = LensLooks(robot, zero, lambda kind: None, lambda **d: logs.append(d), 0.0), 0.0, []
    p = plan()
    for _ in range(3000):
        now += 0.05
        key = -1
        if c.phase in ("start", "look", "next") and now - c.t0 > 0.8:
            key = 32
        if c.phase == "go" and robot.state == "planning":
            seen.append(c.todo[0])
            robot.put("arrived", lens=(arm.tool0(p.lens[c.todo[0]]) @ MOUNT)[:3, 3])
        if c.phase == "record":
            true = robot.status["lens"] - EYE
            way = turn.T @ (true / np.linalg.norm(true))
            if odd and len(seen) == 3:
                way = cv2.Rodrigues(np.array([0, 0.25, 0]))[0] @ way   # 한 번은 다른 곳을 봤다
            c.add(Look(now, EYE, np.eye(3), np.arctan2(-way[0], -way[2]), np.arcsin(-way[1]), np.zeros(3)), now)
        c.step(now, key, True)
        assert c.draw(True).shape == (700, 1200, 3)
        if c.over:
            break
    assert c.over and c.answer is zero and len(seen) == 4 + odd and np.mean(zero.errors) < 0.1
    assert store.latest_calibration("P01") == zero.file and "result" in logs[-1]


# -------------------------------------------------- 실제 작업 실행기, 가짜 팔 ---
@pytest.fixture
def robot(tmp_path):
    os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    import rclpy
    from cobot2_control.fake_backends import _FakeArmBackend, _FakeGripperBackend
    from cobot2_control.task_executor_node import create_executor_node
    from cobot2_gaze.arm_mover import ArmMover
    from cobot2_gaze.robot_look import RobotLook
    from cobot2_gaze.wrist_camera import WristCamera
    from geometry_msgs.msg import TransformStamped
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, CompressedImage
    from tf2_msgs.msg import TFMessage

    rclpy.init()
    back, p, world = _FakeArmBackend(), plan(), dict(pace=1.0, bent=0.0, tf=True, moves=[], lines=[], line=None)
    back.joints, real_tick, real_send = list(p.wait), back.spin_once, back.send_move_joint

    def spin_once(timeout_sec=0.02):                                   # 가짜 팔은 아주 빠르다: 시험에 맞게 늦춘다
        time.sleep(0.02)
        back._speed = 40.0 * world["pace"]
        real_tick(0.02)
        if world["line"]:                                              # 가짜 팔은 직선 이동 때 관절을 바꾸지 않는다: 여기서 맞춘다
            goal, way = world["line"]
            left = np.linalg.norm(np.subtract(goal[:3], back.pose[:3])) / np.linalg.norm(np.subtract(goal[:3], way.start))
            back.joints = [float(v) for v in way.way[round((1 - left) * (len(way.way) - 1))]]
            if back._target_pose is None:
                world["line"] = None

    def tip_pose(ref=0, timeout=3.0):                                    # 관절로 움직인 뒤의 손끝 위치도 맞춘다
        if world["line"] is None and back._target_pose is None:
            back.pose[:3] = [float(v) for v in arm.tcp(back.joints)]
        return list(back.pose)

    def send(q, vel=30.0, acc=None, *, mode=0):
        world["moves"].append((list(q), vel))
        real_send(q, vel, acc, mode=mode)

    def line(target, vel, *a, **k):
        way = straight(back.joints, np.subtract(target[:3], tip_pose()[:3]))
        way.start = list(back.pose[:3])
        world["lines"].append((way.move, vel))
        world["line"] = target, way
        real_line(target, vel, *a, **k)
    real_line, back.send_move_line = back.send_move_line, line
    back.spin_once, back.send_move_joint, back.get_pose = spin_once, send, tip_pose
    control = create_executor_node(arm_override=back, gripper_override=_FakeGripperBackend(), param_overrides=dict(environment="mock", use_rt_topics=False))
    fake, gaze = Node("fake_robot_camera"), Node("gaze_test")
    tf = fake.create_publisher(TFMessage, "/tf", 50)
    pubs = [fake.create_publisher(t, n, 5) for t, n in ((CompressedImage, "/camera/color/image_raw/compressed"),
                                                        (CompressedImage, "/camera/aligned_depth_to_color/image_raw/compressedDepth"),
                                                        (CameraInfo, "/camera/aligned_depth_to_color/camera_info"))]
    image = np.full((H, W, 3), 180, np.uint8)
    image[200:280, 280:360] = (40, 40, 200)                            # 늘 사진 가운데에 있는 물건
    image[200:280, 180:260] = image[200:280, 400:480] = (200, 60, 40)  # 그 양옆의 물건
    jpg = cv2.imencode(".png", image)[1].tobytes()

    def pose():
        if not world["tf"]:
            return
        T, m = arm.tool0(np.add(back.joints, [world["bent"], 0, 0, 0, 0, 0])), TransformStamped()
        m.header.stamp, m.header.frame_id, m.child_frame_id = fake.get_clock().now().to_msg(), "base_link", "tool0"
        m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = (T[:3, 3] / 1000).tolist()
        r = m.transform.rotation
        r.x, r.y, r.z, r.w = Rotation.from_matrix(T[:3, :3]).as_quat().tolist()
        tf.publish(TFMessage(transforms=[m]))

    def camera():
        stamp, depth = fake.get_clock().now().to_msg(), seen_from(back.joints)[0]
        png = bytes(12) + cv2.imencode(".png", depth.astype(np.uint16))[1].tobytes()
        for q, m in zip(pubs, (CompressedImage(data=jpg), CompressedImage(data=png), CameraInfo(width=W, height=H, k=K.ravel().tolist()))):
            m.header.stamp = stamp
            q.publish(m)
    fake.create_timer(0.01, pose)
    fake.create_timer(0.07, camera)
    store = make_data(tmp_path)
    np.savez(tmp_path / "live_table_setup.npz", **{**np.load(tmp_path / "live_table_setup.npz"), "T_tool0_camera": MOUNT})
    f = tmp_path / "scans/20260101_000000_sweep/webcam_calib/webcam_calib.json"
    T = np.eye(4)
    T[:3, 3] = WEBCAM
    f.write_text(json.dumps({**json.loads(f.read_text()), "T_base_webcam": T.tolist()}))
    look = RobotLook(p, ArmMover(gaze), WristCamera(gaze, MOUNT), store, log=lambda text: None)
    executor = MultiThreadedExecutor(num_threads=8)
    world.update(executor=executor, folder=tmp_path, node=fake)
    for n in (control, fake, gaze):
        executor.add_node(n)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    stop, on = threading.Event(), dict(beat=True)

    def beat():
        while not stop.wait(0.05):
            if on["beat"]:
                look.beat()
    threading.Thread(target=beat, daemon=True).start()
    try:
        until(lambda: look.mover.last is not None and look.mover.client.server_is_ready() and look.mover.stopper.service_is_ready() and look.camera.depths)
        time.sleep(0.4)
        yield look, back, world, control, on
    finally:
        look.close()
        stop.set()
        executor.shutdown()
        spin.join(timeout=2.0)
        for n in (gaze, fake, control):
            n.destroy_node()
        rclpy.try_shutdown()


def test_robot_passes_the_waiting_pose_on_a_long_way(robot):
    look, back, world, _, _ = robot
    back.joints = list(look.plan.home)
    time.sleep(0.4)
    for name in ("left_bottom", "right_bottom", "right_high", "left_high"):
        look.send("lens", name=name)
        assert finish(look)["state"] == "arrived", look.status
    look.send("home")
    assert finish(look)["state"] == "home", look.status
    assert len(world["moves"]) == 6 and np.allclose(world["moves"][0][0], look.plan.wait)


def test_robot_backs_away_in_a_line_then_goes_home(robot):
    """12-31: 마지막 렌즈 자세에서 웹캠에 막혀 홈으로 못 왔다. 실제 작업 실행기로 직선 이동 뒤 관절 이동"""
    look, back, world, _, _ = robot
    look.plan.webcam = np.array(NEAR_WEBCAM)
    back.joints = list(look.plan.lens["left_high"])
    time.sleep(0.4)
    look.send("home")
    assert finish(look)["state"] == "home", look.status
    assert np.allclose(world["lines"][0][0], [-150, 0, 0], atol=0.5) and world["lines"][0][1] == pytest.approx(50)
    assert len(world["lines"]) == 1 and np.allclose(back.joints, look.plan.home, atol=0.1)


def test_robot_stops_on_the_straight_way(robot):
    look, back, world, control, _ = robot
    look.plan.webcam, world["pace"] = np.array(NEAR_WEBCAM), 0.1
    back.joints = list(look.plan.lens["left_high"])
    time.sleep(0.4)
    look.send("back")
    until(lambda: world["lines"])
    look.stop()
    d = finish(look, 8.0)
    assert d["state"] == "failed" and d["stopped"] and back._target_pose is None and not control._busy, d
    time.sleep(0.4)
    assert not world["moves"]


def finish(look, seconds=15.0):
    until(lambda: not look.busy(), seconds)
    return look.status


def toward(point):
    g = np.asarray(point, float) - EYE
    return g / np.linalg.norm(g)


def test_robot_left_at_the_look_pose_knows_if_a_pick_moved_it(robot):
    look, back, _, _, _ = robot
    for moved, state in ((None, "back"), (list(look.plan.home), "back"), ([100.0, 10, 70, 0, 100, 0], "failed")):
        back.joints = list(look.plan.wait)
        time.sleep(0.5)
        look.send("look", eye=EYE, way=toward((520.0, 60.0, 0.0)))
        assert finish(look)["state"] == "arrived"
        look.leave()
        if moved is not None:                                          # 집기가 로봇을 옮겼다
            back.joints = moved
            time.sleep(0.5)
        look.send("back")
        assert finish(look)["state"] == state, (moved, look.status)    # 모르는 자세에서는 움직이지 않는다
        assert look.left is None


def test_robot_goes_looks_shifts_and_returns(robot):
    look, back, world, _, _ = robot
    spot = (520.0, 60.0, 0.0)
    look.send("look", eye=EYE, way=toward(spot))
    d = finish(look)
    assert d["state"] == "arrived" and d["view"] == "아래", d
    u, v = d["photo"].pixel(spot)
    assert abs(u - W / 2) < 60 and abs(v - H / 2) < 60                 # 본 곳이 사진 가운데로
    assert len(world["moves"]) == 2 and all(s == 10.0 for _, s in world["moves"]) and look.away
    before = list(back.joints)
    look.send("jog", to="left")
    d = finish(look)
    assert d["state"] == "arrived" and d["shifted"] and np.linalg.norm(arm.tcp(back.joints) - arm.tcp(before)) == pytest.approx(40, abs=1)
    for _ in range(12):                                                # 범위 끝에서는 움직이지 않고 이유를 알린다
        n = len(world["moves"])
        look.send("jog", to="left")
        d = finish(look)
        if not d["shifted"]:
            break
    assert d["note"] and len(world["moves"]) == n
    look.send("back")
    assert finish(look)["state"] == "back" and np.allclose(back.joints, look.plan.wait, atol=0.1) and not look.away
    assert look.store.seen("around") and look.store.seen("surfaces")
    look.send("lens", name="left_bottom")
    d = finish(look)
    assert d["state"] == "arrived", d
    assert np.allclose(d["lens"], (arm.tool0(look.plan.lens["left_bottom"]) @ MOUNT)[:3, 3], atol=1.0)


@pytest.mark.parametrize("how", ["key", "frozen", "close", "early"])
def test_robot_stops(robot, how):
    look, back, world, control, on = robot
    world["pace"] = 0.05
    if how == "early":                                                 # 실행기가 이동을 시작하기 바로 전의 정지도 사라지지 않는다
        slow = control._execute_manual_cb
        control._manual_action_srv.register_execute_callback(lambda h: (time.sleep(0.5), slow(h))[1])
    look.send("lens", name="right_high")
    if how == "early":
        until(lambda: look.state == "moving")
    else:
        until(lambda: back._target_joints is not None)
    if how == "frozen":
        on["beat"] = False
    elif how == "close":
        assert look.close()
    else:
        look.stop()
    d = finish(look, 8.0)
    assert d["state"] == "failed" and d["stopped"] and "확인하지 못했습니다" not in d["why"], d
    assert back._target_joints is None and not control._busy
    q = list(back.joints)
    time.sleep(0.4)
    assert back.joints == q and len(world["moves"]) <= 1               # 멈춘 뒤 스스로 다시 움직이지 않는다
    assert how != "frozen" or "화면" in d["why"]


def test_robot_is_not_moved_when_something_is_wrong(robot, monkeypatch):
    look, back, world, control, _ = robot

    def refused(words, **c):
        look.send("back" if not c else "look", **c)
        d = finish(look)
        assert d["state"] == "failed" and not d["stopped"] and words in d["why"], d
        assert not world["moves"]
    back.joints = list(look.plan.views["아래"])
    time.sleep(0.4)
    world["bent"] = 4.0                                                # 관절 각도와 실제 위치가 다르다
    time.sleep(0.4)
    refused("맞지 않습니다")
    world["bent"], world["tf"] = 0.0, False
    time.sleep(0.8)
    refused("로봇 위치")
    world["tf"] = True
    time.sleep(0.4)
    monkeypatch.setattr(type(control.executor_engine), "holding_object", True)
    time.sleep(0.3)
    refused("잡고 있습니다")
    monkeypatch.setattr(type(control.executor_engine), "holding_object", False)
    control._busy = True
    time.sleep(0.3)
    refused("쓰는 중")
    control._busy = False
    time.sleep(0.3)
    back.joints = [170.0, 0, 90, 0, 90, 0]
    time.sleep(0.5)
    refused("모르는 자세")
    back.joints = list(look.plan.wait)
    time.sleep(0.4)
    world["pace"] = 0.05                                               # HMI의 비상 정지를 눌러도 멈춘 것으로 안다
    look.send("lens", name="right_high")
    until(lambda: back._target_joints is not None)
    control._trigger_emergency_stop()
    d = finish(look)
    assert d["state"] == "failed" and d["stopped"] and back._target_joints is None


# ------------------------------------------------------------ 창과 키보드까지 ---
class Tracker:
    """웹캠 대신: 테이블의 한곳을 보는 사람"""
    target = (520.0, 60.0, 0.0)

    def read(self, now):
        time.sleep(0.02)
        g = toward(self.target)
        return np.zeros((720, 1280, 3), np.uint8), Look(now, EYE, np.eye(3), np.arctan2(-g[0], -g[2]), np.arcsin(-g[1]), np.zeros(3))

    def close(self):
        pass


def test_space_confirm_and_quit(robot):
    from cobot2_gaze import gaze_node
    from cobot2_msgs.action import SegmentAll
    from cobot2_msgs.msg import GazeSelection
    from rclpy.action import ActionServer
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import CompressedImage
    _, back, world, _, _ = robot
    got, asked, texts = [], [], []

    def segment(handle):
        asked.append(1)
        m = np.zeros((H, W), np.uint8)
        m[200:280, 280:360] = 255
        handle.succeed()
        return SegmentAll.Result(success=True, masks=[CompressedImage(data=cv2.imencode(".png", m)[1].tobytes())])
    server = ActionServer(world["node"], SegmentAll, "/cobot2/segment_all", segment)
    world["node"].create_subscription(GazeSelection, "/cobot2/gaze_selection", lambda m: got.append((m, list(back.joints))), 10)
    params = [Parameter(k, value=v) for k, v in dict(data_dir=str(world["folder"]), move_robot=True, look_config=str(LOOK)).items()]
    screen = FakeScreen()
    gaze = gaze_node.GazeNode(Tracker(), screen, parameter_overrides=params)
    world["executor"].add_node(gaze)
    begin, jogged = time.time(), []

    def key():
        assert time.time() - begin < 40, (gaze.flow and gaze.flow.phase, gaze.hint)
        q = gaze.question
        if gaze.flow is not None and q is None:
            texts.append(gaze.flow.banner()[0])
        if q is not None and q.phase == "ask" and time.time() - q.t0 > 0.8:
            if not jogged:
                jogged.append(1)
                return "left"
            return ord("y")
        if gaze.flow is None and q is None and time.time() - begin > 1.5:
            return ord("q") if gaze.sure else 32
        return -1
    screen.press = key
    try:
        gaze_node.run_screen(gaze)
        assert np.allclose(back.joints, gaze.robot.plan.home, atol=0.1)      # Q: 준비자세로 보내고 닫는다
        assert len(asked) == 2 and any("움직" in t or "보러" in t for t in texts)
        m, q = next(x for x in got if x[0].source == "gaze_confirmed")
        assert np.allclose(q, gaze.robot.plan.wait, atol=0.5)                # 돌아온 뒤에 알린다
        assert abs(m.point_m.z) < 0.01 and abs(m.point_m.x - 0.52) < 0.09 and abs(m.point_m.y - 0.06) < 0.09
    finally:
        gaze.robot.close()
        server.destroy()
        world["executor"].remove_node(gaze)
        gaze.destroy_node()


CHILD = """
import sys, time
sys.path.insert(0, sys.argv.pop(1))
from test_gaze_robot import FakeScreen, Tracker
from cobot2_gaze import gaze_node
real, t0, node = gaze_node.GazeNode, [time.time()], []
gaze_node.GazeNode = lambda: node.append(real(Tracker(), FakeScreen(key))) or node[0]
def key():
    if (node[0].flow is None or node[0].flow.phase == "end") and time.time() - t0[0] > 1:
        t0[0] = time.time()
        print("space", node[0].hint, flush=True)
        return 32
    return -1
gaze_node.main(sys.argv)
"""


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_closing_the_program_stops_the_robot(robot, sig):
    _, back, world, control, _ = robot
    world["pace"] = 0.05
    p = subprocess.Popen([sys.executable, "-c", CHILD, str(Path(__file__).parent), "--ros-args", "-p", f"data_dir:={world['folder']}", "-p", "move_robot:=true",
                          "-p", f"look_config:={LOOK}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        try:
            until(lambda: back._target_joints is not None or p.poll() is not None, 15.0)
        except AssertionError:
            p.kill()
        assert p.poll() is None and back._target_joints is not None, p.communicate()[0]
        time.sleep(0.3)
        p.send_signal(sig)
        until(lambda: back._target_joints is None, 2.0)
        text = p.communicate(timeout=10)[0]
    finally:
        p.kill()
    assert not control._busy and len(world["moves"]) == 1 and "확인하지 못했습니다" not in text, text
