"""`cobot2_gaze`의 스캔 검증: 자세와 길, 사진 폴더, 그림, 웹캠 위치, `scan_node`. 가짜 팔만 쓰고 실제 로봇, 웹캠, 소리는 쓰지 않는다."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pytest

from cobot2_gaze import arm_model as arm
from cobot2_gaze.face_frame import judge
from cobot2_gaze.look_plan import Refused
from cobot2_gaze.mosaic import make_mosaic
from cobot2_gaze.json_files import load_json
from cobot2_gaze.scan_files import load_frame, load_snaps, moving_frames, new_session, save_snap, upright
from cobot2_gaze.scan_plan import load_scan, PARTS, ScanPlan
from cobot2_gaze.table_learning import learn_cables, learn_empty
from cobot2_gaze.webcam_pose import find_webcam_pose, NoWebcam, project
from cobot2_gaze.wrist_photo import WristPhoto
from test_gaze_package import K, make_data, until
from test_gaze_robot import H, MOUNT, photo_at, robot, seen_from, W  # noqa: F401  robot은 pytest가 쓴다

SCAN = Path(__file__).resolve().parents[1] / "src/cobot2_gaze/config/scan.yaml"
SPACE = dict(table_box_mm=[0, 900, -300, 300], map_box_mm=[0, 900, -300, 300], wall_box_mm=[-500, 500, 0, 600], wall_x_mm=927)


def plan(webcam=None):
    return ScanPlan(load_scan(SCAN), webcam)


# ------------------------------------------------------------------ 계산 ---
@pytest.mark.parametrize("webcam", [None, (400, -383, 419), (423, -356, 420)])
@pytest.mark.parametrize("parts", [PARTS[:1], PARTS[1:2], PARTS[2:], PARTS[:2], PARTS[1:], (PARTS[0], PARTS[2]), PARTS])
def test_every_scan_is_free_and_ends_at_home(parts, webcam):
    p = plan(webcam)
    names = [n for n, _ in p.check(p.home, parts)]
    assert len(names) == len(set(names)) and ("look user" == names[-1]) == ("webcam" in parts)
    assert 20 < p.seconds(parts) < 180


def test_dangerous_scans_are_refused():
    p = plan()
    up, down = p.scan["poses"]["wall 60 @ +25"], p.scan["poses"]["wall 60 @ -25"]
    with pytest.raises(Refused, match="테이블"):
        p.check_way(up, [0, 45, 90, 0, 45, 0])
    with pytest.raises(Refused, match="벽"):
        p.check_way(p.home, [0, 20, 40, 0, 30, 0])
    with pytest.raises(Refused, match="사람"):
        p.check_way(p.home, [-90, 20, 60, 0, 90, 0])
    with pytest.raises(Refused, match="웹캠"):
        plan(arm.path_points(p.home, up, 9)[4].mean(axis=0)).check_way(p.home, up)
    with pytest.raises(Refused, match="시작 자세까지"):
        p.check([120, 0, 90, 0, 90, 0], ["table"])
    with pytest.raises(Refused):
        p.check(p.home, [])
    assert np.abs(np.subtract(up, down)).max() > 90                   # 그래서 순서에서 바로 잇지 않는다


def scan_of(poses, folder, height=None):
    """가짜 스캔. height(x, y): 테이블 위에 놓인 것의 높이"""
    s = new_session(folder)
    for k, (name, q) in enumerate(poses):
        p = photo_at(q)
        if height is not None:
            v, u = np.nonzero(p.depth > 0)
            for _ in range(3):
                at = p.to_base(u, v, p.depth[v, u])
                p.depth[v, u] = np.where(at[:, 0] < 900, (height(at[:, 0], at[:, 1]) - p.T[2, 3]) / ((at[:, 2] - p.T[2, 3]) / p.depth[v, u]), p.depth[v, u])
        p.t = 100.0 + k
        save_snap(s, k, name, p)
    return s


def test_pictures_of_table_and_wall(tmp_path):
    p = plan()
    s = scan_of(p.rows(["table", "wall"]), tmp_path)
    snaps = load_snaps(s)
    assert [x.label for x in snaps] == [n for n, _ in p.rows(["table", "wall"])]
    assert np.allclose(snaps[0].T, seen_from(p.rows(["table"])[0][1])[1])
    info = make_mosaic(s, snaps, SPACE)
    assert abs(info["table_z_mm"]) <= 1.0 and info["table"]["covered"] > 0.6 and info["wall"]["covered"] > 0.35
    assert len(info["look"]["photos"]) == 2 and all((s / "mosaic" / f).exists() for f in ("table_raw.png", "table_height.npy", "wall.png", "look.png"))
    with pytest.raises(ValueError):
        make_mosaic(s, [], SPACE)


def test_cables_are_learned_but_not_things(tmp_path):
    store = make_data(tmp_path)

    def height(x, y):
        return np.where((np.abs(y - 60) < 15) & (x > 300) & (x < 600), 20.0, np.where((np.abs(y + 80) < 40) & (np.abs(x - 450) < 40), 90.0, 0.0))
    rows = plan().rows(["table"])
    s = scan_of(rows, tmp_path / "scans", height)
    learn_cables(store, s.name)
    c = store.table_setup()["clutter"]
    assert c[(60 + 300) // 5, 450 // 5] > 10 and c[(-80 + 300) // 5, 450 // 5] == 0
    learn_empty(store, s.name)
    assert np.nanmax(store.table_setup()["empty"]) > 60
    with pytest.raises(FileNotFoundError):
        store.scan("../results")


def test_person_and_status(tmp_path):
    store = make_data(tmp_path)
    assert store.person() == dict(code="P01", glasses=None, codes=["P01"])
    store.set_person("P02", True)
    assert store.user() == "P02+glasses" and store.person()["codes"] == ["P01", "P02"]
    with pytest.raises(ValueError):
        store.set_person("kim", None)
    old = "20260101_000000_sweep"
    assert store.status() == dict(table=old, wall=old, webcam=old, failed=None, unconfirmed=None, gaze=None)
    (tmp_path / "scans" / old / "webcam_calib/where.json").write_text("{}")
    new = tmp_path / "scans/20260102_000000_sweep"
    (new / "face").mkdir(parents=True)
    (new / "face/failed.txt").write_text("")
    s = store.status()
    assert s["failed"] == new.name and s["unconfirmed"] == old
    store.confirm_webcam(old)
    assert store.status()["unconfirmed"] is None and store.maps().session == old


# ------------------------------------------------------------- 웹캠 위치 ---
LENS = dict(f_px=1305.1, cx=640.0, cy=360.0)
KW = np.array([[1305.1, 0, 640], [0, 1305.1, 360], [0, 0, 1]])


def look_at(at, to):
    z = np.subtract(to, at) / np.linalg.norm(np.subtract(to, at))
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.c_[x, np.cross(z, x), z], at
    return T


class World:
    """로봇 카메라 앞의 얼굴과 웹캠. 사진 대신 find()가 점을 돌려준다."""

    def __init__(self, q):
        self.robot = arm.tool0(q) @ MOUNT
        rng, C = np.random.default_rng(0), self.robot
        xy = rng.uniform(-70, 70, (2, 478))
        self.face = (C @ np.r_[xy, 790 + 0.004 * (xy ** 2).sum(0, keepdims=True), np.ones((1, 478))])[:3].T
        self.cam = look_at((C @ [130.0, 90.0, 620.0, 1.0])[:3], self.face.mean(0))
        self.a, self.b = project(self.face, C, K), project(self.face, self.cam, KW)
        depth = np.full((H, W), 1400.0)
        for (u, v), z in zip(np.round(self.a).astype(int), (self.face - C[:3, 3]) @ C[:3, 2]):
            depth[v - 3:v + 4, u - 3:u + 4] = z
        self.pixel = np.round(project(self.cam[None, :3, 3], C, K)[0]).astype(int)
        u, v = self.pixel
        depth[v - 12:v + 13, u - 12:u + 13] = 620.0
        self.photo = WristPhoto(np.full((H, W, 3), 90, np.uint8), depth, K, C, 100.0)
        self.webcam = np.full((720, 1280, 3), 200, np.uint8), dict(minus_color_stamp_ms=5.0, intrinsics=LENS)

    def find(self, img, *_):
        if img.shape[1] == 1280:
            return self.b
        _, back = upright(self.photo.image, self.photo.T)
        o, x, y = back(np.array([[0, 0], [1, 0], [0, 1]], float))
        return (self.a - o) @ np.linalg.inv(np.array([x - o, y - o]))


def test_webcam_position_and_direction(tmp_path):
    w = World(plan().scan["poses"]["look user"])
    s = new_session(tmp_path)
    save_snap(s, 0, "look user", w.photo, w.webcam)
    near, true = w.cam[:3, 3] + [30, 10, -20], w.cam
    d = find_webcam_pose(s, load_snaps(s), w.find, [near], log=lambda _: None)
    T = np.array(d["T_base_webcam"])
    assert np.linalg.norm(T[:3, 3] - true[:3, 3]) < 8 and np.degrees(np.arccos(T[:3, 2] @ true[:3, 2])) < 1.5
    assert (s / "webcam_calib/where.png").exists()
    with pytest.raises(NoWebcam, match="클릭"):
        find_webcam_pose(s, load_snaps(s), w.find, [[0, 0, 3000]], log=lambda _: None)
    assert not (s / "webcam_calib/webcam_calib.json").exists() and not json.loads((s / "webcam_calib/where.json").read_text())["found"]
    d = find_webcam_pose(s, load_snaps(s), w.find, [], tuple(w.pixel), log=lambda _: None)
    assert np.linalg.norm(np.array(d["position_mm"]) - true[:3, 3]) < 8
    rng = np.random.default_rng(1)
    with pytest.raises(NoWebcam, match="오차"):
        find_webcam_pose(s, load_snaps(s), lambda i, *_: w.find(i) + (rng.uniform(-200, 200, (478, 2)) if i.shape[1] == 1280 else 0), [near], log=lambda _: None)
    assert (s / "webcam_calib/webcam_calib_unreliable.json").exists() and not (s / "webcam_calib/webcam_calib.json").exists()


def test_face_words_are_seen_from_the_person():
    ok = np.array([0.4, 0.3, 0.6, 0.7])
    assert judge(ok, ok) == "ok" and judge(None, None) == "none" and judge(None, ok) == "rs-none" and judge(ok, None) == "wc-none"
    assert judge(ok - [0.39, 0, 0.39, 0], ok) == "left" and judge(ok + [0.35, 0, 0.35, 0], ok) == "right"


# ------------------------------------------------- scan_node, 가짜 팔 ---
class Cam:
    """웹캠 대신"""

    def __init__(self, picture):
        self.picture, self.closed = picture, False

    def newest(self):
        return self.picture

    def at(self, t):
        return self.picture, dict(minus_color_stamp_ms=0.0, intrinsics=LENS)

    def close(self):
        self.closed = True


@pytest.fixture
def scan(robot, monkeypatch):  # noqa: F811
    from cobot2_gaze import scan_run
    from cobot2_gaze.scan_node import ACTION, ScanNode
    from cobot2_msgs.action import RunScan
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from rclpy.parameter import Parameter

    look, back, world, control, _ = robot
    for name, v in dict(COUNTDOWN_S=1, RETURN_S=1, LEAD_S=0.1, HOLD_S=0.1, GAP_S=0.1, FACE_S=1.5).items():
        monkeypatch.setattr(scan_run, name, v)
    (world["folder"] / "workspace.json").write_text(json.dumps(SPACE))
    face, cam, sounds = dict(ok=True), Cam(np.full((720, 1280, 3), 200, np.uint8)), []

    def find(img, *_):
        h, w = img.shape[:2]
        return np.random.default_rng(0).uniform([0.4 * w, 0.3 * h], [0.6 * w, 0.7 * h], (478, 2)) if face["ok"] else None
    node = ScanNode(webcam=lambda: cam, finder=lambda: find, sound=sounds.append,
                    parameter_overrides=[Parameter("data_dir", value=str(world["folder"])), Parameter("scan_config", value=str(SCAN))])
    user = Node("scan_test")
    client = ActionClient(user, RunScan, ACTION)
    for n in (node, user):
        world["executor"].add_node(n)
    until(lambda: node.mover.last is not None and node.camera.depths and client.server_is_ready() and node.mover.client.server_is_ready())
    time.sleep(0.4)
    told = []

    def ask(**goal):
        told.clear()
        sent = client.send_goal_async(RunScan.Goal(**goal), feedback_callback=lambda m: told.append(m.feedback))
        until(sent.done)
        h = sent.result()
        return h, h.get_result_async() if h.accepted else None
    yield ask, node, back, world, control, told, face, cam, sounds, client
    node.close()
    if client in user.waitables:
        client.destroy()                                # 남아 있으면 다음 시험의 노드가 "창이 아직 있다"고 센다
    for n in (node, user):
        world["executor"].remove_node(n)
        n.destroy_node()


def end(future, seconds=60.0):
    until(future.done, seconds)
    return future.result().result


def test_node_scans_everything_and_comes_home(scan):
    ask, node, back, world, _, told, _, cam, sounds, _ = scan
    world["pace"] = 6.0
    r = end(ask(job=0, parts=["table", "wall", "webcam"])[1])
    assert r.success and not world["moves"] and cam.closed
    r = end(ask(job=1, parts=["table", "wall", "webcam"])[1])
    assert r.success, r.message
    p = plan()
    assert [m[0] for m in world["moves"]] == [p.home, *[q for _, q in p.rows(PARTS)], p.home] and all(v == 10.0 for _, v in world["moves"])
    s = world["folder"] / "scans" / r.session
    assert len(load_snaps(s)) == 15 and len(list(s.glob("snaps/*/webcam.png"))) == 3
    assert (s / "mosaic/table.png").exists() and (s / "webcam_calib/where.json").exists() and "클릭" in r.message
    frames = [load_frame(f) for f in moving_frames(s)]                  # 정밀 맵용: 이동 중 사진. 사람 앞으로 갈 때부터는 남기지 않는다
    assert len(frames) > 5 and all(f.color.shape[:2] == f.depth.shape and f.depth.max() > 0 for f, _ in frames) and max(turn for _, turn in frames) > 5
    assert node.camera.film is None and max(int(f.name) for f, _ in frames) < min(load_json(d / "frames.json")["color"]["stamp_ns"] for d in s.glob("snaps/*look_user*"))
    stages = [t.stage for t in told]
    assert [x for i, x in enumerate(stages) if x not in stages[:i]] == ["CHECK", "COUNTDOWN", "HOMING", "HOMED", "MOVING", "PHOTO", "READY", "FACE", "HOLD", "RETURNING", "COMPUTING"]
    assert sounds == ["ready", "look", "end"] and not r.away and node.store.status()["failed"] == r.session


def test_node_without_a_face_still_comes_home(scan):
    ask, node, back, world, _, told, face, _, _, _ = scan
    face["ok"], world["pace"] = False, 6.0
    r = end(ask(job=1, parts=["webcam"])[1])
    assert r.success and r.face_failed and np.allclose(back.joints, plan().home, atol=0.1)
    assert node.store.status()["failed"] == r.session and {t.word for t in told if t.stage == "FACE"} == {"none"}


@pytest.mark.parametrize("how", ["cancel", "gone", "other", "close"])
def test_node_stops(scan, how):
    ask, node, back, world, control, told, _, _, _, client = scan
    h, result = ask(job=1, parts=["table"])
    until(lambda: any(t.stage == "MOVING" for t in told), 20)
    time.sleep(0.4)
    if how == "cancel":
        h.cancel_goal_async()
    elif how == "gone":
        client.destroy()
    elif how == "close":
        assert node.close()
    else:
        back.stop() if hasattr(back, "stop") else back.send_stop()
    if how != "gone":
        r = end(result, 10)
        assert not r.success and r.away and r.error_code == ("CANCELED" if how == "cancel" else "STOPPED"), r
    until(lambda: not node.running and back._target_joints is None and not control._busy, 8)
    at, n = list(back.joints), len(world["moves"])
    time.sleep(0.6)
    assert np.allclose(at, back.joints) and len(world["moves"]) == n              # 스스로 다시 움직이지 않는다
    if how == "cancel":
        world["pace"] = 6.0
        assert end(ask(job=2)[1]).success and np.allclose(back.joints, plan().home, atol=0.1)


def test_node_goes_home_from_a_lens_pose(scan):
    """12-31: 렌즈 자세에서 '시작 자세로'가 관절 186도라며 거절했다. 시선 보정과 같은 길로 돌아온다."""
    ask, node, back, world = scan[:4]
    f = next(world["folder"].glob("scans/*/webcam_calib/webcam_calib.json"))
    d = json.loads(f.read_text())
    for row, v in zip(d["T_base_webcam"], (422.65, -355.93, 419.97)):
        row[3] = v
    f.write_text(json.dumps(d))
    world["pace"] = 6.0
    for name in ("left_high", "left_bottom"):
        back.joints = list(node.look["lens"][name])
        time.sleep(0.5)
        r = end(ask(job=2)[1])
        assert r.success and np.allclose(back.joints, plan().home, atol=0.1), r
    assert len(world["lines"]) == 1


def test_node_refuses_before_moving(scan):
    ask, node, back, world, _, _, _, _, _, _ = scan
    (world["folder"] / "workspace.json").unlink()
    assert end(ask(job=1, parts=["table"])[1]).error_code == "REFUSED"
    (world["folder"] / "workspace.json").write_text(json.dumps(SPACE))
    node.open_webcam = lambda: (_ for _ in ()).throw(RuntimeError("웹캠이 없습니다"))
    r = end(ask(job=1, parts=["webcam"])[1])
    assert r.error_code == "REFUSED" and "웹캠" in r.message
    assert end(ask(job=1, parts=["door"])[1]).error_code == "REFUSED"
    assert end(ask(job=4, session="none")[1]).error_code == "FAILED"
    world["bent"] = 0.0
    back.joints = [120.0, 0, 90, 0, 90, 0]
    time.sleep(0.4)
    r = end(ask(job=1, parts=["table"])[1])
    assert r.error_code == "REFUSED" and "펜던트" in r.message and not world["moves"]


def test_node_notices_that_someone_else_moved_the_arm(scan):
    ask, node, back, world, _, told, _, _, _, _ = scan
    world["pace"] = 6.0
    _, result = ask(job=1, parts=["table"])
    until(lambda: any(t.stage == "PHOTO" for t in told), 20)
    back.joints = list(np.add(back.joints, [3, 0, 0, 0, 0, 0]))
    r = end(result, 20)
    assert r.error_code == "STOPPED" and "다른 곳" in r.message
