"""빈 곳 촬영 검증: 지도, 길, 다음 자세, 그리고 `scan_node`로 처음부터 끝까지. 가짜 팔만 쓰고 실제 로봇에는 닿지 않는다."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest

from cobot2_gaze import arm_model as arm
from cobot2_gaze import free_space as fs
from cobot2_gaze.scan_files import load_snaps, new_session, save_snap
from test_gaze_package import K, until
from test_gaze_robot import H, MOUNT, photo_at, robot, W, WEBCAM  # noqa: F401  robot은 pytest가 쓴다
from test_gaze_scan import end, plan, scan, scan_of  # noqa: F401  scan은 pytest가 쓴다

SOURCE = Path(__file__).resolve().parents[1] / "src/cobot2_gaze/cobot2_gaze"


def ground(seed=0):
    """테이블 스캔을 마친 지도와 계획"""
    p, body = plan(WEBCAM), fs.Body(MOUNT)
    room = p.scan["gaps"]
    space, at = fs.FreeSpace(room, WEBCAM), p.home
    for _, q in p.rows(["table"]):
        space.carve(body, fs.way(at, q, 4.0))
        photo, at = photo_at(q), q
        space.add(photo.depth, K, photo.T, None, body.own(q))
    return p, body, space, fs.GapPlanner(space, body, room, WEBCAM, K, (W, H), p.home, 10.0, seed)


@pytest.fixture(scope="module")
def made():
    return ground()


def test_many_arms_at_once_are_the_same_arm():
    Q = np.random.default_rng(0).uniform(-150, 150, (20, 6))
    M = arm.many(Q)
    assert all(np.allclose(M[i][n], arm.frames(q)[i]) for n, q in enumerate(Q) for i in range(4))


def test_unknown_is_an_obstacle(made):
    p, body, _, _ = made
    space = fs.FreeSpace(p.scan["gaps"], WEBCAM)
    planner = fs.GapPlanner(space, body, p.scan["gaps"], WEBCAM, K, (W, H), p.home, 10.0, 0)
    assert "모르는" in planner.blocked(p.home, [10, 0, 90, 0, 90, 0]) and planner.next() is None


def test_way_is_refused_near_everything_that_must_not_be_touched(made):
    p, _, _, planner = made
    down = planner.blocked(p.home, [0, 40, 100, 0, 40, 0])
    assert down and planner.blocked(p.home, [0, 45, 30, 0, 60, 0]) and planner.blocked(p.home, [-90, 20, 60, 0, 90, 0])
    left = planner.room_left([[0, 40, 100, 0, 40, 0], [0, 45, 30, 0, 60, 0], [-90, 20, 60, 0, 90, 0]])
    assert left["테이블"][0] < 0 and left["벽"][1] < 0 and left["사람 쪽"][2] < 0
    near = planner.webcam
    planner.webcam = arm.tcp(p.home)
    try:
        assert planner.room_left([p.home])["웹캠"][0] < 0
    finally:
        planner.webcam = near


def test_next_photo_can_be_reached_and_shows_something_new():
    p, body, space, planner = ground(1)
    before = space.known()
    for _ in range(3):
        hops, parent, q, hope = planner.next()
        stops = [planner.nodes[planner.here], *(planner.nodes[h] for h in hops)]
        assert planner.blocked(stops[-1], q) is None and hope >= fs.LEAST and np.allclose(stops[-1], planner.nodes[parent])
        for at in fs.way(stops[-1], q):                               # 길 전체에서 물건과 모르는 곳에 닿지 않는다
            P, R, part, _ = body.spheres([at])
            far = (part != 0) | (np.linalg.norm(P[0] - fs.SHOULDER, axis=1) >= fs.SHOULDER_R)
            assert (space.at(space.to_solid, P[0], 0.0) - R)[far].min() > 0
        planner.add(parent, q)
        photo = photo_at(q)
        space.add(photo.depth, K, photo.T, None, body.own(q))
        planner.tried(q)
    assert space.known() > before
    way_home = planner.home(planner.nodes[-1])
    assert way_home and np.allclose(way_home[-1], p.home)


def test_map_grows_from_the_home_pose_without_a_scan():
    """시작 자세의 팔 둘레만 아는 채로 찍고 붙이며 넓혀 간다. 보지 않은 박스에 팔이 닿지 않는다."""
    p, body = plan(WEBCAM), fs.Body(MOUNT)
    room, box = p.scan["gaps"], (np.array([330.0, -260.0, 0.0]), np.array([420.0, -170.0, 330.0]))      # 낮은 모서리, 높은 모서리

    def shoot(q):
        photo = photo_at(q)
        v, u = np.mgrid[0:H, 0:W]
        o, rays = photo.T[:3, 3], np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], -1) @ photo.T[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (box[0] - o) / rays, (box[1] - o) / rays
        near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
        depth = np.where((near < far) & (near > 0) & ((photo.depth == 0) | (near < photo.depth)), near, photo.depth)
        space.add(depth, K, photo.T, None, body.own(q))
        planner.tried(q)
    space = fs.FreeSpace(room, WEBCAM)
    space.carve(body, [p.home], room["clear_start"])
    planner = fs.GapPlanner(space, body, room, WEBCAM, K, (W, H), p.home, 10.0, 4, fs.SMALL_STRIDES)
    shoot(p.home)
    before, closest = space.known(), 999.0
    for _ in range(12):
        hops, parent, q, _ = planner.next()
        stops = [planner.nodes[planner.here], *(planner.nodes[h] for h in hops), q]
        for a, b in zip(stops, stops[1:]):
            P, R, _, _ = body.spheres(fs.way(a, b))
            closest = min(closest, (np.linalg.norm(np.maximum(0, np.maximum(box[0] - P, P - box[1])), axis=2) - R).min())
        planner.add(parent, q)
        shoot(q)
    assert space.known() > before + 0.05 and closest > 0
    assert planner.home(planner.nodes[-1])


def test_a_thing_blocks_the_way_and_is_forgotten_when_gone():
    _, body, space, planner = ground(2)
    _, parent, q, _ = planner.next()
    at = fs.way(planner.nodes[parent], q)[-1]
    spot = body.camera([at])[0][:3, 3]
    i = tuple(space.index(spot)[0])
    space.state[i] = fs.SOLID
    space.fresh()
    assert "물건" in planner.blocked(planner.nodes[parent], q)
    space.state[i] = fs.FREE
    space.fresh()
    assert planner.blocked(planner.nodes[parent], q) is None


def test_photo_makes_and_clears_a_thing(made):
    p, body, _, _ = made
    q = p.scan["poses"]["tilt y +15"]
    photo, space = photo_at(q), fs.FreeSpace(p.scan["gaps"], WEBCAM)
    middle = photo.T[:3, 3] + 350 * photo.T[:3, 2]
    space.add(photo.depth, K, photo.T)
    assert space.at(space.state, middle, 9) == fs.FREE
    thing = photo.depth.copy()
    thing[H // 2 - 60:H // 2 + 60, W // 2 - 60:W // 2 + 60] = 350
    space.add(thing, K, photo.T)
    assert space.at(space.state, middle, 9) == fs.SOLID
    space.add(photo.depth, K, photo.T)
    assert space.at(space.state, middle, 9) == fs.WEAK                # 한 번 비어 보인 것으로는 믿지 않는다
    space.add(photo.depth, K, photo.T)
    assert space.at(space.state, middle, 9) == fs.FREE


def test_missing_depth_stays_unknown(made):
    p, _, _, _ = made
    photo, space = photo_at(p.scan["poses"]["tilt y +15"]), fs.FreeSpace(p.scan["gaps"], WEBCAM)
    photo.depth[H // 2 - 60:H // 2 + 60, W // 2 - 60:W // 2 + 60] = 0
    space.add(photo.depth, K, photo.T)
    assert space.at(space.state, photo.T[:3, 3] + 350 * photo.T[:3, 2], 9) == fs.UNKNOWN


def test_calculation_does_not_know_ros():
    names = {n.name.split(".")[0] for x in ast.walk(ast.parse((SOURCE / "free_space.py").read_text())) if isinstance(x, ast.Import) for n in x.names}
    names |= {(x.module or "").split(".")[0] for x in ast.walk(ast.parse((SOURCE / "free_space.py").read_text())) if isinstance(x, ast.ImportFrom) and not x.level}
    assert names <= {"__future__", "cv2", "numpy", "scipy"}


# -------------------------------------------------- 실제 작업 실행기, 가짜 팔 ---
@pytest.fixture
def gaps(scan, monkeypatch):  # noqa: F811
    from cobot2_gaze import gap_run
    monkeypatch.setattr(gap_run, "COUNTDOWN_S", 1)
    monkeypatch.setattr(gap_run, "RETURN_S", 1)
    monkeypatch.setattr(gap_run, "CROWDED_S", 0.2)
    ask, node, back, world, control, told = scan[:6]
    config = plan().scan
    config["gaps"]["photos"] = 2
    real = gap_run.GapRun.__init__

    def init(self, *a, **k):
        real(self, *a, seed=3)
        self.room["photos"] = self.room["photos_alone"] = 2
    monkeypatch.setattr(gap_run.GapRun, "__init__", init)
    folder = scan_of(plan().rows(["table"]), world["folder"] / "scans")
    back.joints, world["pace"] = list(plan().home), 6.0
    # 가짜 웹캠 자리는 이 스캔이 가장 새것이어도 전에 구한 것을 쓴다
    until(lambda: np.allclose(node.mover.joints(), plan().home, atol=0.2))
    time.sleep(0.5)
    return ask, node, back, world, control, told, folder


def test_check_does_not_move(gaps):
    ask, _, _, world, _, _, _ = gaps
    r = end(ask(job=5)[1], 90)
    assert r.success and "더 찍을" in r.message and not world["moves"], r.message


def test_takes_photos_and_comes_home(gaps):
    ask, _, back, world, _, told, base = gaps
    before = sorted(str(f) for f in base.rglob("*"))
    r = end(ask(job=6)[1], 170)
    assert r.success and not r.away, r.message
    assert np.allclose(back.joints, plan().home, atol=0.2) and all(v == 10.0 for _, v in world["moves"])
    s = world["folder"] / "scans" / r.session
    assert r.session.endswith("_gaps") and len(load_snaps(s)) == 2 and (s / "mosaic").exists()
    assert before == sorted(str(f) for f in base.rglob("*"))          # 시선 계산이 쓰는 스캔은 그대로다
    assert {"CHECK", "COUNTDOWN", "MOVING", "PHOTO", "RETURNING"} <= {t.stage for t in told}


def test_cancel_stops_and_stays(gaps):
    ask, node, back, world, control, told, _ = gaps
    world["pace"] = 1.0
    h, result = ask(job=6)
    until(lambda: world["moves"], 90)
    time.sleep(0.3)
    h.cancel_goal_async()
    r = end(result, 15)
    assert r.error_code == "CANCELED" and r.away
    until(lambda: back._target_joints is None and not control._busy, 5)
    at, n = list(back.joints), len(world["moves"])
    time.sleep(0.6)
    assert np.allclose(at, back.joints) and len(world["moves"]) == n


def test_something_new_on_the_way_stops_the_arm(gaps, monkeypatch):
    """가는 동안 비어 있던 곳에 점이 나타나면 멈추고, 찍고, 그래도 끝나면 시작 자세에 있다."""
    from cobot2_gaze import gap_run
    ask, _, back, world, _, _, _ = gaps
    world["pace"], shown = 2.0, []
    real = gap_run.GapRun._why

    def why(self):
        out = real(self)
        if self.ahead is not None and world["moves"] and not shown and not out and np.abs(np.subtract(self.mover.joints(), self.plan.home)).max() > 2:
            shown.append(self.mover.joints())
            self.something = True
            return "길에 새로 나타난 것이 있어 멈췄습니다"
        return out
    monkeypatch.setattr(gap_run.GapRun, "_why", why)
    r = end(ask(job=6)[1], 170)
    assert shown and r.success and np.allclose(back.joints, plan().home, atol=0.2), r.message


def test_watch_sees_a_new_thing(made):
    """진짜 판정: 길 둘레의 빈 칸에 새 표면이 두 번 이어서 보이면 멈춘다."""
    from cobot2_gaze.gap_run import GapRun
    p, body, space, planner = made
    q = p.scan["poses"]["tilt y +15"]
    photo, run = photo_at(q), GapRun.__new__(GapRun)
    run.stop, run.looked, run.seen, run.something, run.hidden = lambda: "", 0.0, 0, False, np.zeros((H, W), bool)
    run.space, run.body, run.mover = space, body, type("M", (), dict(joints=lambda self: q))()
    run.ahead = np.ones(space.n, bool) & (space.state == fs.FREE)
    seen = dict(depth=photo.depth)
    run.camera = type("C", (), dict(depth_now=lambda self: (seen["depth"], K, photo.T)))()
    for _ in range(3):
        assert run._why() == ""
        run.looked = 0.0
    seen["depth"] = photo.depth.copy()
    seen["depth"][H // 2 - 80:H // 2 + 80, W // 2 - 80:W // 2 + 80] = 330
    assert run._why() == ""
    run.looked = 0.0
    assert "새로" in run._why() and run.something


@pytest.mark.parametrize("why", ["elsewhere", "pose"])
def test_refuses_before_moving(gaps, why):
    ask, node, back, world, _, _, base = gaps
    if why == "elsewhere":
        back.joints = [20, 0, 90, 0, 90, 0]
        until(lambda: abs(node.mover.joints()[0] - 20) < 0.1)
    else:
        f = sorted(base.glob("snaps/*/pose.json"))[2]
        d = json.loads(f.read_text())
        d["T_base_camera"][0][3] += 60
        f.write_text(json.dumps(d))
    r = end(ask(job=6)[1], 60)
    assert r.error_code == "REFUSED" and not world["moves"] and r.away == (why == "elsewhere"), r.message


@pytest.mark.parametrize("why", ["old", "none"])
def test_starts_from_home_without_a_fresh_scan(gaps, why):
    """오래된 스캔은 믿지 않고, 스캔이 없어도 시작 자세에서 찍으며 넓혀 간다."""
    from cobot2_gaze.scan_files import load_frame, moving_frames
    ask, _, back, world, _, _, base = gaps
    if why == "old":
        for f in base.glob("snaps/*/pose.json"):
            os.utime(f, (time.time() - 3600,) * 2)
    else:
        base.rename(base.with_name("other"))
    r = end(ask(job=5)[1], 90)
    assert r.success and "시작 자세부터" in r.message and not world["moves"], r.message
    r = end(ask(job=6)[1], 170)
    assert r.success and np.allclose(back.joints, plan().home, atol=0.2), r.message
    s = world["folder"] / "scans" / r.session
    snaps = load_snaps(s)
    assert [x.label for x in snaps] == ["home", "gap 1", "gap 2"] and not (s / "base.json").exists() and (s / "mosaic/mosaic.json").exists()
    frames = [load_frame(f)[0] for f in moving_frames(s)]                # 이동 중 사진마다 그때의 관절을 안다
    assert frames and all(np.linalg.norm((arm.tool0(f.joints) @ MOUNT)[:3, 3] - f.T[:3, 3]) < 5 for f in frames)


def test_window_button_checks_asks_then_fills(gaps, monkeypatch):
    """창의 '빈 곳 더 찍기': 계산 → 사람의 확인 → 이동. 확인하지 않으면 움직이지 않는다."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
    from cobot2_gaze import calibration_window as cw
    from cobot2_gaze.scan_link import ScanLink
    _, node, back, world, _, _, _ = gaps
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["test"])
    asked, said = [], dict(go=False)

    class Motion:
        def __init__(self, parent, title, what, items):
            asked.append((what, items))

        def exec_(self):
            return int(said["go"])
    monkeypatch.setattr(cw, "MotionDialog", Motion)
    monkeypatch.setattr(cw, "get_package_share_directory", lambda _: str(SOURCE.parent))
    link = ScanLink()
    w = cw.Window(link, node.store, "python3")

    def wait(what, seconds):
        stop = time.monotonic() + seconds
        while not what():
            assert time.monotonic() < stop, w.notice.text() if hasattr(w, "notice") else "시간 초과"
            app.processEvents()
            time.sleep(0.01)
    try:
        wait(lambda: link.scan_ready() and link.camera_on(), 8)
        w.fill_gaps()
        wait(lambda: asked and not w.busy(), 60)
        assert "맵 넓히기" in asked[0][0] and any("15 cm" in x for x in asked[0][1]) and not world["moves"]
        said["go"] = True
        w.fill_gaps()
        wait(lambda: len(asked) == 2 and not w.busy(), 200)
        assert world["moves"] and np.allclose(back.joints, plan().home, atol=0.2) and w.back_btn.isHidden()
    finally:
        w.kind = None
        w.close()
        link.close()
