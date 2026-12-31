"""Phase 1 공통 인프라·버그 수정 회귀 테스트.

검증 범위:
  1-1. HMI 2차/목표 지점 클릭이 `EstimateGrasp(SAM 2)` 대신 `/cobot2/query_point_3d` -> `manual_target` 경로 사용
  1-2. 단발 `SegmentAtPixel` 마스크 응답이 `/seg/overlay` 및 `/seg/overlay/compressed`로 발행됨
  1-3. `estimate_local_support_z_m` 로컬 지지면 추정(바닥/박스 위/반투명 노이즈/가장자리) + `compute_pick_plan` 충돌 방지
  1-4. 배치 해제/복구/빈손 재개방 시 `MAX_WIDTH_MM` 고정 대신 실측 폭 기반 안전 개방 폭 산출
  1-5. `APPROACH` 이전 IK 도달 가능성 사전 검사(`UNREACHABLE_POSE`) 및 다회차 무오염 복귀
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cobot2_control.robot_tasks import (
    Constraints,
    DestinationSpec,
    GraspTarget,
    TaskCommand,
    TaskExecutor,
    TaskStatus,
    ZoneConfig,
    _FakeArmBackend,
    _FakeGripperBackend,
    compute_pick_plan,
)
from cobot2_control.rg2_gripper import MAX_WIDTH_MM
from cobot2_hmi.camera_panel import CameraGraspPanel
from cobot2_hmi.ros_bridge import Pixel3DResult
from cobot2_perception.grasp_geometry import (
    estimate_grasp_from_cloud_base,
    estimate_local_support_z_m,
)


class _RecordingGripper(_FakeGripperBackend):
    """전송된 개방/파지 폭 기록용 경량 그리퍼 모의 백엔드."""

    def __init__(self, initial_width_mm: float = 40.0, obj_mm: float | None = 17.5):
        super().__init__(virtual_object_mm=obj_mm)
        self._initial_w = initial_width_mm
        self.width_mm = initial_width_mm
        self.sent: list[tuple[str, float]] = []
        self._return_none_width = False

    def get_width_mm(self):
        if self._return_none_width:
            return None
        return self.width_mm

    def move_to_width(self, width_mm: float, force_n: float = 15.0, **kw):
        self.sent.append(("move", float(width_mm)))
        fb = super().move_to_width(width_mm, force_n, **kw)
        self.width_mm = fb.width_mm if fb.width_mm is not None else float(width_mm)
        return fb


class _RecordingArm(_FakeArmBackend):
    """이동 명령 호출 횟수를 기록하는 Arm 모의 백엔드."""

    def __init__(self, *, reachable_radius_mm: float | None = None):
        super().__init__(reachable_radius_mm=reachable_radius_mm)
        self.move_line_calls = 0
        self.move_joint_calls = 0

    def send_move_line(self, *args, **kwargs):
        self.move_line_calls += 1
        return super().send_move_line(*args, **kwargs)

    def send_move_joint(self, *args, **kwargs):
        self.move_joint_calls += 1
        return super().send_move_joint(*args, **kwargs)


def _make_xy_plane(cx: float, cy: float, r_in: float, r_out: float, z: float, n_side: int = 24) -> np.ndarray:
    xs = np.linspace(cx - r_out, cx + r_out, n_side)
    ys = np.linspace(cy - r_out, cy + r_out, n_side)
    xx, yy = np.meshgrid(xs, ys)
    rr = np.hypot(xx - cx, yy - cy)
    m = (rr >= r_in) & (rr <= r_out)
    return np.column_stack([xx[m], yy[m], np.full(int(np.count_nonzero(m)), z, dtype=np.float64)])


def _make_box_obj(cx: float, cy: float, z_bot: float, z_top: float, w: float = 0.03, l: float = 0.08) -> np.ndarray:
    xs = np.linspace(cx - w * 0.5, cx + w * 0.5, 10)
    ys = np.linspace(cy - l * 0.5, cy + l * 0.5, 16)
    xx, yy = np.meshgrid(xs, ys)
    zs = np.linspace(z_bot, z_top, 3)
    pts = [np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, z, dtype=np.float64)]) for z in zs]
    return np.vstack(pts)


def test_support_z_floor_and_elevated_box_with_noise():
    """바닥/박스 위/반투명 노이즈/박스 가장자리/점군 부족 케이스에서 지지면 Z 추정 검증."""
    obj_on_floor = _make_box_obj(0.40, 0.00, 0.004, 0.024)
    floor_ring = _make_xy_plane(0.40, 0.00, 0.00, 0.12, 0.005)
    assert estimate_local_support_z_m(floor_ring, obj_on_floor, 0.0036) == pytest.approx(0.0036, abs=1e-4)

    # 박스 위 물체 + 반투명 뚜껑 하부 노이즈 25% + 박스 밖 낮은 바닥 일부
    rng = np.random.default_rng(7)
    obj_on_box = _make_box_obj(0.45, 0.35, 0.082, 0.118)
    box_top = _make_xy_plane(0.45, 0.35, 0.00, 0.11, 0.083, n_side=28)
    low_noise_n = int(box_top.shape[0] * 0.30)
    low_noise = np.column_stack([
        box_top[:low_noise_n, 0],
        box_top[:low_noise_n, 1],
        rng.uniform(0.004, 0.060, size=low_noise_n),
    ])
    roi = np.vstack([box_top, low_noise])
    sup = estimate_local_support_z_m(roi, obj_on_box, 0.0036)
    assert sup == pytest.approx(0.083, abs=0.004)

    # 추정된 H 및 compute_pick_plan 상공/파지 높이가 박스 윗면 위를 유지하는지 경계 계약 검증
    est = estimate_grasp_from_cloud_base(obj_on_box, floor_z_m=0.0036, all_roi_base=roi, label="banana")
    assert est.grasp_ok
    assert est.height_m == pytest.approx(0.035, abs=0.006)

    cfg = ZoneConfig(floor_z_mm=29.5, min_object_height_mm=15.0)
    tgt = GraspTarget(
        base_mm=[est.position_m[0] * 1000.0, est.position_m[1] * 1000.0, est.position_m[2] * 1000.0],
        height_mm=est.height_m * 1000.0,
        width_mm=max(10.0, est.width_m * 1000.0),
    )
    plan = compute_pick_plan(tgt, [400.0, 0.0, 320.0, 0.0, 180.0, 0.0], cfg, Constraints())
    assert plan["grip"][2] > 83.0
    assert plan["above"][2] > est.position_m[2] * 1000.0 + 50.0

    # 점군 부족/None 및 얇은 물체는 fallback 바닥 유지
    assert estimate_local_support_z_m(None, obj_on_box, 0.0036) == pytest.approx(0.0036)
    assert estimate_local_support_z_m(roi[:5], obj_on_box, 0.0036) == pytest.approx(0.0036)
    thin = _make_box_obj(0.40, 0.00, 0.004, 0.014)
    assert estimate_local_support_z_m(floor_ring, thin, 0.0036) == pytest.approx(0.0036)


def test_hmi_secondary_point_uses_query_point_3d_not_grasp_click():
    """HMI 2차/목표 지점 등록이 EstimateGrasp(SAM) 대신 query_point_3d -> manual_target을 호출하는지 검증."""
    calls: dict = {"query": [], "manual": [], "grasp_click": [], "logs": []}

    class _FakeBridge:
        def query_pixel_3d(self, u, v, cb):
            calls["query"].append((u, v))
            cb(Pixel3DResult(ok=True, base_mm=(420.5, -110.2, 4.1)))

        def send_manual_target(self, tgt, slot="primary"):
            calls["manual"].append((slot, tgt))

        def send_grasp_click(self, *args, **kwargs):
            calls["grasp_click"].append((args, kwargs))

        def log(self, level, msg):
            calls["logs"].append((level, msg))

    panel = object.__new__(CameraGraspPanel)
    panel.bridge = _FakeBridge()
    panel._set_secondary_point(640, 360, label="place_spot")

    assert calls["grasp_click"] == []
    assert calls["query"] == [(640, 360)]
    assert len(calls["manual"]) == 1
    slot, tgt = calls["manual"][0]
    assert slot == "secondary"
    assert tgt.source == "query_point_3d"
    assert tgt.name == "place_spot"
    assert tgt.base_mm == [420.5, -110.2, 4.1]
    assert tgt.width_mm == 0.0

    # 깊이 역투영 실패 시 타깃을 덮어쓰지 않고 ERROR 로그만 기록
    class _FailBridge(_FakeBridge):
        def query_pixel_3d(self, u, v, cb):
            cb(Pixel3DResult(ok=False))

    panel.bridge = _FailBridge()
    panel._set_secondary_point(10, 10, label="place_spot")
    assert len(calls["manual"]) == 1
    assert any(lv == "ERROR" for lv, _ in calls["logs"])


def test_release_and_recover_width_clamped_to_measured_width():
    """마커(17.5mm) 해제 시 MAX_WIDTH_MM 대신 실측+여유 폭으로 제한되고, 폭 미측정 시 MAX_WIDTH_MM 폴백."""
    arm = _RecordingArm()
    grip = _RecordingGripper(initial_width_mm=30.0, obj_mm=17.5)
    ex = TaskExecutor(arm, grip, zone_config=ZoneConfig(floor_z_mm=29.5, min_object_height_mm=10.0))

    res = ex.run(
        TaskCommand(
            task_id="release-clamp-marker",
            action="PLACE_AT",
            target=GraspTarget(name="marker", base_mm=[420.0, 50.0, 50.0], width_mm=17.5, height_mm=20.0),
            destination=DestinationSpec(base_pose_mm=[440.0, 140.0, 40.0, 0.0, 180.0, 0.0]),
        )
    )
    assert res.status == TaskStatus.SUCCEEDED, res.message
    # 마지막 이동이 해제 개방(place_open)이며 17.5 + 30.0 = 47.5 mm로 클램핑되어야 함
    assert grip.sent[-1][1] == pytest.approx(47.5, abs=0.5)
    assert grip.sent[-1][1] < MAX_WIDTH_MM

    # recover_release: 실측 폭(17.5 mm) 기준 +35 mm = 52.5 mm
    grip.width_mm = 17.5
    grip.sent.clear()
    rec_res = ex.recover_release()
    assert rec_res.status == TaskStatus.SUCCEEDED
    assert grip.sent[-1][1] == pytest.approx(52.5, abs=0.5)

    # 폭 미측정(None) 시 MAX_WIDTH_MM 안전 폴백
    grip._return_none_width = True
    grip.sent.clear()
    rec_fb = ex.recover_release()
    assert rec_fb.status == TaskStatus.SUCCEEDED
    assert grip.sent[-1][1] == pytest.approx(MAX_WIDTH_MM, abs=0.1)


def test_missed_reopen_bounded_and_unreachable_pose_aborts_before_motion():
    """IK 도달 불가 타깃은 이동 0회로 UNREACHABLE_POSE 차단되고, 다음 정상 사이클이 오염 없이 완주됨."""
    from cobot2_control.robot_tasks import load_zone_config
    from pathlib import Path

    real_cfg = load_zone_config(Path("src/cobot2_control/config/zones_real.yaml"))
    arm = _RecordingArm(reachable_radius_mm=600.0)
    grip = _RecordingGripper(initial_width_mm=20.0, obj_mm=17.5)
    ex = TaskExecutor(arm, grip, zone_config=real_cfg)

    # Cycle 1: 실기 바나나 케이스(r = 639.9 mm > 600 mm)
    r_bad = ex.run(
        TaskCommand(
            task_id="ik-unreachable",
            action="PLACE_AT",
            target=GraspTarget(name="banana", base_mm=[474.36, 429.49, 119.56], width_mm=16.6, height_mm=38.5),
            destination=DestinationSpec(base_pose_mm=[420.0, 120.0, 40.0, 0.0, 180.0, 0.0]),
        )
    )
    assert r_bad.status == TaskStatus.FAILED
    assert r_bad.error_code == "UNREACHABLE_POSE"
    assert arm.move_line_calls == 0
    assert arm.move_joint_calls == 0
    assert grip.sent == []
    assert ex.holding_object is False

    # Cycle 2: 도달 가능 타깃 정상 실행 (상태 오염 없음)
    r_ok = ex.run(
        TaskCommand(
            task_id="ik-reachable",
            action="PLACE_AT",
            target=GraspTarget(name="marker", base_mm=[467.3, 110.2, 48.0], width_mm=17.5, height_mm=18.5),
            destination=DestinationSpec(base_pose_mm=[420.0, 140.0, 40.0, 0.0, 180.0, 0.0]),
        )
    )
    assert r_ok.status == TaskStatus.SUCCEEDED, r_ok.message
    assert arm.move_line_calls > 0
    assert ex.holding_object is False

    # GRASP_MISSED: 기존 Wave 1 계약대로 빈손 자동 재개방(MAX_WIDTH_MM) 유지
    empty_grip = _RecordingGripper(initial_width_mm=20.0, obj_mm=None)
    ex_empty = TaskExecutor(_RecordingArm(), empty_grip, zone_config=real_cfg)
    r_miss = ex_empty.run(
        TaskCommand(
            task_id="missed-reopen-bound",
            action="PLACE_AT",
            target=GraspTarget(name="marker", base_mm=[420.0, 50.0, 48.0], width_mm=17.5, height_mm=18.5),
            destination=DestinationSpec(base_pose_mm=[420.0, 140.0, 40.0, 0.0, 180.0, 0.0]),
        )
    )
    assert r_miss.error_code == "GRASP_MISSED"
    assert empty_grip.sent[-1][1] == pytest.approx(MAX_WIDTH_MM, abs=0.5)


@pytest.mark.parametrize("answer, ok", [("right", True), ("wrong", False), ("refused", False), ("silent", True)])
def test_reachable_does_not_trust_ikin_alone(answer, ok):
    """DRCF는 닿지 않는 포즈에도 success=True와 엉뚱한 관절값을 준다 (실기 Z=423.84 mm에서 J3=699도)."""
    from types import SimpleNamespace
    from cobot2_control.m0609_arm import ArmError, M0609Arm, ServiceRejected

    goal = [532.25, -97.77, 423.84, 90.01, 180.0, 75.01]

    def call(key, timeout=3.0, **values):
        if answer == "refused":
            raise ServiceRejected("ikin")
        if answer == "silent":                           # 응답이 없으면 전처럼 막지 않는다
            raise ArmError("timeout")
        if key == "ikin":
            return SimpleNamespace(conv_posj=[-11.1, -309.1, 699.4, 0.4, -210.3, -26.1])
        return SimpleNamespace(conv_posx=goal if answer == "right" else [496.1, -91.2, 381.3, 78.5, -179.9, 63.5])

    arm = M0609Arm.__new__(M0609Arm)
    arm._clients = {"ikin": SimpleNamespace(wait_for_service=lambda timeout_sec: True)}
    arm._call_service = call
    assert arm.check_pose_reachable(goal)[0] is ok


class _ReachArm(_RecordingArm):
    """그리퍼를 수직으로 내린 M0609가 닿는 범위를 아는 팔. 닿지 않는 곳으로 보내면 실제 제어기처럼 거절합니다."""

    def __init__(self, pose):
        super().__init__()
        self.pose, self.sent = list(pose), []

    def check_pose_reachable(self, pose, *, ref=0, **kwargs):
        wrist_z = pose[2] + 121.0 + 212.6 - 135.0
        return float(np.linalg.norm([pose[0], pose[1], wrist_z])) < 411.0 + 368.0, "reach"

    def send_move_line(self, target, *args, **kwargs):
        assert self.check_pose_reachable(target)[0], f"NOT REACHABLE {target[:3]}"
        self.sent.append([float(v) for v in target[:6]])
        return super().send_move_line(target, *args, **kwargs)


@pytest.mark.parametrize("spot, lowered", [([532.25, -97.77, 54.3], True), ([400.0, 0.0, 54.3], False)])
def test_transit_goes_only_as_high_as_the_arm_reaches(spot, lowered):
    """대기 자세(Z=424 mm) 높이로는 닿지 않는 물체 위로는 낮춰서 가고, 닿으면 전처럼 그 높이로 감 (실기 DRCF 1206)."""
    from cobot2_control.robot_tasks import load_zone_config
    from pathlib import Path

    events = []
    arm = _ReachArm([367.0, 0.0, 423.84, 0.0, 180.0, 0.0])
    ex = TaskExecutor(
        arm,
        _RecordingGripper(initial_width_mm=20.0, obj_mm=40.0),
        zone_config=load_zone_config(Path("src/cobot2_control/config/zones_real.yaml")),
        event_callback=lambda e: events.append(e.event),
    )
    target = GraspTarget(name="box", base_mm=spot, width_mm=40.0, height_mm=50.0)
    res = ex.run(TaskCommand(task_id="reach", action="PICK_HOLD", target=target))
    assert res.status == TaskStatus.SUCCEEDED, res.message
    over = next(p for p in arm.sent if np.allclose(p[:2], spot[:2]))
    assert ("lower_transit" in events) is lowered
    assert (over[2] < 400.0) is lowered
    assert over[2] >= spot[2] + 100.0                    # 물체 위 안전 높이는 지킨다
    if lowered:
        assert arm.check_pose_reachable([*over[:2], over[2] + 20.0])[0]      # 팔을 끝까지 뻗지 않는다


def test_seg_overlay_publisher_renders_mask_when_subscribed():
    """단발 SegmentAtPixel 마스크 응답이 구독자 존재 시 /seg/overlay에 녹색 오버레이로 발행됨."""
    from cobot2_perception.grasp_estimator_node import GraspEstimatorNode
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image

    raw_published: list = []
    comp_published: list = []

    class _FakePub:
        def __init__(self, sink, count):
            self._sink = sink
            self._count = count

        def get_subscription_count(self):
            return self._count

        def publish(self, msg):
            self._sink.append(msg)

    node = object.__new__(GraspEstimatorNode)
    node.bridge = CvBridge()
    node.seg_overlay_pub = _FakePub(raw_published, 1)
    node.seg_overlay_comp_pub = _FakePub(comp_published, 1)
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: SimpleNamespace(sec=1, nanosec=0)))
    node.get_logger = lambda: SimpleNamespace(warning=lambda m: (_ for _ in ()).throw(AssertionError(m)))

    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb_msg = node.bridge.cv2_to_imgmsg(rgb, encoding="rgb8")
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[40:80, 60:100] = 255
    mask_msg = Image()
    mask_msg.height = 120
    mask_msg.width = 160
    mask_msg.encoding = "mono8"
    mask_msg.step = 160
    mask_msg.data = mask.tobytes()

    node._publish_seg_overlay(rgb_msg, mask_msg, u=80, v=60, label="marker", cam_frame="camera_color_optical_frame")
    assert len(raw_published) == 1
    assert len(comp_published) == 1
    out_rgb = node.bridge.imgmsg_to_cv2(raw_published[0], desired_encoding="rgb8")
    # 마스크 내부 녹색 채널이 채워져야 함
    assert int(out_rgb[50, 70, 1]) > 70
    assert bytes(comp_published[0].data)[:2] == b"\xff\xd8"  # JPEG magic bytes

    # 구독자 0명일 때는 불필요한 인코딩/발행을 건너뜀
    node.seg_overlay_pub = _FakePub(raw_published, 0)
    node.seg_overlay_comp_pub = _FakePub(comp_published, 0)
    node._publish_seg_overlay(rgb_msg, mask_msg, u=80, v=60, label="marker", cam_frame="camera_color_optical_frame")
    assert len(raw_published) == 1 and len(comp_published) == 1


def test_taught_poses_crud_and_hmi_home_lookout_split(tmp_path):
    """개발/테스트용 티칭 포즈 JSON CRUD 및 HMI 홈/관찰 자세 분리 동작 검증."""
    from cobot2_hmi.manual_panel import ManualControlPanel
    from cobot2_hmi.ros_bridge import HmiRosBridge
    from cobot2_hmi.taught_poses import (
        HOME_JOINTS_DEG,
        delete_taught_pose,
        load_taught_poses,
        save_taught_pose,
    )

    store = tmp_path / "taught_poses.json"
    assert load_taught_poses(store) == {}

    save_taught_pose("box_view", [12.345, -10.0, 75.0, 0.0, 110.0, 0.0], [420.1, 180.2, 310.3, 0.0, 165.0, 0.0], gripper_width_mm=20.0, path=store)
    save_taught_pose("table_left", [25.0, -5.0, 80.0, 0.0, 105.0, 0.0], [380.0, 120.0, 290.0, 0.0, 180.0, 0.0], path=store)
    loaded = load_taught_poses(store)
    assert set(loaded.keys()) == {"box_view", "table_left"}
    assert loaded["box_view"].joints_deg == [12.35, -10.0, 75.0, 0.0, 110.0, 0.0]
    assert loaded["box_view"].gripper_width_mm == 20.0

    # 손상 JSON 복원성
    bad = tmp_path / "bad.json"
    bad.write_text("{corrupt", encoding="utf-8")
    assert load_taught_poses(bad) == {}

    # 삭제 확인
    after_del = delete_taught_pose("box_view", path=store)
    assert list(after_del.keys()) == ["table_left"]

    # send_move_joints가 ManualMove 계약(command_type="move_joints", 0.0=서버 기본값)을 채우는지 검증
    dispatched = []
    fake_bridge = object.__new__(HmiRosBridge)
    fake_bridge._dispatch_manual_goal = lambda label, builder, drop_if_busy=False: dispatched.append((label, builder, drop_if_busy))
    fake_bridge.send_move_joints(list(HOME_JOINTS_DEG))
    assert len(dispatched) == 1
    assert dispatched[0][0] == "move_joints"
    goal = SimpleNamespace(command_type="", frame_id="", target_joints_deg=[], joint_speed_deg_s=-1.0, force_guard=False, ignore_bounds=True)
    dispatched[0][1](goal)
    assert goal.command_type == "move_joints"
    assert goal.target_joints_deg == [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
    assert goal.joint_speed_deg_s == 0.0
    assert goal.force_guard is True

    # HMI 홈 vs 관찰 자세 버튼 핸들러 분리 검증
    panel = object.__new__(ManualControlPanel)
    calls = []
    panel.bridge = SimpleNamespace(
        send_lookout=lambda: calls.append(("lookout", None)),
        send_move_joints=lambda j: calls.append(("move_joints", list(j))),
        log=lambda *_args: None,
    )
    panel._move_lookout()
    panel._move_home()
    assert calls == [
        ("lookout", None),
        ("move_joints", [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]),
    ]

