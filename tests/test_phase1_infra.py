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


def test_camera_panel_zg_override_guarded_by_lock():
    """lock_manual_w_z 미체크 시 이전 서버 응답으로 채워진 ent_zg가 다음 클릭 override로 새지 않아야 합니다."""
    class _Var:
        def __init__(self, value):
            self._v = value

        def get(self):
            return self._v

    sent = []
    panel = object.__new__(CameraGraspPanel)
    panel._drag_start_canvas = (200, 150)
    panel._drag_line_id = None
    panel.canvas = SimpleNamespace(delete=lambda *_a: None)
    panel._clamp_canvas = lambda x, y: (x, y)
    panel._canvas_to_raw_uv = lambda x, y: (x, y)
    panel.click_mode = _Var("pick")
    panel.ent_label = _Var("button")
    panel.ent_zg = _Var("205.6")
    panel.ent_w = _Var(30.0)
    panel.drag_span_var = _Var(False)
    panel.pin_center_var = _Var(False)
    panel.use_6dof_dial = _Var(False)
    panel.lock_manual_w_z = _Var(False)
    panel.bridge = SimpleNamespace(
        send_grasp_click=lambda u, v, **kw: sent.append((u, v, kw)),
        log=lambda *_a: None,
    )

    # 1) 체크박스 해제: 이전 button 클릭의 ent_zg=205.6, ent_w=30.0이 전송되지 않아야 함
    panel._on_left_release(SimpleNamespace(x=200, y=150))
    assert sent[-1][2]["override_grasp_z_mm"] is None
    assert sent[-1][2]["override_width_mm"] is None

    # 2) 체크박스 활성: 명시적 수동 고정 값(145.0, 45.0)이 정상 전송되어야 함
    panel.lock_manual_w_z = _Var(True)
    panel.ent_zg = _Var("145.0")
    panel.ent_w = _Var(45.0)
    panel._drag_start_canvas = (200, 150)
    panel._on_left_release(SimpleNamespace(x=200, y=150))
    assert sent[-1][2]["override_grasp_z_mm"] == 145.0
    assert sent[-1][2]["override_width_mm"] == 45.0


def test_tf_stamp_sync_estimate_guard_and_jog_mid_zyz():
    """RGB-TF 스탬프 짝 정합성, EstimateGrasp 계산 중 태스크 실행 잠금, 조그 중간 ZYZ 포착 검증."""
    import threading
    from types import SimpleNamespace
    import numpy as np
    from cobot2_perception.grasp_estimator_node import GraspEstimatorNode
    from cobot2_hmi.task_config_panel import TaskAndConfigPanel
    from cobot2_control.executor import TaskExecutor
    from cobot2_control.fake_backends import _FakeArmBackend, _FakeGripperBackend
    from cobot2_control.primitives import ArmStep, ReachPose, TargetPose
    from cobot2_control.task_types import load_zone_config, resolve_constraints
    from pathlib import Path

    # 1) _get_latest_rgb_with_stamp(): 캐시된 이미지와 디코딩 스탬프가 항상 쌍으로 반환되어야 함
    node = object.__new__(GraspEstimatorNode)
    node.lock = threading.Lock()
    img_a = np.zeros((4, 4, 3), dtype=np.uint8)
    node.latest_rgb = img_a
    node._latest_rgb_comp_bytes = None
    node._latest_rgb_comp_mono = 0.0
    node._decoded_rgb_mono = 1.0
    node._latest_rgb_stamp = SimpleNamespace(sec=10, nanosec=200)
    node._decoded_rgb_stamp = SimpleNamespace(sec=10, nanosec=100)
    rgb_out, stamp_out = node._get_latest_rgb_with_stamp()
    assert rgb_out is img_a
    assert (stamp_out.sec, stamp_out.nanosec) == (10, 100)

    # 2) TaskConfigPanel._send_task(): estimate_busy=True면 직전 타깃으로 태스크를 보내지 않아야 함
    logs = []
    sent_tasks = []
    tp = object.__new__(TaskAndConfigPanel)
    tp.bridge = SimpleNamespace(
        estimate_busy=True,
        lock=threading.Lock(),
        primary_target=SimpleNamespace(grasp_ok=True),
        secondary_target=None,
        log=lambda lvl, msg: logs.append((lvl, msg)),
        send_task_goal=lambda **kw: sent_tasks.append(kw),
    )
    tp._send_task("HANDOVER")
    assert sent_tasks == []
    assert any("계산 중" in m for _, m in logs)

    # 3) manual_jog 중간 ZYZ 포즈 샘플링 확인
    zc = load_zone_config(Path("src/cobot2_control/config/zones.yaml"))
    c = resolve_constraints(zone_config=zc)
    arm = _FakeArmBackend()
    arm.pose = [400.0, 0.0, 350.0, 0.0, 180.0, 0.0]
    goal = [400.0, 0.0, 350.0, 90.0, 170.0, 90.0]
    ex = TaskExecutor(arm, _FakeGripperBackend(), zone_config=zc)
    outcome = ex.execute_arm_step(
        ArmStep(generator=TargetPose(goal), termination=ReachPose(), constraints=c, label="manual_jog")
    )
    assert "jog_mid_zyz" in outcome.command_summary


def test_method_b_roi_halo_and_refine_stale_guard():
    """방식 B 검증: 1) ROI 역투영 단순 팽창 제외, 2) RefineGrasp generation/header.stamp stale 발행 차단, 3) 고속 RG2 FK 정합."""
    import math
    import threading
    from types import SimpleNamespace
    import numpy as np
    from scipy.spatial.transform import Rotation
    import cobot2_perception.grasp_estimator_node as ge_mod
    from cobot2_perception.grasp_estimator_node import GraspEstimatorNode
    from cobot2_perception.grasp_6dof_selector import Grasp6DConfig
    from cobot2_perception.grasp_types import GraspEstimate
    from cobot2_perception.urdf_self_filter import compute_rg2_link_transforms

    # 0) 6-DoF 기본값에서 중복 corridor 검사 비활성 확인
    assert Grasp6DConfig().enable_corridor_check is False

    # 1) _backproject_roi_around_mask(): 중앙 마스크 + 4mm 팽창 영역은 제외되고 바깥 지지면 링은 보존되어야 함
    node = object.__new__(GraspEstimatorNode)
    h, w = 120, 120
    dm = np.full((h, w), 0.50, dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[50:70, 50:70] = 255
    dm_msg = SimpleNamespace(encoding="32fc1", height=h, width=w, data=dm.tobytes())
    mask_msg = SimpleNamespace(height=h, width=w, data=mask.tobytes())
    info_msg = SimpleNamespace(k=[500.0, 0.0, 60.0, 0.0, 500.0, 60.0, 0.0, 0.0, 1.0])
    pts_roi = node._backproject_roi_around_mask(dm_msg, info_msg, mask_msg, np.eye(4), margin_px=40, stride=2, exclude_halo_m=0.004)
    assert pts_roi is not None and pts_roi.shape[0] > 0
    # 0.5m에서 중앙 20x20px 마스크(+-10px=+-10mm) + 4px(4mm) 팽창 내부 점은 존재하지 않아야 함
    in_core = (np.abs(pts_roi[:, 0]) < 0.011) & (np.abs(pts_roi[:, 1]) < 0.011)
    assert int(np.count_nonzero(in_core)) == 0
    # 바깥 지지면 링(20~40mm) 점은 보존되어야 함
    in_ring = (np.hypot(pts_roi[:, 0], pts_roi[:, 1]) >= 0.020) & (np.hypot(pts_roi[:, 0], pts_roi[:, 1]) <= 0.045)
    assert int(np.count_nonzero(in_ring)) > 50

    # 2) _srv_refine_grasp(): stale age / superseded generation이면 /cobot2/primary_target 발행을 스킵하고 response만 채워야 함
    now_ns = [10_000_000_000]  # 10.0s
    published = []
    warnings = []
    rnode = object.__new__(GraspEstimatorNode)
    rnode.lock = threading.Lock()
    rnode.depth_cond = threading.Condition(rnode.lock)
    rnode.latest_depth_m = np.full((32, 32), 0.5, dtype=np.float32)
    rnode._latest_depth_comp = None
    rnode.latest_depth_mono = 9999.0
    rnode.latest_info = (500.0, 500.0, 16.0, 16.0)
    rnode.latest_cam_frame = "camera_color_optical_frame"
    rnode.floor_z_m = 0.099
    rnode.finger_margin_m = 0.011
    rnode.self_filter_mode = "off"
    rnode.urdf_self_filter = None
    rnode.self_filter_padding_m = 0.008
    rnode.publish_sf_debug = False
    rnode.grasp_algorithm = "local_antipodal_6dof"
    rnode._target_gen = 0
    rnode.get_clock = lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(
            nanoseconds=now_ns[0],
            to_msg=lambda: SimpleNamespace(sec=now_ns[0] // 1_000_000_000, nanosec=now_ns[0] % 1_000_000_000),
        )
    )
    rnode.get_logger = lambda: SimpleNamespace(warning=lambda m: warnings.append(m), info=lambda m: None)
    rnode._get_latest_depth_with_stamp = lambda: (rnode.latest_depth_m, SimpleNamespace(sec=10, nanosec=0))
    rnode._lookup_T_base_cam = lambda *_a: np.eye(4)
    rnode._lookup_rg2_link_transforms = lambda *_a: {}
    rnode._build_cfg_6d = lambda: Grasp6DConfig()
    rnode._publish_self_filter_debug = lambda *_a: None
    rnode._publish_target = lambda est, **_kw: published.append(est) or SimpleNamespace(grasp_ok=est.grasp_ok)

    est_ok = GraspEstimate(grasp_ok=True, position_m=(0.4, 0.0, 0.2), quat_xyzw=(0.0, 0.0, 0.0, 1.0), width_m=0.04)
    orig_refine = ge_mod.refine_grasp_from_close_rgbd
    orig_from_msg = ge_mod.estimate_from_ros_msg
    orig_to_msg = ge_mod.estimate_to_ros_msg
    try:
        ge_mod.estimate_from_ros_msg = lambda _m: est_ok
        ge_mod.estimate_to_ros_msg = lambda e, stamp_msg=None: SimpleNamespace(grasp_ok=e.grasp_ok)
        ge_mod.refine_grasp_from_close_rgbd = lambda *_a, **_kw: SimpleNamespace(
            success=True, error_code="", message="ok", refined=est_ok,
            center_shift_m=0.0, yaw_shift_deg=0.0, width_delta_m=0.0, recommended_open_width_m=0.06, diagnostics=None,
        )
        req = SimpleNamespace(
            timeout_s=2.0, roi_radius_m=0.08, max_drift_m=0.06, wait_fresh_frame=False,
            initial_target=SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0))),  # 9s 전 요청 = 만료!
        )
        resp = SimpleNamespace()
        rnode._srv_refine_grasp(req, resp)
        assert resp.success is True
        assert resp.refined_target.grasp_ok is True
        assert published == [], "만료된 RefineGrasp 결과는 /cobot2/primary_target을 덮어쓰면 안 됩니다."
        assert any("stale" in w for w in warnings)

        # 최신 요청(age=0.2s)은 정상 발행되어야 함
        req.initial_target.header.stamp = SimpleNamespace(sec=9, nanosec=800_000_000)
        rnode._srv_refine_grasp(req, resp)
        assert len(published) == 1
    finally:
        ge_mod.refine_grasp_from_close_rgbd = orig_refine
        ge_mod.estimate_from_ros_msg = orig_from_msg
        ge_mod.estimate_to_ros_msg = orig_to_msg

    # 3) 사전 계산된 고속 RG2 FK가 기존 Rotation.from_euler 기준값과 오차 < 1e-12 일치 확인
    T0 = np.eye(4)
    T0[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.3, 0.5]).as_matrix()
    T0[:3, 3] = [0.3, -0.1, 0.4]
    tfs = compute_rg2_link_transforms(T0, finger_joint_rad=0.25)
    c, s = math.cos(0.25), math.sin(0.25)
    R_ro = np.eye(4); R_ro[:3, :3] = Rotation.from_euler("xyz", [0.0, 0.0, math.pi]).as_matrix(); R_ro[:3, 3] = [0.0, 0.017178, 0.125797]
    Rx_neg = np.array([[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, 1]], dtype=np.float64)
    assert np.allclose(tfs["rg2_right_outer_knuckle"], T0 @ R_ro @ Rx_neg, atol=1e-12)




