"""Phase 2 Step 2-B 통합 검증 테스트.

검증 범위:
  1. `grasp_estimator_node`: Dynamic Parameter (`grasp_algorithm`, `grasp_6dof_sampling_mode`, `grasp_6dof_max_approach_z`)
  2. `grasp_refine`: 기울어진 6-DoF 재관측 시 `local_antipodal_6dof` 유지 및 전체 충돌 시 안전 실패(`TARGET_LOST`)
  3. `planners.compute_pick_plan`: 박스 위 `target.grasp_z_mm` 절대 `base_link` Z 계약(이중 합산 방지)
  4. `planners.apply_keep_level_pose`: 측면 6-DoF 파지 후 `delivery_yaw_offset_deg` 회전 시 수평 기울기 유지
  5. `skills._skill_press`: 6-DoF 벽면 버튼(`quat_xyzw`) 접근축 기반 웨이포인트 + `ForceExceed("norm")` 종료
  6. 다회차 실행·리셋 무오염(`Cycle 1 6-DoF HANDOVER -> Cycle 2 벽면 PRESS -> Cycle 3 4-DoF PLACE_AT`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cobot2_control.executor import TaskExecutor
from cobot2_control.fake_backends import _FakeArmBackend, _FakeGripperBackend
from cobot2_control.m0609_arm import grasp_quat_to_doosan_zyz
from cobot2_control.planners import apply_keep_level_pose, compute_pick_plan
from cobot2_control.task_types import (
    DestinationSpec,
    GraspTarget,
    TaskCommand,
    TaskStatus,
    load_zone_config,
    resolve_constraints,
)
from cobot2_perception.grasp_6dof_selector import Grasp6DConfig
from cobot2_perception.grasp_refine import refine_grasp_from_points_base
from cobot2_perception.grasp_types import GraspEstimate


def _horizontal_x_quat() -> tuple[float, float, float, float]:
    """접근축 `+Z_tool = [+1, 0, 0]`, 닫힘축 `+Y_tool = [0, 1, 0]` (수평 측면 파지/벽면 버튼)."""
    R = np.column_stack(
        [
            np.array([0.0, 0.0, -1.0]),  # x_orth = y x z
            np.array([0.0, 1.0, 0.0]),   # y_close
            np.array([1.0, 0.0, 0.0]),   # z_appr (+X)
        ]
    )
    q = Rotation.from_matrix(R).as_quat()
    return tuple(float(v) for v in q)


def _make_cylinder(cx: float, cy: float, z_bot: float, z_top: float, r: float) -> np.ndarray:
    zs = np.linspace(z_bot, z_top, 28)
    th = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    pts = [np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th), np.full(th.size, z)]) for z in zs]
    return np.vstack(pts)


def _make_box_pts(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, step: float = 0.012) -> np.ndarray:
    xs = np.arange(x0, x1 + 1e-6, step)
    ys = np.arange(y0, y1 + 1e-6, step)
    zs = np.arange(z0, z1 + 1e-6, step)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def test_compute_pick_plan_elevated_grasp_z_is_absolute():
    """박스 위(`support_z=82 mm`)에서 `grasp_z_mm=103 mm` 전달 시 이중 합산(155.5 mm)이 발생하지 않아야 한다."""
    cfg = load_zone_config(Path("src/cobot2_control/config/zones_real.yaml"))
    c = resolve_constraints(zone_config=cfg)
    cur_pose = [350.0, 0.0, 320.0, 0.0, 180.0, 0.0]

    target = GraspTarget(
        name="banana",
        base_mm=[476.0, 425.0, 117.0],
        height_mm=35.0,        # support_z_mm = 117 - 35 = 82.0 mm
        width_mm=22.0,
        grasp_z_mm=103.0,      # base_link 절대 Z
        side_mm=0.0,
    )
    plan = compute_pick_plan(target, cur_pose, cfg, c)
    assert math.isclose(plan["grip"][2], 103.0, abs_tol=1e-3), plan["grip"]
    assert math.isclose(plan["tip_above_table_mm"], 21.0, abs_tol=1e-3)

    # 지지면 + floor_gap_mm(8 mm) 미만으로 들어온 낮은 grasp_z_mm는 안전 클램프
    low_target = GraspTarget(
        name="banana",
        base_mm=[476.0, 425.0, 117.0],
        height_mm=35.0,
        width_mm=22.0,
        grasp_z_mm=50.0,
    )
    low_plan = compute_pick_plan(low_target, cur_pose, cfg, c)
    assert math.isclose(low_plan["grip"][2], 82.0 + cfg.floor_gap_mm, abs_tol=1e-3)


def test_apply_keep_level_preserves_side_grasp_orientation():
    """수직 파지(`ry=180°`)는 기존 동작 유지, 측면 6-DoF 파지는 `ry=180°`로 꺾이지 않고 월드 Z만 회전."""
    # 1) 수직 파지
    cur_v = [400.0, 0.0, 200.0, 10.0, 180.0, 20.0]
    out_v = apply_keep_level_pose([480.0, 0.0, 340.0, 0.0, 135.0, 0.0], cur_v, delivery_yaw_offset_deg=15.0)
    assert math.isclose(out_v[4], 180.0, abs_tol=1e-4)
    assert math.isclose(out_v[5], 35.0, abs_tol=1e-4)

    # 2) 측면 6-DoF 파지 (컵 측면 파지: 접근축 +X 수평)
    q_side = _horizontal_x_quat()
    zyz_side = grasp_quat_to_doosan_zyz(q_side, [0.0, 90.0, 0.0], symmetric_jaw=False)
    cur_s = [450.0, 0.0, 200.0] + zyz_side
    out_s = apply_keep_level_pose([480.0, 0.0, 340.0, 0.0, 180.0, 0.0], cur_s, delivery_yaw_offset_deg=45.0)
    R_out = Rotation.from_euler("ZYZ", out_s[3:6], degrees=True).as_matrix()
    # 접근축은 여전히 수평(z 성분 ≈ 0), XY 방향은 +45° 회전
    assert abs(float(R_out[2, 2])) < 1e-4, R_out[:, 2]
    assert math.isclose(float(R_out[0, 2]), math.cos(math.radians(45.0)), abs_tol=1e-3)
    assert math.isclose(float(R_out[1, 2]), math.sin(math.radians(45.0)), abs_tol=1e-3)


def test_refine_6dof_keeps_selector_and_rejects_full_collision():
    """기울어진 6-DoF 재관측은 `local_antipodal_6dof`를 유지하고 전체 충돌 시 `TARGET_LOST`로 안전 실패."""
    cyl = _make_cylinder(0.50, 0.00, 0.005, 0.105, 0.024)
    q_side = _horizontal_x_quat()
    initial = GraspEstimate(
        grasp_ok=True,
        name="cup",
        source="rgbd_click_3d_cc_6dof",
        position_m=(0.50, 0.0, 0.105),
        quat_xyzw=q_side,
        width_m=0.048,
        height_m=0.100,
        grasp_z_override_m=0.055,
    )
    out_ok = refine_grasp_from_points_base(
        cyl,
        initial,
        floor_z_m=0.0,
        camera_pos_base=(0.15, 0.0, 0.06),
        config_6d=Grasp6DConfig(sampling_mode="camera_cone"),
    )
    assert out_ok.success is True, out_ok.message
    assert out_ok.refined is not None
    assert abs(float(out_ok.refined.approach_axis[2])) < 0.5  # 측면 접근 유지

    # 상단+전면/측면 모두 막힌 선반 -> 안전하게 TARGET_LOST
    shelf = _make_box_pts(0.32, 0.62, -0.14, 0.14, 0.125, 0.155)
    out_blocked = refine_grasp_from_points_base(
        np.vstack([cyl, shelf]),
        initial,
        floor_z_m=0.0,
        roi_radius_m=0.040,  # 선반은 neighbor로 분리
        camera_pos_base=(0.50, 0.0, 0.35),
        config_6d=Grasp6DConfig(sampling_mode="world_z_cone"),
    )
    assert out_blocked.success is False
    assert out_blocked.error_code == "TARGET_LOST"


def test_wall_button_press_6dof_and_multi_cycle_executor():
    """6-DoF 벽면 버튼 `PRESS`는 접근축(-X 후퇴/+X 진입)과 `ForceExceed(norm)`를 사용하고 다회차 무오염 유지."""
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=48.0)
    phase_state = {"mode": "", "ticks": 0}

    def _on_event(ev):
        if ev.event == "await_handover_release":
            phase_state["mode"] = "handover"
            phase_state["ticks"] = 0
        elif ev.event == "press_down":
            phase_state["mode"] = "press"
            phase_state["ticks"] = 0
        elif ev.event in ("press_retreat", "release_object"):
            phase_state["mode"] = ""
            arm.force = np.zeros(3, dtype=np.float64)

    def _on_tick():
        if phase_state["mode"] == "handover":
            phase_state["ticks"] += 1
            if phase_state["ticks"] == 2:
                arm.force = np.array([0.0, 6.0, 0.0], dtype=np.float64)
        elif phase_state["mode"] == "press":
            phase_state["ticks"] += 1
            if phase_state["ticks"] == 2:
                arm.force = np.array([-10.0, 0.0, 0.0], dtype=np.float64)

    arm.on_tick = _on_tick
    ex = TaskExecutor(arm, grip, zone_config=cfg, event_callback=_on_event)

    q_wall = _horizontal_x_quat()
    # 1) Cycle 1: 측면 6-DoF 컵 HANDOVER (keep_level=True 적용: 접근축 수평 유지 검증)
    r1 = ex.run(
        TaskCommand(
            task_id="c1-side-handover",
            action="HANDOVER",
            target=GraspTarget(
                name="cup",
                base_mm=[450.0, 0.0, 195.0],
                height_mm=96.0,
                width_mm=48.0,
                grasp_z_mm=150.0,
                quat_xyzw=list(q_wall),
            ),
            destination=DestinationSpec(zone="user_handover"),
        )
    )
    assert r1.status == TaskStatus.SUCCEEDED, r1
    assert ex._holding_object is False
    ht_step = next(s for s in r1.step_history if s.label == "handover_transport")
    R_ht = Rotation.from_euler("ZYZ", ht_step.command_summary["resolved_goal_pose"][3:6], degrees=True).as_matrix()
    assert abs(float(R_ht[2, 2])) < 1e-3, R_ht[:, 2]

    # 2) Cycle 2: 벽면 버튼 6-DoF PRESS (+X 방향 누르기, -X 반력으로 norm 종료)
    arm.force = np.zeros(3, dtype=np.float64)
    r2 = ex.run(
        TaskCommand(
            task_id="c2-wall-press",
            action="PRESS",
            target=GraspTarget(
                name="wall_button",
                base_mm=[500.0, 0.0, 350.0],
                height_mm=20.0,
                width_mm=30.0,
                quat_xyzw=list(q_wall),
            ),
        )
    )
    assert r2.status == TaskStatus.SUCCEEDED, r2
    assert "ForceExceed(norm=" in r2.message, r2.message
    above_step = next(s for s in r2.step_history if s.label == "press_above")
    assert above_step.command_summary["resolved_goal_pose"][0] < 400.0  # -X 방향 사전 후퇴 확인
    assert math.isclose(above_step.command_summary["resolved_goal_pose"][2], 350.0, abs_tol=1e-2)

    # 3) Cycle 3: 기본 4-DoF PLACE_AT 무오염 확인
    arm.force = np.zeros(3, dtype=np.float64)
    r3 = ex.run(
        TaskCommand(
            task_id="c3-place",
            action="PLACE_AT",
            target=GraspTarget(name="block", base_mm=[420.0, 80.0, 155.0], height_mm=56.0, width_mm=30.0),
            destination=DestinationSpec(zone="place_default"),
        )
    )
    assert r3.status == TaskStatus.SUCCEEDED, r3
    assert ex._holding_object is False

    # 오프라인 검증 요약 기록(runs/phase2b_verify/summary.json)
    out_dir = Path("runs/phase2b_verify")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "cycle1_handover_status": r1.status.value,
        "cycle1_handover_transport_r22": round(float(R_ht[2, 2]), 6),
        "cycle2_wall_press_status": r2.status.value,
        "cycle2_wall_press_message": r2.message,
        "cycle2_press_above_pose": above_step.command_summary["resolved_goal_pose"],
        "cycle3_place_status": r3.status.value,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def test_grasp_estimator_node_6dof_dynamic_params():
    """ROS 2 `GraspEstimatorNode`의 6-DoF Dynamic Parameter 검증 및 `_build_cfg_6d()` 확인."""
    import rclpy
    from rclpy.parameter import Parameter

    from cobot2_perception.grasp_estimator_node import GraspEstimatorNode

    own_init = not rclpy.ok()
    if own_init:
        rclpy.init()
    node = GraspEstimatorNode()
    try:
        assert node._build_cfg_6d() is None  # 기본 local_antipodal

        res = node.set_parameters(
            [
                Parameter("grasp_algorithm", Parameter.Type.STRING, "local_antipodal_6dof_hybrid"),
                Parameter("grasp_6dof_max_approach_z", Parameter.Type.DOUBLE, 0.5),
            ]
        )
        assert all(r.successful for r in res)
        cfg6 = node._build_cfg_6d()
        assert cfg6 is not None
        assert cfg6.sampling_mode == "hybrid"
        assert math.isclose(cfg6.max_world_approach_z, 0.5, abs_tol=1e-6)

        bad = node.set_parameters([Parameter("grasp_algorithm", Parameter.Type.STRING, "bogus_alg")])
        assert not bad[0].successful
        bad_mode = node.set_parameters([Parameter("grasp_6dof_sampling_mode", Parameter.Type.STRING, "invalid")])
        assert not bad_mode[0].successful
    finally:
        node.destroy_node()
        if own_init and rclpy.ok():
            rclpy.shutdown()


def test_6dof_pick_pull_out_and_movej_pre_align():
    """비수직 6-DoF PICK: 반직선 경계 clamp, MoveJ 사전 정렬, `-approach_axis` pull-out 후 수직 lift 검증."""
    from cobot2_control.task_types import Constraints

    zc = load_zone_config()
    c = Constraints(approach_clearance_mm=90.0, lift_mm=80.0, travel_speed_mm_s=40.0, descend_speed_mm_s=15.0)
    cur = [350.0, 0.0, 340.0, 0.0, 160.0, 0.0]

    # 1) 비수직 6-DoF (tilt≈65°): pull_out이 정확히 -approach_axis 방향이고 lift는 pull_out XY에서 수직 상승
    appr = np.array([0.266, -0.863, -0.430], dtype=np.float64)
    appr /= np.linalg.norm(appr)
    y_close = np.cross(np.array([0.0, 0.0, 1.0]), appr)
    y_close /= np.linalg.norm(y_close)
    x_orth = np.cross(y_close, appr)
    q_side = Rotation.from_matrix(np.column_stack([x_orth, y_close, appr])).as_quat().tolist()

    tgt_6d = GraspTarget(
        grasp_ok=True,
        name="shelf_cylinder",
        base_mm=[427.3, -229.1, 193.4],
        quat_xyzw=q_side,
        width_mm=45.7,
        height_mm=94.4,
        grasp_z_mm=141.2,
        approach_distance_mm=120.0,
    )
    plan_6d = compute_pick_plan(tgt_6d, cur, zc, c)
    assert plan_6d["is_topdown"] is False
    assert plan_6d["pull_out"] is not None
    po_vec = np.asarray(plan_6d["pull_out"][:3], dtype=np.float64) - np.asarray(plan_6d["grip"][:3], dtype=np.float64)
    po_unit = po_vec / np.linalg.norm(po_vec)
    assert math.isclose(float(np.dot(po_unit, -appr)), 1.0, abs_tol=1e-4)
    assert np.allclose(plan_6d["lift"][:2], plan_6d["pull_out"][:2], atol=1e-3)
    assert plan_6d["lift"][2] > plan_6d["pull_out"][2]

    # 2) 작업 영역 경계 근처 비수직 접근에서도 방향 왜곡 없이 반직선 상에서 clamp
    tgt_edge = GraspTarget(
        grasp_ok=True,
        name="edge_cyl",
        base_mm=[float(zc.bounds.area_x_mm[0] + 20.0), -200.0, 190.0],
        quat_xyzw=Rotation.from_matrix(
            np.column_stack([
                np.cross(np.array([0.0, 1.0, 0.0]), np.array([-0.8, 0.0, -0.6])),
                np.array([0.0, 1.0, 0.0]),
                np.array([-0.8, 0.0, -0.6]),
            ])
        ).as_quat().tolist(),
        width_mm=40.0,
        height_mm=90.0,
        grasp_z_mm=140.0,
        approach_distance_mm=120.0,
    )
    plan_edge = compute_pick_plan(tgt_edge, cur, zc, c)
    edge_po = np.asarray(plan_edge["pull_out"][:3]) - np.asarray(plan_edge["grip"][:3])
    if np.linalg.norm(edge_po) > 1e-3:
        assert math.isclose(float(np.dot(edge_po / np.linalg.norm(edge_po), np.array([0.8, 0.0, 0.6]))), 1.0, abs_tol=1e-4)

    # 3) 수직 상방(4-DoF) 하위 호환: pull_out=None, lift XY == grip XY
    tgt_4d = GraspTarget(grasp_ok=True, name="apple", base_mm=[420.0, 80.0, 175.0], height_mm=75.0, width_mm=70.0)
    plan_4d = compute_pick_plan(tgt_4d, cur, zc, c)
    assert plan_4d["is_topdown"] is True
    assert plan_4d["pull_out"] is None
    assert np.allclose(plan_4d["lift"][:2], plan_4d["grip"][:2], atol=1e-6)

    # 4) Executor 시퀀스 검증: non-topdown -> pick_pre_align(MoveJ) -> pick_descend -> pick_grasp -> pick_pull_out -> pick_lift
    arm = _FakeArmBackend()
    arm.pose = list(cur)
    arm.solve_ik_deg = lambda pose, ref_joints_deg=None, sol_space_candidates=(): ([10.0, -5.0, 85.0, 0.0, 90.0, 0.0], "ok")
    arm.forward_kinematics_mm = lambda j: list(plan_6d["above"])
    grip = _FakeGripperBackend()
    ex = TaskExecutor(arm, grip, zone_config=zc)
    res_6d = ex.run(
        TaskCommand(
            task_id="pick6d-seq",
            action="PLACE_AT",
            target=tgt_6d,
            destination=DestinationSpec(zone="place_default"),
        )
    )
    assert res_6d.status == TaskStatus.SUCCEEDED, res_6d
    labels = [s.label for s in res_6d.step_history]
    for expected in ("pick_pre_align", "pick_descend", "pick_grasp", "pick_pull_out", "pick_lift"):
        assert expected in labels, labels
    assert labels.index("pick_pre_align") < labels.index("pick_descend") < labels.index("pick_pull_out") < labels.index("pick_lift")

    # Cycle 2: 4-DoF top-down 무오염 확인
    res_4d = ex.run(
        TaskCommand(
            task_id="pick4d-seq",
            action="PLACE_AT",
            target=tgt_4d,
            destination=DestinationSpec(zone="place_default"),
        )
    )
    assert res_4d.status == TaskStatus.SUCCEEDED, res_4d
    labels_4d = [s.label for s in res_4d.step_history]
    assert "pick_pull_out" not in labels_4d
    assert "pick_pre_align" not in labels_4d
    assert "pick_over" in labels_4d and "pick_above" in labels_4d


def test_robot_guards_yaml_loading_and_ik_tcp_consistency():
    """zones*.yaml robot_guards 로딩, TaskExecutor 주입, verify_ik_tcp_consistency 단일 헬퍼 검증."""
    from cobot2_control.m0609_arm import verify_ik_tcp_consistency

    for yaml_path in ("src/cobot2_control/config/zones.yaml", "src/cobot2_control/config/zones_real.yaml"):
        zc = load_zone_config(yaml_path)
        rg = zc.robot_guards
        assert rg.ik_j3_limit_deg == 138.0
        assert rg.ik_other_joint_limit_deg == 358.0
        assert len(rg.ik_joint_weights) == 6
        assert rg.ikin_tcp_consistency_tol_mm == 35.0
        assert rg.min_grip_width_mm == 4.0
        assert rg.press_clearance_fallbacks_mm == (65.0, 50.0)

    # verify_ik_tcp_consistency: 일치 / 불일치 / FK 미지원 폴백
    arm_ok = _FakeArmBackend()
    arm_ok.forward_kinematics_mm = lambda _j: [400.0, 100.0, 200.0, 0.0, 180.0, 0.0]
    ok, err = verify_ik_tcp_consistency(arm_ok, [0.0] * 6, [405.0, 100.0, 200.0, 0.0, 180.0, 0.0], tol_mm=35.0)
    assert ok is True and math.isclose(err, 5.0, abs_tol=1e-6)

    arm_bad = _FakeArmBackend()
    arm_bad.forward_kinematics_mm = lambda _j: [400.0, 100.0, 422.0, 0.0, 180.0, 0.0]
    ok_bad, err_bad = verify_ik_tcp_consistency(arm_bad, [0.0] * 6, [400.0, 100.0, 200.0, 0.0, 180.0, 0.0], tol_mm=35.0)
    assert ok_bad is False and math.isclose(err_bad, 222.0, abs_tol=1e-6)

    ok_none, err_none = verify_ik_tcp_consistency(_FakeArmBackend(), [0.0] * 6, [400.0, 100.0, 200.0, 0.0, 180.0, 0.0])
    assert ok_none is True and err_none is None

    # TaskExecutor 생성 시 arm.configure_ik_guards로 설정이 전달되는지 검증
    received = {}
    arm_cfg = _FakeArmBackend()
    arm_cfg.configure_ik_guards = lambda **kw: received.update(kw)
    TaskExecutor(arm_cfg, _FakeGripperBackend(), zone_config=load_zone_config("src/cobot2_control/config/zones.yaml"))
    assert received["j3_limit_deg"] == 138.0
    assert received["other_joint_limit_deg"] == 358.0
    assert received["fk_consistency_tol_mm"] == 35.0
    assert len(received["joint_weights"]) == 6


def test_m0609_arm_forward_kinematics_and_solve_ik_fk_filter():
    """M0609Arm.forward_kinematics_mm(motion/fkin) 및 solve_ik_deg 내 FK 불일치 sol_space 배제 검증."""
    import types
    from cobot2_control.m0609_arm import M0609Arm

    class _FakeClient:
        def wait_for_service(self, timeout_sec=0.5):
            return True

    arm = object.__new__(M0609Arm)
    arm._clients = {"ikin": _FakeClient(), "fkin": _FakeClient()}
    arm._ik_j3_limit_deg = 138.0
    arm._ik_other_joint_limit_deg = 358.0
    arm._ik_joint_weights = (1.0, 1.0, 1.0, 2.5, 1.5, 2.5)
    arm._ik_fk_tol_mm = 35.0
    arm._fkin_warned = False

    # 201416 실측 사례 모사:
    # - sol_space=0: J3=0.0° 오답 해 (FK가 163.6mm 이탈) -> 배제되어야 함
    # - sol_space=2: 정상 해 (FK가 목표와 일치) -> 채택되어야 함
    bad_j = [8.6, 64.2, 0.0, 51.3, 143.8, -5.0]
    good_j = [-10.0, 20.0, 82.0, 45.0, 95.0, -5.0]
    target_pose = [622.6, 260.4, 311.0, 149.4, 133.1, 100.7]

    def _fake_call(key, timeout=1.0, **kw):
        if key == "ikin":
            ss = kw["sol_space"]
            if ss == 0:
                return types.SimpleNamespace(success=True, conv_posj=bad_j)
            if ss == 2:
                return types.SimpleNamespace(success=True, conv_posj=good_j)
            return types.SimpleNamespace(success=False, conv_posj=[0.0] * 6)
        if key == "fkin":
            pos = list(kw["pos"])
            if abs(pos[2] - 0.0) < 1e-3:
                return types.SimpleNamespace(success=True, conv_posx=[477.1, 238.2, 238.9, 149.4, 133.1, 100.7])
            return types.SimpleNamespace(success=True, conv_posx=[622.5, 260.2, 311.1, 149.4, 133.1, 100.7])
        raise AssertionError(f"unexpected service key: {key}")

    arm._call_service = _fake_call

    # 1) forward_kinematics_mm 직접 검증
    fk_bad = arm.forward_kinematics_mm(bad_j)
    assert fk_bad is not None and math.dist(fk_bad[:3], target_pose[:3]) > 160.0

    # 2) solve_ik_deg: ss=0(163.6mm 오차)을 건너뛰고 정상 ss=2 선택
    sol, msg = arm.solve_ik_deg(target_pose, sol_space_candidates=(0, 2), ref_joints_deg=[0.0] * 6)
    assert sol == good_j and msg == "reachable(sol_space=2)", (sol, msg)

    # 3) 모든 후보가 FK 불일치면 fk_mismatch 사유와 함께 None 반환
    sol_fail, msg_fail = arm.solve_ik_deg(target_pose, sol_space_candidates=(0,), ref_joints_deg=[0.0] * 6)
    assert sol_fail is None and "fk_mismatch=" in msg_fail and "ss0:err=" in msg_fail, (sol_fail, msg_fail)


def test_6dof_place_pose_contract_and_retreat_pull_out():
    """비수직 6-DoF PLACE_AT / PLACE_ON_OBJECT: 자세 보존(T_obj_tcp), `-approach_axis` pull-out, Cycle 리셋 검증."""
    from cobot2_control.planners import compute_place_on_object_pose, compute_place_plan
    from cobot2_control.task_types import Constraints

    zc = load_zone_config()
    c = Constraints(approach_clearance_mm=90.0, delivery_yaw_offset_deg=15.0)
    appr = np.array([0.1078, -0.9646, -0.2405], dtype=np.float64)
    appr /= np.linalg.norm(appr)
    y_close = np.cross(np.array([0.0, 0.0, 1.0]), appr)
    y_close /= np.linalg.norm(y_close)
    x_orth = np.cross(y_close, appr)
    q_side = Rotation.from_matrix(np.column_stack([x_orth, y_close, appr])).as_quat().tolist()
    zyz_side = grasp_quat_to_doosan_zyz(q_side, [0.0, 160.0, 0.0], symmetric_jaw=True)
    cur_side = [416.9, -117.7, 250.0] + zyz_side

    # 1) compute_place_plan: 정적 zone [0, 180, 0]을 받아도 측면 기울기(~76.1°) 보존 + -approach_axis pull_out
    dest_zone = [420.0, 200.0, 160.0, 0.0, 180.0, 0.0]
    p_plan = compute_place_plan(
        dest_zone,
        cur_side,
        zc,
        c,
        tip_above_table_mm=42.5,
        pick_is_topdown=False,
        pick_ori_zyz=zyz_side,
    )
    assert p_plan["is_topdown"] is False
    R_pl = Rotation.from_euler("ZYZ", p_plan["place"][3:6], degrees=True).as_matrix()
    tilt_pl = float(math.degrees(math.acos(float(np.clip(-R_pl[2, 2], -1.0, 1.0)))))
    assert math.isclose(tilt_pl, 76.1, abs_tol=0.5)
    assert p_plan["pull_out"] is not None
    po_vec = np.asarray(p_plan["pull_out"][:3]) - np.asarray(p_plan["place"][:3])
    assert math.isclose(float(np.dot(po_vec / np.linalg.norm(po_vec), -R_pl[:, 2])), 1.0, abs_tol=1e-4)
    assert np.allclose(p_plan["retreat"][:2], p_plan["pull_out"][:2], atol=1e-3)

    # 2) compute_place_on_object_pose: 하드코딩 pitch=180° 대신 측면 기울기 보존
    held = GraspTarget(grasp_ok=True, name="shelf_cylinder", base_mm=[429.8, -233.5, 196.8], width_mm=45.4, height_mm=97.8, grasp_z_mm=141.5, quat_xyzw=q_side)
    sec = GraspTarget(grasp_ok=True, name="box", base_mm=[420.0, 120.0, 181.0], height_mm=82.0, width_mm=120.0)
    pose_on = compute_place_on_object_pose(held, sec, cur_side, zc, c, tip_above_table_mm=42.5)
    R_on = Rotation.from_euler("ZYZ", pose_on[3:6], degrees=True).as_matrix()
    assert math.isclose(float(math.degrees(math.acos(float(np.clip(-R_on[2, 2], -1.0, 1.0))))), 76.1, abs_tol=0.5)

    # 3) Multi-cycle Executor: Cycle 1 (6-DoF PLACE_AT) -> Cycle 2 (4-DoF 무오염) -> Cycle 3 (6-DoF PLACE_ON_OBJECT)
    arm = _FakeArmBackend()
    arm.pose = [350.0, 0.0, 340.0, 0.0, 160.0, 0.0]
    grip = _FakeGripperBackend()
    ex = TaskExecutor(arm, grip, zone_config=zc)

    r1 = ex.run(TaskCommand(task_id="c1-6d-place", action="PLACE_AT", target=held, destination=DestinationSpec(zone="place_default")))
    assert r1.status == TaskStatus.SUCCEEDED, r1
    l1 = [s.label for s in r1.step_history]
    assert "place_at_pull_out" in l1
    assert l1.index("place_at_open") < l1.index("place_at_pull_out") < l1.index("place_at_retreat")
    desc1 = next(s for s in r1.step_history if s.label == "place_at_descend")
    R_d1 = Rotation.from_euler("ZYZ", desc1.command_summary["resolved_goal_pose"][3:6], degrees=True).as_matrix()
    assert abs(float(R_d1[2, 2])) < 0.35

    r2 = ex.run(
        TaskCommand(
            task_id="c2-4d-place",
            action="PLACE_AT",
            target=GraspTarget(grasp_ok=True, name="apple", base_mm=[420.0, 80.0, 175.0], height_mm=75.0, width_mm=70.0),
            destination=DestinationSpec(zone="place_default"),
        )
    )
    assert r2.status == TaskStatus.SUCCEEDED, r2
    l2 = [s.label for s in r2.step_history]
    assert "pick_pull_out" not in l2 and "place_at_pull_out" not in l2

    r3 = ex.run(TaskCommand(task_id="c3-6d-place-on", action="PLACE_ON_OBJECT", target=held, secondary_target=sec))
    assert r3.status == TaskStatus.SUCCEEDED, r3
    l3 = [s.label for s in r3.step_history]
    assert "place_on_pull_out" in l3


def test_motion_failure_diagnostics_logging():
    """작업 영역 이탈, IK 관절한계/해없음, SHORT_STOP 실패 시 원인 진단 정보가 메시지에 포함되어야 한다."""
    from types import SimpleNamespace

    from cobot2_control.m0609_arm import ArmError, M0609Arm
    from cobot2_control.primitives import ArmStep, ReachPose, TargetPose
    from cobot2_control.task_types import TaskExecutionError, WorkspaceBounds

    # 1) WorkspaceBounds 위반 축/범위 표기
    wb = WorkspaceBounds(area_x_mm=(200.0, 650.0), area_y_mm=(-350.0, 350.0), min_z_mm=95.0, max_z_mm=700.0)
    assert wb.describe_violation(400.0, 0.0, 300.0) == ""
    viol = wb.describe_violation(150.0, 410.0, 50.0)
    assert "X=150.0" in viol and "Y=410.0" in viol and "Z=50.0" in viol, viol

    # 2) M0609Arm.solve_ik_deg: DRCF 실패 / J3 한계 / 타 관절 한계 상세 분리
    arm_inst = M0609Arm.__new__(M0609Arm)
    arm_inst._clients = {"ikin": SimpleNamespace(wait_for_service=lambda timeout_sec=0.5: True)}
    arm_inst._ik_j3_limit_deg = 138.0
    arm_inst._ik_other_joint_limit_deg = 358.0
    arm_inst._ik_joint_weights = (1.0, 1.0, 1.2, 2.0, 1.5, 2.0)

    def _fake_call(name, timeout=1.0, pos=None, sol_space=0, ref=0):
        assert name == "ikin"
        if sol_space == 0:
            return SimpleNamespace(success=True, conv_posj=[0.0, 0.0, 150.2, 0.0, 45.0, 0.0])
        if sol_space == 1:
            return SimpleNamespace(success=True, conv_posj=[0.0, 0.0, 90.0, 0.0, 45.0, 361.5])
        return SimpleNamespace(success=False, conv_posj=[0.0] * 6)

    arm_inst._call_service = _fake_call
    j_sol, reason = arm_inst.solve_ik_deg([600.0, 300.0, 200.0, 0.0, 180.0, 0.0], sol_space_candidates=(0, 1, 2, 3))
    assert j_sol is None
    assert "r_xy=671mm" in reason, reason
    assert "drcf_ikin_false=[2, 3]" in reason, reason
    assert "ss0:J3=150.2°(>138°)" in reason, reason
    assert "ss1:J6=361.5°(>358°)" in reason, reason

    # 3) TaskExecutor OUT_OF_WORKSPACE + SHORT_STOP 상세 진단
    zc = load_zone_config(Path("src/cobot2_control/config/zones.yaml"))
    c = resolve_constraints(zone_config=zc)
    fake_arm = _FakeArmBackend()
    fake_arm.pose = [350.0, 0.0, 300.0, 0.0, 180.0, 0.0]
    ex = TaskExecutor(fake_arm, _FakeGripperBackend(), zone_config=zc)

    with pytest.raises(TaskExecutionError) as exc_ws:
        ex.execute_arm_step(
            ArmStep(
                generator=TargetPose([-950.0, 0.0, 300.0, 0.0, 180.0, 0.0]),
                termination=ReachPose(),
                constraints=c,
                label="test_oob",
            )
        )
    assert exc_ws.value.error_code == "OUT_OF_WORKSPACE"
    assert "X=-950.0 not in" in str(exc_ws.value), str(exc_ws.value)

    # SHORT_STOP: 명령 후 이동하지 않게 고정하고 solve_ik_deg 실패 사유가 메시지에 실리는지 검증
    fake_arm.send_move_line = lambda *a, **kw: None
    fake_arm.is_motion_busy = lambda: False
    fake_arm.solve_ik_deg = lambda *a, **kw: (None, reason)
    with pytest.raises(ArmError) as exc_ss:
        ex.execute_arm_step(
            ArmStep(
                generator=TargetPose([550.0, 200.0, 250.0, 0.0, 180.0, 0.0]),
                termination=ReachPose(),
                constraints=c,
                label="test_short_stop",
            )
        )
    msg_ss = str(exc_ss.value)
    assert "state=1/STANDBY" in msg_ss and "bounds=ok" in msg_ss and "j3_limit=" in msg_ss, msg_ss


def test_arm_step_end_log_observability():
    """정상 종료(`REACHED`, `AlreadyAtGoal`, `TargetJoints`) 시 `[ARM_STEP_END]` 좌표 로그를 남기며 예외를 전파하지 않는다."""
    from cobot2_control.primitives import ArmStep, ReachPose, TargetJoints, TargetPose

    zc = load_zone_config(Path("src/cobot2_control/config/zones.yaml"))
    c = resolve_constraints(zone_config=zc)
    logs: list[str] = []

    fake_arm = _FakeArmBackend()
    fake_arm.pose = [362.4, -56.2, 242.1, 0.0, 180.0, 0.0]
    ex = TaskExecutor(
        fake_arm,
        _FakeGripperBackend(),
        zone_config=zc,
        log_callback=logs.append,
    )

    # 1) TargetPose 정상 도달
    goal_pose = [336.4, 20.3, 153.4, 0.0, 180.0, 0.0]
    out_pose = ex.execute_arm_step(
        ArmStep(generator=TargetPose(goal_pose), termination=ReachPose(), constraints=c, label="pick_descend")
    )
    assert "REACHED" in out_pose.stop_flag_names
    assert len(logs) == 1
    assert "[ARM_STEP_END] label=pick_descend" in logs[0]
    assert "start=[362.4, -56.2, 242.1," in logs[0]
    assert "goal=[336.4, 20.3, 153.4," in logs[0]
    assert "cur=[336.4, 20.3, 153.4," in logs[0]
    assert "err_mm=0.0 err_deg=0.0" in logs[0]

    # 2) AlreadyAtGoal 조기 반환
    out_same = ex.execute_arm_step(
        ArmStep(generator=TargetPose(goal_pose), termination=ReachPose(), constraints=c, label="pick_noop")
    )
    assert out_same.duration_s == 0.0
    assert len(logs) == 2
    assert "label=pick_noop" in logs[1] and "AlreadyAtGoal" in logs[1]

    # 3) TargetJoints 정상 도달 (관절각 + cur_pose 동시 기록)
    goal_j = [10.0, -10.0, 80.0, 0.0, 100.0, 0.0]
    out_j = ex.execute_arm_step(
        ArmStep(generator=TargetJoints(goal_j), termination=ReachPose(), constraints=c, label="pick_pre_align")
    )
    assert "REACHED" in out_j.stop_flag_names
    assert len(logs) == 3
    assert "label=pick_pre_align" in logs[2]
    assert "goal_j=[10.0, -10.0, 80.0, 0.0, 100.0, 0.0]" in logs[2]
    assert "err_deg=0.0" in logs[2]
    assert "cur_pose=[" in logs[2]

    # 4) log_callback 예외 격리 (동작 제어에 영향 없음)
    def _boom(_msg: str) -> None:
        raise RuntimeError("logger failed")

    ex.log_callback = _boom
    out_safe = ex.execute_arm_step(
        ArmStep(generator=TargetPose(goal_pose), termination=ReachPose(), constraints=c, label="safe_log")
    )
    assert "REACHED" in out_safe.stop_flag_names


def test_solve_ik_deg_logs_all_sol_space_candidates():
    """`solve_ik_deg`가 8개 해공간 각각의 상태·관절각·FK 오차·가중/비중첩 비용(cost/l1)을 `[IK_CANDIDATES]`로 기록한다."""
    import types
    from cobot2_control.m0609_arm import M0609Arm

    logged: list[str] = []
    arm = M0609Arm.__new__(M0609Arm)
    arm.node = types.SimpleNamespace(
        get_logger=lambda: types.SimpleNamespace(info=logged.append, warning=lambda _m: None)
    )
    arm._clients = {
        "ikin": types.SimpleNamespace(wait_for_service=lambda timeout_sec=0.5: True),
        "fkin": types.SimpleNamespace(wait_for_service=lambda timeout_sec=0.5: True),
    }
    arm._ik_j3_limit_deg = 138.0
    arm._ik_other_joint_limit_deg = 358.0
    arm._ik_joint_weights = (1.0, 1.0, 1.0, 2.5, 1.5, 2.5)
    arm._ik_fk_tol_mm = 35.0
    arm._fkin_warned = False

    # ss=0: false, ss=1: j3_limit, ss=2: 작은 L1(어깨 가까움, 손목 큼), ss=4: 큰 L1(어깨 뒤집힘, 손목 작음 -> 가중치 승자)
    cand_map = {
        1: [0.0, -5.0, 145.0, 0.0, 90.0, 0.0],
        2: [10.0, -20.0, 75.0, 40.0, 95.0, 40.0],        # l1 = 10+15+5+40+10+40 = 120, cost = 10+15+5+100+15+100 = 245
        4: [148.4, -88.9, 72.3, 0.0, 105.0, 0.0],       # l1 = 148.4+83.9+7.7+0+0+0 = 240, cost = 240 (가중치로 ss4 승리!)
        5: [20.0, -10.0, 80.0, 0.0, 105.0, 0.0],        # fk mismatch
    }
    target = [362.4, -56.2, 242.1, -71.2, -137.6, -11.0]
    ref_j = [0.0, -5.0, 80.0, 0.0, 105.0, 0.0]

    def _fake_call(key, timeout=1.0, **kw):
        if key == "ikin":
            ss = int(kw["sol_space"])
            if ss not in cand_map:
                return types.SimpleNamespace(success=False, conv_posj=[0.0] * 6)
            return types.SimpleNamespace(success=True, conv_posj=cand_map[ss])
        if key == "fkin":
            pos = list(kw["pos"])
            if abs(pos[0] - 20.0) < 1e-3:
                return types.SimpleNamespace(success=True, conv_posx=[500.0, -56.2, 242.1, 0.0, 180.0, 0.0])
            return types.SimpleNamespace(success=True, conv_posx=[362.0, -56.0, 242.0, 0.0, 180.0, 0.0])
        raise AssertionError(key)

    arm._call_service = _fake_call
    sol, reason = arm.solve_ik_deg(target, sol_space_candidates=tuple(range(8)), ref_joints_deg=ref_j)
    assert sol == cand_map[4] and reason == "reachable(sol_space=4)"
    assert len(logged) == 1
    msg = logged[0]
    assert "[IK_CANDIDATES]" in msg and "picked=ss4(cost=240.0)" in msg
    assert "ss0:false" in msg and "ss1:j3_limit(J3=145.0" in msg
    assert "ss2:ok(cost=245.0, l1=120.0," in msg
    assert "ss4:ok(cost=240.0, l1=240.0," in msg
    assert "ss5:fk_mismatch(" in msg


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
