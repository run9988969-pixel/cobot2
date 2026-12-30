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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
