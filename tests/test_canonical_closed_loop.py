"""Canonical ROS 2 Option A tests: 6-DoF ZYZ mapping, corridor clearance, 2-step closed-loop, Actions & Dynamic Params."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cobot2_control.bag_recorder import default_bag_root
from cobot2_control.m0609_arm import R_LINK6_TO_RG2, grasp_quat_to_doosan_zyz, rotation_matrix_to_doosan_zyz
from cobot2_control.real_hw_assistant import measure_tabletop_depth_plane_mm
from cobot2_control.task_executor_node import compute_jog_target_pose
from cobot2_control.robot_tasks import (
    Constraints,
    DestinationSpec,
    GraspTarget,
    RefineResult,
    TaskCommand,
    TaskExecutor,
    TaskStatus,
    _FakeArmBackend,
    _FakeGripperBackend,
    compute_minimal_open_width_mm,
    compute_pick_plan,
    load_zone_config,
)
from cobot2_perception.grasp_math import (
    GraspEstimate,
    build_6dof_grasp_quat,
    build_topdown_grasp_quat,
    compute_corridor_clearance_m,
    compute_minimal_open_width_m,
    decompose_6dof_grasp_quat,
    depth_image_to_meters,
    estimate_grasp_from_rgbd_click,
    refine_grasp_from_close_rgbd,
)
from cobot2_perception.exp02_depth_edge_viz import _build_exp02_scenarios, _evaluate_exp02_case
from cobot2_perception.urdf_self_filter import (
    RG2_LINK_NAMES,
    UrdfMeshSelfFilter,
    compute_rg2_link_transforms,
    sample_points_on_rg2_links,
)
from cobot2_perception.experiment_viz import (
    _build_scenarios,
    _run_scenario,
    render_mcap_episode_dashboard,
)


def test_6dof_grasp_quat_to_doosan_zyz_aligns_physical_rg2_fingers():
    """Verify absolute 6-DoF grasp rotation -> Doosan ZYZ aligns physical RG2 closing/approach axes
    regardless of starting wrist angle `cur_zyz_deg` (eliminates relative `cur_pose[5] + angle_deg` bug)."""
    for cur_zyz in [(0.0, 180.0, 0.0), (35.0, 175.0, -72.0), (-120.0, 180.0, 48.0)]:
        for yaw_deg in [0.0, 30.0, 45.0, -45.0, 90.0]:
            quat = build_topdown_grasp_quat(yaw_deg)
            zyz = grasp_quat_to_doosan_zyz(quat, cur_zyz_deg=cur_zyz, symmetric_jaw=True)
            R_tcp = Rotation.from_euler("ZYZ", zyz, degrees=True).as_matrix()
            rg2_close = R_tcp @ R_LINK6_TO_RG2[:, 1]
            rg2_appr = R_tcp @ R_LINK6_TO_RG2[:, 2]

            # Approach must point straight down [0, 0, -1]
            assert np.allclose(rg2_appr, [0.0, 0.0, -1.0], atol=1e-4)
            # Closing axis must be parallel (±1) to [cos(yaw), sin(yaw), 0]
            desired = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg)), 0.0])
            assert abs(float(np.dot(rg2_close, desired))) > 0.9999

    # Non-vertical tilted 6-DoF grasp (25 deg tilt toward +X)
    tilt = Rotation.from_euler("y", 25.0, degrees=True).as_matrix()
    R_grasp_tilted = tilt @ Rotation.from_quat(build_topdown_grasp_quat(15.0)).as_matrix()
    q_tilted = Rotation.from_matrix(R_grasp_tilted).as_quat()
    zyz_t = grasp_quat_to_doosan_zyz(q_tilted, cur_zyz_deg=(0.0, 180.0, 0.0), symmetric_jaw=True)
    R_tcp_t = Rotation.from_euler("ZYZ", zyz_t, degrees=True).as_matrix()
    assert np.allclose(R_tcp_t @ R_LINK6_TO_RG2[:, 2], R_grasp_tilted[:, 2], atol=1e-4)
    assert abs(float(np.dot(R_tcp_t @ R_LINK6_TO_RG2[:, 1], R_grasp_tilted[:, 1]))) > 0.9999


def test_corridor_clearance_and_minimal_pre_open_clamping():
    """Neighbor obstacles along ±u_close must clamp W_open and block impossible corridors."""
    # Unconstrained 50 mm object -> 50 + 2*11 = 72 mm (NOT wide-open 95 mm!)
    w_open, blocked = compute_minimal_open_width_m(0.050, 0.0)
    assert not blocked and abs(w_open - 0.072) < 1e-4

    # Neighbor walls at ±41 mm (clearance_width=82 mm) -> cap = 82 - 18 = 64 mm
    w_clamped, blocked = compute_minimal_open_width_m(0.050, 0.082)
    assert not blocked and abs(w_clamped - 0.064) < 1e-4

    # Too tight (clearance=68 mm -> cap=50 mm < 50+8=58 mm) -> blocked!
    _, blocked_tight = compute_minimal_open_width_m(0.050, 0.068)
    assert blocked_tight

    # Synthetic 3D cloud check for compute_corridor_clearance_m
    floor_z = 0.099
    # Object centered at (0.40, 0.0), diameter 44 mm
    ox = np.linspace(-0.022, 0.022, 10)
    oy = np.linspace(-0.022, 0.022, 10)
    oxx, oyy = np.meshgrid(ox, oy)
    pts_obj = np.column_stack([0.40 + oxx.ravel(), oyy.ravel(), np.full(oxx.size, floor_z + 0.08)])
    # Neighbor obstacle along +X (yaw=0 closing axis) at x = 0.40 + 0.042 m
    nx = np.linspace(0.042, 0.055, 6)
    ny = np.linspace(-0.012, 0.012, 6)
    nxx, nyy = np.meshgrid(nx, ny)
    pts_obs = np.column_stack([0.40 + nxx.ravel(), nyy.ravel(), np.full(nxx.size, floor_z + 0.08)])
    all_roi = np.vstack([pts_obj, pts_obs])

    clr, _ = compute_corridor_clearance_m(all_roi, pts_obj, np.array([0.40, 0.0]), 0.044, 0.0, floor_z, z_top_m=floor_z + 0.08)
    assert 0.080 <= clr <= 0.088


def test_2step_close_rgbd_refine_recenters_and_excludes_gripper_fingers():
    """Pre-grasp Look-again must correct a 16 mm XY bias while ignoring RG2 fingers hanging 100 mm above."""
    floor_z = 0.099
    intr = (600.0, 600.0, 320.0, 240.0)
    T_close = np.array(
        [[1.0, 0.0, 0.0, 0.40], [0.0, -1.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.42], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    depth = np.full((480, 640), 0.42 - floor_z, dtype=np.float32)
    yy, xx = np.ogrid[:480, :640]
    # True object cylinder at base (0.400, 0.000), radius ~27 mm (diameter ~54 mm), height 85 mm
    depth[((xx - 320) ** 2 + (yy - 240) ** 2) <= 50 ** 2] = 0.42 - (floor_z + 0.085)
    # Inject simulated RG2 fingertip patches 100 mm ABOVE the object (z = floor_z + 0.185) — must be excluded!
    depth[210:270, 290:305] = 0.42 - (floor_z + 0.185)

    biased_init = GraspEstimate(
        grasp_ok=True,
        name="mug",
        source="rgbd_click_pca2d",
        position_m=(0.416, -0.006, floor_z + 0.085),
        quat_xyzw=build_topdown_grasp_quat(0.0),
        width_m=0.068,
        height_m=0.085,
    )
    out = refine_grasp_from_close_rgbd(
        depth_image_to_meters(depth), intr, T_close, biased_init, floor_z_m=floor_z
    )
    assert out.success and out.refined is not None
    assert abs(out.refined.position_m[0] - 0.400) < 0.006
    assert abs(out.refined.position_m[1] - 0.000) < 0.006
    assert out.center_shift_m >= 0.012
    assert 0.050 <= out.recommended_open_width_m <= 0.075

    # Huge drift (> 65 mm) must fail safely with DRIFT_EXCEEDED
    far_init = GraspEstimate(
        grasp_ok=True,
        name="mug",
        source="rgbd_click_pca2d",
        position_m=(0.485, 0.000, floor_z + 0.085),
        quat_xyzw=build_topdown_grasp_quat(0.0),
        width_m=0.055,
        height_m=0.085,
    )
    out_far = refine_grasp_from_close_rgbd(
        depth_image_to_meters(depth), intr, T_close, far_init, floor_z_m=floor_z, roi_radius_m=0.12, max_drift_m=0.04
    )
    assert not out_far.success and out_far.error_code == "DRIFT_EXCEEDED"


def test_task_executor_narrow_transit_and_2step_pre_grasp_order():
    """Verify strict MTC-style execution order:
    transit_narrow (20 mm) -> pick_up/over/above -> pre_grasp_refine -> pick_recenter -> pre_open (minimal) -> pick_descend -> pick_grasp."""
    cfg = load_zone_config()
    arm = _FakeArmBackend()
    arm.pose = [350.0, 0.0, 420.0, 0.0, 180.0, 0.0]
    grip = _FakeGripperBackend(virtual_object_mm=None)  # In mid-air: no object between fingers yet
    grip.width_mm = 95.0  # Starts wide open!
    events = []
    refine_calls = []

    def on_ev(ev):
        events.append(ev)
        if ev.event == "close_gripper":
            grip.virtual_object_mm = 52.0  # Object now sits between fingers after descend

    def fake_refiner(init_t: GraspTarget, c: Constraints) -> RefineResult:
        refine_calls.append(init_t)
        # During transit & at pre-grasp arrival BEFORE refine, gripper MUST still be narrow (~20 mm)!
        assert grip.get_width_mm() <= 25.0, f"Gripper opened prematurely before refine: {grip.get_width_mm()}"
        refined = GraspTarget(
            grasp_ok=True,
            name=init_t.name,
            base_mm=[430.0, 12.0, 185.0],
            quat_xyzw=list(build_topdown_grasp_quat(20.0)),
            height_mm=86.0,
            width_mm=52.0,
            angle_deg=20.0,
            clearance_width_mm=90.0,
            source="refined(test)",
        )
        return RefineResult(
            success=True,
            refined_target=refined,
            center_shift_mm=12.0,
            yaw_shift_deg=20.0,
            recommended_open_width_mm=70.0,
        )

    ex = TaskExecutor(arm, grip, zone_config=cfg, event_callback=on_ev, grasp_refiner=fake_refiner)
    target = GraspTarget(
        grasp_ok=True,
        name="cup",
        base_mm=[420.0, 0.0, 185.0],
        quat_xyzw=list(build_topdown_grasp_quat(0.0)),
        height_mm=86.0,
        width_mm=55.0,
        angle_deg=0.0,
        source="test",
    )
    cmd = TaskCommand(
        task_id="t_2step_order",
        action="PLACE_AT",
        target=target,
        destination=DestinationSpec(zone="place_default"),
        constraints=Constraints(enable_closed_loop_refine=True),
    )
    res = ex.run(cmd)
    assert res.status == TaskStatus.SUCCEEDED, res.message
    assert len(refine_calls) == 1

    ev_names = [e.event for e in events]
    assert "narrow_gripper_transit" in ev_names
    assert "move_to_pre_grasp" in ev_names
    assert "pre_grasp_refined" in ev_names
    assert "pre_open_gripper" in ev_names
    assert ev_names.index("narrow_gripper_transit") < ev_names.index("move_to_pre_grasp")
    assert ev_names.index("move_to_pre_grasp") < ev_names.index("pre_grasp_refined")
    assert ev_names.index("pre_grasp_refined") < ev_names.index("pre_open_gripper")
    assert ev_names.index("pre_open_gripper") < ev_names.index("descend_to_grasp")

    step_labels = [s.label for s in res.step_history]
    assert "transit_narrow" in step_labels
    assert "pick_recenter" in step_labels
    pre_open_step = next(s for s in res.step_history if s.label == "pre_open")
    assert abs(float(pre_open_step.final_width_mm) - 70.0) < 1.0


def test_default_bag_root_points_to_workspace_bag():
    p = default_bag_root()
    assert p.name == "bag"


def test_urdf_mesh_self_filter_loads_all_7_rg2_links_and_masks_surface():
    """Canonical URDF collision STL ConvexHull self-filter must load all 7 RG2 links,
    keep 4-bar parallel finger pads aligned, mask 100% of RG2 surface points, and preserve 100% of object points."""
    sf = UrdfMeshSelfFilter.from_rg2_urdf(default_padding_m=0.008)
    assert tuple(sf.hulls.keys()) == RG2_LINK_NAMES
    for lname, hull in sf.hulls.items():
        assert hull.num_stl_triangles >= 500, f"Unexpected STL triangle count for {lname}: {hull.num_stl_triangles}"

    # Verify 4-bar parallelogram keeps both inner_finger pads parallel to rg2_base_link across openings
    T0 = np.eye(4, dtype=np.float64)
    for w_m in (0.015, 0.055, 0.100):
        tfs = compute_rg2_link_transforms(T0, width_m=w_m)
        assert np.allclose(tfs["rg2_left_inner_finger"][:3, :3], np.eye(3), atol=1e-6)
        R_z_pi = np.diag([-1.0, -1.0, 1.0])
        assert np.allclose(tfs["rg2_right_inner_finger"][:3, :3], R_z_pi, atol=1e-6)

    # Top-down gripper hovering above object: 100% robot removed, 0% object clipped
    T_rg2 = np.array(
        [[0.0, 1.0, 0.0, 0.40], [1.0, 0.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.52], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tfs = compute_rg2_link_transforms(T_rg2, width_m=0.025)
    rob_pts = sample_points_on_rg2_links(sf, tfs, points_per_link=80, seed=7)
    rng = np.random.default_rng(7)
    obj_pts = np.column_stack(
        [
            rng.uniform(0.37, 0.43, 200),
            rng.uniform(-0.03, 0.03, 200),
            rng.uniform(0.11, 0.22, 200),
        ]
    )
    mask_rob, per_link = sf.filter_points_base(rob_pts, tfs)
    mask_obj, _ = sf.filter_points_base(obj_pts, tfs)
    assert float(mask_rob.mean()) == 1.0
    assert int(mask_obj.sum()) == 0
    assert sum(per_link.values()) == rob_pts.shape[0]


def test_exp01_before_zslice_vs_after_urdf_mesh_scenarios_b_and_c():
    """Quantitative regression gate for Exp 01:
    - Scenario B (tall +75 mm protrusion): Z-slice clips object top; URDF STL mesh preserves >= 98% & recovers true top Z.
    - Scenario C (6-DoF horizontal side-grasp): Z-slice leaks RG2 fingers into target; URDF STL mesh removes 100% fingers."""
    sf = UrdfMeshSelfFilter.from_rg2_urdf(default_padding_m=0.008)
    scenarios = {sc["id"]: sc for sc in _build_scenarios(sf, snapshot_npz=None)}

    # Scenario B: Tall protrusion
    _, m_b_before = _run_scenario(scenarios["B"], sf=None)
    _, m_b_after = _run_scenario(scenarios["B"], sf=sf)
    assert m_b_before["obj_preserved_pct"] < 90.0
    assert m_b_before["top_z_error_mm"] is not None and m_b_before["top_z_error_mm"] < -20.0
    assert m_b_after["success"]
    assert m_b_after["obj_preserved_pct"] >= 98.0
    assert m_b_after["robot_leakage_pct"] == 0.0
    assert m_b_after["top_z_error_mm"] is not None and abs(m_b_after["top_z_error_mm"]) < 18.0
    assert (m_b_after["top_z_error_mm"] - m_b_before["top_z_error_mm"]) > 20.0

    # Scenario C: 6-DoF horizontal side-grasp
    _, m_c_before = _run_scenario(scenarios["C"], sf=None)
    _, m_c_after = _run_scenario(scenarios["C"], sf=sf)
    assert (m_c_before["robot_leakage_pct"] > 5.0) or (not m_c_before["success"])
    assert m_c_after["success"]
    assert m_c_after["robot_removed_pct"] >= 99.0
    assert m_c_after["robot_leakage_pct"] == 0.0
    assert m_c_after["obj_preserved_pct"] >= 98.0
    assert m_c_after["center_error_xy_mm"] is not None and m_c_after["center_error_xy_mm"] < 6.0


def test_tcp_and_base_3axis_matrix_jog_eliminates_zyz_gimbal_lock():
    """At vertical ry=180 deg (ZYZ gimbal singularity), TCP-frame matrix jog must produce clean orthogonal
    rotations around all 3 physical RG2 axes (Rx pitch, Ry tilt, Rz wrist spin) and gripper-aligned translations."""
    cur = [380.0, 20.0, 280.0, 45.0, 180.0, 45.0]  # Exact DRCF gimbal-split pose at ry=180
    R_cur = Rotation.from_euler("ZYZ", cur[3:6], degrees=True).as_matrix()
    R_rg2_cur = R_cur @ R_LINK6_TO_RG2

    # 1) TCP +Z translation (+30 mm) must move straight DOWN (-30 mm in base Z) since gripper points down!
    p_tz = compute_jog_target_pose(cur, [0.0, 0.0, 30.0], [0.0, 0.0, 0.0], frame_id="tcp")
    assert np.allclose(p_tz[:3], [380.0, 20.0, 250.0], atol=1e-4)

    # 2) All 3 TCP rotation axes (Rx, Ry, Rz) must produce distinct 20-deg orthogonal rotations (never collapsed!)
    rot_axes_world = []
    for axis_i in range(3):
        d_deg = [0.0, 0.0, 0.0]
        d_deg[axis_i] = 20.0
        tgt = compute_jog_target_pose(cur, [0.0, 0.0, 0.0], d_deg, frame_id="tcp")
        R_new = Rotation.from_euler("ZYZ", tgt[3:6], degrees=True).as_matrix()
        R_rg2_new = R_new @ R_LINK6_TO_RG2
        R_rel = R_rg2_cur.T @ R_rg2_new
        rv = Rotation.from_matrix(R_rel).as_rotvec()
        assert abs(math.degrees(float(np.linalg.norm(rv))) - 20.0) < 0.05
        rot_axes_world.append(R_rg2_cur @ (rv / np.linalg.norm(rv)))

    # Pairwise dot products between the 3 world rotation axes must be 0 (mutually orthogonal!)
    assert abs(float(np.dot(rot_axes_world[0], rot_axes_world[1]))) < 1e-4
    assert abs(float(np.dot(rot_axes_world[1], rot_axes_world[2]))) < 1e-4
    assert abs(float(np.dot(rot_axes_world[0], rot_axes_world[2]))) < 1e-4


def test_6dof_hemisphere_quat_roundtrip_and_realsense_hd_click_scaling():
    """Verify 6-DoF tilt/azimuth/roll quaternion roundtrip and 1280x720 -> 640x440 HMI canvas UV unscaling."""
    for tilt, az, roll in [(0.0, 0.0, 25.0), (35.0, 0.0, 0.0), (35.0, -60.0, 20.0), (85.0, 90.0, -15.0)]:
        q = build_6dof_grasp_quat(tilt, az, roll)
        t2, az2, r2 = decompose_6dof_grasp_quat(q)
        assert abs(t2 - tilt) < 0.5
        if tilt > 1.0:
            assert abs(((az2 - az + 180.0) % 360.0) - 180.0) < 0.5
        assert abs(r2 - roll) < 0.5

    # Verify RealSense 1280x720 click scaling logic (center of 640x440 canvas -> (640, 360) in 1280x720!)
    from cobot2_hmi.camera_panel import CameraGraspPanel

    dummy = object.__new__(CameraGraspPanel)
    dummy._raw_w, dummy._raw_h = 1280, 720
    ru, rv = dummy._canvas_to_raw_uv(320, 220)
    assert (ru, rv) == (640, 360)


def test_exp02_3d_depth_edge_segmentation_separates_overlapping_switch_panel():
    """Quantitative regression gate for Exp 02:
    - Scenario A (medicine_bottle vs switch_panel): 2D binary CC bleeds into switch_panel (>40% bleed, >30 mm shift);
      3D depth-edge CC isolates medicine_bottle (<3% bleed, <8 mm XY error, width ~44 mm).
    - Scenario B (slanted cup vs snack_box): 2D binary CC bleeds; 3D depth-edge CC isolates cup cleanly.
    - Scenario C (single slanted remote): 3D depth-edge CC preserves >=98% purity with zero over-fragmentation."""
    scenarios = {sc["id"]: sc for sc in _build_exp02_scenarios(snapshot_npz=None)}

    _, _, ma_b = _evaluate_exp02_case(scenarios["A"], edge_jump_m=0.0)
    _, _, ma_a = _evaluate_exp02_case(scenarios["A"], edge_jump_m=0.014)
    assert ma_b["background_bleed_pct"] > 40.0 and ma_b["center_error_xy_mm"] > 30.0
    assert ma_a["grasp_ok"] and ma_a["background_bleed_pct"] <= 3.0
    assert ma_a["target_purity_pct"] >= 97.0 and ma_a["center_error_xy_mm"] < 8.0
    assert abs(ma_a["est_width_mm"] - 44.0) < 12.0

    _, _, mb_b = _evaluate_exp02_case(scenarios["B"], edge_jump_m=0.0)
    _, _, mb_a = _evaluate_exp02_case(scenarios["B"], edge_jump_m=0.014)
    assert mb_b["background_bleed_pct"] > 30.0
    assert mb_a["grasp_ok"] and mb_a["background_bleed_pct"] <= 3.0 and mb_a["center_error_xy_mm"] < 10.0

    _, _, mc_a = _evaluate_exp02_case(scenarios["C"], edge_jump_m=0.014)
    assert mc_a["grasp_ok"] and mc_a["target_purity_pct"] >= 98.0 and mc_a["center_error_xy_mm"] < 8.0


def test_recover_place_down_honors_runtime_safety_limit_and_press_settles():
    """1) recover_place_down(constraints=...) must honor runtime safety_max_force_n (e.g. 40 N) instead of zones.yaml 20 N.
    2) PRESS must settle after FORCE_TRIGGER before issuing press_retreat at <= 25 mm/s."""
    from cobot2_control.robot_tasks import StopFlags

    zones = load_zone_config()

    class _ForceArm(_FakeArmBackend):
        def __init__(self):
            super().__init__()
            self.pose = [360.0, 0.0, 320.0, 0.0, 180.0, 0.0]
            self.step_calls = 0
            self.force_spike_n = 0.0
            self.retreat_vels = []

        def send_move_line(self, target, vel, acc=None, *, rot_vel=20.0, rot_acc=20.0, ref=0, mode=0):
            self.step_calls += 1
            if self.force_spike_n > 0.0:
                self.force = [0.0, 0.0, self.force_spike_n, 0.0, 0.0, 0.0]
            self.retreat_vels.append((list(target[:3]), float(vel)))
            super().send_move_line(target, vel, acc, rot_vel=rot_vel, rot_acc=rot_acc, ref=ref, mode=mode)

    # Case 1: 28 N force during recovery -> default 20 N fails, explicit 40 N succeeds!
    arm1 = _ForceArm()
    arm1.force_spike_n = 28.0
    grip1 = _FakeGripperBackend()
    grip1.width_mm = 42.0
    grip1.grip_detected = True
    ex1 = TaskExecutor(arm1, grip1, zone_config=zones)
    ex1._holding_object = True
    res_def = ex1.recover_place_down()
    assert res_def.status == TaskStatus.FAILED
    assert "20.0" in res_def.message

    arm2 = _ForceArm()
    arm2.force_spike_n = 28.0
    grip2 = _FakeGripperBackend()
    grip2.width_mm = 42.0
    grip2.grip_detected = True
    ex2 = TaskExecutor(arm2, grip2, zone_config=zones)
    ex2._holding_object = True
    c40 = Constraints(safety_max_force_n=40.0, travel_speed_mm_s=45.0, descend_speed_mm_s=15.0)
    res_rt = ex2.recover_place_down(constraints=c40)
    assert res_rt.status == TaskStatus.SUCCEEDED

    # Case 2: PRESS triggers ForceExceed on descend -> settles >= 0.18 s -> retreats with vel <= 25 mm/s
    events_t = []

    class _PressArm(_FakeArmBackend):
        def __init__(self):
            super().__init__()
            self.pose = [360.0, 0.0, 290.0, 0.0, 180.0, 0.0]
            self.active_label = ""
            self.sent_vels = []

        def send_move_line(self, target, vel, acc=None, *, rot_vel=20.0, rot_acc=20.0, ref=0, mode=0):
            events_t.append(("send", time.monotonic(), float(target[2]), float(vel)))
            self.sent_vels.append((float(target[2]), float(vel)))
            if target[2] < 170.0:
                self.force = [0.0, 0.0, 9.5, 0.0, 0.0, 0.0]
            super().send_move_line(target, vel, acc, rot_vel=rot_vel, rot_acc=rot_acc, ref=ref, mode=mode)

        def stop(self, stop_mode=2, timeout=2.0):
            events_t.append(("stop", time.monotonic(), float(self.pose[2]), 0.0))
            super().stop(stop_mode=stop_mode, timeout=timeout)

    pa = _PressArm()
    pg = _FakeGripperBackend()
    ex_p = TaskExecutor(pa, pg, zone_config=zones)
    tgt = GraspTarget(
        grasp_ok=True,
        name="call_button",
        base_mm=[360.0, 0.0, 170.0],
        height_mm=71.0,
        width_mm=30.0,
    )
    res_p = ex_p.run(
        TaskCommand(
            task_id="press-settle-test",
            action="PRESS",
            target=tgt,
            constraints=Constraints(travel_speed_mm_s=45.0, descend_speed_mm_s=15.0, touch_force_n=8.0, safety_max_force_n=40.0),
        )
    )
    assert res_p.status == TaskStatus.SUCCEEDED
    desc_step = next(s for s in res_p.step_history if s.label == "press_descend")
    ret_step = next(s for s in res_p.step_history if s.label == "press_retreat")
    assert bool(desc_step.stop_flags & StopFlags.FORCE_TRIGGER)
    assert float(ret_step.command_summary["resolved_vel_mm_s"]) <= 25.0
    # Verify stop -> retreat send gap >= 0.17 s
    stop_times = [t for k, t, _, _ in events_t if k == "stop"]
    ret_send_times = [t for k, t, z, _ in events_t if k == "send" and z > 250.0]
    assert stop_times and ret_send_times
    assert (ret_send_times[-1] - stop_times[0]) >= 0.17


def test_tabletop_depth_plane_calibration_estimator():
    """Real-HW calibration helper must accurately recover tabletop floor_z_mm & tilt despite objects on table."""
    intr = (600.0, 600.0, 320.0, 240.0)
    T_bc = np.array([[1.0, 0.0, 0.0, 0.42], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.54], [0.0, 0.0, 0.0, 1.0]])
    true_floor_m = 0.114  # Simulated 114.0 mm real table height (+15 mm higher than Gazebo 99 mm)
    depth = np.full((480, 640), 0.54 - true_floor_m, dtype=np.float64)
    # Place a tall object in the middle (must not bias floor_z_depth_mm!)
    depth[190:290, 270:370] = 0.54 - (true_floor_m + 0.095)
    info = measure_tabletop_depth_plane_mm(depth, intr, T_bc, expected_floor_m=0.099)
    assert info is not None
    assert abs(info["floor_z_depth_mm"] - 114.0) < 1.5
    assert info["plane_tilt_deg"] < 0.5


def test_live_ros2_actions_services_and_dynamic_params(tmp_path):
    """Isolated ROS 2 integration test of canonical ExecuteTask.action, ManualMove.action,
    EstimateGrasp.srv, RefineGrasp.srv, QueryPoint3D.srv, and Dynamic SetParameters."""
    import rclpy
    from cobot2_control.task_executor_node import create_executor_node
    from cobot2_msgs.action import ExecuteTask, ManualMove
    from cobot2_msgs.srv import EstimateGrasp, QueryPoint3D, RefineGrasp
    from cobot2_perception.grasp_estimator_node import create_grasp_estimator_node
    from rcl_interfaces.msg import Parameter as RosParam, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node

    if not rclpy.ok():
        rclpy.init()

    arm = _FakeArmBackend()
    arm.pose = [350.0, 0.0, 420.0, 0.0, 180.0, 0.0]
    grip = _FakeGripperBackend(virtual_object_mm=50.0)
    grip.width_mm = 90.0
    est_node = create_grasp_estimator_node()
    exec_node = create_executor_node(
        arm_override=arm,
        gripper_override=grip,
        param_overrides={
            "environment": "mock",
            "use_rt_topics": False,
            "record_bag": True,
            "bag_dir": str(tmp_path / "bag"),
        },
    )
    client_node = Node("test_canonical_client")

    # Seed estimator with a synthetic close-range frame & TF lookup stub
    floor_z = 0.099
    depth = np.full((480, 640), 0.42 - floor_z, dtype=np.float32)
    yy, xx = np.ogrid[:480, :640]
    depth[((xx - 320) ** 2 + (yy - 240) ** 2) <= 50 ** 2] = 0.42 - (floor_z + 0.085)
    T_cam = np.array(
        [[1.0, 0.0, 0.0, 0.40], [0.0, -1.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.42], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    est_node._lookup_T_base_cam = lambda _frame, _stamp=None: T_cam
    with est_node.depth_cond:
        est_node.latest_depth_m = depth_image_to_meters(depth)
        est_node.latest_depth_mono = time.monotonic() + 10.0  # Always fresh for unit test
        est_node.latest_info = (600.0, 600.0, 320.0, 240.0)

    ex = MultiThreadedExecutor(num_threads=6)
    for n in (est_node, exec_node, client_node):
        ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    try:
        # 1) QueryPoint3D.srv
        q_cli = client_node.create_client(QueryPoint3D, "/cobot2/query_point_3d")
        assert q_cli.wait_for_service(timeout_sec=3.0)
        qf = q_cli.call_async(QueryPoint3D.Request(u=320, v=240))
        t0 = time.monotonic()
        while not qf.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        assert qf.done() and qf.result().success
        assert abs(qf.result().point_base.point.x - 0.40) < 0.005

        # 2) EstimateGrasp.srv
        e_cli = client_node.create_client(EstimateGrasp, "/cobot2/estimate_grasp")
        assert e_cli.wait_for_service(timeout_sec=3.0)
        ef = e_cli.call_async(EstimateGrasp.Request(mode="click", role="primary", label="mug", u=320, v=240))
        t0 = time.monotonic()
        while not ef.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        assert ef.done() and ef.result().success
        est_target = ef.result().target

        # 3) Dynamic SetParameters on task_executor_node
        p_cli = client_node.create_client(SetParameters, "/cobot2_task_executor/set_parameters")
        assert p_cli.wait_for_service(timeout_sec=3.0)
        param = RosParam(
            name="safety_max_force_n",
            value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=32.0),
        )
        pf = p_cli.call_async(SetParameters.Request(parameters=[param]))
        t0 = time.monotonic()
        while not pf.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        assert pf.done() and pf.result().results[0].successful
        assert exec_node._rt_params["safety_max_force_n"] == 32.0

        # 4) ExecuteTask.action with 2-step RefineGrasp.srv live RPC + MCAP bag recording!
        act_task = ActionClient(client_node, ExecuteTask, "/cobot2/execute_task")
        assert act_task.wait_for_server(timeout_sec=3.0)
        feedbacks = []
        goal = ExecuteTask.Goal()
        goal.goal.task_id = "int_2step_001"
        goal.goal.action = "PLACE_AT"
        goal.goal.target = est_target
        goal.goal.destination_zone = "place_default"
        goal.goal.enable_closed_loop_refine = True
        sf = act_task.send_goal_async(goal, feedback_callback=lambda m: feedbacks.append(m.feedback.step_label))
        t0 = time.monotonic()
        while not sf.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        gh = sf.result()
        assert gh is not None and gh.accepted
        rf = gh.get_result_async()
        t0 = time.monotonic()
        while not rf.done() and time.monotonic() - t0 < 15.0:
            time.sleep(0.05)
        res = rf.result().result
        assert res.status == "SUCCEEDED", res.message
        assert "pre_grasp_refined" in feedbacks
        assert res.bag_path and Path(res.bag_path).is_dir()

        # 5) ManualMove.action (move_gripper + jog)
        grip.virtual_object_mm = None  # Free space gripper width test
        act_man = ActionClient(client_node, ManualMove, "/cobot2/manual_move")
        assert act_man.wait_for_server(timeout_sec=3.0)
        mg = ManualMove.Goal(command_type="move_gripper", gripper_width_m=0.045, gripper_force_n=15.0, force_guard=True)
        msf = act_man.send_goal_async(mg)
        t0 = time.monotonic()
        while not msf.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        mgh = msf.result()
        assert mgh is not None and mgh.accepted
        mrf = mgh.get_result_async()
        t0 = time.monotonic()
        while not mrf.done() and time.monotonic() - t0 < 5.0:
            time.sleep(0.05)
        assert mrf.result().result.success
        assert abs(grip.get_width_mm() - 45.0) < 1.0

        # 6) Dynamic self_filter_mode toggle on cobot2_grasp_estimator + RViz2 debug MarkerArray/PointCloud2 + MCAP dashboard
        from sensor_msgs.msg import PointCloud2
        from visualization_msgs.msg import MarkerArray

        got_markers = []
        got_clouds = []
        client_node.create_subscription(MarkerArray, "/cobot2/self_filter_markers", lambda m: got_markers.append(m), 10)
        client_node.create_subscription(PointCloud2, "/cobot2/self_filter_cloud", lambda m: got_clouds.append(m), 10)

        T_rg2_stub = np.array(
            [[0.0, 1.0, 0.0, 0.40], [1.0, 0.0, 0.0, 0.00], [0.0, 0.0, -1.0, 0.52], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        est_node._lookup_rg2_link_transforms = lambda _stamp=None: compute_rg2_link_transforms(T_rg2_stub, width_m=0.020)

        ep_cli = client_node.create_client(SetParameters, "/cobot2_grasp_estimator/set_parameters")
        assert ep_cli.wait_for_service(timeout_sec=3.0)
        r_cli = client_node.create_client(RefineGrasp, "/cobot2/refine_grasp")
        assert r_cli.wait_for_service(timeout_sec=3.0)

        for mode_val, expected_tag in (("z_slice", "[z_slice]"), ("urdf_mesh", "[urdf_mesh]")):
            sp = RosParam(
                name="self_filter_mode",
                value=ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=mode_val),
            )
            spf = ep_cli.call_async(SetParameters.Request(parameters=[sp]))
            t0 = time.monotonic()
            while not spf.done() and time.monotonic() - t0 < 3.0:
                time.sleep(0.02)
            assert spf.done() and spf.result().results[0].successful

            rf_call = r_cli.call_async(RefineGrasp.Request(initial_target=est_target, roi_radius_m=0.085, max_drift_m=0.065))
            t0 = time.monotonic()
            while not rf_call.done() and time.monotonic() - t0 < 3.0:
                time.sleep(0.02)
            assert rf_call.done() and rf_call.result().success
            assert expected_tag in rf_call.result().message

        t0 = time.monotonic()
        while (not got_markers or not got_clouds) and time.monotonic() - t0 < 2.0:
            time.sleep(0.05)
        assert got_markers and len(got_markers[-1].markers) == 7
        assert got_clouds and got_clouds[-1].width > 0

        # Render contextual MCAP episode timeline PNG from the recorded bag!
        dash_png = tmp_path / "mcap_dashboard.png"
        dash_info = render_mcap_episode_dashboard(Path(res.bag_path), dash_png)
        assert dash_png.is_file() and dash_png.stat().st_size > 10_000
        assert dash_info["total_messages"] > 0

        # 7) Verify ManualMove TCP 3-axis rotation jog (at ry=180!), EstimateGrasp 6-DoF/Zg overrides + clear, and /cobot2/tare_ft
        from std_srvs.srv import Trigger

        arm.pose = [380.0, 10.0, 280.0, 45.0, 180.0, 45.0]
        rot_goal = ManualMove.Goal(
            command_type="jog",
            frame_id="tcp",
            delta_xyz_m=[0.0, 0.0, 0.0],
            delta_rpy_deg=[12.0, -8.0, 15.0],
            force_guard=True,
        )
        rj_sf = act_man.send_goal_async(rot_goal)
        t0 = time.monotonic()
        while not rj_sf.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        rj_gh = rj_sf.result()
        assert rj_gh is not None and rj_gh.accepted
        rj_rf = rj_gh.get_result_async()
        t0 = time.monotonic()
        while not rj_rf.done() and time.monotonic() - t0 < 5.0:
            time.sleep(0.03)
        assert rj_rf.result().result.success

        q6 = build_6dof_grasp_quat(35.0, 0.0, 15.0)
        ov_req = EstimateGrasp.Request(
            mode="click",
            role="primary",
            label="mug_6dof",
            u=320,
            v=240,
            has_override_width=True,
            override_width_m=0.052,
            has_override_grasp_z=True,
            override_grasp_z_m=0.142,
            has_override_quat=True,
        )
        ov_req.override_quat.x, ov_req.override_quat.y, ov_req.override_quat.z, ov_req.override_quat.w = q6
        ov_f = e_cli.call_async(ov_req)
        t0 = time.monotonic()
        while not ov_f.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        ov_res = ov_f.result()
        assert ov_res.success and abs(ov_res.target.width_m - 0.052) < 1e-3
        assert ov_res.target.has_grasp_z_override and abs(ov_res.target.grasp_z_override_m - 0.142) < 1e-3

        clr_f = e_cli.call_async(EstimateGrasp.Request(mode="clear"))
        t0 = time.monotonic()
        while not clr_f.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        assert clr_f.result().success and est_node.primary_target is None

        tare_cli = client_node.create_client(Trigger, "/cobot2/tare_ft")
        assert tare_cli.wait_for_service(timeout_sec=3.0)
        tf_f = tare_cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not tf_f.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        assert tf_f.result().success
    finally:
        ex.shutdown()
        for n in (client_node, exec_node, est_node):
            n.destroy_node()
        rclpy.try_shutdown()


def test_direct_emergency_stop_cancels_recover_service_and_action_cleanly():
    """Verify /cobot2/emergency_stop interrupts both Trigger recovery services and ExecuteTask Actions,
    preserves Fail-Hold, and leaves zero stale cancel/busy state for Cycle 2."""
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from std_srvs.srv import Trigger
    from cobot2_msgs.action import ExecuteTask
    from cobot2_control.task_executor_node import create_executor_node

    class _SlowMoveArm(_FakeArmBackend):
        """Stays busy until stop() is called so E-stop arrives deterministically mid-motion."""

        def __init__(self):
            super().__init__()
            self.pose = [380.0, 40.0, 260.0, 0.0, 180.0, 0.0]
            self.stop_calls = 0
            self.hold_busy = True

        def send_move_line(self, target, vel, acc=None, *, rot_vel=20.0, rot_acc=20.0, ref=0, mode=0):
            self.moving = True
            if not self.hold_busy:
                super().send_move_line(target, vel, acc, rot_vel=rot_vel, rot_acc=rot_acc, ref=ref, mode=mode)

        def send_move_joint(self, target_j6, vel=30.0, acc=None, *, mode=0):
            self.moving = True
            if not self.hold_busy:
                super().send_move_joint(target_j6, vel, acc, mode=mode)

        def is_motion_busy(self) -> bool:
            return bool(self.moving and self.hold_busy)

        def is_joint_motion_busy(self) -> bool:
            return bool(self.moving and self.hold_busy)

        def get_robot_state(self, timeout: float = 3.0) -> int:
            return 2 if (self.moving and self.hold_busy) else 1

        def stop(self, stop_mode: int = 2, timeout: float = 3.0) -> None:
            self.stop_calls += 1
            self.moving = False

    if not rclpy.ok():
        rclpy.init()

    arm = _SlowMoveArm()
    grip = _FakeGripperBackend()
    grip.width_mm = 48.0
    grip.grip_detected = True

    exec_node = create_executor_node(
        arm_override=arm,
        gripper_override=grip,
        param_overrides={"environment": "mock", "use_rt_topics": False, "record_bag": False},
    )
    exec_node.executor_engine._holding_object = True
    client_node = rclpy.create_node("test_estop_client")
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(exec_node)
    ex.add_node(client_node)
    spin_th = threading.Thread(target=ex.spin, daemon=True)
    spin_th.start()

    try:
        estop_cli = client_node.create_client(Trigger, "/cobot2/emergency_stop")
        rec_place_cli = client_node.create_client(Trigger, "/cobot2/recover_place_down")
        rec_rel_cli = client_node.create_client(Trigger, "/cobot2/recover_release")
        act_task = ActionClient(client_node, ExecuteTask, "/cobot2/execute_task")
        assert estop_cli.wait_for_service(timeout_sec=3.0)
        assert rec_place_cli.wait_for_service(timeout_sec=3.0)
        assert rec_rel_cli.wait_for_service(timeout_sec=3.0)
        assert act_task.wait_for_server(timeout_sec=3.0)

        # Cycle 1: Start /cobot2/recover_place_down (Trigger Service), then fire /cobot2/emergency_stop mid-motion
        rec_fut = rec_place_cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not arm.moving and time.monotonic() - t0 < 2.0:
            time.sleep(0.02)
        assert arm.moving, "recover_place_down should have started arm motion"

        estop_fut = estop_cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not (estop_fut.done() and rec_fut.done()) and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        assert estop_fut.done() and estop_fut.result().success
        assert "recover_place_down" in estop_fut.result().message
        assert rec_fut.done() and not rec_fut.result().success
        assert arm.stop_calls >= 1
        # Fail-Hold invariant: object must still be held after mid-recovery E-stop
        assert exec_node.executor_engine.holding_object is True
        assert exec_node._busy is False

        # Cycle 2: /cobot2/recover_release must work cleanly after E-stop (no stale cancel_event / AttributeError!)
        rel_fut = rec_rel_cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not rel_fut.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        assert rel_fut.done() and rel_fut.result().success
        assert exec_node.executor_engine.holding_object is False
        assert exec_node._busy is False

        # Cycle 3: Direct /cobot2/emergency_stop interrupts an active ExecuteTask Action without cancel_goal_async
        arm.hold_busy = True
        goal = ExecuteTask.Goal()
        goal.goal.task_id = "estop_action_test"
        goal.goal.action = "RETURN_LOOKOUT"
        sf = act_task.send_goal_async(goal)
        t0 = time.monotonic()
        while not sf.done() and time.monotonic() - t0 < 2.0:
            time.sleep(0.02)
        gh = sf.result()
        assert gh is not None and gh.accepted
        rf = gh.get_result_async()

        # Wait until send_move_joint actually begins motion, then fire direct /cobot2/emergency_stop
        t0 = time.monotonic()
        while not arm.moving and time.monotonic() - t0 < 2.0:
            time.sleep(0.02)
        assert arm.moving, "RETURN_LOOKOUT should have started joint motion"
        estop_fut2 = estop_cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not (estop_fut2.done() and rf.done()) and time.monotonic() - t0 < 4.0:
            time.sleep(0.02)
        assert estop_fut2.done() and estop_fut2.result().success
        assert rf.done()
        assert rf.result().result.status == "CANCELED"
        assert exec_node._busy is False
    finally:
        ex.shutdown()
        for n in (client_node, exec_node):
            n.destroy_node()
        rclpy.try_shutdown()
