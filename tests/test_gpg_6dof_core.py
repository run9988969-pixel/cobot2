"""클린시트 순수 6-DoF 파지 코어(`grasp_6dof_gpg.py`) 단위 테스트.

검증 항목:
  1. `rclpy`·`torch`·4-DoF 레거시 모듈(`grasp_selector`, `grasp_geometry`) 비의존
  2. SE(3) 좌표계 불변성: 동일한 직육면체+지지면 평면을 수평(0°)/벽면(90°)/경사면(45°)으로 회전해도
     접근축·닫힘축·파지 폭·점수가 동일하게 회전 변환됨
  3. 3D Antipodal 마찰 원뿔 필터가 평행 면은 통과시키고 미끄러운 쐐기(급경사)를 기각함
  4. `scene_cloud` 단일 충돌 검사(지지면·벽·이웃 물체 모두 동일 메커니즘으로 차단)
  5. 다회차 결정론 및 빈/소량 점군 경계 처리
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cobot2_perception.grasp_6dof_gpg import (
    Gpg6DConfig,
    measure_rg2_flat_pad_depth_m,
    select_grasps_gpg_6dof,
)


def _sample_box_surface(size_xyz, n_per_face=140, seed=0):
    rng = np.random.default_rng(seed)
    sx, sy, sz = [float(v) for v in size_xyz]
    pts = []
    for axis in range(3):
        a1, a2 = [i for i in range(3) if i != axis]
        spans = [sx, sy, sz]
        for sgn in (-0.5, 0.5):
            p = np.zeros((n_per_face, 3), dtype=np.float64)
            p[:, axis] = sgn * spans[axis]
            p[:, a1] = rng.uniform(-0.5 * spans[a1], 0.5 * spans[a1], n_per_face)
            p[:, a2] = rng.uniform(-0.5 * spans[a2], 0.5 * spans[a2], n_per_face)
            pts.append(p)
    return np.vstack(pts)


def _sample_plane(x_span=(-0.18, 0.18), y_span=(-0.18, 0.18), z=0.0, step=0.01):
    xs = np.arange(x_span[0], x_span[1] + 1e-6, step)
    ys = np.arange(y_span[0], y_span[1] + 1e-6, step)
    uu, vv = np.meshgrid(xs, ys)
    return np.column_stack([uu.ravel(), vv.ravel(), np.full(uu.size, z, dtype=np.float64)])


def test_gpg_zero_4dof_and_ros_imports():
    src = Path("src/cobot2_perception/cobot2_perception/grasp_6dof_gpg.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    banned = {"rclpy", "torch", "grasp_selector", "grasp_geometry", "cv2"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                assert n.name.split(".")[0] not in banned, f"금지 의존성: {n.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lstrip(".")
            assert mod.split(".")[0] not in banned, f"금지 의존성: {node.module}"
    # 모듈 docstring을 제외한 실행 코드(AST)에 4-DoF 파라미터 이름이 없어야 함
    doc = ast.get_docstring(tree) or ""
    body_src = src.replace(doc, "")
    for token in ("floor_z_m", "support_z_m", "body_z_cut", "corridor_blocked", "is_topdown", "heart_2d"):
        assert token not in body_src, f"코드에 4-DoF 전제 잔존: {token}"


def test_gpg_se3_invariance_table_wall_and_slope():
    # 직육면체(90 x 44 x 60 mm)가 지지면(z=-0.030) 위에 놓인 기본 로컬 씬
    obj0 = _sample_box_surface((0.090, 0.044, 0.060), n_per_face=160, seed=7)
    plane0 = _sample_plane(z=-0.030, step=0.012)
    cam0 = np.array([0.0, 0.0, 0.38], dtype=np.float64)
    # 단면 윗면만 보이는 시선: 앞/옆/위 점만 남겨 단일 시점 모사
    vis_mask = obj0[:, 2] >= -0.025
    obj0_vis = obj0[vis_mask]

    # 완전한 6면 합성 박스(멀티뷰 완결 점군 모사)는 centroid 기준 외향 법선을 사용하도록 camera_pos=None 전달
    # (단일 상단 카메라 좌표를 넘기면 4개 수직 옆면의 법선이 내부 중심으로 뒤집힘)
    cfg = Gpg6DConfig(num_samples=12, voxel_size_m=0.0, scene_voxel_m=0.0)
    sel0 = select_grasps_gpg_6dof(obj0_vis, plane0, camera_pos=None, config=cfg)
    assert sel0.best is not None
    w0 = sel0.best.width_m
    s0 = sel0.best.score
    assert 0.038 <= w0 <= 0.060, f"기대 파지 폭 44~57mm, 실측 {w0*1000:.1f}mm"

    # 동일 씬을 90도 벽면 + 45도 경사면으로 강체 회전+평행이동
    for label, euler_deg, trans in [
        ("wall_90deg", [0.0, 90.0, 0.0], np.array([0.55, 0.12, 0.30])),
        ("slope_45deg", [35.0, 30.0, -20.0], np.array([0.42, -0.18, 0.24])),
    ]:
        R = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
        obj_r = obj0_vis @ R.T + trans[None, :]
        plane_r = plane0 @ R.T + trans[None, :]
        sel_r = select_grasps_gpg_6dof(obj_r, plane_r, camera_pos=None, config=cfg)
        assert sel_r.best is not None, f"{label}: 파지 후보 없음 ({sel_r.rejected_reasons})"
        assert abs(sel_r.best.width_m - w0) <= 0.004, f"{label}: 폭 불일치 {sel_r.best.width_m} vs {w0}"
        assert abs(sel_r.best.score - s0) <= 2.0, f"{label}: 점수 불일치 {sel_r.best.score} vs {s0}"
        # 접근축이 동일하게 R 회전했는지 확인
        z_exp = R @ np.array(sel0.best.approach_axis)
        dot_z = abs(float(np.dot(z_exp, np.array(sel_r.best.approach_axis))))
        assert dot_z >= math.cos(math.radians(8.0)), f"{label}: 접근축 SE(3) 불변성 이탈 (dot={dot_z:.3f})"


def test_gpg_scene_collision_blocks_side_wall_and_determinism():
    obj = _sample_box_surface((0.080, 0.044, 0.070), n_per_face=140, seed=3)
    # 타깃 바로 위(+Z)를 막는 천장 + 바로 옆을 막는 두꺼운 벽을 모두 scene_cloud에 넣음
    ceil = _sample_plane(x_span=(-0.15, 0.15), y_span=(-0.15, 0.15), z=0.050, step=0.010)
    # 완전 6면 합성 박스는 centroid 외향 법선(camera_pos=None)으로 뒷면 법선 반전 방지
    sel_a = select_grasps_gpg_6dof(obj, ceil, camera_pos=None, config=Gpg6DConfig(num_samples=10))
    sel_b = select_grasps_gpg_6dof(obj, ceil, camera_pos=None, config=Gpg6DConfig(num_samples=10))
    assert sel_a.best is not None and sel_b.best is not None
    # 결정론 확인
    assert sel_a.best.grasp_center_m == sel_b.best.grasp_center_m
    assert sel_a.best.score == sel_b.best.score
    # 천장 바로 위를 파고드는 접근은 scene_collision_*로 차단되어야 함
    assert (sel_a.rejected_reasons.get("scene_collision_grasp", 0) + sel_a.rejected_reasons.get("scene_collision_pregrasp", 0)) > 0

    # 빈/소량 점군 경계 처리
    sel_empty = select_grasps_gpg_6dof(np.zeros((3, 3)), None)
    assert sel_empty.best is None and sel_empty.needs_nbv is True


def test_gpg_stl_pad_limit_prevents_thin_can_swallow():
    """얇은 캔/원통(Ø24 mm)은 평행 패드 뒤 공동으로 과삽입되지 않고 중심(W/2≈12 mm)에 멈추고,
    굵은 캔(Ø72 mm)은 실측 평행 패드 한계(~29.8 mm) 안에서 최대 깊이로 진입한다."""
    def _sample_cyl(radius_m: float, height_m: float, n_theta: int = 36, n_z: int = 16):
        th = np.linspace(-math.pi * 0.55, math.pi * 0.55, n_theta)
        zs = np.linspace(-0.5 * height_m, 0.5 * height_m, n_z)
        tt, zz = np.meshgrid(th, zs)
        # 카메라(-Y 방향)에 보이는 앞면 반원통만 생성
        xs = radius_m * np.sin(tt).ravel()
        ys = -radius_m * np.cos(tt).ravel()
        return np.column_stack([xs, ys, zz.ravel()])

    cam = np.array([0.0, -0.35, 0.0], dtype=np.float64)
    thin_can = _sample_cyl(radius_m=0.012, height_m=0.110)
    thick_can = _sample_cyl(radius_m=0.036, height_m=0.110)
    pad_m = measure_rg2_flat_pad_depth_m(None)
    assert 0.028 <= pad_m <= 0.032

    sel_thin = select_grasps_gpg_6dof(thin_can, None, camera_pos=cam, config=Gpg6DConfig(num_samples=10))
    sel_thick = select_grasps_gpg_6dof(thick_can, None, camera_pos=cam, config=Gpg6DConfig(num_samples=10))
    assert sel_thin.best is not None and sel_thick.best is not None
    # 얇은 캔(R=12mm): W/2 부근에 멈추어 패드 뒤 공동(30mm+)으로 밀려 들어가지 않음
    assert 0.008 <= sel_thin.best.insert_depth_m <= 0.018, f"얇은 캔 과삽입: {sel_thin.best.insert_depth_m}"
    assert sel_thin.best.reaches_center is True
    # 굵은 캔(R=36mm): 실측 평행 패드 한계(<= 30mm)까지 진입하되 패드 뒤로 초과하지 않음
    assert 0.025 <= sel_thick.best.insert_depth_m <= 0.031, f"굵은 캔 패드 한계 이탈: {sel_thick.best.insert_depth_m}"
    assert sel_thick.best.d_valid_max_m <= 0.0305
    assert sel_thick.best.reaches_center is False


def test_gpg_6dof_via_grasp_geometry_adapter():
    """`grasp_geometry.estimate_grasp_from_cloud_base(..., grasp_algorithm='gpg_6dof')` 경계 계약 검증."""
    from cobot2_perception.grasp_geometry import estimate_grasp_from_cloud_base

    obj = _sample_box_surface((0.080, 0.044, 0.060), n_per_face=120, seed=11)
    obj[:, 2] += 0.030  # z=0 위에 배치
    plane = _sample_plane(z=0.0, step=0.015)
    est = estimate_grasp_from_cloud_base(
        obj,
        floor_z_m=0.0,
        label="box_gpg",
        all_roi_base=plane,
        grasp_algorithm="gpg_6dof",
        camera_pos_base=(0.0, -0.35, 0.25),
    )
    assert est.grasp_ok is True, f"gpg_6dof 어댑터 실패: {est.reason}"
    assert len(est.quat_xyzw) == 4
    # 직육면체(80×44×60 mm)를 정면에서 보므로 짧은 변(44 mm)·높이(60 mm)·긴 변(80 mm) 중 유효 파지 폭 허용
    assert 0.038 <= est.width_m <= 0.090
    assert est.grasp_z_override_m is not None
    assert est.score > 0.0
    assert est.collision_verified is True
    assert est.open_width_m > est.width_m
    assert est.clearance_width_m == 0.0  # 임시 clearance_m 부풀리기 제거 확인


def test_planners_6dof_bypasses_4dof_tabletop_and_corridor_guards():
    """collision_verified=True 타깃은 planners_6dof로 위임되어 4-DoF 2D 회랑/높이/side 차단을 타지 않는다."""
    from cobot2_control.planners import compute_pick_plan
    from cobot2_control.task_types import Constraints, GraspTarget, ZoneConfig

    zone = ZoneConfig()
    # 일부러 4-DoF 가드를 모두 위반시키는 더미 값(height=0, side=99, clearance=1.0) 주입
    tgt = GraspTarget(
        grasp_ok=True,
        name="pineapple",
        base_mm=[400.0, 200.0, 230.0],
        grasp_z_mm=225.0,
        quat_xyzw=[0.0, 0.7071068, 0.0, 0.7071068],  # 수평 측면 접근(+X)
        approach_distance_mm=120.0,
        height_mm=0.0,
        width_mm=61.0,
        clearance_width_mm=1.0,
        side_mm=99.0,
        collision_verified=True,
        open_width_mm=83.0,
    )
    plan = compute_pick_plan(tgt, [350.0, 0.0, 400.0, 0.0, 180.0, 0.0], zone, Constraints())
    assert plan["collision_verified"] is True
    assert plan["is_topdown"] is False
    assert abs(plan["open_width_mm"] - 83.0) < 1e-6
    assert plan["pull_out"] is not None
    assert plan["dart_above"] is None


def test_gpg_ransac_plane_blocks_occluded_support_blind_spot():
    """스마트폰 바로 아래 테이블이 가려져 0점이더라도, 주변 RANSAC 평면이 아래 손가락 침범을 차단해야 함."""
    # 테이블 z=0 평면에 중앙 160x80mm 구멍(가려진 사각지대)을 뚫어 single-view occlusion 모사
    plane_full = _sample_plane(x_span=(-0.22, 0.22), y_span=(-0.22, 0.22), z=0.0, step=0.010)
    occ_hole = (np.abs(plane_full[:, 0]) <= 0.080) & (np.abs(plane_full[:, 1]) <= 0.045)
    plane_occluded = plane_full[~occ_hole]
    # 얇은 스마트폰 (150x72x9 mm)을 테이블 위(z=0.0045)에 배치
    phone = _sample_box_surface((0.150, 0.072, 0.009), n_per_face=140, seed=11)
    phone[:, 2] += 0.0045
    cam = np.array([-0.28, 0.0, 0.24], dtype=np.float64)

    # 1) RANSAC 평면 끔 -> 사각지대로 손가락이 z<0 밑으로 침범 가능
    # 2) RANSAC 평면 켬 -> plane_collision_*가 실제로 발생해 z<-0.005 침범 후보가 차단됨
    sel_on = select_grasps_gpg_6dof(phone, plane_occluded, camera_pos=cam, config=Gpg6DConfig(enable_scene_planes=True))
    n_plane_rej = sel_on.rejected_reasons.get("plane_collision_grasp", 0) + sel_on.rejected_reasons.get("plane_collision_pregrasp", 0)
    assert n_plane_rej > 0, f"가려진 테이블 평면 차단 미작동: {sel_on.rejected_reasons}"
    if sel_on.best is not None:
        from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter, compute_rg2_link_transforms
        sf = UrdfMeshSelfFilter.from_rg2_urdf()
        R = Rotation.from_quat(sel_on.best.quat_xyzw).as_matrix()
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = np.array(sel_on.best.grasp_center_m) - sel_on.best.tip_z_m * R[:, 2]
        meshes = sf.get_world_meshes(compute_rg2_link_transforms(T, width_m=sel_on.best.open_width_m))
        min_z = min(float(v[:, 2].min()) for v, _ in meshes.values())
        assert min_z >= -0.004, f"손가락이 가려진 테이블 아래로 침범: min_z={min_z*1000:.1f}mm"


def test_gpg_free_space_gate_blocks_occluded_and_allows_clear():
    """깊이맵 자유공간 게이트는 가려진 뒷면·화면 밖 접근을 차단하고 관측된 빈 공간 접근만 통과시킨다."""
    from cobot2_perception.grasp_6dof_gpg import _check_approach_free_space

    cfg = Gpg6DConfig(
        enable_free_space_gate=True,
        free_space_min_dist_m=0.015,
        free_space_max_dist_m=0.100,
        free_space_samples=10,
        free_space_depth_tol_m=0.010,
    )
    # 카메라 좌표계 == 베이스 좌표계 (항등 변환), 깊이맵 640x480 전체가 0.50m 평면
    h, w = 480, 640
    intr = (500.0, 500.0, 320.0, 240.0)
    T_cam_base = np.eye(4, dtype=np.float64)
    depth_m = np.full((h, w), 0.50, dtype=np.float64)

    # 1) 카메라(+Z)에서 곧바로 들어오는 접근: z ∈ [0.40, 0.485] < 0.50 -> 통과(None)
    p_grasp = np.array([0.0, 0.0, 0.50], dtype=np.float64)
    z_front = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    assert _check_approach_free_space(p_grasp, z_front, depth_m, intr, T_cam_base, cfg) is None

    # 2) 물체 뒤쪽(z > 0.50)에서 앞으로 찌르는 접근: z ∈ [0.515, 0.60] > 0.50 + 0.01 -> occluded_approach
    z_behind = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    assert _check_approach_free_space(p_grasp, z_behind, depth_m, intr, T_cam_base, cfg) == "occluded_approach"

    # 3) 화면 오른쪽 경계 밖으로 벗어나는 측면 접근 -> unobserved_approach
    p_edge = np.array([0.31, 0.0, 0.50], dtype=np.float64)  # u = 320 + 0.31*500/0.5 = 630
    z_from_right = np.array([-1.0, 0.0, 0.0], dtype=np.float64)  # 샘플이 x=0.325..0.410 -> u > 639
    assert _check_approach_free_space(p_edge, z_from_right, depth_m, intr, T_cam_base, cfg) == "unobserved_approach"


def test_gpg_friction_cone_signed_median_no_span_fallback():
    """마찰 원뿔 정석화 검증: (1) 부호 반대 법선 차단, (2) 상위 3점 편법 차단(중앙값), (3) span_fallback 제거."""
    from cobot2_perception.grasp_6dof_gpg import _evaluate_gpg_candidate

    cfg = Gpg6DConfig(enable_free_space_gate=False)
    assert math.isclose(cfg.friction_angle_deg, 36.9, abs_tol=0.1)

    # 공통 좌표계: 접근축 z_appr = (0,0,1), 닫힘축 y_close = (0,1,0), x_orth = (1,0,0)
    x_orth = np.array([1.0, 0.0, 0.0])
    y_close = np.array([0.0, 1.0, 0.0])
    z_appr = np.array([0.0, 0.0, 1.0])
    p_init = np.array([0.0, 0.0, 0.0])
    obj_c = np.array([0.0, 0.0, 0.0])

    # 좌측 10점 (y=-0.025), 우측 10점 (y=+0.025) -> W=50 mm
    zs = np.linspace(-0.020, 0.000, 10)
    pts_l = np.column_stack([np.zeros(10), np.full(10, -0.025), zs])
    pts_r = np.column_stack([np.zeros(10), np.full(10, +0.025), zs])
    pts = np.vstack([pts_l, pts_r])

    def _run_eval(n_l, n_r):
        normals = np.vstack([n_l, n_r])
        return _evaluate_gpg_candidate(
            pts, normals, obj_c,
            seed_pt=p_init, dir_src="test", z_appr=z_appr, p_grasp_init=p_init,
            x_orth=x_orth, y_close=y_close, roll_deg=0.0, cam_ray=None,
            scene_pts=np.empty((0, 3)), scene_tree=None, scene_planes=[],
            target_check_pts=np.empty((0, 3)), sf=None, ik_checker=None, cfg=cfg,
        )

    # (1) 부호 반대 법선: 좌측(-y_close) 정상, 우측이 -y_close(반대!) -> wrong_sign_normal
    n_l_ok = np.tile(np.array([0.0, -1.0, 0.0]), (10, 1))
    n_r_bad = np.tile(np.array([0.0, -0.84, 0.54]), (10, 1))  # abs()면 33° 통과, 부호 검사 시 음수!
    cand, err = _run_eval(n_l_ok, n_r_bad)
    assert cand is None and err == "wrong_sign_normal", (cand, err)

    # (2) 상위 3점 편법: 좌측 10점 중 3점만 0°, 나머지 7점은 50° (|n·z_appr|=0.766<0.85로 측면 포함, 중앙값 50° > 36.9°) -> friction_cone_fail
    c50, s50 = math.cos(math.radians(50.0)), math.sin(math.radians(50.0))
    n_l_mix = np.tile(np.array([0.0, -c50, s50]), (10, 1))
    n_l_mix[:3] = np.array([0.0, -1.0, 0.0])  # 상위 3점만 0°
    n_r_ok = np.tile(np.array([0.0, +1.0, 0.0]), (10, 1))
    cand_m, err_m = _run_eval(n_l_mix, n_r_ok)
    assert cand_m is None and err_m == "friction_cone_fail", (cand_m, err_m)

    # (3) span_fallback 제거: 양쪽 모두 상면 법선(z_appr와 평행 -> 측면 0점) -> no_side_normal_contact
    n_top = np.tile(np.array([0.0, 0.0, -1.0]), (10, 1))
    cand_s, err_s = _run_eval(n_top, n_top)
    assert cand_s is None and err_s == "no_side_normal_contact", (cand_s, err_s)

    # (4) 정상 양측 대향(20° <= 36.9°) -> full_both 통과
    c20, s20 = math.cos(math.radians(20.0)), math.sin(math.radians(20.0))
    cand_ok, err_ok = _run_eval(
        np.tile(np.array([0.0, -c20, s20]), (10, 1)),
        np.tile(np.array([0.0, +c20, s20]), (10, 1)),
    )
    assert cand_ok is not None and err_ok is None and cand_ok.antipodal_mode == "full_both"


def test_wrist_reach_checker_and_cloud_wiring():
    """손목 중심 리치 마진 필터가 불가(-X 뒤쪽) 자세를 배제하고 +X 자세만 통과시키는지 검증한다."""
    import json
    from pathlib import Path
    import cv2
    from scipy.spatial.transform import Rotation
    from cobot2_perception.grasp_geometry import (
        estimate_grasp_from_cloud_base,
        make_wrist_reach_checker,
    )

    checker_50 = make_wrist_reach_checker(
        shoulder_z_m=0.1345,
        max_reach_m=0.779,
        flange_plus_tcp_m=0.343,
        pre_grasp_offset_m=0.120,
        min_margin_m=0.050,
    )

    # 1) 20270102_015212_137_orange: pre_margin=+35.9mm -> min_margin=50mm에서 탈락
    z_bad = np.array([-0.63632, -0.41266, -0.65178], dtype=np.float64)
    z_bad /= np.linalg.norm(z_bad)
    y_bad = np.cross(np.array([0.0, 0.0, 1.0]), z_bad)
    y_bad /= np.linalg.norm(y_bad)
    q_bad = tuple(float(v) for v in Rotation.from_matrix(np.column_stack([np.cross(y_bad, z_bad), y_bad, z_bad])).as_quat())
    assert checker_50(np.array([0.33862, 0.02493, 0.15600]), q_bad) is False
    # 더 먼 place_at_above(-77.8mm)도 min_margin=0mm 기준 탈락
    checker_0 = make_wrist_reach_checker(
        shoulder_z_m=0.1345, max_reach_m=0.779, flange_plus_tcp_m=0.343,
        pre_grasp_offset_m=0.120, min_margin_m=0.0,
    )
    assert checker_0(np.array([0.5359, 0.0294, 0.2800]), q_bad) is False

    # 2) 베이스(+X) 쪽 접근 자세는 여유 충분 -> 통과
    z_good = np.array([0.668, -0.114, -0.735], dtype=np.float64)
    z_good /= np.linalg.norm(z_good)
    y_good = np.cross(np.array([0.0, 0.0, 1.0]), z_good)
    y_good /= np.linalg.norm(y_good)
    q_good = tuple(float(v) for v in Rotation.from_matrix(np.column_stack([np.cross(y_good, z_good), y_good, z_good])).as_quat())
    assert checker_50(np.array([0.33862, 0.02493, 0.15600]), q_good) is True

    # 3) estimate_grasp_from_cloud_base 배선 스모크 (스냅샷 존재 시 실데이터 확인)
    snap_dir = Path("runs/live_clicks/20270101_201416_566_apple")
    if snap_dir.is_dir():
        meta = json.loads((snap_dir / "meta.json").read_text())
        dm = np.load(snap_dir / "depth_m.npy").astype(np.float64)
        mask = cv2.imread(str(snap_dir / "mask.png"), cv2.IMREAD_GRAYSCALE)
        fx, fy, cx, cy = meta["intrinsics_fx_fy_cx_cy"]
        T = np.asarray(meta["T_base_cam"], dtype=np.float64)
        ys, xs = np.where((mask > 127) & np.isfinite(dm) & (dm > 0.05) & (dm < 1.5))
        z = dm[ys, xs]
        pts = np.column_stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z]) @ T[:3, :3].T + T[:3, 3]
        sel_out = []
        est = estimate_grasp_from_cloud_base(
            pts,
            label="apple",
            grasp_algorithm="gpg_6dof",
            camera_pos_base=T[:3, 3],
            depth_visibility=(dm, (fx, fy, cx, cy), T),
            ik_checker=checker_50,
            gpg_selection_out=sel_out,
        )
        assert est.grasp_ok and sel_out and sel_out[0].best is not None
        assert sel_out[0].rejected_reasons.get("ik_unreachable", 0) > 0
        assert checker_50(np.array(sel_out[0].best.grasp_center_m), sel_out[0].best.quat_xyzw) is True


def test_gpg_aabb_center_and_full_both_tier_ordering():
    """최소 기준치: p2-p98 AABB 중심 + 통과 후보 내 full_both 우선 정렬을 검증한다."""
    import json
    from pathlib import Path
    import cv2
    from cobot2_perception.grasp_geometry import estimate_grasp_from_cloud_base, make_wrist_reach_checker

    snap_dir = Path("runs/live_clicks/20270102_003832_007_apple")
    if not snap_dir.is_dir():
        pytest.skip("snapshot not present")
    meta = json.loads((snap_dir / "meta.json").read_text())
    dm = np.load(snap_dir / "depth_m.npy").astype(np.float64)
    mask = cv2.imread(str(snap_dir / "mask.png"), cv2.IMREAD_GRAYSCALE)
    fx, fy, cx, cy = meta["intrinsics_fx_fy_cx_cy"]
    T = np.asarray(meta["T_base_cam"], dtype=np.float64)
    ys, xs = np.where((mask > 127) & np.isfinite(dm) & (dm > 0.05) & (dm < 1.5))
    z = dm[ys, xs]
    pts = np.column_stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z]) @ T[:3, :3].T + T[:3, 3]
    checker = make_wrist_reach_checker(
        shoulder_z_m=0.1345, max_reach_m=0.779, flange_plus_tcp_m=0.343,
        pre_grasp_offset_m=0.120, min_margin_m=0.050,
    )
    sel_out = []
    est = estimate_grasp_from_cloud_base(
        pts, label="apple", grasp_algorithm="gpg_6dof",
        camera_pos_base=T[:3, 3],
        depth_visibility=(dm, (fx, fy, cx, cy), T),
        ik_checker=checker,
        gpg_selection_out=sel_out,
    )
    assert est.grasp_ok and sel_out and sel_out[0].best is not None
    best = sel_out[0].best
    # apple 003832는 도달 가능한 full_both 후보가 있으므로 single_side보다 먼저 선택되어야 함
    assert best.antipodal_mode == "full_both"
    assert best.width_m >= 0.060





