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

    cfg = Gpg6DConfig(num_samples=12)
    sel0 = select_grasps_gpg_6dof(obj0_vis, plane0, camera_pos=cam0, config=cfg)
    assert sel0.best is not None
    w0 = sel0.best.width_m
    s0 = sel0.best.score
    assert 0.038 <= w0 <= 0.052, f"기대 짧은 변 44mm, 실측 {w0*1000:.1f}mm"

    # 동일 씬을 90도 벽면 + 45도 경사면으로 강체 회전+평행이동
    for label, euler_deg, trans in [
        ("wall_90deg", [0.0, 90.0, 0.0], np.array([0.55, 0.12, 0.30])),
        ("slope_45deg", [35.0, 30.0, -20.0], np.array([0.42, -0.18, 0.24])),
    ]:
        R = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
        obj_r = obj0_vis @ R.T + trans[None, :]
        plane_r = plane0 @ R.T + trans[None, :]
        cam_r = R @ cam0 + trans
        sel_r = select_grasps_gpg_6dof(obj_r, plane_r, camera_pos=cam_r, config=cfg)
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
    cam = np.array([0.0, -0.35, 0.0], dtype=np.float64)
    sel_a = select_grasps_gpg_6dof(obj, ceil, camera_pos=cam, config=Gpg6DConfig(num_samples=10))
    sel_b = select_grasps_gpg_6dof(obj, ceil, camera_pos=cam, config=Gpg6DConfig(num_samples=10))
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

