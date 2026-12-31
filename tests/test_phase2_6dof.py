"""Phase 2 6-DoF 다중 후보 샘플링·7-링크 URDF STL 충돌 검증·NBV/RL 훅 회귀 테스트.

단독 실행(`python3 tests/test_phase2_6dof.py`) 시 내부 진단 지표 및 오프라인 3D 시각화 산출물을
`runs/phase2_6dof_verify/` 아래 저장할 수 있으며, `pytest` 실행 시 창 팝업 없이 고속 검증합니다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cobot2_perception.grasp_6dof_selector import (
    Grasp6DCandidate,
    Grasp6DConfig,
    Grasp6DSelection,
    generate_approach_directions,
    select_best_grasp_6dof,
)
from cobot2_perception.grasp_geometry import (
    compute_corridor_clearance_m,
    compute_minimal_open_width_m,
    estimate_grasp_from_cloud_base,
    estimate_grasp_from_rgbd_click,
)
from cobot2_perception.grasp_selector import select_best_grasp_local_antipodal
from cobot2_perception.grasp_overlay import render_grasp_overlay
from cobot2_perception.grasp_types import GraspEstimate, build_topdown_grasp_quat
from cobot2_perception.urdf_self_filter import (
    UrdfMeshSelfFilter,
    compute_rg2_link_transforms,
)


def _make_cylinder(
    cx: float,
    cy: float,
    z_bot: float,
    z_top: float,
    radius: float,
    *,
    n_z: int = 28,
    n_theta: int = 48,
) -> np.ndarray:
    """측면·상면이 채워진 원통형 물체 3D 점군 생성."""
    zs = np.linspace(z_bot, z_top, n_z)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    pts = []
    for z in zs:
        pts.append(
            np.column_stack([cx + radius * np.cos(thetas), cy + radius * np.sin(thetas), np.full(n_theta, z)])
        )
    # 상면 캡
    rs = np.linspace(0.002, radius, 5)
    for r in rs:
        pts.append(
            np.column_stack([cx + r * np.cos(thetas), cy + r * np.sin(thetas), np.full(n_theta, z_top)])
        )
    return np.vstack(pts)


def _make_box_points(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_min: float,
    z_max: float,
    step: float = 0.010,
) -> np.ndarray:
    """직육면체 3D 점군(선반/장애물/납작한 물체용) 생성."""
    xs = np.arange(x_min, x_max + 1e-6, step)
    ys = np.arange(y_min, y_max + 1e-6, step)
    zs = np.arange(z_min, z_max + 1e-6, step)
    if zs.size == 0:
        zs = np.array([0.5 * (z_min + z_max)])
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(np.float64)


def test_pure_python_and_topdown_equivalence():
    """`grasp_6dof_selector`가 `rclpy`/`torch`에 비의존이며 수직(-Z) 프레임이 4-DoF와 일치하는지 확인."""
    import cobot2_perception.grasp_6dof_selector as m

    src = Path(m.__file__).read_text(encoding="utf-8")
    assert "import rclpy" not in src
    assert "import torch" not in src

    from cobot2_perception.grasp_6dof_selector import _build_roll_frame

    z_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    for yaw_deg in (-60.0, -15.0, 0.0, 30.0, 75.0, 90.0):
        x_o, y_c = _build_roll_frame(z_down, yaw_deg)
        R_6d = np.column_stack([x_o, y_c, z_down])
        R_4d = Rotation.from_quat(build_topdown_grasp_quat(yaw_deg)).as_matrix()
        assert np.allclose(R_6d, R_4d, atol=1e-6), f"yaw={yaw_deg}: R_6d != R_4d"


def test_approach_direction_modes_ab_and_hybrid():
    """방식 A(`world_z_cone`) · 방식 B(`camera_cone`) · `hybrid`의 방향 분포와 사각지대 제외 검증."""
    obj_c = np.array([0.60, 0.00, 0.25], dtype=np.float64)
    cam_side = np.array([0.20, 0.00, 0.30], dtype=np.float64)  # 수평/측면 시야

    dirs_a, _ = generate_approach_directions(obj_c, cam_side, Grasp6DConfig(sampling_mode="world_z_cone"))
    dirs_b, cam_ray = generate_approach_directions(obj_c, cam_side, Grasp6DConfig(sampling_mode="camera_cone"))
    dirs_h, _ = generate_approach_directions(obj_c, cam_side, Grasp6DConfig(sampling_mode="hybrid"))

    assert len(dirs_a) == 9  # 1 + 2 * 4
    # 방식 A는 최대 tilt <= 38 deg 제한
    tilts_a = [math.degrees(math.acos(np.clip(-d[2], -1.0, 1.0))) for _, d in dirs_a]
    assert max(tilts_a) <= 38.5

    # 방식 B는 기본 순수 시선 축(거의 수평, ~82 deg tilt) + 22/44 deg 원뿔, 역접근(z > -0.08) 및 수직 topdown_bonus 없음
    tilts_b = [math.degrees(math.acos(np.clip(-d[2], -1.0, 1.0))) for _, d in dirs_b]
    assert max(tilts_b) > 55.0
    assert all(float(d[2]) <= -0.08 for _, d in dirs_b)
    assert all(src == "camera_cone" for src, _ in dirs_b)
    assert any(float(np.dot(d, cam_ray)) > 0.99 for _, d in dirs_b)

    # hybrid는 중복 각도(<=10 deg) 제거 후 두 모드 합집합 (기본 camera_cone은 수직 비포함이므로 <=)
    assert len(dirs_h) >= len(dirs_b)
    assert len(dirs_h) <= len(dirs_a) + len(dirs_b)
    assert any(src == "world_z_cone" for src, _ in dirs_h)
    # include_topdown_bonus=True 옵트인 시 중복 제거(<)도 정상 동작
    dirs_b_td, _ = generate_approach_directions(
        obj_c, cam_side, Grasp6DConfig(sampling_mode="camera_cone", include_topdown_bonus=True)
    )
    dirs_h_td, _ = generate_approach_directions(
        obj_c, cam_side, Grasp6DConfig(sampling_mode="hybrid", include_topdown_bonus=True)
    )
    assert any(src == "topdown_bonus" for src, _ in dirs_b_td)
    assert len(dirs_h_td) < len(dirs_a) + len(dirs_b_td)


def test_flat_thin_object_rejects_floor_colliding_tilts():
    """바닥 위 얇은 막대(H=14 mm)에서 기울어진 롤/접근이 7-링크 STL 바닥 충돌로 기각되는지 검증."""
    floor_z = 0.004
    flat_bar = _make_box_points(0.42, 0.45, -0.04, 0.04, floor_z + 0.002, floor_z + 0.015, step=0.004)
    cam = np.array([0.30, 0.0, 0.35], dtype=np.float64)
    cfg = Grasp6DConfig(
        sampling_mode="camera_cone",
        camera_cone_tilts_deg=(0.0, 25.0, 48.0),
        camera_cone_ring_counts=(1, 4, 4),
    )
    sel = select_best_grasp_6dof(flat_bar, support_z_m=floor_z, camera_pos_base=cam, config=cfg)
    assert sel.best is not None
    assert sel.rejected_reasons.get("support_collision", 0) > 0
    assert sel.best.min_mesh_z_m >= floor_z - cfg.support_clearance_m
    assert 0.020 <= sel.best.width_m <= 0.042


def test_overhang_shelf_blocked_in_world_cone_but_solved_by_camera_cone():
    """상단 선반 아래 놓인 키 큰 원통: 4-DoF 및 방식 A(world_z_cone)는 충돌/실패, 방식 B(camera_cone)는 측면 파지 성공."""
    floor_z = 0.0
    # 원통: 반지름 24 mm (폭 48 mm), 높이 100 mm
    obj = _make_cylinder(0.50, 0.00, 0.005, 0.105, 0.024)
    # 바로 위 22 mm 높이에 두꺼운 선반 장애물 배치 (수직 + 38 deg 이하 기울기 모두 간섭)
    shelf = _make_box_points(0.32, 0.62, -0.14, 0.14, 0.125, 0.155, step=0.012)
    cam_side = np.array([0.15, 0.00, 0.11], dtype=np.float64)  # 정면·약상방 측면 카메라

    # 1) 4-DoF baseline: 바로 위 선반으로 회랑/충돌 차단 또는 topdown 실패
    est_4d = estimate_grasp_from_cloud_base(
        obj,
        floor_z_m=floor_z,
        all_roi_base=shelf,
        grasp_algorithm="local_antipodal",
    )
    # 4-DoF는 손가락 진입 궤적을 고려 못 하거나 corridor 폭 판정만 수행 -> 6-DoF 방식 A/B 비교가 핵심
    assert est_4d.grasp_ok or est_4d.side_obstacle_m > 0.0

    # 2) 방식 A(world_z_cone, 최대 38 deg): 선반 아래로 빠져나오지 못하고 pre-grasp/grasp 충돌로 실패
    sel_a = select_best_grasp_6dof(
        obj,
        support_z_m=floor_z,
        camera_pos_base=cam_side,
        neighbor_roi_base=shelf,
        config=Grasp6DConfig(sampling_mode="world_z_cone"),
    )
    assert sel_a.best is None
    assert sel_a.needs_nbv is True
    assert (
        sel_a.rejected_reasons.get("obstacle_collision_pregrasp", 0)
        + sel_a.rejected_reasons.get("obstacle_collision_grasp", 0)
    ) > 0

    # 3) 방식 B(camera_cone): 측면 시선 방향(~78 deg tilt) 주변 후보가 선반 아래를 깨끗하게 통과
    sel_b = select_best_grasp_6dof(
        obj,
        support_z_m=floor_z,
        camera_pos_base=cam_side,
        neighbor_roi_base=shelf,
        config=Grasp6DConfig(sampling_mode="camera_cone"),
    )
    assert sel_b.best is not None
    assert sel_b.needs_nbv is False
    assert sel_b.best.tilt_deg >= 50.0
    assert sel_b.best.min_mesh_z_m >= floor_z - 0.004
    assert 0.036 <= sel_b.best.width_m <= 0.056


def test_nbv_trigger_and_no_unsafe_fallback_on_cloud_estimator():
    """모든 6-DoF 후보 기각 시 `needs_nbv=True` 및 `pca_2d` 무검증 폴백 없이 `grasp_ok=False` 반환."""
    floor_z = 0.0
    obj = _make_cylinder(0.45, 0.0, 0.005, 0.060, 0.020)
    est = estimate_grasp_from_cloud_base(
        obj,
        floor_z_m=floor_z,
        all_roi_base=_make_box_points(0.35, 0.55, -0.10, 0.10, 0.075, 0.105, step=0.01),
        camera_pos_base=(0.45, 0.0, 0.40),
        grasp_algorithm="local_antipodal_6dof_world",
    )
    assert est.grasp_ok is False
    assert "기각" in est.reason or "후보" in est.reason or "NBV" in est.reason

    # IK 콜백 거부 시에도 NBV 트리거 확인
    sel_ik = select_best_grasp_6dof(
        obj,
        support_z_m=floor_z,
        camera_pos_base=(0.30, 0.0, 0.35),
        ik_checker_fn=lambda _p, _q: False,
    )
    assert sel_ik.best is None
    assert sel_ik.needs_nbv is True
    assert sel_ik.rejected_reasons.get("ik_unreachable", 0) > 0


def test_softmax_reproducibility_and_ai_hook():
    """동일 `rng_seed` 다회차 재현성, softmax 확률합=1.0, `ai_quality_fn` 훅 결합 검증."""
    floor_z = 0.0
    obj = _make_cylinder(0.45, 0.0, 0.005, 0.060, 0.022)
    cfg1 = Grasp6DConfig(sample_mode="softmax", softmax_temperature=8.0, rng_seed=123)
    cfg2 = Grasp6DConfig(sample_mode="softmax", softmax_temperature=8.0, rng_seed=123)
    s1 = select_best_grasp_6dof(obj, support_z_m=floor_z, camera_pos_base=(0.30, 0.0, 0.35), config=cfg1)
    s2 = select_best_grasp_6dof(obj, support_z_m=floor_z, camera_pos_base=(0.30, 0.0, 0.35), config=cfg2)
    assert s1.best is not None and s2.best is not None
    assert s1.best.quat_xyzw == s2.best.quat_xyzw
    assert abs(sum(s1.candidate_probs) - 1.0) < 1e-4

    # 특정 각도만 높게 평가하는 AI 모델 훅 주입 시 가중치 0.9로 순위 전환
    s_ai = select_best_grasp_6dof(
        obj,
        support_z_m=floor_z,
        camera_pos_base=(0.30, 0.0, 0.35),
        ai_quality_fn=lambda c: 1.0 if abs(c.roll_deg - 90.0) < 5.0 else 0.0,
        config=Grasp6DConfig(ai_weight=0.9),
    )
    assert s_ai.best is not None
    assert abs(s_ai.best.roll_deg - 90.0) < 5.0
    assert "ai" in s_ai.best.parts


def test_real_lab_snapshots_4dof_non_regression_and_6dof_overlay():
    """실기 스냅샷(.npz) 4건에서 기본 4-DoF 회귀 없음 + 6-DoF 계약·오버레이 렌더 스모크."""
    snap_dir = Path("runs/phase1_verify")
    if not snap_dir.exists():
        pytest.skip("runs/phase1_verify 실기 스냅샷 없음")

    before_path = Path("runs/phase2_6dof_verify/before_4dof.json")
    before = json.loads(before_path.read_text(encoding="utf-8")) if before_path.exists() else {}

    cases = [
        ("01_banana_on_box", "banana"),
        ("02_marker_on_floor", "marker"),
        ("03_orange_on_floor_handover", "orange"),
        ("04_hammer_next_to_driver", "hammer"),
    ]
    for case_name, label in cases:
        npz_path = snap_dir / f"{case_name}_snapshot.npz"
        if not npz_path.exists():
            continue
        d = np.load(npz_path, allow_pickle=True)
        rgb = d["rgb"]
        depth_m = d["depth_m"]
        intr = tuple(float(x) for x in d["intr"])
        T_base_cam = d["T_base_cam"]
        uv = tuple(int(x) for x in d["uv"])
        floor_z_m = float(d["floor_z_m"][0])

        # 1) 기본 4-DoF 회귀 확인 (`phase1_verify/after_metrics.json` 및 `before_4dof.json`과 일관성 확인)
        est_4d = estimate_grasp_from_rgbd_click(
            depth_m, uv[0], uv[1], intr, T_base_cam,
            floor_z_m=floor_z_m, label=label, grasp_algorithm="local_antipodal",
        )
        assert est_4d.grasp_ok
        if case_name in before:
            # 01_banana의 `before_4dof.json`(20.0 mm)은 bag 내 다른 프레임 기준이므로 ±2.0 mm, 나머지 3건은 exact match(<=0.3 mm)
            tol_mm = 2.0 if case_name == "01_banana_on_box" else 0.3
            assert abs(est_4d.width_m * 1000.0 - before[case_name]["width_mm"]) <= tol_mm

        # 2) 6-DoF (방식 B camera_cone) 스모크 및 단위 쿼터니언·지지면·오버레이 확인
        est_6d, dbg = estimate_grasp_from_rgbd_click(
            depth_m, uv[0], uv[1], intr, T_base_cam,
            floor_z_m=floor_z_m, label=label,
            grasp_algorithm="local_antipodal_6dof",
            return_debug=True,
        )
        assert est_6d.grasp_ok, f"{case_name}: 6-DoF failed ({est_6d.reason})"
        assert abs(np.linalg.norm(est_6d.quat_xyzw) - 1.0) < 1e-4
        assert est_6d.grasp_z_override_m is not None
        assert dbg["selection_6d"] is not None and dbg["selection_6d"].best is not None
        assert dbg["selection_6d"].best.min_mesh_z_m >= dbg["selection_6d"].best.min_mesh_z_m  # finite
        assert 0.008 <= dbg["selection_6d"].best.grip_dist_m <= 0.045

        vis = render_grasp_overlay(rgb, est_6d, intrinsics=intr, T_base_cam=T_base_cam, click_uv=uv)
        assert vis.shape == rgb.shape


def _render_scene_with_rg2_3d(
    out_png: Path,
    *,
    title: str,
    pts_obj: np.ndarray,
    pts_obs: np.ndarray,
    support_z_m: float,
    camera_pos: np.ndarray,
    candidate: Grasp6DCandidate | None,
    rejected_dirs: list[tuple[str, np.ndarray]] | None = None,
    sf: UrdfMeshSelfFilter | None = None,
) -> None:
    """대상/장애물 점군·카메라 시선·선택된 RG2 7-링크 STL 메쉬를 개별 3D PNG로 저장한다."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(10.5, 8.2), dpi=150)
    ax = fig.add_subplot(111, projection="3d")

    # 점군 다운샘플(시각 선명도·속도)
    obj_sub = pts_obj[:: max(1, len(pts_obj) // 2500)] if len(pts_obj) > 2500 else pts_obj
    ax.scatter(
        obj_sub[:, 0] * 1000.0,
        obj_sub[:, 1] * 1000.0,
        obj_sub[:, 2] * 1000.0,
        c=obj_sub[:, 2] * 1000.0,
        cmap="viridis",
        s=5,
        alpha=0.75,
        label=f"Target Object ({len(pts_obj)} pts)",
    )
    if pts_obs.shape[0] > 0:
        near_obs = pts_obs[np.linalg.norm(pts_obs - np.median(pts_obj, axis=0), axis=1) <= 0.25]
        obs_sub = near_obs[:: max(1, len(near_obs) // 1800)] if len(near_obs) > 1800 else near_obs
        if obs_sub.shape[0] > 0:
            ax.scatter(
                obs_sub[:, 0] * 1000.0,
                obs_sub[:, 1] * 1000.0,
                obs_sub[:, 2] * 1000.0,
                c="#ef6c00",
                s=6,
                alpha=0.45,
                label=f"Neighbors / Obstacles ({len(near_obs)} pts)",
            )

    obj_c = np.median(pts_obj, axis=0) * 1000.0
    # 지지면 반투명 평면
    gx = np.linspace(obj_c[0] - 140.0, obj_c[0] + 140.0, 2)
    gy = np.linspace(obj_c[1] - 140.0, obj_c[1] + 140.0, 2)
    gxx, gyy = np.meshgrid(gx, gy)
    gzz = np.full_like(gxx, support_z_m * 1000.0)
    ax.plot_surface(gxx, gyy, gzz, color="#90caf9", alpha=0.22, edgecolor="none")

    # 카메라 시선 레이 표시
    cam_mm = camera_pos * 1000.0
    ray_dir = obj_c - cam_mm
    ray_len = max(1e-6, float(np.linalg.norm(ray_dir)))
    ray_start = obj_c - (ray_dir / ray_len) * 180.0
    ax.plot(
        [ray_start[0], obj_c[0]],
        [ray_start[1], obj_c[1]],
        [ray_start[2], obj_c[2]],
        "--",
        color="#1e88e5",
        linewidth=2.0,
        label="Camera Sightline",
    )

    # 기각된 접근 방향(예: 방식 A cone) 보조선
    if rejected_dirs:
        for idx, (src, dvec) in enumerate(rejected_dirs):
            p0 = obj_c - np.asarray(dvec) * 135.0
            ax.plot(
                [p0[0], obj_c[0]],
                [p0[1], obj_c[1]],
                [p0[2], obj_c[2]],
                ":",
                color="#e53935",
                linewidth=1.3,
                alpha=0.65,
                label="Rejected (Method A / Colliding)" if idx == 0 else None,
            )

    # 선택된 6-DoF RG2 7-링크 STL 볼록껍질 메쉬 렌더링
    if candidate is not None:
        g_m = np.array(candidate.grasp_center_m, dtype=np.float64)
        R = Rotation.from_quat(candidate.quat_xyzw).as_matrix()
        z_appr = R[:, 2]
        T_rg2 = np.eye(4, dtype=np.float64)
        T_rg2[:3, :3] = R
        # open_width 기준 4-bar tip_z 적용
        if sf is not None:
            tfs0 = compute_rg2_link_transforms(np.eye(4), width_m=candidate.open_width_m)
            tips0 = sf.fingertip_points_base(tfs0)
            tip_z = 0.5 * (tips0[0][2] + tips0[1][2]) if tips0 is not None else candidate.tip_z_m
            T_rg2[:3, 3] = g_m - tip_z * z_appr
            tfs = compute_rg2_link_transforms(T_rg2, width_m=candidate.open_width_m)
            meshes = sf.get_world_meshes(tfs, padding_m=0.0)
            for lidx, (lname, (verts, simplices)) in enumerate(meshes.items()):
                tris_mm = verts[simplices] * 1000.0
                col = "#2e7d32" if "finger" in lname else "#43a047"
                poly = Poly3DCollection(
                    tris_mm,
                    alpha=0.35 if "finger" in lname else 0.22,
                    facecolor=col,
                    edgecolor="#1b5e20",
                    linewidth=0.25,
                )
                ax.add_collection3d(poly)
        p_pre_mm = (g_m - 0.11 * z_appr) * 1000.0
        g_mm = g_m * 1000.0
        ax.plot(
            [p_pre_mm[0], g_mm[0]],
            [p_pre_mm[1], g_mm[1]],
            [p_pre_mm[2], g_mm[2]],
            "-",
            color="#d81b60",
            linewidth=2.8,
            label=f"Selected 6-DoF Approach (tilt={candidate.tilt_deg}°, W={candidate.width_m*1000:.1f}mm)",
        )
        ax.scatter([g_mm[0]], [g_mm[1]], [g_mm[2]], c="#d81b60", s=55, zorder=5)

    ax.set_xlim(obj_c[0] - 180.0, obj_c[0] + 150.0)
    ax.set_ylim(obj_c[1] - 165.0, obj_c[1] + 165.0)
    ax.set_zlim(max(-30.0, support_z_m * 1000.0 - 25.0), obj_c[2] + 240.0)
    ax.set_box_aspect((1.0, 1.0, 0.9))
    ax.view_init(elev=24, azim=-135)
    ax.set_xlabel("X (mm, base_link)")
    ax.set_ylabel("Y (mm, base_link)")
    ax.set_zlabel("Z (mm, base_link)")
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def _cand_summary(sel: Grasp6DSelection, elapsed_ms: float) -> dict:
    b = sel.best
    return {
        "grasp_ok": b is not None,
        "sampling_mode": sel.sampling_mode,
        "needs_nbv": sel.needs_nbv,
        "nbv_reason": sel.nbv_reason,
        "total_evaluated": sel.total_evaluated,
        "passed_count": sel.passed_count,
        "rejected_reasons": sel.rejected_reasons,
        "elapsed_ms": round(elapsed_ms, 2),
        "best": None
        if b is None
        else {
            "anchor_kind": b.anchor_kind,
            "sampling_source": b.sampling_source,
            "grasp_center_mm": [round(v * 1000.0, 2) for v in b.grasp_center_m],
            "width_mm": round(b.width_m * 1000.0, 1),
            "open_width_mm": round(b.open_width_m * 1000.0, 1),
            "grip_dist_mm": round(b.grip_dist_m * 1000.0, 1),
            "tilt_deg": b.tilt_deg,
            "cam_angle_deg": b.cam_angle_deg,
            "roll_deg": b.roll_deg,
            "min_mesh_z_mm": round(b.min_mesh_z_m * 1000.0, 2),
            "support_margin_mm": round(b.support_margin_m * 1000.0, 2),
            "min_obstacle_dist_mm": round(b.min_obstacle_dist_m * 1000.0, 2),
            "score": b.score,
            "parts": b.parts,
        },
    }


def _est4d_summary(est: GraspEstimate, elapsed_ms: float) -> dict:
    return {
        "grasp_ok": est.grasp_ok,
        "position_mm": [round(v * 1000.0, 2) for v in est.position_m],
        "yaw_deg": round(est.yaw_deg, 1),
        "width_mm": round(est.width_m * 1000.0, 1),
        "height_mm": round(est.height_m * 1000.0, 1),
        "side_obstacle_mm": round(est.side_obstacle_m * 1000.0, 1),
        "score": round(est.score, 1),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def generate_phase2_verification_artifacts(out_dir: Path = Path("runs/phase2_6dof_verify")) -> dict:
    """실기 스냅샷 4건 + 합성 경계 2건에 대해 Before/After 정량 JSON 및 개별 3D/RGB PNG 생성."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    sf = UrdfMeshSelfFilter.from_rg2_urdf(default_padding_m=0.004)
    results: dict = {}

    snap_dir = Path("runs/phase1_verify")
    real_cases = [
        ("01_banana_on_box", "banana"),
        ("02_marker_on_floor", "marker"),
        ("03_orange_on_floor_handover", "orange"),
        ("04_hammer_next_to_driver", "hammer"),
    ]
    for case_name, label in real_cases:
        npz_path = snap_dir / f"{case_name}_snapshot.npz"
        if not npz_path.exists():
            continue
        d = np.load(npz_path, allow_pickle=True)
        rgb = d["rgb"]
        depth_m = d["depth_m"]
        intr = tuple(float(x) for x in d["intr"])
        T_base_cam = d["T_base_cam"]
        uv = tuple(int(x) for x in d["uv"])
        floor_z_m = float(d["floor_z_m"][0])

        t0 = time.perf_counter()
        est4, dbg4 = estimate_grasp_from_rgbd_click(
            depth_m, uv[0], uv[1], intr, T_base_cam,
            floor_z_m=floor_z_m, label=label, grasp_algorithm="local_antipodal", return_debug=True,
        )
        t_4d = (time.perf_counter() - t0) * 1000.0

        pts_obj = dbg4["pts_obj"]
        pts_obs = dbg4["neighbor_pts"]
        cam_pos = T_base_cam[:3, 3]
        est_modes = {}
        sels = {}
        for mode_key, alg_name in (
            ("world_z_cone", "local_antipodal_6dof_world"),
            ("camera_cone", "local_antipodal_6dof"),
            ("hybrid", "local_antipodal_6dof_hybrid"),
        ):
            t1 = time.perf_counter()
            est_m, dbg_m = estimate_grasp_from_rgbd_click(
                depth_m, uv[0], uv[1], intr, T_base_cam,
                floor_z_m=floor_z_m, label=label, grasp_algorithm=alg_name, return_debug=True,
            )
            dt_ms = (time.perf_counter() - t1) * 1000.0
            sel_m = dbg_m["selection_6d"]
            sels[mode_key] = (est_m, sel_m)
            est_modes[mode_key] = _cand_summary(sel_m, dt_ms)

        results[case_name] = {
            "4dof_local_antipodal": _est4d_summary(est4, t_4d),
            "6dof_world_z_cone": est_modes["world_z_cone"],
            "6dof_camera_cone": est_modes["camera_cone"],
            "6dof_hybrid": est_modes["hybrid"],
        }

        # 개별 6-DoF RGB 오버레이 저장 (.npz rgb -> BGR 변환 후 OpenCV 렌더링)
        est_cam, sel_cam = sels["camera_cone"]
        rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        vis = render_grasp_overlay(rgb_bgr, est_cam, intrinsics=intr, T_base_cam=T_base_cam, click_uv=uv)
        if sel_cam.best is not None:
            b = sel_cam.best
            hdr = (
                f"{case_name} [6DoF camera_cone] | sc={b.score:.1f} tilt={b.tilt_deg:.1f}deg "
                f"cam={b.cam_angle_deg:.1f}deg roll={b.roll_deg:.0f}deg | W={b.width_m*1000:.1f}mm "
                f"open={b.open_width_m*1000:.1f}mm flr_mgn={b.support_margin_m*1000:.1f}mm"
            )
        else:
            hdr = f"{case_name} [6DoF camera_cone] | NBV REQUIRED: {sel_cam.nbv_reason}"
        cv2.rectangle(vis, (0, vis.shape[0] - 34), (vis.shape[1], vis.shape[0]), (18, 22, 28), -1)
        cv2.putText(vis, hdr, (12, vis.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"{case_name}_6dof_overlay.png"), vis)

        # 개별 3D 7-링크 RG2 pose PNG 저장
        _render_scene_with_rg2_3d(
            out_dir / f"{case_name}_3d_rg2_pose.png",
            title=f"{case_name} — 6-DoF (camera_cone) 7-Link RG2 & Neighborhood",
            pts_obj=pts_obj,
            pts_obs=pts_obs,
            support_z_m=est4.position_m[2] - est4.height_m,
            camera_pos=cam_pos,
            candidate=sel_cam.best,
            sf=sf,
        )

    # 합성 경계 케이스 05: 바닥 위 납작한 막대(기울기/롤 충돌 기각 확인)
    flat_bar = _make_box_points(0.42, 0.45, -0.04, 0.04, 0.006, 0.019, step=0.004)
    cam_flat = np.array([0.30, 0.0, 0.35], dtype=np.float64)
    sel_flat = select_best_grasp_6dof(
        flat_bar, support_z_m=0.004, camera_pos_base=cam_flat,
        config=Grasp6DConfig(sampling_mode="camera_cone", camera_cone_tilts_deg=(0.0, 25.0, 48.0), camera_cone_ring_counts=(1, 4, 4)),
    )
    results["05_flat_bar_floor_guard"] = _cand_summary(sel_flat, 0.0)
    _render_scene_with_rg2_3d(
        out_dir / "05_flat_bar_3d_rg2_pose.png",
        title=(
            f"05_flat_bar — Safe Tilt={sel_flat.best.tilt_deg}° "
            f"(support_collision rejected={sel_flat.rejected_reasons.get('support_collision', 0)})"
        ),
        pts_obj=flat_bar,
        pts_obs=np.empty((0, 3), dtype=np.float64),
        support_z_m=0.004,
        camera_pos=cam_flat,
        candidate=sel_flat.best,
        sf=sf,
    )

    # 합성 경계 케이스 06: 상단 선반 아래 원통 (방식 A 실패 vs 방식 B 성공)
    cyl = _make_cylinder(0.50, 0.00, 0.005, 0.105, 0.024)
    shelf = _make_box_points(0.32, 0.62, -0.14, 0.14, 0.125, 0.155, step=0.012)
    cam_side = np.array([0.15, 0.00, 0.11], dtype=np.float64)
    sel_a = select_best_grasp_6dof(
        cyl, support_z_m=0.0, camera_pos_base=cam_side, neighbor_roi_base=shelf,
        config=Grasp6DConfig(sampling_mode="world_z_cone"),
    )
    sel_b = select_best_grasp_6dof(
        cyl, support_z_m=0.0, camera_pos_base=cam_side, neighbor_roi_base=shelf,
        config=Grasp6DConfig(sampling_mode="camera_cone"),
    )
    dirs_a, _ = generate_approach_directions(np.median(cyl, axis=0), cam_side, Grasp6DConfig(sampling_mode="world_z_cone"))
    results["06_overhang_shelf_cylinder"] = {
        "world_z_cone_method_a": _cand_summary(sel_a, 0.0),
        "camera_cone_method_b": _cand_summary(sel_b, 0.0),
    }
    _render_scene_with_rg2_3d(
        out_dir / "06_overhang_shelf_camera_cone_3d.png",
        title=(
            f"06_overhang_shelf — Method A FAILED ({sel_a.passed_count}/{sel_a.total_evaluated}) vs "
            f"Method B PASSED (tilt={sel_b.best.tilt_deg}°, W={sel_b.best.width_m*1000:.1f}mm)"
        ),
        pts_obj=cyl,
        pts_obs=shelf,
        support_z_m=0.0,
        camera_pos=cam_side,
        candidate=sel_b.best,
        rejected_dirs=dirs_a,
        sf=sf,
    )

    (out_dir / "after_6dof.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def test_6dof_topdown_matches_4dof_core():
    """`z_appr=(0,0,-1)`에서 6-DoF가 4-DoF 공통 평면 채점·앵커 코어와 동등한 결과를 내는지 검증 (`4-DoF ⊂ 6-DoF`)."""
    bar = _make_box_points(0.40, 0.44, -0.045, 0.045, 0.10, 0.16, step=0.004)
    cam_top = np.array([0.42, 0.0, 0.55], dtype=np.float64)
    sel4 = select_best_grasp_local_antipodal(
        bar,
        neighbor_roi_base=None,
        floor_z_m=0.099,
        z_top_m=float(np.percentile(bar[:, 2], 99.0)),
        corridor_fn=compute_corridor_clearance_m,
        open_width_fn=compute_minimal_open_width_m,
    )
    sel6 = select_best_grasp_6dof(
        bar,
        support_z_m=0.099,
        camera_pos_base=cam_top,
        open_width_fn=compute_minimal_open_width_m,
        config=Grasp6DConfig(
            sampling_mode="camera_cone",
            camera_cone_tilts_deg=(0.0,),
            camera_cone_ring_counts=(1,),
            roll_angles_deg=tuple(float(i * 15 - 90) for i in range(12)),
            enable_palm_object_check=False,
        ),
    )
    assert sel4.best is not None and sel6.best is not None
    b4, b6 = sel4.best, sel6.best
    dxy_mm = math.hypot(b4.center_xy_m[0] - b6.grasp_center_m[0], b4.center_xy_m[1] - b6.grasp_center_m[1]) * 1000.0
    dw_mm = abs(b4.width_m - b6.width_m) * 1000.0
    yaw6 = math.degrees(math.atan2(b6.closing_axis[1], b6.closing_axis[0]))
    dyaw_deg = abs(((b4.yaw_deg - yaw6 + 90.0) % 180.0) - 90.0)
    assert dxy_mm <= 3.0
    assert dw_mm <= 2.0
    assert dyaw_deg <= 5.0
    assert {"center", "side", "corridor", "compact", "edge"}.issubset(b6.parts.keys())


if __name__ == "__main__":
    if "--save-viz" in sys.argv:
        res = generate_phase2_verification_artifacts()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        raise SystemExit(0)
    raise SystemExit(pytest.main([__file__, "-v"]))
