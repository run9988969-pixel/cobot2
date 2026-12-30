"""벽면·경사면 버튼 표면 법선 추정기(`surface_normal.py`) 검증 및 3D 시각화 테스트.

단독 실행(`python3 tests/test_surface_normal.py --save-viz`) 시 `runs/surface_normal_verify/` 아래
개별 원본 해상도 3D PNG(`wall_button_normal_3d.png`, `real_table_normal_3d.png`)와
`summary.json`을 저장합니다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cobot2_control.executor import TaskExecutor
from cobot2_control.fake_backends import _FakeArmBackend, _FakeGripperBackend
from cobot2_control.task_types import GraspTarget, TaskCommand, TaskStatus, load_zone_config
from cobot2_perception.surface_normal import (
    SurfaceNormalConfig,
    SurfaceNormalResult,
    build_approach_quat,
    estimate_press_target_from_rgbd_click,
    fit_plane_normal_ransac,
)


def _make_wall_with_button(
    *,
    wall_x: float = 0.55,
    btn_yz: tuple[float, float] = (0.0, 0.35),
    btn_radius: float = 0.016,
    btn_protrusion: float = 0.012,
    noise_m: float = 0.0012,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """`-X`를 향하는 수직 벽면과 앞으로 `+12 mm` 돌출된 원형 버튼 점군 생성."""
    rng = np.random.default_rng(seed)
    ys = np.linspace(btn_yz[0] - 0.06, btn_yz[0] + 0.06, 22)
    zs = np.linspace(btn_yz[1] - 0.06, btn_yz[1] + 0.06, 22)
    yy, zz = np.meshgrid(ys, zs)
    rr = np.hypot(yy - btn_yz[0], zz - btn_yz[1])

    is_btn = rr <= btn_radius
    wall_pts = np.column_stack(
        [
            wall_x + rng.normal(0.0, noise_m, int(np.count_nonzero(~is_btn))),
            yy[~is_btn],
            zz[~is_btn],
        ]
    )
    # 버튼 돌출부(평면 법선 피팅에서 이상치로 배제되어야 함)
    btn_pts = np.column_stack(
        [
            wall_x - btn_protrusion + rng.normal(0.0, noise_m, int(np.count_nonzero(is_btn))),
            yy[is_btn],
            zz[is_btn],
        ]
    )
    # 버튼 가장자리 비스듬한 점(추가 이상치)
    rim_th = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    rim_pts = np.column_stack(
        [
            wall_x - 0.5 * btn_protrusion + rng.normal(0.0, 0.002, 36),
            btn_yz[0] + btn_radius * np.cos(rim_th),
            btn_yz[1] + btn_radius * np.sin(rim_th),
        ]
    )
    all_pts = np.vstack([wall_pts, btn_pts, rim_pts])
    btn_center = np.array([wall_x - btn_protrusion, btn_yz[0], btn_yz[1]], dtype=np.float64)
    return all_pts, btn_center


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na = a / max(1e-9, float(np.linalg.norm(a)))
    nb = b / max(1e-9, float(np.linalg.norm(b)))
    return float(math.degrees(math.acos(float(np.clip(np.dot(na, nb), -1.0, 1.0)))))


def test_pure_python_no_rclpy_or_torch():
    """`surface_normal.py`는 `rclpy`·`torch` 비의존 순수 Python 도메인 모듈이어야 한다."""
    import cobot2_perception.surface_normal as m

    src = Path(m.__file__).read_text(encoding="utf-8")
    assert "import rclpy" not in src
    assert "import torch" not in src


def test_oblique_wall_button_ransac_recovers_exact_normal():
    """35° 비스듬한 카메라 시선 + 돌출 버튼 노이즈에서 RANSAC+PCA가 벽면 법선([-1,0,0])을 정확히 복원."""
    pts, btn_c = _make_wall_with_button()
    # 카메라를 벽면 법선(-X) 기준 35° 사선 상방에 배치
    cam_pos = btn_c + np.array([-0.30, 0.16, 0.13])
    res = fit_plane_normal_ransac(pts, camera_pos_base=cam_pos, ref_point_base=btn_c)

    assert res.ok is True
    assert res.method == "ransac_pca"
    err_deg = _angle_deg(np.array(res.normal_base), np.array([-1.0, 0.0, 0.0]))
    assert err_deg < 2.5, f"normal err={err_deg:.2f} deg, normal={res.normal_base}"
    assert res.angle_vs_ray_deg > 25.0  # 시선 대비 사선 보정량 확인
    assert res.inlier_ratio >= 0.70
    assert res.rms_error_m <= 0.0025

    # 동일 시드 재현성 확인
    res2 = fit_plane_normal_ransac(pts, camera_pos_base=cam_pos, ref_point_base=btn_c)
    assert res.quat_xyzw == res2.quat_xyzw

    # 쿼터니언 +Z_tool == -normal 확인
    R = Rotation.from_quat(res.quat_xyzw).as_matrix()
    assert _angle_deg(R[:, 2], np.array([1.0, 0.0, 0.0])) < 2.5


def test_slanted_panel_and_floor_normals():
    """경사 패널(30°)과 수평 바닥 법선이 카메라 각도와 무관하게 정확히 추정된다."""
    rng = np.random.default_rng(11)
    true_n = np.array([-math.cos(math.radians(30.0)), 0.0, math.sin(math.radians(30.0))])
    u = np.array([0.0, 1.0, 0.0])
    v = np.cross(true_n, u)
    gs, gt = np.meshgrid(np.linspace(-0.05, 0.05, 16), np.linspace(-0.05, 0.05, 16))
    center = np.array([0.48, 0.0, 0.25])
    panel = center[None, :] + gs.ravel()[:, None] * u[None, :] + gt.ravel()[:, None] * v[None, :]
    panel += rng.normal(0.0, 0.001, panel.shape)

    res_p = fit_plane_normal_ransac(panel, camera_pos_base=np.array([0.15, 0.12, 0.45]), ref_point_base=center)
    assert res_p.ok and res_p.method == "ransac_pca"
    assert _angle_deg(np.array(res_p.normal_base), true_n) < 2.0

    # 수평 바닥 평면
    fx, fy = np.meshgrid(np.linspace(0.35, 0.45, 15), np.linspace(-0.05, 0.05, 15))
    floor = np.column_stack([fx.ravel(), fy.ravel(), rng.normal(0.004, 0.0008, fx.size)])
    res_f = fit_plane_normal_ransac(floor, camera_pos_base=np.array([0.25, 0.0, 0.40]))
    assert res_f.ok and res_f.method == "ransac_pca"
    assert _angle_deg(np.array(res_f.normal_base), np.array([0.0, 0.0, 1.0])) < 2.0


def test_non_planar_fallback_and_missing_depth_guard():
    """비평면 구/난수 점군에서 폴백 ON(`camera_ray_fallback`) / OFF(`failed`) 및 무효 깊이 가드 검증."""
    rng = np.random.default_rng(3)
    blob = np.array([0.50, 0.0, 0.30]) + rng.normal(0.0, 0.035, (150, 3))
    cam = np.array([0.20, 0.0, 0.40])

    r_fb = fit_plane_normal_ransac(blob, camera_pos_base=cam, config=SurfaceNormalConfig(fallback_to_ray=True))
    assert r_fb.ok is True and r_fb.method == "camera_ray_fallback"
    assert _angle_deg(np.array(r_fb.normal_base), cam - np.array([0.50, 0.0, 0.30])) < 1.0

    r_fail = fit_plane_normal_ransac(blob, camera_pos_base=cam, config=SurfaceNormalConfig(fallback_to_ray=False))
    assert r_fail.ok is False and r_fail.method == "failed"

    # 무효 깊이 클릭 가드
    dm = np.zeros((100, 100), dtype=np.float32)
    est, res = estimate_press_target_from_rgbd_click(dm, 50, 50, (500.0, 500.0, 50.0, 50.0), np.eye(4))
    assert est.grasp_ok is False and res.ok is False


def test_surface_normal_to_wall_press_executor_e2e():
    """`SurfaceNormalResult` → `GraspEstimate` → `TaskExecutor(PRESS)`가 법선 방향으로 수직 진입·정지."""
    pts, btn_c = _make_wall_with_button(wall_x=0.52, btn_yz=(0.0, 0.34))
    cam_pos = btn_c + np.array([-0.28, 0.18, 0.12])
    res_n = fit_plane_normal_ransac(pts, camera_pos_base=cam_pos, ref_point_base=btn_c)
    est = res_n.to_grasp_estimate(label="wall_btn")
    assert est.grasp_ok is True

    cfg = load_zone_config()
    arm = _FakeArmBackend()
    grip = _FakeGripperBackend(virtual_object_mm=None)
    in_press = [False]
    ticks = [0]

    def _on_ev(ev):
        if ev.event == "press_down":
            in_press[0] = True

    def _on_tick():
        if in_press[0]:
            ticks[0] += 1
            if ticks[0] == 2:
                arm.force = np.array([-9.5, 0.0, 0.0], dtype=np.float64)

    arm.on_tick = _on_tick
    ex = TaskExecutor(arm, grip, zone_config=cfg, event_callback=_on_ev)
    tgt = GraspTarget(
        name=est.name,
        base_mm=[v * 1000.0 for v in est.position_m],
        height_mm=est.height_m * 1000.0,
        width_mm=est.width_m * 1000.0,
        quat_xyzw=list(est.quat_xyzw),
    )
    out = ex.run(TaskCommand(task_id="sn-press-1", action="PRESS", target=tgt))
    assert out.status == TaskStatus.SUCCEEDED, out
    assert "ForceExceed(norm=" in out.message
    above_pose = next(s for s in out.step_history if s.label == "press_above").command_summary["resolved_goal_pose"]
    # 사선 카메라(+Y 180 mm)가 아니라 벽면 법선(-X)을 따라 후퇴해야 함
    assert abs(above_pose[1] - 0.0) < 8.0, above_pose
    assert above_pose[0] < 410.0, above_pose


def test_real_lab_tabletop_snapshot_normal():
    """실기 스냅샷(`02_marker_on_floor_snapshot.npz`)의 빈 테이블 픽셀에서 `[0, 0, +1]` 법선 검출 확인."""
    npz_path = Path("runs/phase1_verify/02_marker_on_floor_snapshot.npz")
    if not npz_path.exists():
        pytest.skip("runs/phase1_verify 스냅샷 없음")
    d = np.load(npz_path, allow_pickle=True)
    # 왼쪽 빈 흰색 테이블 영역 픽셀 (u=420, v=360)
    est, res = estimate_press_target_from_rgbd_click(
        d["depth_m"], 420, 360, tuple(float(x) for x in d["intr"]), d["T_base_cam"], label="table_patch"
    )
    assert est.grasp_ok and res.method == "ransac_pca"
    assert _angle_deg(np.array(res.normal_base), np.array([0.0, 0.0, 1.0])) < 5.0, res.normal_base


def _plot_normal_3d(
    out_png: Path,
    *,
    title: str,
    subtitle: str,
    pts: np.ndarray,
    res: SurfaceNormalResult,
    cam_pos: np.ndarray,
    elev: float = 20,
    azim: float = -128,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10.2, 8.0), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    p_mm = pts * 1000.0
    if res.inlier_mask is not None and res.inlier_mask.shape[0] == pts.shape[0]:
        in_m = res.inlier_mask
        ax.scatter(p_mm[in_m, 0], p_mm[in_m, 1], p_mm[in_m, 2], c="#2e7d32", s=9, alpha=0.65, label=f"Wall Inliers ({res.num_inliers})")
        ax.scatter(p_mm[~in_m, 0], p_mm[~in_m, 1], p_mm[~in_m, 2], c="#ef6c00", s=16, alpha=0.85, label=f"Button/Outliers ({res.num_patch_pts - res.num_inliers})")
    else:
        ax.scatter(p_mm[:, 0], p_mm[:, 1], p_mm[:, 2], c="#2e7d32", s=8, alpha=0.6, label="Patch Points")

    c_mm = np.asarray(res.point_m) * 1000.0
    n_vec = np.asarray(res.normal_base)
    ray_vec = cam_pos - np.asarray(res.point_m)
    ray_vec = ray_vec / max(1e-9, float(np.linalg.norm(ray_vec)))

    L = 95.0
    ax.quiver(c_mm[0], c_mm[1], c_mm[2], n_vec[0] * L, n_vec[1] * L, n_vec[2] * L,
              color="#d81b60", linewidth=3.2, arrow_length_ratio=0.16,
              label=f"Surface Normal (-approach, {res.method})")
    ax.quiver(c_mm[0], c_mm[1], c_mm[2], ray_vec[0] * (L + 15.0), ray_vec[1] * (L + 15.0), ray_vec[2] * (L + 15.0),
              color="#1565c0", linestyle="--", linewidth=2.2, arrow_length_ratio=0.14,
              label=f"Oblique Camera Sightline (diff={res.angle_vs_ray_deg:.1f}°)")
    ax.scatter([c_mm[0]], [c_mm[1]], [c_mm[2]], c="#111111", s=50, zorder=6)

    ax.set_xlim(c_mm[0] - 115.0, c_mm[0] + 115.0)
    ax.set_ylim(c_mm[1] - 115.0, c_mm[1] + 115.0)
    ax.set_zlim(c_mm[2] - 105.0, c_mm[2] + 115.0)
    ax.set_box_aspect((1.0, 1.0, 0.9))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("X (mm, base_link)")
    ax.set_ylabel("Y (mm, base_link)")
    ax.set_zlabel("Z (mm, base_link)")
    ax.set_title(f"{title}\n{subtitle}", fontsize=11.0, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def generate_surface_normal_artifacts(out_dir: Path = Path("runs/surface_normal_verify")) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pts_w, btn_c = _make_wall_with_button()
    cam_w = btn_c + np.array([-0.30, 0.16, 0.13])
    res_w = fit_plane_normal_ransac(pts_w, camera_pos_base=cam_w, ref_point_base=btn_c)
    err_w = _angle_deg(np.array(res_w.normal_base), np.array([-1.0, 0.0, 0.0]))
    _plot_normal_3d(
        out_dir / "wall_button_normal_3d.png",
        title="Wall Button — RANSAC+PCA Surface Normal vs Oblique Camera Ray",
        subtitle=f"inlier={res_w.inlier_ratio:.2f} | rms={res_w.rms_error_m*1000:.2f} mm | normal_err={err_w:.2f}° | ray_diff={res_w.angle_vs_ray_deg:.1f}°",
        pts=pts_w, res=res_w, cam_pos=cam_w, elev=22, azim=-142,
    )

    summary = {
        "wall_button": {
            "method": res_w.method,
            "normal_base": list(res_w.normal_base),
            "normal_err_deg": round(err_w, 3),
            "angle_vs_ray_deg": res_w.angle_vs_ray_deg,
            "inlier_ratio": res_w.inlier_ratio,
            "rms_mm": round(res_w.rms_error_m * 1000.0, 3),
            "num_patch_pts": res_w.num_patch_pts,
            "num_inliers": res_w.num_inliers,
            "score": res_w.score,
        }
    }

    npz_path = Path("runs/phase1_verify/02_marker_on_floor_snapshot.npz")
    if npz_path.exists():
        d = np.load(npz_path, allow_pickle=True)
        dm = d["depth_m"]
        intr = tuple(float(x) for x in d["intr"])
        T = d["T_base_cam"]
        est_t, res_t = estimate_press_target_from_rgbd_click(dm, 420, 360, intr, T, label="table_patch")
        err_t = _angle_deg(np.array(res_t.normal_base), np.array([0.0, 0.0, 1.0]))
        # 시각화용 동일 패치 점군 추출
        fx, fy, cx, cy = intr
        u0, u1, v0, v1 = 420 - 55, 420 + 56, 360 - 55, 360 + 56
        sd = dm[v0:v1:2, u0:u1:2]
        ok = np.isfinite(sd) & (sd >= 0.12) & (sd <= 2.0)
        ug, vg = np.broadcast_arrays(np.arange(u0, u1, 2)[None, :], np.arange(v0, v1, 2)[:, None])
        z = sd[ok].astype(np.float64)
        pc = np.column_stack([(ug[ok] - cx) * z / fx, (vg[ok] - cy) * z / fy, z])
        pb = pc @ T[:3, :3].T + T[:3, 3]
        patch = pb[np.linalg.norm(pb - np.asarray(res_t.point_m)[None, :], axis=1) <= 0.065]
        _plot_normal_3d(
            out_dir / "real_table_normal_3d.png",
            title="Real D435i Tabletop — Surface Normal Verification",
            subtitle=f"inlier={res_t.inlier_ratio:.2f} | rms={res_t.rms_error_m*1000:.2f} mm | tilt_from_Z={err_t:.2f}° | ray_diff={res_t.angle_vs_ray_deg:.1f}°",
            pts=patch, res=res_t, cam_pos=T[:3, 3], elev=28, azim=-130,
        )
        summary["real_table_patch"] = {
            "method": res_t.method,
            "normal_base": list(res_t.normal_base),
            "tilt_from_z_deg": round(err_t, 3),
            "angle_vs_ray_deg": res_t.angle_vs_ray_deg,
            "inlier_ratio": res_t.inlier_ratio,
            "rms_mm": round(res_t.rms_error_m * 1000.0, 3),
            "num_patch_pts": res_t.num_patch_pts,
            "num_inliers": res_t.num_inliers,
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    if "--save-viz" in sys.argv:
        print(json.dumps(generate_surface_normal_artifacts(), indent=2, ensure_ascii=False))
        raise SystemExit(0)
    raise SystemExit(pytest.main([__file__, "-v"]))
