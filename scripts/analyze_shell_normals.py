#!/usr/bin/env python3
"""단일 시점 껍데기 점군에서 `+X`/`-X` 가장자리 법선이 선택되는 원인 분석 및 한글 시각화 (읽기 전용)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial.transform import Rotation

from cobot2_perception.grasp_6dof_gpg import Gpg6DConfig, _get_self_filter, _tip_z_for_width, select_grasps_gpg_6dof
from cobot2_perception.urdf_self_filter import compute_rg2_link_transforms
from eval_gt_vs_cc_ablation import FRUIT_SCENE_SPECS, _backproject_full, _points_in_spec


def _setup_korean_font() -> None:
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ):
        if Path(path).is_file():
            fm.fontManager.addfont(path)
    reg = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if Path(reg).is_file():
        plt.rcParams["font.family"] = fm.FontProperties(fname=reg).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def _draw_rg2(ax, sf, p_grasp, quat_xyzw, open_w_m, col):
    R = Rotation.from_quat(quat_xyzw).as_matrix()
    tz = _tip_z_for_width(sf, open_w_m)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(p_grasp, dtype=np.float64) - tz * R[:, 2]
    tfs = compute_rg2_link_transforms(T, width_m=open_w_m)
    for lk, (vs, fs) in sf.get_world_meshes(tfs, padding_m=0.0).items():
        if vs.shape[0] == 0 or fs.shape[0] == 0:
            continue
        tris = vs[fs[:: max(1, len(fs) // 110)]]
        is_f = "finger" in lk
        ax.add_collection3d(Poly3DCollection(tris, facecolor=col if is_f else "#94a3b8", edgecolor="#0f172a", linewidths=0.12, alpha=0.38 if is_f else 0.16))


def main() -> int:
    _setup_korean_font()
    out_dir = Path("runs/shell_normal_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load("runs/pineapple_3d_gif/snapshot.npz", allow_pickle=True)
    pg, cg, ok = _backproject_full(d["rgb"], d["depth_m"], tuple(float(x) for x in d["intr"]), d["T_base_cam"])
    pa, ca = pg[ok], cg[ok]
    cam_pos = d["T_base_cam"][:3, 3]
    m_obj = _points_in_spec(pa, FRUIT_SCENE_SPECS["pineapple"], pad_m=0.003)
    target_pts = pa[m_obj]
    m2d = np.zeros(d["depth_m"].shape[:2], dtype=np.uint8)
    m2d[ok] = m_obj.astype(np.uint8)
    z_med = float(np.median(d["depth_m"][m2d > 0][np.isfinite(d["depth_m"][m2d > 0]) & (d["depth_m"][m2d > 0] >= 0.14)]))
    r_px = int(np.clip(round(0.004 * float(d["intr"][0]) / max(0.15, z_med)), 2, 12))
    excl = cv2.dilate(m2d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))) > 0
    scene_pts = pg[ok & (~excl)]
    scene_cols = cg[ok & (~excl)]

    obj_c = np.median(target_pts, axis=0)
    cam_ray = (obj_c - cam_pos) / np.linalg.norm(obj_c - cam_pos)
    sf = _get_self_filter(None)
    cfg = Gpg6DConfig()
    sel = select_grasps_gpg_6dof(target_pts, scene_pts, camera_pos=cam_pos, self_filter=sf, config=cfg)

    # ---- 1) 3D 시야 껍데기 + 대표 후보 3종 (#1 옆구리 -X, #3 정면, #7 옆구리 +X) ----
    cands = sel.top_candidates
    # #1, 정면 대표(#2 또는 #3), +X 방향 대표(#7 등)
    c_best = cands[0]
    c_front = next((c for c in cands if math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(c.approach_axis, cam_ray)))))) < 25.0 and abs(c.width_m - 0.060) < 0.008), cands[1])
    c_plus_x = next((c for c in cands if c.approach_axis[0] > 0.7), cands[min(6, len(cands) - 1)])

    fig = plt.figure(figsize=(10.2, 6.2), dpi=130)
    ax = fig.add_subplot(111, projection="3d")
    m_loc = np.linalg.norm(scene_pts - obj_c[None, :], axis=1) <= 0.22
    ps, cs = scene_pts[m_loc], scene_cols[m_loc]
    step = max(1, ps.shape[0] // 2600)
    ax.scatter(ps[::step, 0], ps[::step, 1], ps[::step, 2], c=cs[::step], s=3.0, alpha=0.40, depthshade=False)
    po = target_pts[:: max(1, len(target_pts) // 650)]
    ax.scatter(po[:, 0], po[:, 1], po[:, 2], c="#16a34a", s=7.0, alpha=0.58, label="가시 껍데기 점군 (뒷면 비어 있음!)")

    # 카메라 시선 방향 화살표 (알려진 자유공간)
    p_cam_dir0 = obj_c - 0.16 * cam_ray
    ax.plot([p_cam_dir0[0], obj_c[0]], [p_cam_dir0[1], obj_c[1]], [p_cam_dir0[2], obj_c[2]], color="#0f172a", lw=2.2, ls=":", label="카메라 시선 (알려진 자유공간)")
    ax.scatter([p_cam_dir0[0]], [p_cam_dir0[1]], [p_cam_dir0[2]], color="#0f172a", s=55, marker="^")

    # 3개 대표 후보 화살표 + RG2 STL
    for c, col, name in [
        (c_best, "#dc2626", f"#1 채택 (score={c_best.score:.1f}, W={c_best.width_m*1000:.1f}mm, -X 옆구리)"),
        (c_front, "#0284c7", f"정면 후보 (score={c_front.score:.1f}, W={c_front.width_m*1000:.1f}mm, 가시 자유공간)"),
        (c_plus_x, "#ea580c", f"+X 수평 후보 (score={c_plus_x.score:.1f}, W={c_plus_x.width_m*1000:.1f}mm, J3 한계 위험)"),
    ]:
        pc = np.array(c.grasp_center_m)
        za = np.array(c.approach_axis)
        p0 = pc - 0.115 * za
        ax.plot([p0[0], pc[0]], [p0[1], pc[1]], [p0[2], pc[2]], color=col, lw=3.0, label=name)
        ax.scatter([p0[0]], [p0[1]], [p0[2]], color=col, s=38, marker="o")
        ax.scatter([pc[0]], [pc[1]], [pc[2]], color=col, s=62)
        if c is c_best or c is c_plus_x:
            _draw_rg2(ax, sf, pc, c.quat_xyzw, c.open_width_m, col)

    ax.set_xlim(obj_c[0] - 0.17, obj_c[0] + 0.17)
    ax.set_ylim(obj_c[1] - 0.17, obj_c[1] + 0.17)
    ax.set_zlim(obj_c[2] - 0.13, obj_c[2] + 0.17)
    ax.set_xlabel("X (m) — 로봇 정면(+X)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.view_init(elev=30, azim=-72)
    ax.set_title("파인애플 단일 시점 껍데기 점군 — 옆구리(-X/+X) 법선이 미관측 뒷면으로 파고드는 모습", fontsize=10.6, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_dir / "01_pineapple_shell_3d.png", dpi=130)
    plt.close(fig)

    # ---- 2) 전체 상위 후보 산점도: 카메라 시선 각도 vs 파지 폭 W ----
    ang_list, w_list, sc_list, mode_list = [], [], [], []
    for c in cands:
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(c.approach_axis, cam_ray))))))
        ang_list.append(ang)
        w_list.append(c.width_m * 1000.0)
        sc_list.append(c.score)
        mode_list.append(c.antipodal_mode)

    fig, ax = plt.subplots(figsize=(9.2, 5.1), dpi=130)
    ax.axvspan(0, 45, color="#dcfce7", alpha=0.55, label="가시 자유공간 쪽 진입 (카메라 시선 ±45° 이내)")
    ax.axvspan(45, 90, color="#fee2e2", alpha=0.50, label="미관측 옆구리/껍데기 경계 진입 (실루엣 너머 미확인)")
    ax.axhline(64.0, color="#15803d", lw=1.6, ls="--", label="파인애플 몸통 실제 지름 (≈64 mm)")
    ax.axhline(42.0, color="#64748b", lw=1.3, ls=":", label="파인애플 꼭지 지름 (≈42 mm)")

    sc_p = ax.scatter(ang_list, w_list, c=sc_list, cmap="viridis", s=110, edgecolors="#0f172a", linewidths=0.9, zorder=5)
    for i, (a, w, s) in enumerate(zip(ang_list, w_list, sc_list)):
        ax.text(a + 1.1, w + 0.6, f"#{i+1} ({s:.1f})", fontsize=6.9, color="#0f172a", fontweight="bold" if i == 0 else "normal")
    cb = fig.colorbar(sc_p, ax=ax)
    cb.set_label("현재 점수 (score)", fontsize=8.5)
    ax.set_xlim(-3, 88)
    ax.set_ylim(34, 77)
    ax.set_xlabel("카메라 시선(cam_ray) 대비 접근축 각도 (°)  —  클수록 옆구리/미관측 방향", fontsize=9.0)
    ax.set_ylabel("계산된 파지 폭 W (mm)", fontsize=9.0)
    ax.set_title("파인애플 상위 10개 후보 분포 — 왜 #1(-X, 74°)과 #7(+X, 75°)이 뽑히는가?", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.92)
    ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_dir / "02_pineapple_candidates_scatter.png", dpi=130)
    plt.close(fig)

    # ---- 3) 대표 3개 후보 2D 단면도 나란히 비교 (빈 뒷면 & 껍데기 관통 시각화) ----
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6), dpi=130, sharey=True)
    for ax_c, c, title_c, col_c in [
        (axes[0], c_best, f"#1 채택 (-X 옆구리)\ncam_ang=74.1°, W={c_best.width_m*1000:.1f}mm", "#dc2626"),
        (axes[1], c_front, f"정면 후보 (가시 자유공간)\ncam_ang=10.8°, W={c_front.width_m*1000:.1f}mm", "#0284c7"),
        (axes[2], c_plus_x, f"#7 (+X 수평 경계)\ncam_ang=75.0°, W={c_plus_x.width_m*1000:.1f}mm", "#ea580c"),
    ]:
        R = Rotation.from_quat(c.quat_xyzw).as_matrix()
        pc = np.array(c.grasp_center_m)
        loc = (target_pts - pc[None, :]) @ R
        in_sl = np.abs(loc[:, 0]) <= 0.018
        ax_c.scatter(loc[in_sl, 2] * 1000.0, loc[in_sl, 1] * 1000.0, c="#16a34a", s=16, alpha=0.80, label="가시 점군 단면")
        # 비어 있는 미관측 영역 음영 (원통 실제 위치 추정 참고: obj_c 투영)
        oc_loc = R.T @ (obj_c - pc)
        # 그리퍼 닫힘 선분(W)과 중심
        hw = 0.5 * c.width_m * 1000.0
        ax_c.plot([0.0, 0.0], [-hw, hw], color=col_c, lw=3.6, label=f"닫힘 폭 {c.width_m*1000:.1f} mm")
        ax_c.scatter([0.0], [0.0], color=col_c, s=65, zorder=5)
        ax_c.axvline(0.0, color=col_c, lw=1.2, ls="--")
        # 카메라 시선 방향 화살표 (단면 내 투영)
        cr_loc = R.T @ cam_ray
        ax_c.arrow(-42.0, -40.0, cr_loc[2] * 18.0, cr_loc[1] * 18.0, head_width=3.5, color="#0f172a", lw=1.8, length_includes_head=True)
        ax_c.text(-42.0, -46.0, "카메라 시선", fontsize=6.9, color="#0f172a", fontweight="bold")
        ax_c.scatter([oc_loc[2] * 1000.0], [oc_loc[1] * 1000.0], color="#f59e0b", edgecolor="#78350f", s=60, marker="x", lw=2.0, label="점군 중앙값")
        ax_c.set_xlim(-50, 50)
        ax_c.set_ylim(-55, 55)
        ax_c.set_xlabel("접근축 z_appr (mm) — 왼쪽에서 진입", fontsize=8.3)
        ax_c.set_title(title_c, fontsize=9.4, fontweight="bold", color=col_c)
        ax_c.legend(loc="upper left", fontsize=6.6, framealpha=0.9)
        ax_c.grid(alpha=0.22)
    axes[0].set_ylabel("닫힘축 y_close (mm)", fontsize=8.5)
    fig.suptitle("같은 파인애플 단면 비교 — 옆구리(-X/#1, +X/#7)는 가시 껍데기 '초승달 끝'을 비스듬히 자르고, 정면은 대칭으로 물음", fontsize=10.6, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "03_shell_cross_section_compare.png", dpi=130)
    plt.close(fig)
    print(f"Saved 3 diagnostics to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
