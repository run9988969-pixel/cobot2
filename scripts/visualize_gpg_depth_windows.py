#!/usr/bin/env python3
"""물체별 유효 파지 깊이 구간(`d_min`, `d_star`, `d_max`, `limiter`) 및 RG2 패드/공동 시각화.

실측 Gazebo 스냅샷 6종(`pineapple`, `banana`, `apple`, `orange`, `watermelon_slice`, `smartphone`)과
기준 원통 2종(`thin_can_24mm`, `thick_can_76mm`) 각각에 대해 개별 원본 해상도 PNG를 `runs/gpg_v3_depth_verify/`에 저장한다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import cv2
import matplotlib.patches as mpatches
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial.transform import Rotation

from cobot2_perception.grasp_6dof_gpg import (
    Gpg6DConfig,
    ScenePlane,
    _build_local_axes,
    _check_scene_stl_collision,
    _jaw_slice_at_depth,
    _normalize,
    _tip_z_for_width,
    _voxel_downsample,
    estimate_normals_and_darboux,
    extract_scene_planes,
    measure_rg2_flat_pad_depth_m,
    select_grasps_gpg_6dof,
)
from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter, compute_rg2_link_transforms
from eval_gt_vs_cc_ablation import FRUIT_SCENE_SPECS, _backproject_full, _points_in_spec


STATUS_COLORS = {
    "valid": "#22c55e",
    "valid_cavity": "#3b82f6",
    "plane_collision_grasp": "#f97316",
    "plane_collision_pregrasp": "#fb923c",
    "scene_collision_grasp": "#ef4444",
    "scene_collision_pregrasp": "#f87171",
    "palm_object_collision": "#a855f7",
    "finger_object_collision": "#ec4899",
    "no_jaw_contact": "#cbd5e1",
    "width_out_of_range": "#94a3b8",
}

STATUS_LABELS = {
    "valid": "Valid (on flat pad)",
    "valid_cavity": "No collision, PAST flat pad (cavity slip risk)",
    "plane_collision_grasp": "Plane collision (grasp)",
    "plane_collision_pregrasp": "Plane collision (pregrasp)",
    "scene_collision_grasp": "Scene collision (grasp)",
    "scene_collision_pregrasp": "Scene collision (pregrasp)",
    "palm_object_collision": "Palm/knuckle hits target",
    "finger_object_collision": "Open finger hits target",
    "no_jaw_contact": "No jaw contact",
    "width_out_of_range": "Width out of range",
}


def _sample_can_scene(radius_m: float, height_m: float = 0.115):
    """바닥 평면(Z=0) 위에 세워진 단일 시점 기준 원통(얇은 캔/굵은 캔) 합성 씬."""
    th = np.linspace(-math.pi * 0.56, math.pi * 0.56, 44)
    zs = np.linspace(0.002, height_m, 22)
    tt, zz = np.meshgrid(th, zs)
    xs = radius_m * np.sin(tt).ravel()
    ys = -radius_m * np.cos(tt).ravel()
    obj = np.column_stack([xs, ys, zz.ravel()])

    px = np.arange(-0.18, 0.181, 0.012)
    py = np.arange(-0.18, 0.181, 0.012)
    uu, vv = np.meshgrid(px, py)
    plane = np.column_stack([uu.ravel(), vv.ravel(), np.zeros(uu.size)])
    # 원통 바로 밑 footprint 제거
    keep = (uu.ravel() ** 2 + vv.ravel() ** 2) > (radius_m * 0.95) ** 2
    plane = plane[keep]
    cam = np.array([0.0, -0.36, 0.11], dtype=np.float64)
    cols_obj = np.tile(np.array([[0.15, 0.55, 0.85]]), (obj.shape[0], 1))
    cols_sc = np.tile(np.array([[0.78, 0.78, 0.80]]), (plane.shape[0], 1))
    return obj, plane, cols_obj, cols_sc, cam


def _sweep_depth_statuses(
    pts: np.ndarray,
    p_entry: np.ndarray,
    z_appr: np.ndarray,
    x_orth: np.ndarray,
    y_close: np.ndarray,
    scene_pts: np.ndarray,
    scene_planes: List[ScenePlane],
    sf: UrdfMeshSelfFilter,
    cfg: Gpg6DConfig,
    pad_depth_m: float,
    depths_mm: np.ndarray,
) -> List[str]:
    R_grasp = np.column_stack([x_orth, y_close, z_appr])
    # 45mm까지 공동 구간까지 관측하기 위해 스윕 전용으로 jaw_back_z_m를 넉넉히 허용
    probe_cfg = Gpg6DConfig(**{**cfg.__dict__, "jaw_back_z_m": 0.050})
    statuses: List[str] = []
    for d_mm in depths_mm:
        d_m = float(d_mm) / 1000.0
        p_init = p_entry + d_m * z_appr
        in_jaw, p_jaw, width_m, err = _jaw_slice_at_depth(pts, p_init, R_grasp, y_close, probe_cfg)
        if err is not None or in_jaw is None or p_jaw is None:
            statuses.append(err or "no_jaw_contact")
            continue
        ys = np.sort(p_jaw[:, 1])
        k = ys.size
        mid_y = 0.5 * (float(ys[int(0.03 * (k - 1))]) + float(ys[int(0.97 * (k - 1))]))
        p_grasp = p_init + mid_y * y_close
        open_w = max(width_m + 0.008, min(0.095, max(0.025, width_m + 0.022)))
        stl_err, _, _ = _check_scene_stl_collision(
            sf, p_grasp, R_grasp, open_w, scene_pts, None, scene_planes, pts, probe_cfg
        )
        if stl_err is not None:
            statuses.append(stl_err)
        elif d_m <= pad_depth_m + 1e-4:
            statuses.append("valid")
        else:
            statuses.append("valid_cavity")
    return statuses


def _pick_representative_ray(
    pts: np.ndarray,
    normals: np.ndarray,
    scene_pts: np.ndarray,
    scene_planes: List[ScenePlane],
    cam_pos: np.ndarray,
    sf: UrdfMeshSelfFilter,
    cfg: Gpg6DConfig,
    best_cand,
    pad_depth_m: float,
):
    """성공 케이스는 채택된 best ray, 실패 케이스(smartphone)는 가장 유리한 근접 실패 ray를 반환."""
    if best_cand is not None:
        p_s = np.array(best_cand.seed_m, dtype=np.float64)
        z_appr = _normalize(np.array(best_cand.approach_axis, dtype=np.float64))
        y_close = _normalize(np.array(best_cand.closing_axis, dtype=np.float64))
        assert z_appr is not None and y_close is not None
        x_orth = _normalize(np.cross(y_close, z_appr))
        assert x_orth is not None
        rel = pts - p_s[None, :]
        d_appr = rel @ z_appr
        r_perp = np.linalg.norm(rel - d_appr[:, None] * z_appr[None, :], axis=1)
        d_ray = d_appr[r_perp <= float(cfg.ray_radius_m)]
        d_entry = float(np.percentile(d_ray, 5.0)) if d_ray.size >= 4 else 0.0
        p_entry = p_s + d_entry * z_appr
        p_grasp = np.array(best_cand.grasp_center_m, dtype=np.float64)
        return p_s, p_entry, p_grasp, x_orth, y_close, z_appr, best_cand.width_m, best_cand.open_width_m, best_cand.quat_xyzw, best_cand.source

    # 실패 케이스: 물체 중앙에서 카메라 시선(-view_ray) 또는 상면 법선 방향으로 대표 단면 선택
    obj_c = np.median(pts, axis=0)
    z_appr = _normalize(obj_c - cam_pos)
    assert z_appr is not None
    _, t1s, _ = estimate_normals_and_darboux(pts, knn=cfg.normal_knn, camera_pos=cam_pos)
    x_orth, y_close = _build_local_axes(z_appr, t1s[int(np.argmin(np.linalg.norm(pts - obj_c, axis=1)))], 0.0)
    # 얇은 변 방향(폭 최소)을 y_close로 맞춤
    best_w = 1e9
    best_axes = (x_orth, y_close)
    for r_deg in cfg.roll_angles_deg:
        xo, yc = _build_local_axes(z_appr, t1s[0], r_deg)
        ys = (pts - obj_c[None, :]) @ yc
        w = float(np.percentile(ys, 97) - np.percentile(ys, 3))
        if w < best_w:
            best_w = w
            best_axes = (xo, yc)
    x_orth, y_close = best_axes
    rel = pts - obj_c[None, :]
    d_appr = rel @ z_appr
    r_perp = np.linalg.norm(rel - d_appr[:, None] * z_appr[None, :], axis=1)
    d_ray = d_appr[r_perp <= float(cfg.ray_radius_m)]
    d_entry = float(np.percentile(d_ray, 5.0)) if d_ray.size >= 4 else float(np.min(d_appr))
    p_entry = obj_c + d_entry * z_appr
    p_grasp = p_entry + 0.010 * z_appr
    R = np.column_stack([x_orth, y_close, z_appr])
    quat = tuple(float(v) for v in Rotation.from_matrix(R).as_quat())
    open_w = max(best_w + 0.008, min(0.095, max(0.025, best_w + 0.022)))
    return obj_c, p_entry, p_grasp, x_orth, y_close, z_appr, best_w, open_w, quat, "view_ray (refused)"


def _render_depth_profile(
    obj_name: str,
    pts_obj: np.ndarray,
    scene_pts: np.ndarray,
    scene_planes: List[ScenePlane],
    p_entry: np.ndarray,
    p_grasp: np.ndarray,
    x_orth: np.ndarray,
    y_close: np.ndarray,
    z_appr: np.ndarray,
    width_m: float,
    open_w_m: float,
    pad_depth_m: float,
    best_cand,
    v1_d_mm: Optional[float],
    v2_d_mm: Optional[float],
    statuses: List[str],
    depths_mm: np.ndarray,
    sf: UrdfMeshSelfFilter,
    out_png: Path,
):
    R = np.column_stack([x_orth, y_close, z_appr])
    # y축은 파지 중심 기준으로 정렬
    center_y = float(np.dot(p_grasp - p_entry, y_close))
    p_ref = p_entry + center_y * y_close
    loc_obj = (pts_obj - p_ref[None, :]) @ R
    in_slice = np.abs(loc_obj[:, 0]) <= 0.018
    po_y = loc_obj[in_slice, 1] * 1000.0
    po_d = loc_obj[in_slice, 2] * 1000.0

    loc_sc = (scene_pts - p_ref[None, :]) @ R if scene_pts.shape[0] > 0 else np.empty((0, 3))
    sc_slice = (np.abs(loc_sc[:, 0]) <= 0.022) & (np.abs(loc_sc[:, 1]) <= 0.085) & (loc_sc[:, 2] >= -0.020) & (loc_sc[:, 2] <= 0.065)
    ps_y = loc_sc[sc_slice, 1] * 1000.0
    ps_d = loc_sc[sc_slice, 2] * 1000.0

    # RG2 inner finger 윤곽선(d_star 기준 배치, 없으면 10mm 기준 배치)
    d_star_mm = (best_cand.insert_depth_m * 1000.0) if best_cand is not None else 10.0
    d_min_mm = (best_cand.d_valid_min_m * 1000.0) if best_cand is not None else 8.0
    d_max_mm = (best_cand.d_valid_max_m * 1000.0) if best_cand is not None else 0.0
    limiter = best_cand.d_max_limiter if best_cand is not None else "plane_collision_before_dmin"
    pad_mm = pad_depth_m * 1000.0
    w_mm = width_m * 1000.0
    half_w_mm = 0.5 * w_mm

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.4, 6.8), dpi=130, gridspec_kw={"height_ratios": [3.2, 1.35]}
    )

    # Top panel: (depth d along z_appr, lateral y_close) side cross-section
    ax1.axvspan(pad_mm, 52.0, color="#fee2e2", alpha=0.55, zorder=0, label="RG2 flared cavity (>29.8 mm, slip risk)")
    if best_cand is not None:
        ax1.axvspan(d_min_mm, d_max_mm, color="#bbf7d0", alpha=0.55, zorder=1, label=f"Valid window [{d_min_mm:.1f}, {d_max_mm:.1f}] mm")
    else:
        ax1.axvspan(0.0, 8.0, color="#fecaca", alpha=0.45, zorder=1, label="No valid depth (collides before d_min=8 mm)")

    # 실제 RG2 열린 손가락 프로파일을 d_star 위치에 배치해서 안쪽 패드 & 공동을 직접 그림
    tip_z = _tip_z_for_width(sf, open_w_m)
    T_g = np.eye(4, dtype=np.float64)
    T_g[:3, 3] = np.array([0.0, 0.0, (d_star_mm / 1000.0) - tip_z])
    tfs_g = compute_rg2_link_transforms(T_g, width_m=open_w_m)
    m_g = sf.get_world_meshes(tfs_g, padding_m=0.0)
    for lk, col in [("rg2_left_inner_finger", "#0284c7"), ("rg2_right_inner_finger", "#0284c7")]:
        vs = m_g[lk][0]
        ax1.scatter(vs[:, 2] * 1000.0, vs[:, 1] * 1000.0, c=col, s=5.0, alpha=0.35, zorder=2)
    ik_vs = np.vstack([m_g["rg2_left_inner_knuckle"][0], m_g["rg2_right_inner_knuckle"][0]])
    ax1.scatter(ik_vs[:, 2] * 1000.0, ik_vs[:, 1] * 1000.0, c="#475569", s=4.0, alpha=0.30, zorder=2)

    if ps_d.size > 0:
        ax1.scatter(ps_d, ps_y, c="#94a3b8", s=8, alpha=0.55, label="scene_cloud slice", zorder=2)
    if po_d.size > 0:
        ax1.scatter(po_d, po_y, c="#16a34a", s=16, alpha=0.82, edgecolors="#064e3b", linewidths=0.25, label="target_cloud slice", zorder=4)

    # RANSAC 지지면 평면 단면선 표시
    for pl in scene_planes:
        n_loc = R.T @ pl.normal
        p_loc = R.T @ (pl.point - p_ref)
        if abs(n_loc[1]) > 0.15 or abs(n_loc[2]) > 0.15:
            # n_loc[1]*y + n_loc[2]*d = dot(n_loc, p_loc)
            rhs = float(n_loc[1] * p_loc[1] + n_loc[2] * p_loc[2])
            if abs(n_loc[1]) >= abs(n_loc[2]):
                ds = np.linspace(-0.015, 0.055, 40)
                ys = (rhs - n_loc[2] * ds) / n_loc[1]
            else:
                ys = np.linspace(-0.075, 0.075, 40)
                ds = (rhs - n_loc[1] * ys) / n_loc[2]
            ax1.plot(ds * 1000.0, ys * 1000.0, "--", color="#ea580c", lw=1.7, alpha=0.9, label="RANSAC plane", zorder=3)

    # 깊이 기준선
    ax1.axvline(0.0, color="#0f172a", lw=1.0, ls=":")
    ax1.text(0.4, 61, "p_entry\n(0 mm)", fontsize=6.5, color="#0f172a", va="top")
    ax1.axvline(8.0, color="#64748b", lw=1.2, ls="--")
    ax1.text(8.4, 61, "d_min\n(8 mm)", fontsize=6.5, color="#475569", va="top")
    ax1.axvline(pad_mm, color="#b91c1c", lw=1.6, ls="--")
    ax1.text(pad_mm + 0.5, 61, f"RG2 pad\n({pad_mm:.1f})", fontsize=6.5, color="#b91c1c", va="top")
    ax1.axvline(31.4, color="#334155", lw=1.1, ls="-.")
    ax1.axvline(half_w_mm, color="#0284c7", lw=1.5, ls=":")
    ax1.text(min(48.0, half_w_mm + 0.5), -61, f"W/2={half_w_mm:.1f}", fontsize=6.5, color="#0369a1", va="bottom")

    if best_cand is not None:
        ax1.axvline(d_star_mm, color="#15803d", lw=2.4, zorder=5)
        ax1.plot([d_star_mm, d_star_mm], [-half_w_mm, half_w_mm], color="#15803d", lw=3.0, zorder=5)
        ax1.scatter([d_star_mm], [0.0], color="#dc2626", s=65, zorder=6, label=f"v3 chosen d*={d_star_mm:.1f} mm (W={w_mm:.1f})")
    else:
        ax1.text(24.0, 0.0, "SAFE REFUSAL\nneeds_nbv=True", color="#b91c1c", fontsize=11, fontweight="bold", ha="center", va="center", bbox=dict(facecolor="white", alpha=0.88, edgecolor="#ef4444"))

    ax1.set_xlim(-12, 50)
    ax1.set_ylim(-65, 65)
    ax1.set_xlabel("Depth from surface entry p_entry along +z_appr (mm)")
    ax1.set_ylabel("Closing axis y_close (mm)")
    status_tag = f"OK | d*={d_star_mm:.1f} mm | limiter={limiter} | reaches_center={best_cand.reaches_center}" if best_cand is not None else f"REFUSED | {limiter}"
    ax1.set_title(f"{obj_name} — Effective Depth Window & RG2 STL Cross-Section\n{status_tag}", fontsize=9.8, fontweight="bold")
    handles, labels = ax1.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax1.legend(uniq.values(), uniq.keys(), loc="upper left", fontsize=6.8, framealpha=0.9)
    ax1.grid(alpha=0.22)

    # Bottom panel: 0..46 mm depth sweep status timeline
    for i, d_mm in enumerate(depths_mm):
        st = statuses[i]
        ax2.barh(0.0, 1.0, left=float(d_mm) - 0.5, height=0.58, color=STATUS_COLORS.get(st, "#cbd5e1"), edgecolor="white", linewidth=0.25)
    ax2.axvline(pad_mm, color="#b91c1c", lw=1.6, ls="--")
    ax2.axvline(8.0, color="#64748b", lw=1.2, ls="--")
    if v1_d_mm is not None:
        ax2.scatter([v1_d_mm], [0.46], marker="v", s=55, color="#111827", label=f"v1 ({v1_d_mm:.1f} mm)")
    if v2_d_mm is not None:
        ax2.scatter([v2_d_mm], [-0.46], marker="^", s=55, color="#f59e0b", edgecolor="#78350f", label=f"v2.1 ({v2_d_mm:.1f} mm)")
    if best_cand is not None:
        ax2.scatter([d_star_mm], [0.0], marker="D", s=65, color="#ffffff", edgecolor="#14532d", linewidths=1.8, zorder=5, label=f"v3 d* ({d_star_mm:.1f} mm)")
    ax2.set_xlim(-1, 47)
    ax2.set_ylim(-0.78, 0.78)
    ax2.set_yticks([])
    ax2.set_xlabel("Sweep depth along +z_appr (mm) — exact constraint status at each 1 mm step")
    used_st = list(dict.fromkeys(statuses))
    st_patches = [mpatches.Patch(color=STATUS_COLORS.get(s, "#cbd5e1"), label=STATUS_LABELS.get(s, s)) for s in used_st]
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(st_patches + h2, [p.get_label() for p in st_patches] + l2, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=3, fontsize=6.6, frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _render_3d_pose(
    obj_name: str,
    pts_scene: np.ndarray,
    cols_scene: np.ndarray,
    pts_obj: np.ndarray,
    p_grasp: np.ndarray,
    quat_xyzw,
    open_w_m: float,
    z_appr: np.ndarray,
    y_close: np.ndarray,
    width_m: float,
    best_cand,
    sf: UrdfMeshSelfFilter,
    out_png: Path,
):
    fig = plt.figure(figsize=(6.8, 5.4), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    m_loc = np.linalg.norm(pts_scene - p_grasp[None, :], axis=1) <= 0.24
    ps, cs = pts_scene[m_loc], cols_scene[m_loc]
    if ps.shape[0] > 3800:
        step = max(1, ps.shape[0] // 3800)
        ps, cs = ps[::step], cs[::step]
    ax.scatter(ps[:, 0], ps[:, 1], ps[:, 2], c=cs, s=3.0, alpha=0.50, depthshade=False)
    po = pts_obj[:: max(1, len(pts_obj) // 550)]
    ax.scatter(po[:, 0], po[:, 1], po[:, 2], c="#22c55e", s=7.0, alpha=0.62)

    p0 = p_grasp - 0.105 * z_appr
    col_line = "#dc2626" if best_cand is not None else "#f97316"
    lbl = f"v3 d*={best_cand.insert_depth_m*1000:.1f}mm W={best_cand.width_m*1000:.1f}mm ({best_cand.source})" if best_cand is not None else "REFUSED (needs_nbv=True)"
    ax.plot([p0[0], p_grasp[0]], [p0[1], p_grasp[1]], [p0[2], p_grasp[2]], color=col_line, lw=3.0, label=lbl)
    hw = 0.5 * width_m
    ax.plot(
        [p_grasp[0] - hw * y_close[0], p_grasp[0] + hw * y_close[0]],
        [p_grasp[1] - hw * y_close[1], p_grasp[1] + hw * y_close[1]],
        [p_grasp[2] - hw * y_close[2], p_grasp[2] + hw * y_close[2]],
        color="#10b981", lw=4.0,
    )
    ax.scatter([p_grasp[0]], [p_grasp[1]], [p_grasp[2]], color=col_line, s=55)

    R = Rotation.from_quat(quat_xyzw).as_matrix()
    tip_z = _tip_z_for_width(sf, open_w_m)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p_grasp - tip_z * R[:, 2]
    tfs = compute_rg2_link_transforms(T, width_m=open_w_m)
    for lname, (verts, faces) in sf.get_world_meshes(tfs, padding_m=0.0).items():
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            continue
        tris = verts[faces[:: max(1, len(faces) // 160)]]
        fc = ("#0284c7" if best_cand is not None else "#fb923c") if "finger" in lname else "#94a3b8"
        ax.add_collection3d(Poly3DCollection(tris, facecolor=fc, edgecolor="#0f172a", linewidths=0.15, alpha=0.35 if best_cand is not None else 0.22))

    r = 0.16
    ax.set_xlim(p_grasp[0] - r, p_grasp[0] + r)
    ax.set_ylim(p_grasp[1] - r, p_grasp[1] + r)
    ax.set_zlim(p_grasp[2] - r + 0.02, p_grasp[2] + r + 0.02)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.view_init(elev=22, azim=-115 if "can" in obj_name else -65)
    ax.set_title(f"{obj_name} — 3D Pose & RG2 STL ({'OK' if best_cand else 'REFUSED'})", fontsize=9.6, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main() -> int:
    out_dir = Path("runs/gpg_v3_depth_verify")
    out_dir.mkdir(parents=True, exist_ok=True)
    sf = UrdfMeshSelfFilter.from_rg2_urdf()
    pad_depth_m = measure_rg2_flat_pad_depth_m(sf)
    cfg = Gpg6DConfig()
    depths_mm = np.arange(0.0, 47.0, 1.0)

    v1_map: Dict[str, Optional[float]] = {}
    v2_map: Dict[str, Optional[float]] = {}
    p_v1 = Path("runs/gpg_vs_cone_ablation/summary.json")
    p_v2 = Path("runs/gpg_v2_verify/summary.json")
    if p_v1.is_file():
        for r in json.loads(p_v1.read_text(encoding="utf-8")):
            v1_map[r["object"]] = r["gpg"].get("d_mm") if r["gpg"].get("ok") else None
    if p_v2.is_file():
        for r in json.loads(p_v2.read_text(encoding="utf-8")):
            v2_map[r["object"]] = r.get("d_mm") if r.get("ok") else None

    cases = []
    # 1) 실측 Gazebo 스냅샷 6종
    groups = [
        ("runs/pineapple_3d_gif/snapshot.npz", ["pineapple", "banana", "apple"]),
        ("runs/table_objects_snapshot/snapshot.npz", ["orange", "watermelon_slice", "smartphone"]),
    ]
    for npz_p, objs in groups:
        d = np.load(npz_p, allow_pickle=True)
        rgb, depth_m = d["rgb"], d["depth_m"]
        intr = tuple(float(x) for x in d["intr"])
        T_bc = d["T_base_cam"]
        cam_pos = T_bc[:3, 3]
        pg, cg, ok = _backproject_full(rgb, depth_m, intr, T_bc)
        pa, ca = pg[ok], cg[ok]
        for obj in objs:
            m_obj = _points_in_spec(pa, FRUIT_SCENE_SPECS[obj], pad_m=0.003)
            target_pts = pa[m_obj]
            m_2d = np.zeros(depth_m.shape[:2], dtype=np.uint8)
            m_2d[ok] = m_obj.astype(np.uint8)
            d_m = depth_m[m_2d > 0]
            z_med = float(np.median(d_m[np.isfinite(d_m) & (d_m >= 0.14)]))
            r_px = int(np.clip(round(0.004 * intr[0] / max(0.15, z_med)), 2, 12))
            excl_2d = cv2.dilate(m_2d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))) > 0
            m_sc = ok & (~excl_2d)
            cases.append((obj, "gazebo_snapshot", target_pts, pg[m_sc], cg[m_sc], cam_pos))

    # 2) 합성 기준 원통 2종 (얇은 캔 Ø24mm / 굵은 캔 Ø76mm)
    for cname, rad in [("thin_can_24mm", 0.012), ("thick_can_76mm", 0.038)]:
        obj, sc, _, csc, cam = _sample_can_scene(rad)
        cases.append((cname, "synthetic_ref", obj, sc, csc, cam))

    rows: List[dict] = []
    print(f"RG2 STL measured flat pad depth = {pad_depth_m*1000:.2f} mm")
    for obj, origin, pts_obj, pts_scene, cols_scene, cam_pos in cases:
        t0 = time.perf_counter()
        sel = select_grasps_gpg_6dof(pts_obj, pts_scene, camera_pos=cam_pos, self_filter=sf, config=cfg)
        t_ms = (time.perf_counter() - t0) * 1000.0

        pts_eval = _voxel_downsample(pts_obj, cfg.voxel_size_m)
        if pts_eval.shape[0] > cfg.max_target_eval_pts:
            pts_eval = pts_eval[:: max(1, pts_eval.shape[0] // cfg.max_target_eval_pts)]
        obj_c = np.median(pts_eval, axis=0)
        sc_near = pts_scene[np.linalg.norm(pts_scene - obj_c[None, :], axis=1) <= cfg.max_scene_radius_m]
        sc_ds = _voxel_downsample(sc_near, cfg.scene_voxel_m)
        planes = extract_scene_planes(
            sc_ds, obj_c, max_planes=cfg.plane_max_count, inlier_dist_m=cfg.plane_inlier_dist_m,
            min_inliers=cfg.plane_min_inliers, min_ratio=cfg.plane_min_ratio, iters=cfg.plane_ransac_iters,
        )
        normals, _, _ = estimate_normals_and_darboux(pts_eval, knn=cfg.normal_knn, camera_pos=cam_pos)
        _, p_entry, p_grasp, x_orth, y_close, z_appr, w_m, open_w, quat, src = _pick_representative_ray(
            pts_eval, normals, sc_ds, planes, cam_pos, sf, cfg, sel.best, pad_depth_m
        )
        statuses = _sweep_depth_statuses(
            pts_eval, p_entry, z_appr, x_orth, y_close, sc_ds, planes, sf, cfg, pad_depth_m, depths_mm
        )

        obj_dir = out_dir / obj
        obj_dir.mkdir(parents=True, exist_ok=True)
        _render_depth_profile(
            obj, pts_eval, sc_ds, planes, p_entry, p_grasp, x_orth, y_close, z_appr,
            w_m, open_w, pad_depth_m, sel.best, v1_map.get(obj), v2_map.get(obj),
            statuses, depths_mm, sf, obj_dir / "01_effective_depth_profile.png",
        )
        _render_3d_pose(
            obj, pts_scene, cols_scene, pts_eval, p_grasp, quat, open_w, z_appr, y_close, w_m,
            sel.best, sf, obj_dir / "02_3d_grasp_pose.png",
        )

        b = sel.best
        row = {
            "object": obj,
            "origin": origin,
            "t_ms": round(t_ms, 1),
            "ok": b is not None,
            "passed": sel.passed_count,
            "total": sel.total_evaluated,
            "rejected": sel.rejected_reasons,
            "source": b.source if b else None,
            "mode": b.antipodal_mode if b else None,
            "W_mm": round(b.width_m * 1000.0, 1) if b else round(w_m * 1000.0, 1),
            "W_half_mm": round(0.5 * (b.width_m if b else w_m) * 1000.0, 1),
            "insert_d_mm": round(b.insert_depth_m * 1000.0, 1) if b else None,
            "grip_d_mm": round(b.grip_dist_m * 1000.0, 1) if b else None,
            "d_min_mm": round(b.d_valid_min_m * 1000.0, 1) if b else 8.0,
            "d_max_mm": round(b.d_valid_max_m * 1000.0, 1) if b else None,
            "limiter": b.d_max_limiter if b else "plane_collision_before_dmin",
            "reaches_center": b.reaches_center if b else False,
            "score": b.score if b else None,
            "parts": b.parts if b else None,
            "v1_d_mm": v1_map.get(obj),
            "v2_d_mm": v2_map.get(obj),
            "sweep_valid_mm": [float(d) for d, s in zip(depths_mm, statuses) if s == "valid"],
            "sweep_cavity_mm": [float(d) for d, s in zip(depths_mm, statuses) if s == "valid_cavity"],
        }
        rows.append(row)
        print(
            f"{obj:18s} | {origin:15s} | ok={str(row['ok']):5s} | {t_ms:6.1f}ms | "
            f"W={row['W_mm']:4.1f} (W/2={row['W_half_mm']:4.1f}) | "
            f"d*={str(row['insert_d_mm']):>4s} | win=[{row['d_min_mm']:.1f}, {str(row['d_max_mm']):>4s}] | "
            f"lim={row['limiter']:24s} | center={str(row['reaches_center']):5s} | score={row['score']}"
        )

    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    # 보조 인덱스 요약 차트: 8개 케이스 유효 깊이 구간 비교
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=130)
    y_pos = np.arange(len(rows))[::-1]
    ax.axvspan(pad_depth_m * 1000.0, 46.0, color="#fee2e2", alpha=0.55, label="RG2 flared cavity (>29.8 mm)")
    ax.axvline(pad_depth_m * 1000.0, color="#b91c1c", lw=1.6, ls="--", label=f"RG2 flat pad ({pad_depth_m*1000:.1f} mm)")
    ax.axvline(8.0, color="#64748b", lw=1.2, ls="--", label="d_min (8.0 mm)")

    for yi, r in zip(y_pos, rows):
        if r["ok"]:
            ax.barh(yi, r["d_max_mm"] - r["d_min_mm"], left=r["d_min_mm"], height=0.45, color="#86efac", edgecolor="#15803d", linewidth=1.0)
            ax.scatter([r["insert_d_mm"]], [yi], color="#15803d", s=75, zorder=5, marker="D")
            ax.text(r["d_max_mm"] + 0.6, yi, f"d*={r['insert_d_mm']:.1f} ({r['limiter']})", va="center", fontsize=7.4, color="#0f172a")
        else:
            ax.text(9.0, yi, "REFUSED (needs_nbv=True)", va="center", fontsize=7.8, color="#b91c1c", fontweight="bold")
        ax.scatter([min(45.0, r["W_half_mm"])], [yi], color="#0284c7", s=45, zorder=6, marker="|")
        if r["v1_d_mm"] is not None:
            ax.scatter([r["v1_d_mm"]], [yi + 0.23], color="#111827", s=26, marker="v", zorder=5)
        if r["v2_d_mm"] is not None:
            ax.scatter([r["v2_d_mm"]], [yi - 0.23], color="#f59e0b", edgecolor="#78350f", s=26, marker="^", zorder=5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['object']}\n(W={r['W_mm']:.0f}mm)" for r in rows], fontsize=8.0)
    ax.set_xlim(0, 46)
    ax.set_xlabel("Insertion depth from p_entry (mm)")
    ax.set_title("Per-Object Valid Depth Windows — RG2 STL Flat Pad + Push-Until-Collision + W/2 Centering", fontsize=10.2, fontweight="bold")
    leg_extra = [
        mpatches.Patch(color="#86efac", label="Valid window [d_min, d_max]"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#15803d", markersize=7, label="v3 chosen d*"),
        plt.Line2D([0], [0], marker="|", color="#0284c7", markersize=10, linestyle="None", label="Object center W/2"),
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor="#111827", markersize=6, label="v1 fixed depth"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#f59e0b", markeredgecolor="#78350f", markersize=6, label="v2.1 0.85×obs_depth"),
    ]
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + leg_extra, l + [e.get_label() for e in leg_extra], loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=7.0, frameon=False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "00_depth_windows_summary.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
