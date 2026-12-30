#!/usr/bin/env python3
"""Exp 02 Before/After Archive: 2D Binary Connected Components vs 3D Depth-Discontinuity Graph Segmentation.

Reproduces and quantifies the foreground/background occlusion-merge failure (e.g. clicking `medicine_bottle`
visually overlapping `switch_panel` behind it) and verifies 3D depth-edge-aware graph segmentation (`14 mm` cliff cut)
with per-case individual Korean PNGs + presentation comparison slide + JSON metrics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from .experiment_viz import _setup_matplotlib_style
from .grasp_math import (
    estimate_grasp_from_rgbd_click,
    render_grasp_overlay,
)


def _raycast_synthetic_scene(
    objects: List[Dict[str, Any]],
    *,
    T_base_cam: np.ndarray,
    intrinsics: Tuple[float, float, float, float] = (554.25, 554.25, 320.0, 240.0),
    img_wh: Tuple[int, int] = (640, 480),
    floor_z_m: float = 0.099,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic pinhole Z-buffer raycaster producing realistic `(rgb, depth_m, obj_id_map)` for occlusion tests."""
    w, h = img_wh
    fx, fy, cx, cy = intrinsics
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    R_bc = T_base_cam[:3, :3]
    o_b = T_base_cam[:3, 3]

    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    norms = np.linalg.norm(dirs_c, axis=-1, keepdims=True)
    rays_c = dirs_c / norms
    rays_b = rays_c @ R_bc.T  # (H, W, 3) unit ray directions in base_link

    # Intersect tabletop plane Z = floor_z_m
    rz = np.where(np.abs(rays_b[:, :, 2]) > 1e-7, rays_b[:, :, 2], -1e-7)
    t_floor = (floor_z_m - o_b[2]) / rz
    best_t = np.where(t_floor > 0.10, t_floor, np.inf)
    rgb = np.full((h, w, 3), (226, 212, 188), dtype=np.uint8)
    obj_id = np.zeros((h, w), dtype=np.int32)

    for idx, obj in enumerate(objects, start=1):
        kind = obj["kind"]
        col = tuple(int(c) for c in obj["color"])
        z0 = float(obj.get("z_min", floor_z_m))
        z1 = float(obj["z_max"])

        if kind == "cylinder":
            cx_m, cy_m = float(obj["center_xy"][0]), float(obj["center_xy"][1])
            rad = float(obj["radius"])
            # Top cap disk at z = z1
            t_top = (z1 - o_b[2]) / rz
            px = o_b[0] + t_top * rays_b[:, :, 0]
            py = o_b[1] + t_top * rays_b[:, :, 1]
            hit_top = (t_top > 0.10) & ((px - cx_m) ** 2 + (py - cy_m) ** 2 <= rad ** 2) & (t_top < best_t)
            best_t = np.where(hit_top, t_top, best_t)
            obj_id = np.where(hit_top, idx, obj_id)
            top_col = tuple(int(c) for c in obj.get("top_color", col))
            for ch in range(3):
                rgb[:, :, ch] = np.where(hit_top, top_col[ch], rgb[:, :, ch])

            # Side wall quadratic in XY
            ox, oy = o_b[0] - cx_m, o_b[1] - cy_m
            dx, dy = rays_b[:, :, 0], rays_b[:, :, 1]
            a = dx * dx + dy * dy
            b_q = 2.0 * (ox * dx + oy * dy)
            c_q = ox * ox + oy * oy - rad * rad
            disc = b_q * b_q - 4.0 * a * c_q
            valid_q = (disc >= 0.0) & (a > 1e-9)
            sq = np.sqrt(np.maximum(0.0, disc))
            t_side = np.where(valid_q, (-b_q - sq) / np.maximum(1e-9, 2.0 * a), np.inf)
            pz = o_b[2] + t_side * rays_b[:, :, 2]
            hit_side = valid_q & (t_side > 0.10) & (pz >= z0) & (pz <= z1) & (t_side < best_t)
            best_t = np.where(hit_side, t_side, best_t)
            obj_id = np.where(hit_side, idx, obj_id)
            for ch in range(3):
                rgb[:, :, ch] = np.where(hit_side, col[ch], rgb[:, :, ch])

        elif kind == "box":
            bx, by = float(obj["center_xy"][0]), float(obj["center_xy"][1])
            hx, hy = float(obj["size_xy"][0]) * 0.5, float(obj["size_xy"][1]) * 0.5
            yaw_r = math.radians(float(obj.get("yaw_deg", 0.0)))
            cs, sn = math.cos(-yaw_r), math.sin(-yaw_r)
            # Transform ray origin and dir into box-local XY + base Z
            ox_l = cs * (o_b[0] - bx) - sn * (o_b[1] - by)
            oy_l = sn * (o_b[0] - bx) + cs * (o_b[1] - by)
            oz_l = o_b[2]
            dx_l = cs * rays_b[:, :, 0] - sn * rays_b[:, :, 1]
            dy_l = sn * rays_b[:, :, 0] + cs * rays_b[:, :, 1]
            dz_l = rays_b[:, :, 2]

            def _slab(o_s, d_s, lo, hi):
                inv = np.where(np.abs(d_s) > 1e-8, 1.0 / np.where(np.abs(d_s) > 1e-8, d_s, 1.0), 1e8)
                t1 = (lo - o_s) * inv
                t2 = (hi - o_s) * inv
                return np.minimum(t1, t2), np.maximum(t1, t2)

            tx0, tx1 = _slab(ox_l, dx_l, -hx, hx)
            ty0, ty1 = _slab(oy_l, dy_l, -hy, hy)
            # Optional sloped top z1_local = z1 + slope_x * x
            tz0, tz1 = _slab(oz_l, dz_l, z0, z1)
            tmin = np.maximum(np.maximum(tx0, ty0), tz0)
            tmax = np.minimum(np.minimum(tx1, ty1), tz1)
            hit_b = (tmax >= np.maximum(tmin, 0.10)) & (tmin > 0.10) & (tmin < best_t)
            best_t = np.where(hit_b, tmin, best_t)
            obj_id = np.where(hit_b, idx, obj_id)
            for ch in range(3):
                rgb[:, :, ch] = np.where(hit_b, col[ch], rgb[:, :, ch])

    # Convert ray distance `best_t` along unit `rays_c` to pinhole Z depth (`z_cam = best_t * rays_c[:,:,2]`)
    depth_m = np.where(np.isfinite(best_t), best_t * rays_c[:, :, 2], np.nan)
    return rgb, depth_m, obj_id


def _find_pixel_for_base_point(
    p_base: Sequence[float],
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
) -> Tuple[int, int]:
    fx, fy, cx, cy = intrinsics
    p_c = (np.linalg.inv(T_base_cam) @ np.array([p_base[0], p_base[1], p_base[2], 1.0], dtype=np.float64))[:3]
    return int(round(fx * p_c[0] / p_c[2] + cx)), int(round(fy * p_c[1] / p_c[2] + cy))


def _build_exp02_scenarios(snapshot_npz: Optional[Path] = None) -> List[Dict[str, Any]]:
    floor_z = 0.099
    intr_default = (554.25, 554.25, 320.0, 240.0)
    # Oblique wrist camera pose matching lookout `[0, -5, 80, 0, 105, 0]` (`cam_x ~ 0.37, cam_y ~ 0.01, cam_z ~ 0.51`)
    T_cam_lookout = np.array(
        [
            [0.0, -1.0, 0.0, 0.365],
            [-1.0, 0.0, 0.0, 0.010],
            [0.0, 0.0, -1.0, 0.515],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scenarios: List[Dict[str, Any]] = []

    # ---- Scenario A: Medicine Bottle vs Switch Panel (Exact User GUI Bug Reproduction) ----
    gt_med_xy = (0.295, 0.175)
    gt_med_z = 0.173
    gt_med_w = 0.044
    if snapshot_npz is not None and snapshot_npz.is_file():
        d = np.load(snapshot_npz)
        rgb_a = d["rgb"]
        dm_a = d["depth_m"].astype(np.float64)
        intr_a = tuple(float(v) for v in d["intrinsics"])
        T_bc_a = d["T_base_cam"].astype(np.float64)
        src_a = "실물리 Gazebo 관찰 자세(Lookout) RGB-D + 실시간 /tf"
    else:
        intr_a = intr_default
        T_bc_a = T_cam_lookout
        rgb_a, dm_a, _ = _raycast_synthetic_scene(
            [
                {
                    "kind": "box",
                    "center_xy": (0.255, 0.285),
                    "size_xy": (0.110, 0.170),
                    "z_max": floor_z + 0.050,
                    "color": (132, 138, 148),
                },
                {
                    "kind": "cylinder",
                    "center_xy": gt_med_xy,
                    "radius": 0.022,
                    "z_max": gt_med_z,
                    "color": (196, 125, 44),
                    "top_color": (244, 244, 246),
                },
            ],
            T_base_cam=T_bc_a,
            intrinsics=intr_a,
            floor_z_m=floor_z,
        )
        src_a = "핀홀 Z-버퍼 광선투사 (SDF 동일 실측 기하)"

    u_a, v_a = _find_pixel_for_base_point((gt_med_xy[0], gt_med_xy[1], gt_med_z), intr_a, T_bc_a)
    scenarios.append(
        {
            "id": "A",
            "title": "시나리오 A: 주황 약통 클릭 시 뒤쪽 스위치 패널 겹침",
            "subtitle": src_a,
            "rgb": rgb_a,
            "depth_m": dm_a,
            "intrinsics": intr_a,
            "T_base_cam": T_bc_a,
            "click_uv": (u_a, v_a),
            "label": "약통",
            "floor_z_m": floor_z,
            "gt_center_xy_m": gt_med_xy,
            "gt_top_z_m": gt_med_z,
            "gt_width_m": gt_med_w,
            "gt_target_radius_m": 0.032,
        }
    )

    # ---- Scenario B: Foreground Small Cup Occluding Taller/Wider Background Snack Box ----
    T_bc_b = np.eye(4, dtype=np.float64)
    # Tilted -24 deg about base Y (`R_y(-24) @ [0,0,-1] = [+sin24, 0, -cos24]`) so camera looks forward (+X):
    # foreground cup (back edge x=0.403) and background snack box (front wall x=0.4475) have a real 44.5 mm 3D air gap
    # while their 2D silhouettes overlap continuously in the image!
    R_tilt = Rotation.from_euler("y", -24.0, degrees=True).as_matrix() @ T_cam_lookout[:3, :3]
    T_bc_b[:3, :3] = R_tilt
    T_bc_b[:3, 3] = [0.245, -0.050, 0.445]
    gt_cup_xy = (0.375, -0.050)
    gt_cup_z = floor_z + 0.082
    rgb_b, dm_b, _ = _raycast_synthetic_scene(
        [
            {
                "kind": "box",
                "center_xy": (0.490, -0.060),
                "size_xy": (0.085, 0.145),
                "z_max": floor_z + 0.125,
                "color": (205, 92, 72),
            },
            {
                "kind": "cylinder",
                "center_xy": gt_cup_xy,
                "radius": 0.028,
                "z_max": gt_cup_z,
                "color": (235, 198, 68),
                "top_color": (248, 224, 112),
            },
        ],
        T_base_cam=T_bc_b,
        intrinsics=intr_default,
        floor_z_m=floor_z,
    )
    u_b, v_b = _find_pixel_for_base_point((gt_cup_xy[0], gt_cup_xy[1], gt_cup_z - 0.005), intr_default, T_bc_b)
    scenarios.append(
        {
            "id": "B",
            "title": "시나리오 B: 사선 시야 — 앞쪽 컵과 뒤쪽 큰 상자 겹침",
            "subtitle": "22° 경사 시야 원근 가림(Occlusion) 분리 검증",
            "rgb": rgb_b,
            "depth_m": dm_b,
            "intrinsics": intr_default,
            "T_base_cam": T_bc_b,
            "click_uv": (u_b, v_b),
            "label": "노란컵",
            "floor_z_m": floor_z,
            "gt_center_xy_m": gt_cup_xy,
            "gt_top_z_m": gt_cup_z,
            "gt_width_m": 0.056,
            "gt_target_radius_m": 0.036,
        }
    )

    # ---- Scenario C: Continuous Thin / Slanted Remote Control (Zero Over-Segmentation Check) ----
    gt_rem_xy = (0.395, -0.105)
    gt_rem_z = floor_z + 0.026
    rgb_c, dm_c, _ = _raycast_synthetic_scene(
        [
            {
                "kind": "box",
                "center_xy": gt_rem_xy,
                "size_xy": (0.145, 0.044),
                "yaw_deg": 28.0,
                "z_max": gt_rem_z,
                "color": (72, 148, 215),
            },
        ],
        T_base_cam=T_cam_lookout,
        intrinsics=intr_default,
        floor_z_m=floor_z,
    )
    u_c, v_c = _find_pixel_for_base_point((gt_rem_xy[0], gt_rem_xy[1], gt_rem_z), intr_default, T_cam_lookout)
    scenarios.append(
        {
            "id": "C",
            "title": "시나리오 C: 길고 낮은 리모컨 (과분할·경계 손실 0% 검증)",
            "subtitle": "단일 연속 물체(44x145 mm) 내부 연속성 보존 확인",
            "rgb": rgb_c,
            "depth_m": dm_c,
            "intrinsics": intr_default,
            "T_base_cam": T_cam_lookout,
            "click_uv": (u_c, v_c),
            "label": "리모컨",
            "floor_z_m": floor_z,
            "gt_center_xy_m": gt_rem_xy,
            "gt_top_z_m": gt_rem_z,
            "gt_width_m": 0.044,
            "gt_target_radius_m": 0.088,
        }
    )
    return scenarios


def _evaluate_exp02_case(sc: Dict[str, Any], edge_jump_m: float) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    u, v = sc["click_uv"]
    est, dbg = estimate_grasp_from_rgbd_click(
        sc["depth_m"],
        u,
        v,
        sc["intrinsics"],
        sc["T_base_cam"],
        floor_z_m=sc["floor_z_m"],
        label=sc["label"],
        depth_edge_jump_m=edge_jump_m,
        grasp_algorithm="pca_2d",
        return_debug=True,
    )
    pts_obj = dbg["pts_obj"]
    gt_cx, gt_cy = sc["gt_center_xy_m"]
    r_gt = float(sc["gt_target_radius_m"])
    if pts_obj.shape[0] > 0:
        d_gt = np.hypot(pts_obj[:, 0] - gt_cx, pts_obj[:, 1] - gt_cy)
        in_target = int(np.sum(d_gt <= r_gt))
        bg_bleed = int(np.sum(d_gt > r_gt))
        purity_pct = 100.0 * in_target / pts_obj.shape[0]
        bleed_pct = 100.0 * bg_bleed / pts_obj.shape[0]
    else:
        in_target, bg_bleed, purity_pct, bleed_pct = 0, 0, 0.0, 0.0

    err_xy_mm = math.hypot(est.position_m[0] - gt_cx, est.position_m[1] - gt_cy) * 1000.0 if est.grasp_ok else 999.0
    err_w_mm = (est.width_m - sc["gt_width_m"]) * 1000.0 if est.grasp_ok else 999.0

    metrics = {
        "scenario": sc["title"],
        "method": "3d_depth_edge_14mm" if edge_jump_m > 0.0 else "2d_binary_cc",
        "grasp_ok": bool(est.grasp_ok),
        "selected_points": int(pts_obj.shape[0]),
        "true_target_points": in_target,
        "background_bleed_points": bg_bleed,
        "target_purity_pct": round(purity_pct, 2),
        "background_bleed_pct": round(bleed_pct, 2),
        "center_error_xy_mm": round(err_xy_mm, 2),
        "est_width_mm": round(est.width_m * 1000.0, 1),
        "gt_width_mm": round(sc["gt_width_m"] * 1000.0, 1),
        "width_error_mm": round(err_w_mm, 1),
        "cc_time_ms": dbg["cc_ms"],
    }
    return est, dbg, metrics


def _save_individual_case_png(
    sc: Dict[str, Any],
    est: Any,
    dbg: Dict[str, Any],
    m: Dict[str, Any],
    out_png: Path,
    *,
    variant_ko: str,
) -> None:
    _setup_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=145)
    fig.suptitle(f"{sc['title']} — {variant_ko}", fontsize=12.5, fontweight="bold", y=0.98)

    vis = render_grasp_overlay(
        sc["rgb"],
        est,
        intrinsics=sc["intrinsics"],
        T_base_cam=sc["T_base_cam"],
        click_uv=sc["click_uv"],
    )
    axes[0].imshow(vis)
    axes[0].set_title("1. 손목 카메라 화면 + 클릭 위치(노란 원) + 추정 파지점(빨간 +)")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    pts_obj = dbg["pts_obj"]
    nb_pts = dbg["neighbor_pts"]
    gt_cx, gt_cy = sc["gt_center_xy_m"][0] * 1000.0, sc["gt_center_xy_m"][1] * 1000.0
    if nb_pts.shape[0] > 0:
        step_n = max(1, nb_pts.shape[0] // 2500)
        axes[1].scatter(nb_pts[::step_n, 0] * 1000, nb_pts[::step_n, 1] * 1000, s=5, c="#4c6ef5", alpha=0.35, label="분리된 주변 배경 점군")
    if pts_obj.shape[0] > 0:
        d_gt = np.hypot(pts_obj[:, 0] - sc["gt_center_xy_m"][0], pts_obj[:, 1] - sc["gt_center_xy_m"][1])
        ok_p = pts_obj[d_gt <= sc["gt_target_radius_m"]]
        bad_p = pts_obj[d_gt > sc["gt_target_radius_m"]]
        if ok_p.size:
            axes[1].scatter(ok_p[:, 0] * 1000, ok_p[:, 1] * 1000, s=9, c="#3fb950", alpha=0.9, label="선택된 타깃 물체 점군")
        if bad_p.size:
            axes[1].scatter(bad_p[:, 0] * 1000, bad_p[:, 1] * 1000, s=11, c="#ff5733", marker="x", alpha=0.95, label="잘못 병합된 뒤쪽 물체(오염)")
    axes[1].scatter([gt_cx], [gt_cy], s=95, c="#ffffff", marker="+", linewidths=2.2, zorder=7, label="정답 물체 중심(GT)")
    if est.grasp_ok:
        axes[1].scatter(
            [est.position_m[0] * 1000], [est.position_m[1] * 1000],
            s=70, c="#f0c040", marker="o", edgecolors="#000", zorder=8, label=f"추정 중심 (오차 {m['center_error_xy_mm']} mm)",
        )
    good = (m["background_bleed_pct"] <= 5.0) and (m["center_error_xy_mm"] <= 12.0)
    bcol = "#238636" if good else "#da3633"
    kpi = (
        f"타깃 순수도: {m['target_purity_pct']:.1f}% | 배경 오염: {m['background_bleed_pct']:.1f}%\n"
        f"중심 XY 오차: {m['center_error_xy_mm']} mm | 추정 폭: {m['est_width_mm']} mm (정답 {m['gt_width_mm']} mm)\n"
        f"연결 성분 분리 시간: {m['cc_time_ms']:.2f} ms"
    )
    axes[1].text(
        0.03, 0.96, kpi, transform=axes[1].transAxes, va="top", ha="left", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d1117", edgecolor=bcol, linewidth=2.0, alpha=0.92),
    )
    axes[1].set_xlim(gt_cx - 145, gt_cx + 135)
    axes[1].set_ylim(gt_cy - 110, gt_cy + 185)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].set_xlabel("로봇 기준 X 위치 (base_link) [mm]")
    axes[1].set_ylabel("로봇 기준 Y 위치 (base_link) [mm]")
    axes[1].set_title("2. 3D 평면도 (X-Y) — 선택 점군 vs 배경 분리 결과")
    axes[1].grid(True)
    axes[1].legend(loc="lower right", fontsize=7.5, framealpha=0.88)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_exp02_depth_edge(
    out_dir: Path,
    *,
    snapshot_npz: Optional[Path] = None,
    edge_jump_m: float = 0.014,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = _build_exp02_scenarios(snapshot_npz=snapshot_npz)

    before_runs = [_evaluate_exp02_case(sc, edge_jump_m=0.0) for sc in scenarios]
    after_runs = [_evaluate_exp02_case(sc, edge_jump_m=edge_jump_m) for sc in scenarios]

    before_metrics = [m for _, _, m in before_runs]
    after_metrics = [m for _, _, m in after_runs]
    (out_dir / "before_metrics.json").write_text(
        json.dumps({"experiment": "exp02_depth_edge_cc", "variant": "before_2d_binary_cc", "scenarios": before_metrics}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "after_metrics.json").write_text(
        json.dumps({"experiment": "exp02_depth_edge_cc", "variant": "after_3d_depth_edge_cc", "edge_jump_m": edge_jump_m, "scenarios": after_metrics}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 1) Save individual per-case original Before/After PNGs (Eng-Guard primary evidence standard)
    for sc, (b_est, b_dbg, b_m), (a_est, a_dbg, a_m) in zip(scenarios, before_runs, after_runs):
        _save_individual_case_png(
            sc, b_est, b_dbg, b_m, out_dir / f"case_{sc['id']}_before.png",
            variant_ko="개선 전 (Before: 순수 2D 이진 연결 성분)",
        )
        _save_individual_case_png(
            sc, a_est, a_dbg, a_m, out_dir / f"case_{sc['id']}_after.png",
            variant_ko=f"개선 후 (After: 3D 깊이 단차 {edge_jump_m*1000:.0f}mm 그래프 분리)",
        )

    # 2) Save 2x3 presentation comparison slide (Camera Overlay + 3D Bleed Highlight)
    _setup_matplotlib_style()
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.4), dpi=150)
    fig.suptitle(
        f"Exp 02: 로컬 RGB-D 클릭 물체 분리 — 개선 전(2D 이진 연결 성분) vs 개선 후(3D 깊이 단차 {edge_jump_m*1000:.0f}mm 그래프 분리)",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    for col, (sc, (b_est, b_dbg, b_m), (a_est, a_dbg, a_m)) in enumerate(zip(scenarios, before_runs, after_runs)):
        for row, (tag, est, dbg, m, is_after) in enumerate(
            [
                ("개선 전(Before): 2D 이진 연결 성분", b_est, b_dbg, b_m, False),
                ("개선 후(After): 3D 깊이 단차 분리", a_est, a_dbg, a_m, True),
            ]
        ):
            ax = axes[row, col]
            pts_obj = dbg["pts_obj"]
            nb_pts = dbg["neighbor_pts"]
            gt_cx, gt_cy = sc["gt_center_xy_m"][0] * 1000.0, sc["gt_center_xy_m"][1] * 1000.0
            if nb_pts.shape[0] > 0:
                sn = max(1, nb_pts.shape[0] // 2200)
                ax.scatter(nb_pts[::sn, 0] * 1000, nb_pts[::sn, 1] * 1000, s=5, c="#4c6ef5", alpha=0.32, label="분리된 주변 배경")
            if pts_obj.shape[0] > 0:
                d_gt = np.hypot(pts_obj[:, 0] - sc["gt_center_xy_m"][0], pts_obj[:, 1] - sc["gt_center_xy_m"][1])
                ok_p = pts_obj[d_gt <= sc["gt_target_radius_m"]]
                bad_p = pts_obj[d_gt > sc["gt_target_radius_m"]]
                if ok_p.size:
                    ax.scatter(ok_p[:, 0] * 1000, ok_p[:, 1] * 1000, s=9, c="#3fb950", alpha=0.90, zorder=4, label="선택된 타깃 점군")
                if bad_p.size:
                    ax.scatter(bad_p[:, 0] * 1000, bad_p[:, 1] * 1000, s=11, c="#ff5733", marker="x", alpha=0.95, zorder=5, label="뒤쪽 물체 병합(오염)")
            ax.scatter([gt_cx], [gt_cy], s=90, c="#ffffff", marker="+", linewidths=2.0, zorder=7, label="정답 중심(GT)")
            if est.grasp_ok:
                ax.scatter(
                    [est.position_m[0] * 1000], [est.position_m[1] * 1000],
                    s=62, c="#f0c040", marker="o", edgecolors="#000", zorder=8, label="추정 파지점(Est)",
                )
            good = (m["background_bleed_pct"] <= 5.0) and (m["center_error_xy_mm"] <= 12.0)
            bcol = "#238636" if good else "#da3633"
            kpi = (
                f"타깃 순수도: {m['target_purity_pct']:.1f}% | 배경 오염: {m['background_bleed_pct']:.1f}%\n"
                f"중심 XY 오차: {m['center_error_xy_mm']} mm | 폭: {m['est_width_mm']}/{m['gt_width_mm']} mm\n"
                f"분리 시간: {m['cc_time_ms']:.2f} ms"
            )
            ax.text(
                0.03, 0.96, kpi, transform=ax.transAxes, va="top", ha="left", fontsize=7.9,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d1117", edgecolor=bcol, linewidth=2.0, alpha=0.92),
            )
            ax.set_xlim(gt_cx - 140, gt_cx + 135)
            ax.set_ylim(gt_cy - 105, gt_cy + 185)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("로봇 기준 X 위치 (base_link) [mm]")
            if col == 0:
                ax.set_ylabel(f"{tag}\n로봇 기준 Y 위치 [mm]", fontweight="bold", color="#3fb950" if is_after else "#f85149")
            ax.set_title(sc["title"] if row == 0 else f"시나리오 {sc['id']} — 3D 깊이 단차 분리 적용 후")
            ax.grid(True)
            if col == 2:
                ax.legend(loc="lower right", fontsize=7.2, framealpha=0.88)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "comparison_slide.png")
    plt.close(fig)

    rows_md = []
    for bm, am in zip(before_metrics, after_metrics):
        rows_md.append(
            f"| {bm['scenario']} | **{bm['target_purity_pct']}%** → **{am['target_purity_pct']}%** | "
            f"**{bm['background_bleed_pct']}%** → **{am['background_bleed_pct']}%** | "
            f"**{bm['center_error_xy_mm']}** → **{am['center_error_xy_mm']} mm** | "
            f"{bm['est_width_mm']} → {am['est_width_mm']} mm (정답 {bm['gt_width_mm']}) | "
            f"{bm['cc_time_ms']:.2f} → {am['cc_time_ms']:.2f} ms |"
        )
    report = "\n".join(
        [
            "# Exp 02 — 로컬 RGB-D 클릭 물체 분리: `2D 이진 연결 성분` (Before) vs `3D 깊이 단차 그래프 분리` (After)",
            "",
            "## 1. 문제 발단 및 실험 목적",
            "- 외부 세그멘테이션 미기동 상태에서 주황 약통(`medicine_bottle`, 상면 `Z=173 mm`)을 클릭했을 때 2D 화면상 뒤쪽에 겹쳐 보이는 회색 스위치 패널(`switch_panel`, 상면 `Z=149 mm`)로 파지 중심이 끌려가는 문제를 정량 재현하고, 인접 픽셀 간 3D 유클리드 단차(`<= 14 mm`)만 연결하는 4-이웃 희소 그래프 연결 성분(`segment_3d_depth_connected_components`)의 분리 정확도를 검증합니다.",
            "",
            "## 2. 정량 비교 요약 (Before → After)",
            "",
            "| 시나리오 | 타깃 순수도 (Purity) | 배경 오염율 (Bleed) | 중심 XY 오차 | 추정 폭 (정답) | 분리 시간 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            *rows_md,
            "",
            "## 3. 개별 원본 및 비교 시각 산출물",
            "- 케이스 A (약통 vs 스위치 패널): [`case_A_before.png`](case_A_before.png) · [`case_A_after.png`](case_A_after.png)",
            "- 케이스 B (사선 시야 컵 vs 뒤쪽 상자): [`case_B_before.png`](case_B_before.png) · [`case_B_after.png`](case_B_after.png)",
            "- 케이스 C (단일 연속 리모컨 보존): [`case_C_before.png`](case_C_before.png) · [`case_C_after.png`](case_C_after.png)",
            "- 종합 비교 슬라이드: [`comparison_slide.png`](comparison_slide.png)",
        ]
    )
    (out_dir / "report.md").write_text(report + "\n", encoding="utf-8")
    return {"out_dir": str(out_dir), "before": before_metrics, "after": after_metrics}


def main_exp02(args=None) -> None:
    parser = argparse.ArgumentParser(description="Run Exp 02 (2D Binary CC vs 3D Depth-Edge Graph CC) Archive")
    parser.add_argument("--out-dir", default="docs/experiments/exp02_rgbd_3d_depth_edge_segmentation")
    parser.add_argument("--snapshot-npz", default="", help="Optional live Gazebo lookout RGB-D + TF snapshot (.npz)")
    parser.add_argument("--edge-jump-m", type=float, default=0.014)
    parsed = parser.parse_args(args=args)
    res = run_exp02_depth_edge(
        Path(parsed.out_dir),
        snapshot_npz=Path(parsed.snapshot_npz) if parsed.snapshot_npz else None,
        edge_jump_m=parsed.edge_jump_m,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main_exp02()
