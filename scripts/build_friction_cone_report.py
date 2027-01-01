#!/usr/bin/env python3
"""마찰 원뿔 판정 조건별 어블레이션 비교 리포트 생성기 (`report.html`).

작성 원칙:
  - 객관적 기술 명칭 사용 (내부 대화 약칭·타임스탬프·임의 별칭 미사용)
  - 이미지 내부에는 간략한 제목·축·범례만 배치하고, 상세 설명·수치는 HTML 본문에 서술
  - `grasp_6dof_gpg.py` 본 코드는 수정하지 않은 읽기 전용 실험
"""

from __future__ import annotations

import html
import io
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "cobot2_perception"))
sys.path.insert(0, str(ROOT / "scripts"))

from cobot2_perception.grasp_6dof_gpg import (
    Gpg6DConfig,
    _build_local_axes,
    _check_approach_free_space,
    _check_scene_stl_collision,
    _farthest_point_sampling,
    _jaw_slice_at_depth,
    _normalize,
    _voxel_downsample,
    estimate_normals_and_darboux,
    extract_scene_planes,
    find_valid_depth_window,
    measure_rg2_flat_pad_depth_m,
)
from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter
from build_occlusion_html_report import (
    _load_live_click,
    _load_table_snapshot,
    _make_synthetic_cuboid_front,
)

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(FONT_PATH).exists():
    fm.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = ROOT / "runs" / "friction_cone_ablation"


def _eval_pool_once(
    target_pts: np.ndarray,
    scene_pts: np.ndarray,
    cam: np.ndarray,
    depth_vis,
    sf: UrdfMeshSelfFilter,
    cfg: Gpg6DConfig,
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    pts = _voxel_downsample(target_pts, cfg.voxel_size_m)
    if pts.shape[0] > cfg.max_target_eval_pts:
        pts = pts[:: max(1, pts.shape[0] // cfg.max_target_eval_pts)]
    obj_center = np.median(pts, axis=0)
    obj_rad = max(0.025, float(np.percentile(np.linalg.norm(pts - obj_center[None, :], axis=1), 90.0)))
    normals, t1s, _ = estimate_normals_and_darboux(pts, knn=cfg.normal_knn, camera_pos=cam)
    seed_idx = _farthest_point_sampling(pts, cfg.num_samples)

    near_sc = scene_pts[np.linalg.norm(scene_pts - obj_center[None, :], axis=1) <= cfg.max_scene_radius_m] if scene_pts.shape[0] > 0 else np.empty((0, 3))
    sc_ds = _voxel_downsample(near_sc, cfg.scene_voxel_m) if near_sc.shape[0] > 0 else np.empty((0, 3))
    sc_tree = cKDTree(sc_ds) if sc_ds.shape[0] > 0 else None
    sc_planes = extract_scene_planes(
        sc_ds, obj_center,
        max_planes=cfg.plane_max_count, inlier_dist_m=cfg.plane_inlier_dist_m,
        min_inliers=cfg.plane_min_inliers, min_ratio=cfg.plane_min_ratio,
        iters=cfg.plane_ransac_iters,
    ) if sc_ds.shape[0] > 0 else []

    pad_depth_m = measure_rg2_flat_pad_depth_m(sf)
    d_pad_eff = min(float(cfg.max_grip_dist_m), float(pad_depth_m))
    depth_vis_cb = None
    if cfg.enable_free_space_gate and depth_vis is not None:
        dm_v, intr_v, T_bc_v = depth_vis
        depth_vis_cb = (np.asarray(dm_v, dtype=np.float64), tuple(float(x) for x in intr_v), np.linalg.inv(np.asarray(T_bc_v, dtype=np.float64)))

    pool: List[Dict[str, Any]] = []
    for idx in seed_idx:
        seed_pt = pts[int(idx)]
        z_appr = _normalize(-normals[int(idx)])
        if float(np.linalg.norm(z_appr)) < 1e-6:
            continue
        rel = pts - seed_pt[None, :]
        d_appr = rel @ z_appr
        r_perp = np.linalg.norm(rel - d_appr[:, None] * z_appr[None, :], axis=1)
        in_ray = r_perp <= float(cfg.ray_radius_m)
        if int(np.count_nonzero(in_ray)) < 4:
            continue
        p_entry = seed_pt + float(np.percentile(d_appr[in_ray], 5.0)) * z_appr
        for roll_deg in cfg.roll_angles_deg:
            x_orth, y_close = _build_local_axes(z_appr, t1s[int(idx)], float(roll_deg))
            R_g = np.column_stack([x_orth, y_close, z_appr])
            ok_d, d_star, d_min, d_max_safe, _, limiter, err_d = find_valid_depth_window(
                pts, p_entry, z_appr, x_orth, y_close, sc_ds, sc_planes, pts, sf, cfg, pad_depth_m=pad_depth_m
            )
            if not ok_d or err_d is not None:
                continue
            p_init = p_entry + d_star * z_appr
            in_jaw, p_jaw, width_m, err_j = _jaw_slice_at_depth(pts, p_init, R_g, y_close, cfg)
            if err_j is not None or in_jaw is None or p_jaw is None:
                continue
            p_tcp = (pts - p_init[None, :]) @ R_g
            ys = np.sort(p_tcp[in_jaw, 1])
            k = ys.size
            y_lo = float(ys[int(0.03 * (k - 1))])
            y_hi = float(ys[int(0.97 * (k - 1))])
            mid_y = 0.5 * (y_lo + y_hi)
            p_grasp = p_init + mid_y * y_close
            y_c = p_tcp[in_jaw, 1] - mid_y
            z_c = p_tcp[in_jaw, 2]
            n_jw = normals[in_jaw]
            grip_dist_m = float(max(0.0, -np.percentile(z_c, 10.0)))
            if grip_dist_m < cfg.min_grip_dist_m or grip_dist_m > d_pad_eff + 0.004:
                continue

            open_w = max(width_m + 0.008, min(0.095, max(0.025, width_m + 0.022)))
            stl_err, _, min_scene_dist = _check_scene_stl_collision(sf, p_grasp, R_g, open_w, sc_ds, sc_tree, sc_planes, pts, cfg)
            if stl_err is not None:
                continue
            if depth_vis_cb is not None:
                fs_err = _check_approach_free_space(p_grasp, z_appr, depth_vis_cb[0], depth_vis_cb[1], depth_vis_cb[2], cfg)
                if fs_err is not None:
                    continue

            hw = 0.5 * width_m
            band = float(cfg.jaw_contact_band_m)
            is_side = np.abs(n_jw @ z_appr) < float(cfg.side_normal_max_approach_cos)
            m_l = (y_c >= -hw - 0.002) & (y_c <= -hw + band) & is_side
            m_r = (y_c >= hw - band) & (y_c <= hw + 0.002) & is_side

            abs_l = np.abs(n_jw[m_l] @ y_close) if m_l.any() else np.empty(0)
            abs_r = np.abs(n_jw[m_r] @ y_close) if m_r.any() else np.empty(0)
            sgn_l = -(n_jw[m_l] @ y_close) if m_l.any() else np.empty(0)
            sgn_r = +(n_jw[m_r] @ y_close) if m_r.any() else np.empty(0)

            ray = p_grasp - cam
            ray /= max(1e-9, float(np.linalg.norm(ray)))
            cam_ang = math.degrees(math.acos(float(np.clip(np.dot(z_appr, ray), -1.0, 1.0))))
            center_target = 0.5 * width_m
            depth_f = float(np.clip(1.0 - abs(d_star - center_target) / max(0.010, d_pad_eff), 0.3, 1.0)) if center_target <= d_pad_eff else float(np.clip(d_star / max(1e-4, d_pad_eff), 0.0, 1.0))
            dist_3d = float(np.linalg.norm(p_grasp - obj_center))
            center_f = max(0.0, 1.0 - dist_3d / obj_rad)
            clear_f = float(np.clip(min_scene_dist / max(1e-4, cfg.clearance_sat_m), 0.0, 1.0))

            pool.append({
                "p_grasp": p_grasp,
                "R_g": R_g,
                "z_appr": z_appr,
                "y_close": y_close,
                "width_m": width_m,
                "d_star": d_star,
                "cam_ang": cam_ang,
                "depth_f": depth_f,
                "center_f": center_f,
                "clear_f": clear_f,
                "abs_l": abs_l,
                "abs_r": abs_r,
                "sgn_l": sgn_l,
                "sgn_r": sgn_r,
                "p_jaw_world": pts[in_jaw],
                "n_jaw_world": n_jw,
                "p_jaw_tcp": np.column_stack([p_tcp[in_jaw, 0], y_c, z_c]),
                "m_l_jaw": m_l,
                "m_r_jaw": m_r,
                "n_jaw_tcp": n_jw @ R_g,
            })
    return pool, pts, normals


def _filter_variant(
    pool: List[Dict[str, Any]],
    *,
    signed: bool,
    stat: str,
    fric_deg: float,
    allow_span_fallback: bool,
    min_side_pts: int = 3,
    cfg: Gpg6DConfig,
) -> Tuple[Optional[Dict[str, Any]], int, Dict[str, int]]:
    cos_f = math.cos(math.radians(fric_deg))
    passed: List[Dict[str, Any]] = []
    rej = {"friction_cone_fail": 0, "span_fallback_blocked": 0, "wrong_sign_fail": 0}

    def eval_side(arr_abs: np.ndarray, arr_sgn: np.ndarray) -> Optional[float]:
        if arr_sgn.size < min_side_pts:
            return None
        if not signed:
            ds = np.sort(arr_abs)[::-1]
            return float(np.clip(ds[min_side_pts - 1], 0.0, 1.0)) if stat == "top3" else float(np.clip(np.median(arr_abs), 0.0, 1.0))
        if stat == "top3":
            ds = np.sort(arr_sgn)[::-1]
            return float(np.clip(ds[min_side_pts - 1], -1.0, 1.0))
        return float(np.clip(np.median(arr_sgn), -1.0, 1.0))

    for item in pool:
        cl = eval_side(item["abs_l"], item["sgn_l"])
        cr = eval_side(item["abs_r"], item["sgn_r"])
        if cl is not None and cr is not None:
            if cl < cos_f or cr < cos_f:
                rej["wrong_sign_fail" if (signed and (cl < 0.0 or cr < 0.0)) else "friction_cone_fail"] += 1
                continue
            mode, anti_f = "full_both", 0.5 * (cl + cr)
        elif cl is not None or cr is not None:
            co = cl if cl is not None else cr
            assert co is not None
            if co < cos_f:
                rej["wrong_sign_fail" if (signed and co < 0.0) else "friction_cone_fail"] += 1
                continue
            mode, anti_f = "observed_single_side", 0.55 * co
        elif allow_span_fallback:
            mode, anti_f = "span_fallback", 0.30
        else:
            rej["span_fallback_blocked"] += 1
            continue

        score = (
            cfg.w_antipodal * anti_f
            + cfg.w_depth * item["depth_f"]
            + cfg.w_center * item["center_f"]
            + cfg.w_clearance * item["clear_f"]
        )
        passed.append({
            **item,
            "mode": mode,
            "score": round(score, 2),
            "ang_l": None if cl is None else round(math.degrees(math.acos(max(-1.0, min(1.0, cl)))), 1),
            "ang_r": None if cr is None else round(math.degrees(math.acos(max(-1.0, min(1.0, cr)))), 1),
        })

    passed.sort(key=lambda x: x["score"], reverse=True)
    return (passed[0] if passed else None), len(passed), rej


def _draw_grasp_2d(vis, item, intr, T_cb, color_bgr, tag):
    if item is None:
        return
    fx, fy, cx, cy = intr
    def proj(p):
        pc = T_cb[:3, :3] @ np.asarray(p) + T_cb[:3, 3]
        if pc[2] <= 0.02:
            return None
        return (int(round(pc[0] * fx / pc[2] + cx)), int(round(pc[1] * fy / pc[2] + cy)))
    pg, za, yc, hw = item["p_grasp"], item["z_appr"], item["y_close"], 0.5 * item["width_m"]
    pre, g = proj(pg - 0.095 * za), proj(pg)
    l, r = proj(pg - hw * yc), proj(pg + hw * yc)
    lb, rb = proj(pg - hw * yc - 0.024 * za), proj(pg + hw * yc - 0.024 * za)
    if pre and g:
        cv2.arrowedLine(vis, pre, g, (255, 255, 255), 4, tipLength=0.22)
        cv2.arrowedLine(vis, pre, g, color_bgr, 2, tipLength=0.22)
        tx = int(np.clip(pre[0] + 4, 4, vis.shape[1] - 48))
        ty = int(np.clip(pre[1] - 4, 16, vis.shape[0] - 10))
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 3)
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color_bgr, 1)
    if l and r:
        cv2.line(vis, l, r, color_bgr, 2)
    if l and lb:
        cv2.line(vis, l, lb, color_bgr, 2)
    if r and rb:
        cv2.line(vis, r, rb, color_bgr, 2)
    if g:
        cv2.circle(vis, g, 4, color_bgr, -1)


def _render_rgb_png(out_png: Path, rgb_bgr, mask, depth_vis, pts, results, variants, title: str):
    if rgb_bgr is not None and depth_vis is not None:
        _, intr, T_bc = depth_vis
        T_cb = np.linalg.inv(T_bc)
        vis = rgb_bgr.copy()
        if mask is not None and mask.any():
            tint = np.zeros_like(vis)
            tint[:, :, 1] = mask.astype(np.uint8) * 100
            vis = cv2.addWeighted(vis, 0.85, tint, 0.22, 0)
        bgr_map = {"base": (0, 115, 255), "48°": (210, 100, 20), "36.9°": (136, 148, 13), "26.6°": (190, 40, 150)}
        ascii_map = {"base": "base", "48°": "48deg", "36.9°": "36.9deg", "26.6°": "26.6deg"}
        for vk, _, _ in variants:
            _draw_grasp_2d(vis, results[vk][0], intr, T_cb, bgr_map[vk], ascii_map[vk])
        cv2.imwrite(str(out_png), vis)
        return

    fig = plt.figure(figsize=(6.4, 4.8), dpi=115)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c="#64748b", s=5, alpha=0.45)
    for vk, _, col in variants:
        it = results[vk][0]
        if it is None:
            continue
        pg, za, yc, hw = it["p_grasp"], it["z_appr"], it["y_close"], 0.5 * it["width_m"]
        pre = pg - 0.08 * za
        ax.quiver(pre[0], pre[1], pre[2], pg[0] - pre[0], pg[1] - pre[1], pg[2] - pre[2],
                  color=col, lw=2.4, arrow_length_ratio=0.22, label=vk)
        pl, pr = pg - hw * yc, pg + hw * yc
        ax.plot([pl[0], pr[0]], [pl[1], pr[1]], [pl[2], pr[2]], color=col, lw=2.6)
    ax.view_init(elev=22, azim=-85)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=115)
    plt.close(fig)


def _render_3d_gif(out_gif: Path, pts: np.ndarray, cam: np.ndarray, results, variants, title: str):
    pts_s = pts[:: max(1, pts.shape[0] // 650)] if pts.shape[0] > 650 else pts
    center = np.median(pts_s, axis=0)
    cdir = cam - center
    az0 = math.degrees(math.atan2(cdir[1], cdir[0]))

    fig = plt.figure(figsize=(6.0, 5.0), dpi=92)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts_s[:, 0], pts_s[:, 1], pts_s[:, 2], c=pts_s[:, 2], cmap="Greys", s=5, alpha=0.45)

    cn = float(np.linalg.norm(cdir))
    if cn > 1e-6:
        cd = cdir / cn
        cm = center + 0.105 * cd
        ax.plot([cm[0], center[0]], [cm[1], center[1]], [cm[2], center[2]], color="#dc2626", lw=2.0, ls="--", label="카메라 시선")
        ax.scatter([cm[0]], [cm[1]], [cm[2]], color="#dc2626", s=65, marker="^", label="카메라 방향")

    for vk, _, col in variants:
        it = results[vk][0]
        if it is None:
            continue
        pg, za, yc, hw = it["p_grasp"], it["z_appr"], it["y_close"], 0.5 * it["width_m"]
        pre = pg - 0.085 * za
        pl, pr = pg - hw * yc, pg + hw * yc
        plb, prb = pl - 0.030 * za, pr - 0.030 * za
        ax.quiver(pre[0], pre[1], pre[2], pg[0] - pre[0], pg[1] - pre[1], pg[2] - pre[2],
                  color=col, lw=2.2, arrow_length_ratio=0.22)
        ax.plot([pl[0], plb[0], prb[0], pr[0]], [pl[1], plb[1], prb[1], pr[1]], [pl[2], plb[2], prb[2], pr[2]],
                color=col, lw=2.4, label=vk)

    span = 0.085
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    try:
        ax.set_box_aspect([1, 1, 1])
    except Exception:
        pass
    ax.set_xlabel("X (m)", fontsize=8)
    ax.set_ylabel("Y (m)", fontsize=8)
    ax.set_zlabel("Z (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.88)
    ax.set_title(f"{title} — 3D 점군", fontsize=9.8, fontweight="bold")
    fig.subplots_adjust(left=0.04, right=0.96, top=0.91, bottom=0.06)

    frames: List[Image.Image] = []
    for i in range(18):
        ax.view_init(elev=25.0, azim=az0 + i * 20.0)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=92)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    plt.close(fig)
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=480, loop=0, optimize=True)


def _render_detail_png(out_png: Path, title: str, cam: np.ndarray, base_it: Optional[Dict[str, Any]]):
    """간략한 TCP 단면 + 법선 편각 히스토그램 (상세 해석은 본문으로 분리)."""
    fig = plt.figure(figsize=(13.0, 4.7), dpi=125)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.0], wspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    if base_it is not None:
        pj = base_it["p_jaw_tcp"] * 1000.0
        nj = base_it["n_jaw_tcp"]
        ml, mr = base_it["m_l_jaw"], base_it["m_r_jaw"]
        hw = 0.5 * base_it["width_m"] * 1000.0
        ax1.scatter(pj[:, 1], pj[:, 2], c="#cbd5e1", s=14, alpha=0.7, label="조 슬라이스 점")

        # 각 패드당 대표(중앙값) 내부 법선(-n) 1개만 표시해 화살표 난립 제거
        for xw, push_in, m_s, sign_out, s_lbl in [(-hw, +1.0, ml, -1.0, "좌측 -n"), (+hw, -1.0, mr, +1.0, "우측 -n")]:
            ax1.axvline(xw, color="#334155", lw=1.8, ls="--")
            for deg, ls, cc, alpha_f in [(36.9, "-", "#0f766e", 0.15), (48.0, ":", "#d97706", 0.0)]:
                dy = push_in * 16.0 * math.cos(math.radians(deg))
                dz = 16.0 * math.sin(math.radians(deg))
                ax1.plot([xw, xw + dy], [0, dz], color=cc, lw=1.4, ls=ls)
                ax1.plot([xw, xw + dy], [0, -dz], color=cc, lw=1.4, ls=ls)
                if alpha_f > 0:
                    ax1.fill([xw, xw + dy, xw + dy], [0, -dz, dz], color=cc, alpha=alpha_f,
                             label="마찰 원뿔 (±36.9°)" if push_in > 0 else None)
            if m_s.any():
                ax1.scatter(pj[m_s, 1], pj[m_s, 2], c="#475569", s=16, alpha=0.8)
                n_med = np.median(nj[m_s], axis=0)
                nn = math.hypot(n_med[1], n_med[2])
                if nn > 1e-6:
                    n_in = -n_med / nn
                    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.median(nj[m_s] @ np.array([0.0, 1.0, 0.0])) * sign_out)))))
                    col = "#0f766e" if ang <= 36.9 else "#dc2626"
                    ax1.annotate("", xy=(xw + n_in[1] * 14.0, n_in[2] * 14.0), xytext=(xw, 0.0),
                                arrowprops=dict(arrowstyle="->", lw=3.0, color=col), zorder=6)

        ax1.annotate("", xy=(0, 0), xytext=(0, -18), arrowprops=dict(arrowstyle="->", lw=2.0, color="#111827"))
        cdir_w = cam - base_it["p_grasp"]
        cdir_w /= max(1e-9, float(np.linalg.norm(cdir_w)))
        ct = base_it["R_g"].T @ cdir_w
        ax1.annotate("", xy=(ct[1] * 18, ct[2] * 18), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="->", lw=1.8, color="#dc2626"))
        ax1.plot([], [], color="#111827", lw=2.0, label="접근 (+z_appr)")
        ax1.plot([], [], color="#dc2626", lw=1.8, label="카메라 방향")
        ax1.invert_yaxis()
        yl0, yl1 = ax1.get_ylim()
        ax1.set_ylim(max(yl0, 16.0), min(yl1, -22.0))
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.set_xlabel("TCP y_close (mm)")
        ax1.set_ylabel("TCP z_appr (mm)")
        ax1.grid(True, alpha=0.22)
        ax1.legend(loc="lower center", fontsize=7.2, ncol=2, framealpha=0.9)
        ax1.set_title("TCP 단면 (대표 내부 법선 -n)", fontsize=9.8, fontweight="bold")
    else:
        ax1.text(0.5, 0.5, "유효 후보 없음", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_axis_off()

    ax2 = fig.add_subplot(gs[0, 1])
    if base_it is not None and (base_it["sgn_l"].size > 0 or base_it["sgn_r"].size > 0):
        ang_l = np.degrees(np.arccos(np.clip(base_it["sgn_l"], -1.0, 1.0))) if base_it["sgn_l"].size else np.empty(0)
        ang_r = np.degrees(np.arccos(np.clip(base_it["sgn_r"], -1.0, 1.0))) if base_it["sgn_r"].size else np.empty(0)
        bins = np.linspace(0, 180, 25)
        if ang_l.size:
            ax2.hist(ang_l, bins=bins, alpha=0.60, color="#2563eb", label=f"좌측 ({ang_l.size}점, med={np.median(ang_l):.1f}°)")
            ax2.axvline(float(np.median(ang_l)), color="#1d4ed8", lw=2.0)
        if ang_r.size:
            ax2.hist(ang_r, bins=bins, alpha=0.55, color="#9333ea", label=f"우측 ({ang_r.size}점, med={np.median(ang_r):.1f}°)")
            ax2.axvline(float(np.median(ang_r)), color="#7e22ce", lw=2.0)
        for deg, col, lbl in [(26.6, "#7e22ce", "26.6°"), (36.9, "#0f766e", "36.9°"), (48.0, "#d97706", "48.0°"), (90.0, "#dc2626", "90°")]:
            ax2.axvline(deg, color=col, lw=1.4, ls="--", label=lbl)
        ax2.set_xlabel("부호 포함 법선 편각 (°)")
        ax2.set_ylabel("접촉점 수")
        ax2.grid(True, alpha=0.22)
        ax2.legend(fontsize=7.2, loc="upper right")
        ax2.set_title("좌/우 접촉 법선 편각 분포", fontsize=9.8, fontweight="bold")
    else:
        ax2.text(0.5, 0.5, "측면 법선 0점", ha="center", va="center", color="#b91c1c", fontsize=10, transform=ax2.transAxes)
        ax2.set_axis_off()

    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.14)
    fig.savefig(out_png, dpi=125)
    plt.close(fig)


def _fmt_cell(res: Tuple[Optional[Dict[str, Any]], int, Dict[str, int]]) -> str:
    it, n_pass, rej = res
    if it is None:
        return f'<span class="badge bad">REFUSED (0)</span><br><small>fric={rej["friction_cone_fail"]} · sign={rej["wrong_sign_fail"]} · span={rej["span_fallback_blocked"]}</small>'
    cls = "ok" if it["mode"] == "full_both" else ("warn" if it["mode"] == "observed_single_side" else "bad")
    return (
        f'<span class="badge {cls}">{html.escape(it["mode"])}</span><br>'
        f'통과 <b>{n_pass}</b> · W=<b>{it["width_m"]*1000:.1f}mm</b><br>'
        f'cam={it["cam_ang"]:.1f}° · L/R={it["ang_l"]}/{it["ang_r"]}°'
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sf = UrdfMeshSelfFilter.from_rg2_urdf()
    cfg = Gpg6DConfig(enable_free_space_gate=True)

    variants = [
        ("base", "기존 (abs · 상위 3점 · 48.0° · span 허용)", "#ea580c"),
        ("48°", "부호 · 중앙값 · 48.0° (μ≈1.11)", "#2563eb"),
        ("36.9°", "부호 · 중앙값 · 36.9° (μ=0.75)", "#0d9488"),
        ("26.6°", "부호 · 중앙값 · 26.6° (μ=0.50)", "#9333ea"),
    ]
    specs = [
        ("01_apple", "사과 (단일 시점 스냅샷)", "실제 구 직경 72.0 mm", lambda: _load_live_click("20270101_201416_566_apple"),
         "기존 판정에서는 14개 중 12개가 통과했으나, 부호 포함 중앙값 적용 시 36.9°에서 10개, 26.6°에서 3개로 줄어듭니다. 관측 가능한 단일 측면만으로도 30.0° 이내를 만족하므로 폭 과소 추정(W=48.4 mm)은 미관측 반대면 분리로 별도 대응해야 합니다."),
        ("02_pineapple_front", "파인애플 (단일 시점, 정면 상단)", "몸통 직경 약 62 mm", lambda: _load_live_click("20270101_201311_068_pineapple"),
         "충돌·자유공간 통과 풀 8개 중 3개가 반대 부호 법선(wrong_sign)으로 제거되었으며, 나머지 후보도 중앙값이 48.0°를 초과해 정석 판정에서는 0개(재관측 필요)가 됩니다."),
        ("03_pineapple_side", "파인애플 (단일 시점, 좌측 경사)", "몸통 직경 약 62 mm", lambda: _load_live_click("20270101_201406_172_pineapple"),
         "통과 풀 6개 중 1개가 반대 부호로 제거되었으며, 36.9° 및 26.6° 기준에서는 유효 후보가 0개(재관측 필요)로 떨어집니다."),
        ("04_banana", "바나나 (단일 시점 스냅샷)", "단면 폭 약 24~30 mm", lambda: _load_live_click("20270101_201322_264_banana"),
         "통과 풀 23개 중 7개가 반대 부호 법선(abs() 누락 사례)으로, 1개가 span_fallback으로 제거되었습니다. 36.9° 기준에서는 상단 파지 5개가 유지됩니다."),
        ("05_orange", "오렌지 (단일 시점 스냅샷)", "구형 오렌지", lambda: _load_table_snapshot("orange"),
         "부호·중앙값 적용 시 36.9°에서 12개, 26.6°에서 3개가 유지됩니다. 다만 단일 측면 후보(W=41.3 mm)가 상위 점수이므로 양측 관측 우선순위와 분리해 다루어야 합니다."),
        ("06_watermelon_slice", "수박 조각 (단일 시점 스냅샷)", "삼각 쐐기 (높이 33.3 mm)", lambda: _load_table_snapshot("watermelon_slice"),
         "기존 판정 1위는 파지 중심이 상면(130.0 mm)에서 5.9 mm 아래(124.1 mm)에 잡혀 접촉 구간(139점) 전부가 상면 점(|n·z_appr|=0.87~0.99)으로 채워진 span_fallback이었습니다. 실제 왼쪽 옆면 55점은 더 깊은 구간(z_tcp=+2.9~+34.2 mm)에 있습니다. span_fallback 제거 시 측면 법선이 있는 후보 11개가 36.9°까지 유지됩니다."),
        ("07_smartphone", "스마트폰 (단일 시점, 바닥 밀착)", "직육면체 평판", lambda: _load_table_snapshot("smartphone"),
         "지지 평면과의 충돌로 모든 조건에서 동일하게 0개(REFUSED)입니다."),
        ("08_cuboid_synthetic", "직육면체 (합성, 전면·상면 관측)", "실제 80×44×60 mm", _make_synthetic_cuboid_front,
         "가장 엄격한 26.6° 기준에서도 9개 후보가 유지되며, 정면 법선이 수평으로 평탄해 이상적인 수직 파지가 보존됩니다."),
    ]

    summary_rows: List[Dict[str, Any]] = []
    tr_html, cards_html = [], []

    for key, title, note, loader, desc in specs:
        target, scene, cam, depth_vis, rgb_bgr, mask = loader()
        # table_objects_snapshot의 rgb 배열은 BGR 순서로 저장되어 있어 변환
        if rgb_bgr is not None and key in ("05_orange", "06_watermelon_slice", "07_smartphone"):
            rgb_bgr = cv2.cvtColor(rgb_bgr, cv2.COLOR_RGB2BGR)

        pool, pts, _ = _eval_pool_once(target, scene, cam, depth_vis, sf, cfg)
        res = {
            "base": _filter_variant(pool, signed=False, stat="top3", fric_deg=48.0, allow_span_fallback=True, cfg=cfg),
            "48°": _filter_variant(pool, signed=True, stat="median", fric_deg=48.0, allow_span_fallback=False, cfg=cfg),
            "36.9°": _filter_variant(pool, signed=True, stat="median", fric_deg=36.9, allow_span_fallback=False, cfg=cfg),
            "26.6°": _filter_variant(pool, signed=True, stat="median", fric_deg=26.6, allow_span_fallback=False, cfg=cfg),
        }
        rgb_png = f"{key}_rgb.png"
        gif_name = f"{key}_3d_rot.gif"
        det_png = f"{key}_detail.png"
        _render_rgb_png(OUT_DIR / rgb_png, rgb_bgr, mask, depth_vis, pts, res, variants, title)
        _render_3d_gif(OUT_DIR / gif_name, pts, cam, res, variants, title)
        _render_detail_png(OUT_DIR / det_png, title, cam, res["base"][0])

        row_json: Dict[str, Any] = {"case": key, "title": title, "pool_after_collision_and_freespace": len(pool), "variants": {}}
        for vk, _, _ in variants:
            it, npass, rej = res[vk]
            row_json["variants"][vk] = {
                "passed": npass,
                "rejected": rej,
                "best": None if it is None else {
                    "mode": it["mode"],
                    "width_mm": round(it["width_m"] * 1000, 1),
                    "d_star_mm": round(it["d_star"] * 1000, 1),
                    "cam_ang_deg": round(it["cam_ang"], 1),
                    "ang_l": it["ang_l"],
                    "ang_r": it["ang_r"],
                    "score": it["score"],
                },
            }
        summary_rows.append(row_json)

        tr_html.append(
            f"<tr><td><a href='#{key}'><b>{html.escape(title)}</b></a><br><small>{html.escape(note)}<br>공통 풀={len(pool)}</small></td>"
            + "".join(f"<td>{_fmt_cell(res[vk])}</td>" for vk, _, _ in variants) + "</tr>"
        )
        cards_html.append(
            f"""<section class='card' id='{key}'>
              <h2>{html.escape(title)} <small>({html.escape(note)}, 충돌·자유공간 통과 풀={len(pool)}개)</small></h2>
              <p class='desc'>{html.escape(desc)}</p>
              <div class='grid2'>
                <figure><img src='{rgb_png}' alt='{html.escape(title)} 카메라'><figcaption>카메라 RGB 영상 (주황: base, 파랑: 48°, 청록: 36.9°, 보라: 26.6°)</figcaption></figure>
                <figure><img src='{gif_name}' alt='{html.escape(title)} 3D GIF'><figcaption>3D 점군 회전 (빨강 ▲: 카메라 방향)</figcaption></figure>
              </div>
              <figure class='wide'><img src='{det_png}' alt='{html.escape(title)} 단면 및 분포'><figcaption>기존 최상위 후보의 TCP 단면 (대표 내부 법선 -n) 및 좌/우 편각 분포</figcaption></figure>
            </section>"""
        )
        print(f"Done {key}: " + " | ".join(f"{vk}={res[vk][1]}" for vk, _, _ in variants))

    (OUT_DIR / "summary.json").write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    html_doc = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>6-DoF 마찰 원뿔 판정 조건별 비교 리포트</title>
<style>
  body {{ margin:0; font-family:"Noto Sans CJK KR","Pretendard",system-ui,sans-serif; background:#f8fafc; color:#0f172a; line-height:1.58; }}
  .wrap {{ max-width:1380px; margin:0 auto; padding:24px 18px 60px; }}
  header {{ background:#0f172a; color:#f8fafc; padding:22px 26px; border-radius:14px; margin-bottom:18px; }}
  header h1 {{ margin:0 0 6px; font-size:21px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:13.5px; }}
  header a {{ color:#7dd3fc; text-decoration:none; font-weight:700; }}
  .note {{ background:#eff6ff; border-left:4px solid #2563eb; padding:11px 15px; border-radius:6px; font-size:13.4px; margin-bottom:18px; color:#1e3a8a; }}
  .box {{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:16px; margin-bottom:20px; overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.8px; }}
  th, td {{ border-bottom:1px solid #e2e8f0; padding:9px 8px; text-align:left; vertical-align:top; }}
  th {{ background:#f1f5f9; }}
  .badge {{ display:inline-block; padding:2px 6px; border-radius:5px; font-size:11px; font-weight:700; margin-bottom:3px; }}
  .ok {{ background:#ccfbf1; color:#0f766e; }} .warn {{ background:#ffedd5; color:#c2410c; }} .bad {{ background:#fee2e2; color:#b91c1c; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:18px; margin-bottom:22px; }}
  .card h2 {{ margin:0 0 8px; font-size:17px; }}
  .card h2 small {{ color:#475569; font-weight:500; }}
  .desc {{ margin:0 0 12px; font-size:13.8px; color:#334155; background:#f8fafc; border-left:3px solid #64748b; padding:8px 12px; border-radius:4px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:14px; }}
  @media (max-width:920px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  figure {{ margin:0; background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:6px; }}
  figure img {{ width:100%; height:auto; display:block; border-radius:5px; }}
  figcaption {{ margin-top:5px; font-size:12px; color:#475569; text-align:center; }}
</style></head><body><div class="wrap">
<header>
  <h1>6-DoF 마찰 원뿔 판정 조건별 비교 리포트</h1>
  <p>동일한 충돌·자유공간 통과 후보 풀 기준 읽기 전용 어블레이션 (<code>grasp_6dof_gpg.py</code> 미수정) · <a href="guide.html">→ 개념 및 결함 설명 가이드(guide.html)</a></p>
</header>
<div class="note">
  <b>비교 조건:</b>
  ① <code>base</code>: 기존 구현(부호 무시 <code>abs</code> · 상위 3점 · 마찰각 48.0° · <code>span_fallback</code> 허용) /
  ② <code>48°</code>: 부호 포함 · 중앙값 · 마찰각 48.0° (<code>μ≈1.11</code>) /
  ③ <code>36.9°</code>: 부호 포함 · 중앙값 · 마찰각 36.9° (보수적 패드 마찰 <code>μ=0.75</code>) /
  ④ <code>26.6°</code>: 부호 포함 · 중앙값 · 마찰각 26.6° (<code>μ=0.50</code>).
  표면 법선 <code>n</code>은 외부 방향을 유지하며, 마찰 원뿔은 그리퍼 패드가 물체를 누르는 <b>내부 방향(<code>-n</code>)</b> 기준으로 그렸습니다.
</div>
<div class="box">
  <table><thead><tr>
    <th style="width:20%">대상 사례</th>
    <th style="width:20%">base (기존)<br><small>abs · 상위 3점 · 48.0° · span 허용</small></th>
    <th style="width:20%">48.0°<br><small>부호 포함 · 중앙값 · μ≈1.11</small></th>
    <th style="width:20%">36.9°<br><small>부호 포함 · 중앙값 · μ=0.75</small></th>
    <th style="width:20%">26.6°<br><small>부호 포함 · 중앙값 · μ=0.50</small></th>
  </tr></thead><tbody>{''.join(tr_html)}</tbody></table>
</div>
{''.join(cards_html)}
</div></body></html>"""
    (OUT_DIR / "report.html").write_text(html_doc, encoding="utf-8")
    print(f"Saved {OUT_DIR / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
