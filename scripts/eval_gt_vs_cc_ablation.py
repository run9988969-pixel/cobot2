#!/usr/bin/env python3
"""Gazebo GT 객체 마스크(Oracle) vs 3D CC 클릭 분리 vs GT+D435i 노이즈 비교 검증 스크립트.

목적:
  - 인지(세그멘테이션) 품질과 6-DoF 파지 알고리즘 품질을 분리 측정한다.
  - GT는 오직 오프라인 평가 하네스(`scripts/`)에서만 사용하며 `cobot2_perception` 본 코드는 무수정 유지한다.

사용 예:
  python3 scripts/eval_gt_vs_cc_ablation.py --npz runs/pineapple_3d_gif/snapshot.npz --out-dir runs/gt_vs_cc_ablation --objects pineapple banana apple
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image as PILImage
from scipy.spatial.transform import Rotation

from cobot2_perception.grasp_6dof_selector import Grasp6DConfig, generate_approach_directions
from cobot2_perception.grasp_geometry import (
    estimate_grasp_from_cloud_base,
    estimate_grasp_from_rgbd_click,
)
from cobot2_perception.grasp_overlay import render_grasp_overlay
from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter, compute_rg2_link_transforms


# src/cobot2_sim/worlds/cobot2_scene_fruits.sdf + models/*/model.sdf 기준 형상/초기 포즈
# live poses는 --poses-json 으로 덮어쓸 수 있다.
FRUIT_SCENE_SPECS: Dict[str, dict] = {
    "work_table": {
        "pose": [0.56, 0.0, 0.084], "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
        "parts": [{"type": "box", "size": [0.56, 0.98, 0.030], "offset": [0, 0, 0], "rpy": [0, 0, 0]}],
    },
    "storage_box": {
        "pose": [0.44, 0.29, 0.099], "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
        "parts": [{"type": "box", "size": [0.36, 0.23, 0.082], "offset": [0, 0, 0.041], "rpy": [0, 0, 0]}],
    },
    "pineapple": {
        "pose": [0.41, 0.34, 0.217], "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
        "parts": [
            {"type": "cylinder", "radius": 0.032, "length": 0.072, "offset": [0, 0, 0.0], "rpy": [0, 0, 0]},
            {"type": "cylinder", "radius": 0.022, "length": 0.040, "offset": [0, 0, 0.052], "rpy": [0, 0, 0]},
        ],
    },
    "banana": {
        "pose": [0.37, 0.22, 0.195], "quat_xyzw": [0.0, 0.0, 0.12467473, 0.99219767],
        "parts": [
            {"type": "cylinder", "radius": 0.014, "length": 0.072, "offset": [0, 0, 0], "rpy": [0, 1.5708, 0]},
            {"type": "cylinder", "radius": 0.012, "length": 0.055, "offset": [-0.056, 0.012, 0], "rpy": [0, 1.5708, -0.38]},
            {"type": "cylinder", "radius": 0.012, "length": 0.055, "offset": [0.056, 0.012, 0], "rpy": [0, 1.5708, 0.38]},
        ],
    },
    "apple": {
        "pose": [0.55, 0.32, 0.217], "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
        "parts": [
            {"type": "sphere", "radius": 0.036, "offset": [0, 0, 0], "rpy": [0, 0, 0]},
            {"type": "cylinder", "radius": 0.003, "length": 0.016, "offset": [0, 0, 0.038], "rpy": [0, 0, 0]},
        ],
    },
    "orange": {
        "pose": [0.34, 0.02, 0.136], "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
        "parts": [
            {"type": "sphere", "radius": 0.037, "offset": [0, 0, 0], "rpy": [0, 0, 0]},
            {"type": "box", "size": [0.022, 0.012, 0.003], "offset": [0.010, 0, 0.037], "rpy": [0, 0.3, 0]},
        ],
    },
    "watermelon_slice": {
        "pose": [0.43, -0.12, 0.113], "quat_xyzw": [0.0, 0.0, 0.17410814, 0.98472654],
        "parts": [
            {"type": "box", "size": [0.110, 0.052, 0.028], "offset": [0, 0, 0], "rpy": [0, 0, 0]},
        ],
    },
    "smartphone": {
        "pose": [0.365, -0.22, 0.1035], "quat_xyzw": [0.0, 0.0, 0.04997917, 0.99875026],
        # collision(9mm) + visual screen + D435i/Gazebo depth spread(106~115mm) 포함
        "parts": [
            {"type": "box", "size": [0.150, 0.072, 0.016], "offset": [0, 0, 0.003], "rpy": [0, 0, 0]},
        ],
    },
}


def _points_in_spec(pts_base: np.ndarray, spec: dict, pad_m: float = 0.003) -> np.ndarray:
    t_obj = np.asarray(spec["pose"], dtype=np.float64)
    R_obj = Rotation.from_quat(spec["quat_xyzw"]).as_matrix()
    p_obj = (pts_base - t_obj[None, :]) @ R_obj
    inside = np.zeros(pts_base.shape[0], dtype=bool)
    for part in spec["parts"]:
        off = np.asarray(part["offset"], dtype=np.float64)
        R_p = Rotation.from_euler("xyz", part["rpy"]).as_matrix()
        q = (p_obj - off[None, :]) @ R_p
        ptype = part["type"]
        if ptype == "sphere":
            r = float(part["radius"]) + pad_m
            inside |= np.sum(q * q, axis=1) <= r * r
        elif ptype == "cylinder":
            r = float(part["radius"]) + pad_m
            hl = 0.5 * float(part["length"]) + pad_m
            inside |= ((q[:, 0] ** 2 + q[:, 1] ** 2) <= r * r) & (np.abs(q[:, 2]) <= hl)
        elif ptype == "box":
            hs = 0.5 * np.asarray(part["size"], dtype=np.float64) + pad_m
            inside |= np.all(np.abs(q) <= hs[None, :], axis=1)
    return inside


def _backproject_full(rgb: np.ndarray, depth_m: np.ndarray, intr, T_bc: np.ndarray):
    fx, fy, cx, cy = [float(x) for x in intr]
    h, w = depth_m.shape[:2]
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    zz = depth_m.astype(np.float64)
    ok = np.isfinite(zz) & (zz >= 0.14) & (zz <= 1.2)
    xx = (uu - cx) * zz / fx
    yy = (vv - cy) * zz / fy
    pts_cam = np.stack([xx, yy, zz], axis=-1)
    pts_base = pts_cam @ T_bc[:3, :3].T + T_bc[:3, 3][None, None, :]
    cols = rgb[:, :, ::-1].astype(np.float64) / 255.0
    return pts_base, cols, ok


def _project_point(p_base: np.ndarray, intr, T_bc: np.ndarray) -> Optional[Tuple[int, int]]:
    fx, fy, cx, cy = [float(x) for x in intr]
    p_cam = (np.asarray(p_base, dtype=np.float64) - T_bc[:3, 3]) @ T_bc[:3, :3]
    if p_cam[2] <= 0.05:
        return None
    u = int(round(fx * p_cam[0] / p_cam[2] + cx))
    v = int(round(fy * p_cam[1] / p_cam[2] + cy))
    return u, v


def _draw_rg2_mesh(ax, sf: UrdfMeshSelfFilter, p_grasp, quat_xyzw, open_w_m: float):
    R = Rotation.from_quat(quat_xyzw).as_matrix()
    z_appr = R[:, 2]
    tip_z = 0.214
    try:
        tip_z = float(sf.get_tip_z_for_width(open_w_m))
    except Exception:
        pass
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(p_grasp, dtype=np.float64) - tip_z * z_appr
    tfs = compute_rg2_link_transforms(T, width_m=open_w_m)
    for lname, (verts, faces) in sf.get_world_meshes(tfs, padding_m=0.0).items():
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            continue
        tris = verts[faces[:: max(1, len(faces) // 160)]]
        fc = "#0284c7" if "finger" in lname else "#94a3b8"
        lc = "#0f172a" if "finger" in lname else "#334155"
        ax.add_collection3d(Poly3DCollection(tris, facecolor=fc, edgecolor=lc, linewidths=0.15, alpha=0.35))


def _render_3d_panel(
    pts_scene, cols_scene, pts_obj, cam_pos, best, top_cands, sf, azim_deg, elev_deg, title, out_png
):
    fig = plt.figure(figsize=(7.2, 5.8), dpi=115)
    ax = fig.add_subplot(111, projection="3d")
    center = np.array(best.grasp_center_m, dtype=np.float64)
    m_loc = np.linalg.norm(pts_scene - center[None, :], axis=1) <= 0.25
    ps, cs = pts_scene[m_loc], cols_scene[m_loc]
    if ps.shape[0] > 4500:
        step = max(1, ps.shape[0] // 4500)
        ps, cs = ps[::step], cs[::step]
    ax.scatter(ps[:, 0], ps[:, 1], ps[:, 2], c=cs, s=3.0, alpha=0.55, depthshade=False)
    if pts_obj is not None and pts_obj.shape[0] > 0:
        po = pts_obj[:: max(1, pts_obj.shape[0] // 600)]
        ax.scatter(po[:, 0], po[:, 1], po[:, 2], c="#22c55e", s=7.5, alpha=0.6, label=f"Target ({len(pts_obj)} pts)")

    _, cam_ray = generate_approach_directions(np.median(pts_obj, axis=0) if len(pts_obj) else center, cam_pos, Grasp6DConfig())
    ray_start = center - 0.17 * cam_ray
    ax.plot([ray_start[0], center[0]], [ray_start[1], center[1]], [ray_start[2], center[2]], color="#f97316", linestyle="--", linewidth=2.0, label="Camera Ray (0°)")
    for c in top_cands[1:5]:
        pc, zc = np.array(c.grasp_center_m), np.array(c.approach_axis)
        p0 = pc - 0.075 * zc
        ax.plot([p0[0], pc[0]], [p0[1], pc[1]], [p0[2], pc[2]], color="#64748b", linewidth=1.1, alpha=0.65)
    zb, yb = np.array(best.approach_axis), np.array(best.closing_axis)
    pb0 = center - 0.105 * zb
    ax.plot([pb0[0], center[0]], [pb0[1], center[1]], [pb0[2], center[2]], color="#dc2626", linewidth=3.0, label=f"Best (cam={best.cam_angle_deg:.0f}°, tilt={best.tilt_deg:.0f}°)")
    hw = 0.5 * best.width_m
    ax.plot(
        [center[0] - hw * yb[0], center[0] + hw * yb[0]],
        [center[1] - hw * yb[1], center[1] + hw * yb[1]],
        [center[2] - hw * yb[2], center[2] + hw * yb[2]],
        color="#10b981", linewidth=4.0, label=f"W={best.width_m*1000:.1f}mm, d={best.grip_dist_m*1000:.1f}mm",
    )
    ax.scatter([center[0]], [center[1]], [center[2]], color="#dc2626", s=55)
    _draw_rg2_mesh(ax, sf, center, best.quat_xyzw, best.open_width_m)

    r = 0.16
    ax.set_xlim(center[0] - r, center[0] + r)
    ax.set_ylim(center[1] - r, center[1] + r)
    ax.set_zlim(center[2] - r + 0.02, center[2] + r + 0.02)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=elev_deg, azim=azim_deg)
    ax.set_title(title, fontsize=9.2, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.0)
    fig.tight_layout()
    fig.savefig(out_png, dpi=115)
    plt.close(fig)


def _summarize(mode_name: str, obj_name: str, dt_ms: float, n_pts: int, support_z_m: float, est, sel) -> dict:
    b = sel.best if sel is not None else None
    out = {
        "object": obj_name,
        "mode": mode_name,
        "t_est_ms": round(dt_ms, 1),
        "pts_obj_count": int(n_pts),
        "support_z_mm": round(support_z_m * 1000.0, 1),
        "grasp_ok": bool(est.grasp_ok),
        "passed": int(sel.passed_count) if sel else 0,
        "total_eval": int(sel.total_evaluated) if sel else 0,
        "rejected_reasons": dict(sel.rejected_reasons) if sel else {},
        "reason": est.reason,
    }
    if b is not None:
        out["best"] = {
            "center_mm": [round(x * 1000.0, 1) for x in b.grasp_center_m],
            "W_mm": round(b.width_m * 1000.0, 1),
            "d_mm": round(b.grip_dist_m * 1000.0, 1),
            "tilt_deg": b.tilt_deg,
            "cam_deg": b.cam_angle_deg,
            "roll_deg": b.roll_deg,
            "score": b.score,
            "anchor": b.anchor_kind,
            "parts": b.parts,
        }
    return out


def _run_one_object(
    obj_name: str,
    specs: Dict[str, dict],
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intr,
    T_bc: np.ndarray,
    floor_z_m: float,
    sf: UrdfMeshSelfFilter,
    out_dir: Path,
    noise_sigma_m: float,
    make_gif: bool,
    make_raw_cc_gif: bool = False,
    gif_duration_ms: int = 420,
    exclude_halo_m: float = 0.004,
) -> List[dict]:
    pts_grid, cols_grid, ok_grid = _backproject_full(rgb, depth_m, intr, T_bc)
    pts_all = pts_grid[ok_grid]
    cols_all = cols_grid[ok_grid]
    spec = specs[obj_name]
    obj_mask_all = _points_in_spec(pts_all, spec, pad_m=0.003)
    pts_obj_gt = pts_all[obj_mask_all]
    if pts_obj_gt.shape[0] < 20:
        print(f"[SKIP] {obj_name}: GT points visible = {pts_obj_gt.shape[0]}")
        return []

    # 지지면 높이: 물체 하단이 table(0.099) 위인지 storage_box(0.181) 위인지 자동 결정
    obj_min_z = float(np.percentile(pts_obj_gt[:, 2], 5.0))
    eff_support_z = 0.181 if obj_min_z >= 0.165 else floor_z_m

    # 클릭 픽셀: 물체 GT 점군의 중앙(가려지지 않은 실제 가시 픽셀) 투영
    click_pt = np.median(pts_obj_gt, axis=0)
    uv = _project_point(click_pt, intr, T_bc)
    if uv is None:
        return []
    u = int(np.clip(uv[0], 0, rgb.shape[1] - 1))
    v = int(np.clip(uv[1], 0, rgb.shape[0] - 1))
    cam_pos = T_bc[:3, 3]
    obj_dir = out_dir / obj_name
    obj_dir.mkdir(parents=True, exist_ok=True)
    results: List[dict] = []

    cfg6 = Grasp6DConfig(sampling_mode="camera_cone")
    # neighbor_roi for GT mode: exclude target mask + simple 1-line dilation halo (matching remote_seg)
    if exclude_halo_m > 0.0:
        m_2d = np.zeros(depth_m.shape[:2], dtype=np.uint8)
        m_2d[ok_grid] = obj_mask_all.astype(np.uint8)
        d_m = depth_m[m_2d > 0]
        d_ok = d_m[np.isfinite(d_m) & (d_m >= 0.14) & (d_m <= 1.2)]
        z_med = float(np.median(d_ok)) if d_ok.size > 0 else 0.45
        r_px = int(np.clip(round(float(exclude_halo_m) * float(intr[0]) / max(0.15, z_med)), 2, 12))
        k_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
        excl_2d = cv2.dilate(m_2d, k_h) > 0
        nb_gt = pts_grid[ok_grid & (~excl_2d)]
    else:
        nb_gt = pts_all[~obj_mask_all]

    # Mode 1: raw_cc (현재 비-seg 클릭 파이프라인 그대로)
    t0 = time.perf_counter()
    est_cc, dbg_cc = estimate_grasp_from_rgbd_click(
        depth_m, u, v, intr, T_bc,
        floor_z_m=floor_z_m, label=obj_name,
        grasp_algorithm="local_antipodal_6dof", config_6d=cfg6, return_debug=True,
    )
    dt_cc = (time.perf_counter() - t0) * 1000.0
    sel_cc = dbg_cc.get("selection_6d")
    pts_cc = dbg_cc.get("pts_obj")
    if pts_cc is None:
        pts_cc = np.empty((0, 3))
    results.append(_summarize("raw_cc", obj_name, dt_cc, len(pts_cc), floor_z_m, est_cc, sel_cc))
    ov_cc = render_grasp_overlay(rgb, est_cc, intrinsics=intr, T_base_cam=T_bc, click_uv=(u, v))
    cv2.imwrite(str(obj_dir / "01_raw_cc_2d.png"), ov_cc)
    if make_raw_cc_gif and sel_cc is not None and sel_cc.best is not None:
        bc = sel_cc.best
        base_az_c = math.degrees(math.atan2(cam_pos[1] - bc.grasp_center_m[1], cam_pos[0] - bc.grasp_center_m[0]))
        tc_str = (
            f"{obj_name} [raw_cc] | pts={len(pts_cc)} W={bc.width_m*1000:.1f}mm d={bc.grip_dist_m*1000:.1f}mm "
            f"cam={bc.cam_angle_deg:.0f}° tilt={bc.tilt_deg:.0f}° pass={sel_cc.passed_count}/{sel_cc.total_evaluated}"
        )
        _render_3d_panel(
            pts_all[::4], cols_all[::4], pts_cc, cam_pos, bc, sel_cc.top_candidates, sf,
            base_az_c, 22.0, f"{tc_str} [front]", obj_dir / "05_raw_cc_front.png",
        )
        _render_3d_panel(
            pts_all[::4], cols_all[::4], pts_cc, cam_pos, bc, sel_cc.top_candidates, sf,
            base_az_c + 90.0, 18.0, f"{tc_str} [side90]", obj_dir / "05_raw_cc_side90.png",
        )
        fdir_c = obj_dir / "frames_raw_cc"
        fdir_c.mkdir(exist_ok=True)
        fps_c = []
        for i, daz in enumerate(range(-60, 300, 20)):
            fp = fdir_c / f"f_{i:02d}.png"
            _render_3d_panel(
                pts_all[::4], cols_all[::4], pts_cc, cam_pos, bc, sel_cc.top_candidates, sf,
                base_az_c + daz, 22.0 + 8.0 * math.sin(math.radians(daz)), f"{tc_str} (az={daz:+d}°)", fp,
            )
            fps_c.append(fp)
        imgs_c = [PILImage.open(p).convert("P", palette=PILImage.ADAPTIVE) for p in fps_c]
        imgs_c[0].save(obj_dir / "05_raw_cc_rotation.gif", save_all=True, append_images=imgs_c[1:], duration=gif_duration_ms, loop=0)

    # Mode 2: gt_oracle (GT 마스크 직입력, 테이블/박스 평면은 ROI에 포함하되 support_z는 floor_z로 동일 조건 비교)
    # Also compute Mode 2b: gt_oracle_box_sup (실제 지지면 높이 0.181 m 전달 — 완벽 인지 상한선)
    for m_tag, sup_z, sigma in [
        ("gt_oracle", eff_support_z, 0.0),
        ("gt_oracle_noisy", eff_support_z, noise_sigma_m),
    ]:
        if sigma > 0.0:
            rng = np.random.default_rng(42)
            # D435i 스타일 깊이 방향 노이즈 (시선 단위벡터 방향 가우시안)
            rays = pts_obj_gt - cam_pos[None, :]
            rays = rays / np.maximum(1e-6, np.linalg.norm(rays, axis=1, keepdims=True))
            p_in = pts_obj_gt + rng.normal(0.0, sigma, size=(len(pts_obj_gt), 1)) * rays
        else:
            p_in = pts_obj_gt
        sel_holder = []
        t0 = time.perf_counter()
        est_gt = estimate_grasp_from_cloud_base(
            p_in,
            floor_z_m=sup_z,
            label=obj_name,
            source=f"gazebo_{m_tag}",
            all_roi_base=nb_gt,
            grasp_algorithm="local_antipodal_6dof",
            camera_pos_base=tuple(float(x) for x in cam_pos),
            config_6d=cfg6,
            selection_6d_out=sel_holder,
        )
        dt_gt = (time.perf_counter() - t0) * 1000.0
        sel_gt = sel_holder[0] if sel_holder else None
        results.append(_summarize(m_tag, obj_name, dt_gt, len(p_in), sup_z, est_gt, sel_gt))
        ov_gt = render_grasp_overlay(rgb, est_gt, intrinsics=intr, T_base_cam=T_bc, click_uv=(u, v))
        cv2.imwrite(str(obj_dir / f"02_{m_tag}_2d.png"), ov_gt)

        if m_tag == "gt_oracle" and sel_gt is not None and sel_gt.best is not None:
            b = sel_gt.best
            base_az = math.degrees(math.atan2(cam_pos[1] - b.grasp_center_m[1], cam_pos[0] - b.grasp_center_m[0]))
            t_str = (
                f"{obj_name} [{m_tag}] | W={b.width_m*1000:.1f}mm d={b.grip_dist_m*1000:.1f}mm "
                f"cam={b.cam_angle_deg:.0f}° tilt={b.tilt_deg:.0f}° roll={b.roll_deg:.0f}° "
                f"pass={sel_gt.passed_count}/{sel_gt.total_evaluated}"
            )
            _render_3d_panel(
                pts_all[::4], cols_all[::4], p_in, cam_pos, b, sel_gt.top_candidates, sf,
                base_az, 22.0, f"{t_str} [front]", obj_dir / "03_gt_front.png",
            )
            _render_3d_panel(
                pts_all[::4], cols_all[::4], p_in, cam_pos, b, sel_gt.top_candidates, sf,
                base_az + 90.0, 18.0, f"{t_str} [side90]", obj_dir / "03_gt_side90.png",
            )
            _render_3d_panel(
                pts_all[::4], cols_all[::4], p_in, cam_pos, b, sel_gt.top_candidates, sf,
                base_az, 72.0, f"{t_str} [top]", obj_dir / "03_gt_top.png",
            )
            if make_gif:
                fdir = obj_dir / "frames_gt"
                fdir.mkdir(exist_ok=True)
                fps = []
                for i, daz in enumerate(range(-60, 300, 20)):
                    fp = fdir / f"f_{i:02d}.png"
                    _render_3d_panel(
                        pts_all[::4], cols_all[::4], p_in, cam_pos, b, sel_gt.top_candidates, sf,
                        base_az + daz, 22.0 + 8.0 * math.sin(math.radians(daz)), f"{t_str} (az={daz:+d}°)", fp,
                    )
                    fps.append(fp)
                imgs = [PILImage.open(p).convert("P", palette=PILImage.ADAPTIVE) for p in fps]
                imgs[0].save(obj_dir / "04_gt_rotation.gif", save_all=True, append_images=imgs[1:], duration=gif_duration_ms, loop=0)

    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--objects", nargs="+", required=True)
    ap.add_argument("--noise-sigma-mm", type=float, default=1.5)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--raw-cc-gif", action="store_true", help="raw_cc 오분류 점군도 3D 정면/측면 PNG 및 회전 GIF로 저장")
    ap.add_argument("--gif-duration-ms", type=int, default=420, help="GIF 프레임당 표시 시간(ms)")
    ap.add_argument("--exclude-halo-mm", type=float, default=4.0, help="GT 주변 환경(nb_gt)에서 제외할 단순 1줄 팽창 반경(mm)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.npz, allow_pickle=True)
    rgb, depth_m = d["rgb"], d["depth_m"]
    intr = tuple(float(x) for x in d["intr"])
    T_bc = d["T_base_cam"]
    floor_z_m = float(d["floor_z_m"][0])
    sf = UrdfMeshSelfFilter.from_rg2_urdf()

    all_res: List[dict] = []
    for obj in args.objects:
        all_res.extend(
            _run_one_object(
                obj, FRUIT_SCENE_SPECS, rgb, depth_m, intr, T_bc, floor_z_m, sf,
                out_dir, args.noise_sigma_mm * 0.001, args.gif, args.raw_cc_gif, args.gif_duration_ms,
                args.exclude_halo_mm * 0.001,
            )
        )
    (out_dir / "ablation_summary.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False))
    print(json.dumps(all_res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
