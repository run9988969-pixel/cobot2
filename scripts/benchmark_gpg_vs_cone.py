#!/usr/bin/env python3
"""실측 Gazebo 스냅샷 6종 대상 `camera_cone`(현행 I-13) vs `gpg_6dof`(클린시트 순수 6-DoF) A/B 벤치마크.

입력 분리 원칙:
  - 인지 어댑터(GT Oracle + 4mm 단순 팽창 제외)가 `(target_cloud, scene_cloud)`를 만든다.
  - `gpg_6dof`에는 `floor_z_m`/`support_z_m`을 일절 전달하지 않는다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image as PILImage
from scipy.spatial.transform import Rotation

from cobot2_perception.grasp_6dof_gpg import Gpg6DConfig, select_grasps_gpg_6dof
from cobot2_perception.grasp_6dof_selector import Grasp6DConfig
from cobot2_perception.grasp_geometry import estimate_grasp_from_cloud_base
from cobot2_perception.grasp_overlay import render_grasp_overlay
from cobot2_perception.grasp_types import GraspEstimate
from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter, compute_rg2_link_transforms
from eval_gt_vs_cc_ablation import FRUIT_SCENE_SPECS, _backproject_full, _points_in_spec, _project_point


def _draw_rg2(ax, sf: UrdfMeshSelfFilter, p_grasp, quat_xyzw, open_w_m: float):
    R = Rotation.from_quat(quat_xyzw).as_matrix()
    z_appr = R[:, 2]
    tip_z = 0.214
    tfs0 = compute_rg2_link_transforms(np.eye(4), width_m=open_w_m)
    tips = sf.fingertip_points_base(tfs0)
    if tips is not None:
        tip_z = float(0.5 * (tips[0][2] + tips[1][2]))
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
        ax.add_collection3d(Poly3DCollection(tris, facecolor=fc, edgecolor=lc, linewidths=0.15, alpha=0.36))


def _render_gpg_3d(pts_scene, cols_scene, pts_obj, cam_pos, cand, top_cands, sf, azim, elev, title, out_png):
    fig = plt.figure(figsize=(7.2, 5.8), dpi=115)
    ax = fig.add_subplot(111, projection="3d")
    center = np.array(cand.grasp_center_m, dtype=np.float64)
    m_loc = np.linalg.norm(pts_scene - center[None, :], axis=1) <= 0.24
    ps, cs = pts_scene[m_loc], cols_scene[m_loc]
    if ps.shape[0] > 4200:
        step = max(1, ps.shape[0] // 4200)
        ps, cs = ps[::step], cs[::step]
    ax.scatter(ps[:, 0], ps[:, 1], ps[:, 2], c=cs, s=3.0, alpha=0.52, depthshade=False)
    po = pts_obj[:: max(1, len(pts_obj) // 550)]
    ax.scatter(po[:, 0], po[:, 1], po[:, 2], c="#22c55e", s=7.5, alpha=0.62, label=f"target_cloud ({len(pts_obj)} pts)")

    for c in top_cands[1:5]:
        pc, zc = np.array(c.grasp_center_m), np.array(c.approach_axis)
        p0 = pc - 0.075 * zc
        ax.plot([p0[0], pc[0]], [p0[1], pc[1]], [p0[2], pc[2]], color="#64748b", lw=1.1, alpha=0.65)
    zb, yb = np.array(cand.approach_axis), np.array(cand.closing_axis)
    pb0 = center - 0.105 * zb
    ax.plot([pb0[0], center[0]], [pb0[1], center[1]], [pb0[2], center[2]], color="#dc2626", lw=3.0, label=f"GPG Best ({cand.source}, {cand.antipodal_mode})")
    hw = 0.5 * cand.width_m
    ax.plot(
        [center[0] - hw * yb[0], center[0] + hw * yb[0]],
        [center[1] - hw * yb[1], center[1] + hw * yb[1]],
        [center[2] - hw * yb[2], center[2] + hw * yb[2]],
        color="#10b981", lw=4.0, label=f"W={cand.width_m*1000:.1f}mm d={cand.grip_dist_m*1000:.1f}mm",
    )
    ax.scatter([center[0]], [center[1]], [center[2]], color="#dc2626", s=55)
    _draw_rg2(ax, sf, center, cand.quat_xyzw, cand.open_width_m)

    r = 0.16
    ax.set_xlim(center[0] - r, center[0] + r)
    ax.set_ylim(center[1] - r, center[1] + r)
    ax.set_zlim(center[2] - r + 0.02, center[2] + r + 0.02)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=9.0, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.0)
    fig.tight_layout()
    fig.savefig(out_png, dpi=115)
    plt.close(fig)


def main() -> int:
    out_dir = Path("runs/gpg_vs_cone_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    sf = UrdfMeshSelfFilter.from_rg2_urdf()
    gpg_cfg = Gpg6DConfig()
    cone_cfg = Grasp6DConfig(sampling_mode="camera_cone")

    groups = [
        ("runs/pineapple_3d_gif/snapshot.npz", ["pineapple", "banana", "apple"], 0.181),
        ("runs/table_objects_snapshot/snapshot.npz", ["orange", "watermelon_slice", "smartphone"], 0.099),
    ]
    rows: List[dict] = []
    for npz_p, objs, sup_z in groups:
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
            # 단순 1줄 4 mm 팽창으로 scene_cloud 생성
            m_2d = np.zeros(depth_m.shape[:2], dtype=np.uint8)
            m_2d[ok] = m_obj.astype(np.uint8)
            d_m = depth_m[m_2d > 0]
            z_med = float(np.median(d_m[np.isfinite(d_m) & (d_m >= 0.14)]))
            r_px = int(np.clip(round(0.004 * intr[0] / max(0.15, z_med)), 2, 12))
            excl_2d = cv2.dilate(m_2d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))) > 0
            scene_pts = pg[ok & (~excl_2d)]

            uv = _project_point(np.median(target_pts, axis=0), intr, T_bc)
            u, v = int(np.clip(uv[0], 0, 639)), int(np.clip(uv[1], 0, 479))
            obj_dir = out_dir / obj
            obj_dir.mkdir(exist_ok=True)

            # A: 현행 camera_cone
            sel_cone = []
            t0 = time.perf_counter()
            est_cone = estimate_grasp_from_cloud_base(
                target_pts, floor_z_m=sup_z, label=obj, source="gt_cone",
                all_roi_base=scene_pts, grasp_algorithm="local_antipodal_6dof",
                camera_pos_base=tuple(float(x) for x in cam_pos), config_6d=cone_cfg,
                selection_6d_out=sel_cone,
            )
            dt_cone = (time.perf_counter() - t0) * 1000.0
            cv2.imwrite(str(obj_dir / "01_cone_2d.png"), render_grasp_overlay(rgb, est_cone, intrinsics=intr, T_base_cam=T_bc, click_uv=(u, v)))

            # B: 클린시트 순수 6-DoF GPG (floor_z/support_z 미전달!)
            t0 = time.perf_counter()
            res_gpg = select_grasps_gpg_6dof(target_pts, scene_pts, camera_pos=cam_pos, self_filter=sf, config=gpg_cfg)
            dt_gpg = (time.perf_counter() - t0) * 1000.0

            row: Dict[str, object] = {
                "object": obj,
                "target_pts": int(len(target_pts)),
                "cone": {
                    "t_ms": round(dt_cone, 1),
                    "ok": bool(est_cone.grasp_ok),
                    "passed": sel_cone[0].passed_count if sel_cone else 0,
                    "total": sel_cone[0].total_evaluated if sel_cone else 0,
                    "W_mm": round(sel_cone[0].best.width_m * 1000.0, 1) if (sel_cone and sel_cone[0].best) else None,
                    "d_mm": round(sel_cone[0].best.grip_dist_m * 1000.0, 1) if (sel_cone and sel_cone[0].best) else None,
                    "score": sel_cone[0].best.score if (sel_cone and sel_cone[0].best) else None,
                },
                "gpg": {
                    "t_ms": round(dt_gpg, 1),
                    "ok": res_gpg.best is not None,
                    "passed": res_gpg.passed_count,
                    "total": res_gpg.total_evaluated,
                    "rejected": res_gpg.rejected_reasons,
                },
            }
            if res_gpg.best is not None:
                b = res_gpg.best
                row["gpg"].update({
                    "source": b.source,
                    "antipodal_mode": b.antipodal_mode,
                    "ang_l": b.antipodal_angle_l_deg,
                    "ang_r": b.antipodal_angle_r_deg,
                    "center_mm": [round(x * 1000.0, 1) for x in b.grasp_center_m],
                    "W_mm": round(b.width_m * 1000.0, 1),
                    "d_mm": round(b.grip_dist_m * 1000.0, 1),
                    "min_scene_mm": round(b.min_scene_dist_m * 1000.0, 1),
                    "score": b.score,
                    "parts": b.parts,
                })
                est_gpg = GraspEstimate(
                    grasp_ok=True,
                    name=f"{obj}[gpg]",
                    source=f"gpg_6dof:{b.antipodal_mode}",
                    position_m=(b.grasp_center_m[0], b.grasp_center_m[1], float(np.percentile(target_pts[:, 2], 99.0))),
                    quat_xyzw=b.quat_xyzw,
                    width_m=b.width_m,
                    height_m=max(0.005, float(np.percentile(target_pts[:, 2], 99.0) - np.percentile(target_pts[:, 2], 1.0))),
                    grasp_z_override_m=b.grasp_center_m[2],
                    score=b.score,
                )
                cv2.imwrite(str(obj_dir / "02_gpg_2d.png"), render_grasp_overlay(rgb, est_gpg, intrinsics=intr, T_base_cam=T_bc, click_uv=(u, v)))
                base_az = math.degrees(math.atan2(cam_pos[1] - b.grasp_center_m[1], cam_pos[0] - b.grasp_center_m[0]))
                t_str = f"{obj} [GPG 6-DoF] | {b.antipodal_mode} W={b.width_m*1000:.1f}mm d={b.grip_dist_m*1000:.1f}mm pass={res_gpg.passed_count}/{res_gpg.total_evaluated}"
                _render_gpg_3d(pa[::4], ca[::4], target_pts, cam_pos, b, res_gpg.top_candidates, sf, base_az + 90.0, 18.0, f"{t_str} [side90]", obj_dir / "03_gpg_side90.png")
                fdir = obj_dir / "frames_gpg"; fdir.mkdir(exist_ok=True)
                fps = []
                for i, daz in enumerate(range(-60, 300, 20)):
                    fp = fdir / f"f_{i:02d}.png"
                    _render_gpg_3d(pa[::4], ca[::4], target_pts, cam_pos, b, res_gpg.top_candidates, sf, base_az + daz, 22.0 + 8.0 * math.sin(math.radians(daz)), f"{t_str} (az={daz:+d}°)", fp)
                    fps.append(fp)
                imgs = [PILImage.open(p).convert("P", palette=PILImage.ADAPTIVE) for p in fps]
                imgs[0].save(obj_dir / "04_gpg_rotation.gif", save_all=True, append_images=imgs[1:], duration=420, loop=0)
            rows.append(row)
            print(f"[{obj:16s}] cone={row['cone']['t_ms']:6.1f}ms W={row['cone']['W_mm']} d={row['cone']['d_mm']} pass={row['cone']['passed']}/{row['cone']['total']} | gpg={row['gpg']['t_ms']:6.1f}ms ok={row['gpg']['ok']} W={row['gpg'].get('W_mm')} d={row['gpg'].get('d_mm')} mode={row['gpg'].get('antipodal_mode')} pass={row['gpg']['passed']}/{row['gpg']['total']}")

    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))

    # Summary chart
    objs = [r["object"] for r in rows]
    x = np.arange(len(objs)); w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=130)
    tc = [r["cone"]["t_ms"] / 1000.0 for r in rows]
    tg = [r["gpg"]["t_ms"] / 1000.0 for r in rows]
    ax1.bar(x - w / 2, tc, w, color="#38bdf8", alpha=0.85, label="camera_cone (I-13)")
    ax1.bar(x + w / 2, tg, w, color="#3fb950", alpha=0.85, label="gpg_6dof (Clean-Sheet)")
    for i, (vc, vg) in enumerate(zip(tc, tg)):
        ax1.text(i - w / 2, vc + 0.03, f"{vc:.2f}s", ha="center", fontsize=8)
        ax1.text(i + w / 2, vg + 0.03, f"{vg:.2f}s", ha="center", fontsize=8, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(objs, rotation=15)
    ax1.set_ylabel("Latency (s)"); ax1.set_title("Latency: camera_cone vs Clean-Sheet GPG 6-DoF", fontweight="bold")
    ax1.legend(); ax1.grid(axis="y", alpha=0.25); ax1.set_ylim(0, max(tc + tg) * 1.22)

    pc = [r["cone"]["passed"] for r in rows]
    pg_p = [r["gpg"]["passed"] for r in rows]
    ax2.bar(x - w / 2, pc, w, color="#38bdf8", alpha=0.85, label="camera_cone passed")
    ax2.bar(x + w / 2, pg_p, w, color="#a855f7", alpha=0.85, label="gpg_6dof passed")
    for i, (vc, vg) in enumerate(zip(pc, pg_p)):
        ax2.text(i - w / 2, vc + 3, f"{vc}", ha="center", fontsize=8)
        ax2.text(i + w / 2, vg + 3, f"{vg}", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(objs, rotation=15)
    ax2.set_ylabel("Valid Candidates"); ax2.set_title("Passed Candidates: camera_cone vs GPG 6-DoF", fontweight="bold")
    ax2.legend(); ax2.grid(axis="y", alpha=0.25); ax2.set_ylim(0, max(pc + pg_p) * 1.18)
    fig.tight_layout()
    fig.savefig(out_dir / "00_gpg_vs_cone_summary.png", dpi=130)
    plt.close(fig)
    print(f"SAVED {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
