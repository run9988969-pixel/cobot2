#!/usr/bin/env python3
"""단일 RGB-D+TF 스냅샷(.npz)으로 6-DoF 파지점·RG2 7-링크 STL·후보/기각 사유를 3D 회전 GIF로 렌더링한다.

사용 예:
  python3 scripts/render_grasp_3d_gif.py --npz runs/pineapple_3d_gif/snapshot.npz --u 375 --v 210 --out-dir runs/pineapple_3d_gif
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image as PILImage
from scipy.spatial.transform import Rotation

from cobot2_perception.grasp_6dof_selector import Grasp6DConfig, generate_approach_directions
from cobot2_perception.grasp_geometry import estimate_grasp_from_rgbd_click
from cobot2_perception.grasp_overlay import render_grasp_overlay
from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter, compute_rg2_link_transforms


def _backproject_colored_cloud(rgb_bgr: np.ndarray, depth_m: np.ndarray, intr, T_bc: np.ndarray, stride: int = 3):
    fx, fy, cx, cy = [float(x) for x in intr]
    h, w = depth_m.shape[:2]
    us = np.arange(0, w, stride)
    vs = np.arange(0, h, stride)
    uu, vv = np.meshgrid(us, vs)
    zz = depth_m[vv, uu].astype(np.float64)
    ok = np.isfinite(zz) & (zz >= 0.14) & (zz <= 1.2)
    uu, vv, zz = uu[ok], vv[ok], zz[ok]
    xx = (uu - cx) * zz / fx
    yy = (vv - cy) * zz / fy
    pts_cam = np.column_stack([xx, yy, zz])
    pts_base = pts_cam @ T_bc[:3, :3].T + T_bc[:3, 3][None, :]
    cols = rgb_bgr[vv, uu, ::-1].astype(np.float64) / 255.0
    return pts_base, cols


def _draw_rg2_mesh(ax, sf: UrdfMeshSelfFilter, p_grasp, quat_xyzw, open_w_m: float, color="#1f77b4", alpha=0.40):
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
    meshes = sf.get_world_meshes(tfs, padding_m=0.0)
    for lname, (verts, faces) in meshes.items():
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            continue
        tris = verts[faces[:: max(1, len(faces) // 180)]]
        lc = "#0f172a" if "finger" in lname else "#334155"
        fc = "#0284c7" if "finger" in lname else color
        poly = Poly3DCollection(tris, facecolor=fc, edgecolor=lc, linewidths=0.15, alpha=alpha)
        ax.add_collection3d(poly)


def _render_frame(
    pts_scene, cols_scene, pts_obj, cam_pos, best, top_cands, cam_ray, sf, azim_deg, elev_deg, title, out_png
):
    fig = plt.figure(figsize=(8.0, 6.4), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    center = np.array(best.grasp_center_m, dtype=np.float64)
    # Keep local 24 cm radius scene around target so banana/apple/box/pineapple all show cleanly
    m_loc = np.linalg.norm(pts_scene - center[None, :], axis=1) <= 0.26
    ps, cs = pts_scene[m_loc], cols_scene[m_loc]
    if ps.shape[0] > 5000:
        step = max(1, ps.shape[0] // 5000)
        ps, cs = ps[::step], cs[::step]
    ax.scatter(ps[:, 0], ps[:, 1], ps[:, 2], c=cs, s=3.5, alpha=0.65, depthshade=False)

    # Highlight segmented target points with cyan outline dots
    if pts_obj is not None and pts_obj.shape[0] > 0:
        po = pts_obj[:: max(1, pts_obj.shape[0] // 700)]
        ax.scatter(po[:, 0], po[:, 1], po[:, 2], c="#22c55e", s=7.0, alpha=0.45, label="Segmented Target")

    # Draw camera viewing ray (dashed orange)
    ray_start = center - 0.19 * cam_ray
    ax.plot(
        [ray_start[0], center[0]], [ray_start[1], center[1]], [ray_start[2], center[2]],
        color="#f97316", linestyle="--", linewidth=2.2, label="Camera Ray (cam=0°)",
    )
    ax.scatter([ray_start[0]], [ray_start[1]], [ray_start[2]], color="#f97316", s=45, marker="^")

    # Draw top-5 alternative approach vectors (gray)
    for c in top_cands[1:6]:
        p_c = np.array(c.grasp_center_m)
        z_c = np.array(c.approach_axis)
        p0 = p_c - 0.08 * z_c
        ax.plot([p0[0], p_c[0]], [p0[1], p_c[1]], [p0[2], p_c[2]], color="#64748b", linewidth=1.2, alpha=0.7)

    # Winning grasp center + approach vector + closing axis
    z_b = np.array(best.approach_axis)
    y_b = np.array(best.closing_axis)
    pb0 = center - 0.11 * z_b
    ax.plot([pb0[0], center[0]], [pb0[1], center[1]], [pb0[2], center[2]], color="#dc2626", linewidth=3.0, label=f"Best Approach (cam={best.cam_angle_deg:.0f}°, tilt={best.tilt_deg:.0f}°)")
    half_w = 0.5 * best.width_m
    ax.plot(
        [center[0] - half_w * y_b[0], center[0] + half_w * y_b[0]],
        [center[1] - half_w * y_b[1], center[1] + half_w * y_b[1]],
        [center[2] - half_w * y_b[2], center[2] + half_w * y_b[2]],
        color="#10b981", linewidth=4.0, label=f"Closing Width W={best.width_m*1000:.1f}mm",
    )
    ax.scatter([center[0]], [center[1]], [center[2]], color="#dc2626", s=65, marker="o", zorder=10)

    # RG2 7-link STL mesh at winning grasp pose
    _draw_rg2_mesh(ax, sf, center, best.quat_xyzw, best.open_width_m, color="#94a3b8", alpha=0.35)

    r = 0.17
    ax.set_xlim(center[0] - r, center[0] + r)
    ax.set_ylim(center[1] - r, center[1] + r)
    ax.set_zlim(center[2] - r + 0.02, center[2] + r + 0.02)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=elev_deg, azim=azim_deg)
    ax.set_title(title, fontsize=10.0, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--u", type=int, required=True)
    ap.add_argument("--v", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default="pineapple")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.npz, allow_pickle=True)
    rgb = d["rgb"]
    depth_m = d["depth_m"]
    intr = tuple(float(x) for x in d["intr"])
    T_bc = d["T_base_cam"]
    floor_z_m = float(d["floor_z_m"][0])
    cam_pos = T_bc[:3, 3]

    sf = UrdfMeshSelfFilter.from_rg2_urdf()
    pts_scene, cols_scene = _backproject_colored_cloud(rgb, depth_m, intr, T_bc, stride=2)

    t0 = time.perf_counter()
    est, dbg = estimate_grasp_from_rgbd_click(
        depth_m, args.u, args.v, intr, T_bc,
        floor_z_m=floor_z_m, label=args.label,
        grasp_algorithm="local_antipodal_6dof",
        config_6d=Grasp6DConfig(sampling_mode="camera_cone"),
        return_debug=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    sel = dbg["selection_6d"]
    best = sel.best

    # Save 2D overlay
    ov = render_grasp_overlay(rgb, est, intrinsics=intr, T_base_cam=T_bc, click_uv=(args.u, args.v))
    cv2.imwrite(str(out_dir / "01_2d_overlay.png"), ov)

    pts_obj = dbg.get("pts_obj")
    if pts_obj is None:
        pts_obj = np.empty((0, 3), dtype=np.float64)
    _, cam_ray = generate_approach_directions(np.median(pts_obj, axis=0) if len(pts_obj) else np.array(best.grasp_center_m), cam_pos, Grasp6DConfig())

    diag = {
        "click_uv": [args.u, args.v],
        "t_est_ms": round(dt_ms, 1),
        "cam_pos_base": [round(float(x), 4) for x in cam_pos],
        "floor_z_m": floor_z_m,
        "pts_obj_count": int(len(pts_obj)),
        "passed": sel.passed_count,
        "total_eval": sel.total_evaluated,
        "rejected_reasons": sel.rejected_reasons,
        "best": {
            "grasp_center_mm": [round(x * 1000.0, 1) for x in best.grasp_center_m],
            "width_mm": round(best.width_m * 1000.0, 1),
            "grip_dist_mm": round(best.grip_dist_m * 1000.0, 1),
            "tilt_deg": best.tilt_deg,
            "cam_angle_deg": best.cam_angle_deg,
            "roll_deg": best.roll_deg,
            "score": best.score,
            "parts": best.parts,
            "anchor_kind": best.anchor_kind,
        },
        "top_5": [
            {
                "center_mm": [round(x * 1000.0, 1) for x in c.grasp_center_m],
                "W_mm": round(c.width_m * 1000.0, 1),
                "d_mm": round(c.grip_dist_m * 1000.0, 1),
                "tilt": c.tilt_deg,
                "cam": c.cam_angle_deg,
                "roll": c.roll_deg,
                "score": c.score,
                "parts": c.parts,
            }
            for c in sel.top_candidates[:5]
        ],
    }
    (out_dir / "diagnostics.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False))
    print(json.dumps(diag, indent=2, ensure_ascii=False))

    # Render rotating 3D frames (full 360° in 15° steps = 24 smooth frames, starting facing the camera!)
    base_az = math.degrees(math.atan2(cam_pos[1] - best.grasp_center_m[1], cam_pos[0] - best.grasp_center_m[0]))
    frame_paths = []
    frames_dir = out_dir / "frames_3d"
    frames_dir.mkdir(exist_ok=True)
    title_base = (
        f"{args.label} 6-DoF | W={best.width_m*1000:.1f}mm d={best.grip_dist_m*1000:.1f}mm "
        f"cam={best.cam_angle_deg:.0f}° tilt={best.tilt_deg:.0f}° pass={sel.passed_count}/{sel.total_evaluated}"
    )
    for i, delta in enumerate(range(-60, 300, 15)):
        az = base_az + delta
        elev = 22.0 + 10.0 * math.sin(math.radians(delta))
        fp = frames_dir / f"f_{i:02d}.png"
        _render_frame(pts_scene, cols_scene, pts_obj, cam_pos, best, sel.top_candidates, cam_ray, sf, az, elev, f"{title_base} (az={delta:+d}°)", fp)
        frame_paths.append(fp)

    # Save key static side/front/top views as individual full-res PNGs too
    for tag, daz, el in [("view_front", 0, 22), ("view_side90", 90, 18), ("view_top", 0, 72)]:
        _render_frame(pts_scene, cols_scene, pts_obj, cam_pos, best, sel.top_candidates, cam_ray, sf, base_az + daz, el, f"{title_base} [{tag}]", out_dir / f"02_{tag}.png")

    imgs = [PILImage.open(p).convert("P", palette=PILImage.ADAPTIVE) for p in frame_paths]
    gif_path = out_dir / "03_3d_rotation.gif"
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=420, loop=0)
    print(f"SAVED {gif_path} ({len(imgs)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
