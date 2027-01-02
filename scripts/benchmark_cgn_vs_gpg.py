#!/usr/bin/env python3
"""runs/live_clicks/ 스냅샷 대상 gpg_6dof vs Contact-GraspNet(raw / filtered) 오프라인 비교.

사용 예:
  # GPU PC에서 실제 Contact-GraspNet 체크포인트로 비교
  python3 scripts/benchmark_cgn_vs_gpg.py --checkpoint-dir /path/to/cgn_ckpt

  # CPU 전용 환경에서 파이프라인·집계·시각화 스모크 검증
  python3 scripts/benchmark_cgn_vs_gpg.py --mock --limit 6
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src/cobot2_perception") not in sys.path:  # guard:allow (standalone benchmark CLI)
    sys.path.insert(0, str(REPO / "src/cobot2_perception"))  # guard:allow

from cobot2_perception.grasp_6dof_gpg import (
    Gpg6DConfig,
    _get_self_filter,
    select_grasps_gpg_6dof,
)
from cobot2_perception.grasp_cgn_backend import (
    CgnConfig,
    ContactGraspNetBackend,
    select_cgn_grasp,
)
from cobot2_perception.grasp_geometry import make_wrist_reach_checker

SDF_WIDTH_MM: Dict[str, float] = {
    "apple": 72.0,
    "orange": 74.0,
    "banana": 28.0,
    "pineapple": 64.0,
    "smartphone": 72.0,
    "watermelon_slice": 52.0,
}

# M0609 + Gazebo GripperDA_v2 기본값 (실기 비교 시 --tcp-z-m 0.208 지정)
SHOULDER_Z_M = 0.1345
MAX_REACH_M = 0.779
FLANGE_D6_M = 0.121
PRE_GRASP_OFFSET_M = 0.120


def wrist_margin_mm(p_tcp: np.ndarray, z_appr: np.ndarray, tcp_z_m: float) -> float:
    p_pre = p_tcp - PRE_GRASP_OFFSET_M * z_appr
    wc = p_pre - (FLANGE_D6_M + tcp_z_m) * z_appr
    return (MAX_REACH_M - float(np.linalg.norm(wc - np.array([0.0, 0.0, SHOULDER_Z_M])))) * 1000.0


def load_snapshot(snap_dir: Path):
    meta = json.loads((snap_dir / "meta.json").read_text())
    dm = np.load(snap_dir / "depth_m.npy").astype(np.float64)
    mask = cv2.imread(str(snap_dir / "mask.png"), cv2.IMREAD_GRAYSCALE)
    fx, fy, cx, cy = meta["intrinsics_fx_fy_cx_cy"]
    T = np.asarray(meta["T_base_cam"], dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    ys, xs = np.where((mask > 127) & np.isfinite(dm) & (dm > 0.05) & (dm < 1.5))
    z_t = dm[ys, xs]
    target_pts = np.column_stack([(xs - cx) * z_t / fx, (ys - cy) * z_t / fy, z_t]) @ R.T + t

    y0, y1 = max(0, int(ys.min()) - 80), min(dm.shape[0], int(ys.max()) + 80)
    x0, x1 = max(0, int(xs.min()) - 80), min(dm.shape[1], int(xs.max()) + 80)
    roi_d, roi_m = dm[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    ry, rx = np.where((roi_m <= 127) & np.isfinite(roi_d) & (roi_d > 0.05) & (roi_d < 1.5))
    if ry.size > 16000:
        step = max(1, ry.size // 16000)
        ry, rx = ry[::step], rx[::step]
    zs = roi_d[ry, rx]
    scene_pts = np.column_stack([(rx + x0 - cx) * zs / fx, (ry + y0 - cy) * zs / fy, zs]) @ R.T + t
    return meta, dm, mask, (float(fx), float(fy), float(cx), float(cy)), T, target_pts, scene_pts


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark gpg_6dof vs Contact-GraspNet on live_clicks snapshots")
    ap.add_argument("--snapshots-dir", type=Path, default=REPO / "runs/live_clicks")
    ap.add_argument("--out-dir", type=Path, default=REPO / "runs/cgn_vs_gpg")
    ap.add_argument("--checkpoint-dir", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--tcp-z-m", type=float, default=0.222)
    ap.add_argument("--min-reach-margin-m", type=float, default=0.050)
    ap.add_argument("--mock", action="store_true", help="Use deterministic CPU mock backend for pipeline check")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of snapshots")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dirs = sorted(p for p in args.snapshots_dir.iterdir() if p.is_dir() and (p / "meta.json").is_file())
    if args.limit > 0:
        snap_dirs = snap_dirs[: args.limit]
    if not snap_dirs:
        raise SystemExit(f"No snapshots found under {args.snapshots_dir}")

    sf = _get_self_filter(None)
    if sf is None:
        print(
            "[WARN] UrdfMeshSelfFilter(7-link RG2 STL)를 로드하지 못했습니다 "
            "(source scripts/ros_env.sh 필요) — STL/평면 충돌 검사가 생략됩니다.",
            file=sys.stderr,
        )
    else:
        print(f"[INFO] UrdfMeshSelfFilter loaded: {len(sf.hulls)} RG2 STL links")
    checker = make_wrist_reach_checker(
        shoulder_z_m=SHOULDER_Z_M,
        max_reach_m=MAX_REACH_M,
        flange_plus_tcp_m=FLANGE_D6_M + float(args.tcp_z_m),
        pre_grasp_offset_m=PRE_GRASP_OFFSET_M,
        min_margin_m=float(args.min_reach_margin_m),
    )
    cgn_cfg_raw = CgnConfig(
        checkpoint_dir=args.checkpoint_dir,
        filter_mode="raw",
        device=args.device,
        mock_mode=bool(args.mock),
    )
    cgn_cfg_filt = CgnConfig(
        checkpoint_dir=args.checkpoint_dir,
        filter_mode="filtered",
        device=args.device,
        mock_mode=bool(args.mock),
    )
    backend = ContactGraspNetBackend(cgn_cfg_filt)

    csv_rows: List[dict] = []
    for idx, sd in enumerate(snap_dirs, 1):
        meta, dm, mask, intr, T, target_pts, scene_pts = load_snapshot(sd)
        lbl = str(meta.get("label", "unknown"))
        sdf_w = SDF_WIDTH_MM.get(lbl)
        cam_p = T[:3, 3]
        obj_c = 0.5 * (np.percentile(target_pts, 2.0, axis=0) + np.percentile(target_pts, 98.0, axis=0))
        ray = obj_c - cam_p
        ray /= max(1e-9, float(np.linalg.norm(ray)))

        # 1) gpg_6dof baseline (with identical reach checker)
        t0 = time.perf_counter()
        sel_g = select_grasps_gpg_6dof(
            target_pts, scene_pts,
            camera_pos=cam_p,
            depth_visibility=(dm, intr, T),
            self_filter=sf,
            ik_checker=checker,
            config=Gpg6DConfig(),
        )
        t_g = (time.perf_counter() - t0) * 1000.0
        bg = sel_g.best
        csv_rows.append({
            "snapshot": sd.name,
            "label": lbl,
            "method": "gpg_6dof",
            "ok": bg is not None,
            "time_ms": round(t_g, 1),
            "width_mm": "" if bg is None else round(bg.width_m * 1000.0, 1),
            "width_err_mm": "" if (bg is None or sdf_w is None) else round(bg.width_m * 1000.0 - sdf_w, 1),
            "ang_cam_deg": "" if bg is None else round(math.degrees(math.acos(float(np.clip(np.dot(bg.approach_axis, ray), -1.0, 1.0)))), 1),
            "pre_margin_mm": "" if bg is None else round(wrist_margin_mm(np.array(bg.grasp_center_m), np.array(bg.approach_axis), args.tcp_z_m), 1),
            "passed": sel_g.passed_count,
            "total": sel_g.total_evaluated,
        })

        # 2) Contact-GraspNet raw & filtered (single inference shared!)
        raw_cands, infer_ms = backend.predict(depth_m=dm, intrinsics=intr, target_mask=mask, T_base_cam=T)
        for mname, cfg_m in (("cgn_raw", cgn_cfg_raw), ("cgn_filtered", cgn_cfg_filt)):
            sel_c = select_cgn_grasp(
                raw_cands,
                target_pts_base=target_pts,
                scene_pts_base=scene_pts,
                depth_visibility=(dm, intr, T),
                self_filter=sf,
                ik_checker=checker,
                config=cfg_m,
                model_name=backend.model_name,
                inference_ms=infer_ms,
            )
            bc = sel_c.best
            csv_rows.append({
                "snapshot": sd.name,
                "label": lbl,
                "method": mname,
                "ok": bc is not None,
                "time_ms": round(infer_ms, 1),
                "width_mm": "" if bc is None else round(bc.width_m * 1000.0, 1),
                "width_err_mm": "" if (bc is None or sdf_w is None) else round(bc.width_m * 1000.0 - sdf_w, 1),
                "ang_cam_deg": "" if bc is None else round(math.degrees(math.acos(float(np.clip(np.dot(bc.approach_axis, ray), -1.0, 1.0)))), 1),
                "pre_margin_mm": "" if bc is None else round(wrist_margin_mm(np.array(bc.grasp_center_m), np.array(bc.approach_axis), args.tcp_z_m), 1),
                "passed": sel_c.passed_count,
                "total": sel_c.total_predicted,
            })
        print(f"[{idx:2d}/{len(snap_dirs)}] {sd.name:36s} gpg_ok={bg is not None} cgn_raw={len(raw_cands)}")

    with (out_dir / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    summary = {}
    methods = ["gpg_6dof", "cgn_raw", "cgn_filtered"]
    print("\n=== BENCHMARK SUMMARY ===")
    for m in methods:
        sub = [r for r in csv_rows if r["method"] == m]
        ok_n = sum(1 for r in sub if r["ok"])
        errs = [abs(float(r["width_err_mm"])) for r in sub if r["width_err_mm"] != ""]
        angs = [float(r["ang_cam_deg"]) for r in sub if r["ang_cam_deg"] != ""]
        ms = [float(r["time_ms"]) for r in sub]
        summary[m] = {
            "ok": ok_n,
            "n": len(sub),
            "width_mae_mm": round(float(np.mean(errs)), 1) if errs else None,
            "mean_cam_ang_deg": round(float(np.mean(angs)), 1) if angs else None,
            "mean_time_ms": round(float(np.mean(ms)), 1) if ms else None,
            "mock": bool(args.mock),
        }
        print(f"  {m:14s}: ok={ok_n}/{len(sub)} | width_MAE={summary[m]['width_mae_mm']}mm | mean_ang={summary[m]['mean_cam_ang_deg']}deg | time={summary[m]['mean_time_ms']}ms")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Plot summary comparison
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), dpi=130)
    x = np.arange(len(methods))
    colors = ["#4C78A8", "#E45756", "#54A24B"]
    axes[0].bar(x, [100.0 * summary[m]["ok"] / max(1, summary[m]["n"]) for m in methods], color=colors, width=0.58)
    axes[0].set_ylim(0, 110); axes[0].set_ylabel("Pass rate (%)"); axes[0].set_title("Success Rate")
    axes[1].bar(x, [summary[m]["width_mae_mm"] or 0.0 for m in methods], color=colors, width=0.58)
    axes[1].set_ylabel("MAE vs SDF (mm)"); axes[1].set_title("Width Error")
    axes[2].bar(x, [summary[m]["mean_cam_ang_deg"] or 0.0 for m in methods], color=colors, width=0.58)
    axes[2].set_ylabel("Angle (deg)"); axes[2].set_title("Camera-Ray Deviation")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=8.5); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "01_cgn_vs_gpg_summary.png")
    plt.close(fig)
    print(f"Saved benchmark outputs to {out_dir}")


if __name__ == "__main__":
    main()
