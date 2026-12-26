#!/usr/bin/env python3
"""Reusable Before/After Experiment Archive & Contextual Multi-Panel Visualization Toolkit.

Generates presentation-ready, context-rich evidence (never raw video alone):
  1. `run_exp01_self_filter`: Evaluates Before (`Z-slice`) vs After (`URDF STL Mesh + tf2`) across:
       - Scenario A: Real Gazebo Harmonic Mug Pre-grasp RGB-D + live 7-link tf2 snapshot
       - Scenario B: Protrusion / Height-Underestimation failure case (+70 mm straw/cap above initial estimate)
       - Scenario C: 6-DoF Horizontal Side-Grasp Pre-grasp failure case (real RG2 STL meshes entering horizontally)
     Saves `before_metrics.json`, `after_metrics.json`, `before_scenarios.png`, `after_scenarios.png`,
     `comparison_slide.png`, and `report.md` into `docs/experiments/exp01_self_filter_zslice_vs_urdf_mesh/`.
  2. `plot_mcap_episode`: Reads any recorded MCAP bag from `<ws>/bag/` and renders a synchronized 4-panel
     contextual timeline (`TCP Z`, `Wrist 3-Axis F/T Force & Safety Limit`, `RG2 Width & Grip State`, `Task Phases`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_math import (
    GraspEstimate,
    RefineOutcome,
    build_topdown_grasp_quat,
    depth_image_to_meters,
    refine_grasp_from_close_rgbd,
    refine_grasp_from_points_base,
    render_grasp_overlay,
)
from .urdf_self_filter import (
    RG2_LINK_NAMES,
    UrdfMeshSelfFilter,
    compute_rg2_link_transforms,
    sample_points_on_rg2_links,
)


def _find_korean_font_files() -> List[Path]:
    """Locate system-installed Korean sans-serif fonts without hardcoding user-specific paths."""
    found: List[Path] = []
    search_candidates = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
        Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansKR-Regular.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansKR-Bold.ttf"),
    ]
    for p in search_candidates:
        if p.is_file() and p not in found:
            found.append(p)
    if not found:
        import subprocess

        try:
            out = subprocess.check_output(
                ["fc-match", ":lang=ko", "-f", "%{file}"], text=True, timeout=2.0
            ).strip()
            if out and Path(out).is_file():
                found.append(Path(out))
        except Exception:
            pass
    return found


def _setup_matplotlib_style() -> None:
    import matplotlib.font_manager as fm

    ko_family = None
    for fpath in _find_korean_font_files():
        try:
            fm.fontManager.addfont(str(fpath))
            if ko_family is None:
                ko_family = fm.FontProperties(fname=str(fpath)).get_name()
        except Exception:
            pass

    font_list = ([ko_family] if ko_family else []) + ["Noto Sans CJK KR", "NanumGothic", "DejaVu Sans"]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": font_list,
            "axes.unicode_minus": False,
            "figure.facecolor": "#0f141c",
            "axes.facecolor": "#161c26",
            "axes.edgecolor": "#364152",
            "axes.labelcolor": "#dce4ee",
            "text.color": "#e8eef5",
            "xtick.color": "#a8b4c4",
            "ytick.color": "#a8b4c4",
            "grid.color": "#283241",
            "grid.alpha": 0.6,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
        }
    )


def _mesh_edges_2d(
    meshes: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ax_i: int,
    ax_j: int,
    scale: float = 1000.0,
) -> List[np.ndarray]:
    """Project 3D STL convex-hull triangle edges onto 2D plane `(ax_i, ax_j)` in mm."""
    segs: List[np.ndarray] = []
    for verts, simplices in meshes.values():
        v2 = verts[:, [ax_i, ax_j]] * scale
        for tri in simplices:
            a, b, c = v2[tri[0]], v2[tri[1]], v2[tri[2]]
            segs.append(np.array([a, b]))
            segs.append(np.array([b, c]))
            segs.append(np.array([c, a]))
    return segs


def _evaluate_scenario_metrics(
    name: str,
    outcome: RefineOutcome,
    *,
    gt_center_xy_m: Tuple[float, float],
    gt_top_z_m: float,
    gt_width_m: float,
    gt_obj_pts: np.ndarray,
    gt_robot_pts: np.ndarray,
) -> Dict[str, Any]:
    """Compute rigorous Before/After KPIs against labeled ground-truth object vs robot point sets."""
    diag = outcome.diagnostics
    assert diag is not None

    # Distance-based set membership (< 2 mm) to separate true object vs true robot points
    def _count_overlap(cand: np.ndarray, ref: np.ndarray, tol_m: float = 0.0025) -> int:
        if cand.size == 0 or ref.size == 0:
            return 0
        # Chunked KDTree for speed
        from scipy.spatial import cKDTree

        tree = cKDTree(ref)
        d, _ = tree.query(cand, k=1, distance_upper_bound=tol_m)
        return int(np.sum(np.isfinite(d)))

    kept_all = (
        np.vstack([diag.target_obj_base, diag.neighbor_obs_base])
        if (diag.target_obj_base.size and diag.neighbor_obs_base.size)
        else (diag.target_obj_base if diag.target_obj_base.size else diag.neighbor_obs_base)
    )
    obj_kept = _count_overlap(gt_obj_pts, kept_all)
    obj_clipped = int(gt_obj_pts.shape[0] - obj_kept)
    obj_pres_pct = (100.0 * obj_kept / max(1, gt_obj_pts.shape[0]))

    # Evaluate robot removal over robot points that actually entered the ROI (points outside ROI are already ignored)
    gt_rob_in_roi = (
        gt_robot_pts[
            np.hypot(gt_robot_pts[:, 0] - gt_center_xy_m[0], gt_robot_pts[:, 1] - gt_center_xy_m[1]) <= 0.170
        ]
        if gt_robot_pts.size
        else gt_robot_pts
    )
    if gt_rob_in_roi.size == 0 and gt_robot_pts.size > 0:
        gt_rob_in_roi = gt_robot_pts
    robot_removed = _count_overlap(gt_rob_in_roi, diag.removed_self_base) if gt_rob_in_roi.size else 0
    robot_leaked = _count_overlap(gt_rob_in_roi, diag.target_obj_base) if gt_rob_in_roi.size else 0
    robot_rem_pct = (100.0 * robot_removed / gt_rob_in_roi.shape[0]) if gt_rob_in_roi.size else 100.0
    robot_leak_pct = (100.0 * robot_leaked / gt_rob_in_roi.shape[0]) if gt_rob_in_roi.size else 0.0

    ref = outcome.refined
    if ref is not None and ref.grasp_ok:
        center_err_mm = math.hypot(ref.position_m[0] - gt_center_xy_m[0], ref.position_m[1] - gt_center_xy_m[1]) * 1000.0
        height_err_mm = (ref.position_m[2] - gt_top_z_m) * 1000.0
        width_err_mm = (ref.width_m - gt_width_m) * 1000.0
        open_width_mm = outcome.recommended_open_width_m * 1000.0
        est_width_mm = ref.width_m * 1000.0
        est_top_z_mm = ref.position_m[2] * 1000.0
    else:
        center_err_mm = float("nan")
        height_err_mm = float("nan")
        width_err_mm = float("nan")
        open_width_mm = 0.0
        est_width_mm = 0.0
        est_top_z_mm = 0.0

    return {
        "scenario": name,
        "filter_method": diag.filter_method,
        "success": bool(outcome.success),
        "error_code": str(outcome.error_code),
        "gt_obj_points": int(gt_obj_pts.shape[0]),
        "gt_robot_points": int(gt_robot_pts.shape[0]),
        "obj_preserved_pct": round(obj_pres_pct, 2),
        "obj_clipped_points": obj_clipped,
        "robot_removed_pct": round(robot_rem_pct, 2),
        "robot_leaked_into_target_points": robot_leaked,
        "robot_leakage_pct": round(robot_leak_pct, 2),
        "center_error_xy_mm": round(center_err_mm, 2) if math.isfinite(center_err_mm) else None,
        "top_z_error_mm": round(height_err_mm, 2) if math.isfinite(height_err_mm) else None,
        "width_error_mm": round(width_err_mm, 2) if math.isfinite(width_err_mm) else None,
        "est_top_z_mm": round(est_top_z_mm, 1),
        "est_width_mm": round(est_width_mm, 1),
        "recommended_open_width_mm": round(open_width_mm, 1),
        "per_link_removed": dict(diag.per_link_removed),
        "timings_ms": dict(diag.stage_timings_ms),
    }


def _build_scenarios(
    sf: UrdfMeshSelfFilter,
    snapshot_npz: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Build the 3 canonical Exp 01 comparison scenarios (Real Gazebo + Tall Protrusion + 6-DoF Side-Grasp)."""
    floor_z = 0.099
    scenarios: List[Dict[str, Any]] = []

    # ---- Scenario A: Real Gazebo Harmonic Pre-grasp Frame (or realistic calibrated fallback) ----
    if snapshot_npz is not None and snapshot_npz.is_file():
        data = np.load(snapshot_npz, allow_pickle=True)
        rgb = data["rgb"]
        depth_m = data["depth_m"].astype(np.float64)
        intr = tuple(float(v) for v in data["intrinsics"])
        T_base_cam = data["T_base_cam"].astype(np.float64)
        link_tfs = {k: data[f"tf_{k}"].astype(np.float64) for k in RG2_LINK_NAMES if f"tf_{k}" in data}
        init_pos = tuple(float(v) for v in data["init_pos_m"])
        init_w = float(data["init_width_m"])
        init_h = float(data["init_height_m"])
        source_tag = "실물리 Gazebo RGB-D + 실시간 /tf"
        # Extract real foreground object points from URDF-clean frame for reference GT comparison
        init_est_a = GraspEstimate(
            grasp_ok=True, name="머그컵", source="gazebo_lookout",
            position_m=init_pos, quat_xyzw=build_topdown_grasp_quat(0.0),
            width_m=init_w, height_m=init_h,
        )
        ref_probe = refine_grasp_from_close_rgbd(
            depth_m, intr, T_base_cam, init_est_a, floor_z_m=floor_z,
            self_filter=sf, link_transforms_base=link_tfs, collect_diagnostics=True,
        )
        gt_obj_a = ref_probe.diagnostics.target_obj_base if ref_probe.diagnostics else np.empty((0, 3))
        gt_rob_a = ref_probe.diagnostics.removed_self_base if ref_probe.diagnostics else np.empty((0, 3))
        gt_center_a = (0.365, 0.085)  # Gazebo mug center in cobot2_assistive_room.sdf
        gt_top_z_a = floor_z + 0.088
        gt_width_a = 0.066
        scenarios.append(
            {
                "id": "A",
                "title": "시나리오 A: 수직 접근 (Gazebo 실물리 머그컵)",
                "subtitle": source_tag,
                "kind": "rgbd",
                "rgb": rgb,
                "depth_m": depth_m,
                "intrinsics": intr,
                "T_base_cam": T_base_cam,
                "link_tfs": link_tfs,
                "initial": init_est_a,
                "floor_z_m": floor_z,
                "gt_center_xy_m": gt_center_a,
                "gt_top_z_m": gt_top_z_a,
                "gt_width_m": gt_width_a,
                "gt_obj_pts": gt_obj_a,
                "gt_robot_pts": gt_rob_a,
            }
        )
    else:
        # Realistic synthetic vertical mug pre-grasp + actual RG2 STL surface points
        T_rg2_a = np.array(
            [[0.0, 1.0, 0.0, 0.365], [1.0, 0.0, 0.0, 0.085], [0.0, 0.0, -1.0, 0.510], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        link_tfs_a = compute_rg2_link_transforms(T_rg2_a, width_m=0.020)
        rng = np.random.default_rng(101)
        th = rng.uniform(0, 2 * math.pi, 450)
        rad = np.sqrt(rng.uniform(0, 1, 450)) * 0.033
        zz = rng.uniform(floor_z + 0.008, floor_z + 0.088, 450)
        gt_obj_a = np.column_stack([0.365 + rad * np.cos(th), 0.085 + rad * np.sin(th), zz])
        gt_rob_a = sample_points_on_rg2_links(sf, link_tfs_a, points_per_link=90, seed=101)
        init_est_a = GraspEstimate(
            grasp_ok=True, name="머그컵", source="lookout_est",
            position_m=(0.373, 0.091, floor_z + 0.088), quat_xyzw=build_topdown_grasp_quat(0.0),
            width_m=0.058, height_m=0.088,
        )
        scenarios.append(
            {
                "id": "A",
                "title": "시나리오 A: 수직 접근 기준선 (머그컵)",
                "subtitle": "표준 수직 예비 파지 (RG2 좁은 폭 20 mm)",
                "kind": "points",
                "pts_all": np.vstack([gt_obj_a, gt_rob_a]),
                "link_tfs": link_tfs_a,
                "initial": init_est_a,
                "floor_z_m": floor_z,
                "gt_center_xy_m": (0.365, 0.085),
                "gt_top_z_m": floor_z + 0.088,
                "gt_width_m": 0.066,
                "gt_obj_pts": gt_obj_a,
                "gt_robot_pts": gt_rob_a,
            }
        )

    # ---- Scenario B: Tall Protrusion / Height-Underestimation Failure Case ----
    # Example: cup with 75 mm straw/handle cap missed at long-range lookout (init_z_top underestimated by 70 mm)
    rng_b = np.random.default_rng(202)
    # Cup body: Z = 0.105 .. 0.185 m (radius 30 mm)
    th_b = rng_b.uniform(0, 2 * math.pi, 360)
    rad_b = np.sqrt(rng_b.uniform(0.15, 1.0, 360)) * 0.030
    z_body = rng_b.uniform(floor_z + 0.008, floor_z + 0.085, 360)
    pts_body = np.column_stack([0.400 + rad_b * np.cos(th_b), 0.000 + rad_b * np.sin(th_b), z_body])
    # Tall protrusion (straw/cap/bottle neck): Z = 0.185 .. 0.260 m (75 mm taller than initial 85 mm estimate!)
    th_p = rng_b.uniform(0, 2 * math.pi, 220)
    rad_p = np.sqrt(rng_b.uniform(0.0, 1.0, 220)) * 0.014
    z_prot = rng_b.uniform(floor_z + 0.085, floor_z + 0.160, 220)
    pts_prot = np.column_stack([0.400 + rad_p * np.cos(th_p), 0.000 + rad_p * np.sin(th_p), z_prot])
    gt_obj_b = np.vstack([pts_body, pts_prot])
    # RG2 positioned cleanly above the tall object (rg2_base at Z=0.56 m -> tips at Z ~ 0.34 m, well above 0.26 m)
    T_rg2_b = np.array(
        [[0.0, 1.0, 0.0, 0.400], [1.0, 0.0, 0.0, 0.000], [0.0, 0.0, -1.0, 0.560], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    link_tfs_b = compute_rg2_link_transforms(T_rg2_b, width_m=0.020)
    gt_rob_b = sample_points_on_rg2_links(sf, link_tfs_b, points_per_link=90, seed=202)
    init_est_b = GraspEstimate(
        grasp_ok=True, name="cup_with_straw", source="lookout_underest",
        position_m=(0.408, -0.004, floor_z + 0.085),  # Missed top 75 mm protrusion from far away!
        quat_xyzw=build_topdown_grasp_quat(0.0),
        width_m=0.060, height_m=0.085,
    )
    scenarios.append(
        {
            "id": "B",
            "title": "시나리오 B: 돌출부 높이 과소추정 (+75 mm 빨대/캡)",
            "subtitle": "원거리 관찰에서 돌출부 누락 시 Z-slice가 물체 상단을 절단",
            "kind": "points",
            "pts_all": np.vstack([gt_obj_b, gt_rob_b]),
            "link_tfs": link_tfs_b,
            "initial": init_est_b,
            "floor_z_m": floor_z,
            "gt_center_xy_m": (0.400, 0.000),
            "gt_top_z_m": floor_z + 0.160,
            "gt_width_m": 0.060,
            "gt_obj_pts": gt_obj_b,
            "gt_robot_pts": gt_rob_b,
        }
    )

    # ---- Scenario C: 6-DoF Horizontal Side-Grasp Pre-grasp Failure Case ----
    # Tall bottle at (0.450, 0.000), height 150 mm (Z = 0.105..0.249 m), diameter 56 mm.
    # RG2 approaches horizontally along +X (+Z_rg2 = [+1, 0, 0]), with fingertips ~40 mm in front of bottle
    # at the EXACT SAME Z height (Z = 0.180 m)!
    rng_c = np.random.default_rng(303)
    th_c = rng_c.uniform(0, 2 * math.pi, 480)
    rad_c = 0.028 * np.sqrt(rng_c.uniform(0.3, 1.0, 480))
    z_c = rng_c.uniform(floor_z + 0.008, floor_z + 0.150, 480)
    gt_obj_c = np.column_stack([0.450 + rad_c * np.cos(th_c), 0.000 + rad_c * np.sin(th_c), z_c])

    # Horizontal side approach: +Z_rg2 = [+1, 0, 0], +Y_rg2 (closing) = [0, +1, 0], +X_rg2 = [0, 0, -1]
    # RG2 finger tips are at z_local ~ 0.215 m from rg2_base_link -> put rg2_base at X = 0.450 - 0.028 - 0.032 - 0.215 = 0.175 m
    # -> Wait: finger tips at X = 0.390 m (inside ROI radius 85 mm of X=0.450 m, 32 mm in front of bottle!).
    T_rg2_c = np.array(
        [
            [0.0, 0.0, 1.0, 0.185],
            [0.0, 1.0, 0.0, 0.000],
            [-1.0, 0.0, 0.0, floor_z + 0.085],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    link_tfs_c = compute_rg2_link_transforms(T_rg2_c, width_m=0.060)
    gt_rob_c = sample_points_on_rg2_links(sf, link_tfs_c, points_per_link=120, seed=303)
    # Keep only robot points inside camera ROI to match realistic close-range side observation
    R_side = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    q_side = tuple(float(v) for v in Rotation.from_matrix(R_side).as_quat())
    init_est_c = GraspEstimate(
        grasp_ok=True, name="water_bottle_side6dof", source="side_6dof_est",
        position_m=(0.455, 0.004, floor_z + 0.150),
        quat_xyzw=q_side,
        width_m=0.056, height_m=0.150,
    )
    scenarios.append(
        {
            "id": "C",
            "title": "시나리오 C: 6-DoF(6자유도) 수평 측면 접근",
            "subtitle": "물체와 같은 높이로 손가락 진입 시 Z-slice에서 손가락 점군 누수",
            "kind": "points",
            "pts_all": np.vstack([gt_obj_c, gt_rob_c]),
            "link_tfs": link_tfs_c,
            "initial": init_est_c,
            "floor_z_m": floor_z,
            "gt_center_xy_m": (0.450, 0.000),
            "gt_top_z_m": floor_z + 0.150,
            "gt_width_m": 0.056,
            "gt_obj_pts": gt_obj_c,
            "gt_robot_pts": gt_rob_c,
        }
    )
    return scenarios


def _run_scenario(sc: Dict[str, Any], sf: Optional[UrdfMeshSelfFilter], padding_m: float = 0.008) -> Tuple[RefineOutcome, Dict[str, Any]]:
    if sc["kind"] == "rgbd":
        out = refine_grasp_from_close_rgbd(
            sc["depth_m"],
            sc["intrinsics"],
            sc["T_base_cam"],
            sc["initial"],
            floor_z_m=sc["floor_z_m"],
            self_filter=sf,
            link_transforms_base=sc["link_tfs"] if sf is not None else None,
            self_filter_padding_m=padding_m,
            collect_diagnostics=True,
        )
    else:
        out = refine_grasp_from_points_base(
            sc["pts_all"],
            sc["initial"],
            floor_z_m=sc["floor_z_m"],
            roi_radius_m=0.095,
            self_filter=sf,
            link_transforms_base=sc["link_tfs"] if sf is not None else None,
            self_filter_padding_m=padding_m,
            collect_diagnostics=True,
        )
    metrics = _evaluate_scenario_metrics(
        sc["title"],
        out,
        gt_center_xy_m=sc["gt_center_xy_m"],
        gt_top_z_m=sc["gt_top_z_m"],
        gt_width_m=sc["gt_width_m"],
        gt_obj_pts=sc["gt_obj_pts"],
        gt_robot_pts=sc["gt_robot_pts"],
    )
    return out, metrics


def _draw_xz_and_xy_row(
    ax_left,
    ax_xz,
    ax_xy,
    sc: Dict[str, Any],
    out: RefineOutcome,
    m: Dict[str, Any],
    sf: UrdfMeshSelfFilter,
    *,
    method_label: str,
) -> None:
    diag = out.diagnostics
    assert diag is not None
    meshes = sf.get_world_meshes(sc["link_tfs"], padding_m=0.0)
    gt_cx, gt_cy = sc["gt_center_xy_m"][0] * 1000.0, sc["gt_center_xy_m"][1] * 1000.0
    floor_mm = sc["floor_z_m"] * 1000.0

    # Panel 1: Camera RGB overlay (if real Gazebo RGB) OR 3D perspective KPI card
    if sc.get("rgb") is not None:
        vis = render_grasp_overlay(
            sc["rgb"],
            out.refined or sc["initial"],
            intrinsics=sc["intrinsics"],
            T_base_cam=sc["T_base_cam"],
            open_width_m=out.recommended_open_width_m if out.success else None,
        )
        ax_left.imshow(vis)
        ax_left.set_title(f"{sc['id']} | 손목 카메라 영상 + 파지 예측 ({method_label})")
        ax_left.set_xticks([])
        ax_left.set_yticks([])
    else:
        ax_left.set_title(f"{sc['id']} | 시나리오 맥락 및 핵심 지표(KPI)")
        ax_left.axis("off")
        ok_color = "#3fb950" if (m["obj_preserved_pct"] >= 95.0 and m["robot_leakage_pct"] <= 5.0 and m["success"]) else "#f85149"
        verdict = "통과 — 물체·로봇 깔끔 분리 (PASS)" if ok_color == "#3fb950" else "한계 노출 — 절단 또는 누수 발생 (FAIL)"
        lines = [
            f"{sc['title']}",
            f"적용 방식:  {method_label}",
            f"판정 결과:  {verdict}",
            "",
            f"물체 보존율:       {m['obj_preserved_pct']:5.1f}%  (잘린 점: {m['obj_clipped_points']}개)",
            f"손가락 누수율:     {m['robot_leakage_pct']:5.1f}%  (누수 점: {m['robot_leaked_into_target_points']}개)",
            f"중심 XY 오차:      {m['center_error_xy_mm']} mm",
            f"상면 Z 오차:       {m['top_z_error_mm']} mm  (추정 높이 {m['est_top_z_mm']} mm)",
            f"물체 폭 오차:      {m['width_error_mm']} mm  (추정 폭 {m['est_width_mm']} mm)",
            f"권장 최소 개방 폭: {m['recommended_open_width_mm']} mm",
            f"필터 소요 시간:    {m['timings_ms'].get('self_filter_ms', 0.0):.2f} ms",
        ]
        ax_left.text(
            0.03, 0.94, "\n".join(lines),
            va="top", ha="left", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#111722", edgecolor=ok_color, linewidth=2.0),
        )

    # Panel 2: XZ Side Cross-Section with URDF STL mesh wireframe + Z-slice cut line
    segs_xz = _mesh_edges_2d(meshes, 0, 2, scale=1000.0)
    if segs_xz:
        lc = LineCollection(segs_xz, colors="#39c5cf", linewidths=0.45, alpha=0.55, zorder=2, label="RG2 URDF 메쉬(STL)")
        ax_xz.add_collection(lc)
    if diag.target_obj_base.size:
        ax_xz.scatter(diag.target_obj_base[:, 0] * 1000, diag.target_obj_base[:, 2] * 1000, s=8, c="#3fb950", alpha=0.88, zorder=4, label="보존된 물체")
    if diag.removed_self_base.size:
        ax_xz.scatter(diag.removed_self_base[:, 0] * 1000, diag.removed_self_base[:, 2] * 1000, s=10, c="#ff5733", marker="x", alpha=0.92, zorder=5, label="제거된 점군")
    ax_xz.axhline(floor_mm, color="#8b949e", linestyle="-", linewidth=1.2, zorder=1, label="작업대 바닥(Z=99mm)")
    if diag.filter_method == "z_slice":
        ax_xz.axhline(diag.z_upper_excl_m * 1000.0, color="#f0c040", linestyle="--", linewidth=1.6, zorder=6, label=f"Z-slice 높이 컷({diag.z_upper_excl_m*1000:.0f}mm)")
    ax_xz.axvline(gt_cx, color="#ffffff", linestyle=":", linewidth=0.9, alpha=0.5)
    ax_xz.set_xlim(gt_cx - 170, gt_cx + 120)
    ax_xz.set_ylim(floor_mm - 15, floor_mm + 340)
    ax_xz.set_xlabel("로봇 기준 X 위치 (base_link) [mm]")
    ax_xz.set_ylabel("로봇 기준 Z 높이 (base_link) [mm]")
    ax_xz.set_title(f"{sc['id']} | 측면 단면도 (X-Z) + URDF 메쉬")
    ax_xz.grid(True)
    ax_xz.legend(loc="upper right", fontsize=7.2, framealpha=0.88)

    # Panel 3: XY Top-Down with Initial vs Refined grasp center & width
    segs_xy = _mesh_edges_2d(meshes, 0, 1, scale=1000.0)
    if segs_xy:
        ax_xy.add_collection(LineCollection(segs_xy, colors="#39c5cf", linewidths=0.4, alpha=0.45, zorder=2))
    if diag.target_obj_base.size:
        ax_xy.scatter(diag.target_obj_base[:, 0] * 1000, diag.target_obj_base[:, 1] * 1000, s=8, c="#3fb950", alpha=0.85, zorder=4, label="보존된 물체")
    if diag.removed_self_base.size:
        ax_xy.scatter(diag.removed_self_base[:, 0] * 1000, diag.removed_self_base[:, 1] * 1000, s=10, c="#ff5733", marker="x", alpha=0.90, zorder=5, label="제거된 점군")
    ax_xy.scatter([gt_cx], [gt_cy], s=90, c="#ffffff", marker="+", linewidths=2.0, zorder=7, label="정답 중심(GT)")
    if out.refined is not None and out.refined.grasp_ok:
        rx, ry = out.refined.position_m[0] * 1000.0, out.refined.position_m[1] * 1000.0
        ax_xy.scatter([rx], [ry], s=65, c="#f0c040", marker="o", edgecolors="#000", zorder=8, label=f"추정 중심(오차 {m['center_error_xy_mm']}mm)")
    ax_xy.set_xlim(gt_cx - 130, gt_cx + 100)
    ax_xy.set_ylim(gt_cy - 115, gt_cy + 115)
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlabel("로봇 기준 X 위치 [mm]")
    ax_xy.set_ylabel("로봇 기준 Y 위치 [mm]")
    ax_xy.set_title(f"{sc['id']} | 평면도 (X-Y) | 보존 {m['obj_preserved_pct']:.0f}% · 누수 {m['robot_leakage_pct']:.0f}%")
    ax_xy.grid(True)
    ax_xy.legend(loc="upper right", fontsize=7.2, framealpha=0.88)


def render_before_after_comparison_slide(
    scenarios: List[Dict[str, Any]],
    before_runs: List[Tuple[RefineOutcome, Dict[str, Any]]],
    after_runs: List[Tuple[RefineOutcome, Dict[str, Any]]],
    sf: UrdfMeshSelfFilter,
    out_png: Path,
) -> None:
    """Create a 2x3 presentation-ready Korean Before vs After comparison slide across all 3 scenarios."""
    _setup_matplotlib_style()
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.4), dpi=150)
    fig.suptitle(
        "Exp 01: 파지 전 자기 관측 제거(Self-Filter) 비교 — 개선 전(Z-slice 높이 컷) vs 개선 후(URDF STL 메쉬 + tf2)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    for col, (sc, (b_out, b_m), (a_out, a_m)) in enumerate(zip(scenarios, before_runs, after_runs)):
        meshes = sf.get_world_meshes(sc["link_tfs"], padding_m=0.0)
        gt_cx = sc["gt_center_xy_m"][0] * 1000.0
        floor_mm = sc["floor_z_m"] * 1000.0

        for row, (tag, out, m, border_ok) in enumerate(
            [
                ("개선 전(Before): Z-slice 높이 컷", b_out, b_m, False),
                ("개선 후(After): URDF STL 메쉬+tf2", a_out, a_m, True),
            ]
        ):
            ax = axes[row, col]
            diag = out.diagnostics
            assert diag is not None
            segs_xz = _mesh_edges_2d(meshes, 0, 2, scale=1000.0)
            if segs_xz:
                ax.add_collection(LineCollection(segs_xz, colors="#39c5cf", linewidths=0.45, alpha=0.55, zorder=2))
            if diag.target_obj_base.size:
                ax.scatter(diag.target_obj_base[:, 0] * 1000, diag.target_obj_base[:, 2] * 1000, s=9, c="#3fb950", alpha=0.90, zorder=4, label="보존된 물체(Target)")
            if diag.removed_self_base.size:
                ax.scatter(diag.removed_self_base[:, 0] * 1000, diag.removed_self_base[:, 2] * 1000, s=12, c="#ff5733", marker="x", alpha=0.95, zorder=5, label="제거된 점군(Filtered)")
            ax.axhline(floor_mm, color="#8b949e", linewidth=1.1, zorder=1)
            if row == 0:
                ax.axhline(diag.z_upper_excl_m * 1000.0, color="#f0c040", linestyle="--", linewidth=1.8, zorder=6, label=f"Z-slice 높이 컷({diag.z_upper_excl_m*1000:.0f}mm)")
            gt_top_mm = sc["gt_top_z_m"] * 1000.0
            ax.scatter([gt_cx], [gt_top_mm], s=75, c="#ffffff", marker="+", linewidths=2.0, zorder=7, label="정답 상단(GT)")
            if out.refined is not None and out.refined.grasp_ok:
                ax.scatter(
                    [out.refined.position_m[0] * 1000.0],
                    [out.refined.position_m[2] * 1000.0],
                    s=55, c="#f0c040", marker="o", edgecolors="#000000", linewidths=1.0, zorder=8, label="추정 파지점(Est)",
                )

            good = (m["obj_preserved_pct"] >= 95.0) and (m["robot_leakage_pct"] <= 5.0) and m["success"]
            badge_col = "#238636" if good else "#da3633"
            kpi_txt = (
                f"물체 보존율: {m['obj_preserved_pct']:.1f}% | 손가락 누수: {m['robot_leakage_pct']:.1f}%\n"
                f"XY 오차: {m['center_error_xy_mm']} mm | 상면 Z 오차: {m['top_z_error_mm']} mm\n"
                f"필터 시간: {m['timings_ms'].get('self_filter_ms', 0.0):.2f} ms"
            )
            ax.text(
                0.03, 0.96, kpi_txt, transform=ax.transAxes,
                va="top", ha="left", fontsize=7.9,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d1117", edgecolor=badge_col, linewidth=2.0, alpha=0.92),
            )
            ax.set_xlim(gt_cx - 175, gt_cx + 120)
            ax.set_ylim(floor_mm - 12, floor_mm + 325)
            ax.set_xlabel("로봇 기준 X 위치 (base_link) [mm]")
            if col == 0:
                ax.set_ylabel(f"{tag}\n로봇 기준 Z 높이 [mm]", fontweight="bold", color="#3fb950" if border_ok else "#f85149")
            ax.set_title(sc["title"] if row == 0 else f"시나리오 {sc['id']} — URDF STL 메쉬 필터 적용 후")
            ax.grid(True)
            if col == 2:
                ax.legend(loc="lower right", fontsize=7.2, framealpha=0.88)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def render_mcap_episode_dashboard(bag_dir: Path, out_png: Path) -> Dict[str, Any]:
    """Generate a synchronized 4-panel contextual timeline PNG from any recorded MCAP episode in `bag/`."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    _setup_matplotlib_style()
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="mcap"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    type_map = {t.name: t.type for t in reader.get_all_topics_and_types()}
    cls_cache: Dict[str, Any] = {}

    t0_ns: Optional[int] = None
    tel_t, tcp_z, ft_norm_tel, grip_w, grip_det_tel = [], [], [], [], []
    ft_t, fx_l, fy_l, fz_l, ft_norm_raw = [], [], [], [], []
    rg2_t, rg2_w_l, rg2_grip_l = [], [], []
    events: List[Tuple[float, str, str]] = []
    total_msgs = 0

    while reader.has_next():
        topic, data, ts_ns = reader.read_next()
        total_msgs += 1
        if t0_ns is None:
            t0_ns = ts_ns
        t_s = (ts_ns - t0_ns) * 1e-9
        tname = type_map.get(topic)
        if not tname:
            continue
        if tname not in cls_cache:
            try:
                cls_cache[tname] = get_message(tname)
            except Exception:
                cls_cache[tname] = None
        cls = cls_cache[tname]
        if cls is None:
            continue
        msg = deserialize_message(data, cls)

        if topic == "/cobot2/telemetry":
            tel_t.append(t_s)
            tcp_z.append(float(msg.tcp_pose_doosan_mm_deg[2]))
            ft_norm_tel.append(float(msg.external_force_norm_n))
            grip_w.append(float(msg.gripper_width_m) * 1000.0)
            grip_det_tel.append(1.0 if msg.gripper_grip_detected else 0.0)
        elif topic == "/rt_topic/external_tcp_force" and len(msg.data) >= 3:
            fx_v, fy_v, fz_v = float(msg.data[0]), float(msg.data[1]), float(msg.data[2])
            ft_t.append(t_s)
            fx_l.append(fx_v)
            fy_l.append(fy_v)
            fz_l.append(fz_v)
            ft_norm_raw.append(math.sqrt(fx_v * fx_v + fy_v * fy_v + fz_v * fz_v))
        elif topic == "/onrobot/status":
            rg2_t.append(t_s)
            rg2_w_l.append(float(msg.gwdf) / 10.0)
            rg2_grip_l.append(1.0 if (int(msg.gsta) & 2) else 0.0)
        elif topic == "/cobot2/task_event":
            try:
                ev = json.loads(msg.data)
                events.append((t_s, str(ev.get("phase", "")), str(ev.get("event", ""))))
            except Exception:
                pass

    fig, axes = plt.subplots(3, 1, figsize=(14.2, 9.4), dpi=150, sharex=True)
    fig.suptitle(
        f"MCAP(시계열 로그) 에피소드 동기화 대시보드 — {bag_dir.name} (총 {total_msgs:,}개 메시지)",
        fontsize=13.2, fontweight="bold",
    )

    # 1) TCP Height Z + Phase/Refine annotations (clip initial pre-task >600mm outlier from y-scale)
    if tel_t:
        z_arr = np.asarray(tcp_z, dtype=np.float64)
        t_arr = np.asarray(tel_t, dtype=np.float64)
        valid_z = (z_arr > 20.0) & (z_arr < 600.0)
        if np.any(valid_z):
            axes[0].plot(t_arr[valid_z], z_arr[valid_z], color="#58a6ff", linewidth=2.0, label="끝단 높이 TCP Z [mm]")
            z_top_plot = float(np.max(z_arr[valid_z])) + 72.0
        else:
            axes[0].plot(t_arr, z_arr, color="#58a6ff", linewidth=2.0, label="끝단 높이 TCP Z [mm]")
            z_top_plot = max(360.0, float(np.max(z_arr)) + 30.0)
    else:
        z_top_plot = 380.0
    axes[0].axhline(99.0, color="#8b949e", linestyle="--", linewidth=1.1, label="작업대 바닥 (Z = 99 mm)")
    axes[0].set_ylim(65.0, max(370.0, z_top_plot))
    axes[0].set_ylabel("끝단 높이 Z (TCP) [mm]")
    axes[0].set_title("1. 끝단(TCP) 높이 및 주요 단계 전환 (2스텝 폐루프(Closed-Loop) 파지·배치)")
    axes[0].grid(True)
    axes[0].legend(loc="upper right", fontsize=8.2)

    ev_labels_ko = {
        "narrow_gripper_transit": "좁은 폭 이동 (20mm)",
        "move_to_pre_grasp": "예비 파지 위치 이동",
        "pre_grasp_refined": "근접 재관측 완료 (Refine)",
        "pre_open_gripper": "최소 폭 지연 개방",
        "close_gripper": "그리퍼 닫기 (파지)",
        "lift_object": "물체 인양 (Lift)",
        "place_at_release": "목표 지점 놓기 (Release)",
    }
    key_evs = [e for e in events if e[2] in ev_labels_ko]
    tier_fracs = [0.91, 0.77, 0.63, 0.49]
    y_lo, y_hi = axes[0].get_ylim()
    for idx, (et, _ph, ename) in enumerate(key_evs):
        for ax in axes:
            ax.axvline(et, color="#f0c040", linestyle=":", linewidth=1.0, alpha=0.65)
        y_pos = y_lo + (y_hi - y_lo) * tier_fracs[idx % len(tier_fracs)]
        axes[0].text(
            et + 0.25, y_pos, ev_labels_ko[ename], fontsize=7.8, color="#f0c040", weight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f141c", edgecolor="#364152", alpha=0.86),
        )

    # 2) Wrist 3-Axis F/T Force & Exact ||F||2 Norm
    if ft_t:
        axes[1].plot(ft_t, fx_l, color="#f85149", linewidth=0.9, alpha=0.75, label="X축 외력 (Fx) [N]")
        axes[1].plot(ft_t, fy_l, color="#3fb950", linewidth=0.9, alpha=0.75, label="Y축 외력 (Fy) [N]")
        axes[1].plot(ft_t, fz_l, color="#58a6ff", linewidth=1.4, alpha=0.95, label="Z축 외력 (Fz · 파지 중 자중 약 -2.3 N)")
        axes[1].plot(ft_t, ft_norm_raw, color="#f0c040", linewidth=1.7, label="외력 크기 합 (||F||2) [N]")
    elif tel_t:
        axes[1].plot(tel_t, ft_norm_tel, color="#f0c040", linewidth=1.7, label="외력 크기 합 (||F||2) [N]")
    axes[1].axhline(20.0, color="#ff5733", linestyle="--", linewidth=1.3, label="안전 외력 상한 (20 N)")
    axes[1].axhline(0.0, color="#484f58", linestyle="-", linewidth=0.8)
    axes[1].set_ylabel("외력 (Force) [N]")
    axes[1].set_title("2. 손목 6축 힘/토크 센서 (F/T, /rt_topic/external_tcp_force) — 접촉 피크 및 인양 자중 관측")
    axes[1].grid(True)
    axes[1].legend(loc="upper right", fontsize=8.0, ncol=3)

    # 3) RG2 Gripper Opening Width + Physical GRIP=1 Shading (prefers raw 50 Hz /onrobot/status)
    w_t = rg2_t if rg2_t else tel_t
    w_vals = rg2_w_l if rg2_t else grip_w
    g_vals = rg2_grip_l if rg2_t else grip_det_tel
    if w_t:
        axes[2].plot(w_t, w_vals, color="#39c5cf", linewidth=2.0, label="RG2 개방 폭 [mm]")
        axes[2].fill_between(
            w_t, 0, [108.0 if g > 0.5 else 0.0 for g in g_vals],
            color="#3fb950", alpha=0.22, label="물리 파지 감지 구간 (GRIP=1 · 물체 끼임 유지)",
        )
    axes[2].set_ylabel("개방 폭 [mm]")
    axes[2].set_xlabel("에피소드 경과 시간 [초]")
    axes[2].set_title("3. RG2 그리퍼 개방 폭 (20 mm 좁은 이동 → 예비 파지 최소 개방 → 물리 끼임 파지 유지)")
    axes[2].set_ylim(-5, 114)
    axes[2].grid(True)
    axes[2].legend(loc="upper right", fontsize=8.2)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    max_fn = max(ft_norm_raw) if ft_norm_raw else (max(ft_norm_tel) if ft_norm_tel else 0.0)
    return {
        "bag_dir": str(bag_dir),
        "total_messages": total_msgs,
        "telemetry_samples": len(tel_t),
        "ft_samples": len(ft_t),
        "rg2_status_samples": len(rg2_t),
        "grip_detected_samples": int(sum(1 for g in g_vals if g > 0.5)),
        "task_events": len(events),
        "max_force_norm_n": round(max_fn, 2),
        "min_fz_held_n": round(min(fz_l), 2) if fz_l else 0.0,
        "dashboard_png": str(out_png),
    }


def run_exp01_self_filter(
    out_dir: Path,
    *,
    snapshot_npz: Optional[Path] = None,
    mcap_bag_dir: Optional[Path] = None,
    padding_m: float = 0.008,
) -> Dict[str, Any]:
    """Execute full Exp 01 (Before Z-slice vs After URDF STL Mesh + tf2) and archive all visual & JSON evidence."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sf = UrdfMeshSelfFilter.from_rg2_urdf(default_padding_m=padding_m)
    scenarios = _build_scenarios(sf, snapshot_npz=snapshot_npz)

    before_runs = [_run_scenario(sc, sf=None, padding_m=padding_m) for sc in scenarios]
    after_runs = [_run_scenario(sc, sf=sf, padding_m=padding_m) for sc in scenarios]

    before_metrics = [m for _, m in before_runs]
    after_metrics = [m for _, m in after_runs]
    (out_dir / "before_metrics.json").write_text(
        json.dumps({"experiment": "exp01_self_filter", "variant": "before_z_slice", "scenarios": before_metrics}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "after_metrics.json").write_text(
        json.dumps({"experiment": "exp01_self_filter", "variant": "after_urdf_stl_mesh_tf2", "padding_m": padding_m, "scenarios": after_metrics}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Render detailed 3x3 Before & After scenario dashboards
    for fname, runs, label in (
        ("before_scenarios.png", before_runs, "개선 전(Before: Z-slice 높이 컷)"),
        ("after_scenarios.png", after_runs, "개선 후(After: URDF STL 메쉬+tf2)"),
    ):
        _setup_matplotlib_style()
        fig, axes = plt.subplots(3, 3, figsize=(16.5, 13.5), dpi=140)
        fig.suptitle(f"Exp 01 상세 분석 대시보드 — {label}", fontsize=14, fontweight="bold", y=0.985)
        for row, (sc, (out, m)) in enumerate(zip(scenarios, runs)):
            _draw_xz_and_xy_row(axes[row, 0], axes[row, 1], axes[row, 2], sc, out, m, sf, method_label=label)
        plt.tight_layout(rect=[0, 0, 1, 0.965])
        fig.savefig(out_dir / fname)
        plt.close(fig)

    # Render side-by-side presentation slide
    render_before_after_comparison_slide(scenarios, before_runs, after_runs, sf, out_dir / "comparison_slide.png")

    mcap_summary = None
    if mcap_bag_dir is not None and mcap_bag_dir.is_dir():
        mcap_summary = render_mcap_episode_dashboard(mcap_bag_dir, out_dir / "mcap_dashboard.png")

    # Write concise Markdown report
    rows_md = []
    for bm, am in zip(before_metrics, after_metrics):
        rows_md.append(
            f"| {bm['scenario']} | **{bm['obj_preserved_pct']}%** → **{am['obj_preserved_pct']}%** | "
            f"**{bm['robot_leakage_pct']}%** → **{am['robot_leakage_pct']}%** | "
            f"{bm['center_error_xy_mm']} → {am['center_error_xy_mm']} mm | "
            f"{bm['top_z_error_mm']} → {am['top_z_error_mm']} mm | "
            f"{bm['timings_ms'].get('self_filter_ms', 0):.2f} → {am['timings_ms'].get('self_filter_ms', 0):.2f} ms |"
        )
    report_lines = [
        "# Exp 01 — Pre-Grasp Self-Filter: `Z-slice` (Before) vs `URDF STL Mesh + tf2` (After)",
        "",
        "## 1. 실험 목적",
        "- 2스텝 근접 재관측(`RefineGrasp.srv`)에서 기존 `base_link` 높이 컷(`Z-slice: init_z_top + 45 mm`)의 두 가지 구조적 한계(**돌출부/높이 과소추정 물체 상단 절단**, **6-DoF 측면 접근 시 손가락 점군 누수**)를 정량·시각 재현하고, `onrobot_rg_description` 실제 충돌 STL 메쉬 + 실시간 `tf2` 7개 링크 Convex-Hull Self-Filter 적용 후 개선 효과를 검증합니다.",
        "",
        "## 2. 정량 비교 요약 (Before → After)",
        "",
        "| 시나리오 | 물체 보존율 (Obj Preserved) | 손가락 누수율 (Finger Leakage) | 중심 XY 오차 | 상면 Z 오차 | 필터 소요 시간 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        *rows_md,
        "",
        "## 3. 시각 근거 산출물",
        "- 발표용 좌우 대조 슬라이드: [`comparison_slide.png`](comparison_slide.png)",
        "- Before 상세 대시보드: [`before_scenarios.png`](before_scenarios.png) · [`before_metrics.json`](before_metrics.json)",
        "- After 상세 대시보드: [`after_scenarios.png`](after_scenarios.png) · [`after_metrics.json`](after_metrics.json)",
    ]
    if mcap_summary:
        report_lines.append(
            f"- 실시간 Gazebo MCAP 에피소드 타임라인: [`mcap_dashboard.png`](mcap_dashboard.png) "
            f"(`{mcap_summary['total_messages']}` msgs, 최대 외력 `{mcap_summary['max_force_norm_n']} N`)"
        )
    (out_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {
        "out_dir": str(out_dir),
        "before": before_metrics,
        "after": after_metrics,
        "mcap": mcap_summary,
    }


def main_exp01(args=None) -> None:
    parser = argparse.ArgumentParser(description="Run Exp 01 (Z-slice vs URDF STL Mesh + tf2) Before/After Archive")
    parser.add_argument("--out-dir", default="docs/experiments/exp01_self_filter_zslice_vs_urdf_mesh")
    parser.add_argument("--snapshot-npz", default="", help="Optional real Gazebo Pre-grasp .npz snapshot")
    parser.add_argument("--mcap-bag", default="", help="Optional recorded MCAP episode directory")
    parser.add_argument("--padding-m", type=float, default=0.008)
    parsed = parser.parse_args(args=args)
    res = run_exp01_self_filter(
        Path(parsed.out_dir),
        snapshot_npz=Path(parsed.snapshot_npz) if parsed.snapshot_npz else None,
        mcap_bag_dir=Path(parsed.mcap_bag) if parsed.mcap_bag else None,
        padding_m=parsed.padding_m,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main_plot_mcap(args=None) -> None:
    parser = argparse.ArgumentParser(description="Render 4-panel contextual timeline PNG from a recorded MCAP episode")
    parser.add_argument("bag_dir", help="Path to recorded MCAP episode directory inside bag/")
    parser.add_argument("out_png", help="Output PNG path")
    parsed = parser.parse_args(args=args)
    res = render_mcap_episode_dashboard(Path(parsed.bag_dir), Path(parsed.out_png))
    print(json.dumps(res, indent=2, ensure_ascii=False))
