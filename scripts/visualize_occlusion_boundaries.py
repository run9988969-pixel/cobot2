#!/usr/bin/env python3
"""단일 시점 가림 경계(실루엣 림) vs 양측 관측(`full_both`) 비교 시각화 스크립트.

기존 스냅샷(`runs/live_clicks/`, `runs/table_objects_snapshot/`)과 합성 정면 직육면체에서
각 물체별로 `allow_single_side_occlusion=True` vs `False` 최선 후보의 TCP 단면(`y_tcp, z_tcp`)과
실루엣 proximity(`|n · view_dir|`), 접촉 밴드(`m_l`, `m_r`) 법선 분포를 개별 원본 PNG로 저장한다.
"""

from __future__ import annotations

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
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "cobot2_perception"))
sys.path.insert(0, str(ROOT / "scripts"))

from cobot2_perception.grasp_6dof_gpg import (
    Gpg6DCandidate,
    Gpg6DConfig,
    _voxel_downsample,
    estimate_normals_and_darboux,
    select_grasps_gpg_6dof,
)
from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter
from eval_gt_vs_cc_ablation import FRUIT_SCENE_SPECS, _backproject_full, _points_in_spec

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(FONT_PATH).exists():
    fm.fontManager.addfont(FONT_PATH)
    _fp = fm.FontProperties(fname=FONT_PATH).get_name()
    plt.rcParams["font.family"] = _fp
plt.rcParams["axes.unicode_minus"] = False


def _load_live_click(name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, tuple, np.ndarray], str]:
    d = ROOT / "runs" / "live_clicks" / name
    m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    dm = np.load(d / "depth_m.npy")
    mask = cv2.imread(str(d / "mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    intr = tuple(float(x) for x in m["intrinsics_fx_fy_cx_cy"])
    T_bc = np.asarray(m["T_base_cam"], dtype=np.float64)
    cam = T_bc[:3, 3]
    fx, fy, cx, cy = intr
    H, W = dm.shape
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    ok = np.isfinite(dm) & (dm >= 0.08)
    pts_c = np.stack([(uu - cx) * dm / fx, (vv - cy) * dm / fy, dm], axis=-1)
    pts_b = pts_c @ T_bc[:3, :3].T + T_bc[:3, 3][None, None, :]
    target = pts_b[ok & mask]
    z_med = float(np.median(dm[ok & mask]))
    r_px = int(np.clip(round(0.004 * fx / max(0.15, z_med)), 2, 12))
    excl = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))) > 0
    scene = pts_b[ok & (~excl)]
    return target, scene, cam, (dm, intr, T_bc), m["label"]


def _load_table_snapshot(obj: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, tuple, np.ndarray], str]:
    d = np.load(ROOT / "runs" / "table_objects_snapshot" / "snapshot.npz", allow_pickle=True)
    rgb, dm = d["rgb"], d["depth_m"]
    intr = tuple(float(x) for x in d["intr"])
    T_bc = np.asarray(d["T_base_cam"], dtype=np.float64)
    cam = T_bc[:3, 3]
    pg, _, ok = _backproject_full(rgb, dm, intr, T_bc)
    pa = pg[ok]
    m_obj = _points_in_spec(pa, FRUIT_SCENE_SPECS[obj], pad_m=0.003)
    target = pa[m_obj]
    m_2d = np.zeros(dm.shape[:2], dtype=np.uint8)
    m_2d[ok] = m_obj.astype(np.uint8)
    d_m = dm[m_2d > 0]
    z_med = float(np.median(d_m[np.isfinite(d_m) & (d_m >= 0.14)]))
    r_px = int(np.clip(round(0.004 * intr[0] / max(0.15, z_med)), 2, 12))
    excl = cv2.dilate(m_2d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))) > 0
    scene = pg[ok & (~excl)]
    return target, scene, cam, (dm, intr, T_bc), obj


def _make_synthetic_cuboid_front() -> Tuple[np.ndarray, np.ndarray, np.ndarray, None, str]:
    """정면(앞면)만 보이고 뒷면·옆면 일부가 가려진 직육면체 (80x44x60 mm)."""
    rng = np.random.default_rng(7)
    sx, sy, sz = 0.080, 0.044, 0.060
    pts = []
    # 앞면(-Y) + 윗면(+Z)만 강하게 관측된 상황(옆면/뒷면 없음)
    p_front = np.column_stack([
        rng.uniform(-0.5 * sx, 0.5 * sx, 500),
        np.full(500, -0.5 * sy),
        rng.uniform(-0.5 * sz, 0.5 * sz, 500),
    ])
    p_top = np.column_stack([
        rng.uniform(-0.5 * sx, 0.5 * sx, 400),
        rng.uniform(-0.5 * sy, 0.5 * sy, 400),
        np.full(400, 0.5 * sz),
    ])
    # 테이블 평면 z=-0.030
    xs = np.arange(-0.18, 0.181, 0.012)
    ys = np.arange(-0.18, 0.181, 0.012)
    uu, vv = np.meshgrid(xs, ys)
    plane = np.column_stack([uu.ravel(), vv.ravel(), np.full(uu.size, -0.5 * sz)])
    cam = np.array([0.0, -0.32, 0.16], dtype=np.float64)
    return np.vstack([p_front, p_top]), plane, cam, None, "cuboid_front_only"


def _analyze_candidate(
    cand: Optional[Gpg6DCandidate],
    pts: np.ndarray,
    normals: np.ndarray,
    cam: np.ndarray,
    cfg: Gpg6DConfig,
) -> Dict[str, Any]:
    if cand is None:
        return {}
    R_g = Rotation.from_quat(cand.quat_xyzw).as_matrix()
    p_g = np.asarray(cand.grasp_center_m, dtype=np.float64)
    y_c_axis = R_g[:, 1]
    z_a_axis = R_g[:, 2]
    p_tcp = (pts - p_g[None, :]) @ R_g
    in_jaw = (
        (np.abs(p_tcp[:, 0]) <= cfg.jaw_half_x_m)
        & (np.abs(p_tcp[:, 1]) <= 0.5 * cfg.max_width_m)
        & (p_tcp[:, 2] >= -cfg.jaw_back_z_m)
        & (p_tcp[:, 2] <= cfg.jaw_front_z_m)
    )
    hw = 0.5 * cand.width_m
    band = cfg.jaw_contact_band_m
    is_side = np.abs(normals @ z_a_axis) < cfg.side_normal_max_approach_cos
    m_l = in_jaw & (p_tcp[:, 1] >= -hw - 0.002) & (p_tcp[:, 1] <= -hw + band) & is_side
    m_r = in_jaw & (p_tcp[:, 1] >= hw - band) & (p_tcp[:, 1] <= hw + 0.002) & is_side

    v_dir = cam[None, :] - pts
    v_norm = np.linalg.norm(v_dir, axis=1, keepdims=True)
    v_dir = v_dir / np.maximum(v_norm, 1e-9)
    nv = np.abs(np.einsum("ni,ni->n", normals, v_dir))

    ray = p_g - cam
    ray = ray / max(1e-9, float(np.linalg.norm(ray)))
    cam_ang = math.degrees(math.acos(float(np.clip(np.dot(z_a_axis, ray), -1.0, 1.0))))

    return {
        "p_tcp": p_tcp,
        "in_jaw": in_jaw,
        "m_l": m_l,
        "m_r": m_r,
        "nv": nv,
        "cam_ang_deg": round(cam_ang, 1),
        "cnt_l": int(m_l.sum()),
        "cnt_r": int(m_r.sum()),
        "nv_l_med": round(float(np.median(nv[m_l])), 2) if m_l.any() else None,
        "nv_r_med": round(float(np.median(nv[m_r])), 2) if m_r.any() else None,
        "y_span_jaw_mm": round(float((p_tcp[in_jaw, 1].max() - p_tcp[in_jaw, 1].min()) * 1000), 1) if in_jaw.any() else 0.0,
        "R_g": R_g,
        "p_g": p_g,
    }


def _plot_case(
    out_png: Path,
    title: str,
    true_width_note: str,
    pts: np.ndarray,
    normals: np.ndarray,
    cam: np.ndarray,
    sel_t,
    sel_f,
    cfg: Gpg6DConfig,
) -> Dict[str, Any]:
    fig = plt.figure(figsize=(13.6, 5.4), dpi=130)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.24)
    summary: Dict[str, Any] = {"title": title, "true_width_note": true_width_note}

    for col, (lbl, sel) in enumerate([("single=True (현행 기본)", sel_t), ("single=False (full_both 강제)", sel_f)]):
        ax = fig.add_subplot(gs[0, col])
        cand = sel.best
        if cand is None:
            ax.text(0.5, 0.5, f"REFUSED (0/{sel.total_evaluated})\n{sel.nbv_reason}\n{sel.rejected_reasons}",
                    ha="center", va="center", fontsize=9.5, color="#b91c1c", transform=ax.transAxes)
            ax.set_title(f"[{lbl}] → REFUSED", fontsize=10.5, fontweight="bold", color="#b91c1c")
            ax.set_axis_off()
            summary[lbl] = {"refused": True, "passed": 0, "total": sel.total_evaluated, "rejected": dict(sel.rejected_reasons)}
            continue

        info = _analyze_candidate(cand, pts, normals, cam, cfg)
        p_tcp = info["p_tcp"] * 1000.0
        nv = info["nv"]
        in_jaw = info["in_jaw"]
        m_l, m_r = info["m_l"], info["m_r"]

        # 전체 점군을 TCP (y, z) 단면에 투영, 색상은 |n·view_dir| (0=실루엣 끝단 빨강, 1=정면 초록)
        bg = ax.scatter(p_tcp[:, 1], p_tcp[:, 2], c=nv, cmap="RdYlGn", vmin=0.0, vmax=1.0, s=10, alpha=0.55, label="전체 관측점 (색=|n·v|)")
        # 조(jaw) 단면 안의 점 강조
        ax.scatter(p_tcp[in_jaw, 1], p_tcp[in_jaw, 2], facecolors="none", edgecolors="#1e293b", s=16, linewidths=0.45, alpha=0.45, label="조(jaw) 슬라이스")
        if m_l.any():
            ax.scatter(p_tcp[m_l, 1], p_tcp[m_l, 2], c="#2563eb", s=26, zorder=5, label=f"좌측 접촉밴드 m_l ({info['cnt_l']}점, |n·v|={info['nv_l_med']})")
        if m_r.any():
            ax.scatter(p_tcp[m_r, 1], p_tcp[m_r, 2], c="#9333ea", s=26, zorder=5, label=f"우측 접촉밴드 m_r ({info['cnt_r']}점, |n·v|={info['nv_r_med']})")

        # 그리퍼 양 날(jaw pads) 위치
        hw = 0.5 * cand.width_m * 1000.0
        ax.axvline(-hw, color="#2563eb", lw=2.0, ls="--")
        ax.axvline(+hw, color="#9333ea", lw=2.0, ls="--")
        ax.axvspan(-hw, -hw + cfg.jaw_contact_band_m * 1000.0, color="#2563eb", alpha=0.10)
        ax.axvspan(hw - cfg.jaw_contact_band_m * 1000.0, hw, color="#9333ea", alpha=0.10)
        # 접근 방향 화살표 (-Z -> 0)
        ax.annotate("", xy=(0, 0), xytext=(0, -34), arrowprops=dict(arrowstyle="->", lw=2.0, color="#111827"))
        ax.text(1.5, -31, "접근(+z_appr)", fontsize=8.0, color="#111827", fontweight="bold")
        ax.axhline(0, color="#64748b", lw=0.7, ls=":")
        ax.axvline(0, color="#64748b", lw=0.7, ls=":")

        # 카메라 시선 방향을 TCP (y, z)에 투영
        cam_dir_w = cam - info["p_g"]
        cam_dir_w /= max(1e-9, float(np.linalg.norm(cam_dir_w)))
        cam_tcp = info["R_g"].T @ cam_dir_w
        ax.annotate("", xy=(cam_tcp[1] * 28, cam_tcp[2] * 28), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", lw=2.0, color="#dc2626"))
        ax.text(cam_tcp[1] * 30, cam_tcp[2] * 30, "카메라", fontsize=8.0, color="#dc2626", fontweight="bold")

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("TCP y_close (mm) — 파지 폭 축")
        ax.set_ylabel("TCP z_appr (mm) — 접근 깊이 축")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", fontsize=7.0, framealpha=0.88)
        mode_c = "#0f766e" if cand.antipodal_mode == "full_both" else "#c2410c"
        ax.set_title(
            f"[{lbl}] {cand.antipodal_mode}\n"
            f"pass={sel.passed_count}/{sel.total_evaluated} | W={cand.width_m*1000:.1f}mm | d*={cand.insert_depth_m*1000:.1f}mm | "
            f"cam_ang={info['cam_ang_deg']}° | angL={cand.antipodal_angle_l_deg}°, angR={cand.antipodal_angle_r_deg}°",
            fontsize=9.2,
            fontweight="bold",
            color=mode_c,
        )
        if col == 1:
            cb = fig.colorbar(bg, ax=ax, fraction=0.042, pad=0.02)
            cb.set_label("|n·v| (0=실루엣 끝단, 1=정면)", fontsize=8.0)

        summary[lbl] = {
            "refused": False,
            "passed": sel.passed_count,
            "total": sel.total_evaluated,
            "mode": cand.antipodal_mode,
            "width_mm": round(cand.width_m * 1000.0, 1),
            "insert_depth_mm": round(cand.insert_depth_m * 1000.0, 1),
            "cam_ang_deg": info["cam_ang_deg"],
            "ang_l_deg": cand.antipodal_angle_l_deg,
            "ang_r_deg": cand.antipodal_angle_r_deg,
            "cnt_l": info["cnt_l"],
            "cnt_r": info["cnt_r"],
            "nv_l_med": info["nv_l_med"],
            "nv_r_med": info["nv_r_med"],
            "score": cand.score,
            "z_appr": list(cand.approach_axis),
        }

    fig.suptitle(f"{title}   ({true_width_note})", fontsize=12.0, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.06, right=0.95, top=0.83, bottom=0.12)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return summary


def main() -> int:
    out_dir = ROOT / "runs" / "occlusion_boundary_viz"
    out_dir.mkdir(parents=True, exist_ok=True)
    sf = UrdfMeshSelfFilter.from_rg2_urdf()
    cfg_base = Gpg6DConfig(enable_free_space_gate=True)

    cases = [
        ("01_live_201416_apple", "실측 클릭: apple (201416)", "실제 구 직경 72.0 mm", lambda: _load_live_click("20270101_201416_566_apple")),
        ("02_live_201311_pineapple", "실측 클릭: pineapple (201311)", "몸통 원통 직경 ~62 mm", lambda: _load_live_click("20270101_201311_068_pineapple")),
        ("03_live_201406_pineapple", "실측 클릭: pineapple (201406)", "몸통 원통 직경 ~62 mm", lambda: _load_live_click("20270101_201406_172_pineapple")),
        ("04_live_201322_banana", "실측 클릭: banana (201322)", "단면 폭 ~24~30 mm", lambda: _load_live_click("20270101_201322_264_banana")),
        ("05_snap_orange", "스냅샷: orange", "구형 오렌지", lambda: _load_table_snapshot("orange")),
        ("06_snap_watermelon_slice", "스냅샷: watermelon_slice", "삼각 쐐기", lambda: _load_table_snapshot("watermelon_slice")),
        ("07_snap_smartphone", "스냅샷: smartphone (실제 직육면체)", "납작한 박스 (바닥 밀착)", lambda: _load_table_snapshot("smartphone")),
        ("08_synthetic_cuboid_front", "합성: 정면+윗면만 보이는 직육면체", "실제 폭 80×44×60 mm", _make_synthetic_cuboid_front),
    ]

    all_summary: List[Dict[str, Any]] = []
    for fname, title, note, loader in cases:
        target, scene, cam, depth_vis, _ = loader()
        pts = _voxel_downsample(target, cfg_base.voxel_size_m)
        if pts.shape[0] > cfg_base.max_target_eval_pts:
            pts = pts[:: max(1, pts.shape[0] // cfg_base.max_target_eval_pts)]
        normals, _, _ = estimate_normals_and_darboux(pts, knn=cfg_base.normal_knn, camera_pos=cam)

        sel_t = select_grasps_gpg_6dof(
            target, scene_cloud=scene, camera_pos=cam, depth_visibility=depth_vis,
            self_filter=sf, config=Gpg6DConfig(enable_free_space_gate=True, allow_single_side_occlusion=True),
        )
        sel_f = select_grasps_gpg_6dof(
            target, scene_cloud=scene, camera_pos=cam, depth_visibility=depth_vis,
            self_filter=sf, config=Gpg6DConfig(enable_free_space_gate=True, allow_single_side_occlusion=False),
        )
        s = _plot_case(out_dir / f"{fname}.png", title, note, pts, normals, cam, sel_t, sel_f, cfg_base)
        s["file"] = f"{fname}.png"
        all_summary.append(s)
        print(f"Saved {fname}.png")

    (out_dir / "summary.json").write_text(json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
