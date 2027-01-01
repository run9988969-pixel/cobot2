#!/usr/bin/env python3
"""한글 설명 + 3D 실제 RG2 STL 움직임 동기화 `find_valid_depth_window` / `clip()` 시각화 생성기.

모든 충돌 판정과 폭(`w_ref`) 측정은 `cobot2_perception.grasp_6dof_gpg`의 실제 함수로 수행하며,
`runs/gpg_v3_algo_explained/` 아래에 한글 해부도 PNG 2종 + 좌측(3D RG2 STL 동기화)·우측(2D 단면·탐색바)
느린 단계별 GIF 4종을 저장한다.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image as PILImage

from cobot2_perception.grasp_6dof_gpg import (
    Gpg6DConfig,
    ScenePlane,
    _build_local_axes,
    _normalize,
    _probe_depth_collision,
    _tip_z_for_width,
    _voxel_downsample,
    estimate_normals_and_darboux,
    extract_scene_planes,
    measure_rg2_flat_pad_depth_m,
    select_grasps_gpg_6dof,
)
from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter, compute_rg2_link_transforms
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
        prop = fm.FontProperties(fname=reg)
        plt.rcParams["font.family"] = prop.get_name()
    plt.rcParams["axes.unicode_minus"] = False


def _sample_can_scene(radius_m: float, height_m: float = 0.115):
    th = np.linspace(-math.pi * 0.56, math.pi * 0.56, 44)
    zs = np.linspace(0.002, height_m, 22)
    tt, zz = np.meshgrid(th, zs)
    obj = np.column_stack([radius_m * np.sin(tt).ravel(), -radius_m * np.cos(tt).ravel(), zz.ravel()])
    px = np.arange(-0.18, 0.181, 0.012)
    py = np.arange(-0.18, 0.181, 0.012)
    uu, vv = np.meshgrid(px, py)
    plane = np.column_stack([uu.ravel(), vv.ravel(), np.zeros(uu.size)])
    plane = plane[(uu.ravel() ** 2 + vv.ravel() ** 2) > (radius_m * 0.95) ** 2]
    cam = np.array([0.0, -0.36, 0.11], dtype=np.float64)
    cols_sc = np.tile(np.array([[0.76, 0.78, 0.82]]), (plane.shape[0], 1))
    return obj, plane, cols_sc, cam


def _fig_to_pil(fig) -> PILImage.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    img = PILImage.fromarray(buf[:, :, :3].copy(), mode="RGB")
    plt.close(fig)
    return img


def _render_rg2_pad_anatomy(sf: UrdfMeshSelfFilter, pad_depth_m: float, out_png: Path):
    """물체 고정(`p_entry = 0 mm`) 기준으로 상단(그리퍼 3단계 깊이)과 하단(같은 x축 깊이별 단면 폭 W(d)·상태)을 정렬한 해부도."""
    open_w = 0.040
    tip_z = _tip_z_for_width(sf, open_w)
    pad_mm = pad_depth_m * 1000.0

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.5, 6.8), dpi=135, sharex=True, gridspec_kw={"height_ratios": [2.8, 1.25]}
    )
    fig.patch.set_facecolor("white")

    # 1) 물체 고정: Ø24 mm 원통 (앞면 p_entry = 0 mm, 중심 = 12 mm, 뒷면 = 24 mm)
    th = np.linspace(0, 2 * math.pi, 100)
    ax_top.fill(12.0 + 12.0 * np.cos(th), 12.0 * np.sin(th), color="#bbf7d0", alpha=0.55, zorder=1)
    ax_top.plot(12.0 + 12.0 * np.cos(th), 12.0 * np.sin(th), color="#15803d", lw=2.5, zorder=2, label="고정 물체: 얇은 캔 Ø24 mm (0~24 mm)")
    ax_top.axvline(0.0, color="#0f172a", lw=1.4, ls=":")
    ax_top.text(0.4, -56, "p_entry\n0 mm", fontsize=7.2, color="#0f172a", fontweight="bold")
    ax_top.axvline(12.0, color="#15803d", lw=1.2, ls="--", alpha=0.7)
    ax_top.text(12.4, -56, "물체 중심\n12 mm", fontsize=7.0, color="#15803d")
    ax_top.axvline(24.0, color="#475569", lw=1.1, ls=":", alpha=0.7)
    ax_top.text(24.4, -56, "물체 뒷면\n24 mm", fontsize=7.0, color="#475569")

    # 2) 동일한 RG2 STL을 3개 진입 깊이(d = 12 / 24 / 42 mm)로 배치 (왼쪽 → 오른쪽 접근)
    gripper_cases = [
        (12.0, "#15803d", "정상(권장) d*=12 mm", "팁이 중심(12 mm)\n패드 안: 0~12 mm", (-10.0, 44.0), 0.72, 10.0),
        (24.0, "#0284c7", "정상(전체 포함) d=24 mm", "전체가 평행 패드(29.8 mm) 안\n접촉 넓음·뒤쪽 여유 작음", (15.0, 44.0), 0.48, 8.0),
        (42.0, "#dc2626", "불량(과삽입) d=42 mm", "너클(31.4 mm)·공동 진입!\n감싸기만 하고 충돌/헛물림", (46.0, 44.0), 0.50, 8.0),
    ]
    for d_mm, col, lbl, note, txt_xy, al, sz in gripper_cases:
        T_g = np.eye(4, dtype=np.float64)
        T_g[:3, 3] = np.array([0.0, 0.0, (d_mm / 1000.0) - tip_z])
        m_g = sf.get_world_meshes(compute_rg2_link_transforms(T_g, width_m=open_w), padding_m=0.0)
        for lk in ("rg2_left_inner_finger", "rg2_right_inner_finger"):
            vs = m_g[lk][0]
            # 평행 패드 구간(팁에서 29.8 mm 이내)만 진하게 강조
            dt = d_mm - vs[:, 2] * 1000.0
            m_pad = dt <= pad_mm + 0.2
            ax_top.scatter(vs[m_pad, 2] * 1000.0, vs[m_pad, 1] * 1000.0, c=col, s=sz, alpha=al, zorder=3)
            if d_mm == 42.0:
                ax_top.scatter(vs[~m_pad, 2] * 1000.0, vs[~m_pad, 1] * 1000.0, c="#991b1b", s=8, alpha=0.35, zorder=2)
        if d_mm == 42.0:
            # 과삽입 시 실제로 물체와 간섭하는 안쪽 너클(inner_knuckle)도 표시
            ik = np.vstack([m_g["rg2_left_inner_knuckle"][0], m_g["rg2_right_inner_knuckle"][0]])
            ax_top.scatter(ik[:, 2] * 1000.0, ik[:, 1] * 1000.0, c="#334155", s=7.0, alpha=0.55, zorder=4, label="d=42 mm 시 안쪽 너클(충돌!)")
        # 손가락 끝 위치 수직선
        ax_top.axvline(d_mm, color=col, lw=2.2 if d_mm == 12.0 else 1.7, ls="-" if d_mm == 12.0 else "--", zorder=4)
        ax_top.scatter([d_mm], [0.0], color=col, s=55, zorder=6)
        ax_top.annotate(
            f"{lbl}\n{note}",
            xy=(d_mm, 20.0), xytext=txt_xy,
            fontsize=7.2, fontweight="bold", color=col, ha="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=1.4),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.94),
        )

    ax_top.scatter([], [], c="#15803d", s=24, label="그리퍼 d*=12 mm (팁이 중심)")
    ax_top.scatter([], [], c="#0284c7", s=24, label="그리퍼 d=24 mm (전체 포함)")
    ax_top.scatter([], [], c="#dc2626", s=24, label="그리퍼 d=42 mm (패드 초과·공동 진입)")

    ax_top.set_xlim(-30, 56)
    ax_top.set_ylim(-60, 62)
    ax_top.set_ylabel("닫힘축 y_close (mm)", fontsize=8.8)
    ax_top.set_title("고정된 Ø24 mm 캔에 대한 RG2 그리퍼 3단계 깊이 비교 (상·하단 동일 x축: p_entry=0 mm)", fontsize=10.8, fontweight="bold")
    ax_top.legend(loc="lower left", fontsize=6.9, framealpha=0.93)
    ax_top.grid(alpha=0.20)

    # 하단: 상단과 정확히 같은 x축(삽입 깊이 d)에 따른 Ø24 mm 캔 단면 폭 W(d) & 패드 유효 영역
    ds = np.linspace(0.0, 52.0, 260)
    # 캔 중심 (12, 0), 반지름 R=12 mm의 깊이 d에서의 이론 단면 폭 2*sqrt(R^2 - (d-R)^2)
    w_can = np.where((ds >= 0.0) & (ds <= 24.0), 2.0 * np.sqrt(np.maximum(0.0, 12.0 ** 2 - (ds - 12.0) ** 2)), 0.0)
    # 평행 패드 한계(29.8 mm) 및 캔 충돌 기준 배경
    ax_bot.axvspan(0.0, pad_mm, color="#dcfce7", alpha=0.50, label=f"평행 패드 유효 깊이 (0 ~ {pad_mm:.1f} mm)")
    ax_bot.axvspan(pad_mm, 56.0, color="#fee2e2", alpha=0.50, label=f"패드 초과 · 너클/공동 위험 (> {pad_mm:.1f} mm)")
    ax_bot.plot(ds, w_can, color="#15803d", lw=2.5, label="깊이 d에서의 캔 단면 폭 W(d)")
    ax_bot.fill_between(ds, 0.0, w_can, color="#22c55e", alpha=0.18)

    # 상단과 똑같은 수직 기준선 3개
    for d_mm, col in [(12.0, "#15803d"), (24.0, "#0284c7"), (42.0, "#dc2626")]:
        ax_bot.axvline(d_mm, color=col, lw=2.0 if d_mm == 12.0 else 1.6, ls="-" if d_mm == 12.0 else "--")
    ax_bot.axvline(0.0, color="#0f172a", lw=1.2, ls=":")
    ax_bot.axvline(pad_mm, color="#b91c1c", lw=1.7, ls="-.")
    ax_bot.scatter([12.0, 24.0, 42.0], [24.0, 0.0, 0.0], color=["#15803d", "#0284c7", "#dc2626"], s=58, zorder=5)
    ax_bot.text(12.0, 26.2, "최대 폭 24 mm\n(중심 d*=12 mm)", fontsize=7.0, color="#166534", ha="center", fontweight="bold")
    ax_bot.text(29.8, 25.0, f"패드 끝\n{pad_mm:.1f} mm", fontsize=6.9, color="#b91c1c", ha="center", fontweight="bold")
    ax_bot.text(42.0, 12.0, "캔 벗어남 +\n너클 충돌", fontsize=7.0, color="#991b1b", ha="center", fontweight="bold")

    ax_bot.set_ylim(-2, 34)
    ax_bot.set_xlabel("물체 진입점 p_entry 기준 삽입 깊이 d (mm)  —  상단 그림과 x축 동일 정렬", fontsize=8.8)
    ax_bot.set_ylabel("단면 폭 W(d) (mm)", fontsize=8.8)
    ax_bot.legend(loc="upper left", fontsize=7.0, framealpha=0.92)
    ax_bot.grid(alpha=0.22)

    fig.tight_layout()
    fig.savefig(out_png, dpi=135)
    plt.close(fig)


def _render_clip_cases_diagram(pad_depth_m: float, out_png: Path):
    """한글 설명이 포함된 `d* = clip(0.5 * w_ref, d_min, d_max)` 5가지 결과 비교."""
    pad_mm = pad_depth_m * 1000.0
    cases = [
        ("① 아주 얇은 물체\n(0.5×w_ref < d_min)\n예: 펜 Ø10 mm", 8.0, 29.8, 5.0, 8.0, "d_min(8.0 mm)으로 하한 고정\n(너무 얕은 집기 방지)", "#0284c7", True),
        ("② 적당/얇은 캔\n(d_min ≤ 0.5×w_ref ≤ d_max)\n예: thin_can_24mm", 8.0, 29.8, 12.0, 12.0, "중심(W/2=12.0 mm) 그대로 채택\n(뒤쪽 공동 진입 없음)", "#15803d", True),
        ("③ 굵은 캔/과일\n(0.5×w_ref > d_max)\n예: thick_can_76mm, 사과", 8.0, 29.8, 39.1, 29.8, "d_max(29.8 mm)로 상한 포화\n(reaches_center=False 표시)", "#d97706", True),
        ("④ 지지면 제한(이진 탐색)\n(충돌 직전 - 2 mm 백오프)\n예: 박스 위 바나나", 8.0, 15.9, 10.9, 10.9, "평면 충돌로 d_max 축소\n(15.9 mm 내 안전 중심 파지)", "#0f766e", True),
        ("⑤ 바닥에 납작한 물체\n(d_min에서 이미 충돌!)\n예: 스마트폰", 8.0, None, 37.0, None, "즉시 거부 → needs_nbv=True\n(유효 깊이 구간 없음)", "#b91c1c", False),
    ]
    fig, ax = plt.subplots(figsize=(10.4, 5.6), dpi=135)
    y_pos = np.arange(len(cases))[::-1]
    ax.axvspan(pad_mm, 46.0, color="#fee2e2", alpha=0.55, label=f"RG2 벌어진 공동 (> {pad_mm:.1f} mm)")
    ax.axvline(pad_mm, color="#b91c1c", lw=1.8, ls="--", label=f"클램핑 패드 깊이 = {pad_mm:.1f} mm")
    ax.axvline(8.0, color="#475569", lw=1.5, ls="--", label="d_min = 8.0 mm")

    for yi, (lbl, d_min, d_max, raw_half_w, d_star, note, col, ok) in zip(y_pos, cases):
        if ok and d_max is not None and d_star is not None:
            ax.barh(yi, d_max - d_min, left=d_min, height=0.44, color="#bbf7d0", edgecolor="#15803d", lw=1.1)
            if abs(raw_half_w - d_star) > 0.6:
                ax.annotate("", xy=(d_star, yi), xytext=(raw_half_w, yi),
                            arrowprops=dict(arrowstyle="->", color=col, lw=2.3))
            ax.scatter([raw_half_w], [yi], s=78, color="white", edgecolor=col, lw=2.2, zorder=5)
            ax.scatter([d_star], [yi], s=95, marker="D", color=col, edgecolor="#0f172a", lw=1.0, zorder=6)
            tx = max(d_max, raw_half_w) + 1.0 if raw_half_w < 33 else 31.0
            ty = yi + (0.29 if raw_half_w >= 33 else 0.0)
            ax.text(tx, ty, f"d*={d_star:.1f} mm | {note}", va="center", fontsize=7.0, color=col, fontweight="bold")
        else:
            ax.scatter([raw_half_w], [yi], s=78, color="white", edgecolor=col, lw=2.0, zorder=5)
            ax.text(9.0, yi, f"거부: {note}", va="center", fontsize=7.6, color=col, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[0] for c in cases], fontsize=8.0)
    ax.set_xlim(0, 46)
    ax.set_xlabel("물체 진입점 p_entry 기준 삽입 깊이 (mm)", fontsize=9.0)
    ax.set_title("clip(0.5 × w_ref, d_min, d_max) 적용 결과 5가지 유형", fontsize=11.0, fontweight="bold")
    leg = [
        mpatches.Patch(color="#bbf7d0", ec="#15803d", label="유효 깊이 구간 [d_min, d_max]"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#334155", markeredgewidth=2.0, markersize=7, label="목표 중심 0.5×w_ref (clip 전)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#15803d", markeredgecolor="#0f172a", markersize=7, label="최종 깊이 d* (clip 후)"),
    ]
    h, l = ax.get_legend_handles_labels()
    ax.legend(h + leg, l + [e.get_label() for e in leg], loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.3, frameon=False)
    ax.grid(axis="x", alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_png, dpi=135, bbox_inches="tight")
    plt.close(fig)


_ERR_KO = {
    "plane_collision_grasp": "지지면 평면 충돌",
    "plane_collision_pregrasp": "접근 경로 평면 충돌",
    "scene_collision_grasp": "주변 점군 충돌",
    "scene_collision_pregrasp": "접근 경로 주변 충돌",
    "palm_object_collision": "손바닥/너클 ↔ 물체 충돌",
    "finger_object_collision": "열린 손가락 ↔ 물체 관통",
    "no_jaw_contact": "접촉점 부족",
    "width_out_of_range": "파지 폭 범위 이탈",
}


def _trace_find_valid_depth_window(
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
) -> List[dict]:
    R_grasp = np.column_stack([x_orth, y_close, z_appr])
    d_min = float(cfg.min_grip_dist_m)
    d_pad = min(float(cfg.max_grip_dist_m), float(pad_depth_m))
    steps: List[dict] = []

    steps.append({
        "stage": "1단계: 물체 표면 진입점(p_entry) 설정",
        "desc": "접근 광선이 물체 앞면에 처음 닿은 지점을 d = 0.0 mm로 잡습니다.\n이제 RG2 평행 패드 범위 [d_min=8.0, d_pad=29.8] mm 안을 탐색합니다.",
        "cur_d": 0.0, "cur_status": "entry", "lo": None, "hi": None,
        "d_max_safe": None, "w_ref": None, "raw_half_w": None, "d_star": None,
        "open_w": 0.045, "color": "#334155",
    })

    err_lo, w_lo = _probe_depth_collision(
        pts, p_entry, d_min, z_appr, R_grasp, y_close, scene_pts, None, scene_planes, pts, sf, cfg
    )
    open_lo = max(w_lo + 0.008, min(0.095, max(0.025, w_lo + 0.022))) if w_lo > 0 else 0.070
    if err_lo is not None:
        ek = _ERR_KO.get(err_lo, err_lo)
        steps.append({
            "stage": f"2단계: 하한 d_min=8.0 mm 검사 → 충돌! ({ek})",
            "desc": f"최소 접촉 깊이(8.0 mm)부터 이미 [{ek}]이 발생합니다.\n이진 탐색을 하지 않고 즉시 거부 → needs_nbv=True (다른 시점 필요).",
            "cur_d": d_min * 1000.0, "cur_status": err_lo, "lo": None, "hi": d_min * 1000.0,
            "d_max_safe": None, "w_ref": w_lo * 1000.0 if w_lo > 0 else None,
            "raw_half_w": None, "d_star": None, "open_w": open_lo, "color": "#dc2626",
        })
        return steps

    steps.append({
        "stage": "2단계: 하한 d_min=8.0 mm 검사 → 통과 (OK)",
        "desc": f"최소 깊이 8.0 mm에서 충돌이 없습니다 (단면 폭 {w_lo*1000:.1f} mm).\nlo=8.0 mm로 두고, 상한(클램핑 패드 끝 {d_pad*1000:.1f} mm)을 검사합니다.",
        "cur_d": d_min * 1000.0, "cur_status": "ok", "lo": d_min * 1000.0, "hi": d_pad * 1000.0,
        "d_max_safe": None, "w_ref": None, "raw_half_w": None, "d_star": None,
        "open_w": open_lo, "color": "#0284c7",
    })

    err_hi, w_hi = _probe_depth_collision(
        pts, p_entry, d_pad, z_appr, R_grasp, y_close, scene_pts, None, scene_planes, pts, sf, cfg
    )
    open_hi = max(w_hi + 0.008, min(0.095, max(0.025, w_hi + 0.022))) if w_hi > 0 else 0.060
    if err_hi is None:
        d_max_safe = d_pad
        w_ref = w_hi
        steps.append({
            "stage": f"3단계: 상한 d_pad={d_pad*1000:.1f} mm 검사 → 통과! (빠른 경로)",
            "desc": f"클램핑 패드 끝({d_pad*1000:.1f} mm)까지 충돌이 전혀 없습니다.\n이진 탐색을 생략하고 d_max = {d_max_safe*1000:.1f} mm (pad_limit)로 확정합니다.",
            "cur_d": d_pad * 1000.0, "cur_status": "ok", "lo": d_min * 1000.0, "hi": d_pad * 1000.0,
            "d_max_safe": d_max_safe * 1000.0, "w_ref": w_ref * 1000.0,
            "raw_half_w": None, "d_star": None, "open_w": open_hi, "color": "#0284c7",
        })
    else:
        ek = _ERR_KO.get(err_hi, err_hi)
        steps.append({
            "stage": f"3단계: 상한 d_pad={d_pad*1000:.1f} mm 검사 → 충돌! ({ek})",
            "desc": f"패드 끝까지 들어가면 [{ek}]이 발생합니다.\n[8.0, {d_pad*1000:.1f}] mm 구간에서 이진 탐색({cfg.depth_search_iters}회)을 시작합니다.",
            "cur_d": d_pad * 1000.0, "cur_status": err_hi, "lo": d_min * 1000.0, "hi": d_pad * 1000.0,
            "d_max_safe": None, "w_ref": None, "raw_half_w": None, "d_star": None,
            "open_w": open_hi, "color": "#dc2626",
        })
        lo, hi = d_min, d_pad
        w_ref = w_lo
        limiter = err_hi
        for it in range(1, max(3, int(cfg.depth_search_iters)) + 1):
            mid = 0.5 * (lo + hi)
            err_m, w_m = _probe_depth_collision(
                pts, p_entry, mid, z_appr, R_grasp, y_close, scene_pts, None, scene_planes, pts, sf, cfg
            )
            open_m = max(w_m + 0.008, min(0.095, max(0.025, w_m + 0.022))) if w_m > 0 else 0.050
            if err_m is None:
                lo = mid
                w_ref = w_m
                msg = f"무충돌 → 하한 lo를 {lo*1000:.2f} mm로 올림 (탐색 구간 [{lo*1000:.2f}, {hi*1000:.2f}] mm)"
                col = "#0284c7"
                tag = "통과"
            else:
                hi = mid
                limiter = err_m
                msg = f"충돌({_ERR_KO.get(err_m, err_m)}) → 상한 hi를 {hi*1000:.2f} mm로 내림 (구간 [{lo*1000:.2f}, {hi*1000:.2f}] mm)"
                col = "#dc2626"
                tag = "충돌"
            steps.append({
                "stage": f"이진 탐색 {it}/{cfg.depth_search_iters}회: 중간값 mid={mid*1000:.2f} mm → {tag}",
                "desc": msg,
                "cur_d": mid * 1000.0, "cur_status": "ok" if err_m is None else err_m,
                "lo": lo * 1000.0, "hi": hi * 1000.0,
                "d_max_safe": None, "w_ref": w_ref * 1000.0,
                "raw_half_w": None, "d_star": None, "open_w": open_m, "color": col,
            })
        d_max_safe = max(d_min, lo - float(cfg.depth_backoff_m))
        open_max = max(w_ref + 0.008, min(0.095, max(0.025, w_ref + 0.022)))
        steps.append({
            "stage": f"백오프(-{cfg.depth_backoff_m*1000:.1f} mm) 적용 → d_max = {d_max_safe*1000:.1f} mm",
            "desc": f"충돌 직전(lo={lo*1000:.1f} mm, 원인: {_ERR_KO.get(limiter, limiter)})에서\n안전 여유 2.0 mm를 빼서 유효 구간 [{d_min*1000:.1f}, {d_max_safe*1000:.1f}] mm 확정.",
            "cur_d": d_max_safe * 1000.0, "cur_status": "backoff",
            "lo": d_min * 1000.0, "hi": d_max_safe * 1000.0,
            "d_max_safe": d_max_safe * 1000.0, "w_ref": w_ref * 1000.0,
            "raw_half_w": None, "d_star": None, "open_w": open_max, "color": "#0f766e",
        })

    raw_half_w = 0.5 * w_ref
    d_star = float(np.clip(raw_half_w, d_min, d_max_safe))
    open_w = max(w_ref + 0.008, min(0.095, max(0.025, w_ref + 0.022)))
    steps.append({
        "stage": f"단면 폭 w_ref={w_ref*1000:.1f} mm 측정 → 중심 목표 0.5×w_ref={raw_half_w*1000:.1f} mm",
        "desc": f"확정된 d_max({d_max_safe*1000:.1f} mm)에서 잰 폭 w_ref = {w_ref*1000:.1f} mm.\n다음 단계에서 clip({raw_half_w*1000:.1f}, {d_min*1000:.1f}, {d_max_safe*1000:.1f})를 적용합니다.",
        "cur_d": d_max_safe * 1000.0, "cur_status": "measure",
        "lo": d_min * 1000.0, "hi": d_max_safe * 1000.0,
        "d_max_safe": d_max_safe * 1000.0, "w_ref": w_ref * 1000.0,
        "raw_half_w": raw_half_w * 1000.0, "d_star": None, "open_w": open_w, "color": "#0284c7",
    })

    if raw_half_w < d_min:
        clip_note = f"목표({raw_half_w*1000:.1f}) < d_min → 하한 {d_star*1000:.1f} mm로 올림"
    elif raw_half_w > d_max_safe:
        clip_note = f"목표({raw_half_w*1000:.1f}) > d_max → 상한 {d_star*1000:.1f} mm로 제한 (중심 미도달 표시)"
    else:
        clip_note = f"목표({raw_half_w*1000:.1f})가 유효 구간 안 → 중심 깊이 그대로 채택!"
    steps.append({
        "stage": f"최종 결과: d* = clip({raw_half_w*1000:.1f}, {d_min*1000:.1f}, {d_max_safe*1000:.1f}) = {d_star*1000:.1f} mm",
        "desc": f"{clip_note}\n왼쪽 3D 로봇 그리퍼도 d* = {d_star*1000:.1f} mm 위치로 최종 이동했습니다.",
        "cur_d": d_star * 1000.0, "cur_status": "final",
        "lo": d_min * 1000.0, "hi": d_max_safe * 1000.0,
        "d_max_safe": d_max_safe * 1000.0, "w_ref": w_ref * 1000.0,
        "raw_half_w": raw_half_w * 1000.0, "d_star": d_star * 1000.0, "open_w": open_w, "color": "#7c3aed",
    })
    return steps


def _draw_rg2_3d(ax, sf: UrdfMeshSelfFilter, p_grasp: np.ndarray, R: np.ndarray, open_w_m: float, finger_hex: str):
    tip_z = _tip_z_for_width(sf, open_w_m)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p_grasp - tip_z * R[:, 2]
    tfs = compute_rg2_link_transforms(T, width_m=open_w_m)
    for lname, (verts, faces) in sf.get_world_meshes(tfs, padding_m=0.0).items():
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            continue
        tris = verts[faces[:: max(1, len(faces) // 130)]]
        is_finger = "finger" in lname
        fc = finger_hex if is_finger else "#94a3b8"
        al = 0.56 if is_finger else 0.28
        ax.add_collection3d(Poly3DCollection(tris, facecolor=fc, edgecolor="#0f172a", linewidths=0.14, alpha=al))


def _render_synced_frame(
    obj_label_ko: str,
    step_idx: int,
    n_steps: int,
    st: dict,
    pts_obj: np.ndarray,
    pts_scene_full: np.ndarray,
    cols_scene_full: np.ndarray,
    scene_planes: List[ScenePlane],
    p_entry: np.ndarray,
    p_grasp_ref: np.ndarray,
    x_orth: np.ndarray,
    y_close: np.ndarray,
    z_appr: np.ndarray,
    pad_depth_m: float,
    sf: UrdfMeshSelfFilter,
    azim: float,
    elev: float,
) -> PILImage.Image:
    R = np.column_stack([x_orth, y_close, z_appr])
    center_y = float(np.dot(p_grasp_ref - p_entry, y_close))
    p_ref = p_entry + center_y * y_close

    cur_d_m = float(st["cur_d"]) / 1000.0
    p_cur = p_ref + cur_d_m * z_appr
    open_w = float(st["open_w"])
    is_hit = st["cur_status"] not in ("entry", "ok", "backoff", "measure", "final")
    finger_col = "#dc2626" if is_hit else ("#7c3aed" if st["cur_status"] == "final" else "#0284c7")

    fig = plt.figure(figsize=(13.6, 6.5), dpi=112)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.06, 1.15], height_ratios=[3.35, 1.1], hspace=0.30, wspace=0.18)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])

    # ---- 좌측: 3D 실제 RG2 STL + 장면 점군 동기화 뷰 ----
    m_loc = np.linalg.norm(pts_scene_full - p_ref[None, :], axis=1) <= 0.25
    ps3, cs3 = pts_scene_full[m_loc], cols_scene_full[m_loc]
    if ps3.shape[0] > 3200:
        step = max(1, ps3.shape[0] // 3200)
        ps3, cs3 = ps3[::step], cs3[::step]
    ax3d.scatter(ps3[:, 0], ps3[:, 1], ps3[:, 2], c=cs3, s=3.2, alpha=0.45, depthshade=False)
    po3 = pts_obj[:: max(1, len(pts_obj) // 480)]
    ax3d.scatter(po3[:, 0], po3[:, 1], po3[:, 2], c="#16a34a", s=7.5, alpha=0.68, label="물체 점군 (target_cloud)")

    p_tail = p_ref - 0.095 * z_appr
    ax3d.plot(
        [p_tail[0], p_ref[0] + 0.040 * z_appr[0]],
        [p_tail[1], p_ref[1] + 0.040 * z_appr[1]],
        [p_tail[2], p_ref[2] + 0.040 * z_appr[2]],
        color="#334155", lw=1.2, ls=":",
    )
    ax3d.scatter([p_ref[0]], [p_ref[1]], [p_ref[2]], color="#0f172a", s=45, label="p_entry (0 mm)")
    ax3d.scatter([p_cur[0]], [p_cur[1]], [p_cur[2]], color=finger_col, s=75, label=f"현재 그리퍼 끝 (d={st['cur_d']:.1f} mm)")

    if st["w_ref"] is not None:
        hw = 0.5 * (float(st["w_ref"]) / 1000.0)
        wd = (float(st["d_max_safe"]) if st["d_max_safe"] is not None else float(st["cur_d"])) / 1000.0
        pw = p_ref + wd * z_appr
        ax3d.plot(
            [pw[0] - hw * y_close[0], pw[0] + hw * y_close[0]],
            [pw[1] - hw * y_close[1], pw[1] + hw * y_close[1]],
            [pw[2] - hw * y_close[2], pw[2] + hw * y_close[2]],
            color="#0284c7", lw=3.8, label=f"w_ref = {st['w_ref']:.1f} mm",
        )

    _draw_rg2_3d(ax3d, sf, p_cur, R, open_w, finger_col)

    r3 = 0.16
    ax3d.set_xlim(p_ref[0] - r3, p_ref[0] + r3)
    ax3d.set_ylim(p_ref[1] - r3, p_ref[1] + r3)
    ax3d.set_zlim(p_ref[2] - r3 + 0.02, p_ref[2] + r3 + 0.02)
    ax3d.set_xlabel("X (m)", fontsize=8.0)
    ax3d.set_ylabel("Y (m)", fontsize=8.0)
    ax3d.set_zlabel("Z (m)", fontsize=8.0)
    ax3d.view_init(elev=elev, azim=azim)
    ax3d.set_title(f"3D 로봇 그리퍼 움직임 (실제 RG2 STL)\nd = {st['cur_d']:.1f} mm", fontsize=10.2, fontweight="bold")
    ax3d.legend(loc="upper left", fontsize=7.0, framealpha=0.90)

    # ---- 우측 상단: 2D 단면도 ----
    loc_obj = (pts_obj - p_ref[None, :]) @ R
    m_obj = np.abs(loc_obj[:, 0]) <= 0.018
    po_y, po_d = loc_obj[m_obj, 1] * 1000.0, loc_obj[m_obj, 2] * 1000.0

    sc_near = pts_scene_full[np.linalg.norm(pts_scene_full - p_ref[None, :], axis=1) <= 0.25]
    loc_sc = (sc_near - p_ref[None, :]) @ R if sc_near.shape[0] > 0 else np.empty((0, 3))
    m_sc = (np.abs(loc_sc[:, 0]) <= 0.022) & (np.abs(loc_sc[:, 1]) <= 0.085) & (loc_sc[:, 2] >= -0.020) & (loc_sc[:, 2] <= 0.065)
    ps_y, ps_d = loc_sc[m_sc, 1] * 1000.0, loc_sc[m_sc, 2] * 1000.0

    pad_mm = pad_depth_m * 1000.0
    ax1.axvspan(pad_mm, 54.0, color="#fee2e2", alpha=0.52, zorder=0, label=f"벌어진 공동 (> {pad_mm:.1f} mm)")
    if st["d_max_safe"] is not None:
        ax1.axvspan(8.0, st["d_max_safe"], color="#bbf7d0", alpha=0.52, zorder=1, label=f"유효 구간 [8.0, {st['d_max_safe']:.1f}] mm")
    elif st["lo"] is not None and st["hi"] is not None and st["hi"] > st["lo"]:
        ax1.axvspan(st["lo"], st["hi"], color="#fef08a", alpha=0.42, zorder=1, label=f"탐색 구간 [{st['lo']:.1f}, {st['hi']:.1f}] mm")

    tip_z = _tip_z_for_width(sf, open_w)
    T_g = np.eye(4, dtype=np.float64)
    T_g[:3, 3] = np.array([0.0, 0.0, cur_d_m - tip_z])
    m_g = sf.get_world_meshes(compute_rg2_link_transforms(T_g, width_m=open_w), padding_m=0.0)
    for lk in ("rg2_left_inner_finger", "rg2_right_inner_finger"):
        vs = m_g[lk][0]
        ax1.scatter(vs[:, 2] * 1000.0, vs[:, 1] * 1000.0, c=finger_col, s=8.0, alpha=0.55, zorder=3)
    ax1.scatter([], [], c=finger_col, s=26, alpha=0.88, label="RG2 STL 손가락")
    ik_vs = np.vstack([m_g["rg2_left_inner_knuckle"][0], m_g["rg2_right_inner_knuckle"][0]])
    ax1.scatter(ik_vs[:, 2] * 1000.0, ik_vs[:, 1] * 1000.0, c="#334155", s=4.5, alpha=0.35, zorder=2)

    if ps_d.size > 0:
        ax1.scatter(ps_d, ps_y, c="#94a3b8", s=8, alpha=0.50, zorder=2, label="주변 점군")
    if po_d.size > 0:
        ax1.scatter(po_d, po_y, c="#16a34a", s=18, alpha=0.84, edgecolors="#064e3b", linewidths=0.25, zorder=4, label="물체 점군")

    for pl in scene_planes:
        n_loc = R.T @ pl.normal
        p_loc = R.T @ (pl.point - p_ref)
        if abs(n_loc[1]) > 0.15 or abs(n_loc[2]) > 0.15:
            rhs = float(n_loc[1] * p_loc[1] + n_loc[2] * p_loc[2])
            if abs(n_loc[1]) >= abs(n_loc[2]):
                ds = np.linspace(-0.015, 0.055, 40)
                ys = (rhs - n_loc[2] * ds) / n_loc[1]
            else:
                ys = np.linspace(-0.075, 0.075, 40)
                ds = (rhs - n_loc[1] * ys) / n_loc[2]
            ax1.plot(ds * 1000.0, ys * 1000.0, "--", color="#ea580c", lw=1.7, alpha=0.9, label="RANSAC 평면", zorder=3)

    ax1.axvline(0.0, color="#0f172a", lw=1.1, ls=":")
    ax1.text(0.4, 60, "p_entry\n0 mm", fontsize=6.6, color="#0f172a", va="top")
    ax1.axvline(8.0, color="#475569", lw=1.3, ls="--")
    ax1.text(8.4, 60, "d_min\n8.0", fontsize=6.6, color="#475569", va="top")
    ax1.axvline(pad_mm, color="#b91c1c", lw=1.7, ls="--")
    ax1.text(pad_mm + 0.5, 60, f"패드 끝\n{pad_mm:.1f}", fontsize=6.6, color="#b91c1c", va="top")

    ax1.axvline(float(st["cur_d"]), color=finger_col, lw=2.5, zorder=5)
    ax1.scatter([float(st["cur_d"])], [0.0], color=finger_col, s=72, zorder=6)

    if st["w_ref"] is not None:
        hw = 0.5 * float(st["w_ref"])
        w_d = float(st["d_max_safe"]) if st["d_max_safe"] is not None else float(st["cur_d"])
        ax1.plot([w_d, w_d], [-hw, hw], color="#0284c7", lw=3.2, alpha=0.9, zorder=5)
        ax1.text(w_d + 0.6, hw + 2.5, f"w_ref={st['w_ref']:.1f} mm", fontsize=7.0, color="#0369a1", fontweight="bold")
    if st["raw_half_w"] is not None:
        ax1.axvline(float(st["raw_half_w"]), color="#0284c7", lw=1.8, ls=":")
        ax1.text(min(43.5, float(st["raw_half_w"]) + 0.5), -61, f"0.5×w_ref={st['raw_half_w']:.1f}", fontsize=6.9, color="#0369a1", fontweight="bold", va="bottom")
    if st["raw_half_w"] is not None and st["d_star"] is not None and abs(st["raw_half_w"] - st["d_star"]) > 0.6:
        ax1.annotate("", xy=(st["d_star"], -28.0), xytext=(st["raw_half_w"], -28.0),
                     arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=2.5))
        ax1.text(0.5 * (st["d_star"] + st["raw_half_w"]), -36.5, "clip()", fontsize=8.0, color="#7c3aed", ha="center", fontweight="bold")

    ax1.set_xlim(-18, 50)
    ax1.set_ylim(-65, 65)
    ax1.set_xlabel("진입점 p_entry 기준 삽입 깊이 (mm)  —  그리퍼 왼쪽 → 오른쪽 이동", fontsize=8.4)
    ax1.set_ylabel("닫힘축 y_close (mm)", fontsize=8.4)
    ax1.set_title("2D 단면도 & 패드/공동 경계", fontsize=10.2, fontweight="bold")
    h, l = ax1.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax1.legend(uniq.values(), uniq.keys(), loc="upper left", fontsize=6.6, framealpha=0.92)
    ax1.grid(alpha=0.20)

    # ---- 우측 하단: 1D 탐색 구간 바 + 한글 설명 ----
    ax2.axvspan(pad_mm, 50.0, color="#fee2e2", alpha=0.55)
    ax2.axvline(8.0, color="#475569", lw=1.3, ls="--")
    ax2.axvline(pad_mm, color="#b91c1c", lw=1.7, ls="--")
    if st["lo"] is not None and st["hi"] is not None:
        span_col = "#86efac" if st["d_max_safe"] is not None else "#fde047"
        ax2.barh(0.20, max(0.3, st["hi"] - st["lo"]), left=st["lo"], height=0.34, color=span_col, edgecolor="#0f172a", lw=0.9)
    ax2.scatter([float(st["cur_d"])], [0.20], s=95, marker="D", color=finger_col, edgecolor="white", lw=1.1, zorder=5)
    if st["raw_half_w"] is not None:
        ax2.scatter([float(st["raw_half_w"])], [0.20], s=85, marker="o", color="white", edgecolor="#0284c7", lw=2.0, zorder=6)
    ax2.set_xlim(-2, 48)
    ax2.set_ylim(-0.78, 0.66)
    ax2.set_yticks([])
    ax2.text(23.0, -0.35, st["desc"], ha="center", va="center", fontsize=8.4, color="#0f172a",
             bbox=dict(boxstyle="round,pad=0.34", fc="#f8fafc", ec=finger_col, lw=1.5))

    fig.suptitle(f"[{obj_label_ko}]  ({step_idx}/{n_steps})  {st['stage']}", fontsize=11.6, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.90, bottom=0.08)
    return _fig_to_pil(fig)


def main() -> int:
    _setup_korean_font()
    out_dir = Path("runs/gpg_v3_algo_explained")
    out_dir.mkdir(parents=True, exist_ok=True)
    sf = UrdfMeshSelfFilter.from_rg2_urdf()
    pad_depth_m = measure_rg2_flat_pad_depth_m(sf)
    cfg = Gpg6DConfig()

    print(f"한글 해부도 PNG + 3D 동기화 GIF 생성 시작 (RG2 패드={pad_depth_m*1000:.2f} mm)...")
    _render_rg2_pad_anatomy(sf, pad_depth_m, out_dir / "01_rg2_pad_anatomy.png")
    _render_clip_cases_diagram(pad_depth_m, out_dir / "06_clip_cases_comparison.png")

    d_pine = np.load("runs/pineapple_3d_gif/snapshot.npz", allow_pickle=True)
    pg_p, cg_p, ok_p = _backproject_full(d_pine["rgb"], d_pine["depth_m"], tuple(float(x) for x in d_pine["intr"]), d_pine["T_base_cam"])
    pa_p = pg_p[ok_p]
    m_ban = _points_in_spec(pa_p, FRUIT_SCENE_SPECS["banana"], pad_m=0.003)
    m2d = np.zeros(d_pine["depth_m"].shape[:2], dtype=np.uint8)
    m2d[ok_p] = m_ban.astype(np.uint8)
    z_med = float(np.median(d_pine["depth_m"][m2d > 0][np.isfinite(d_pine["depth_m"][m2d > 0]) & (d_pine["depth_m"][m2d > 0] >= 0.14)]))
    r_px = int(np.clip(round(0.004 * float(d_pine["intr"][0]) / max(0.15, z_med)), 2, 12))
    excl = cv2.dilate(m2d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))) > 0
    ban_obj, ban_sc, ban_csc, ban_cam = pa_p[m_ban], pg_p[ok_p & (~excl)], cg_p[ok_p & (~excl)], d_pine["T_base_cam"][:3, 3]

    d_tbl = np.load("runs/table_objects_snapshot/snapshot.npz", allow_pickle=True)
    pg_t, cg_t, ok_t = _backproject_full(d_tbl["rgb"], d_tbl["depth_m"], tuple(float(x) for x in d_tbl["intr"]), d_tbl["T_base_cam"])
    pa_t = pg_t[ok_t]
    m_ph = _points_in_spec(pa_t, FRUIT_SCENE_SPECS["smartphone"], pad_m=0.003)
    m2d_t = np.zeros(d_tbl["depth_m"].shape[:2], dtype=np.uint8)
    m2d_t[ok_t] = m_ph.astype(np.uint8)
    z_med_t = float(np.median(d_tbl["depth_m"][m2d_t > 0][np.isfinite(d_tbl["depth_m"][m2d_t > 0]) & (d_tbl["depth_m"][m2d_t > 0] >= 0.14)]))
    r_px_t = int(np.clip(round(0.004 * float(d_tbl["intr"][0]) / max(0.15, z_med_t)), 2, 12))
    excl_t = cv2.dilate(m2d_t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px_t + 1, 2 * r_px_t + 1))) > 0
    ph_obj, ph_sc, ph_csc, ph_cam = pa_t[m_ph], pg_t[ok_t & (~excl_t)], cg_t[ok_t & (~excl_t)], d_tbl["T_base_cam"][:3, 3]

    thin_obj, thin_sc, thin_csc, thin_cam = _sample_can_scene(0.012)
    thick_obj, thick_sc, thick_csc, thick_cam = _sample_can_scene(0.038)

    anim_specs = [
        ("얇은 캔 Ø24mm", "02_anim_thin_can_24mm.gif", thin_obj, thin_sc, thin_csc, thin_cam, -125.0, 22.0),
        ("바나나 (Gazebo 실측)", "03_anim_banana_binary_search.gif", ban_obj, ban_sc, ban_csc, ban_cam, -55.0, 20.0),
        ("굵은 캔 Ø76mm", "04_anim_thick_can_76mm.gif", thick_obj, thick_sc, thick_csc, thick_cam, -125.0, 22.0),
        ("스마트폰 (Gazebo 실측)", "05_anim_smartphone_refused.gif", ph_obj, ph_sc, ph_csc, ph_cam, -60.0, 24.0),
    ]

    for label_ko, gif_name, pts_obj_raw, pts_sc_raw, cols_sc_raw, cam_pos, azim, elev in anim_specs:
        sel = select_grasps_gpg_6dof(pts_obj_raw, pts_sc_raw, camera_pos=cam_pos, self_filter=sf, config=cfg)
        pts_eval = _voxel_downsample(pts_obj_raw, cfg.voxel_size_m)
        if pts_eval.shape[0] > cfg.max_target_eval_pts:
            pts_eval = pts_eval[:: max(1, pts_eval.shape[0] // cfg.max_target_eval_pts)]
        obj_c = np.median(pts_eval, axis=0)
        sc_near = pts_sc_raw[np.linalg.norm(pts_sc_raw - obj_c[None, :], axis=1) <= cfg.max_scene_radius_m]
        sc_ds = _voxel_downsample(sc_near, cfg.scene_voxel_m)
        planes = extract_scene_planes(
            sc_ds, obj_c, max_planes=cfg.plane_max_count, inlier_dist_m=cfg.plane_inlier_dist_m,
            min_inliers=cfg.plane_min_inliers, min_ratio=cfg.plane_min_ratio, iters=cfg.plane_ransac_iters,
        )

        if sel.best is not None:
            p_s = np.array(sel.best.seed_m, dtype=np.float64)
            z_appr = _normalize(np.array(sel.best.approach_axis, dtype=np.float64))
            y_close = _normalize(np.array(sel.best.closing_axis, dtype=np.float64))
            assert z_appr is not None and y_close is not None
            x_orth = _normalize(np.cross(y_close, z_appr))
            assert x_orth is not None
            rel = pts_eval - p_s[None, :]
            d_appr = rel @ z_appr
            r_perp = np.linalg.norm(rel - d_appr[:, None] * z_appr[None, :], axis=1)
            d_ray = d_appr[r_perp <= float(cfg.ray_radius_m)]
            d_entry = float(np.percentile(d_ray, 5.0)) if d_ray.size >= 4 else 0.0
            p_entry = p_s + d_entry * z_appr
            p_grasp_ref = np.array(sel.best.grasp_center_m, dtype=np.float64)
        else:
            z_appr = _normalize(obj_c - cam_pos)
            assert z_appr is not None
            _, t1s, _ = estimate_normals_and_darboux(pts_eval, knn=cfg.normal_knn, camera_pos=cam_pos)
            best_w = 1e9
            best_axes = _build_local_axes(z_appr, t1s[0], 0.0)
            for r_deg in cfg.roll_angles_deg:
                xo, yc = _build_local_axes(z_appr, t1s[0], r_deg)
                ys = (pts_eval - obj_c[None, :]) @ yc
                w = float(np.percentile(ys, 97) - np.percentile(ys, 3))
                if w < best_w:
                    best_w = w
                    best_axes = (xo, yc)
            x_orth, y_close = best_axes
            rel = pts_eval - obj_c[None, :]
            d_appr = rel @ z_appr
            r_perp = np.linalg.norm(rel - d_appr[:, None] * z_appr[None, :], axis=1)
            d_ray = d_appr[r_perp <= float(cfg.ray_radius_m)]
            d_entry = float(np.percentile(d_ray, 5.0)) if d_ray.size >= 4 else float(np.min(d_appr))
            p_entry = obj_c + d_entry * z_appr
            p_grasp_ref = p_entry + 0.010 * z_appr

        trace = _trace_find_valid_depth_window(pts_eval, p_entry, z_appr, x_orth, y_close, sc_ds, planes, sf, cfg, pad_depth_m)
        frames = [
            _render_synced_frame(
                label_ko, i + 1, len(trace), st, pts_eval, pts_sc_raw, cols_sc_raw, planes,
                p_entry, p_grasp_ref, x_orth, y_close, z_appr, pad_depth_m, sf, azim, elev,
            )
            for i, st in enumerate(trace)
        ]
        durations = [1400] * (len(frames) - 1) + [2800]
        gif_path = out_dir / gif_name
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)
        frames[-1].save(out_dir / gif_name.replace(".gif", "_final.png"))
        print(f"Saved {gif_path} ({len(frames)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
