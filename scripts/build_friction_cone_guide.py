#!/usr/bin/env python3
"""마찰 원뿔 및 접촉 판정 결함 설명 가이드 생성기 (`guide.html`).

작성 원칙:
  - 객관적 기술 명칭 사용 (내부 대화 약칭·타임스탬프·임의 별칭 미사용)
  - 이미지 내부에는 간략한 제목·축·범례만 배치하고, 상세 해석·수치는 HTML 본문에 서술
"""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "cobot2_perception"))
sys.path.insert(0, str(ROOT / "scripts"))

from cobot2_perception.grasp_6dof_gpg import Gpg6DConfig
from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter
from build_friction_cone_report import _draw_grasp_2d, _eval_pool_once, _filter_variant
from build_occlusion_html_report import _load_live_click, _load_table_snapshot

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(FONT_PATH).exists():
    fm.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = ROOT / "runs" / "friction_cone_ablation"


def _draw_jaw_pad(ax, x: float, y: float, side: str, h: float = 2.0, w: float = 0.45):
    x0 = x - w if side == "left" else x
    ax.add_patch(patches.FancyBboxPatch((x0, y - h / 2), w, h, boxstyle="round,pad=0.05",
                                        facecolor="#334155", edgecolor="#0f172a", lw=1.5, zorder=5))


def _draw_cone_wedge(ax, x: float, y: float, push_dir: float, deg: float, length: float, color: str, alpha: float = 0.20):
    th = np.linspace(-math.radians(deg), math.radians(deg), 40)
    xs = [x] + [x + push_dir * length * math.cos(t) for t in th] + [x]
    ys = [y] + [y + length * math.sin(t) for t in th] + [y]
    ax.fill(xs, ys, color=color, alpha=alpha, zorder=2)
    ax.plot([x, x + push_dir * length * math.cos(math.radians(deg))],
            [y, y + length * math.sin(math.radians(deg))], color=color, lw=1.4, ls="--", zorder=3)
    ax.plot([x, x + push_dir * length * math.cos(math.radians(deg))],
            [y, y - length * math.sin(math.radians(deg))], color=color, lw=1.4, ls="--", zorder=3)


def make_concept_basics(out_png: Path) -> None:
    """간략한 마찰 원뿔 3-케이스 도식 (세부 설명은 본문 서술)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), dpi=130)
    cases = [
        ("평행면 (0°)", 0.0, "#0f766e"),
        ("완만 경사 (25°)", 25.0, "#0f766e"),
        ("구 상단 (55°)", 55.0, "#dc2626"),
    ]
    for ax, (title, deg, col) in zip(axes, cases):
        if deg == 0.0:
            ax.add_patch(patches.Rectangle((-1.6, -1.25), 3.2, 2.5, facecolor="#e2e8f0", edgecolor="#64748b", lw=1.7, zorder=1))
        elif deg == 25.0:
            ax.add_patch(patches.Polygon([(-1.7, -1.2), (1.7, -1.2), (1.15, 1.25), (-1.15, 1.25)],
                                         facecolor="#e2e8f0", edgecolor="#64748b", lw=1.7, zorder=1))
        else:
            ax.add_patch(patches.Circle((0, -1.45), 2.15, facecolor="#fee2e2", edgecolor="#dc2626", lw=1.7, zorder=1))
            ax.scatter([0], [-1.45], c="#991b1b", s=24, zorder=4)

        x_c = 1.6 if deg == 0.0 else (1.42 if deg == 25.0 else 1.55)
        _draw_jaw_pad(ax, -x_c, 0.0, "left", h=1.55, w=0.36)
        _draw_jaw_pad(ax, +x_c, 0.0, "right", h=1.55, w=0.36)
        _draw_cone_wedge(ax, -x_c, 0.0, +1.0, 36.9, 1.32, "#0d9488", alpha=0.18)
        _draw_cone_wedge(ax, +x_c, 0.0, -1.0, 36.9, 1.32, "#0d9488", alpha=0.18)

        rad = math.radians(deg)
        ax.annotate("", xy=(-x_c + math.cos(rad) * 1.12, -math.sin(rad) * 1.12), xytext=(-x_c, 0.0),
                    arrowprops=dict(arrowstyle="->", lw=2.8, color=col), zorder=6)
        ax.annotate("", xy=(+x_c - math.cos(rad) * 1.12, -math.sin(rad) * 1.12), xytext=(+x_c, 0.0),
                    arrowprops=dict(arrowstyle="->", lw=2.8, color=col), zorder=6)

        if deg == 55.0:
            ax.annotate("", xy=(0, -1.2), xytext=(0, 0.15),
                        arrowprops=dict(arrowstyle="->", lw=2.8, color="#dc2626"), zorder=7)
            ax.annotate("", xy=(-x_c - 0.18, 1.30), xytext=(-x_c - 0.18, 0.85),
                        arrowprops=dict(arrowstyle="->", lw=2.0, color="#7f1d1d"))
            ax.annotate("", xy=(+x_c + 0.18, 1.30), xytext=(+x_c + 0.18, 0.85),
                        arrowprops=dict(arrowstyle="->", lw=2.0, color="#7f1d1d"))

        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
        ax.set_xlim(-2.8, 2.8); ax.set_ylim(-2.15, 1.75); ax.set_aspect("equal"); ax.set_axis_off()

    fig.suptitle("마찰 원뿔 (±36.9°, μ=0.75) 기준 비교", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def make_concept_bugs_minimal(out_png: Path, ap_pick: Optional[Dict]) -> None:
    """간략한 도식: (좌) 부호 무시 내적, (우) 사과 곡면 접촉 법선 분포."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=130)

    # 좌: abs() 부호 소멸 도식 (텍스트 최소화)
    ax = axes[0]
    _draw_jaw_pad(ax, -1.9, 0.0, "left", h=1.6, w=0.35)
    _draw_jaw_pad(ax, +1.9, 0.0, "right", h=1.6, w=0.35)
    ax.annotate("", xy=(-3.05, 0.0), xytext=(-1.9, 0.0),
                arrowprops=dict(arrowstyle="->", lw=2.6, color="#0f766e"), zorder=6)
    ax.annotate("", xy=(+3.10, 0.0), xytext=(+1.9, 0.0),
                arrowprops=dict(arrowstyle="->", lw=2.4, color="#0f766e", ls="--"), zorder=6)
    ax.annotate("", xy=(+0.65, 0.45), xytext=(+1.9, 0.0),
                arrowprops=dict(arrowstyle="->", lw=3.0, color="#dc2626"), zorder=6)
    ax.text(-2.75, 0.30, "n·y = -0.88", ha="center", va="bottom", fontsize=9.0, color="#0f766e", fontweight="bold")
    ax.text(+2.75, 0.30, "n·y = +0.84", ha="center", va="bottom", fontsize=9.0, color="#0f766e", fontweight="bold")
    ax.text(+0.85, 0.72, "n·y = -0.84", ha="center", va="bottom", fontsize=9.0, color="#b91c1c", fontweight="bold")
    ax.set_title("외향 법선 부호 예시 (바나나 스냅샷)", fontsize=11.0, fontweight="bold", pad=10)
    ax.set_xlim(-3.55, 3.55); ax.set_ylim(-1.25, 1.45); ax.set_aspect("equal"); ax.set_axis_off()

    # 우: 사과 곡면 접촉점 법선 (내부 방향 -n, 48° 원뿔)
    ax = axes[1]
    if ap_pick is not None:
        pj = ap_pick["p_jaw_tcp"] * 1000.0
        nj = ap_pick["n_jaw_tcp"]
        ml = ap_pick["m_l_jaw"]
        hw = 0.5 * ap_pick["width_m"] * 1000.0
        ps, ns = pj[ml], nj[ml]
        angs = np.degrees(np.arccos(np.clip(-ns[:, 1], -1.0, 1.0)))
        order = np.argsort(ps[:, 2])
        ps_o, ns_o, angs_o = ps[order], ns[order], angs[order]
        step = max(1, len(ps_o) // 16)
        best3 = set(np.argsort(angs_o)[:3].tolist())
        sel = sorted(set(np.arange(0, len(ps_o), step).tolist()) | best3)
        ax.scatter(pj[:, 1], pj[:, 2], c="#e2e8f0", s=16, alpha=0.7)
        for i in sel:
            p_i, n_i, a_i = ps_o[i], ns_o[i], angs_o[i]
            is_top3 = i in best3
            col = "#0f766e" if is_top3 else ("#d97706" if a_i <= 48.0 else "#dc2626")
            ax.scatter([p_i[1]], [p_i[2]], c=col, s=40 if is_top3 else 20, zorder=5 if is_top3 else 4)
            ax.quiver(p_i[1], p_i[2], -n_i[1] * 8.0, -n_i[2] * 8.0,
                      angles="xy", scale_units="xy", scale=1.0, color=col, width=0.010 if is_top3 else 0.006)
        _draw_jaw_pad(ax, -hw, 0.0, "left", h=28.0, w=3.0)
        _draw_cone_wedge(ax, -hw, 0.0, +1.0, 48.0, 14.0, "#0d9488", alpha=0.14)
        ax.invert_yaxis()
        ax.set_xlim(-hw - 8, -hw + 26)
        ax.set_ylim(20, -22)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.2)
    ax.set_xlabel("TCP y_close (mm)")
    ax.set_ylabel("TCP z_appr (mm)")
    ax.set_title("사과 접촉 구간 내부 법선 및 48.0° 원뿔", fontsize=11.0, fontweight="bold", pad=10)

    fig.suptitle("접촉 법선 판정 결함 도식", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def make_rgb_single(out_png: Path, rgb_bgr, mask, depth_vis, item: Optional[Dict], label: str) -> None:
    _, intr, T_bc = depth_vis
    T_cb = np.linalg.inv(T_bc)
    vis = rgb_bgr.copy()
    if mask is not None and mask.any():
        tint = np.zeros_like(vis)
        tint[:, :, 1] = mask.astype(np.uint8) * 100
        vis = cv2.addWeighted(vis, 0.85, tint, 0.22, 0)
    _draw_grasp_2d(vis, item, intr, T_cb, (0, 115, 255), label)
    cv2.imwrite(str(out_png), vis)


def make_3d_rot_gif_single(
    out_gif: Path,
    pts: np.ndarray,
    cam: np.ndarray,
    item: Optional[Dict],
    title: str,
    *,
    jaw_color: str = "#ea580c",
    rep_normals: bool = False,
) -> None:
    pts_s = pts[:: max(1, pts.shape[0] // 550)] if pts.shape[0] > 550 else pts
    center = np.median(pts_s, axis=0)
    cdir = cam - center
    az0 = math.degrees(math.atan2(cdir[1], cdir[0]))

    fig = plt.figure(figsize=(5.5, 4.8), dpi=92)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts_s[:, 0], pts_s[:, 1], pts_s[:, 2], c=pts_s[:, 2], cmap="viridis", s=7, alpha=0.58)

    cn = float(np.linalg.norm(cdir))
    if cn > 1e-6:
        cd = cdir / cn
        cm = center + 0.105 * cd
        ax.plot([cm[0], center[0]], [cm[1], center[1]], [cm[2], center[2]], color="#dc2626", lw=2.0, ls="--", label="카메라 시선")
        ax.scatter([cm[0]], [cm[1]], [cm[2]], color="#dc2626", s=68, marker="^", label="카메라 방향")

    if item is not None:
        pg, za, yc, hw = item["p_grasp"], item["z_appr"], item["y_close"], 0.5 * item["width_m"]
        pre = pg - 0.085 * za
        pl, pr = pg - hw * yc, pg + hw * yc
        plb, prb = pl - 0.030 * za, pr - 0.030 * za
        ax.quiver(pre[0], pre[1], pre[2], pg[0] - pre[0], pg[1] - pre[1], pg[2] - pre[2],
                  color=jaw_color, lw=2.6, arrow_length_ratio=0.22, label="그리퍼 접근(+z_appr)")
        ax.plot([pl[0], plb[0], prb[0], pr[0]], [pl[1], plb[1], prb[1], pr[1]], [pl[2], plb[2], prb[2], pr[2]],
                color="#0f172a", lw=2.8, label=f"조 (W={hw*2000:.1f} mm)")

        if rep_normals:
            pw, nw = item["p_jaw_world"], item["n_jaw_world"]
            for ms, sign_out, s_lbl in [(item["m_l_jaw"], -1.0, "좌측 -n"), (item["m_r_jaw"], +1.0, "우측 -n")]:
                if not ms.any():
                    continue
                p_med = np.median(pw[ms], axis=0)
                n_med = np.median(nw[ms], axis=0)
                n_norm = float(np.linalg.norm(n_med))
                if n_norm > 1e-6:
                    n_in = -n_med / n_norm
                    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.median(nw[ms] @ yc) * sign_out)))))
                    col = "#0f766e" if ang <= 36.9 else "#dc2626"
                    ax.quiver(p_med[0], p_med[1], p_med[2], n_in[0] * 0.032, n_in[1] * 0.032, n_in[2] * 0.032,
                              color=col, lw=3.0, arrow_length_ratio=0.28, label=f"{s_lbl} ({ang:.1f}°)")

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
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.88)
    ax.set_title(title, fontsize=9.8, fontweight="bold")
    fig.subplots_adjust(left=0.04, right=0.96, top=0.91, bottom=0.06)

    frames: List[Image.Image] = []
    for i in range(18):
        ax.view_init(elev=26.0, azim=az0 + i * 20.0)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=92)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    plt.close(fig)
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=500, loop=0, optimize=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_concept_basics(OUT_DIR / "guide_01_friction_cone_basics.png")

    sf = UrdfMeshSelfFilter.from_rg2_urdf()
    cfg = Gpg6DConfig(enable_free_space_gate=True)

    # 사과 접촉 법선 결함 추출 (top3 <= 48° 이면서 중앙값 > 48°)
    t_ap, s_ap, c_ap, dv_ap, _, _ = _load_live_click("20270101_201416_566_apple")
    pool_ap, _, _ = _eval_pool_once(t_ap, s_ap, c_ap, dv_ap, sf, cfg)
    ap_fb_cands = []
    for x in pool_ap:
        if x["abs_l"].size >= 10 and x["abs_r"].size >= 3:
            al = np.degrees(np.arccos(np.clip(x["sgn_l"], -1.0, 1.0)))
            if np.sort(al)[2] <= 48.0 and np.median(al) > 48.0:
                ap_fb_cands.append((float(np.median(al)), x))
    ap_fb_cands.sort(key=lambda t: t[0], reverse=True)
    ap_pick = ap_fb_cands[0][1] if ap_fb_cands else None
    ap_med = float(np.median(np.degrees(np.arccos(np.clip(ap_pick["sgn_l"], -1.0, 1.0))))) if ap_pick else 0.0
    ap_n = int(ap_pick["sgn_l"].size) if ap_pick else 0
    ap_red = int((np.degrees(np.arccos(np.clip(ap_pick["sgn_l"], -1.0, 1.0))) > 48.0).sum()) if ap_pick else 0
    ap_top3 = float(np.sort(np.degrees(np.arccos(np.clip(ap_pick["sgn_l"], -1.0, 1.0))))[2]) if ap_pick else 0.0
    make_concept_bugs_minimal(OUT_DIR / "guide_02_three_code_bugs.png", ap_pick)

    # 수박 조각 (span_fallback)
    t_wm, s_wm, c_wm, dv_wm, rgb_wm, m_wm = _load_table_snapshot("watermelon_slice")
    pool_wm, pts_wm, _ = _eval_pool_once(t_wm, s_wm, c_wm, dv_wm, sf, cfg)
    wm_base = _filter_variant(pool_wm, signed=False, stat="top3", fric_deg=48.0, allow_span_fallback=True, cfg=cfg)[0]
    make_rgb_single(OUT_DIR / "bug03_watermelon_rgb.png", cv2.cvtColor(rgb_wm, cv2.COLOR_RGB2BGR), m_wm, dv_wm, wm_base, "base")
    make_3d_rot_gif_single(OUT_DIR / "bug03_watermelon_span_3d.gif", pts_wm, c_wm, wm_base, "수박 조각 3D 점군 및 파지 자세", rep_normals=False)

    # 대표 3종: RGB + 3D 회전 GIF
    picks = [
        ("apple_snapshot", "사과 (단일 시점 스냅샷)", "실제 구 직경 72.0 mm", lambda: _load_live_click("20270101_201416_566_apple")),
        ("pineapple_snapshot", "파인애플 (단일 시점 스냅샷)", "원통 몸통 직경 약 62 mm", lambda: _load_live_click("20270101_201406_172_pineapple")),
        ("banana_snapshot", "바나나 (단일 시점 스냅샷)", "단면 폭 약 24~30 mm", lambda: _load_live_click("20270101_201322_264_banana")),
    ]
    step3_html = []
    for key, title, note, loader in picks:
        t_c, s_c, c_c, dv_c, rgb_c, m_c = loader()
        pool_c, pts_c, _ = _eval_pool_once(t_c, s_c, c_c, dv_c, sf, cfg)
        base_it = _filter_variant(pool_c, signed=False, stat="top3", fric_deg=48.0, allow_span_fallback=True, cfg=cfg)[0]
        n_369 = _filter_variant(pool_c, signed=True, stat="median", fric_deg=36.9, allow_span_fallback=False, cfg=cfg)[1]
        rgb_f = f"guide_step3_{key}_rgb.png"
        gif_f = f"guide_step3_{key}_3d.gif"
        make_rgb_single(OUT_DIR / rgb_f, rgb_c, m_c, dv_c, base_it, "base")
        make_3d_rot_gif_single(OUT_DIR / gif_f, pts_c, c_c, base_it, f"{title} 3D 점군", rep_normals=True)
        step3_html.append(
            f"""<div class='case-block'>
              <h3>{title} <small>({note} · 부호 포함·중앙값·마찰각 36.9° 통과 {n_369}건)</small></h3>
              <div class='grid2'>
                <figure><img src='{rgb_f}' alt='{title} 카메라 영상'><figcaption>카메라 RGB 영상 (주황 화살표: 기존 판정 최상위 후보)</figcaption></figure>
                <figure><img src='{gif_f}' alt='{title} 3D 회전'><figcaption>3D 점군 회전 (초록/빨강 화살표: 패드별 대표 내부 법선 -n)</figcaption></figure>
              </div>
            </div>"""
        )

    guide_html = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<title>6-DoF 마찰 원뿔 및 접촉 판정 결함 분석 가이드</title>
<style>
  body {{ margin:0; font-family:"Noto Sans CJK KR","Pretendard",system-ui,sans-serif; background:#f8fafc; color:#0f172a; line-height:1.65; }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:26px 20px 60px; }}
  header {{ background:#0f172a; color:#f8fafc; padding:22px 26px; border-radius:14px; margin-bottom:20px; }}
  header h1 {{ margin:0 0 6px; font-size:21px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:13.5px; }}
  header a {{ color:#7dd3fc; text-decoration:none; font-weight:700; }}
  section.card {{ background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:22px; margin-bottom:22px; }}
  section.card h2 {{ margin:0 0 10px; font-size:18px; }}
  section.card p, section.card li {{ color:#334155; font-size:14px; }}
  section.card ul {{ margin:8px 0 14px; padding-left:20px; }}
  code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:13px; }}
  img {{ width:100%; height:auto; display:block; border-radius:8px; border:1px solid #e2e8f0; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-top:12px; }}
  @media (max-width:900px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  figure {{ margin:0; background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:8px; }}
  figcaption {{ margin-top:6px; font-size:12.5px; color:#475569; text-align:center; }}
  .case-block {{ border-top:1px solid #e2e8f0; padding-top:16px; margin-top:18px; }}
  .case-block h3 {{ margin:0 0 8px; font-size:16px; }}
  .case-block h3 small {{ color:#475569; font-weight:500; }}
  .metric-box {{ background:#f8fafc; border:1px solid #e2e8f0; border-left:4px solid #334155; border-radius:6px; padding:10px 14px; margin-top:12px; font-size:13.5px; }}
</style></head><body><div class="wrap">
<header>
  <h1>6-DoF 마찰 원뿔 및 접촉 판정 결함 분석 가이드</h1>
  <p><code>grasp_6dof_gpg.py</code> 접촉 판정 구조와 Gazebo 단일 시점 스냅샷 기반 결함 정리 · <a href="report.html">→ 전체 8개 사례 비교 리포트(report.html)</a></p>
</header>

<section class="card">
  <h2>1. 마찰 원뿔과 법선 비교 기준</h2>
  <ul>
    <li><b>표면 법선 <code>n</code></b>은 물체 <b>외부</b>(카메라·공기 쪽)를 향하도록 정렬합니다.</li>
    <li><b>마찰 원뿔(접촉력)</b>은 그리퍼 패드가 물체를 누르는 <b>내부</b>(물체 안쪽)를 향합니다.</li>
    <li>좌측 패드의 가압 방향은 <code>+y_close</code>, 우측 패드의 가압 방향은 <code>-y_close</code>입니다. 따라서 물체 내부 법선 <code>-n</code>과 가압 방향 사이의 각도가 마찰각 <code>φ</code> 이하인지 판정합니다(<code>좌: n·(-y_close) ≥ cos φ</code>, <code>우: n·(+y_close) ≥ cos φ</code>).</li>
    <li>예시 도식의 청록색 쐐기는 보수적 패드 마찰 계수(<code>μ=0.75</code>, <code>φ=atan(0.75)≈36.9°</code>) 기준입니다.</li>
  </ul>
  <img src="guide_01_friction_cone_basics.png" alt="마찰 원뿔 3가지 비교">
  <div class="metric-box">
    <b>도식 해석:</b> 평행면(<code>0°</code>)과 완만한 경사(<code>25°</code>)는 내부 방향 화살표가 마찰 원뿔 안에 들어와 안정 파지됩니다. 반면 구의 상단(<code>55°</code>, 공 중심이 패드보다 아래)을 조이면 수직항력 외 접선 성분이 마찰 한계를 넘어 <b>공은 아래로 빠져나가고 패드는 위로 미끄러집니다</b>.
  </div>
</section>

<section class="card">
  <h2>2. 기존 판정 로직의 결함 (부호 제거 및 상위 3점 기준)</h2>
  <ul>
    <li><b>부호 제거(<code>abs</code>) 결함</b>: 기존 코드는 <code>abs(n · y_close)</code>를 계산합니다. 우측 패드에서 정상 외향 법선은 <code>n · y_close &gt; 0</code>(예: <code>+0.84</code>)이어야 하지만, 반대 방향을 향하는 표면(예: <code>-0.84</code>)도 <code>abs(-0.84)=+0.84</code>로 변환되어 <code>33.2°</code>로 통과합니다.</li>
    <li><b>상위 3점(<code>dots[k_req-1]</code>, <code>k_req=3</code>) 기준 결함</b>: 접촉 구간 안의 모든 법선 중 정렬도가 가장 높은 3점만 마찰 원뿔 안에 있으면 합격시킵니다. 곡면에서는 대다수 접촉점이 마찰각 밖에 있어도 통과합니다.</li>
  </ul>
  <img src="guide_02_three_code_bugs.png" alt="부호 제거 및 상위 3점 기준 결함 도식">
  <div class="metric-box">
    <b>실측 수치(우측 그래프, 사과 스냅샷):</b> 좌측 접촉 구간 전체 <b>{ap_n}점</b> 중 <b>{ap_red}점</b>이 마찰각 <code>48.0°</code> 밖(빨강)이며 중앙값은 <b>{ap_med:.1f}°</b>입니다. 그럼에도 정렬도가 가장 높은 상위 3점이 <b>{ap_top3:.1f}° 이하</b>(초록)여서 기존 판정에서 통과했습니다.
  </div>
</section>

<section class="card">
  <h2>3. <code>span_fallback</code> 및 얕은 파지 깊이 사례 (수박 조각)</h2>
  <ul>
    <li>물체 전체 시야에서는 왼쪽 초록색 옆면이 관측됩니다.</li>
    <li>그러나 해당 파지 후보의 <b>파지 중심 높이(<code>z=124.1 mm</code>)</b>가 수박 조각 상면(<code>130.0 mm</code>)에서 불과 <b><code>5.9 mm</code> 아래</b>(<code>insert_depth=10.1 mm</code>)에 잡혔습니다. (바닥 <code>z=99 mm</code> 충돌 회피로 인해 깊이가 얕게 제한됨)</li>
    <li>그 결과 그리퍼 접촉 구간(<code>in_jaw</code>)이 <code>z_tcp ∈ [-10.6, +4.1] mm</code>, <code>y_tcp ∈ [-24.4, +25.8] mm</code>의 <b>상면 영역(139점)만</b> 포함하게 되었고, 실제 왼쪽 옆면 점(55점, <code>z_tcp=+2.9~+34.2 mm</code>, <code>y_tcp=-38.5~-21.1 mm</code>)은 대부분 슬라이스 밖으로 벗어났습니다.</li>
    <li>접촉 구간 139점 전부의 <code>|n·z_appr|</code>가 <b><code>0.87~0.99</code></b>(측면 판정 기준 <code>&lt; 0.85</code>)여서 양측 측면 법선이 모두 <b>0개</b>가 되었고, 이후 <code>span_fallback</code>이 상면 양 끝 스팬(<code>44.7 mm</code>)만으로 후보를 통과시켰습니다.</li>
  </ul>
  <div class="grid2">
    <figure><img src="bug03_watermelon_rgb.png" alt="수박 조각 카메라 영상"><figcaption>카메라 RGB 영상 (주황: span_fallback으로 통과한 후보)</figcaption></figure>
    <figure><img src="bug03_watermelon_span_3d.gif" alt="수박 조각 3D 점군"><figcaption>3D 점군 회전 (상면 위주로 얕게 잡힌 접촉 위치)</figcaption></figure>
  </div>
</section>

<section class="card">
  <h2>4. 주요 단일 시점 스냅샷 (카메라 영상 및 3D 대표 법선)</h2>
  <p>각 사례에서 좌측은 카메라 RGB 영상이며, 우측 3D 회전 GIF의 <code>초록/빨강</code> 화살표는 각 패드 접촉 구간의 <b>대표 내부 법선(<code>-n</code>) 1개</b>입니다. (<code>36.9°</code> 이내 초록, 초과 빨강)</p>
  {''.join(step3_html)}
</section>
</div></body></html>"""
    (OUT_DIR / "guide.html").write_text(guide_html, encoding="utf-8")
    print(f"Saved {OUT_DIR / 'guide.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
