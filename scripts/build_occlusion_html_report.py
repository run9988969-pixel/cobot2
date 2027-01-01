#!/usr/bin/env python3
"""단일 시점 가림 경계(실루엣 림) 분석용 HTML 리포트 생성기.

케이스별로:
  1) 실제 RGB 카메라 오버레이 PNG (`single=True` 주황 vs `single=False` 청록 접근 화살표/조)
  2) 천천히 회전하는 3D GIF (점군 껍데기 + 카메라 위치/시선 + 양쪽 파지 축/조 비교)
  3) 기존 2D TCP 단면 PNG (`01..08_*.png`)
를 개별 파일로 보존한 뒤 `runs/occlusion_boundary_viz/report.html`로 묶어 생성한다.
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
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "cobot2_perception"))
sys.path.insert(0, str(ROOT / "scripts"))

from cobot2_perception.grasp_6dof_gpg import (
    Gpg6DCandidate,
    Gpg6DConfig,
    _voxel_downsample,
    select_grasps_gpg_6dof,
)
from cobot2_perception.urdf_self_filter import UrdfMeshSelfFilter
from eval_gt_vs_cc_ablation import FRUIT_SCENE_SPECS, _backproject_full, _points_in_spec

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(FONT_PATH).exists():
    fm.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = ROOT / "runs" / "occlusion_boundary_viz"


def _load_live_click(name: str):
    d = ROOT / "runs" / "live_clicks" / name
    m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    rgb = cv2.imread(str(d / "rgb.png"))  # BGR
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
    return target, scene, cam, (dm, intr, T_bc), rgb, mask


def _load_table_snapshot(obj: str):
    d = np.load(ROOT / "runs" / "table_objects_snapshot" / "snapshot.npz", allow_pickle=True)
    rgb_r, dm = d["rgb"], d["depth_m"]
    rgb_bgr = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2BGR)
    intr = tuple(float(x) for x in d["intr"])
    T_bc = np.asarray(d["T_base_cam"], dtype=np.float64)
    cam = T_bc[:3, 3]
    pg, _, ok = _backproject_full(rgb_r, dm, intr, T_bc)
    pa = pg[ok]
    m_obj = _points_in_spec(pa, FRUIT_SCENE_SPECS[obj], pad_m=0.003)
    target = pa[m_obj]
    m_2d = np.zeros(dm.shape[:2], dtype=np.uint8)
    m_2d[ok] = m_obj.astype(np.uint8)
    mask = m_2d > 0
    d_m = dm[mask]
    z_med = float(np.median(d_m[np.isfinite(d_m) & (d_m >= 0.14)]))
    r_px = int(np.clip(round(0.004 * intr[0] / max(0.15, z_med)), 2, 12))
    excl = cv2.dilate(m_2d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))) > 0
    scene = pg[ok & (~excl)]
    return target, scene, cam, (dm, intr, T_bc), rgb_bgr, mask


def _make_synthetic_cuboid_front():
    rng = np.random.default_rng(7)
    sx, sy, sz = 0.080, 0.044, 0.060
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
    xs = np.arange(-0.18, 0.181, 0.012)
    ys = np.arange(-0.18, 0.181, 0.012)
    uu, vv = np.meshgrid(xs, ys)
    plane = np.column_stack([uu.ravel(), vv.ravel(), np.full(uu.size, -0.5 * sz)])
    cam = np.array([0.0, -0.32, 0.16], dtype=np.float64)
    return np.vstack([p_front, p_top]), plane, cam, None, None, None


def _draw_grasp_2d(
    vis: np.ndarray,
    cand: Optional[Gpg6DCandidate],
    intr: Tuple[float, float, float, float],
    T_cb: np.ndarray,
    color_bgr: Tuple[int, int, int],
    label: str,
) -> None:
    if cand is None:
        return
    fx, fy, cx, cy = intr

    def proj(p):
        pc = T_cb[:3, :3] @ np.asarray(p, dtype=np.float64) + T_cb[:3, 3]
        if pc[2] <= 0.02:
            return None
        return (int(round(pc[0] * fx / pc[2] + cx)), int(round(pc[1] * fy / pc[2] + cy)))

    pg = np.asarray(cand.grasp_center_m, dtype=np.float64)
    za = np.asarray(cand.approach_axis, dtype=np.float64)
    yc = np.asarray(cand.closing_axis, dtype=np.float64)
    hw = 0.5 * float(cand.width_m)

    uv_pre = proj(pg - 0.105 * za)
    uv_g = proj(pg)
    uv_l = proj(pg - hw * yc)
    uv_r = proj(pg + hw * yc)
    # ㄷ자 그리퍼 팁 2개 (접근 방향으로 22mm 뒤까지)
    uv_lb = proj(pg - hw * yc - 0.026 * za)
    uv_rb = proj(pg + hw * yc - 0.026 * za)

    if uv_pre and uv_g:
        cv2.arrowedLine(vis, uv_pre, uv_g, (255, 255, 255), 5, tipLength=0.20)
        cv2.arrowedLine(vis, uv_pre, uv_g, color_bgr, 3, tipLength=0.20)
        cv2.putText(vis, label, (uv_pre[0] + 4, max(18, uv_pre[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 3)
        cv2.putText(vis, label, (uv_pre[0] + 4, max(18, uv_pre[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color_bgr, 1)
    if uv_l and uv_r:
        cv2.line(vis, uv_l, uv_r, (255, 255, 255), 5)
        cv2.line(vis, uv_l, uv_r, color_bgr, 3)
    if uv_l and uv_lb:
        cv2.line(vis, uv_l, uv_lb, color_bgr, 3)
    if uv_r and uv_rb:
        cv2.line(vis, uv_r, uv_rb, color_bgr, 3)
    if uv_g:
        cv2.circle(vis, uv_g, 5, color_bgr, -1)
        cv2.circle(vis, uv_g, 6, (255, 255, 255), 1)


def _render_rgb_overlay(
    out_png: Path,
    rgb_bgr: Optional[np.ndarray],
    mask: Optional[np.ndarray],
    depth_vis,
    cand_t: Optional[Gpg6DCandidate],
    cand_f: Optional[Gpg6DCandidate],
    target_pts: np.ndarray,
    cam: np.ndarray,
    title: str,
) -> None:
    if rgb_bgr is None or depth_vis is None:
        # 합성 직육면체: 카메라 시점 3D 렌더링 이미지로 대체
        fig = plt.figure(figsize=(6.4, 4.8), dpi=115)
        ax = fig.add_subplot(111, projection="3d")
        c = np.median(target_pts, axis=0)
        _draw_scene_3d(ax, target_pts, c, cam, cand_t, cand_f, show_cam=False)
        # 카메라 방향에서 바라보는 각도 계산
        ray = c - cam
        elev = math.degrees(math.atan2(-ray[2], math.hypot(ray[0], ray[1])))
        azim = math.degrees(math.atan2(ray[1], ray[0])) + 180.0
        ax.view_init(elev=max(10.0, elev), azim=azim)
        ax.set_title(f"{title} (카메라 시점)", fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_png, dpi=115)
        plt.close(fig)
        return

    _, intr, T_bc = depth_vis
    T_cb = np.linalg.inv(T_bc)
    vis = rgb_bgr.copy()
    if mask is not None and mask.any():
        tint = np.zeros_like(vis)
        tint[:, :, 1] = (mask.astype(np.uint8)) * 130
        vis = cv2.addWeighted(vis, 0.84, tint, 0.25, 0)
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (160, 255, 160), 1)

    # 주황(BGR: 0,120,255) = single=True, 청록(BGR: 160,150,0) = single=False
    _draw_grasp_2d(vis, cand_t, intr, T_cb, (0, 115, 255), "single=T")
    _draw_grasp_2d(vis, cand_f, intr, T_cb, (140, 140, 0), "full_both")

    # 하단 작은 범례 바
    cv2.rectangle(vis, (0, vis.shape[0] - 26), (vis.shape[1], vis.shape[0]), (24, 24, 28), -1)
    cv2.putText(vis, "ORANGE: single=True   |   TEAL: single=False (full_both)   |   Arrow: pre-grasp -> grasp",
                (10, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1)
    cv2.imwrite(str(out_png), vis)


def _draw_gripper_3d(ax, cand: Optional[Gpg6DCandidate], color: str, label: str, alpha: float = 0.95) -> None:
    if cand is None:
        return
    pg = np.asarray(cand.grasp_center_m, dtype=np.float64)
    za = np.asarray(cand.approach_axis, dtype=np.float64)
    yc = np.asarray(cand.closing_axis, dtype=np.float64)
    hw = 0.5 * float(cand.width_m)

    pre = pg - 0.085 * za
    p_l = pg - hw * yc
    p_r = pg + hw * yc
    p_lb = p_l - 0.032 * za
    p_rb = p_r - 0.032 * za
    p_mid_b = pg - 0.032 * za

    # 접근 화살표
    ax.quiver(pre[0], pre[1], pre[2], pg[0] - pre[0], pg[1] - pre[1], pg[2] - pre[2],
              color=color, linewidth=2.6, arrow_length_ratio=0.22, alpha=alpha)
    # ㄷ자 조 + 패드
    xs = [p_l[0], p_lb[0], p_rb[0], p_r[0]]
    ys = [p_l[1], p_lb[1], p_rb[1], p_r[1]]
    zs = [p_l[2], p_lb[2], p_rb[2], p_r[2]]
    ax.plot(xs, ys, zs, color=color, linewidth=3.0, alpha=alpha, label=label)
    ax.plot([p_l[0], p_r[0]], [p_l[1], p_r[1]], [p_l[2], p_r[2]], color=color, linewidth=1.2, ls=":", alpha=alpha)
    ax.scatter([pg[0]], [pg[1]], [pg[2]], color=color, s=38, alpha=alpha)
    ax.scatter([p_mid_b[0]], [p_mid_b[1]], [p_mid_b[2]], color=color, s=16, alpha=alpha)


def _draw_scene_3d(
    ax,
    pts: np.ndarray,
    center: np.ndarray,
    cam: np.ndarray,
    cand_t: Optional[Gpg6DCandidate],
    cand_f: Optional[Gpg6DCandidate],
    *,
    show_cam: bool = True,
) -> None:
    # 점군 색상: z 높이 그라데이션으로 입체감 강조
    z = pts[:, 2]
    ax.scatter(pts[:, 0], pts[:, 1], z, c=z, cmap="Greys", s=5, alpha=0.50, depthshade=True)

    # 카메라 방향 벡터 (물체에서 11cm 떨어진 곳까지 짧게 표시해 축 범위가 안 커지게 함)
    if show_cam:
        cdir = cam - center
        cn = float(np.linalg.norm(cdir))
        if cn > 1e-6:
            cdir /= cn
            c_mark = center + 0.105 * cdir
            ax.plot([c_mark[0], center[0]], [c_mark[1], center[1]], [c_mark[2], center[2]],
                    color="#dc2626", lw=2.0, ls="--", alpha=0.85, label="카메라 시선 방향")
            ax.scatter([c_mark[0]], [c_mark[1]], [c_mark[2]], color="#dc2626", s=65, marker="^", label="카메라 방향")

    _draw_gripper_3d(ax, cand_t, "#ea580c", "single=True (주황)")
    _draw_gripper_3d(ax, cand_f, "#0d9488", "single=False full_both (청록)")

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
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.85)


def _render_3d_rot_gif(
    out_gif: Path,
    pts: np.ndarray,
    cam: np.ndarray,
    cand_t: Optional[Gpg6DCandidate],
    cand_f: Optional[Gpg6DCandidate],
    title: str,
    n_frames: int = 18,
    duration_ms: int = 480,
) -> None:
    if pts.shape[0] > 700:
        pts_show = pts[:: max(1, pts.shape[0] // 700)]
    else:
        pts_show = pts
    center = np.median(pts_show, axis=0)
    # 카메라 방위각을 기준으로 360도 회전
    cdir = cam - center
    az0 = math.degrees(math.atan2(cdir[1], cdir[0]))

    fig = plt.figure(figsize=(6.0, 5.2), dpi=92)
    ax = fig.add_subplot(111, projection="3d")
    _draw_scene_3d(ax, pts_show, center, cam, cand_t, cand_f, show_cam=True)
    ax.set_title(f"{title}\n(주황=single=T | 청록=full_both | 빨강▲=카메라 방향)", fontsize=9.2, fontweight="bold")
    fig.subplots_adjust(left=0.04, right=0.96, top=0.89, bottom=0.06)

    frames: List[Image.Image] = []
    for i in range(n_frames):
        az = az0 + i * (360.0 / n_frames)
        ax.view_init(elev=26.0, azim=az)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=92)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    plt.close(fig)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def _fmt_cand(d: Dict[str, Any]) -> str:
    if not d:
        return "-"
    if d.get("refused"):
        return f'<span class="badge bad">REFUSED (0/{d["total"]})</span>'
    mode = d.get("mode", "")
    cls = "ok" if mode == "full_both" else ("warn" if mode == "observed_single_side" else "bad")
    return (
        f'<span class="badge {cls}">{html.escape(mode)}</span><br>'
        f'통과 <b>{d["passed"]}/{d["total"]}</b> · W=<b>{d["width_mm"]} mm</b> · d*={d["insert_depth_mm"]} mm<br>'
        f'cam_ang=<b>{d["cam_ang_deg"]}°</b> · angL/R={d["ang_l_deg"]}° / {d["ang_r_deg"]}°<br>'
        f'm_l/m_r={d["cnt_l"]}/{d["cnt_r"]}점 (|n·v|={d["nv_l_med"]}/{d["nv_r_med"]})'
    )


def _build_html(sections: List[Dict[str, Any]]) -> str:
    toc = "\n".join(
        f'<a href="#{html.escape(s["id"])}">{html.escape(s["short"])}</a>' for s in sections
    )
    rows_html = []
    for s in sections:
        st = s["summary"].get("single=True (현행 기본)", {})
        sf = s["summary"].get("single=False (full_both 강제)", {})
        rows_html.append(
            f"""
            <tr>
              <td><a href="#{html.escape(s['id'])}"><b>{html.escape(s['short'])}</b></a><br><small>{html.escape(s['note'])}</small></td>
              <td>{_fmt_cand(st)}</td>
              <td>{_fmt_cand(sf)}</td>
              <td>{html.escape(s['takeaway'])}</td>
            </tr>"""
        )

    cards_html = []
    for s in sections:
        cards_html.append(
            f"""
            <section class="card" id="{html.escape(s['id'])}">
              <div class="card-head">
                <h2>{html.escape(s['title'])}</h2>
                <span class="meta">{html.escape(s['note'])}</span>
              </div>
              <p class="takeaway">{html.escape(s['takeaway'])}</p>
              <div class="media-grid">
                <figure>
                  <img src="{html.escape(s['rgb_png'])}" alt="{html.escape(s['short'])} 카메라 오버레이">
                  <figcaption>실제 카메라 시점 오버레이 (<b>주황</b>=single=True, <b>청록</b>=full_both)</figcaption>
                </figure>
                <figure>
                  <img src="{html.escape(s['gif_file'])}" alt="{html.escape(s['short'])} 3D 회전">
                  <figcaption>3D 점군 회전 (빨강 ▲ = 카메라 방향, 주황 = single=T, 청록 = full_both)</figcaption>
                </figure>
              </div>
              <figure class="wide">
                <img src="{html.escape(s['slice_png'])}" alt="{html.escape(s['short'])} TCP 단면">
                <figcaption>TCP 단면 (y_close, z_appr) — 좌·우 접촉 밴드(m_l/m_r) 및 실루엣 림 |n·v| 분포</figcaption>
              </figure>
            </section>"""
        )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>단일 시점 가림 경계(실루엣 림) vs full_both 시각화 리포트</title>
<style>
  :root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#475569; --line:#e2e8f0; --orange:#ea580c; --teal:#0d9488; --red:#dc2626; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family:"Noto Sans CJK KR","Pretendard",system-ui,sans-serif; background:var(--bg); color:var(--ink); line-height:1.55; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; padding: 28px 20px 60px; }}
  header {{ background:#0f172a; color:#f8fafc; padding:26px 28px; border-radius:14px; margin-bottom:20px; }}
  header h1 {{ margin:0 0 8px; font-size:22px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:14px; }}
  .legend {{ display:flex; gap:18px; flex-wrap:wrap; margin-top:12px; font-size:13px; }}
  .dot {{ display:inline-block; width:11px; height:11px; border-radius:3px; margin-right:6px; vertical-align:-1px; }}
  nav.toc {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:20px; }}
  nav.toc a {{ background:var(--card); border:1px solid var(--line); color:var(--ink); text-decoration:none; padding:6px 12px; border-radius:999px; font-size:13px; font-weight:600; }}
  nav.toc a:hover {{ border-color:#334155; }}
  .summary-box {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; margin-bottom:24px; overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ border-bottom:1px solid var(--line); padding:10px 8px; text-align:left; vertical-align:top; }}
  th {{ background:#f1f5f9; font-weight:700; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:6px; font-size:11.5px; font-weight:700; margin-bottom:4px; }}
  .badge.ok {{ background:#ccfbf1; color:#0f766e; }}
  .badge.warn {{ background:#ffedd5; color:#c2410c; }}
  .badge.bad {{ background:#fee2e2; color:#b91c1c; }}
  section.card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:20px; margin-bottom:24px; }}
  .card-head {{ display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:8px; border-bottom:1px solid var(--line); padding-bottom:10px; }}
  .card-head h2 {{ margin:0; font-size:18px; }}
  .meta {{ color:var(--muted); font-size:13px; font-weight:600; }}
  .takeaway {{ margin:12px 0 16px; padding:10px 14px; background:#f8fafc; border-left:4px solid #334155; border-radius:6px; font-size:14px; }}
  .media-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:16px; }}
  @media (max-width: 920px) {{ .media-grid {{ grid-template-columns:1fr; }} }}
  figure {{ margin:0; background:#f8fafc; border:1px solid var(--line); border-radius:10px; padding:8px; }}
  figure img {{ width:100%; height:auto; display:block; border-radius:6px; }}
  figure.wide {{ margin-top:8px; }}
  figcaption {{ margin-top:6px; color:var(--muted); font-size:12.5px; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>단일 시점 가림 경계(실루엣 림) vs 양측 관측(full_both) 비교 리포트</h1>
    <p>카메라 실제 시점 오버레이, 3D 점군 회전 GIF, TCP 단면 PNG를 한 화면에서 대조합니다. (<code>gpg_6dof</code>, <code>enable_free_space_gate=True</code>)</p>
    <div class="legend">
      <span><i class="dot" style="background:var(--orange)"></i>주황: <code>single=True</code> (현행 기본, 단일면 허용)</span>
      <span><i class="dot" style="background:var(--teal)"></i>청록: <code>single=False</code> (<code>full_both</code> 강제)</span>
      <span><i class="dot" style="background:var(--red)"></i>빨강 ▲: 카메라 위치 방향</span>
    </div>
  </header>

  <nav class="toc">{toc}</nav>

  <div class="summary-box">
    <table>
      <thead>
        <tr>
          <th style="width:18%">케이스</th>
          <th style="width:27%">single=True (현행)</th>
          <th style="width:27%">single=False (full_both 강제)</th>
          <th style="width:28%">핵심 관찰</th>
        </tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>

  {''.join(cards_html)}
</div>
</body>
</html>
"""


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_list = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    by_file = {item["file"]: item for item in summary_list}

    sf = UrdfMeshSelfFilter.from_rg2_urdf()
    cfg_base = Gpg6DConfig(enable_free_space_gate=True)

    specs = [
        ("01_live_201416_apple", "실측 클릭: apple (201416)", "apple (201416)", "실제 구 직경 72.0 mm",
         lambda: _load_live_click("20270101_201416_566_apple"),
         "single=True는 반대쪽이 없는 절단면(W=48.4mm)을 선택했고, full_both 강제 시에도 앞면 중앙(|n·v|=0.86)과 실루엣 끝단(0.47)을 40°/37° 턱걸이로 집어 왜곡된 폭(47.8mm, 82.9°)이 남습니다."),
        ("02_live_201311_pineapple", "실측 클릭: pineapple (201311)", "pineapple (201311)", "몸통 원통 직경 ~62 mm",
         lambda: _load_live_click("20270101_201311_068_pineapple"),
         "이 재실행에서는 양쪽 모두 full_both(W=67.1mm, 37.8°)가 선택되었고, 실시간 클릭 원본에서는 single=True(W=39.8mm, 79.5°)가 이 full_both를 점수상 이겼던 대표 사례입니다."),
        ("03_live_201406_pineapple", "실측 클릭: pineapple (201406)", "pineapple (201406)", "몸통 원통 직경 ~62 mm",
         lambda: _load_live_click("20270101_201406_172_pineapple"),
         "single=True(주황)는 왼쪽 꼭지/옆구리 허공 방향(60.4°)을 잡지만, full_both(청록)는 카메라와 가까운 정면 양측 몸통(W=62.3mm, 29.9°)으로 즉시 교정됩니다."),
        ("04_live_201322_banana", "실측 클릭: banana (201322)", "banana (201322)", "단면 폭 ~24~30 mm",
         lambda: _load_live_click("20270101_201322_264_banana"),
         "두 모드 모두 위에서 내려오는 자연스러운 방향을 선택하며, full_both에서도 4개 후보가 생존합니다."),
        ("05_snap_orange", "스냅샷: orange", "orange", "구형 오렌지",
         lambda: _load_table_snapshot("orange"),
         "single=True(주황)는 한쪽 절단면으로 과소 폭(41.3mm, 74.2°)을 잡지만, full_both(청록)는 양쪽 곡면을 잡아 실제 구 크기에 가까운 W=64.2mm로 회복됩니다."),
        ("06_snap_watermelon_slice", "스냅샷: watermelon_slice", "watermelon_slice", "삼각 쐐기",
         lambda: _load_table_snapshot("watermelon_slice"),
         "single=True(주황)는 좌·우 접촉점이 모두 0개인 span_fallback으로 통과해 버린 반면, full_both(청록)는 양측 실제 면(W=63.2mm, 29.6°)을 잡습니다."),
        ("07_snap_smartphone", "스냅샷: smartphone (실제 직육면체)", "smartphone", "납작한 박스 (바닥 밀착)",
         lambda: _load_table_snapshot("smartphone"),
         "바닥과 밀착되어 있어 양쪽 모드 모두 0/84 REFUSED (STL/평면 충돌 차단)로 동일합니다."),
        ("08_synthetic_cuboid_front", "합성: 정면+윗면만 보이는 직육면체", "합성 직육면체", "실제 폭 80×44×60 mm",
         _make_synthetic_cuboid_front,
         "single=True(주황)는 이상적인 수직 파지(W=45.4mm, angL=13.3°)를 잡지만, full_both(청록)를 일괄 강제하면 앞면-윗면 모서리를 47.6°/47.1°로 비스듬히 집는 나쁜 파지로 바뀝니다."),
    ]

    sections: List[Dict[str, Any]] = []
    for key, title, short, note, loader, takeaway in specs:
        target, scene, cam, depth_vis, rgb_bgr, mask = loader()
        sel_t = select_grasps_gpg_6dof(
            target, scene_cloud=scene, camera_pos=cam, depth_visibility=depth_vis,
            self_filter=sf, config=Gpg6DConfig(enable_free_space_gate=True, allow_single_side_occlusion=True),
        )
        sel_f = select_grasps_gpg_6dof(
            target, scene_cloud=scene, camera_pos=cam, depth_visibility=depth_vis,
            self_filter=sf, config=Gpg6DConfig(enable_free_space_gate=True, allow_single_side_occlusion=False),
        )
        rgb_png = f"{key}_rgb_overlay.png"
        gif_file = f"{key}_3d_rot.gif"
        _render_rgb_overlay(OUT_DIR / rgb_png, rgb_bgr, mask, depth_vis, sel_t.best, sel_f.best, target, cam, short)

        pts = _voxel_downsample(target, cfg_base.voxel_size_m)
        if pts.shape[0] > 700:
            pts = pts[:: max(1, pts.shape[0] // 700)]
        _render_3d_rot_gif(OUT_DIR / gif_file, pts, cam, sel_t.best, sel_f.best, short)

        sections.append({
            "id": key,
            "title": title,
            "short": short,
            "note": note,
            "takeaway": takeaway,
            "rgb_png": rgb_png,
            "gif_file": gif_file,
            "slice_png": f"{key}.png",
            "summary": by_file.get(f"{key}.png", {}),
        })
        print(f"Rendered {key}: {rgb_png}, {gif_file}")

    report_path = OUT_DIR / "report.html"
    report_path.write_text(_build_html(sections), encoding="utf-8")
    print(f"Saved {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
