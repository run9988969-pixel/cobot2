"""RGB 영상 위 6-DoF 파지 중심·손가락 패드·최소 개방 폭 오버레이 렌더링."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from .grasp_geometry import compute_minimal_open_width_m
from .grasp_types import GraspEstimate


def _project_base_to_px(
    p_base_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    T_cam_base: np.ndarray,
) -> Optional[Tuple[int, int]]:
    fx, fy, cx, cy = intrinsics
    p_cam = (T_cam_base @ np.append(p_base_m, 1.0))[:3]
    if p_cam[2] <= 0.05:
        return None
    return int(round(fx * p_cam[0] / p_cam[2] + cx)), int(round(fy * p_cam[1] / p_cam[2] + cy))


def render_grasp_overlay(
    rgb: np.ndarray,
    primary: Optional[GraspEstimate],
    *,
    intrinsics: Optional[Tuple[float, float, float, float]] = None,
    T_base_cam: Optional[np.ndarray] = None,
    secondary: Optional[GraspEstimate] = None,
    click_uv: Optional[Tuple[int, int]] = None,
    drag_uv: Optional[Tuple[int, int]] = None,
    open_width_m: Optional[float] = None,
    fingertips_base: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    image_age_s: float = 0.0,
) -> np.ndarray:
    """Draw 6-DoF grasp center, closing axis, RG2 finger pads, live fingertips, and frozen-stream alert."""
    import cv2

    vis = rgb.copy()
    T_cam_base = np.linalg.inv(T_base_cam) if T_base_cam is not None else None

    if click_uv is not None:
        cv2.circle(vis, click_uv, 5, (255, 230, 40), 2)
    if click_uv is not None and drag_uv is not None:
        cv2.arrowedLine(vis, click_uv, drag_uv, (255, 190, 0), 2, tipLength=0.22)

    if primary is not None and primary.grasp_ok and intrinsics is not None and T_cam_base is not None:
        c_top_m = np.asarray(primary.position_m, dtype=np.float64)
        c_m = c_top_m.copy()
        if primary.grasp_z_override_m is not None:
            c_m[2] = float(primary.grasp_z_override_m)
        c_px = _project_base_to_px(c_m, intrinsics, T_cam_base)
        c_top_px = _project_base_to_px(c_top_m, intrinsics, T_cam_base)
        u_close = primary.closing_axis
        u_appr = primary.approach_axis
        u_orth = primary.rotation_matrix[:, 0]
        half_w = max(0.012, float(primary.width_m) * 0.5)
        pad_half = 0.014

        # 6-DoF approach direction arrow (pre-grasp -> grasp point)
        p_pre = _project_base_to_px(c_m - u_appr * 0.085, intrinsics, T_cam_base)
        if p_pre is not None and c_px is not None and math.hypot(p_pre[0] - c_px[0], p_pre[1] - c_px[1]) >= 4.0:
            cv2.arrowedLine(vis, p_pre, c_px, (255, 140, 240), 2, tipLength=0.25)
        if c_top_px is not None and c_px is not None and primary.grasp_z_override_m is not None:
            cv2.line(vis, c_top_px, c_px, (255, 215, 70), 1)
            cv2.circle(vis, c_top_px, 3, (255, 215, 70), -1)

        # Object span (green)
        p_l = _project_base_to_px(c_m - u_close * half_w, intrinsics, T_cam_base)
        p_r = _project_base_to_px(c_m + u_close * half_w, intrinsics, T_cam_base)
        if p_l is not None and p_r is not None:
            cv2.line(vis, p_l, p_r, (0, 240, 120), 3)
            for sign in (-1.0, 1.0):
                jaw_c = c_m + sign * u_close * half_w
                j1 = _project_base_to_px(jaw_c - u_orth * pad_half, intrinsics, T_cam_base)
                j2 = _project_base_to_px(jaw_c + u_orth * pad_half, intrinsics, T_cam_base)
                if j1 is not None and j2 is not None:
                    cv2.line(vis, j1, j2, (0, 255, 200), 4)

        # Minimal pre-grasp open span (cyan dashed-like outer markers)
        eff_open = open_width_m
        if eff_open is None:
            eff_open, _ = compute_minimal_open_width_m(primary.width_m, primary.clearance_width_m)
        half_o = max(half_w + 0.004, float(eff_open) * 0.5)
        for sign in (-1.0, 1.0):
            o_c = c_m + sign * u_close * half_o
            o1 = _project_base_to_px(o_c - u_orth * pad_half, intrinsics, T_cam_base)
            o2 = _project_base_to_px(o_c + u_orth * pad_half, intrinsics, T_cam_base)
            if o1 is not None and o2 is not None:
                cv2.line(vis, o1, o2, (80, 200, 255), 2)

        if c_px is not None:
            cv2.drawMarker(vis, c_px, (255, 60, 60), cv2.MARKER_CROSS, 18, 2)
            label_ko = (
                f"{primary.name} | 폭={primary.width_m * 1000:.0f}mm  "
                f"최소 개방={eff_open * 1000:.0f}mm  회전(Yaw)={primary.yaw_deg:+.0f}°"
            )
            drew_ko = False
            try:
                from pathlib import Path
                from PIL import Image as PilImage, ImageDraw, ImageFont

                font = None
                for fp, idx in (
                    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1),
                    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 1),
                    ("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 0),
                    ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 0),
                ):
                    if Path(fp).is_file():
                        font = ImageFont.truetype(fp, 17, index=idx)
                        break
                if font is not None:
                    pil_img = PilImage.fromarray(vis)
                    draw = ImageDraw.Draw(pil_img)
                    bbox = draw.textbbox((0, 0), label_ko, font=font)
                    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    draw.rectangle([8, 8, 22 + tw, 20 + th], fill=(12, 18, 26), outline=(40, 235, 130), width=1)
                    draw.text((15, 11), label_ko, fill=(70, 255, 155), font=font)
                    vis = np.asarray(pil_img)
                    drew_ko = True
            except Exception:
                drew_ko = False
            if not drew_ko:
                label_ascii = (
                    f"{primary.name} | W={primary.width_m * 1000:.0f}mm  "
                    f"open={eff_open * 1000:.0f}mm  yaw={primary.yaw_deg:+.0f}deg"
                )
                (tw, th), _ = cv2.getTextSize(label_ascii, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
                cv2.rectangle(vis, (8, 8), (18 + tw, 18 + th + 6), (12, 18, 26), -1)
                cv2.rectangle(vis, (8, 8), (18 + tw, 18 + th + 6), (40, 235, 130), 1)
                cv2.putText(vis, label_ascii, (13, 14 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 255, 150), 1, cv2.LINE_AA)

    if secondary is not None and secondary.grasp_ok and intrinsics is not None and T_cam_base is not None:
        s_m = np.asarray(secondary.position_m, dtype=np.float64)
        s_px = _project_base_to_px(s_m, intrinsics, T_cam_base)
        if s_px is not None:
            cv2.drawMarker(vis, s_px, (60, 180, 255), cv2.MARKER_DIAMOND, 20, 2)
            cv2.putText(
                vis, f"DEST {secondary.name}", (max(8, s_px[0] - 40), min(vis.shape[0] - 10, s_px[1] + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 200, 255), 2,
            )

    if fingertips_base is not None and intrinsics is not None and T_cam_base is not None:
        px = [_project_base_to_px(np.asarray(p, dtype=np.float64), intrinsics, T_cam_base) for p in fingertips_base]
        if px[0] is not None and px[1] is not None:
            cv2.line(vis, px[0], px[1], (255, 150, 30), 1, cv2.LINE_AA)
            for p in px:
                cv2.circle(vis, p, 7, (255, 150, 30), 2, cv2.LINE_AA)
            mid = ((px[0][0] + px[1][0]) // 2, (px[0][1] + px[1][1]) // 2)
            cv2.drawMarker(vis, mid, (255, 150, 30), cv2.MARKER_TILTED_CROSS, 14, 2)

    if image_age_s > 0.7:
        h_img, w_img = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (w_img - 1, h_img - 1), (230, 30, 30), 6)
        cv2.putText(
            vis, f"CAMERA FROZEN {image_age_s:.1f}s", (14, h_img - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 30, 30), 2, cv2.LINE_AA,
        )
    return vis
