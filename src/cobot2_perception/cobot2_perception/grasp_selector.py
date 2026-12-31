"""Pure-NumPy multi-candidate local antipodal grasp selector (REP-103 SI units: m, rad).

Combines the local cross-section & parallel-side scoring philosophy from `modular-grasp`
with corridor-clearance-aware yaw selection and medial-axis interior anchoring:
  - Handles curved objects (e.g. banana) by sampling interior anchors via 2D distance transform
    and measuring local cross-section width within a ±10 mm finger strip instead of global PCA bounds.
  - Handles round/cluttered objects (e.g. apple near banana tip) by sweeping candidate angles and
    preferring unobstructed finger-entry corridors (`compute_corridor_clearance_m`).
  - Zero mandatory PyTorch dependency (runs <25 ms on CPU), with an optional `ai_quality_fn`
    hook so GPU-side `GR-ConvNet` Cornell scores can plug in seamlessly when available.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .pca_2d import Pca2DConfig, estimate_grasp_2d_pca, normalize_pi_yaw


@dataclass(frozen=True)
class AntipodalConfig:
    grid_res_m: float = 0.002           # 2 mm 2D occupancy grid for distance transform
    strip_half_m: float = 0.010         # ±10 mm finger pad strip half-width
    piece_gap_m: float = 0.008          # 8 mm gap splits disconnected cross-sections
    min_width_m: float = 0.005
    max_width_m: float = 0.094
    max_tilt_deg: float = 30.0          # Wall slope >= 30 deg -> 0 parallel-side score
    edge_margin_m: float = 0.015        # >= 15 mm from object tips -> full edge score
    num_angles: int = 12                # 15 deg angular sweep (0..165 deg)
    max_interior_anchors: int = 6       # Additional ridge anchors spaced >= 18 mm apart
    anchor_spacing_m: float = 0.018
    # Multi-criterion weights (sum = 100)
    w_center: float = 30.0
    w_side: float = 30.0
    w_corridor: float = 20.0
    w_compact: float = 10.0
    w_edge: float = 10.0
    click_affinity_bonus: float = 8.0   # Gentle bias toward user-clicked region when unpinned


@dataclass
class GraspCandidateScore:
    anchor_kind: str
    center_xy_m: Tuple[float, float]
    yaw_deg: float
    width_m: float
    clearance_width_m: float
    side_obstacle_m: float
    open_width_m: float
    blocked: bool
    tilt_deg: float
    score: float
    parts: Dict[str, float] = field(default_factory=dict)


@dataclass
class AntipodalSelection:
    best: Optional[GraspCandidateScore]
    total_evaluated: int
    passed_count: int
    rejected_reasons: Dict[str, int]
    top_candidates: List[GraspCandidateScore] = field(default_factory=list)


def _local_connected_piece(values: np.ndarray, gap_m: float = 0.008) -> Tuple[float, float]:
    """Extract the connected 1D interval containing 0 (or closest to 0), using robust 2..98% ends."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    splits = np.nonzero(np.diff(arr) > float(gap_m))[0] + 1
    parts = np.split(arr, splits)
    # Pick segment closest to 0 (distance 0 if segment straddles 0)
    chosen = min(parts, key=lambda p: max(float(p[0]), -float(p[-1]), 0.0))
    n = chosen.size
    if n >= 10:
        # `chosen` is already sorted ascending -> O(1) linear-interpolated 2%/98% quantiles
        f_lo = 0.02 * (n - 1)
        f_hi = 0.98 * (n - 1)
        i_lo, i_hi = int(f_lo), int(f_hi)
        lo = chosen[i_lo] + (f_lo - i_lo) * (chosen[min(i_lo + 1, n - 1)] - chosen[i_lo])
        hi = chosen[i_hi] + (f_hi - i_hi) * (chosen[min(i_hi + 1, n - 1)] - chosen[i_hi])
        return float(lo), float(hi)
    return float(chosen[0]), float(chosen[-1])


def _extract_interior_anchors(
    xy: np.ndarray,
    *,
    cfg: AntipodalConfig,
    click_xy_m: Optional[Tuple[float, float]] = None,
    pin_click_center: bool = False,
) -> Tuple[List[Tuple[str, np.ndarray]], np.ndarray, float]:
    """Build guaranteed-interior candidate anchors via 2D distance transform + medial ridge sampling."""
    heart = np.mean(xy, axis=0)
    reach = max(float(np.percentile(np.linalg.norm(xy - heart[None, :], axis=1), 95.0)), 0.010)

    if pin_click_center and click_xy_m is not None:
        return [("click_pin", np.array(click_xy_m, dtype=np.float64))], heart, reach

    anchors: List[Tuple[str, np.ndarray]] = []
    min_xy = np.min(xy, axis=0) - 0.006
    max_xy = np.max(xy, axis=0) + 0.006
    res = max(0.001, float(cfg.grid_res_m))
    gw = int(math.ceil((max_xy[0] - min_xy[0]) / res)) + 1
    gh = int(math.ceil((max_xy[1] - min_xy[1]) / res)) + 1

    if 3 <= gw <= 400 and 3 <= gh <= 400:
        grid = np.zeros((gh, gw), dtype=np.uint8)
        ix = np.clip(np.round((xy[:, 0] - min_xy[0]) / res).astype(np.int32), 0, gw - 1)
        iy = np.clip(np.round((xy[:, 1] - min_xy[1]) / res).astype(np.int32), 0, gh - 1)
        grid[iy, ix] = 1
        try:
            import cv2

            # Close tiny 1-cell depth gaps before computing interior distance transform
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            grid_c = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, k3)
            dist_map = cv2.distanceTransform(np.pad(grid_c, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * res
            ys, xs = np.nonzero(grid_c > 0)
            if ys.size > 0:
                wx = min_xy[0] + xs * res
                wy = min_xy[1] + ys * res
                d_vals = dist_map[ys, xs]
                d_heart = np.hypot(wx - heart[0], wy - heart[1])

                # 1) Thickest point closest to CoM (always inside C-shaped objects!)
                score_dt = d_vals - 0.15 * d_heart
                best_i = int(np.argmax(score_dt))
                dt_pt = np.array([wx[best_i], wy[best_i]], dtype=np.float64)
                anchors.append(("dt_center", dt_pt))

                # 2) User click point (if on or near the object body)
                if click_xy_m is not None:
                    c_pt = np.array(click_xy_m, dtype=np.float64)
                    if float(np.min(np.linalg.norm(xy - c_pt[None, :], axis=1))) <= 0.015:
                        anchors.append(("click", c_pt))

                # 3) Well-spaced medial-ridge interior anchors along elongated/curved objects
                d_max = float(np.max(d_vals))
                ridge_idx = np.nonzero(d_vals >= max(0.004, 0.45 * d_max))[0]
                if ridge_idx.size > 0:
                    order = ridge_idx[np.argsort(-(d_vals[ridge_idx] - 0.05 * d_heart[ridge_idx]))]
                    chosen_pts = [p for _, p in anchors]
                    added = 0
                    for idx in order:
                        cand = np.array([wx[idx], wy[idx]], dtype=np.float64)
                        if all(float(np.linalg.norm(cand - q)) >= cfg.anchor_spacing_m for q in chosen_pts):
                            anchors.append((f"ridge_{added}", cand))
                            chosen_pts.append(cand)
                            added += 1
                            if added >= cfg.max_interior_anchors:
                                break
        except Exception:
            pass

    if not anchors:
        if click_xy_m is not None:
            anchors.append(("click", np.array(click_xy_m, dtype=np.float64)))
        anchors.append(("median", np.median(xy, axis=0)))
    return anchors, heart, reach


def evaluate_plane_cross_section(
    pts_2d: np.ndarray,
    anchor_2d: np.ndarray,
    u_close: np.ndarray,
    u_orth: np.ndarray,
    *,
    cfg: AntipodalConfig,
    override_width_m: Optional[float] = None,
    min_body_pts: int = 5,
    require_body_check: bool = True,
) -> Tuple[Optional[dict], Optional[str]]:
    """임의의 2D 투영 평면(`(u_close, u_orth)`)에서 4-DoF 공통 국소 단면·5슬라이스 기울기·끝단 여유를 계산한다.

    - 4-DoF(`local_antipodal`): `pts_2d = base_link XY`, `u_close = (cos yaw, sin yaw)`.
    - 6-DoF(`local_antipodal_6dof`): `pts_2d = TCP 직교 평면 (u_v, v_v)`, `u_close = y_close` 투영.
    두 방식이 **동일한 단면·평행성·끝단 여유 수식**을 공유하도록 분리된 순수 함수다.
    """
    rel = pts_2d - anchor_2d[None, :]
    along = rel @ u_close
    side = rel @ u_orth

    strip_mask = np.abs(side) <= cfg.strip_half_m
    if int(np.count_nonzero(strip_mask)) < 6:
        return None, "thin_strip"

    lo, hi = _local_connected_piece(along[strip_mask], gap_m=cfg.piece_gap_m)
    local_w = float(hi - lo)
    mid_shift = 0.5 * (lo + hi)
    eff_w = float(override_width_m) if override_width_m is not None else local_w
    if not (cfg.min_width_m <= eff_w <= cfg.max_width_m):
        return None, "bad_width"

    center_2d = anchor_2d + mid_shift * u_close
    if require_body_check:
        near_cnt = int(np.count_nonzero(np.linalg.norm(pts_2d - center_2d[None, :], axis=1) <= 0.012))
        if near_cnt < min_body_pts:
            return None, "outside_body"

    # ±strip_half_m 내부 5개 슬라이스 양쪽 벽 기울기(polyfit) 기반 평행성 측정
    slice_edges = np.linspace(-cfg.strip_half_m, cfg.strip_half_m, 6)
    rows: List[Tuple[float, float]] = []
    slice_centers: List[float] = []
    for s0, s1 in zip(slice_edges[:-1], slice_edges[1:]):
        rm = (side >= s0) & (side < s1)
        if int(np.count_nonzero(rm)) >= 3:
            r_lo, r_hi = _local_connected_piece(along[rm], gap_m=cfg.piece_gap_m)
            rows.append((r_lo, r_hi))
            slice_centers.append(0.5 * (s0 + s1))
    wall_tilt_deg = float(cfg.max_tilt_deg)
    if len(rows) >= 4:
        arr_rows = np.asarray(rows, dtype=np.float64)
        sc_arr = np.asarray(slice_centers, dtype=np.float64)
        slope_lo = float(np.polyfit(sc_arr, arr_rows[:, 0], 1)[0])
        slope_hi = float(np.polyfit(sc_arr, arr_rows[:, 1], 1)[0])
        wall_tilt_deg = max(abs(math.degrees(math.atan(slope_lo))), abs(math.degrees(math.atan(slope_hi))))

    # 파지 중심선(±8 mm) 기준 양 끝단(±u_orth)까지의 안쪽 여유 거리
    core_mask = np.abs(along - mid_shift) <= 0.008
    if int(np.count_nonzero(core_mask)) >= 4:
        back, front = _local_connected_piece(side[core_mask], gap_m=cfg.piece_gap_m)
        edge_clear = min(max(0.0, -back), max(0.0, front))
    else:
        edge_clear = 0.0

    return {
        "center_2d": center_2d,
        "local_w": local_w,
        "eff_w": eff_w,
        "mid_shift": mid_shift,
        "wall_tilt_deg": wall_tilt_deg,
        "edge_clear": edge_clear,
    }, None


def compute_plane_candidate_scores(
    center_2d: np.ndarray,
    heart_2d: np.ndarray,
    reach_m: float,
    u_orth: np.ndarray,
    *,
    wall_tilt_deg: float,
    local_w: float,
    min_w_seen: float,
    w_span: float,
    edge_clear: float,
    clearance_m: float,
    width_m: float,
    cfg: AntipodalConfig,
    click_2d: Optional[np.ndarray] = None,
    pin_click_center: bool = False,
) -> Dict[str, float]:
    """기존 4-DoF 100점 다중 기준 채점식(중심 모멘트암 30 + 평행성 30 + 회랑 20 + 상대 최소폭 10 + 끝단 여유 10)."""
    # 1) 전체 질량중심(heart) 대비 수직 모멘트암(0.60) + 2D 거리(0.40)
    moment_arm = abs(float(np.dot(heart_2d - center_2d, u_orth)))
    dist_2d = float(np.linalg.norm(heart_2d - center_2d))
    eff_dist = 0.60 * moment_arm + 0.40 * dist_2d
    s_center = cfg.w_center * float(np.clip(1.0 - eff_dist / max(reach_m, 0.015), 0.0, 1.0))

    # 2) 5슬라이스 양쪽 벽 기울기 기반 평행성
    s_side = cfg.w_side * float(np.clip(1.0 - wall_tilt_deg / max(cfg.max_tilt_deg, 1.0), 0.0, 1.0))

    # 3) 좌우 손가락 진입 회랑 여유
    if clearance_m <= 0.0:
        s_corridor = cfg.w_corridor
    else:
        extra_m = max(0.0, clearance_m - (width_m + 0.018))
        s_corridor = cfg.w_corridor * float(np.clip(extra_m / 0.035, 0.0, 1.0))

    # 4) 통과 후보 내 상대 최소폭(직교 절단 선호)
    s_compact = cfg.w_compact * float(np.clip(1.0 - (local_w - min_w_seen) / max(w_span, 0.008), 0.0, 1.0))

    # 5) 양 끝단 안쪽 여유(edge_margin_m 이상이면 만점)
    s_edge = cfg.w_edge * float(np.clip(edge_clear / max(cfg.edge_margin_m, 0.005), 0.0, 1.0))

    parts: Dict[str, float] = {
        "center": round(s_center, 2),
        "side": round(s_side, 2),
        "corridor": round(s_corridor, 2),
        "compact": round(s_compact, 2),
        "edge": round(s_edge, 2),
    }
    if click_2d is not None and not pin_click_center:
        d_click = float(np.linalg.norm(center_2d - click_2d))
        s_click = cfg.click_affinity_bonus * float(np.clip(1.0 - d_click / 0.060, 0.0, 1.0))
        if s_click > 0.0:
            parts["click"] = round(s_click, 2)
    return parts


def _local_minor_yaw_deg(xy: np.ndarray, anchor: np.ndarray, radius_m: float = 0.028) -> Optional[float]:
    """Estimate local perpendicular grasp yaw from points inside `radius_m` of `anchor`."""
    d = np.linalg.norm(xy - anchor[None, :], axis=1)
    sub = xy[d <= radius_m]
    if sub.shape[0] < 12:
        return None
    centered = sub - np.mean(sub, axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if float(eigvals[1]) < 1e-8:
        return None
    minor = eigvecs[:, 0]
    return float(math.degrees(normalize_pi_yaw(math.atan2(float(minor[1]), float(minor[0])))))


def select_best_grasp_local_antipodal(
    pts_obj_base: np.ndarray,
    *,
    neighbor_roi_base: Optional[np.ndarray],
    floor_z_m: float,
    z_top_m: float,
    corridor_fn: Callable[..., Tuple[float, float]],
    open_width_fn: Callable[..., Tuple[float, bool]],
    click_xy_m: Optional[Tuple[float, float]] = None,
    pin_click_center: bool = False,
    override_yaw_deg: Optional[float] = None,
    override_width_m: Optional[float] = None,
    ai_quality_fn: Optional[Callable[[np.ndarray, float], float]] = None,
    cfg: Optional[AntipodalConfig] = None,
) -> AntipodalSelection:
    """Evaluate multi-anchor local cross-sections and return the highest-scoring antipodal grasp."""
    c = cfg or AntipodalConfig()
    pts = np.asarray(pts_obj_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < 12:
        return AntipodalSelection(best=None, total_evaluated=0, passed_count=0, rejected_reasons={"too_few_pts": 1})

    # Downsample very dense 1280x720 clouds (>1,500 pts) uniformly for <50 ms CPU latency
    # + exclude low tabletop stereo-bleed skirt (bottom ~25% up to 12 mm) when measuring cross-section width
    height_m = max(0.005, float(z_top_m) - float(floor_z_m))
    body_z_cut = float(floor_z_m) + min(0.012, max(0.006, 0.25 * height_m))
    body_pts = pts[pts[:, 2] >= body_z_cut]
    if body_pts.shape[0] >= 25:
        pts = body_pts

    if pts.shape[0] > 1500:
        stride = max(1, pts.shape[0] // 1500)
        pts_eval = pts[::stride]
    else:
        pts_eval = pts
    xy = pts_eval[:, :2]

    nbr_eval = neighbor_roi_base
    if nbr_eval is not None and nbr_eval.shape[0] > 2500:
        nbr_eval = nbr_eval[:: max(1, nbr_eval.shape[0] // 2500)]

    anchors, heart, reach = _extract_interior_anchors(
        xy, cfg=c, click_xy_m=click_xy_m, pin_click_center=pin_click_center
    )

    # Also include global 2D PCA candidate when unpinned and its center lies on the object body
    pca_yaw_deg: Optional[float] = None
    if not pin_click_center and pts_eval.shape[0] >= 25:
        pca_res = estimate_grasp_2d_pca(
            pts_eval,
            cfg=Pca2DConfig(
                floor_z_m=floor_z_m,
                floor_point_margin_m=0.003,
                min_valid_points=20,
                max_gripper_open_m=c.max_width_m,
                width_occlusion_scale=1.0,
            ),
        )
        if pca_res is not None:
            pca_yaw_deg = float(pca_res.yaw_deg)
            pca_xy = pca_res.pos_m[:2]
            if float(np.min(np.linalg.norm(xy - pca_xy[None, :], axis=1))) <= 0.012:
                anchors.append(("pca_global", pca_xy))

    base_angles = (
        [float(override_yaw_deg)]
        if override_yaw_deg is not None
        else [float(i * (180.0 / c.num_angles) - 90.0) for i in range(c.num_angles)]
    )

    reasons: Counter = Counter()
    passed_raw: List[dict] = []
    total_eval = 0

    for a_kind, anchor in anchors:
        angles = list(base_angles)
        if override_yaw_deg is None:
            loc_yaw = _local_minor_yaw_deg(xy, anchor)
            if loc_yaw is not None:
                angles.append(loc_yaw)
            if pca_yaw_deg is not None and a_kind == "pca_global":
                angles.append(pca_yaw_deg)

        for ang_deg in angles:
            total_eval += 1
            ang_norm = float(math.degrees(normalize_pi_yaw(math.radians(ang_deg))))
            rad = math.radians(ang_norm)
            ca, sa = math.cos(rad), math.sin(rad)
            u_close = np.array([ca, sa], dtype=np.float64)
            u_orth = np.array([-sa, ca], dtype=np.float64)

            sec, err = evaluate_plane_cross_section(
                xy, anchor, u_close, u_orth, cfg=c, override_width_m=override_width_m
            )
            if sec is None:
                reasons[err or "invalid"] += 1
                continue

            center_xy = sec["center_2d"]
            eff_w = sec["eff_w"]
            local_w = sec["local_w"]
            tilt_deg = sec["wall_tilt_deg"]
            edge_clear = sec["edge_clear"]

            # Corridor clearance & minimal pre-open check
            clr_m, side_obs_m = corridor_fn(
                nbr_eval,
                pts_eval,
                center_xy,
                eff_w,
                ang_norm,
                floor_z_m,
                z_top_m=z_top_m,
            )
            open_m, blocked = open_width_fn(eff_w, clr_m)
            if blocked:
                reasons["corridor_blocked"] += 1
                continue

            passed_raw.append(
                {
                    "anchor_kind": a_kind,
                    "center_xy": center_xy,
                    "yaw_deg": round(ang_norm, 2),
                    "width_m": round(eff_w, 4),
                    "local_w": local_w,
                    "clearance_m": clr_m,
                    "side_obs_m": side_obs_m,
                    "open_m": open_m,
                    "tilt_deg": round(tilt_deg, 2),
                    "edge_clear": edge_clear,
                    "u_orth": u_orth,
                }
            )

    if not passed_raw:
        return AntipodalSelection(
            best=None,
            total_evaluated=total_eval,
            passed_count=0,
            rejected_reasons=dict(reasons),
        )

    min_w_seen = min(r["local_w"] for r in passed_raw)
    max_w_seen = max(r["local_w"] for r in passed_raw)
    w_span = max(max_w_seen - min_w_seen, 0.008)

    scored: List[GraspCandidateScore] = []
    click_arr = np.array(click_xy_m, dtype=np.float64) if click_xy_m is not None else None
    for r in passed_raw:
        cxy = r["center_xy"]
        parts = compute_plane_candidate_scores(
            cxy,
            heart,
            reach,
            r["u_orth"],
            wall_tilt_deg=r["tilt_deg"],
            local_w=r["local_w"],
            min_w_seen=min_w_seen,
            w_span=w_span,
            edge_clear=r["edge_clear"],
            clearance_m=r["clearance_m"],
            width_m=r["width_m"],
            cfg=c,
            click_2d=click_arr,
            pin_click_center=pin_click_center,
        )

        # Optional GPU AI quality hook (e.g., GR-ConvNet Cornell)
        if ai_quality_fn is not None:
            try:
                s_ai = 25.0 * float(np.clip(ai_quality_fn(cxy, r["yaw_deg"]), 0.0, 1.0))
                if s_ai > 0.0:
                    parts["ai"] = round(s_ai, 2)
            except Exception:
                pass

        total_score = round(sum(parts.values()), 2)
        scored.append(
            GraspCandidateScore(
                anchor_kind=r["anchor_kind"],
                center_xy_m=(round(float(cxy[0]), 5), round(float(cxy[1]), 5)),
                yaw_deg=r["yaw_deg"],
                width_m=r["width_m"],
                clearance_width_m=r["clearance_m"],
                side_obstacle_m=r["side_obs_m"],
                open_width_m=r["open_m"],
                blocked=False,
                tilt_deg=r["tilt_deg"],
                score=total_score,
                parts=parts,
            )
        )

    scored.sort(key=lambda x: x.score, reverse=True)
    return AntipodalSelection(
        best=scored[0],
        total_evaluated=total_eval,
        passed_count=len(scored),
        rejected_reasons=dict(reasons),
        top_candidates=scored[:5],
    )
