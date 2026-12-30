"""2-Step Closed-Loop(`Pre-grasp Look-again`) 근접 RGB-D / 점군 파지 재정렬."""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .grasp_6dof_selector import Grasp6DConfig
from .grasp_geometry import (
    compute_minimal_open_width_m,
    estimate_grasp_from_cloud_base,
    segment_3d_depth_connected_components,
)
from .grasp_types import GraspEstimate, RefineDiagnostics, RefineOutcome
from .pca_2d import normalize_pi_yaw


def refine_grasp_from_close_rgbd(
    depth_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
    initial: GraspEstimate,
    *,
    floor_z_m: float = 0.099,
    roi_radius_m: float = 0.085,
    max_drift_m: float = 0.065,
    margin_per_side_m: float = 0.011,
    stride: int = 2,
    min_depth_m: float = 0.12,
    max_depth_m: float = 1.5,
    self_filter=None,
    link_transforms_base: Optional[Dict[str, np.ndarray]] = None,
    self_filter_padding_m: float = 0.008,
    collect_diagnostics: bool = False,
    grasp_algorithm: Optional[str] = None,
    config_6d: Optional[Grasp6DConfig] = None,
) -> RefineOutcome:
    """2-Step Closed-Loop (`Pre-grasp Look-again`): re-center grasp and measure corridor clearance up close.

    Self-filter modes:
      - Canonical (`self_filter` + `link_transforms_base` provided): masks out exact inflated URDF collision STL
        convex hulls of all 7 RG2 links via live `tf2` poses — ZERO object height clipping and full 6-DoF support.
      - Legacy fallback (`self_filter=None`): `base_link` Z-slice (`z <= init_z_top + 0.045 m`) kept for Before/After
        ablation benchmarking and environments without RG2 link TF frames.
    """
    t_total0 = time.perf_counter()
    if not initial.grasp_ok:
        return RefineOutcome(success=False, error_code="INVALID_INITIAL", message="초기 GraspTarget이 유효하지 않습니다.")

    h, w = depth_m.shape[:2]
    fx, fy, cx, cy = intrinsics
    if fx <= 0.0 or fy <= 0.0:
        return RefineOutcome(success=False, error_code="NO_CAMERA_INFO", message="카메라 내부 파라미터가 유효하지 않습니다.")

    t_bp0 = time.perf_counter()
    s = max(1, int(stride))
    sub_d = depth_m[::s, ::s]
    vv, uu = np.mgrid[0:h:s, 0:w:s]
    valid_2d = np.isfinite(sub_d) & (sub_d >= min_depth_m) & (sub_d <= max_depth_m)
    if not np.any(valid_2d):
        return RefineOutcome(success=False, error_code="TARGET_LOST", message="근접 프레임에 유효 깊이 데이터가 없습니다.")

    z_grid = np.where(valid_2d, sub_d, 0.0)
    pts_cam_grid = np.stack([(uu - cx) * z_grid / fx, (vv - cy) * z_grid / fy, z_grid], axis=-1)
    R_bc = np.asarray(T_base_cam[:3, :3], dtype=np.float64)
    t_bc = np.asarray(T_base_cam[:3, 3], dtype=np.float64)
    pts_base_grid = pts_cam_grid @ R_bc.T + t_bc
    t_bp_ms = (time.perf_counter() - t_bp0) * 1000.0

    init_pos = np.asarray(initial.position_m, dtype=np.float64)
    init_z_top = max(float(init_pos[2]), floor_z_m + max(initial.height_m, 0.02))
    z_upper_excl = init_z_top + 0.045
    z_lower_floor = floor_z_m + 0.004

    dx_grid = pts_base_grid[:, :, 0] - init_pos[0]
    dy_grid = pts_base_grid[:, :, 1] - init_pos[1]
    r_grid = np.hypot(dx_grid, dy_grid)

    base_roi_2d = valid_2d & (pts_base_grid[:, :, 2] >= z_lower_floor) & (r_grid <= roi_radius_m + 0.075)
    roi_pts_all = pts_base_grid[base_roi_2d]

    t_sf0 = time.perf_counter()
    per_link_removed: Dict[str, int] = {}
    removed_self_2d = np.zeros_like(base_roi_2d, dtype=bool)
    use_urdf = (self_filter is not None) and bool(link_transforms_base)
    filter_method = "urdf_mesh" if use_urdf else "z_slice"

    if use_urdf:
        if roi_pts_all.shape[0] > 0:
            is_robot, per_link_removed = self_filter.filter_points_base(
                roi_pts_all, link_transforms_base, padding_m=self_filter_padding_m
            )
            removed_self_2d[base_roi_2d] = is_robot
    else:
        removed_self_2d = base_roi_2d & (pts_base_grid[:, :, 2] > z_upper_excl)
    t_sf_ms = (time.perf_counter() - t_sf0) * 1000.0

    context_mask = base_roi_2d & (~removed_self_2d)
    removed_self_pts = pts_base_grid[removed_self_2d]
    neighbor_roi_base = np.empty((0, 3), dtype=np.float64)

    t_cl0 = time.perf_counter()
    obj_cand_2d = context_mask & (r_grid <= roi_radius_m)
    pts_obj = np.empty((0, 3), dtype=np.float64)
    try:
        # stride=2 subsampled grid -> scale edge_jump proportionally (max 22 mm)
        eff_jump_m = min(0.025, 0.014 * max(1, s))
        num_labels, cc_map = segment_3d_depth_connected_components(
            context_mask, pts_base_grid, edge_jump_m=eff_jump_m
        )
        best_lbl = 0
        best_dist = float("inf")
        for lbl in range(1, num_labels):
            in_roi = (cc_map == lbl) & obj_cand_2d
            if int(np.sum(in_roi)) < 12:
                continue
            c_pts = pts_base_grid[in_roi]
            med_xy = np.median(c_pts[:, :2], axis=0)
            d = float(np.linalg.norm(med_xy - init_pos[:2]))
            if d < best_dist:
                best_dist = d
                best_lbl = lbl
        if best_lbl > 0:
            pts_obj = pts_base_grid[(cc_map == best_lbl) & obj_cand_2d]
            neighbor_roi_base = pts_base_grid[context_mask & (cc_map != best_lbl)]
    except Exception:
        pts_obj = pts_base_grid[obj_cand_2d]
        neighbor_roi_base = pts_base_grid[context_mask & ~obj_cand_2d]
    t_cl_ms = (time.perf_counter() - t_cl0) * 1000.0

    def _make_diag(t_pca_ms: float) -> Optional[RefineDiagnostics]:
        if not collect_diagnostics:
            return None
        return RefineDiagnostics(
            filter_method=filter_method,
            pts_roi_all_base=roi_pts_all,
            removed_self_base=removed_self_pts,
            target_obj_base=pts_obj,
            neighbor_obs_base=neighbor_roi_base,
            z_upper_excl_m=z_upper_excl,
            floor_z_m=floor_z_m,
            padding_m=float(self_filter_padding_m),
            per_link_removed=dict(per_link_removed),
            stage_timings_ms={
                "backproject_ms": round(t_bp_ms, 3),
                "self_filter_ms": round(t_sf_ms, 3),
                "cluster_ms": round(t_cl_ms, 3),
                "pca_ms": round(t_pca_ms, 3),
                "total_ms": round((time.perf_counter() - t_total0) * 1000.0, 3),
            },
        )

    if pts_obj.shape[0] < 15:
        return RefineOutcome(
            success=False,
            error_code="TARGET_LOST",
            message=f"Pre-grasp 근접 시야에서 타깃 점군이 부족합니다 ({pts_obj.shape[0]} pts < 15).",
            diagnostics=_make_diag(0.0),
        )

    t_pca0 = time.perf_counter()
    is_manual = str(initial.source).startswith("manual")
    init_yaw_deg = initial.yaw_deg
    is_tilted_6dof = abs(float(initial.approach_axis[2])) < 0.98
    eff_alg = (grasp_algorithm or "").strip().lower()
    if not eff_alg:
        eff_alg = "local_antipodal_6dof" if is_tilted_6dof else "local_antipodal"
    elif is_tilted_6dof and eff_alg == "local_antipodal":
        eff_alg = "local_antipodal_6dof"
    cam_pos_base = tuple(float(x) for x in np.asarray(T_base_cam, dtype=np.float64)[:3, 3])
    est = estimate_grasp_from_cloud_base(
        pts_obj,
        floor_z_m=floor_z_m,
        label=initial.name,
        source=f"refined_{filter_method}({initial.source})",
        score=max(initial.score, 90.0),
        all_roi_base=neighbor_roi_base,
        override_yaw_deg=init_yaw_deg if is_manual else None,
        override_width_m=initial.width_m if is_manual else None,
        override_grasp_z_m=initial.grasp_z_override_m,
        approach_distance_m=initial.approach_distance_m,
        grasp_algorithm=eff_alg,
        click_xy_m=(float(init_pos[0]), float(init_pos[1])),
        camera_pos_base=cam_pos_base,
        config_6d=config_6d,
    )
    t_pca_ms = (time.perf_counter() - t_pca0) * 1000.0
    if not est.grasp_ok:
        return RefineOutcome(
            success=False, error_code="TARGET_LOST", message=est.reason, diagnostics=_make_diag(t_pca_ms)
        )

    if eff_alg == "pca_2d" and is_tilted_6dof:
        est.quat_xyzw = initial.quat_xyzw

    est.recommended_force_n = initial.recommended_force_n

    shift_xy = float(np.linalg.norm(np.asarray(est.position_m[:2]) - init_pos[:2]))
    shift_3d = float(np.linalg.norm(np.asarray(est.position_m) - init_pos))
    if shift_xy > float(max_drift_m):
        return RefineOutcome(
            success=False,
            error_code="DRIFT_EXCEEDED",
            message=f"근접 재관측 중심 편차({shift_xy * 1000.0:.1f} mm)가 허용 한계({max_drift_m * 1000.0:.1f} mm)를 초과했습니다.",
            refined=est,
            center_shift_m=shift_3d,
            diagnostics=_make_diag(t_pca_ms),
        )

    yaw_diff = math.degrees(normalize_pi_yaw(math.radians(est.yaw_deg - init_yaw_deg)))
    width_delta = float(est.width_m - initial.width_m)

    rec_open_m, blocked = compute_minimal_open_width_m(
        est.width_m,
        est.clearance_width_m,
        margin_per_side_m=margin_per_side_m,
    )
    if blocked:
        return RefineOutcome(
            success=False,
            error_code="OBSTACLE_BLOCKED",
            message=(
                f"손가락 진입 회랑 여유({est.clearance_width_m * 1000.0:.1f} mm)가 "
                f"물체 폭({est.width_m * 1000.0:.1f} mm)보다 좁아 안전 개방이 불가합니다."
            ),
            refined=est,
            center_shift_m=shift_3d,
            yaw_shift_deg=round(yaw_diff, 2),
            width_delta_m=round(width_delta, 4),
            recommended_open_width_m=rec_open_m,
            diagnostics=_make_diag(t_pca_ms),
        )

    return RefineOutcome(
        success=True,
        error_code="",
        message=(
            f"근접 재관측 완료 [{filter_method}]: Δxy={shift_xy * 1000.0:.1f}mm, Δyaw={yaw_diff:+.1f}°, "
            f"W={est.width_m * 1000.0:.1f}mm → 최소 개방 {rec_open_m * 1000.0:.1f}mm"
            + (f" (회랑 여유 {est.clearance_width_m * 1000.0:.1f}mm)" if est.clearance_width_m > 0 else "")
        ),
        refined=est,
        center_shift_m=round(shift_3d, 5),
        yaw_shift_deg=round(yaw_diff, 2),
        width_delta_m=round(width_delta, 4),
        recommended_open_width_m=rec_open_m,
        diagnostics=_make_diag(t_pca_ms),
    )


def refine_grasp_from_points_base(
    pts_all_base: np.ndarray,
    initial: GraspEstimate,
    *,
    floor_z_m: float = 0.099,
    roi_radius_m: float = 0.085,
    max_drift_m: float = 0.065,
    margin_per_side_m: float = 0.011,
    self_filter=None,
    link_transforms_base: Optional[Dict[str, np.ndarray]] = None,
    self_filter_padding_m: float = 0.008,
    collect_diagnostics: bool = True,
    camera_pos_base: Optional[Sequence[float]] = None,
    grasp_algorithm: Optional[str] = None,
    config_6d: Optional[Grasp6DConfig] = None,
) -> RefineOutcome:
    """Pure 3D pointcloud refinement entry point (supports arbitrary 6-DoF side/tilted benchmarks & multi-view clouds)."""
    t_total0 = time.perf_counter()
    pts = np.asarray(pts_all_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    init_pos = np.asarray(initial.position_m, dtype=np.float64)
    init_z_top = max(float(init_pos[2]), floor_z_m + max(initial.height_m, 0.02))
    z_upper_excl = init_z_top + 0.045
    z_lower_floor = floor_z_m + 0.004

    r_xy = np.hypot(pts[:, 0] - init_pos[0], pts[:, 1] - init_pos[1])
    roi_mask = (pts[:, 2] >= z_lower_floor) & (r_xy <= roi_radius_m + 0.075)
    roi_pts = pts[roi_mask]

    t_sf0 = time.perf_counter()
    per_link_removed: Dict[str, int] = {}
    use_urdf = (self_filter is not None) and bool(link_transforms_base)
    filter_method = "urdf_mesh" if use_urdf else "z_slice"
    if use_urdf:
        removed_mask, per_link_removed = self_filter.filter_points_base(
            roi_pts, link_transforms_base, padding_m=self_filter_padding_m
        )
    else:
        removed_mask = roi_pts[:, 2] > z_upper_excl
    t_sf_ms = (time.perf_counter() - t_sf0) * 1000.0

    kept = roi_pts[~removed_mask]
    removed_pts = roi_pts[removed_mask]
    r_kept = np.hypot(kept[:, 0] - init_pos[0], kept[:, 1] - init_pos[1])
    pts_obj = kept[r_kept <= roi_radius_m]
    neighbor_pts = kept[r_kept > roi_radius_m]

    t_pca0 = time.perf_counter()
    is_tilted_6dof = abs(float(initial.approach_axis[2])) < 0.98
    eff_alg = (grasp_algorithm or "").strip().lower()
    if not eff_alg:
        eff_alg = "local_antipodal_6dof" if is_tilted_6dof else "local_antipodal"
    elif is_tilted_6dof and eff_alg == "local_antipodal":
        eff_alg = "local_antipodal_6dof"
    est = estimate_grasp_from_cloud_base(
        pts_obj,
        floor_z_m=floor_z_m,
        label=initial.name,
        source=f"refined_{filter_method}({initial.source})",
        score=max(initial.score, 90.0),
        all_roi_base=neighbor_pts,
        approach_distance_m=initial.approach_distance_m,
        grasp_algorithm=eff_alg,
        click_xy_m=(float(init_pos[0]), float(init_pos[1])),
        camera_pos_base=camera_pos_base,
        config_6d=config_6d,
    )
    t_pca_ms = (time.perf_counter() - t_pca0) * 1000.0

    diag = (
        RefineDiagnostics(
            filter_method=filter_method,
            pts_roi_all_base=roi_pts,
            removed_self_base=removed_pts,
            target_obj_base=pts_obj,
            neighbor_obs_base=neighbor_pts,
            z_upper_excl_m=z_upper_excl,
            floor_z_m=floor_z_m,
            padding_m=float(self_filter_padding_m),
            per_link_removed=dict(per_link_removed),
            stage_timings_ms={
                "self_filter_ms": round(t_sf_ms, 3),
                "pca_ms": round(t_pca_ms, 3),
                "total_ms": round((time.perf_counter() - t_total0) * 1000.0, 3),
            },
        )
        if collect_diagnostics
        else None
    )
    if not est.grasp_ok:
        return RefineOutcome(success=False, error_code="TARGET_LOST", message=est.reason, diagnostics=diag)
    if abs(float(initial.approach_axis[2])) < 0.98:
        est.quat_xyzw = initial.quat_xyzw
    shift_xy = float(np.linalg.norm(np.asarray(est.position_m[:2]) - init_pos[:2]))
    shift_3d = float(np.linalg.norm(np.asarray(est.position_m) - init_pos))
    yaw_diff = math.degrees(normalize_pi_yaw(math.radians(est.yaw_deg - initial.yaw_deg)))
    rec_open_m, blocked = compute_minimal_open_width_m(est.width_m, est.clearance_width_m, margin_per_side_m=margin_per_side_m)
    if shift_xy > float(max_drift_m):
        return RefineOutcome(
            success=False, error_code="DRIFT_EXCEEDED", message=f"Δxy={shift_xy*1000:.1f}mm > {max_drift_m*1000:.1f}mm",
            refined=est, center_shift_m=shift_3d, yaw_shift_deg=round(yaw_diff, 2),
            width_delta_m=round(est.width_m - initial.width_m, 4), recommended_open_width_m=rec_open_m, diagnostics=diag,
        )
    return RefineOutcome(
        success=not blocked,
        error_code="OBSTACLE_BLOCKED" if blocked else "",
        message=f"[{filter_method}] Δxy={shift_xy*1000:.1f}mm, W={est.width_m*1000:.1f}mm → open={rec_open_m*1000:.1f}mm",
        refined=est,
        center_shift_m=round(shift_3d, 5),
        yaw_shift_deg=round(yaw_diff, 2),
        width_delta_m=round(est.width_m - initial.width_m, 4),
        recommended_open_width_m=rec_open_m,
        diagnostics=diag,
    )
