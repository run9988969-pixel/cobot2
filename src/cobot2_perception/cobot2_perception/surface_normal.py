"""순수 Python 기반 벽면·경사면 버튼 표면 법선 추정기 (`rclpy`·`torch` 비의존).

카메라가 벽면을 비스듬히 볼 때 시선 벡터(`v_ray`) 그대로 누르면 버튼에서 미끄러질 수 있다.
본 모듈은 클릭 지점 주변의 3D 점군에 결정적 RANSAC 평면 피팅 + PCA 최소 고유벡터 정밀화를
수행해 버튼 돌출부·깊이 노이즈의 영향을 배제한 **벽면 정면 법선(`normal`)**과
수직 진입 자세(`z_appr = -normal`)를 추정한다.

법선 추정이 불안정(인라이어 비율 미달 또는 RMS 초과)할 때는 `fallback_to_ray=True`에 한해
카메라 시선 벡터(`p_cam - p_surf`)로 안전 폴백한다.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_geometry import backproject_pixel_to_base
from .grasp_types import GraspEstimate


@dataclass(frozen=True)
class SurfaceNormalConfig:
    """RANSAC + PCA 평면 법선 추정 파라미터."""

    patch_radius_m: float = 0.065       # 버튼 주변 벽면을 함께 포함할 3D 반경 [m]
    roi_radius_px: int = 55             # 깊이 영상 내 탐색 픽셀 반경
    stride: int = 2                     # 역투영 속도 최적화 스트라이드
    min_depth_m: float = 0.12
    max_depth_m: float = 2.0
    min_patch_pts: int = 25
    ransac_iterations: int = 80
    inlier_thresh_m: float = 0.004      # 벽면 평면 허용 잔차 [m] (버튼 돌출부 배제)
    min_inlier_ratio: float = 0.45
    max_rms_m: float = 0.0035
    fallback_to_ray: bool = True
    default_button_width_m: float = 0.030
    default_approach_dist_m: float = 0.12
    rng_seed: int = 42


@dataclass(frozen=True)
class SurfaceNormalResult:
    """표면 법선 추정 결과 및 평면 피팅 진단 지표."""

    ok: bool
    method: str                         # "ransac_pca" | "camera_ray_fallback" | "failed"
    point_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal_base: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    approach_axis: Tuple[float, float, float] = (0.0, 0.0, -1.0)
    quat_xyzw: Tuple[float, float, float, float] = (0.70711, 0.70711, 0.0, 0.0)
    inlier_ratio: float = 0.0
    rms_error_m: float = 0.0
    num_patch_pts: int = 0
    num_inliers: int = 0
    angle_vs_ray_deg: float = 0.0
    score: float = 0.0
    reason: str = ""
    inlier_mask: Optional[np.ndarray] = None

    def to_grasp_estimate(
        self,
        *,
        label: str = "button",
        width_m: float = 0.030,
        approach_distance_m: float = 0.12,
    ) -> GraspEstimate:
        """`PRESS` 스킬이 직접 소비할 수 있는 `GraspEstimate` 계약으로 변환."""
        if not self.ok:
            return GraspEstimate(
                grasp_ok=False,
                reason=self.reason or "표면 법선 추정에 실패했습니다.",
                name=label,
                source=f"surface_normal:{self.method}",
            )
        return GraspEstimate(
            grasp_ok=True,
            reason="",
            name=label,
            source=f"surface_normal:{self.method}",
            frame_id="base_link",
            position_m=self.point_m,
            quat_xyzw=self.quat_xyzw,
            approach_distance_m=float(approach_distance_m),
            width_m=round(float(width_m), 4),
            height_m=0.020,
            clearance_width_m=0.0,
            side_obstacle_m=0.0,
            grasp_z_override_m=self.point_m[2],
            score=round(float(self.score), 1),
        )


def _normalize(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    if n < 1e-9 or not np.isfinite(n):
        return None
    return v / n


def build_approach_quat(approach_axis: Sequence[float]) -> Tuple[float, float, float, float]:
    """단위 접근축 `+Z_tool = approach_axis`에 정렬되고 닫힘축 `+Y_tool`이 수평을 유지하는 쿼터니언."""
    z_ax = _normalize(np.asarray(approach_axis, dtype=np.float64).reshape(3))
    if z_ax is None:
        return (0.70711, 0.70711, 0.0, 0.0)
    if abs(float(z_ax[2])) > 0.995:
        y_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        y_ax = _normalize(np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), z_ax))
        if y_ax is None:
            y_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_ax = _normalize(np.cross(y_ax, z_ax))
    assert x_ax is not None
    R = np.column_stack([x_ax, y_ax, z_ax])
    q = Rotation.from_matrix(R).as_quat()
    return tuple(round(float(v), 6) for v in q)


def fit_plane_normal_ransac(
    pts_base: np.ndarray,
    *,
    camera_pos_base: Optional[Sequence[float]] = None,
    ref_point_base: Optional[Sequence[float]] = None,
    config: Optional[SurfaceNormalConfig] = None,
) -> SurfaceNormalResult:
    """3D 점군 패치에 RANSAC 평면 피팅 + PCA 최소 고유벡터 정밀화를 적용해 법선을 추정한다."""
    cfg = config or SurfaceNormalConfig()
    pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    n_pts = pts.shape[0]
    p_ref = np.asarray(ref_point_base, dtype=np.float64).reshape(3) if ref_point_base is not None else (
        np.median(pts, axis=0) if n_pts > 0 else np.zeros(3, dtype=np.float64)
    )

    cam_ray_to_cam: Optional[np.ndarray] = None
    if camera_pos_base is not None:
        p_cam = np.asarray(camera_pos_base, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(p_cam)):
            cam_ray_to_cam = _normalize(p_cam - p_ref)

    def _fallback_or_fail(reason: str, inlier_ratio: float = 0.0, rms_m: float = 0.0, num_in: int = 0) -> SurfaceNormalResult:
        if cfg.fallback_to_ray and cam_ray_to_cam is not None:
            appr = -cam_ray_to_cam
            return SurfaceNormalResult(
                ok=True,
                method="camera_ray_fallback",
                point_m=tuple(round(float(v), 5) for v in p_ref),
                normal_base=tuple(round(float(v), 6) for v in cam_ray_to_cam),
                approach_axis=tuple(round(float(v), 6) for v in appr),
                quat_xyzw=build_approach_quat(appr),
                inlier_ratio=round(inlier_ratio, 4),
                rms_error_m=round(rms_m, 6),
                num_patch_pts=n_pts,
                num_inliers=num_in,
                angle_vs_ray_deg=0.0,
                score=62.0,
                reason=f"평면 피팅 불안정으로 시선 벡터 폴백: {reason}",
            )
        return SurfaceNormalResult(
            ok=False,
            method="failed",
            point_m=tuple(round(float(v), 5) for v in p_ref),
            inlier_ratio=round(inlier_ratio, 4),
            rms_error_m=round(rms_m, 6),
            num_patch_pts=n_pts,
            num_inliers=num_in,
            reason=reason,
        )

    if n_pts < max(3, int(cfg.min_patch_pts)):
        return _fallback_or_fail(f"유효 평면 점군이 부족합니다 ({n_pts} < {cfg.min_patch_pts}).")

    # 결정적 시드 기반 RANSAC 평면 탐색 (돌출된 버튼 캡·모서리 이상치 배제)
    rng = np.random.default_rng(cfg.rng_seed)
    best_mask: Optional[np.ndarray] = None
    best_count = 0
    thresh = float(cfg.inlier_thresh_m)
    for _ in range(max(10, int(cfg.ransac_iterations))):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        n_cand = _normalize(np.cross(p1 - p0, p2 - p0))
        if n_cand is None:
            continue
        dists = np.abs((pts - p0[None, :]) @ n_cand)
        mask = dists <= thresh
        cnt = int(np.count_nonzero(mask))
        if cnt > best_count:
            best_count = cnt
            best_mask = mask

    if best_mask is None or best_count < 6:
        return _fallback_or_fail("유효한 평면 합의 집합을 찾지 못했습니다.")

    inliers = pts[best_mask]
    # PCA 최소 고유벡터로 평면 법선 정밀화
    centroid = inliers.mean(axis=0)
    centered = inliers - centroid[None, :]
    cov = (centered.T @ centered) / max(1.0, float(inliers.shape[0] - 1))
    _, eigvecs = np.linalg.eigh(cov)
    normal = _normalize(eigvecs[:, 0])
    if normal is None:
        return _fallback_or_fail("PCA 법선 벡터 정규화에 실패했습니다.")

    residuals = centered @ normal
    rms_m = float(np.sqrt(np.mean(residuals * residuals)))
    inlier_ratio = float(best_count) / float(n_pts)

    # 법선 부호 통일: 항상 카메라 방향(없으면 +Z 상향)을 향하도록 설정
    if cam_ray_to_cam is not None:
        if float(np.dot(normal, cam_ray_to_cam)) < 0.0:
            normal = -normal
    elif float(normal[2]) < 0.0:
        normal = -normal

    if inlier_ratio < float(cfg.min_inlier_ratio) or rms_m > float(cfg.max_rms_m):
        return _fallback_or_fail(
            f"평면 품질 미달 (inlier={inlier_ratio:.2f} < {cfg.min_inlier_ratio:.2f} 또는 rms={rms_m*1000:.2f}mm > {cfg.max_rms_m*1000:.2f}mm).",
            inlier_ratio=inlier_ratio,
            rms_m=rms_m,
            num_in=best_count,
        )

    appr = -normal
    angle_vs_ray = (
        float(math.degrees(math.acos(float(np.clip(np.dot(normal, cam_ray_to_cam), -1.0, 1.0)))))
        if cam_ray_to_cam is not None
        else 0.0
    )
    score = 70.0 + 20.0 * min(1.0, inlier_ratio) + 10.0 * max(0.0, 1.0 - rms_m / max(1e-6, cfg.max_rms_m))

    return SurfaceNormalResult(
        ok=True,
        method="ransac_pca",
        point_m=tuple(round(float(v), 5) for v in p_ref),
        normal_base=tuple(round(float(v), 6) for v in normal),
        approach_axis=tuple(round(float(v), 6) for v in appr),
        quat_xyzw=build_approach_quat(appr),
        inlier_ratio=round(inlier_ratio, 4),
        rms_error_m=round(rms_m, 6),
        num_patch_pts=n_pts,
        num_inliers=best_count,
        angle_vs_ray_deg=round(angle_vs_ray, 2),
        score=round(score, 1),
        reason="",
        inlier_mask=best_mask,
    )


def estimate_press_target_from_rgbd_click(
    depth_m: np.ndarray,
    u: int,
    v: int,
    intrinsics: Tuple[float, float, float, float],
    T_base_cam: np.ndarray,
    *,
    label: str = "button",
    config: Optional[SurfaceNormalConfig] = None,
) -> Tuple[GraspEstimate, SurfaceNormalResult]:
    """클릭한 픽셀 `(u, v)` 주변 RGB-D 깊이 패치에서 벽면/버튼 정면 법선 기반 `PRESS` 타깃을 추정한다."""
    cfg = config or SurfaceNormalConfig()
    bp = backproject_pixel_to_base(
        depth_m,
        int(u),
        int(v),
        intrinsics,
        T_base_cam,
        min_depth_m=cfg.min_depth_m,
        max_depth_m=cfg.max_depth_m,
    )
    if bp is None:
        res = SurfaceNormalResult(
            ok=False,
            method="failed",
            reason=f"클릭 픽셀({u},{v})의 유효 깊이 값이 없습니다.",
        )
        return res.to_grasp_estimate(label=label, width_m=cfg.default_button_width_m, approach_distance_m=cfg.default_approach_dist_m), res

    p_seed_base = bp[1]
    h, w = depth_m.shape[:2]
    r_px = max(10, int(cfg.roi_radius_px))
    st = max(1, int(cfg.stride))
    u0, u1 = max(0, int(u) - r_px), min(w, int(u) + r_px + 1)
    v0, v1 = max(0, int(v) - r_px), min(h, int(v) + r_px + 1)

    sub_d = depth_m[v0:v1:st, u0:u1:st]
    valid = np.isfinite(sub_d) & (sub_d >= cfg.min_depth_m) & (sub_d <= cfg.max_depth_m)
    if not bool(np.any(valid)):
        res = SurfaceNormalResult(ok=False, method="failed", point_m=tuple(float(x) for x in p_seed_base), reason="주변 깊이 패치가 비어 있습니다.")
        return res.to_grasp_estimate(label=label), res

    fx, fy, cx, cy = intrinsics
    us = np.arange(u0, u1, st, dtype=np.float64)[None, :]
    vs = np.arange(v0, v1, st, dtype=np.float64)[:, None]
    us_g, vs_g = np.broadcast_arrays(us, vs)
    z = sub_d[valid].astype(np.float64)
    x_c = (us_g[valid] - cx) * z / fx
    y_c = (vs_g[valid] - cy) * z / fy
    pts_cam = np.column_stack([x_c, y_c, z])
    T = np.asarray(T_base_cam, dtype=np.float64)
    pts_base = pts_cam @ T[:3, :3].T + T[:3, 3]

    # 클릭 지점 반경 patch_radius_m 내부의 벽면 + 버튼 점군만 선택
    dists = np.linalg.norm(pts_base - p_seed_base[None, :], axis=1)
    patch = pts_base[dists <= float(cfg.patch_radius_m)]
    cam_pos_base = tuple(float(x) for x in T[:3, 3])
    res = fit_plane_normal_ransac(
        patch,
        camera_pos_base=cam_pos_base,
        ref_point_base=p_seed_base,
        config=cfg,
    )
    est = res.to_grasp_estimate(
        label=label,
        width_m=cfg.default_button_width_m,
        approach_distance_m=cfg.default_approach_dist_m,
    )
    return est, res
