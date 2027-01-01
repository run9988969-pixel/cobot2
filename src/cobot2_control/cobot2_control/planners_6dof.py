"""클린시트 순수 6-DoF 파지 경로 플래너 (`planners_6dof.py`).

인지 계층에서 실제 7-링크 RG2 STL 충돌 검사를 이미 통과한 타깃(`collision_verified=True`)을 위해,
4-DoF 탁상 전제(`floor_z`, `support_z_mm`, `height_mm`, `side_mm`, 2D 회랑 `OBSTACLE_BLOCKED`) 없이
순수 `SE(3)` 파지 포즈와 물리 작업 영역(`bounds.min_z_mm` 안전 바닥 하한 포함)만으로 웨이포인트를 생성한다.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .m0609_arm import (
    grasp_quat_to_doosan_zyz,
    pose_matrix,
)

TOPDOWN_COS_THRESH = 0.94
from .rg2_gripper import MAX_WIDTH_MM
from .task_types import (
    Constraints,
    ExecutionJitter,
    GraspTarget,
    TaskExecutionError,
    ZoneConfig,
)

MIN_WIDTH_MM = 0.0


def _clamp_ray_to_bounds(
    origin: np.ndarray,
    direction: np.ndarray,
    dist: float,
    bounds,
    pad_mm: float = 5.0,
) -> np.ndarray:
    d_norm = float(np.linalg.norm(direction))
    if d_norm < 1e-9:
        return np.asarray(origin, dtype=np.float64)
    u = np.asarray(direction, dtype=np.float64) / d_norm
    lo = np.array([bounds.area_x_mm[0] + pad_mm, bounds.area_y_mm[0] + pad_mm, bounds.min_z_mm], dtype=np.float64)
    hi = np.array([bounds.area_x_mm[1] - pad_mm, bounds.area_y_mm[1] - pad_mm, bounds.max_z_mm], dtype=np.float64)
    t_max = float(dist)
    for i in range(3):
        if u[i] > 1e-9:
            t_max = min(t_max, max(0.0, (hi[i] - float(origin[i])) / float(u[i])))
        elif u[i] < -1e-9:
            t_max = min(t_max, max(0.0, (lo[i] - float(origin[i])) / float(u[i])))
    return np.asarray(origin, dtype=np.float64) + t_max * u


def compute_pick_plan_6dof(
    target: GraspTarget,
    cur_pose: Sequence[float],
    zone_config: ZoneConfig,
    constraints: Constraints,
    *,
    hand_eye_matrix: Optional[np.ndarray] = None,
    jitter: Optional[ExecutionJitter] = None,
) -> Dict[str, Any]:
    """STL 충돌 검증 완료(`collision_verified=True`) 6-DoF 타깃의 실행 웨이포인트 계획."""
    del jitter  # STL 검증된 6-DoF 포즈는 무분별한 임의 오프셋으로 충돌 경계를 깨지 않음
    if not target.grasp_ok:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"파지 불가 타깃입니다: {target.reason or 'grasp_ok=False'}",
        )

    if target.base_mm is not None:
        spot = np.asarray(target.base_mm[:3], dtype=np.float64)
    elif target.camera_mm is not None:
        if hand_eye_matrix is None:
            raise TaskExecutionError(
                "CALIBRATION_MISSING",
                "camera_mm만 주어졌으나 Hand-Eye 행렬(T_gripper2camera.npy)을 찾을 수 없습니다.",
            )
        tool = pose_matrix(cur_pose)
        spot = (tool @ hand_eye_matrix @ np.append(target.camera_mm[:3], 1.0))[:3]
    else:
        raise TaskExecutionError(
            "INVALID_TARGET",
            "GraspTarget에 base_mm 또는 camera_mm 좌표가 필요합니다.",
        )

    width = float(target.width_mm)
    max_w = min(MAX_WIDTH_MM, float(zone_config.max_grasp_width_mm))
    if not (5.0 < width < max_w):
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"파지 가능한 폭 범위를 벗어났습니다 (width={width:.1f} mm, 허용 5~{max_w:.1f} mm).",
        )

    bounds = constraints.workspace_bounds or zone_config.bounds
    x, y = float(spot[0]), float(spot[1])
    # 인지 6-DoF가 산출한 절대 파지 중심 Z만 사용 (물리 바닥 안전 하한 bounds.min_z_mm만 유지)
    raw_z = float(target.grasp_z_mm) if target.grasp_z_mm is not None else float(spot[2])
    grip_z = max(raw_z, bounds.min_z_mm)

    if not bounds.contains_xyz(x, y, grip_z):
        viol = bounds.describe_violation(x, y, grip_z)
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"파지 목표 좌표가 작업 영역 밖입니다: X={x:.1f}, Y={y:.1f}, Z={grip_z:.1f} ({viol})",
        )

    if target.quat_xyzw is None or len(target.quat_xyzw) != 4:
        raise TaskExecutionError(
            "INVALID_TARGET",
            "collision_verified=True 타깃에는 6-DoF quat_xyzw가 필요합니다.",
        )
    quat = [float(v) for v in target.quat_xyzw]
    R_grasp = Rotation.from_quat(quat).as_matrix()
    turn = grasp_quat_to_doosan_zyz(quat, cur_pose[3:6], symmetric_jaw=True)
    approach_axis = R_grasp[:, 2]
    is_topdown = abs(float(approach_axis[2])) >= TOPDOWN_COS_THRESH

    clearance = float(constraints.approach_clearance_mm)
    eff_appr_dist = max(clearance, float(target.approach_distance_mm))
    grip_xyz = np.array([x, y, grip_z], dtype=np.float64)
    pre_xyz = _clamp_ray_to_bounds(grip_xyz, -approach_axis, eff_appr_dist, bounds, pad_mm=5.0)
    if is_topdown:
        pull_out_pose: Optional[List[float]] = None
        lift_z = min(max(grip_z + float(constraints.lift_mm), float(pre_xyz[2])), bounds.max_z_mm)
        lift_xyz = np.array([x, y, lift_z], dtype=np.float64)
    else:
        pull_out_dist = max(eff_appr_dist, float(constraints.lift_mm))
        po_xyz = _clamp_ray_to_bounds(grip_xyz, -approach_axis, pull_out_dist, bounds, pad_mm=5.0)
        pull_out_pose = [float(po_xyz[0]), float(po_xyz[1]), float(po_xyz[2])] + turn
        lift_z = min(max(float(po_xyz[2]), grip_z + float(constraints.lift_mm)), bounds.max_z_mm)
        lift_xyz = np.array([float(po_xyz[0]), float(po_xyz[1]), lift_z], dtype=np.float64)

    above_z = float(pre_xyz[2])
    travel_z = min(max(float(cur_pose[2]), above_z), bounds.max_z_mm)

    if float(target.open_width_mm) > 0.0:
        open_width = max(MIN_WIDTH_MM, min(max_w, float(target.open_width_mm)))
    else:
        open_width = max(width + 8.0, min(max_w, max(25.0, width + 22.0)))

    return {
        "spot_mm": [x, y, float(spot[2])],
        "tip_above_table_mm": max(0.0, grip_z - bounds.min_z_mm),
        "approach_axis": [float(v) for v in approach_axis],
        "is_topdown": bool(is_topdown),
        "collision_verified": True,
        "up": [float(cur_pose[0]), float(cur_pose[1]), travel_z, float(cur_pose[3]), float(cur_pose[4]), float(cur_pose[5])],
        "over": [float(pre_xyz[0]), float(pre_xyz[1]), travel_z] + turn,
        "dart_above": None,
        "above": [float(pre_xyz[0]), float(pre_xyz[1]), float(pre_xyz[2])] + turn,
        "grip": [x, y, grip_z] + turn,
        "pull_out": pull_out_pose,
        "lift": [float(lift_xyz[0]), float(lift_xyz[1]), float(lift_xyz[2])] + turn,
        "open_width_mm": open_width,
        "transit_width_mm": float(constraints.transit_gripper_width_mm),
    }
