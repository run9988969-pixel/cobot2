"""트레이 슬롯 관리, 수평 유지 보정, 최소 개방 폭 및 파지/적재 경로 플래너."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .m0609_arm import grasp_quat_to_doosan_zyz, pose_matrix
from .rg2_gripper import MAX_WIDTH_MM
from .task_types import (
    Constraints,
    ExecutionJitter,
    GraspTarget,
    TaskExecutionError,
    ZoneConfig,
)


class TidySlotManager:
    """정리 트레이(`tidy_tray`) 슬롯 점유 상태를 관리합니다."""

    def __init__(self, slots: Sequence[Sequence[float]]):
        self._slots: List[List[float]] = [[float(v) for v in s[:6]] for s in slots]
        self._occupied: List[Optional[str]] = [None] * len(self._slots)

    @property
    def capacity(self) -> int:
        return len(self._slots)

    def available_indices(self) -> List[int]:
        return [i for i, occ in enumerate(self._occupied) if occ is None]

    def acquire(self, item_name: str = "object", slot_index: Optional[int] = None) -> Tuple[int, List[float]]:
        if not self._slots:
            raise TaskExecutionError(
                "NO_TIDY_SLOTS",
                "config/zones.yaml에 tidy_tray 슬롯이 정의되어 있지 않습니다.",
            )
        if slot_index is not None:
            idx = int(slot_index)
            if not (0 <= idx < len(self._slots)):
                raise TaskExecutionError(
                    "INVALID_SLOT", f"유효하지 않은 정리 슬롯 인덱스입니다: {idx}"
                )
            if self._occupied[idx] is not None:
                raise TaskExecutionError(
                    "SLOT_OCCUPIED",
                    f"정리 슬롯 {idx}번은 이미 '{self._occupied[idx]}'(으)로 차 있습니다.",
                )
            return idx, list(self._slots[idx])

        for idx, occ in enumerate(self._occupied):
            if occ is None:
                return idx, list(self._slots[idx])
        raise TaskExecutionError(
            "TRAY_FULL",
            "정리 트레이의 모든 슬롯이 가득 찼습니다.",
            recovery_hint="트레이를 비우거나 슬롯 상태를 초기화하세요.",
        )

    def mark_occupied(self, idx: int, item_name: str) -> None:
        if 0 <= idx < len(self._occupied):
            self._occupied[idx] = str(item_name)

    def release(self, idx: int) -> None:
        if 0 <= idx < len(self._occupied):
            self._occupied[idx] = None

    def reset(self) -> None:
        self._occupied = [None] * len(self._slots)

    def snapshot(self) -> List[Optional[str]]:
        return list(self._occupied)


# ---------------------------------------------------------------------------
# 기하 / 계획 계산 헬퍼 (순수 파이썬)
# ---------------------------------------------------------------------------

# 수직/근수직(기울기 ~20° 이하, cos(20°)≈0.94) 단일 기준 임계값 — PICK/keep_level/PLACE 공통 원본
TOPDOWN_COS_THRESH = 0.94


def apply_keep_level_pose(
    target_pose: Sequence[float],
    cur_pose: Sequence[float],
    delivery_yaw_offset_deg: float = 0.0,
) -> List[float]:
    """`keep_level=True`일 때 파지된 물체의 상향축이 기울어지지 않도록 자세를 유지합니다.

    불변식:
      - 수직/근수직 파지(`|R_cur[2, 2]| >= TOPDOWN_COS_THRESH`): 툴 Z축을 수직 아래(`ry=180.0°`)로 고정하고 Z 회전만 허용.
      - 측면/기울어진 6-DoF 파지(`|R_cur[2, 2]| < TOPDOWN_COS_THRESH`): `ry=180°`로 강제하면 컵 등 용기가 눕혀지므로,
        현재 자세(`R_cur`)의 기울기를 보존한 채 베이스 Z축 둘레(`delivery_yaw_offset_deg`)로만 회전.
    """
    out = [float(v) for v in target_pose[:6]]
    R_cur = Rotation.from_euler("ZYZ", [float(v) for v in cur_pose[3:6]], degrees=True).as_matrix()
    if abs(float(R_cur[2, 2])) < TOPDOWN_COS_THRESH:
        R_keep = Rotation.from_euler("z", float(delivery_yaw_offset_deg), degrees=True).as_matrix() @ R_cur
        zyz = Rotation.from_matrix(R_keep).as_euler("ZYZ", degrees=True)
        out[3], out[4], out[5] = float(zyz[0]), float(zyz[1]), float(zyz[2])
        return out
    out[3] = float(cur_pose[3])
    out[4] = 180.0
    out[5] = float(cur_pose[5]) + float(delivery_yaw_offset_deg)
    return out


def compute_minimal_open_width_mm(
    width_mm: float,
    clearance_width_mm: float = 0.0,
    *,
    margin_per_side_mm: float = 11.0,
    min_margin_per_side_mm: float = 4.0,
    pad_thickness_per_side_mm: float = 9.0,
    min_open_mm: float = 25.0,
    max_open_mm: float = MAX_WIDTH_MM,
) -> Tuple[float, bool]:
    """Compute minimal safe pre-grasp opening width [mm], clamped by neighbor corridor clearance.

    Returns `(open_width_mm, corridor_blocked)`.
    """
    w = max(5.0, float(width_mm))
    req_min = w + 2.0 * float(min_margin_per_side_mm)
    desired = max(float(min_open_mm), w + 2.0 * float(margin_per_side_mm))
    if clearance_width_mm > 0.0:
        w_cap = min(float(max_open_mm), float(clearance_width_mm) - 2.0 * float(pad_thickness_per_side_mm))
    else:
        w_cap = float(max_open_mm)
    if w_cap < req_min:
        return round(max(0.0, w_cap), 1), True
    return round(min(max(desired, req_min), w_cap), 1), False


def _clamp_ray_to_bounds(
    origin: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    bounds,
    *,
    pad_mm: float = 5.0,
) -> np.ndarray:
    """`origin + t * direction` (`0 <= t <= max_dist`) 반직선을 작업 영역 내부로 유지합니다.

    축별 개별 clamp는 비수직 접근/인출 벡터의 방향을 왜곡하므로,
    가장 먼저 닿는 경계 비율 `t_max`를 계산해 직선 방향 불변식을 보존합니다.
    """
    d = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n < 1e-9 or max_dist <= 0.0:
        return np.asarray(origin, dtype=np.float64).copy()
    u = d / n
    lo = np.array([bounds.area_x_mm[0] + pad_mm, bounds.area_y_mm[0] + pad_mm, bounds.min_z_mm], dtype=np.float64)
    hi = np.array([bounds.area_x_mm[1] - pad_mm, bounds.area_y_mm[1] - pad_mm, bounds.max_z_mm], dtype=np.float64)
    t_max = float(max_dist)
    for i in range(3):
        if u[i] > 1e-9:
            t_max = min(t_max, max(0.0, (hi[i] - float(origin[i])) / float(u[i])))
        elif u[i] < -1e-9:
            t_max = min(t_max, max(0.0, (lo[i] - float(origin[i])) / float(u[i])))
    return np.asarray(origin, dtype=np.float64) + t_max * u


def compute_pick_plan(
    target: GraspTarget,
    cur_pose: Sequence[float],
    zone_config: ZoneConfig,
    constraints: Constraints,
    *,
    hand_eye_matrix: Optional[np.ndarray] = None,
    jitter: Optional[ExecutionJitter] = None,
    verify_table_z: bool = False,
) -> Dict[str, Any]:
    """`GraspTarget`으로부터 안전 검증된 파지 웨이포인트 계획을 산출합니다."""
    if not target.grasp_ok:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"파지 불가 타깃입니다: {target.reason or 'grasp_ok=False'}",
        )

    # 3D STL 충돌 검증이 끝난 순수 6-DoF 타깃은 4-DoF 탁상/2D 회랑 가드를 타지 않고 전용 플래너로 위임
    if bool(getattr(target, "collision_verified", False)):
        from .planners_6dof import compute_pick_plan_6dof

        return compute_pick_plan_6dof(
            target,
            cur_pose,
            zone_config,
            constraints,
            hand_eye_matrix=hand_eye_matrix,
            jitter=jitter,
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

    height = float(target.height_mm)
    width = float(target.width_mm)
    side_mm = float(target.side_mm)
    floor_z = float(zone_config.floor_z_mm)

    if verify_table_z:
        table_z = float(spot[2]) - height
        longer = floor_z - table_z
        if not (-15.0 < longer < 70.0):
            raise TaskExecutionError(
                "FLOOR_Z_MISMATCH",
                f"FLOOR_Z({floor_z:.1f})가 카메라 기준 작업대 높이({table_z:.1f})와 크게 다릅니다.",
            )

    if height < zone_config.min_object_height_mm:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"물체가 너무 낮아 안전 파지가 어렵습니다 (height={height:.1f} mm < {zone_config.min_object_height_mm:.1f} mm).",
        )
    if not (5.0 < width < zone_config.max_grasp_width_mm):
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"파지 가능한 폭 범위를 벗어났습니다 (width={width:.1f} mm, 허용 5~{zone_config.max_grasp_width_mm:.1f} mm).",
        )

    eff_grip_depth = (
        float(constraints.grip_depth_mm)
        if constraints.grip_depth_mm is not None
        else float(zone_config.grip_depth_mm)
    )
    bounds = constraints.workspace_bounds or zone_config.bounds
    x, y = float(spot[0]), float(spot[1])
    # 박스·받침대 위 물체(`spot[2] - height > floor_z`)의 충돌을 막기 위해 지지면 기준 높이를 반영
    support_z_mm = max(floor_z, float(spot[2]) - height)
    if target.grasp_z_mm is not None:
        # `target.grasp_z_mm`는 base_link 절대 Z 계약 (지지면 + floor_gap_mm 이상 보장, 이중 합산 방지)
        grip_z = max(float(target.grasp_z_mm), support_z_mm + zone_config.floor_gap_mm, bounds.min_z_mm)
        tip_above_table = max(grip_z - support_z_mm, zone_config.floor_gap_mm)
    else:
        tip_above_table = max(height - eff_grip_depth, zone_config.floor_gap_mm)
        grip_z = max(support_z_mm + tip_above_table, bounds.min_z_mm)
    if side_mm > tip_above_table - 3.0 and side_mm > 5.0:
        raise TaskExecutionError(
            "OBSTACLE_BLOCKED",
            f"손가락 진입 경로에 인접 장애물이 감지되었습니다 (side_mm={side_mm:.1f} mm).",
        )

    # 실행 시점 다양화(Jitter / DART 복구 궤적): 사후 노이즈 대신 실제 실행 웨이포인트에 적용
    clearance = float(constraints.approach_clearance_mm)
    dart_dx = 0.0
    dart_dy = 0.0
    if jitter is not None and jitter.enabled:
        rng = random.Random(jitter.seed)
        if jitter.approach_clearance_delta_mm > 0.0:
            clearance = max(
                30.0,
                clearance + rng.uniform(-jitter.approach_clearance_delta_mm, jitter.approach_clearance_delta_mm),
            )
        if jitter.dart_offset_xy_mm > 0.0:
            dart_dx = rng.uniform(-jitter.dart_offset_xy_mm, jitter.dart_offset_xy_mm)
            dart_dy = rng.uniform(-jitter.dart_offset_xy_mm, jitter.dart_offset_xy_mm)

    top_z_mm = max(floor_z + height, float(spot[2]))
    above_z = min(top_z_mm + clearance, bounds.max_z_mm)
    lift_z = min(max(grip_z + float(constraints.lift_mm), above_z), bounds.max_z_mm)
    travel_z = min(max(float(cur_pose[2]), above_z), bounds.max_z_mm)

    if not bounds.contains_xyz(x, y, grip_z):
        viol = bounds.describe_violation(x, y, grip_z)
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"파지 목표 좌표가 작업 영역 밖입니다: X={x:.1f}, Y={y:.1f}, Z={grip_z:.1f} ({viol})",
        )

    # 6-DoF 파지 회전 행렬 (+Z = approach, +Y = closing) -> 절대 Doosan ZYZ 변환
    if target.quat_xyzw is not None and len(target.quat_xyzw) == 4:
        quat = [float(v) for v in target.quat_xyzw]
        R_grasp = Rotation.from_quat(quat).as_matrix()
    else:
        yr = math.radians(float(target.angle_deg))
        y_ax = np.array([math.cos(yr), math.sin(yr), 0.0], dtype=np.float64)
        z_ax = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        x_ax = np.cross(y_ax, z_ax)
        R_grasp = np.column_stack([x_ax, y_ax, z_ax])
        quat = [float(v) for v in Rotation.from_matrix(R_grasp).as_quat()]

    turn = grasp_quat_to_doosan_zyz(quat, cur_pose[3:6], symmetric_jaw=True)
    approach_axis = R_grasp[:, 2]
    # 수직 상방 근사(기울기 ~20° 이하)는 기존 4-DoF 경로와 호환, 비수직(6-DoF)은 MoveJ 사전 정렬 + pull-out 사용
    is_topdown = abs(float(approach_axis[2])) >= TOPDOWN_COS_THRESH

    # 6-DoF pre-grasp = p_grasp - approach_dist * approach_axis
    grip_xyz = np.array([x, y, grip_z], dtype=np.float64)
    eff_appr_dist = max(clearance, float(target.approach_distance_mm))
    if is_topdown:
        pre_xyz = grip_xyz - eff_appr_dist * approach_axis
        if float(approach_axis[2]) < -0.7:
            pre_xyz[2] = max(float(pre_xyz[2]), top_z_mm + min(clearance, 100.0))
        pre_xyz[0] = max(bounds.area_x_mm[0] + 5.0, min(bounds.area_x_mm[1] - 5.0, float(pre_xyz[0])))
        pre_xyz[1] = max(bounds.area_y_mm[0] + 5.0, min(bounds.area_y_mm[1] - 5.0, float(pre_xyz[1])))
        pre_xyz[2] = max(bounds.min_z_mm, min(bounds.max_z_mm, float(pre_xyz[2])))
        pull_out_pose: Optional[List[float]] = None
        lift_xyz = np.array([x, y, lift_z], dtype=np.float64)
    else:
        # 비수직 6-DoF 접근/인출: 경계에서도 접근축 방향을 왜곡하지 않도록 반직선 상에서 clamp
        pre_xyz = _clamp_ray_to_bounds(grip_xyz, -approach_axis, eff_appr_dist, bounds, pad_mm=5.0)
        pull_out_dist = max(eff_appr_dist, float(constraints.lift_mm))
        po_xyz = _clamp_ray_to_bounds(grip_xyz, -approach_axis, pull_out_dist, bounds, pad_mm=5.0)
        pull_out_pose = [float(po_xyz[0]), float(po_xyz[1]), float(po_xyz[2])] + turn
        # 자유 공간으로 pull-out 완료 후 해당 XY에서 안전 이동 높이까지 수직 상승
        lift_z_6d = min(max(float(po_xyz[2]), grip_z + float(constraints.lift_mm), top_z_mm + clearance), bounds.max_z_mm)
        lift_xyz = np.array([float(po_xyz[0]), float(po_xyz[1]), lift_z_6d], dtype=np.float64)

    above_z = float(pre_xyz[2])
    travel_z = min(max(float(cur_pose[2]), above_z), bounds.max_z_mm)

    # DART 오프셋 경유점이 작업 영역 안에 들어올 때만 활성화
    dart_pose = None
    if (abs(dart_dx) > 1e-3 or abs(dart_dy) > 1e-3) and bounds.contains_xyz(pre_xyz[0] + dart_dx, pre_xyz[1] + dart_dy, above_z):
        dart_pose = [float(pre_xyz[0]) + dart_dx, float(pre_xyz[1]) + dart_dy, above_z] + turn

    # Pre-grasp 최소 안전 벌림 폭 (장애물 회랑 clearance_width_mm 클램핑)
    open_width, corridor_blocked = compute_minimal_open_width_mm(
        width,
        float(target.clearance_width_mm),
        margin_per_side_mm=float(constraints.finger_margin_per_side_mm),
        max_open_mm=min(MAX_WIDTH_MM, float(zone_config.max_grasp_width_mm)),
    )
    if corridor_blocked:
        raise TaskExecutionError(
            "OBSTACLE_BLOCKED",
            f"인접 장애물 회랑({target.clearance_width_mm:.1f} mm)이 물체 폭({width:.1f} mm) 대비 좁아 개방 불가합니다.",
        )

    return {
        "spot_mm": [x, y, float(spot[2])],
        "tip_above_table_mm": tip_above_table,
        "approach_axis": [float(v) for v in approach_axis],
        "is_topdown": bool(is_topdown),
        "up": [float(cur_pose[0]), float(cur_pose[1]), travel_z, float(cur_pose[3]), float(cur_pose[4]), float(cur_pose[5])],
        "over": [float(pre_xyz[0]), float(pre_xyz[1]), travel_z] + turn,
        "dart_above": dart_pose,
        "above": [float(pre_xyz[0]), float(pre_xyz[1]), float(pre_xyz[2])] + turn,
        "grip": [x, y, grip_z] + turn,
        "pull_out": pull_out_pose,
        "lift": [float(lift_xyz[0]), float(lift_xyz[1]), float(lift_xyz[2])] + turn,
        "open_width_mm": open_width,
        "transit_width_mm": float(constraints.transit_gripper_width_mm),
    }


def compute_place_plan(
    dest_pose: Sequence[float],
    cur_pose: Sequence[float],
    zone_config: ZoneConfig,
    constraints: Constraints,
    *,
    tip_above_table_mm: float,
    pick_is_topdown: bool = True,
    pick_ori_zyz: Optional[Sequence[float]] = None,
    retreat_pull_out_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """파지된 물체 자세(`T_obj_tcp`)를 보존하는 6-DoF 배치(`PLACE_AT` / `PLACE_ON_OBJECT`) 계획 계산.

    - 수직/근수직 파지(`is_topdown=True`): 기존 `dest_pose` 자세 유지, 해제 후 수직 `+Z` 후퇴(`pull_out=None`).
    - 측면/비수직 6-DoF 파지(`is_topdown=False`): 정적 구역의 `pitch=180°` 강제 덮어쓰기를 막고
      파지 자세의 기울기를 유지한 채 수평(`-Z`) 하강·해제 후, `-approach_axis` 직선 인출(`pull_out`)을 거쳐
      자유 공간에서 안전 상공(`retreat`)으로 상승합니다.
    """
    bounds = constraints.workspace_bounds or zone_config.bounds
    safe_floor_z = max(
        float(zone_config.floor_z_mm)
        + max(float(tip_above_table_mm), float(zone_config.floor_gap_mm)),
        float(bounds.min_z_mm),
    )
    place_pose = [float(v) for v in dest_pose[:6]]
    if place_pose[2] < safe_floor_z:
        place_pose[2] = safe_floor_z
    if not bounds.contains_xyz(place_pose[0], place_pose[1], place_pose[2]):
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"배치 목적지가 작업 영역 밖입니다: ({place_pose[0]:.1f}, {place_pose[1]:.1f}, {place_pose[2]:.1f})",
        )

    # 파지 시점의 비수직 자세 보존(정적 zone의 [0, 180, 0] 덮어쓰기 방지)
    ref_ori = list(pick_ori_zyz) if (pick_ori_zyz is not None and len(pick_ori_zyz) == 3) else list(cur_pose[3:6])
    ref_pose = [float(cur_pose[0]), float(cur_pose[1]), float(cur_pose[2]), float(ref_ori[0]), float(ref_ori[1]), float(ref_ori[2])]
    R_ref = Rotation.from_euler("ZYZ", [float(v) for v in ref_ori], degrees=True).as_matrix()
    is_non_topdown_held = (not bool(pick_is_topdown)) or (
        bool(constraints.keep_level) and abs(float(R_ref[2, 2])) < TOPDOWN_COS_THRESH
    )
    if is_non_topdown_held:
        preserved = apply_keep_level_pose(
            place_pose,
            ref_pose,
            delivery_yaw_offset_deg=float(constraints.delivery_yaw_offset_deg),
        )
        place_pose[3], place_pose[4], place_pose[5] = preserved[3], preserved[4], preserved[5]

    R_place = Rotation.from_euler("ZYZ", place_pose[3:6], degrees=True).as_matrix()
    place_appr = R_place[:, 2]  # 불변식: R_LINK6_TO_RG2[:, 2] == [0, 0, 1]
    is_topdown_place = abs(float(place_appr[2])) >= TOPDOWN_COS_THRESH

    above_z = min(place_pose[2] + float(constraints.approach_clearance_mm), float(bounds.max_z_mm))
    above_pose = [place_pose[0], place_pose[1], above_z, place_pose[3], place_pose[4], place_pose[5]]

    if is_topdown_place:
        pull_out_pose: Optional[List[float]] = None
        retreat_pose = list(above_pose)
    else:
        po_dist = (
            float(retreat_pull_out_mm)
            if retreat_pull_out_mm is not None and float(retreat_pull_out_mm) > 0.0
            else float(constraints.approach_clearance_mm)
        )
        po_xyz = _clamp_ray_to_bounds(
            np.asarray(place_pose[:3], dtype=np.float64),
            -place_appr,
            po_dist,
            bounds,
            pad_mm=5.0,
        )
        pull_out_pose = [float(po_xyz[0]), float(po_xyz[1]), float(po_xyz[2]), place_pose[3], place_pose[4], place_pose[5]]
        retreat_z = min(max(float(po_xyz[2]), above_z), float(bounds.max_z_mm))
        retreat_pose = [float(po_xyz[0]), float(po_xyz[1]), retreat_z, place_pose[3], place_pose[4], place_pose[5]]

    return {
        "is_topdown": bool(is_topdown_place),
        "approach_axis": [float(v) for v in place_appr],
        "above": above_pose,
        "place": place_pose,
        "pull_out": pull_out_pose,
        "retreat": retreat_pose,
    }


def compute_place_on_object_pose(
    held_target: GraspTarget,
    secondary_target: GraspTarget,
    cur_pose: Sequence[float],
    zone_config: ZoneConfig,
    constraints: Constraints,
    *,
    tip_above_table_mm: float,
    hand_eye_matrix: Optional[np.ndarray] = None,
) -> List[float]:
    """2차 대상 물체 상면 위에 들고 있는 물체를 올려놓기 위한 6D 목표 포즈 계산."""
    if not secondary_target.grasp_ok:
        raise TaskExecutionError(
            "INVALID_TARGET",
            f"2차 배치 대상이 유효하지 않습니다: {secondary_target.reason or 'grasp_ok=False'}",
        )
    if secondary_target.base_mm is not None:
        spot = np.asarray(secondary_target.base_mm[:3], dtype=np.float64)
    elif secondary_target.camera_mm is not None:
        if hand_eye_matrix is None:
            raise TaskExecutionError(
                "CALIBRATION_MISSING",
                "secondary_target에 camera_mm만 주어졌으나 Hand-Eye 행렬이 없습니다.",
            )
        tool = pose_matrix(cur_pose)
        spot = (tool @ hand_eye_matrix @ np.append(secondary_target.camera_mm[:3], 1.0))[:3]
    else:
        raise TaskExecutionError(
            "INVALID_TARGET",
            "secondary_target에 base_mm 또는 camera_mm 좌표가 필요합니다.",
        )

    bounds = constraints.workspace_bounds or zone_config.bounds
    z_top = float(zone_config.floor_z_mm) + float(secondary_target.height_mm)
    # 불변식: 파지 시 물체 바닥은 TCP보다 `tip_above_table_mm` 아래에 위치하므로
    #        2차 물체 상면 `z_top`에 바닥이 닿을 때 TCP Z = z_top + tip_above_table_mm
    z_place = max(
        z_top + max(float(tip_above_table_mm), float(zone_config.floor_gap_mm)),
        bounds.min_z_mm,
    )
    if not bounds.contains_xyz(float(spot[0]), float(spot[1]), z_place):
        raise TaskExecutionError(
            "OUT_OF_WORKSPACE",
            f"2차 물체 상면 배치 좌표가 작업 영역 밖입니다: X={spot[0]:.1f}, Y={spot[1]:.1f}, Z={z_place:.1f}",
        )
    base_pose = [float(spot[0]), float(spot[1]), z_place, 0.0, 180.0, 0.0]
    return apply_keep_level_pose(
        base_pose,
        cur_pose,
        delivery_yaw_offset_deg=float(constraints.delivery_yaw_offset_deg),
    )
