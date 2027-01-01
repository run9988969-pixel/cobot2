"""6-DoF 파지 추정 데이터 모델, 쿼터니언 변환 및 ROS 2 메시지 변환 유틸 (REP-103 SI 단위)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .pca_2d import build_topdown_rotation, normalize_pi_yaw


DEFAULT_APPROACH_DIST_M = 0.12
DEFAULT_MAX_OPEN_M = 0.095
DEFAULT_MIN_OPEN_M = 0.025


@dataclass
class GraspEstimate:
    """Canonical 6-DoF grasp representation (SI meters + quaternion in `base_link`).

    Orientation convention (`quat_xyzw` -> `R_base_grasp`):
      +Z = approach direction (pointing along finger tips toward the object)
      +Y = closing axis (line connecting left and right finger pads)
      +X = Y x Z
    """

    grasp_ok: bool = False
    reason: str = ""
    name: str = "object"
    source: str = "rgbd_pca2d"
    frame_id: str = "base_link"
    stamp_s: float = field(default_factory=time.time)
    position_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # object top/reference XYZ in base_link [m]
    quat_xyzw: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)  # top-down yaw=0 default
    approach_distance_m: float = DEFAULT_APPROACH_DIST_M
    width_m: float = 0.0
    height_m: float = 0.0
    clearance_width_m: float = 0.0  # <= 0 means unconstrained within max gripper opening
    side_obstacle_m: float = 0.0
    grasp_z_override_m: Optional[float] = None
    score: float = 0.0
    recommended_force_n: float = 0.0
    collision_verified: bool = False  # True이면 인지 3D STL 충돌 검증 완료 (제어 4-DoF 2D 회랑 차단 우회)
    open_width_m: float = 0.0         # collision_verified=True일 때 STL 검증된 개방 폭 [m]

    @property
    def rotation_matrix(self) -> np.ndarray:
        return Rotation.from_quat(list(self.quat_xyzw)).as_matrix()

    @property
    def approach_axis(self) -> np.ndarray:
        return self.rotation_matrix[:, 2]

    @property
    def closing_axis(self) -> np.ndarray:
        return self.rotation_matrix[:, 1]

    @property
    def yaw_deg(self) -> float:
        return yaw_deg_from_quat(self.quat_xyzw)


@dataclass
class RefineDiagnostics:
    """Internal Python-level telemetry from 2-step close-range refinement for visualization & Before/After archives."""

    filter_method: str                                 # "urdf_mesh" | "z_slice"
    pts_roi_all_base: np.ndarray                       # (M, 3) all ROI points above floor
    removed_self_base: np.ndarray                      # (R, 3) points masked out by self-filter
    target_obj_base: np.ndarray                        # (T, 3) preserved target object points
    neighbor_obs_base: np.ndarray                      # (N, 3) neighbor obstacle points
    z_upper_excl_m: float                              # reference Z-slice threshold (for visual comparison)
    floor_z_m: float
    padding_m: float
    per_link_removed: Dict[str, int] = field(default_factory=dict)
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)


@dataclass
class RefineOutcome:
    success: bool
    error_code: str = ""
    message: str = ""
    refined: Optional[GraspEstimate] = None
    center_shift_m: float = 0.0
    yaw_shift_deg: float = 0.0
    width_delta_m: float = 0.0
    recommended_open_width_m: float = 0.0
    diagnostics: Optional[RefineDiagnostics] = None


def build_topdown_grasp_quat(yaw_deg: float) -> Tuple[float, float, float, float]:
    """Return quaternion `[qx, qy, qz, qw]` for a top-down grasp with closing axis at `yaw_deg` in `base_link` XY."""
    R = build_topdown_rotation(math.radians(float(yaw_deg)), convention="doosan_z")
    q = Rotation.from_matrix(R).as_quat()
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def build_6dof_grasp_quat(
    tilt_deg: float,
    azimuth_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Build 6-DoF grasp quaternion `[qx, qy, qz, qw]` in `base_link` (`+Z` = approach, `+Y` = finger closing).

    - `tilt_deg = 0`   -> pure vertical top-down grasp (`approach = [0, 0, -1]`, `roll_deg` = closing yaw).
    - `tilt_deg = 90`  -> horizontal side grasp approaching along `[cos(azimuth), sin(azimuth), 0]`,
                          with `roll_deg = 0` keeping fingers horizontal (parallel to tabletop).
    """
    tilt_c = max(0.0, min(90.0, float(tilt_deg)))
    if tilt_c < 1e-3:
        return build_topdown_grasp_quat(float(roll_deg))
    tr = math.radians(tilt_c)
    ar = math.radians(float(azimuth_deg))
    z_appr = np.array(
        [math.sin(tr) * math.cos(ar), math.sin(tr) * math.sin(ar), -math.cos(tr)],
        dtype=np.float64,
    )
    z_appr /= max(1e-9, float(np.linalg.norm(z_appr)))
    # Base horizontal finger-closing direction perpendicular to approach (keeps jaws level with table at roll=0)
    y_horiz = np.array([-math.sin(ar), math.cos(ar), 0.0], dtype=np.float64)
    x_orth = np.cross(y_horiz, z_appr)
    x_orth /= max(1e-9, float(np.linalg.norm(x_orth)))
    y_horiz = np.cross(z_appr, x_orth)
    R0 = np.column_stack([x_orth, y_horiz, z_appr])
    if abs(float(roll_deg)) > 1e-4:
        R_spin = Rotation.from_rotvec(math.radians(float(roll_deg)) * z_appr).as_matrix()
        R0 = R_spin @ R0
    q = Rotation.from_matrix(R0).as_quat()
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def decompose_6dof_grasp_quat(quat_xyzw: Sequence[float]) -> Tuple[float, float, float]:
    """Inverse of `build_6dof_grasp_quat`: returns `(tilt_deg, azimuth_deg, roll_deg)`."""
    R = Rotation.from_quat([float(v) for v in quat_xyzw]).as_matrix()
    z_appr = R[:, 2]
    cos_t = max(-1.0, min(1.0, -float(z_appr[2])))
    tilt_deg = math.degrees(math.acos(cos_t))
    if tilt_deg < 1.0:
        return 0.0, 0.0, yaw_deg_from_quat(quat_xyzw)
    azimuth_deg = math.degrees(math.atan2(float(z_appr[1]), float(z_appr[0])))
    ar = math.radians(azimuth_deg)
    y_ref = np.array([-math.sin(ar), math.cos(ar), 0.0], dtype=np.float64)
    x_ref = np.cross(y_ref, z_appr)
    x_ref /= max(1e-9, float(np.linalg.norm(x_ref)))
    y_cur = R[:, 1]
    roll_deg = math.degrees(math.atan2(float(-np.dot(y_cur, x_ref)), float(np.dot(y_cur, y_ref))))
    roll_deg = ((roll_deg + 90.0) % 180.0) - 90.0
    return round(tilt_deg, 1), round(azimuth_deg, 1), round(roll_deg, 1)


def yaw_deg_from_quat(quat_xyzw: Sequence[float]) -> float:
    """Extract normalized parallel-jaw closing-axis yaw in [-90, 90] deg from grasp quaternion."""
    R = Rotation.from_quat([float(x) for x in quat_xyzw]).as_matrix()
    close_xy = R[:2, 1]
    if float(np.linalg.norm(close_xy)) < 1e-6:
        return 0.0
    return round(math.degrees(normalize_pi_yaw(math.atan2(float(close_xy[1]), float(close_xy[0])))), 2)


def estimate_to_ros_msg(est: GraspEstimate, stamp_msg=None):
    """Convert `GraspEstimate` to `cobot2_msgs.msg.GraspTarget`."""
    from cobot2_msgs.msg import GraspTarget

    msg = GraspTarget()
    msg.header.frame_id = est.frame_id or "base_link"
    if stamp_msg is not None:
        msg.header.stamp = stamp_msg
    msg.grasp_ok = bool(est.grasp_ok)
    msg.reason = str(est.reason)
    msg.name = str(est.name)
    msg.source = str(est.source)
    msg.grasp_pose.header.frame_id = est.frame_id or "base_link"
    if stamp_msg is not None:
        msg.grasp_pose.header.stamp = stamp_msg
    msg.grasp_pose.pose.position.x = float(est.position_m[0])
    msg.grasp_pose.pose.position.y = float(est.position_m[1])
    msg.grasp_pose.pose.position.z = float(est.position_m[2])
    msg.grasp_pose.pose.orientation.x = float(est.quat_xyzw[0])
    msg.grasp_pose.pose.orientation.y = float(est.quat_xyzw[1])
    msg.grasp_pose.pose.orientation.z = float(est.quat_xyzw[2])
    msg.grasp_pose.pose.orientation.w = float(est.quat_xyzw[3])
    msg.approach_distance_m = float(est.approach_distance_m)
    msg.width_m = float(est.width_m)
    msg.height_m = float(est.height_m)
    msg.clearance_width_m = float(est.clearance_width_m)
    msg.side_obstacle_m = float(est.side_obstacle_m)
    msg.has_grasp_z_override = est.grasp_z_override_m is not None
    msg.grasp_z_override_m = float(est.grasp_z_override_m) if est.grasp_z_override_m is not None else 0.0
    msg.score = float(est.score)
    msg.recommended_force_n = float(est.recommended_force_n)
    if hasattr(msg, "collision_verified"):
        msg.collision_verified = bool(est.collision_verified)
    if hasattr(msg, "open_width_m"):
        msg.open_width_m = float(est.open_width_m)
    return msg


def estimate_from_ros_msg(msg) -> GraspEstimate:
    """Convert `cobot2_msgs.msg.GraspTarget` to `GraspEstimate`."""
    p = msg.grasp_pose.pose.position
    q = msg.grasp_pose.pose.orientation
    q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    quat = (q.x / q_norm, q.y / q_norm, q.z / q_norm, q.w / q_norm) if q_norm > 1e-6 else build_topdown_grasp_quat(0.0)
    return GraspEstimate(
        grasp_ok=bool(msg.grasp_ok),
        reason=str(msg.reason),
        name=str(msg.name),
        source=str(msg.source),
        frame_id=str(msg.grasp_pose.header.frame_id or msg.header.frame_id or "base_link"),
        position_m=(float(p.x), float(p.y), float(p.z)),
        quat_xyzw=quat,
        approach_distance_m=float(msg.approach_distance_m) if msg.approach_distance_m > 0.0 else DEFAULT_APPROACH_DIST_M,
        width_m=float(msg.width_m),
        height_m=float(msg.height_m),
        clearance_width_m=float(msg.clearance_width_m),
        side_obstacle_m=float(msg.side_obstacle_m),
        grasp_z_override_m=float(msg.grasp_z_override_m) if bool(msg.has_grasp_z_override) else None,
        score=float(msg.score),
        recommended_force_n=float(msg.recommended_force_n),
        collision_verified=bool(getattr(msg, "collision_verified", False)),
        open_width_m=float(getattr(msg, "open_width_m", 0.0)),
    )
