"""Doosan M0609 비동기 ROS 2 어댑터 (`dsr_controller2` 서비스 + `/rt_topic/*` 구독).

`DSR_ROBOT2.py`(전역 노드 + 동기 `spin_until_future_complete`) 대신,
기존 `rclpy.node.Node`에 붙여 쓰는 얇은 클라이언트 클래스입니다.

핵심 동작:
  - 상태 읽기: `/rt_topic/*` (100 Hz, `real` + `use_rt_topic_pub: true`)를 우선 사용하고,
    최근 `rt_stale_s` 이내 수신이 없으면(`virtual` 또는 RT 미활성 시) 자동으로 `dsr_msgs2`
    서비스(`get_current_posx`, `get_tool_force`, `get_robot_state`)로 폴백합니다.
  - 이동 명령: 항상 `sync_type=1` (`amovel` / `amovej` 비동기)로 전송해 `dsr_controller2`
    기본 콜백 그룹과 `rt_timer_` 블로킹을 피합니다.
  - 안전 감시: 이동 중 `cancel_event`, 외력 변화(`max_force_delta_n`), 로봇 상태 이상,
    타임아웃을 감시하며 조건 충족 시 즉시 `motion/move_stop`을 호출합니다.
  - 관측/기록: `get_diagnostics()`로 현재 소스(`rt_topic` vs `service_fallback`),
    RT 수신 Hz/지연, 폴백 호출 횟수를 조회하고 필요 시 CSV 기록을 켤 수 있습니다.

순수 기하 단위 테스트 (ROS/드라이버 불필요):
  python3 m0609_arm.py --self-test
"""

from __future__ import annotations

from collections import deque
import csv
from datetime import datetime
import math
from pathlib import Path
import sys
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

ROBOT_STATE_NAMES: Dict[int, str] = {
    0: "INITIALIZING",
    1: "STANDBY",
    2: "MOVING",
    3: "SAFE_OFF",
    4: "TEACHING",
    5: "SAFE_STOP",
    6: "EMERGENCY_STOP",
    7: "HOMMING",
    8: "RECOVERY",
    9: "SAFE_STOP2",
    10: "SAFE_OFF2",
    15: "NOT_READY",
}

RT_KEYS = (
    "actual_tcp_position",
    "actual_tcp_velocity",
    "actual_joint_position",
    "external_tcp_force",
    "robot_state",
)


# ---------------------------------------------------------------------------
# 순수 기하 / 안전 헬퍼 (ROS 비의존)
# ---------------------------------------------------------------------------

R_LINK6_TO_RG2 = (
    Rotation.from_euler("xyz", [math.pi, -0.5 * math.pi, 0.0]).as_matrix()
    @ Rotation.from_euler("xyz", [0.5 * math.pi, 0.0, 0.5 * math.pi]).as_matrix()
)


def _wrap_deg(angle_deg: float) -> float:
    return float((float(angle_deg) + 180.0) % 360.0 - 180.0)


def pose_matrix(pose: Sequence[float]) -> np.ndarray:
    """두산 태스크 포즈 `[x, y, z, rx, ry, rz]` (mm, ZYZ deg) → 4×4 동차 변환 행렬."""
    if len(pose) != 6:
        raise ValueError(f"Expected 6D pose, got length {len(pose)}")
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_euler("ZYZ", pose[3:], degrees=True).as_matrix()
    matrix[:3, 3] = [float(pose[0]), float(pose[1]), float(pose[2])]
    return matrix


def rotation_matrix_to_doosan_zyz(
    R_base_tcp: np.ndarray,
    cur_zyz_deg: Sequence[float] = (0.0, 180.0, 0.0),
) -> List[float]:
    """Convert any 3x3 rotation matrix `R_base_tcp` to gimbal-lock-safe Doosan ZYZ `[rx, ry, rz]` (deg)."""
    R = np.asarray(R_base_tcp, dtype=np.float64).reshape(3, 3)
    c_rx, c_ry, c_rz = float(cur_zyz_deg[0]), float(cur_zyz_deg[1]), float(cur_zyz_deg[2])
    r22 = max(-1.0, min(1.0, float(R[2, 2])))
    if 1.0 - r22 < 1e-6:
        # beta ~ 0 deg: alpha + gamma = atan2(R10, R00)
        s = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
        rx = _wrap_deg(c_rx)
        rz = _wrap_deg(s - rx)
        return [round(rx, 3), 0.0, round(rz, 3)]
    if 1.0 + r22 < 1e-6:
        # beta ~ 180 deg: alpha - gamma = atan2(-R10, -R00)
        diff = math.degrees(math.atan2(-float(R[1, 0]), -float(R[0, 0])))
        rx = _wrap_deg(c_rx)
        rz = _wrap_deg(rx - diff)
        return [round(rx, 3), 180.0, round(rz, 3)]
    beta = math.degrees(math.acos(r22))
    alpha = math.degrees(math.atan2(float(R[1, 2]), float(R[0, 2])))
    gamma = math.degrees(math.atan2(float(R[2, 1]), -float(R[2, 0])))
    b1 = [_wrap_deg(alpha), beta, _wrap_deg(gamma)]
    b2 = [_wrap_deg(alpha + 180.0), -beta, _wrap_deg(gamma + 180.0)]
    d1 = sum(abs(_wrap_deg(a - b)) for a, b in zip(b1, (c_rx, c_ry, c_rz)))
    d2 = sum(abs(_wrap_deg(a - b)) for a, b in zip(b2, (c_rx, c_ry, c_rz)))
    chosen = b1 if d1 <= d2 else b2
    return [round(chosen[0], 3), round(chosen[1], 3), round(chosen[2], 3)]


def grasp_quat_to_doosan_zyz(
    quat_xyzw: Sequence[float],
    cur_zyz_deg: Sequence[float] = (0.0, 180.0, 0.0),
    *,
    symmetric_jaw: bool = True,
) -> List[float]:
    """Convert canonical 6-DoF RG2 grasp quaternion (`+Z=approach, +Y=closing`) to Doosan TCP ZYZ `[rx, ry, rz]`.

    Accounts for the physical `link_6 -> rg2_base_link` fixed 90 deg rotation (`R_LINK6_TO_RG2`) and,
    for symmetric parallel-jaw grippers, picks whichever 0 deg / 180 deg branch minimizes wrist rotation.
    """
    R_grasp = Rotation.from_quat([float(v) for v in quat_xyzw]).as_matrix()
    R_cur = Rotation.from_euler("ZYZ", [float(v) for v in cur_zyz_deg], degrees=True).as_matrix()
    candidates = [R_grasp]
    if symmetric_jaw:
        candidates.append(R_grasp @ np.diag([-1.0, -1.0, 1.0]))
    best_R_tcp = None
    best_ang = 1e9
    for Rg in candidates:
        R_tcp = Rg @ R_LINK6_TO_RG2.T
        dR = R_cur.T @ R_tcp
        cos_val = max(-1.0, min(1.0, (float(np.trace(dR)) - 1.0) * 0.5))
        ang = math.degrees(math.acos(cos_val))
        if ang < best_ang:
            best_ang = ang
            best_R_tcp = R_tcp
    assert best_R_tcp is not None
    return rotation_matrix_to_doosan_zyz(best_R_tcp, cur_zyz_deg=cur_zyz_deg)


def doosan_pose_to_pos_quat(pose_mm_deg: Sequence[float]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    """Convert Doosan `[x,y,z mm, rx,ry,rz ZYZ deg]` to SI `((x,y,z)_m, (qx,qy,qz,qw))`."""
    pos_m = (float(pose_mm_deg[0]) * 0.001, float(pose_mm_deg[1]) * 0.001, float(pose_mm_deg[2]) * 0.001)
    q = Rotation.from_euler("ZYZ", pose_mm_deg[3:6], degrees=True).as_quat()
    return pos_m, (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def pos_quat_to_doosan_pose(
    pos_m: Sequence[float],
    quat_xyzw: Sequence[float],
    cur_zyz_deg: Sequence[float] = (0.0, 180.0, 0.0),
) -> List[float]:
    """Convert SI `(pos_m, tcp_quat_xyzw)` directly to Doosan `[x,y,z mm, rx,ry,rz ZYZ deg]`."""
    R_tcp = Rotation.from_quat([float(v) for v in quat_xyzw]).as_matrix()
    zyz = rotation_matrix_to_doosan_zyz(R_tcp, cur_zyz_deg=cur_zyz_deg)
    return [float(pos_m[0]) * 1000.0, float(pos_m[1]) * 1000.0, float(pos_m[2]) * 1000.0] + zyz


def pose_gap(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """두 6D 포즈의 차이 `(위치 거리 mm, 회전 각도 deg)`를 반환합니다."""
    ra = pose_matrix(a)[:3, :3]
    rb = pose_matrix(b)[:3, :3]
    turn = ra.T @ rb
    cos_val = max(-1.0, min(1.0, (float(np.trace(turn)) - 1.0) * 0.5))
    angle_deg = math.degrees(math.acos(cos_val))
    dist_mm = math.dist(a[:3], b[:3])
    return dist_mm, angle_deg


def joint_gap(a: Sequence[float], b: Sequence[float]) -> float:
    """두 6축 관절 각도(deg)의 최대 절대 오차(deg)를 반환합니다."""
    if len(a) != 6 or len(b) != 6:
        raise ValueError("Expected two 6-element joint arrays")
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def force_delta_norm(cur_force: Sequence[float], base_force: Sequence[float]) -> float:
    """3축 외력 벡터 `[Fx, Fy, Fz]` 변화량의 L2 노름(N)."""
    diff = np.asarray(cur_force[:3], dtype=np.float64) - np.asarray(base_force[:3], dtype=np.float64)
    return float(np.linalg.norm(diff))


def check_workspace(
    x_mm: float,
    y_mm: float,
    area_x: Tuple[float, float],
    area_y: Tuple[float, float],
) -> bool:
    """`(x_mm, y_mm)`가 허용 작업 영역 안에 있는지 확인합니다."""
    return (area_x[0] < float(x_mm) < area_x[1]) and (area_y[0] < float(y_mm) < area_y[1])


# ---------------------------------------------------------------------------
# 예외 계층 (상위 FSM 분기용)
# ---------------------------------------------------------------------------

class ArmError(RuntimeError):
    """로봇 서비스 미기동, 상태 이상, 타임아웃, 목표 미도달 등 일반 오류."""


class ArmCanceled(ArmError):
    """사용자 취소(`cancel_event`)로 이동이 정상 중단된 경우."""


class ArmForceExceeded(ArmError):
    """이동 중 외력 변화량이 임계치를 초과해 정지한 경우 (접촉/핸드오버 감지)."""

    def __init__(self, delta_n: float, limit_n: float, message: str = ""):
        self.delta_n = float(delta_n)
        self.limit_n = float(limit_n)
        super().__init__(
            message or f"외력 변화 초과로 정지했습니다 ({delta_n:.1f} N > {limit_n:.1f} N)."
        )


# ---------------------------------------------------------------------------
# 선택적 CSV 기록기
# ---------------------------------------------------------------------------

class ArmCsvRecorder:
    """로봇 상태·진단·이벤트를 CSV 파일로 기록합니다."""

    HEADER = (
        "time_iso",
        "monotonic_s",
        "source",
        "event",
        "x_mm",
        "y_mm",
        "z_mm",
        "rx_deg",
        "ry_deg",
        "rz_deg",
        "fx_n",
        "fy_n",
        "fz_n",
        "force_delta_n",
        "robot_state",
        "moving",
        "fallback_calls",
    )

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        self._file = open(self.path, "a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        if is_new:
            self._writer.writerow(self.HEADER)
            self._file.flush()

    def write(self, event: str, diag: dict) -> None:
        pose = diag.get("pose") or [math.nan] * 6
        force = diag.get("force") or [math.nan] * 3
        row = [
            datetime.now().isoformat(timespec="milliseconds"),
            f"{time.monotonic():.3f}",
            diag.get("source", "none"),
            event,
            *[f"{float(v):.3f}" for v in pose[:6]],
            *[f"{float(v):.3f}" for v in force[:3]],
            "" if diag.get("force_delta_n") is None else f"{float(diag['force_delta_n']):.3f}",
            "" if diag.get("robot_state") is None else int(diag["robot_state"]),
            int(bool(diag.get("moving", False))),
            int(diag.get("fallback_calls", 0)),
        ]
        with self._lock:
            if self._file.closed:
                return
            self._writer.writerow(row)
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.close()


# ---------------------------------------------------------------------------
# ROS 2 M0609 어댑터
# ---------------------------------------------------------------------------

def verify_ik_tcp_consistency(
    arm,
    ik_joints_deg: Sequence[float],
    target_pose_mm_deg: Sequence[float],
    *,
    tol_mm: float = 35.0,
) -> Tuple[bool, Optional[float]]:
    """DRCF `/motion/ikin` 해가 활성 TCP 기준인지 FK로 교차 검증합니다.

    일부 DRCF 버전에서 `/motion/ikin`이 활성 TCP 대신 플랜지(Z=0) 기준 해를 반환해
    222 mm 오프셋 돌진을 일으키는 문제를 차단하는 공통 단일 가드입니다.
    반환: `(ok, err_mm)` (`forward_kinematics_mm` 미지원/실패 시 `(True, None)`).
    """
    verify_fk = getattr(arm, "forward_kinematics_mm", None)
    if not callable(verify_fk):
        return True, None
    fk_pose = verify_fk(ik_joints_deg)
    if fk_pose is None:
        return True, None
    err_mm = float(math.dist(fk_pose[:3], target_pose_mm_deg[:3]))
    return (err_mm <= float(tol_mm)), err_mm


class M0609Arm:
    """`dsr_controller2` 서비스와 `/rt_topic/*` 토픽을 감싸는 비동기 M0609 어댑터."""

    def __init__(
        self,
        node,
        *,
        namespace: str = "/dsr01",
        controller: str = "dsr_controller2",
        rt_topic_prefix: str = "/rt_topic",
        use_rt_topics: bool = True,
        rt_stale_s: float = 0.5,
        spin_fn: Optional[Callable[[float], None]] = None,
        callback_group=None,
    ):
        import rclpy
        from std_msgs.msg import Float64MultiArray

        try:
            from dsr_msgs2.srv import (
                CheckMotion,
                GetCurrentPosj,
                GetCurrentPosx,
                GetCurrentTcp,
                GetRobotMode,
                GetRobotState,
                GetToolForce,
                MoveJoint,
                MoveLine,
                MoveStop,
            )
        except ImportError as exc:
            raise ImportError(
                "dsr_msgs2를 찾을 수 없습니다. "
                "브링업 워크스페이스(예: source ~/cobot2_ws/install/setup.bash)를 먼저 source하세요."
            ) from exc
        try:
            from dsr_msgs2.srv import Ikin
        except ImportError:
            Ikin = None
        try:
            from dsr_msgs2.srv import Fkin
        except ImportError:
            Fkin = None

        self._rclpy = rclpy
        self.node = node
        self._spin_fn = spin_fn
        self._use_rt_topics = bool(use_rt_topics)
        self._rt_stale_s = max(0.05, float(rt_stale_s))
        # zones*.yaml `robot_guards`에서 주입되는 IK 임시 가드/가중치 기본값
        self._ik_j3_limit_deg: float = 138.0
        self._ik_other_joint_limit_deg: float = 358.0
        self._ik_joint_weights: Tuple[float, ...] = (1.0, 1.0, 1.0, 2.5, 1.5, 2.5)
        self._ik_fk_tol_mm: float = 35.0
        self._fkin_warned: bool = False
        self._last_ik_trace: List[str] = []

        ns = namespace.rstrip("/")
        ctrl = controller.strip("/")
        self.service_prefix = f"{ns}/{ctrl}/" if ns else f"/{ctrl}/"
        self.rt_topic_prefix = rt_topic_prefix.rstrip("/")

        self._srv_types = {
            "get_current_posx": (GetCurrentPosx, "aux_control/get_current_posx"),
            "get_current_posj": (GetCurrentPosj, "aux_control/get_current_posj"),
            "get_tool_force": (GetToolForce, "aux_control/get_tool_force"),
            "get_current_tcp": (GetCurrentTcp, "tcp/get_current_tcp"),
            "get_robot_mode": (GetRobotMode, "system/get_robot_mode"),
            "get_robot_state": (GetRobotState, "system/get_robot_state"),
            "check_motion": (CheckMotion, "motion/check_motion"),
            "move_line": (MoveLine, "motion/move_line"),
            "move_joint": (MoveJoint, "motion/move_joint"),
            "move_stop": (MoveStop, "motion/move_stop"),
        }
        if Ikin is not None:
            self._srv_types["ikin"] = (Ikin, "motion/ikin")
        if Fkin is not None:
            self._srv_types["fkin"] = (Fkin, "motion/fkin")
        client_kwargs = {}
        if callback_group is not None:
            client_kwargs["callback_group"] = callback_group
        self._clients = {
            key: node.create_client(srv_type, self.service_prefix + rel_name, **client_kwargs)
            for key, (srv_type, rel_name) in self._srv_types.items()
        }

        self._lock = threading.Lock()
        self._rt_values: Dict[str, List[float]] = {}
        self._rt_times: Dict[str, deque] = {k: deque(maxlen=40) for k in RT_KEYS}
        self._last_pose: Optional[List[float]] = None
        self._last_joints: Optional[List[float]] = None
        self._last_force: Optional[List[float]] = None
        self._last_force_delta: Optional[float] = None
        self._last_state: Optional[int] = None
        self._last_source: str = "none"
        self._fallback_calls: int = 0
        self._fallback_by_key: Dict[str, int] = {}
        self.moving: bool = False
        self._recorder: Optional[ArmCsvRecorder] = None

        self._rt_subs = []
        if self._use_rt_topics:
            sub_kwargs = {}
            if callback_group is not None:
                sub_kwargs["callback_group"] = callback_group
            for key in RT_KEYS:
                topic = f"{self.rt_topic_prefix}/{key}"
                sub = node.create_subscription(
                    Float64MultiArray,
                    topic,
                    lambda msg, k=key: self._on_rt_msg(k, msg),
                    10,
                    **sub_kwargs,
                )
                self._rt_subs.append(sub)

    # ----- 내부 헬퍼 -----

    def spin_once(self, timeout_sec: float = 0.02) -> None:
        """단일 스핀 틱을 진행합니다 (`spin_fn` 주입 시 해당 함수 호출)."""
        if self._spin_fn is not None:
            self._spin_fn(timeout_sec)
        else:
            self._rclpy.spin_once(self.node, timeout_sec=timeout_sec)

    def _spin_once(self, timeout_sec: float = 0.02) -> None:
        self.spin_once(timeout_sec)

    def update_force_delta(self, delta_n: Optional[float]) -> None:
        """외부 실행기(ArmStep 등)가 계산한 외력 변화량(N)을 진단 스냅샷에 반영합니다."""
        with self._lock:
            self._last_force_delta = None if delta_n is None else float(delta_n)

    def _on_rt_msg(self, key: str, msg) -> None:
        now = time.monotonic()
        vals = [float(v) for v in msg.data]
        with self._lock:
            self._rt_values[key] = vals
            self._rt_times[key].append(now)
            if key == "actual_tcp_position" and len(vals) >= 6:
                self._last_pose = vals[:6]
                self._last_source = "rt_topic"
            elif key == "actual_joint_position" and len(vals) >= 6:
                self._last_joints = vals[:6]
            elif key == "external_tcp_force" and len(vals) >= 3:
                self._last_force = vals[:3]
            elif key == "robot_state" and len(vals) >= 1:
                self._last_state = int(round(vals[0]))

    def _get_fresh_rt(self, key: str, min_len: int = 1) -> Optional[List[float]]:
        if not self._use_rt_topics:
            return None
        now = time.monotonic()
        with self._lock:
            times = self._rt_times.get(key)
            if not times or (now - times[-1]) > self._rt_stale_s:
                return None
            vals = self._rt_values.get(key)
            if vals is None or len(vals) < min_len:
                return None
            return list(vals)

    def _note_fallback(self, key: str) -> None:
        with self._lock:
            self._fallback_calls += 1
            self._fallback_by_key[key] = self._fallback_by_key.get(key, 0) + 1
            self._last_source = "service_fallback"

    def _call_service(self, key: str, timeout: float = 3.0, **values):
        client = self._clients[key]
        if not client.wait_for_service(timeout_sec=timeout):
            raise ArmError(
                f"로봇 서비스가 없습니다: {client.srv_name} (m0609_rg2_bringup 기동 확인)"
            )
        srv_type = self._srv_types[key][0]
        request = srv_type.Request()
        for attr, val in values.items():
            setattr(request, attr, val)
        future = client.call_async(request)
        deadline = time.monotonic() + timeout
        while not future.done():
            self._spin_once(0.02)
            if time.monotonic() > deadline:
                raise ArmError(f"로봇 서비스 응답 시간 초과: {client.srv_name}")
        result = future.result()
        if result is None or not result.success:
            raise ArmError(f"로봇 서비스가 요청을 거절했습니다: {client.srv_name}")
        return result

    def _record_event(self, event: str) -> None:
        rec = self._recorder
        if rec is not None:
            rec.write(event, self.get_diagnostics())

    # ----- 기록 / 진단 -----

    def set_recorder(self, recorder: Optional[ArmCsvRecorder]) -> None:
        self._recorder = recorder

    def enable_recording(self, csv_path: str | Path) -> ArmCsvRecorder:
        self.disable_recording()
        rec = ArmCsvRecorder(csv_path)
        self._recorder = rec
        self._record_event("record_start")
        return rec

    def disable_recording(self) -> None:
        if self._recorder is not None:
            self._record_event("record_stop")
            self._recorder.close()
            self._recorder = None

    def get_diagnostics(self) -> dict:
        """현재 읽기 경로(`rt_topic`/`service_fallback`), RT Hz/지연, 폴백 횟수, 최신 상태 스냅샷."""
        now = time.monotonic()
        with self._lock:
            rt_hz: Dict[str, float] = {}
            rt_age_ms: Dict[str, Optional[float]] = {}
            rt_fresh: Dict[str, bool] = {}
            any_fresh = False
            for key, times in self._rt_times.items():
                if not times:
                    rt_hz[key] = 0.0
                    rt_age_ms[key] = None
                    rt_fresh[key] = False
                    continue
                age = now - times[-1]
                fresh = self._use_rt_topics and age <= self._rt_stale_s
                any_fresh = any_fresh or fresh
                rt_age_ms[key] = round(age * 1000.0, 1)
                rt_fresh[key] = fresh
                if fresh and len(times) >= 2:
                    span = times[-1] - times[0]
                    rt_hz[key] = round((len(times) - 1) / span, 1) if span > 1e-6 else 0.0
                else:
                    rt_hz[key] = 0.0

            if any_fresh:
                source = "rt_topic"
            elif self._fallback_calls > 0:
                source = "service_fallback"
            else:
                source = self._last_source

            return {
                "source": source,
                "use_rt_topics": self._use_rt_topics,
                "rt_hz": rt_hz,
                "rt_age_ms": rt_age_ms,
                "rt_fresh": rt_fresh,
                "fallback_calls": self._fallback_calls,
                "fallback_by_key": dict(self._fallback_by_key),
                "pose": list(self._last_pose) if self._last_pose is not None else None,
                "joints": list(self._last_joints) if self._last_joints is not None else None,
                "force": list(self._last_force) if self._last_force is not None else None,
                "force_delta_n": self._last_force_delta,
                "robot_state": self._last_state,
                "robot_state_name": (
                    ROBOT_STATE_NAMES.get(self._last_state, str(self._last_state))
                    if self._last_state is not None
                    else "UNKNOWN"
                ),
                "moving": self.moving,
            }

    # ----- 상태 조회 (RT 우선 + 서비스 폴백) -----

    def get_pose(self, ref: int = 0, timeout: float = 3.0) -> List[float]:
        """현재 TCP 포즈 `[x, y, z, rx, ry, rz]` (mm, ZYZ deg)."""
        if ref == 0:
            rt = self._get_fresh_rt("actual_tcp_position", min_len=6)
            if rt is not None:
                with self._lock:
                    self._last_pose = rt[:6]
                    self._last_source = "rt_topic"
                return rt[:6]
        self._note_fallback("get_current_posx")
        res = self._call_service("get_current_posx", timeout=timeout, ref=int(ref))
        pose = [float(v) for v in res.task_pos_info[0].data[:6]]
        with self._lock:
            self._last_pose = pose
        return pose

    def get_joints(self, timeout: float = 3.0) -> List[float]:
        """현재 관절 각도 `[j1..j6]` (deg)."""
        rt = self._get_fresh_rt("actual_joint_position", min_len=6)
        if rt is not None:
            with self._lock:
                self._last_joints = rt[:6]
                self._last_source = "rt_topic"
            return rt[:6]
        self._note_fallback("get_current_posj")
        res = self._call_service("get_current_posj", timeout=timeout)
        joints = [float(v) for v in res.pos[:6]]
        with self._lock:
            self._last_joints = joints
        return joints

    def get_tool_force(self, ref: int = 0, timeout: float = 3.0) -> np.ndarray:
        """현재 툴 외력 `[Fx, Fy, Fz]` (N)."""
        if ref == 0:
            rt = self._get_fresh_rt("external_tcp_force", min_len=3)
            if rt is not None:
                with self._lock:
                    self._last_force = rt[:3]
                    self._last_source = "rt_topic"
                return np.asarray(rt[:3], dtype=np.float64)
        self._note_fallback("get_tool_force")
        res = self._call_service("get_tool_force", timeout=timeout, ref=int(ref))
        force = [float(v) for v in res.tool_force[:3]]
        with self._lock:
            self._last_force = force
        return np.asarray(force, dtype=np.float64)

    def get_robot_state(self, timeout: float = 3.0) -> int:
        """현재 로봇 상태 코드 (`1=STANDBY`, `2=MOVING`, ...)."""
        rt = self._get_fresh_rt("robot_state", min_len=1)
        if rt is not None:
            state = int(round(rt[0]))
            with self._lock:
                self._last_state = state
                self._last_source = "rt_topic"
            return state
        self._note_fallback("get_robot_state")
        res = self._call_service("get_robot_state", timeout=timeout)
        state = int(res.robot_state)
        with self._lock:
            self._last_state = state
        return state

    def get_robot_mode(self, timeout: float = 3.0) -> int:
        return int(self._call_service("get_robot_mode", timeout=timeout).robot_mode)

    def get_current_tcp(self, timeout: float = 3.0) -> str:
        return str(self._call_service("get_current_tcp", timeout=timeout).info)

    def check_motion(self, timeout: float = 3.0) -> int:
        self._note_fallback("check_motion")
        return int(self._call_service("check_motion", timeout=timeout).status)

    def configure_ik_guards(
        self,
        *,
        j3_limit_deg: float,
        other_joint_limit_deg: float,
        joint_weights: Sequence[float],
        fk_consistency_tol_mm: float = 35.0,
    ) -> None:
        """`zones*.yaml`의 `robot_guards` 값을 어댑터 IK/FK 검증기에 반영합니다."""
        self._ik_j3_limit_deg = float(j3_limit_deg)
        self._ik_other_joint_limit_deg = float(other_joint_limit_deg)
        self._ik_fk_tol_mm = float(fk_consistency_tol_mm)
        if len(joint_weights) == 6:
            self._ik_joint_weights = tuple(float(v) for v in joint_weights)

    def forward_kinematics_mm(
        self,
        joints_deg: Sequence[float],
        *,
        ref: int = 0,
        timeout: float = 1.0,
    ) -> Optional[List[float]]:
        """`/dsr01/dsr_controller2/motion/fkin`으로 관절각(deg)의 활성 TCP 작업공간 포즈(mm, ZYZ deg)를 조회합니다.

        DRCF 컨트롤러를 단일 기구학/TCP 진실 공급원으로 사용합니다(실기/Gazebo TCP 오프셋 하드코딩 없음).
        """
        client = self._clients.get("fkin")
        if client is None:
            if not self._fkin_warned:
                self._fkin_warned = True
                try:
                    self.node.get_logger().warning("[M0609Arm] motion/fkin 서비스 타입 없음 — FK 교차 검증 생략")
                except Exception:
                    pass
            return None
        try:
            if not client.wait_for_service(timeout_sec=min(0.5, float(timeout))):
                if not self._fkin_warned:
                    self._fkin_warned = True
                    try:
                        self.node.get_logger().warning("[M0609Arm] motion/fkin 서비스 응답 없음 — FK 교차 검증 생략")
                    except Exception:
                        pass
                return None
            res = self._call_service(
                "fkin",
                timeout=float(timeout),
                pos=[float(v) for v in joints_deg[:6]],
                ref=int(ref),
            )
            if not bool(res.success):
                return None
            return [float(v) for v in list(res.conv_posx)[:6]]
        except Exception:
            return None

    def solve_ik_deg(
        self,
        pose_mm_deg: Sequence[float],
        *,
        ref: int = 0,
        sol_space_candidates: Sequence[int] = (2, 0),
        ref_joints_deg: Optional[Sequence[float]] = None,
        timeout: float = 1.0,
    ) -> Tuple[Optional[List[float]], str]:
        """`/dsr01/dsr_controller2/motion/ikin`으로 목표 포즈의 관절 해(deg)를 구합니다.

        복수 해공간 후보가 성공하면 현재 관절(`ref_joints_deg`)과 총 변위가 가장 작은 해를 선택합니다.
        """
        client = self._clients.get("ikin")
        if client is None:
            return None, "ikin_unavailable"
        try:
            if not client.wait_for_service(timeout_sec=min(0.5, float(timeout))):
                return None, "ikin_unavailable"
            pos = [float(v) for v in pose_mm_deg[:6]]
            cur_j = list(ref_joints_deg) if ref_joints_deg is not None else None
            best_j: Optional[List[float]] = None
            best_ss = -1
            best_cost = float("inf")
            drcf_fail_ss: List[int] = []
            j3_rej: List[str] = []
            joint_rej: List[str] = []
            fk_rej: List[str] = []
            trace: List[str] = []

            def _emit_ik_trace(picked_label: str) -> None:
                self._last_ik_trace = list(trace)
                node = getattr(self, "node", None)
                if node is None:
                    return
                try:
                    pos_s = "[" + ", ".join(f"{v:.1f}" for v in pos) + "]"
                    ref_s = (
                        "[" + ", ".join(f"{float(v):.1f}" for v in cur_j[:6]) + "]"
                        if cur_j is not None and len(cur_j) >= 6
                        else "None"
                    )
                    w_s = "[" + ", ".join(f"{float(v):.1f}" for v in self._ik_joint_weights) + "]"
                    node.get_logger().info(
                        f"[IK_CANDIDATES] pose={pos_s} ref_j={ref_s} weights={w_s} "
                        f"picked={picked_label} | {' ; '.join(trace)}"
                    )
                except Exception:
                    pass

            for ss in sol_space_candidates:
                res = self._call_service(
                    "ikin",
                    timeout=float(timeout),
                    pos=pos,
                    sol_space=int(ss),
                    ref=int(ref),
                )
                if not bool(res.success):
                    drcf_fail_ss.append(int(ss))
                    trace.append(f"ss{int(ss)}:false")
                    continue
                cand = [float(v) for v in list(res.conv_posj)[:6]]
                j_s = "[" + ", ".join(f"{v:.1f}" for v in cand) + "]"
                # MoveIt/FCL 자가충돌 검사 전환 전 임시 관절 한계 필터 (zones*.yaml robot_guards 참조)
                if abs(cand[2]) > self._ik_j3_limit_deg:
                    j3_rej.append(f"ss{int(ss)}:J3={cand[2]:.1f}°(>{self._ik_j3_limit_deg:.0f}°)")
                    trace.append(f"ss{int(ss)}:j3_limit(J3={cand[2]:.1f}, j={j_s})")
                    continue
                bad_other = [
                    f"J{i + 1}={cand[i]:.1f}°"
                    for i in (0, 1, 3, 4, 5)
                    if abs(cand[i]) > self._ik_other_joint_limit_deg
                ]
                if bad_other:
                    joint_rej.append(
                        f"ss{int(ss)}:{'/'.join(bad_other)}(>{self._ik_other_joint_limit_deg:.0f}°)"
                    )
                    trace.append(f"ss{int(ss)}:joint_limit({'/'.join(bad_other)}, j={j_s})")
                    continue
                # 기구학 항등식 검증: FK(IK(pose)) == pose (DRCF 오답 해/TCP 불일치 즉시 배제)
                fk_ok, fk_err = verify_ik_tcp_consistency(
                    self,
                    cand,
                    pos,
                    tol_mm=self._ik_fk_tol_mm,
                )
                if not fk_ok and fk_err is not None:
                    fk_rej.append(f"ss{int(ss)}:err={fk_err:.1f}mm")
                    trace.append(f"ss{int(ss)}:fk_mismatch(err={fk_err:.1f}mm, j={j_s})")
                    continue
                fk_s = f"{fk_err:.1f}mm" if fk_err is not None else "n/a"
                if cur_j is None or len(cur_j) < 6:
                    trace.append(f"ss{int(ss)}:ok(fk={fk_s}, no_ref_j, j={j_s})")
                    _emit_ik_trace(f"ss{int(ss)}(no_ref_j)")
                    return cand, f"reachable(sol_space={int(ss)})"
                # 손목 비틀림(J4/J6)과 J5 급변을 줄이는 해공간을 우선 선택합니다.
                weights = self._ik_joint_weights
                deltas = [abs(cand[i] - float(cur_j[i])) for i in range(6)]
                l1 = sum(deltas)
                cost = sum(weights[i] * deltas[i] for i in range(6))
                trace.append(f"ss{int(ss)}:ok(cost={cost:.1f}, l1={l1:.1f}, fk={fk_s}, j={j_s})")
                if cost < best_cost:
                    best_cost = cost
                    best_j = cand
                    best_ss = int(ss)
            if best_j is not None:
                _emit_ik_trace(f"ss{best_ss}(cost={best_cost:.1f})")
                return best_j, f"reachable(sol_space={best_ss})"
            _emit_ik_trace("NONE")
            r_xy = math.hypot(pos[0], pos[1])
            r_3d = math.sqrt(pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2])
            details: List[str] = [f"r_xy={r_xy:.0f}mm", f"r_3d={r_3d:.0f}mm"]
            if drcf_fail_ss:
                details.append(f"drcf_ikin_false={drcf_fail_ss}")
            if j3_rej:
                details.append(f"j3_limit={j3_rej[:3]}")
            if joint_rej:
                details.append(f"joint_limit={joint_rej[:3]}")
            if fk_rej:
                details.append(f"fk_mismatch={fk_rej[:3]}")
            return None, f"ikin_failed({'; '.join(details)})"
        except Exception as exc:
            return None, f"ikin_error:{type(exc).__name__}"

    def check_pose_reachable(
        self,
        pose_mm_deg: Sequence[float],
        *,
        ref: int = 0,
        sol_space_candidates: Sequence[int] = (2, 0),
        timeout: float = 1.0,
    ) -> Tuple[bool, str]:
        """`/dsr01/dsr_controller2/motion/ikin`으로 목표 포즈의 IK 도달 가능성을 사전 확인합니다.

        서비스/메시지가 없는 환경에서는 동작을 막지 않고 `(True, "ikin_unavailable")`로 반환하며,
        DRCF가 후보 해공간에서 모두 `success=False`를 반환할 때만 `(False, "ikin_failed")`로 차단합니다.
        """
        joints, reason = self.solve_ik_deg(
            pose_mm_deg,
            ref=ref,
            sol_space_candidates=sol_space_candidates,
            timeout=timeout,
        )
        if joints is not None or reason in ("ikin_unavailable",) or reason.startswith("ikin_error:"):
            return True, reason
        return False, reason

    def is_motion_busy(self) -> bool:
        """현재 로봇이 이동 중인지 확인합니다 (`/rt_topic/robot_state==MOVING`·`actual_tcp_velocity` 우선, 미수신 시 폴백)."""
        rt_state = self._get_fresh_rt("robot_state", min_len=1)
        if rt_state is not None and int(round(rt_state[0])) == 2:
            return True
        rt_vel = self._get_fresh_rt("actual_tcp_velocity", min_len=6)
        if rt_vel is not None:
            return (
                math.hypot(rt_vel[0], rt_vel[1], rt_vel[2]) > 0.5
                or max(abs(v) for v in rt_vel[3:6]) > 0.3
            )
        return self.check_motion() != 0

    def is_joint_motion_busy(self) -> bool:
        """관절 이동 중 여부 확인 (`robot_state==MOVING` 우선, 미수신 시 폴백)."""
        rt_state = self._get_fresh_rt("robot_state", min_len=1)
        if rt_state is not None and int(round(rt_state[0])) == 2:
            return True
        rt_pos = self._get_fresh_rt("actual_joint_position", min_len=6)
        if rt_pos is not None:
            return False
        return self.check_motion() != 0

    def check_ready(
        self,
        *,
        expected_tcp: Optional[str] = "GripperDA_v2",
        forbid_nodes: Iterable[str] = ("robot_control_node", "pick_and_place"),
        timeout: float = 3.0,
    ) -> dict:
        """이동 전 사전 안전 검사 (충돌 노드·TCP 이름·자동 모드·대기 상태)."""
        others = set(forbid_nodes) & set(self.node.get_node_names())
        if others:
            raise ArmError(f"다른 로봇 프로그램이 켜져 있습니다: {', '.join(sorted(others))}")
        tcp = self.get_current_tcp(timeout=timeout)
        if expected_tcp and tcp != expected_tcp:
            raise ArmError(f"TCP가 '{tcp}'입니다. '{expected_tcp}'이어야 합니다.")
        mode = self.get_robot_mode(timeout=timeout)
        if mode != 1:
            raise ArmError(f"로봇이 자동 모드가 아닙니다 (mode={mode}).")
        state = self.get_robot_state(timeout=timeout)
        if state != 1:
            name = ROBOT_STATE_NAMES.get(state, str(state))
            raise ArmError(f"로봇이 대기 상태가 아닙니다 (state={state}/{name}).")
        return {"tcp": tcp, "mode": mode, "state": state}

    # ----- 정지 / 비동기 이동 -----

    def stop(self, stop_mode: int = 2, timeout: float = 3.0) -> None:
        """즉시 정지 (`motion/move_stop`, 기본 `2=Soft Stop`)."""
        try:
            self._call_service("move_stop", timeout=timeout, stop_mode=int(stop_mode))
        finally:
            self.moving = False
            self._record_event("move_stop")

    def _safe_stop(self, stop_mode: int = 2) -> None:
        try:
            self.stop(stop_mode=stop_mode, timeout=2.0)
        except ArmError:
            self.moving = False

    def send_move_line(
        self,
        target: Sequence[float],
        vel: float,
        acc: Optional[float] = None,
        *,
        rot_vel: float = 20.0,
        rot_acc: float = 20.0,
        ref: int = 0,
        mode: int = 0,
    ) -> None:
        """비동기 직선 이동(`sync_type=1`, `amovel`) 명령만 전송하고 즉시 반환합니다."""
        target_list = [float(v) for v in target]
        if len(target_list) != 6:
            raise ValueError(f"Expected 6D target pose, got length {len(target_list)}")
        vel_f = float(vel)
        acc_f = float(vel_f if acc is None else acc)
        if vel_f <= 0.0:
            raise ValueError(f"vel must be positive, got {vel_f}")
        self.moving = True
        self._record_event("move_line_start")
        self._call_service(
            "move_line",
            pos=target_list,
            vel=[vel_f, float(rot_vel)],
            acc=[acc_f, float(rot_acc)],
            time=0.0,
            radius=0.0,
            ref=int(ref),
            mode=int(mode),
            blend_type=0,
            sync_type=1,  # 비동기(amovel) — 서버 콜백 그룹/rt_timer 블로킹 방지
        )

    def send_move_joint(
        self,
        target_j6: Sequence[float],
        vel: float = 30.0,
        acc: Optional[float] = None,
        *,
        mode: int = 0,
    ) -> None:
        """비동기 관절 이동(`sync_type=1`, `amovej`) 명령만 전송하고 즉시 반환합니다."""
        target_list = [float(v) for v in target_j6]
        if len(target_list) != 6:
            raise ValueError(f"Expected 6 joint values, got length {len(target_list)}")
        vel_f = float(vel)
        acc_f = float(vel_f if acc is None else acc)
        if vel_f <= 0.0:
            raise ValueError(f"vel must be positive, got {vel_f}")
        self.moving = True
        self._record_event("move_joint_start")
        self._call_service(
            "move_joint",
            pos=target_list,
            vel=vel_f,
            acc=acc_f,
            time=0.0,
            radius=0.0,
            mode=int(mode),
            blend_type=0,
            sync_type=1,
        )

    def move_line(
        self,
        target: Sequence[float],
        vel: float,
        acc: Optional[float] = None,
        *,
        rot_vel: float = 20.0,
        rot_acc: float = 20.0,
        ref: int = 0,
        mode: int = 0,
        max_force_delta_n: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        timeout: Optional[float] = None,
        pos_tol_mm: float = 2.0,
        rot_tol_deg: float = 2.0,
        settle_s: float = 0.35,
        min_wait_s: float = 0.3,
        poll_dt_s: float = 0.03,
    ) -> List[float]:
        """비동기 직선 이동(`sync_type=1`) + 상태/외력/취소 감시. 최종 포즈를 반환합니다."""
        target_list = [float(v) for v in target]
        if len(target_list) != 6:
            raise ValueError(f"Expected 6D target pose, got length {len(target_list)}")
        vel_f = float(vel)
        acc_f = float(vel_f if acc is None else acc)
        if vel_f <= 0.0:
            raise ValueError(f"vel must be positive, got {vel_f}")

        start = self.get_pose(ref=ref)
        goal_abs = (
            [start[i] + target_list[i] for i in range(6)]
            if int(mode) == 1
            else target_list
        )
        base_force = self.get_tool_force(ref=ref) if max_force_delta_n is not None else None
        self.update_force_delta(0.0 if base_force is not None else None)

        far_mm = math.dist(start[:3], goal_abs[:3])
        limit_s = float(timeout) if timeout is not None else (far_mm / vel_f * 2.5 + 15.0)

        self.send_move_line(
            target_list,
            vel_f,
            acc_f,
            rot_vel=rot_vel,
            rot_acc=rot_acc,
            ref=ref,
            mode=mode,
        )

        begin = quiet_since = time.monotonic()
        deadline = begin + limit_s
        last_pose = start
        last_log_t = begin

        try:
            while True:
                self._spin_once(poll_dt_s)
                now = time.monotonic()

                if cancel_event is not None and cancel_event.is_set():
                    self._safe_stop()
                    self._record_event("move_line_canceled")
                    raise ArmCanceled("사용자 취소 요청으로 이동을 중단했습니다.")

                state = self.get_robot_state()
                if state not in (1, 2):
                    self._safe_stop()
                    self._record_event("move_line_state_error")
                    name = ROBOT_STATE_NAMES.get(state, str(state))
                    raise ArmError(f"로봇이 비정상 상태입니다 (state={state}/{name}).")

                if max_force_delta_n is not None and base_force is not None:
                    cur_f = self.get_tool_force(ref=ref)
                    delta = force_delta_norm(cur_f, base_force)
                    self.update_force_delta(delta)
                    if delta > float(max_force_delta_n):
                        self._safe_stop()
                        self._record_event("move_line_force_exceeded")
                        raise ArmForceExceeded(delta, float(max_force_delta_n))

                here = self.get_pose(ref=ref)
                busy = self.is_motion_busy()

                if self._recorder is not None and (now - last_log_t) >= 0.1:
                    self._record_event("move_line_sample")
                    last_log_t = now

                d_step, r_step = pose_gap(here, last_pose)
                if busy or d_step > 0.2 or r_step > 0.2:
                    quiet_since = now
                    last_pose = here
                elif (now - quiet_since >= settle_s) and (now - begin >= min_wait_s):
                    left_mm, left_deg = pose_gap(here, goal_abs)
                    if left_mm <= pos_tol_mm and left_deg <= rot_tol_deg:
                        self.moving = False
                        self._record_event("move_line_done")
                        return here
                    self._safe_stop()
                    self._record_event("move_line_short_stop")
                    raise ArmError(
                        f"목표까지 {left_mm:.1f} mm, {left_deg:.1f}도 남기고 멈췄습니다."
                    )

                if now > deadline:
                    self._safe_stop()
                    self._record_event("move_line_timeout")
                    raise ArmError(f"직선 이동 시간이 초과되었습니다 ({limit_s:.1f} s).")
        finally:
            self.moving = False

    def move_joint(
        self,
        target_j6: Sequence[float],
        vel: float = 30.0,
        acc: Optional[float] = None,
        *,
        mode: int = 0,
        max_force_delta_n: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        timeout: Optional[float] = None,
        joint_tol_deg: float = 1.5,
        settle_s: float = 0.35,
        min_wait_s: float = 0.3,
        poll_dt_s: float = 0.03,
    ) -> List[float]:
        """비동기 관절 이동(`sync_type=1`) + 상태/외력/취소 감시. 최종 관절각을 반환합니다."""
        target_list = [float(v) for v in target_j6]
        if len(target_list) != 6:
            raise ValueError(f"Expected 6 joint values, got length {len(target_list)}")
        vel_f = float(vel)
        acc_f = float(vel_f if acc is None else acc)
        if vel_f <= 0.0:
            raise ValueError(f"vel must be positive, got {vel_f}")

        start_j = self.get_joints()
        goal_abs = (
            [start_j[i] + target_list[i] for i in range(6)]
            if int(mode) == 1
            else target_list
        )
        base_force = self.get_tool_force(ref=0) if max_force_delta_n is not None else None
        self.update_force_delta(0.0 if base_force is not None else None)

        max_deg = joint_gap(start_j, goal_abs)
        limit_s = float(timeout) if timeout is not None else (max_deg / vel_f * 2.5 + 15.0)

        self.send_move_joint(target_list, vel_f, acc_f, mode=mode)

        begin = quiet_since = time.monotonic()
        deadline = begin + limit_s
        last_j = start_j

        try:
            while True:
                self._spin_once(poll_dt_s)
                now = time.monotonic()

                if cancel_event is not None and cancel_event.is_set():
                    self._safe_stop()
                    self._record_event("move_joint_canceled")
                    raise ArmCanceled("사용자 취소 요청으로 관절 이동을 중단했습니다.")

                state = self.get_robot_state()
                if state not in (1, 2):
                    self._safe_stop()
                    self._record_event("move_joint_state_error")
                    name = ROBOT_STATE_NAMES.get(state, str(state))
                    raise ArmError(f"로봇이 비정상 상태입니다 (state={state}/{name}).")

                if max_force_delta_n is not None and base_force is not None:
                    cur_f = self.get_tool_force(ref=0)
                    delta = force_delta_norm(cur_f, base_force)
                    self.update_force_delta(delta)
                    if delta > float(max_force_delta_n):
                        self._safe_stop()
                        self._record_event("move_joint_force_exceeded")
                        raise ArmForceExceeded(delta, float(max_force_delta_n))

                here_j = self.get_joints()
                busy = self.is_joint_motion_busy()
                if busy or joint_gap(here_j, last_j) > 0.15:
                    quiet_since = now
                    last_j = here_j
                elif (now - quiet_since >= settle_s) and (now - begin >= min_wait_s):
                    left_deg = joint_gap(here_j, goal_abs)
                    if left_deg <= joint_tol_deg:
                        self.moving = False
                        self._record_event("move_joint_done")
                        return here_j
                    self._safe_stop()
                    self._record_event("move_joint_short_stop")
                    raise ArmError(f"목표 관절각까지 {left_deg:.1f}도 남기고 멈췄습니다.")

                if now > deadline:
                    self._safe_stop()
                    self._record_event("move_joint_timeout")
                    raise ArmError(f"관절 이동 시간이 초과되었습니다 ({limit_s:.1f} s).")
        finally:
            self.moving = False


def _self_test() -> None:
    p0 = [400.0, 0.0, 300.0, 0.0, 180.0, 0.0]
    p1 = [403.0, 4.0, 300.0, 0.0, 180.0, 30.0]
    m0 = pose_matrix(p0)
    assert m0.shape == (4, 4)
    assert math.isclose(m0[2, 2], -1.0, abs_tol=1e-6)
    d, a = pose_gap(p0, p1)
    assert math.isclose(d, 5.0, abs_tol=1e-6), d
    assert math.isclose(a, 30.0, abs_tol=1e-6), a
    assert math.isclose(joint_gap([0, 0, 90, 0, 90, 0], [0, -2.5, 90, 0, 90, 1.0]), 2.5)
    assert math.isclose(force_delta_norm([3.0, 4.0, 0.0], [0.0, 0.0, 0.0]), 5.0)
    assert check_workspace(400, 0, (200, 650), (-350, 350)) is True
    assert check_workspace(100, 0, (200, 650), (-350, 350)) is False
    print("m0609_arm pure math self-test OK")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        print("사용법: python3 m0609_arm.py --self-test (전체 ROS 2 Mock 검증은 test_m0609_arm.py --self-test)")
