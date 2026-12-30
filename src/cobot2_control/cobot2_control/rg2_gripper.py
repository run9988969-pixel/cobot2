"""OnRobot RG2 브링업 ROS 2 서비스 래퍼 (`onrobot_rg_control` / `gripper_virtual_node` 공통).

`m0609_rg2_bringup`이 Modbus TCP(502)를 점유하므로 직접 Modbus 접속(`robot_control.onrobot`) 대신
브링업이 제공하는 ROS 2 서비스/토픽으로만 그리퍼를 제어합니다.

지원 인터페이스:
  - 서비스 `/onrobot/sendCommand` (`onrobot_rg_msgs/srv/SetCommand`) — virtual / real 공통
      * `'o'` (열기), `'c'` (닫기), 정수 문자열 `'0'..'1100'` (목표 폭, 1/10 mm 단위)
      * `'i'` / `'d'` (힘 ±2.5 N 증감 — real 드라이버 전용)
  - 서비스 `/onrobot/pose` (`onrobot_rg_msgs/srv/GripperPose`) — real 드라이버 전용
  - 서비스 `/onrobot/restartPower` (`std_srvs/srv/Trigger`) — real 드라이버 전용
  - 토픽   `/onrobot_joint_states` (`sensor_msgs/msg/JointState`, 50 Hz) — virtual / real 공통

주의:
  - `gripper_virtual_node`는 목표 도달까지 서비스 안에서 블로킹하지만,
    실 드라이버(`OnRobotRGControllerServer`)는 명령 전송 후 바로 응답합니다.
    따라서 `wait=True`일 때 `/onrobot_joint_states` 기반으로 안정화(settle)를 대기합니다.
  - `SetCommand`는 원시 `grip_detected` 비트를 직접 노출하지 않으므로,
    `is_holding()`은 안정화된 폭 기준 휴리스틱으로 동작합니다.
  - `virtual` 모드에서는 `/onrobot/pose`, `/onrobot/restartPower`, 힘 증감(`'i'`/`'d'`)을
    지원하지 않습니다.

자체 검증(ROS/드라이버 없이 기구학 변환만 확인):
  python3 rg2_gripper.py --self-test
"""

from __future__ import annotations

import math
import sys
import time
from typing import Callable, Optional, Tuple

# RG2 4절 링크 기구학 상수 — OnRobotRGControllerServer / gripper_virtual_node와 동일
L1 = 0.108505
L3 = 0.055
THETA1 = 1.41371
THETA3 = 0.76794
DY = -0.0144
MAX_WIDTH_DMM = 1100        # 110.0 mm (1/10 mm 단위)
MAX_WIDTH_MM = MAX_WIDTH_DMM / 10.0
JOINT_MIN = -0.558505       # URDF rg2_finger_joint lower limit (rad)
JOINT_MAX = 0.785398        # URDF rg2_finger_joint upper limit (rad)
FINGER_JOINT_NAMES = ("finger_joint", "rg2_finger_joint")


def width_mm_to_dmm(width_mm: float) -> int:
    """목표 폭(mm)을 `SetCommand` 정수 단위(1/10 mm, 0..1100)로 변환합니다."""
    return int(round(max(0.0, min(MAX_WIDTH_MM, float(width_mm))) * 10.0))


def width_mm_to_joint_rad(width_mm: float, clamp_to_urdf: bool = True) -> float:
    """그리퍼 폭(mm) → `finger_joint` 각도(rad)."""
    width_m = float(width_mm) * 0.001
    arg = ((width_m * 0.5) - DY - L1 * math.cos(THETA1)) / L3
    angle = math.acos(max(-1.0, min(1.0, arg))) - THETA3
    if clamp_to_urdf:
        return max(JOINT_MIN, min(JOINT_MAX, angle))
    return angle


def joint_rad_to_width_mm(joint_angle_rad: float) -> float:
    """`finger_joint` 각도(rad) → 그리퍼 폭(mm)."""
    width_m = (math.cos(float(joint_angle_rad) + THETA3) * L3 + DY + L1 * math.cos(THETA1)) * 2.0
    return max(0.0, min(MAX_WIDTH_MM, width_m * 1000.0))


class GripperError(RuntimeError):
    """그리퍼 서비스 미기동, 타임아웃, 또는 명령 거부 시 발생."""


class RG2Gripper:
    """기존 `rclpy.node.Node`에 붙여 쓰는 OnRobot RG2 ROS 2 서비스 클라이언트 래퍼."""

    def __init__(
        self,
        node,
        *,
        joint_state_topic: str = "/onrobot_joint_states",
        send_command_srv: str = "/onrobot/sendCommand",
        pose_srv: str = "/onrobot/pose",
        restart_power_srv: str = "/onrobot/restartPower",
        spin_fn: Optional[Callable[[float], None]] = None,
    ):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_srvs.srv import Trigger

        try:
            from onrobot_rg_msgs.srv import GripperPose, SetCommand
        except ImportError as exc:
            raise ImportError(
                "onrobot_rg_msgs를 찾을 수 없습니다. "
                "브링업 워크스페이스(예: source ~/cobot2_ws/install/setup.bash)를 먼저 source하세요."
            ) from exc

        self._rclpy = rclpy
        self._SetCommand = SetCommand
        self._GripperPose = GripperPose
        self._Trigger = Trigger
        self.node = node
        self._spin_fn = spin_fn

        self._last_joint_rad: Optional[float] = None
        self._last_width_mm: Optional[float] = None
        self._last_effort: Optional[float] = None
        self._last_state_time: float = 0.0

        self._cmd_client = node.create_client(SetCommand, send_command_srv)
        self._pose_client = node.create_client(GripperPose, pose_srv)
        self._restart_client = node.create_client(Trigger, restart_power_srv)
        self._js_sub = node.create_subscription(
            JointState,
            joint_state_topic,
            self._on_joint_state,
            qos_profile_sensor_data,
        )

    def _spin_once(self, timeout_sec: float = 0.05) -> None:
        if self._spin_fn is not None:
            self._spin_fn(timeout_sec)
        else:
            self._rclpy.spin_once(self.node, timeout_sec=timeout_sec)

    def _on_joint_state(self, msg) -> None:
        idx = None
        for name in FINGER_JOINT_NAMES:
            if name in msg.name:
                idx = msg.name.index(name)
                break
        if idx is None or idx >= len(msg.position):
            return
        joint_rad = float(msg.position[idx])
        self._last_joint_rad = joint_rad
        self._last_width_mm = joint_rad_to_width_mm(joint_rad)
        self._last_effort = float(msg.effort[idx]) if idx < len(msg.effort) else None
        self._last_state_time = time.monotonic()

    def _call_service(self, client, request, timeout: float = 5.0):
        if not client.wait_for_service(timeout_sec=timeout):
            raise GripperError(
                f"그리퍼 서비스가 없습니다: {client.srv_name} (m0609_rg2_bringup 기동 확인)"
            )
        future = client.call_async(request)
        deadline = time.monotonic() + timeout
        while not future.done():
            self._spin_once(0.02)
            if time.monotonic() > deadline:
                raise GripperError(f"그리퍼 서비스 응답 시간 초과: {client.srv_name}")
        result = future.result()
        if result is None:
            raise GripperError(f"그리퍼 서비스 응답이 비어 있습니다: {client.srv_name}")
        return result

    def wait_ready(self, timeout: float = 5.0, wait_joint_state: bool = True) -> None:
        """`/onrobot/sendCommand` 서비스와 (선택) 초기 joint_state 수신을 대기합니다."""
        if not self._cmd_client.wait_for_service(timeout_sec=timeout):
            raise GripperError(
                f"그리퍼 서비스가 없습니다: {self._cmd_client.srv_name} (m0609_rg2_bringup 기동 확인)"
            )
        if not wait_joint_state:
            return
        deadline = time.monotonic() + timeout
        while self._last_width_mm is None and time.monotonic() < deadline:
            self._spin_once(0.05)

    def send_raw_command(self, command: str, timeout: float = 8.0) -> None:
        """`SetCommand`에 원시 명령 문자열(`'o'`, `'c'`, `'i'`, `'d'`, `'0'..'1100'`)을 전송합니다."""
        req = self._SetCommand.Request()
        req.command = str(command)
        res = self._call_service(self._cmd_client, req, timeout=timeout)
        if not res.success:
            raise GripperError(f"그리퍼 명령 거부 ({command!r}): {res.message}")

    def wait_until_settled(
        self,
        timeout: float = 8.0,
        min_wait_s: float = 0.25,
        settle_s: float = 0.25,
        tol_mm: float = 0.8,
    ) -> Optional[float]:
        """그리퍼 폭 변화가 멈출 때까지 대기하고 최종 폭(mm)을 반환합니다.

        joint_state가 전혀 들어오지 않는 환경이면 `min_wait_s`만 대기 후 `None`을 반환합니다.
        """
        start = time.monotonic()
        deadline = start + timeout
        last_w = self._last_width_mm
        quiet_since = start

        while time.monotonic() < deadline:
            self._spin_once(0.05)
            now = time.monotonic()
            cur_w = self._last_width_mm
            if cur_w is None:
                if now - start >= min_wait_s:
                    return None
                continue
            if last_w is None or abs(cur_w - last_w) > tol_mm:
                last_w = cur_w
                quiet_since = now
            elif (now - quiet_since >= settle_s) and (now - start >= min_wait_s):
                return cur_w

        raise GripperError(f"그리퍼가 {timeout:.1f}초 내에 안정화되지 않았습니다.")

    def open(self, wait: bool = True, timeout: float = 8.0) -> Optional[float]:
        """그리퍼를 완전히 엽니다 (`'o'`)."""
        self.send_raw_command("o", timeout=timeout)
        return self.wait_until_settled(timeout=timeout) if wait else self.get_width_mm()

    def close(self, wait: bool = True, timeout: float = 8.0) -> Optional[float]:
        """그리퍼를 닫습니다 (`'c'`)."""
        self.send_raw_command("c", timeout=timeout)
        return self.wait_until_settled(timeout=timeout) if wait else self.get_width_mm()

    def move_to_width(
        self,
        width_mm: float,
        wait: bool = True,
        timeout: float = 8.0,
    ) -> Optional[float]:
        """지정한 목표 폭(mm, 0..110)으로 이동합니다."""
        dmm = width_mm_to_dmm(width_mm)
        self.send_raw_command(str(dmm), timeout=timeout)
        return self.wait_until_settled(timeout=timeout) if wait else self.get_width_mm()

    def adjust_force(self, steps: int, timeout: float = 5.0) -> None:
        """그리퍼 파지력을 단계별(±2.5 N/step)로 증감합니다. **real 드라이버 전용**.

        `OnRobotRGControllerServer`는 절대 힘 설정 서비스가 없고 `'i'`(+25)/`'d'`(-25)만 지원합니다.
        """
        cmd = "i" if steps > 0 else "d"
        for _ in range(abs(int(steps))):
            self.send_raw_command(cmd, timeout=timeout)

    def restart_power(self, timeout: float = 5.0) -> str:
        """그리퍼 전원을 재기동합니다 (`/onrobot/restartPower`, **real 드라이버 전용**)."""
        res = self._call_service(self._restart_client, self._Trigger.Request(), timeout=timeout)
        if not res.success:
            raise GripperError(f"그리퍼 전원 재시작 실패: {res.message}")
        return str(res.message)

    def get_pose(
        self,
        *,
        width_mm: Optional[float] = None,
        height_mm: Optional[float] = None,
        joint_angle_rad: Optional[float] = None,
        timeout: float = 3.0,
    ) -> Tuple[float, float, float]:
        """`/onrobot/pose`로 `(width_mm, height_mm, joint_angle_rad)`를 조회합니다 (**real 전용**).

        세 인자 중 정확히 하나만 지정해야 합니다.
        """
        given = sum(v is not None for v in (width_mm, height_mm, joint_angle_rad))
        if given != 1:
            raise ValueError("width_mm, height_mm, joint_angle_rad 중 정확히 하나만 지정하세요.")
        req = self._GripperPose.Request()
        if width_mm is not None:
            req.known.x = float(width_mm) * 0.001
        elif height_mm is not None:
            req.known.y = float(height_mm) * 0.001
        else:
            req.known.theta = float(joint_angle_rad)
        res = self._call_service(self._pose_client, req, timeout=timeout)
        return (
            float(res.pose.x) * 1000.0,
            float(res.pose.y) * 1000.0,
            float(res.pose.theta),
        )

    def get_width_mm(self) -> Optional[float]:
        """가장 최근 수신한 그리퍼 폭(mm)을 반환합니다 (미수신 시 `None`)."""
        return self._last_width_mm

    def get_joint_angle_rad(self) -> Optional[float]:
        """가장 최근 수신한 `finger_joint` 각도(rad)를 반환합니다 (미수신 시 `None`)."""
        return self._last_joint_rad

    def is_holding(self, min_width_mm: float = 3.0, max_width_mm: float = MAX_WIDTH_MM - 3.0) -> bool:
        """폭 기반 파지 추정 (`min_width_mm < width < max_width_mm`).

        주의: `SetCommand` 인터페이스는 원시 Modbus `grip_detected` 비트를 제공하지 않으므로
        닫기 완료 후 폭으로 물체 끼임 여부를 추정합니다.
        """
        w = self._last_width_mm
        if w is None:
            return False
        return float(min_width_mm) < w < float(max_width_mm)


def _self_test() -> None:
    assert width_mm_to_dmm(-5.0) == 0
    assert width_mm_to_dmm(0.0) == 0
    assert width_mm_to_dmm(47.34) == 473
    assert width_mm_to_dmm(95.0) == 950
    assert width_mm_to_dmm(150.0) == MAX_WIDTH_DMM

    for w_mm in (10.0, 25.0, 50.0, 80.0, 95.0, 110.0):
        j = width_mm_to_joint_rad(w_mm, clamp_to_urdf=False)
        w_back = joint_rad_to_width_mm(j)
        assert abs(w_back - w_mm) < 1e-6, f"round-trip mismatch: {w_mm} -> {j} -> {w_back}"

    j_zero_clamped = width_mm_to_joint_rad(0.0, clamp_to_urdf=True)
    assert math.isclose(j_zero_clamped, JOINT_MAX, abs_tol=1e-9)
    print("rg2_gripper self-test OK (width_mm <-> joint_rad & dmm clamp)")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        print("사용법: python3 rg2_gripper.py --self-test")
