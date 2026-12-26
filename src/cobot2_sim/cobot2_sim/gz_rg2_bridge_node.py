#!/usr/bin/env python3
"""Gazebo Harmonic RG2 물리 그리퍼 ↔ 실기 `onrobot-ros2` fork 호환 ROS 2 브리지 노드.

실기 `onrobot-ros2` fork (`feat/rg2-status-and-action`)와 동일한 ROS 2 계약을 제공합니다:
  - 액션   `/onrobot/gripper_cmd` (`control_msgs/action/GripperCommand`)
  - 서비스 `/onrobot/sendCommand` (`onrobot_rg_msgs/srv/SetCommand`, 하위 호환)
  - 토픽   `/onrobot/status`      (`onrobot_rg_msgs/msg/OnRobotRGInput`, 50 Hz)
  - 토픽   `/onrobot_joint_states` / `/gripper_joint_states` (`sensor_msgs/msg/JointState`, 50 Hz)

물리 파지 판정 원리 (GT 미사용):
  - Gazebo `/sim/rg2/joint_states`에서 읽은 실제 `rg2_finger_joint` 각도(`actual_q`)가
    닫기 명령 후 이동이 멈췄음에도 목표 각도(`target_q`)보다 `stall_gap_rad` 이상 덜 닫혔다면
    손가락 사이에 물체가 물리적으로 걸린 것으로 판정하여 `gsta`의 `GRIP=1`(`stalled=True`)을 세웁니다.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Dict, Optional

from cobot2_control.rg2_gripper import (
    JOINT_MAX,
    JOINT_MIN,
    MAX_WIDTH_DMM,
    MAX_WIDTH_MM,
    joint_rad_to_width_mm,
    width_mm_to_joint_rad,
)

# RG2 4절 링크 조인트 및 mimic 부호 (m0609_rg2_camera_gz.urdf.xacro와 1:1 일치)
RG2_JOINT_MULTIPLIERS: Dict[str, float] = {
    "rg2_finger_joint": 1.0,
    "rg2_right_outer_knuckle_joint": -1.0,
    "rg2_left_inner_knuckle_joint": -1.0,
    "rg2_right_inner_knuckle_joint": -1.0,
    "rg2_left_inner_finger_joint": 1.0,
    "rg2_right_inner_finger_joint": 1.0,
}


def compute_physical_grip_stall(
    target_rad: float,
    actual_rad: float,
    *,
    closing: bool,
    stall_gap_rad: float = 0.035,
) -> bool:
    """실제 조인트 위치가 닫기 목표에 못 미쳐 멈췄는지(물체 끼임) 순수 기하 판정."""
    if not closing:
        return False
    return (float(target_rad) - float(actual_rad)) >= float(stall_gap_rad)


def main() -> None:
    import rclpy
    from rclpy.action import ActionServer, CancelResponse, GoalResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from control_msgs.action import GripperCommand
    from onrobot_rg_msgs.msg import OnRobotRGInput
    from onrobot_rg_msgs.srv import SetCommand
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64

    class GazeboRG2BridgeNode(Node):
        def __init__(self):
            super().__init__("gz_rg2_bridge")
            self.cb = ReentrantCallbackGroup()
            self.declare_parameter("action_name", "/onrobot/gripper_cmd")
            self.declare_parameter("publish_freq", 50.0)
            self.declare_parameter("stall_gap_rad", 0.035)
            self.declare_parameter("settle_vel_rad_s", 0.03)
            self.declare_parameter("settle_hold_s", 0.28)
            self.declare_parameter("default_force_n", 15.0)

            self.action_name = str(self.get_parameter("action_name").value)
            self.publish_freq = float(self.get_parameter("publish_freq").value)
            self.stall_gap_rad = float(self.get_parameter("stall_gap_rad").value)
            self.settle_vel = float(self.get_parameter("settle_vel_rad_s").value)
            self.settle_hold_s = float(self.get_parameter("settle_hold_s").value)
            self.default_force_n = float(self.get_parameter("default_force_n").value)

            self.lock = threading.Lock()
            self.actual_q: float = width_mm_to_joint_rad(MAX_WIDTH_MM, clamp_to_urdf=True)
            self.actual_vel: float = 0.0
            self.right_q: float = self.actual_q
            self.right_vel: float = 0.0
            self.target_q: float = self.actual_q
            self.current_force_n: float = self.default_force_n
            self.busy: bool = False
            self.grip_detected: bool = False
            self.has_gz_state: bool = False
            self._last_actual_q: float = self.actual_q
            self._last_right_q: float = self.right_q
            self._last_state_t: float = time.monotonic()

            # Gazebo 6축 조인트 명령 퍼블리셔
            self.cmd_pubs = {
                jname: self.create_publisher(Float64, f"/sim/rg2/{jname}/cmd_pos", 10)
                for jname in RG2_JOINT_MULTIPLIERS
            }

            # Gazebo RG2 조인트 상태 구독
            self.create_subscription(
                JointState,
                "/sim/rg2/joint_states",
                self._on_gz_joints,
                10,
                callback_group=self.cb,
            )

            # 실기 fork와 동일한 ROS 2 출력 토픽
            self.status_pub = self.create_publisher(OnRobotRGInput, "/onrobot/status", 10)
            self.onrobot_js_pub = self.create_publisher(JointState, "/onrobot_joint_states", 10)
            self.gripper_js_pub = self.create_publisher(JointState, "/gripper_joint_states", 10)

            # 실기 fork와 동일한 서비스 + 액션 서버
            self.create_service(
                SetCommand,
                "/onrobot/sendCommand",
                self._cb_legacy_cmd,
                callback_group=self.cb,
            )
            self.action_srv = ActionServer(
                self,
                GripperCommand,
                self.action_name,
                callback_group=self.cb,
                goal_callback=self._cb_goal,
                cancel_callback=self._cb_cancel,
                execute_callback=self._cb_execute,
            )

            self.create_timer(1.0 / self.publish_freq, self._tick_publish, callback_group=self.cb)
            # 초기 열림 명령 송출
            self._send_gz_target(self.target_q)
            self.get_logger().info(
                f"gz_rg2_bridge ready | action={self.action_name}, /onrobot/status@{self.publish_freq:.0f}Hz"
            )

        def _send_gz_target(self, finger_q: float, right_q: Optional[float] = None) -> None:
            ql = max(JOINT_MIN, min(JOINT_MAX, float(finger_q)))
            qr = ql if right_q is None else max(JOINT_MIN, min(JOINT_MAX, float(right_q)))
            targets = {
                "rg2_finger_joint": ql,
                "rg2_left_inner_knuckle_joint": -ql,
                "rg2_left_inner_finger_joint": ql,
                "rg2_right_outer_knuckle_joint": -qr,
                "rg2_right_inner_knuckle_joint": -qr,
                "rg2_right_inner_finger_joint": qr,
            }
            for jname, val in targets.items():
                m = Float64()
                m.data = val
                self.cmd_pubs[jname].publish(m)

        def _on_gz_joints(self, msg: JointState) -> None:
            if "rg2_finger_joint" not in msg.name:
                return
            idx = msg.name.index("rg2_finger_joint")
            if idx >= len(msg.position):
                return
            q = float(msg.position[idx])
            r_idx = msg.name.index("rg2_right_outer_knuckle_joint") if "rg2_right_outer_knuckle_joint" in msg.name else -1
            rq = -float(msg.position[r_idx]) if (0 <= r_idx < len(msg.position)) else q
            now = time.monotonic()
            with self.lock:
                dt = max(1e-3, now - self._last_state_t)
                if idx < len(msg.velocity) and math.isfinite(msg.velocity[idx]):
                    vel = float(msg.velocity[idx])
                else:
                    vel = (q - self._last_actual_q) / dt
                if 0 <= r_idx < len(msg.velocity) and math.isfinite(msg.velocity[r_idx]):
                    rvel = -float(msg.velocity[r_idx])
                else:
                    rvel = (rq - self._last_right_q) / dt
                # 좌우 대칭 4절 링크의 평균 개구각과 최대 속도를 사용해 편심 물체 자가정렬 후 스톨 판정
                self.actual_q = 0.5 * (q + rq)
                self.right_q = rq
                self.actual_vel = max(abs(vel), abs(rvel))
                self.right_vel = rvel
                self._last_actual_q = q
                self._last_right_q = rq
                self._last_state_t = now
                self.has_gz_state = True

        def _tick_publish(self) -> None:
            stamp = self.get_clock().now().to_msg()
            with self.lock:
                q = self.actual_q
                target_q = self.target_q
                busy = self.busy
                grip = self.grip_detected
                has_gz = self.has_gz_state
                if not has_gz:
                    # Gazebo 연결 전 초기 대기 구간에도 명령 유지
                    self._send_gz_target(target_q)

            # 1) /onrobot/status (OnRobotRGInput)
            w_mm = joint_rad_to_width_mm(q)
            w_dmm = int(round(max(0.0, min(MAX_WIDTH_MM, w_mm)) * 10.0))
            st = OnRobotRGInput()
            st.gfof = 0
            st.ggwd = w_dmm
            st.gwdf = w_dmm
            st.gsta = (1 if busy else 0) | (2 if grip else 0)
            self.status_pub.publish(st)

            # 2) /onrobot_joint_states (finger_joint)
            js_or = JointState()
            js_or.header.stamp = stamp
            js_or.name = ["finger_joint"]
            js_or.position = [q]
            self.onrobot_js_pub.publish(js_or)

            # 3) /gripper_joint_states (URDF rg2_* 6축 — robot_state_publisher/RViz 동기화)
            js_urdf = JointState()
            js_urdf.header.stamp = stamp
            js_urdf.name = list(RG2_JOINT_MULTIPLIERS.keys())
            js_urdf.position = [q * mult for mult in RG2_JOINT_MULTIPLIERS.values()]
            self.gripper_js_pub.publish(js_urdf)

        def _cb_goal(self, _goal_req):
            return GoalResponse.ACCEPT

        def _cb_cancel(self, _goal_handle):
            return CancelResponse.ACCEPT

        def _cb_execute(self, goal_handle):
            target_q = max(JOINT_MIN, min(JOINT_MAX, float(goal_handle.request.command.position)))
            req_effort = float(goal_handle.request.command.max_effort)
            force_n = req_effort if req_effort > 0.0 else self.default_force_n

            with self.lock:
                start_q = self.actual_q
                closing = target_q > start_q + 0.01
                self.target_q = target_q
                self.current_force_n = force_n
                self.busy = True
                self.grip_detected = False

            self._send_gz_target(target_q)
            begin = quiet_since = time.monotonic()
            deadline = begin + 6.0
            result = GripperCommand.Result()

            while rclpy.ok():
                time.sleep(0.02)
                now = time.monotonic()
                if goal_handle.is_cancel_requested:
                    with self.lock:
                        cur_q = self.actual_q
                        self.target_q = cur_q
                        self.busy = False
                    self._send_gz_target(cur_q)
                    goal_handle.canceled()
                    result.position = cur_q
                    result.effort = force_n
                    result.stalled = False
                    result.reached_goal = False
                    return result

                with self.lock:
                    cur_q = self.actual_q
                    cur_vel = abs(self.actual_vel)

                # 주기적으로 위치 명령 재송신 (Gazebo 재접속에도 안정)
                self._send_gz_target(target_q)

                err = abs(target_q - cur_q)
                if cur_vel > self.settle_vel:
                    quiet_since = now

                settled = (now - quiet_since >= self.settle_hold_s) and (now - begin >= 0.30)
                reached = (err <= 0.025) and (now - begin >= 0.18)

                if reached or settled or now >= deadline:
                    stalled = compute_physical_grip_stall(
                        target_q, cur_q, closing=closing, stall_gap_rad=self.stall_gap_rad
                    )
                    with self.lock:
                        self.busy = False
                        self.grip_detected = stalled
                        # 물체를 잡은 상태면 좌우 각 손가락이 현재 위치에서 균등하게 살짝 조여 마찰 파지 유지
                        if stalled:
                            hold_l = min(JOINT_MAX, self._last_actual_q + 0.05)
                            hold_r = min(JOINT_MAX, self._last_right_q + 0.05)
                            self.target_q = 0.5 * (hold_l + hold_r)
                            self._send_gz_target(hold_l, hold_r)
                    result.position = cur_q
                    result.effort = force_n
                    result.stalled = stalled
                    result.reached_goal = not stalled and (err <= 0.04)
                    if now >= deadline and not stalled and not result.reached_goal:
                        goal_handle.abort()
                    else:
                        goal_handle.succeed()
                    return result

            goal_handle.abort()
            return result

        def _cb_legacy_cmd(self, req, res):
            cmd = str(req.command).strip()
            if cmd == "o":
                w_mm = MAX_WIDTH_MM
            elif cmd == "c":
                w_mm = 0.0
            else:
                try:
                    dmm = int(cmd)
                except ValueError:
                    res.success = False
                    res.message = f"Unknown command: {cmd!r}"
                    return res
                w_mm = max(0.0, min(MAX_WIDTH_MM, dmm / 10.0))

            target_q = width_mm_to_joint_rad(w_mm, clamp_to_urdf=True)
            with self.lock:
                start_q = self.actual_q
                closing = target_q > start_q + 0.01
                self.target_q = target_q
                self.busy = True
                self.grip_detected = False
            self._send_gz_target(target_q)

            # 짧은 안정화 대기
            begin = quiet_since = time.monotonic()
            while time.monotonic() - begin < 2.5 and rclpy.ok():
                time.sleep(0.02)
                with self.lock:
                    cur_q = self.actual_q
                    cur_vel = abs(self.actual_vel)
                if cur_vel > self.settle_vel:
                    quiet_since = time.monotonic()
                if (time.monotonic() - quiet_since >= self.settle_hold_s and time.monotonic() - begin >= 0.25) or abs(target_q - cur_q) <= 0.025:
                    break
            with self.lock:
                stalled = compute_physical_grip_stall(
                    target_q, self.actual_q, closing=closing, stall_gap_rad=self.stall_gap_rad
                )
                self.busy = False
                self.grip_detected = stalled
            res.success = True
            res.message = f"width={joint_rad_to_width_mm(self.actual_q):.1f}mm grip={int(stalled)}"
            return res

    rclpy.init()
    node = GazeboRG2BridgeNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
