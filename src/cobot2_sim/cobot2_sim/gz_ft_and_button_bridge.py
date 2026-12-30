#!/usr/bin/env python3
"""Gazebo Harmonic 손목 F/T 센서 · 물리 스위치 패널 · CameraInfo 정렬 브리지 노드.

역할:
  1. `/sim/wrist_wrench` (`geometry_msgs/WrenchStamped`) 구독 → 초기 툴 자중 영점 보정 +
     EMA 필터 + `tf2` (`base_link ← tool0`) 회전 변환 → **`/rt_topic/external_tcp_force`**
     (`Float64MultiArray`, 50 Hz) 발행.
     → `m0609_arm.py` / `robot_tasks.py`의 `ForceExceed` 소프트 터치·`PRESS`·`safety_max_force_n`이
       실제 Gazebo 물리 접촉력으로 동작합니다.
  2. `/sim/switch_panel/joint_states` 구독 → `call_button_joint` / `lamp_switch_joint` 눌림 깊이
     (`>= 4 mm`) 감지 시 **`/sim/button_events`** (`std_msgs/String` JSON) 발행.
  3. `/camera/color/camera_info`를 `/camera/aligned_depth_to_color/camera_info`로 미러링하여
     `universal_seg_tools`와 `live_object.py` 양쪽 계약을 동시에 만족시킵니다.
"""

from __future__ import annotations

from collections import deque
import threading
import time
from typing import Deque, Dict, List, Optional

import numpy as np


def main() -> None:
    import rclpy
    from cobot2_msgs.msg import ButtonEvent
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import WrenchStamped
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo, JointState
    from std_msgs.msg import Float64MultiArray
    from std_srvs.srv import Trigger
    import tf2_ros

    class GazeboSensorBridgeNode(Node):
        def __init__(self):
            super().__init__("gz_ft_and_button_bridge")
            self.cb = ReentrantCallbackGroup()
            self.declare_parameter("ema_alpha", 0.25)
            self.declare_parameter("median_window", 5)
            self.declare_parameter("tare_samples", 25)
            self.declare_parameter("tare_warmup_s", 5.0)
            self.declare_parameter("button_press_m", 0.004)
            self.declare_parameter("auto_register_tcp", True)
            self.declare_parameter("tcp_name", "GripperDA_v2")
            self.declare_parameter("tcp_z_mm", 222.0)
            # 보수적 시뮬 프로파일용 F/T 노이즈 · 잔류 바이어스 · 출력 지연 파라미터 (기본값 0 = 이상적)
            self.declare_parameter("ft_noise_stddev_n", 0.0)
            self.declare_parameter("ft_bias_n", [0.0, 0.0, 0.0])
            self.declare_parameter("ft_latency_s", 0.0)

            self.alpha = float(self.get_parameter("ema_alpha").value)
            self.median_window = max(1, int(self.get_parameter("median_window").value))
            self.tare_samples = int(self.get_parameter("tare_samples").value)
            self.tare_warmup_s = float(self.get_parameter("tare_warmup_s").value)
            self.button_press_m = float(self.get_parameter("button_press_m").value)
            self.auto_register_tcp = bool(self.get_parameter("auto_register_tcp").value)
            self.tcp_name = str(self.get_parameter("tcp_name").value)
            self.tcp_z_mm = float(self.get_parameter("tcp_z_mm").value)
            self.ft_noise_stddev_n = max(0.0, float(self.get_parameter("ft_noise_stddev_n").value))
            bias_param = list(self.get_parameter("ft_bias_n").value or [0.0, 0.0, 0.0])
            self.ft_bias_n = np.array(
                [float(bias_param[i]) if i < len(bias_param) else 0.0 for i in range(3)],
                dtype=np.float64,
            )
            self.ft_latency_s = max(0.0, float(self.get_parameter("ft_latency_s").value))
            self._rng = np.random.default_rng()
            self._delay_q: Deque[tuple[float, List[float]]] = deque()
            self._start_t = time.monotonic()

            self.lock = threading.Lock()
            self._tare_buf: List[np.ndarray] = []
            self._bias: Optional[np.ndarray] = None
            self._med_buf: Deque[np.ndarray] = deque(maxlen=self.median_window)
            self._ema_force: Optional[np.ndarray] = None

            self._btn_pressed: Dict[str, bool] = {}
            self._btn_counts: Dict[str, int] = {}
            self._dsr_j3_rad: float = 0.0
            self._dsr_vel_max: float = 0.0

            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

            self.ft_pub = self.create_publisher(Float64MultiArray, "/rt_topic/external_tcp_force", 10)
            self.btn_pub = self.create_publisher(ButtonEvent, "/sim/button_events", 10)
            self.aligned_info_pub = self.create_publisher(
                CameraInfo, "/camera/aligned_depth_to_color/camera_info", 10
            )

            self.create_subscription(WrenchStamped, "/sim/wrist_wrench", self._on_wrench, 10)
            self.create_subscription(
                JointState, "/sim/switch_panel/joint_states", self._on_switch_joints, 10
            )
            self.create_subscription(
                JointState, "/dsr01/joint_states", self._on_dsr_joints, 10
            )
            self.create_subscription(
                CameraInfo,
                "/camera/color/camera_info",
                self._on_camera_info,
                qos_profile_sensor_data,
            )
            self.create_service(Trigger, "/sim/tare_ft", self._cb_tare, callback_group=self.cb)
            self.create_service(Trigger, "/sim/register_tcp", self._cb_register_tcp, callback_group=self.cb)

            self.get_logger().info(
                "gz_ft_and_button_bridge ready (/rt_topic/external_tcp_force, /sim/button_events, /sim/register_tcp)"
            )
            if self.auto_register_tcp:
                threading.Thread(target=self._ensure_emulator_tcp, args=(True,), daemon=True).start()

        def _on_dsr_joints(self, msg: JointState) -> None:
            if not msg.position or len(msg.position) < 3:
                return
            by_name = dict(zip(msg.name, msg.position))
            j3 = float(by_name.get("joint_3", msg.position[2]))
            vmax = max((abs(float(v)) for v in msg.velocity), default=0.0) if msg.velocity else 0.0
            with self.lock:
                self._dsr_j3_rad = j3
                self._dsr_vel_max = vmax

        def _cb_register_tcp(self, _req, res):
            ok, msg = self._ensure_emulator_tcp(wait_unfold=False)
            res.success = bool(ok)
            res.message = str(msg)
            return res

        def _ensure_emulator_tcp(self, wait_unfold: bool = False) -> tuple[bool, str]:
            """DRCF 3.0.1 에뮬레이터 초기 기동 시 빈 TCP(플랜지 Z=0)를 RG2 끝단 TCP로 자동 등록.

            중요(DRCF 3.0.1 에뮬레이터 특이점 회피):
              부팅 직후 원점 자세([0,0,0,0,0,0])에서 `set_current_tcp`를 호출하면 이후 첫 `amovel`이
              DRCF 내부 버퍼 오염으로 `index: 1908 (6038 deg/s)`을 유발하므로,
              `task_executor_node`가 관찰 자세로 전개한 직후 `/sim/register_tcp`를 호출합니다.
            """
            try:
                from dsr_msgs2.srv import ConfigCreateTcp, GetCurrentTcp, GetRobotState, SetCurrentTcp, SetRobotMode
            except Exception as e:
                self.get_logger().warn(f"dsr_msgs2 TCP 자동 등록 생략: {e}")
                return False, f"dsr_msgs2 unavailable: {e}"

            get_cli = self.create_client(GetCurrentTcp, "/dsr01/dsr_controller2/tcp/get_current_tcp", callback_group=self.cb)
            state_cli = self.create_client(GetRobotState, "/dsr01/dsr_controller2/system/get_robot_state", callback_group=self.cb)
            mode_cli = self.create_client(SetRobotMode, "/dsr01/dsr_controller2/system/set_robot_mode", callback_group=self.cb)
            create_cli = self.create_client(ConfigCreateTcp, "/dsr01/dsr_controller2/tcp/config_create_tcp", callback_group=self.cb)
            set_cli = self.create_client(SetCurrentTcp, "/dsr01/dsr_controller2/tcp/set_current_tcp", callback_group=self.cb)

            if not get_cli.wait_for_service(timeout_sec=25.0):
                self.get_logger().warn("DRCF TCP 서비스 대기 시간 초과 — 자동 등록 건너뜀")
                return False, "DRCF TCP service timeout"

            def _call(cli, req, timeout_s: float = 5.0):
                fut = cli.call_async(req)
                t0 = time.monotonic()
                while not fut.done() and time.monotonic() - t0 < timeout_s:
                    time.sleep(0.05)
                return fut.result() if fut.done() else None

            if wait_unfold:
                unfold_deadline = time.monotonic() + 25.0
                quiet_since = None
                while time.monotonic() < unfold_deadline:
                    with self.lock:
                        j3_abs = abs(self._dsr_j3_rad)
                    if j3_abs >= 0.55:
                        st_res = _call(state_cli, GetRobotState.Request(), timeout_s=2.0) if state_cli.service_is_ready() else None
                        if st_res is not None and st_res.robot_state == 1:
                            if quiet_since is None:
                                quiet_since = time.monotonic()
                            elif time.monotonic() - quiet_since >= 0.4:
                                break
                        else:
                            quiet_since = None
                    time.sleep(0.15)

            cur = _call(get_cli, GetCurrentTcp.Request())
            if cur is not None and cur.success and str(cur.info).strip() == self.tcp_name:
                self.get_logger().info(f"DRCF TCP 이미 활성화됨: {self.tcp_name}")
                return True, f"already active: {self.tcp_name}"

            # Doosan DRCF는 Manual(0) 모드에서만 TCP 생성/변경을 허용
            m0 = SetRobotMode.Request()
            m0.robot_mode = 0
            _call(mode_cli, m0)

            cr = ConfigCreateTcp.Request()
            cr.name = self.tcp_name
            cr.pos = [0.0, 0.0, self.tcp_z_mm, 0.0, 0.0, 0.0]
            _call(create_cli, cr)

            st = SetCurrentTcp.Request()
            st.name = self.tcp_name
            res_set = _call(set_cli, st)

            m1 = SetRobotMode.Request()
            m1.robot_mode = 1
            _call(mode_cli, m1)
            time.sleep(0.3)

            if res_set is not None and res_set.success:
                msg_ok = f"DRCF 에뮬레이터 TCP 자동 등록 완료: {self.tcp_name} (Z={self.tcp_z_mm:.1f} mm)"
                self.get_logger().info(msg_ok)
                return True, msg_ok
            msg_err = f"DRCF TCP 자동 등록 실패 ({self.tcp_name})"
            self.get_logger().warn(msg_err)
            return False, msg_err

        def _rotate_to_base(self, vec3: np.ndarray, src_frame: str) -> np.ndarray:
            frame = src_frame.strip("/") or "tool0"
            candidates = [frame]
            if frame != "tool0":
                candidates.append("tool0")
            for cand in candidates:
                try:
                    tf = self.tf_buffer.lookup_transform("base_link", cand, rclpy.time.Time())
                    q = tf.transform.rotation
                    rot = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                    return rot @ vec3
                except Exception:
                    continue
            return vec3

        def _on_wrench(self, msg: WrenchStamped) -> None:
            f_sensor = np.array(
                [msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z], dtype=np.float64
            )
            t_sensor = np.array(
                [msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z], dtype=np.float64
            )
            f_base = self._rotate_to_base(f_sensor, msg.header.frame_id or "tool0")
            t_base = self._rotate_to_base(t_sensor, msg.header.frame_id or "tool0")
            raw6 = np.concatenate([f_base, t_base])

            with self.lock:
                if self._bias is None:
                    if time.monotonic() - self._start_t >= self.tare_warmup_s:
                        self._tare_buf.append(raw6)
                    if len(self._tare_buf) >= self.tare_samples:
                        self._bias = np.mean(self._tare_buf, axis=0)
                        self.get_logger().info(
                            f"F/T 영점 보정 완료: bias_F=({self._bias[0]:.2f}, {self._bias[1]:.2f}, {self._bias[2]:.2f}) N"
                        )
                    net6 = np.zeros(6, dtype=np.float64)
                else:
                    net6 = raw6 - self._bias

                self._med_buf.append(net6)
                filtered6 = np.median(np.stack(self._med_buf, axis=0), axis=0)
                if self._ema_force is None:
                    self._ema_force = filtered6
                else:
                    self._ema_force = self.alpha * filtered6 + (1.0 - self.alpha) * self._ema_force
                out_vec = self._ema_force.copy()
                # 영점 보정 이후에도 잔류 바이어스·측정 노이즈가 남는 실기 최악 조건 모사
                if self._bias is not None:
                    out_vec[:3] += self.ft_bias_n
                    if self.ft_noise_stddev_n > 0.0:
                        out_vec[:3] += self._rng.normal(0.0, self.ft_noise_stddev_n, size=3)
                out = out_vec.tolist()

                now_mono = time.monotonic()
                if self.ft_latency_s > 0.0:
                    self._delay_q.append((now_mono, out))
                    publish_out: Optional[List[float]] = None
                    while self._delay_q and (now_mono - self._delay_q[0][0]) >= self.ft_latency_s:
                        _, publish_out = self._delay_q.popleft()
                else:
                    publish_out = out

            if publish_out is not None:
                out_msg = Float64MultiArray()
                out_msg.data = publish_out
                self.ft_pub.publish(out_msg)

        def _cb_tare(self, _req, res):
            with self.lock:
                self._tare_buf.clear()
                self._med_buf.clear()
                self._delay_q.clear()
                self._bias = None
                self._ema_force = None
                self._start_t = 0.0  # 수동 영점 요청 시 즉시 재수집
            res.success = True
            res.message = "손목 F/T 센서 영점 보정을 재시작했습니다."
            return res

        def _on_switch_joints(self, msg: JointState) -> None:
            for name, pos in zip(msg.name, msg.position):
                depth_m = float(pos)
                pressed = depth_m >= self.button_press_m
                prev = self._btn_pressed.get(name, False)
                if pressed != prev:
                    self._btn_pressed[name] = pressed
                    if pressed:
                        self._btn_counts[name] = self._btn_counts.get(name, 0) + 1
                    btn_name = name.replace("_joint", "")
                    out = ButtonEvent()
                    out.header.stamp = self.get_clock().now().to_msg()
                    out.header.frame_id = "base_link"
                    out.name = btn_name
                    out.pressed = bool(pressed)
                    out.displacement_m = float(depth_m)
                    self.btn_pub.publish(out)
                    self.get_logger().info(
                        f"물리 스위치 이벤트: {btn_name} pressed={pressed} "
                        f"depth={depth_m * 1000.0:.2f} mm (count={self._btn_counts.get(name, 0)})"
                    )

        def _on_camera_info(self, msg: CameraInfo) -> None:
            # aligned_depth_to_color 프레임 계약 미러링
            msg.header.frame_id = "camera_color_optical_frame"
            self.aligned_info_pub.publish(msg)

    rclpy.init()
    node = GazeboSensorBridgeNode()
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
