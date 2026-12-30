#!/usr/bin/env python3
"""M0609 어댑터(`m0609_arm.py`) 테스트 GUI / Mock / CLI 도구.

사용 예:
  # 1) 실기 없이 가짜(mock) dsr_controller2 + RT 토픽으로 GUI 점검
  #    (이동 중 STOP/취소, 가상 외력 +20N 주입, RT 끊기→폴백 전환, CSV 기록 확인 가능)
  python3 test_m0609_arm.py --mock

  # 2) 실기 또는 virtual 브링업 연결 GUI (버튼 클릭 전까지 움직이지 않음)
  python3 test_m0609_arm.py

  # 3) 터미널(SSH)에서 현재 경로(RT vs 폴백)·포즈·외력·상태만 실시간 확인 (움직이지 않음)
  python3 test_m0609_arm.py --status

  # 4) 헤드리스 자동 5종 회귀 검증 (수학/RT도착/외력정지/취소정지/폴백전환+CSV)
  python3 test_m0609_arm.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
from typing import List, Optional

from cobot2_control.m0609_arm import (
    ArmCanceled,
    ArmError,
    ArmForceExceeded,
    M0609Arm,
    ROBOT_STATE_NAMES,
    _self_test as _arm_math_self_test,
    pose_gap,
)


def _configure_local_dds() -> None:
    """`--mock`/`--self-test`는 로컬 전용이므로 유선 NIC 미연결 시에도 동작하도록 로컬 DDS 적용."""
    local_xml = Path(__file__).resolve().parent / "config" / "cyclonedds" / "cyclonedds.xml"
    if local_xml.is_file():
        os.environ["CYCLONEDDS_URI"] = f"file://{local_xml}"
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"


def _make_mock_dsr_node(namespace: str = "/dsr01", controller: str = "dsr_controller2"):
    """`dsr_controller2` 서비스 + `/rt_topic/*` 발행을 흉내 내는 경량 Mock 노드."""
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray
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

    ns = namespace.rstrip("/")
    ctrl = controller.strip("/")
    prefix = f"{ns}/{ctrl}/" if ns else f"/{ctrl}/"

    class MockDsrControllerNode(Node):
        def __init__(self):
            super().__init__("mock_dsr_controller2")
            self.cb = ReentrantCallbackGroup()
            self.lock = threading.Lock()
            self.pose = [400.0, 0.0, 300.0, 0.0, 180.0, 0.0]
            self.vel = [0.0] * 6
            self.joints = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
            self.force = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.robot_mode = 1
            self.robot_state = 1  # STANDBY
            self.tcp_name = "GripperDA_v2"
            self.rt_enabled = True
            self.stop_calls = 0

            self._target_pose: Optional[List[float]] = None
            self._target_joints: Optional[List[float]] = None
            self._move_speed = 30.0
            self._last_t = time.monotonic()

            self.rt_pubs = {
                key: self.create_publisher(Float64MultiArray, f"/rt_topic/{key}", 10)
                for key in (
                    "actual_tcp_position",
                    "actual_tcp_velocity",
                    "actual_joint_position",
                    "external_tcp_force",
                    "robot_state",
                )
            }

            self.create_service(GetCurrentPosx, prefix + "aux_control/get_current_posx", self._cb_posx, callback_group=self.cb)
            self.create_service(GetCurrentPosj, prefix + "aux_control/get_current_posj", self._cb_posj, callback_group=self.cb)
            self.create_service(GetToolForce, prefix + "aux_control/get_tool_force", self._cb_force, callback_group=self.cb)
            self.create_service(GetCurrentTcp, prefix + "tcp/get_current_tcp", self._cb_tcp, callback_group=self.cb)
            self.create_service(GetRobotMode, prefix + "system/get_robot_mode", self._cb_mode, callback_group=self.cb)
            self.create_service(GetRobotState, prefix + "system/get_robot_state", self._cb_state, callback_group=self.cb)
            self.create_service(CheckMotion, prefix + "motion/check_motion", self._cb_check_motion, callback_group=self.cb)
            self.create_service(MoveLine, prefix + "motion/move_line", self._cb_movel, callback_group=self.cb)
            self.create_service(MoveJoint, prefix + "motion/move_joint", self._cb_movej, callback_group=self.cb)
            self.create_service(MoveStop, prefix + "motion/move_stop", self._cb_stop, callback_group=self.cb)

            self.create_timer(0.02, self._tick, callback_group=self.cb)  # 50 Hz

        def set_external_force(self, fx: float, fy: float, fz: float) -> None:
            with self.lock:
                self.force = [float(fx), float(fy), float(fz), 0.0, 0.0, 0.0]

        def set_rt_enabled(self, enabled: bool) -> None:
            with self.lock:
                self.rt_enabled = bool(enabled)

        def _step_locked(self) -> None:
            now = time.monotonic()
            dt = max(0.0, min(0.1, now - self._last_t))
            self._last_t = now
            self.vel = [0.0] * 6

            if self._target_pose is not None:
                dx = [self._target_pose[i] - self.pose[i] for i in range(3)]
                dist = math.hypot(dx[0], dx[1], dx[2])
                step = self._move_speed * dt
                if dist <= step or dist < 1e-6:
                    self.pose = list(self._target_pose)
                    self._target_pose = None
                    self.robot_state = 1
                else:
                    scale = step / dist
                    for i in range(3):
                        self.pose[i] += dx[i] * scale
                        self.vel[i] = dx[i] / dist * self._move_speed
                    for i in range(3, 6):
                        self.pose[i] += (self._target_pose[i] - self.pose[i]) * min(1.0, scale * 2.0)
                    self.robot_state = 2
            elif self._target_joints is not None:
                dj = [self._target_joints[i] - self.joints[i] for i in range(6)]
                max_d = max(abs(v) for v in dj)
                step = self._move_speed * dt
                if max_d <= step or max_d < 1e-6:
                    self.joints = list(self._target_joints)
                    self._target_joints = None
                    self.robot_state = 1
                else:
                    scale = step / max_d
                    for i in range(6):
                        self.joints[i] += dj[i] * scale
                    self.robot_state = 2

        def _tick(self) -> None:
            with self.lock:
                self._step_locked()
                if not self.rt_enabled:
                    return
                snapshot = {
                    "actual_tcp_position": list(self.pose),
                    "actual_tcp_velocity": list(self.vel),
                    "actual_joint_position": list(self.joints),
                    "external_tcp_force": list(self.force),
                    "robot_state": [float(self.robot_state)],
                }
            for key, data in snapshot.items():
                msg = Float64MultiArray()
                msg.data = data
                self.rt_pubs[key].publish(msg)

        def _cb_posx(self, req, res):
            with self.lock:
                arr = Float64MultiArray()
                arr.data = list(self.pose) + [0.0]
                res.task_pos_info = [arr]
                res.success = True
            return res

        def _cb_posj(self, req, res):
            with self.lock:
                res.pos = list(self.joints)
                res.success = True
            return res

        def _cb_force(self, req, res):
            with self.lock:
                res.tool_force = list(self.force)
                res.success = True
            return res

        def _cb_tcp(self, req, res):
            with self.lock:
                res.info = self.tcp_name
                res.success = True
            return res

        def _cb_mode(self, req, res):
            with self.lock:
                res.robot_mode = self.robot_mode
                res.success = True
            return res

        def _cb_state(self, req, res):
            with self.lock:
                res.robot_state = self.robot_state
                res.success = True
            return res

        def _cb_check_motion(self, req, res):
            with self.lock:
                moving = (self._target_pose is not None) or (self._target_joints is not None)
                res.status = 2 if moving else 0
                res.success = True
            return res

        def _cb_movel(self, req, res):
            with self.lock:
                if req.mode == 1:
                    self._target_pose = [self.pose[i] + float(req.pos[i]) for i in range(6)]
                else:
                    self._target_pose = [float(v) for v in req.pos[:6]]
                self._target_joints = None
                self._move_speed = max(5.0, float(req.vel[0]))
                self.robot_state = 2
                self._last_t = time.monotonic()
                res.success = True
            return res

        def _cb_movej(self, req, res):
            with self.lock:
                if req.mode == 1:
                    self._target_joints = [self.joints[i] + float(req.pos[i]) for i in range(6)]
                else:
                    self._target_joints = [float(v) for v in req.pos[:6]]
                self._target_pose = None
                self._move_speed = max(5.0, float(req.vel))
                self.robot_state = 2
                self._last_t = time.monotonic()
                res.success = True
            return res

        def _cb_stop(self, req, res):
            with self.lock:
                self._target_pose = None
                self._target_joints = None
                self.vel = [0.0] * 6
                self.robot_state = 1
                self.stop_calls += 1
                res.success = True
            return res

    return MockDsrControllerNode()


def run_status_cli(arm: M0609Arm, record_path: Optional[str]) -> None:
    if record_path:
        arm.enable_recording(record_path)
        print(f"CSV 기록 중: {record_path}")
    print("실시간 M0609 상태 출력 중 (움직이지 않음, Ctrl+C 종료)")
    try:
        while True:
            try:
                pose = arm.get_pose()
                force = arm.get_tool_force()
                state = arm.get_robot_state()
                diag = arm.get_diagnostics()
                if record_path:
                    arm._record_event("status_sample")
                pos_hz = diag["rt_hz"].get("actual_tcp_position", 0.0)
                age_ms = diag["rt_age_ms"].get("actual_tcp_position")
                age_s = "--" if age_ms is None else f"{age_ms:.0f}ms"
                sname = ROBOT_STATE_NAMES.get(state, str(state))
                print(
                    f"\r[{diag['source']:16s} | RT {pos_hz:4.1f}Hz age={age_s:>5s} "
                    f"| fb={diag['fallback_calls']:3d}] "
                    f"XYZ=({pose[0]:6.1f},{pose[1]:6.1f},{pose[2]:6.1f}) "
                    f"F=({force[0]:5.1f},{force[1]:5.1f},{force[2]:5.1f})N "
                    f"state={sname}   ",
                    end="",
                    flush=True,
                )
            except ArmError as exc:
                print(f"\r대기/오류: {exc}        ", end="", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()
    finally:
        arm.disable_recording()


def run_gui(arm: M0609Arm, mock_node=None, record_path: Optional[str] = None) -> None:
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    mode_tag = "MOCK" if mock_node is not None else "REAL/BRINGUP"
    root.title(f"M0609 Arm Adapter Tester [{mode_tag}]")
    root.geometry("700x610")

    events: "queue.Queue[str]" = queue.Queue()
    cancel_event = threading.Event()
    worker_lock = threading.Lock()
    worker_busy = [False]
    recording = [False]
    fallback_in_flight = [False]

    def log(msg: str) -> None:
        events.put(f"[{time.strftime('%H:%M:%S')}] {msg}")

    if record_path:
        arm.enable_recording(record_path)
        recording[0] = True
        log(f"CSV 기록 시작: {record_path}")

    # 1) 상태 / 진단 패널
    top = ttk.LabelFrame(root, text=f"상태 및 진단 (RT vs 폴백) — {mode_tag}", padding=10)
    top.pack(fill="x", padx=10, pady=(10, 6))

    source_lbl = tk.Label(top, text="NONE", width=18, relief="groove", bg="#9e9e9e", fg="white", pady=4)
    source_lbl.grid(row=0, column=0, sticky="w")
    rt_info_var = tk.StringVar(value="RT: -- Hz | age: -- | fallback: 0")
    ttk.Label(top, textvariable=rt_info_var, font=("TkFixedFont", 10)).grid(
        row=0, column=1, columnspan=3, sticky="w", padx=10
    )

    pose_var = tk.StringVar(value="TCP: 대기 중...")
    force_var = tk.StringVar(value="Force: 대기 중...")
    state_var = tk.StringVar(value="State: UNKNOWN")
    ttk.Label(top, textvariable=pose_var, font=("TkFixedFont", 11, "bold")).grid(
        row=1, column=0, columnspan=4, sticky="w", pady=(8, 2)
    )
    ttk.Label(top, textvariable=force_var, font=("TkFixedFont", 10)).grid(
        row=2, column=0, columnspan=3, sticky="w"
    )
    ttk.Label(top, textvariable=state_var, font=("TkFixedFont", 10)).grid(
        row=2, column=3, sticky="e"
    )

    # 2) 이동 / 안전 제어 패널
    ctrl = ttk.LabelFrame(root, text="비동기 직선 이동 (amovel, sync_type=1) & 감시", padding=10)
    ctrl.pack(fill="x", padx=10, pady=6)

    vel_var = tk.DoubleVar(value=30.0)
    force_lim_var = tk.DoubleVar(value=15.0)
    step_var = tk.DoubleVar(value=20.0)

    row0 = ttk.Frame(ctrl)
    row0.pack(fill="x")
    ttk.Label(row0, text="속도(mm/s):").pack(side="left")
    ttk.Spinbox(row0, from_=5, to=100, increment=5, textvariable=vel_var, width=6).pack(side="left", padx=(4, 14))
    ttk.Label(row0, text="외력 정지(N, 0=끔):").pack(side="left")
    ttk.Spinbox(row0, from_=0, to=50, increment=5, textvariable=force_lim_var, width=6).pack(side="left", padx=(4, 14))
    ttk.Label(row0, text="이동 폭(mm):").pack(side="left")
    ttk.Spinbox(row0, from_=5, to=80, increment=5, textvariable=step_var, width=6).pack(side="left", padx=4)

    def _run_async_move(dx: float, dy: float, dz: float) -> None:
        with worker_lock:
            if worker_busy[0]:
                log("이미 이동 중입니다. STOP 후 다시 시도하세요.")
                return
            worker_busy[0] = True
            cancel_event.clear()

        vel = float(vel_var.get())
        f_lim = float(force_lim_var.get())
        max_f = f_lim if f_lim > 0.0 else None

        def _work():
            try:
                cur = arm.get_pose()
                target = list(cur)
                target[0] += dx
                target[1] += dy
                target[2] += dz
                log(
                    f"MOVE_LINE -> ({target[0]:.1f}, {target[1]:.1f}, {target[2]:.1f}) "
                    f"vel={vel:.0f} mm/s, max_force_delta={max_f}"
                )
                end_pose = arm.move_line(
                    target,
                    vel=vel,
                    max_force_delta_n=max_f,
                    cancel_event=cancel_event,
                )
                log(f"ARRIVED: ({end_pose[0]:.1f}, {end_pose[1]:.1f}, {end_pose[2]:.1f})")
            except ArmCanceled as exc:
                log(f"CANCELED: {exc}")
            except ArmForceExceeded as exc:
                log(f"FORCE STOP: {exc}")
            except ArmError as exc:
                log(f"ERROR: {exc}")
            finally:
                with worker_lock:
                    worker_busy[0] = False

        threading.Thread(target=_work, daemon=True).start()

    def _stop_now() -> None:
        cancel_event.set()
        log("STOP / 취소 요청!")

        def _do_stop():
            try:
                arm.stop()
            except ArmError as exc:
                log(f"STOP 오류: {exc}")

        threading.Thread(target=_do_stop, daemon=True).start()

    def _check_ready() -> None:
        def _work():
            try:
                info = arm.check_ready()
                log(f"check_ready OK: tcp={info['tcp']}, mode={info['mode']}, state={info['state']}")
            except ArmError as exc:
                log(f"check_ready 실패: {exc}")

        threading.Thread(target=_work, daemon=True).start()

    def _toggle_record() -> None:
        if not recording[0]:
            path = Path("results") / f"arm_log_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            arm.enable_recording(path)
            recording[0] = True
            rec_btn.configure(text="CSV 기록 중지")
            log(f"CSV 기록 시작: {path}")
        else:
            arm.disable_recording()
            recording[0] = False
            rec_btn.configure(text="CSV 기록 시작")
            log("CSV 기록 중지")

    btns = ttk.Frame(ctrl)
    btns.pack(fill="x", pady=(10, 0))
    ttk.Button(btns, text="Z +", width=6, command=lambda: _run_async_move(0, 0, step_var.get())).pack(side="left", padx=2)
    ttk.Button(btns, text="Z -", width=6, command=lambda: _run_async_move(0, 0, -step_var.get())).pack(side="left", padx=2)
    ttk.Button(btns, text="X +", width=6, command=lambda: _run_async_move(step_var.get(), 0, 0)).pack(side="left", padx=2)
    ttk.Button(btns, text="X -", width=6, command=lambda: _run_async_move(-step_var.get(), 0, 0)).pack(side="left", padx=2)
    ttk.Button(btns, text="Y +", width=6, command=lambda: _run_async_move(0, step_var.get(), 0)).pack(side="left", padx=2)
    ttk.Button(btns, text="Y -", width=6, command=lambda: _run_async_move(0, -step_var.get(), 0)).pack(side="left", padx=2)
    tk.Button(
        btns,
        text="STOP / 취소",
        bg="#c62828",
        fg="white",
        activebackground="#b71c1c",
        activeforeground="white",
        padx=12,
        command=_stop_now,
    ).pack(side="right", padx=2)

    tools = ttk.Frame(ctrl)
    tools.pack(fill="x", pady=(8, 0))
    ttk.Button(tools, text="check_ready() 점검", command=_check_ready).pack(side="left", padx=2)
    rec_btn = ttk.Button(
        tools,
        text="CSV 기록 중지" if recording[0] else "CSV 기록 시작",
        command=_toggle_record,
    )
    rec_btn.pack(side="left", padx=6)

    # 3) Mock 전용 주입 패널
    if mock_node is not None:
        mock_frame = ttk.LabelFrame(root, text="Mock 주입 도구 (이동 중 실시간 테스트)", padding=10)
        mock_frame.pack(fill="x", padx=10, pady=6)
        rt_var = tk.BooleanVar(value=True)

        def _toggle_rt():
            mock_node.set_rt_enabled(rt_var.get())
            log(f"MOCK RT 토픽 송출: {'ON' if rt_var.get() else 'OFF (0.5s 후 폴백 전환)'}")

        def _inject_force(fz: float):
            mock_node.set_external_force(0.0, 0.0, fz)
            log(f"MOCK 가상 외력 설정: Fz = {fz:.1f} N")

        ttk.Checkbutton(
            mock_frame, text="RT 토픽 송출 ON", variable=rt_var, command=_toggle_rt
        ).pack(side="left", padx=4)
        ttk.Button(mock_frame, text="외력 +20 N 주입", command=lambda: _inject_force(20.0)).pack(
            side="left", padx=4
        )
        ttk.Button(mock_frame, text="외력 0 N 리셋", command=lambda: _inject_force(0.0)).pack(
            side="left", padx=4
        )

    # 4) 로그 창
    log_frame = ttk.LabelFrame(root, text="이벤트 로그", padding=8)
    log_frame.pack(fill="both", expand=True, padx=10, pady=(6, 10))
    log_text = tk.Text(log_frame, height=11, state="disabled", font=("TkFixedFont", 9))
    scroll = ttk.Scrollbar(log_frame, command=log_text.yview)
    log_text.configure(yscrollcommand=scroll.set)
    log_text.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")

    def _poll():
        # 비이동 상태에서 RT가 끊겼다면 1회씩만 폴백 조회 (미연결 시 스레드 누적 방지)
        diag = arm.get_diagnostics()
        if (
            not worker_busy[0]
            and not fallback_in_flight[0]
            and not diag["rt_fresh"].get("actual_tcp_position", False)
        ):
            fallback_in_flight[0] = True

            def _refresh_fallback():
                try:
                    arm.get_pose(timeout=0.4)
                    arm.get_tool_force(timeout=0.4)
                    arm.get_robot_state(timeout=0.4)
                except ArmError:
                    pass
                finally:
                    fallback_in_flight[0] = False

            threading.Thread(target=_refresh_fallback, daemon=True).start()

        src = diag["source"]
        if src == "rt_topic":
            source_lbl.configure(text="RT TOPIC", bg="#1976d2", fg="white")
        elif src == "service_fallback":
            source_lbl.configure(text="SERVICE FALLBACK", bg="#ef6c00", fg="white")
        else:
            source_lbl.configure(text="WAITING", bg="#9e9e9e", fg="white")

        pos_hz = diag["rt_hz"].get("actual_tcp_position", 0.0)
        age_ms = diag["rt_age_ms"].get("actual_tcp_position")
        age_txt = "--" if age_ms is None else f"{age_ms:.0f} ms"
        rt_info_var.set(f"RT: {pos_hz:.1f} Hz | age: {age_txt} | fallback: {diag['fallback_calls']}")

        if diag["pose"] is not None:
            p = diag["pose"]
            pose_var.set(
                f"TCP: X={p[0]:6.1f}  Y={p[1]:6.1f}  Z={p[2]:6.1f} mm | "
                f"R=({p[3]:5.1f}, {p[4]:5.1f}, {p[5]:5.1f}) deg"
            )
        if diag["force"] is not None:
            f = diag["force"]
            d_txt = "--" if diag["force_delta_n"] is None else f"{diag['force_delta_n']:.1f} N"
            force_var.set(f"Force: ({f[0]:5.1f}, {f[1]:5.1f}, {f[2]:5.1f}) N | ΔF={d_txt}")
        state_var.set(f"State: {diag['robot_state_name']} | moving={diag['moving']}")

        while True:
            try:
                line = events.get_nowait()
            except queue.Empty:
                break
            log_text.configure(state="normal")
            log_text.insert("end", line + "\n")
            log_text.see("end")
            log_text.configure(state="disabled")

        root.after(120, _poll)

    def _on_close():
        cancel_event.set()
        arm.disable_recording()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    log("준비 완료. 버튼 클릭 전까지 로봇은 움직이지 않습니다.")
    root.after(120, _poll)
    root.mainloop()


def run_self_test() -> None:
    """헤드리스 자동 5종 회귀 검증."""
    _arm_math_self_test()

    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init()
    mock_node = _make_mock_dsr_node()
    client_node = rclpy.create_node("m0609_arm_tester")
    cb = ReentrantCallbackGroup()

    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(mock_node)
    ex.add_node(client_node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    arm = M0609Arm(
        client_node,
        use_rt_topics=True,
        rt_stale_s=0.25,
        spin_fn=time.sleep,  # 백그라운드 MultiThreadedExecutor가 스핀 중
        callback_group=cb,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "arm_test.csv"
        try:
            arm.enable_recording(csv_path)

            # RT 초기 수신 대기
            t0 = time.monotonic()
            while not arm.get_diagnostics()["rt_fresh"]["actual_tcp_position"]:
                if time.monotonic() - t0 > 2.0:
                    raise AssertionError("RT topic did not arrive in time")
                time.sleep(0.02)

            # 1) check_ready + RT 경로 확인
            ready = arm.check_ready()
            assert ready["tcp"] == "GripperDA_v2"
            assert arm.get_diagnostics()["source"] == "rt_topic"
            assert arm.get_diagnostics()["fallback_calls"] == 0

            # 2) RT 기반 move_line 정상 도착
            target = [420.0, 0.0, 300.0, 0.0, 180.0, 0.0]
            end_pose = arm.move_line(target, vel=60.0, settle_s=0.15, min_wait_s=0.1)
            d_mm, a_deg = pose_gap(end_pose, target)
            assert d_mm < 2.0 and a_deg < 2.0, (d_mm, a_deg)
            assert arm.get_diagnostics()["fallback_calls"] == 0, "RT 경로에서 불필요한 폴백 발생"
            print("Case 1 (RT move_line arrival, 0 fallback) OK")

            # 3) 이동 중 외력 초과 -> 자동 move_stop + ArmForceExceeded
            stops_before = mock_node.stop_calls
            def _bump_force():
                time.sleep(0.15)
                mock_node.set_external_force(0.0, 0.0, 22.0)

            threading.Thread(target=_bump_force, daemon=True).start()
            caught_force = False
            try:
                arm.move_line(
                    [420.0, 0.0, 220.0, 0.0, 180.0, 0.0],
                    vel=40.0,
                    max_force_delta_n=15.0,
                    settle_s=0.15,
                    min_wait_s=0.1,
                )
            except ArmForceExceeded as exc:
                caught_force = exc.delta_n > 15.0
            assert caught_force, "ArmForceExceeded not raised"
            assert mock_node.stop_calls > stops_before
            mock_node.set_external_force(0.0, 0.0, 0.0)
            print("Case 2 (force exceeded -> auto move_stop) OK")

            # 4) 이동 중 cancel_event -> 자동 move_stop + ArmCanceled
            stops_before = mock_node.stop_calls
            ev = threading.Event()
            threading.Timer(0.15, ev.set).start()
            caught_cancel = False
            try:
                arm.move_line(
                    [500.0, 0.0, 300.0, 0.0, 180.0, 0.0],
                    vel=40.0,
                    cancel_event=ev,
                    settle_s=0.15,
                    min_wait_s=0.1,
                )
            except ArmCanceled:
                caught_cancel = True
            assert caught_cancel, "ArmCanceled not raised"
            assert mock_node.stop_calls > stops_before
            print("Case 3 (cancel_event -> auto move_stop) OK")

            # 5) RT 토픽 끊김 -> 서비스 폴백 전환 + 정상 도착
            mock_node.set_rt_enabled(False)
            time.sleep(0.35)  # rt_stale_s(0.25s) 경과 대기
            fb_target = [430.0, 10.0, 300.0, 0.0, 180.0, 0.0]
            end_pose = arm.move_line(fb_target, vel=80.0, settle_s=0.15, min_wait_s=0.1)
            d_mm, _ = pose_gap(end_pose, fb_target)
            assert d_mm < 2.0
            diag = arm.get_diagnostics()
            assert diag["source"] == "service_fallback"
            assert diag["fallback_calls"] > 0
            print(f"Case 4 (RT drop -> service_fallback, calls={diag['fallback_calls']}) OK")

            # 6) CSV 기록 내용 확인
            arm.disable_recording()
            with open(csv_path, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            events_logged = {r["event"] for r in rows}
            sources_logged = {r["source"] for r in rows}
            assert "move_line_done" in events_logged
            assert "move_line_force_exceeded" in events_logged
            assert "move_line_canceled" in events_logged
            assert "rt_topic" in sources_logged and "service_fallback" in sources_logged
            print(f"Case 5 (CSV recording verified: {len(rows)} rows) OK")
            print("ALL M0609 ARM SELF-TESTS PASSED!")
        finally:
            arm.disable_recording()
            ex.shutdown()
            mock_node.destroy_node()
            client_node.destroy_node()
            rclpy.try_shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="M0609 비동기 어댑터 테스트 GUI/CLI")
    parser.add_argument("--mock", action="store_true", help="내장 가짜(mock) dsr_controller2로 실행")
    parser.add_argument("--status", action="store_true", help="GUI 없이 상태/진단만 실시간 출력")
    parser.add_argument("--self-test", action="store_true", help="헤드리스 자동 회귀 검증")
    parser.add_argument("--record", default=None, help="CSV 기록 파일 경로 (선택)")
    parser.add_argument("--namespace", default="/dsr01", help="로봇 네임스페이스 (기본: /dsr01)")
    args = parser.parse_args()

    if args.self_test:
        _configure_local_dds()
        run_self_test()
        return

    if args.mock:
        _configure_local_dds()

    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor

    try:
        rclpy.init()
        mock_node = _make_mock_dsr_node(namespace=args.namespace) if args.mock else None
        client_node = rclpy.create_node("m0609_arm_tester")
        cb = ReentrantCallbackGroup()
        arm = M0609Arm(
            client_node,
            namespace=args.namespace,
            use_rt_topics=True,
            spin_fn=time.sleep,
            callback_group=cb,
        )
    except Exception as exc:
        print(
            f"[오류] ROS 2 노드 초기화 실패: {exc}\n"
            "  힌트: 유선 NIC 미연결 시 임시 실행:\n"
            "        CYCLONEDDS_URI=\"file://$PWD/config/cyclonedds/cyclonedds.xml\" python3 test_m0609_arm.py",
            file=sys.stderr,
        )
        rclpy.try_shutdown()
        sys.exit(1)

    executor = MultiThreadedExecutor(num_threads=4)
    if mock_node is not None:
        executor.add_node(mock_node)
    executor.add_node(client_node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        if args.status:
            run_status_cli(arm, args.record)
        else:
            run_gui(arm, mock_node=mock_node, record_path=args.record)
    finally:
        arm.disable_recording()
        executor.shutdown()
        if mock_node is not None:
            mock_node.destroy_node()
        client_node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
