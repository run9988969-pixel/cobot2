#!/usr/bin/env python3
"""OnRobot RG2 fork(`feat/rg2-status-and-action`) 점검용 GUI / Mock / CLI 도구.

사용 예:
  # 1) 실기 브링업 연결 GUI (움직임은 버튼 클릭 시에만 실행)
  python3 test_rg2_fork.py

  # 2) 실기 없이 가짜(mock) 드라이버로 GUI/액션/취소 흐름 미리 점검
  python3 test_rg2_fork.py --mock

  # 3) 터미널(SSH)에서 상태 토픽만 실시간 확인 (움직이지 않음)
  python3 test_rg2_fork.py --status

  # 4) 헤드리스 자동 mock 회귀 검증
  python3 test_rg2_fork.py --self-test
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import math
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Optional

from cobot2_control.rg2_gripper import MAX_WIDTH_MM, joint_rad_to_width_mm, width_mm_to_joint_rad

GSTA_BITS = (
    (0, "BUSY"),
    (1, "GRIP"),
    (2, "S1_P"),
    (3, "S1_T"),
    (4, "S2_P"),
    (5, "S2_T"),
    (6, "SAFETY"),
)


def decode_status(msg) -> dict:
    """`OnRobotRGInput` 메시지를 사람이 읽기 쉬운 딕셔너리로 변환합니다."""
    gfof_raw = int(msg.gfof)
    gfof_signed = gfof_raw - 0x10000 if gfof_raw >= 0x8000 else gfof_raw
    gsta = int(msg.gsta)
    return {
        "gfof_mm": gfof_signed / 10.0,
        "ggwd_mm": int(msg.ggwd) / 10.0,
        "gwdf_mm": int(msg.gwdf) / 10.0,
        "gsta": gsta,
        "bits": {name: bool(gsta & (1 << bit)) for bit, name in GSTA_BITS},
    }


def _make_mock_node(action_name: str):
    """가짜(mock) RG2 하드웨어 백엔드를 붙인 실제 `OnRobotRGNode` 인스턴스를 생성합니다."""
    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.node import Node
    from rclpy.time import Time
    from control_msgs.action import GripperCommand
    from onrobot_rg_msgs.msg import OnRobotRGOutput
    from onrobot_rg_msgs.srv import SetCommand
    from onrobot_rg_control.OnRobotRGControllerServer import OnRobotRGNode

    class FakeGripper:
        """이동 시간(약 0.6s)과 가상 물체 파지를 흉내 내는 경량 테스트 백엔드."""

        def __init__(self, node):
            self.node = node
            self.lock = threading.Lock()
            self.angle = node.widthToJointValue(0.085)
            self.target = self.angle
            self.busy = 0
            self.grip = 0
            self.last_force_n = 0.0
            self.last_cmd_type = 0
            self.virtual_object_mm: Optional[float] = None
            self.safety_flags = {"s1_p": 0, "s1_t": 0, "s2_p": 0, "s2_t": 0, "safety": 0}
            self._speed_rad_s = 1.6  # ~0.6~0.8초 이동 (UI에서 BUSY/Cancel 확인하기 좋음)
            self._last_t = time.monotonic()

        def set_virtual_object_mm(self, width_mm: Optional[float]) -> None:
            with self.lock:
                self.virtual_object_mm = width_mm

        def sendCommand(self, force: float, joint_angle: float, command_type: int) -> None:
            with self.lock:
                self.last_force_n = float(force)
                self.last_cmd_type = int(command_type)
                if command_type == 8:
                    self.busy = 0
                    self.target = self.angle
                    return
                self.target = float(joint_angle)
                self.busy = 1
                self.grip = 0
                self._last_t = time.monotonic()

        def _step_locked(self) -> None:
            now = time.monotonic()
            dt = max(0.0, min(0.1, now - self._last_t))
            self._last_t = now
            if not self.busy:
                return
            stop_angle = self.target
            hit_object = False
            # 물체는 파지(완전 닫힘) 때만 손가락 사이에 있습니다. 이동용으로 좁힐 때는 비어 있습니다.
            closing_to_grasp = joint_rad_to_width_mm(self.target) <= 5.0
            if self.virtual_object_mm is not None and closing_to_grasp and self.target > self.angle:
                obj_angle = self.node.widthToJointValue(self.virtual_object_mm * 0.001)
                if self.target > obj_angle >= self.angle:
                    stop_angle = obj_angle
                    hit_object = True
            diff = stop_angle - self.angle
            step = self._speed_rad_s * dt
            if abs(diff) <= step:
                self.angle = stop_angle
                self.busy = 0
                self.grip = 1 if hit_object else 0
            else:
                self.angle += step if diff > 0 else -step

        def getStatus(self) -> dict:
            with self.lock:
                self._step_locked()
                w_mm = joint_rad_to_width_mm(self.angle)
                return {
                    "offset": 0.0,
                    "depth": 0.0,
                    "relative_depth": 0.0,
                    "relative_width": w_mm,
                    "width": w_mm,
                    "joint_angle": self.angle,
                    "busy": self.busy,
                    "grip": self.grip,
                    **self.safety_flags,
                }

        def disconnectFromDevice(self) -> None:
            pass

        def restartPowerCycle(self) -> None:
            with self.lock:
                for k in self.safety_flags:
                    self.safety_flags[k] = 0
                self.busy = 0

    class MockOnRobotRGNode(OnRobotRGNode):
        def __init__(self):
            Node.__init__(self, "OnRobotRGControllerMock")
            self.reentrant = ReentrantCallbackGroup()
            self.declare_parameter("/onrobot/gripper", value="rg2")
            self.declare_parameter("/onrobot/control", value="mock")
            self.declare_parameter("/onrobot/offset", value=0)
            self.declare_parameter("/onrobot/action_name", value=action_name)
            self.initParams()
            self.time = Time()
            self.command = OnRobotRGOutput()
            self.command.rgfr = self.default_force
            self.stop = False
            self.status = None
            self._goal_lock = threading.Lock()
            self._goal_active = False
            self.logger = rclpy.logging.get_logger("OnRobotRGMock")
            self.gripper = FakeGripper(self)
            self.set_command_srv = self.create_service(
                SetCommand,
                "/onrobot/sendCommand",
                self.sendCommandCallback,
                callback_group=self.reentrant,
            )
            from std_srvs.srv import Trigger

            self.restart_power_srv = self.create_service(
                Trigger,
                "/onrobot/restartPower",
                self.restartPowerCycle,
                callback_group=self.reentrant,
            )
            self.gripper_srv = rclpy.action.ActionServer(
                self,
                GripperCommand,
                self.action_name,
                callback_group=self.reentrant,
                goal_callback=self.goal_callback,
                cancel_callback=self.cancel_callback,
                execute_callback=self.execute_callback,
            )
            self.jointPub = self.create_timer(1.0 / self.publish_freq, self.getStatus)

    return MockOnRobotRGNode()


class RG2TestClient:
    """`/onrobot/status`, `GripperCommand` 액션, `/onrobot/sendCommand` 비동기 클라이언트."""

    def __init__(self, action_name: str, status_topic: str = "/onrobot/status", record_csv: Optional[str] = None):
        import rclpy
        from rclpy.action import ActionClient
        from onrobot_rg_msgs.msg import OnRobotRGInput
        from onrobot_rg_msgs.srv import SetCommand
        from control_msgs.action import GripperCommand
        from std_srvs.srv import Trigger

        self._GripperCommand = GripperCommand
        self._SetCommand = SetCommand
        self._Trigger = Trigger
        self.node = rclpy.create_node("rg2_fork_tester")
        self.action_name = action_name
        self.lock = threading.Lock()
        self.latest_status: Optional[dict] = None
        self.last_status_time: float = 0.0
        self.status_times = deque(maxlen=40)
        self.active_goal_handle = None
        self.events: "queue.Queue[str]" = queue.Queue()
        self.latest_result: Optional[dict] = None
        self.current_label: str = "빈손"
        self._last_cmd_meta: tuple[float, float] = (0.0, 0.0)
        self.csv_path: Optional[Path] = Path(record_csv) if record_csv else None
        self.log_path: Optional[Path] = self.csv_path.with_suffix(".log") if self.csv_path else None
        if self.csv_path is not None:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.csv_path.exists():
                with self.csv_path.open("w", newline="", encoding="utf-8") as fp:
                    csv.writer(fp).writerow([
                        "timestamp", "label", "event", "target_width_mm", "target_force_n",
                        "status", "gwdf_mm", "ggwd_mm", "gfof_mm", "result_width_mm",
                        "reached", "stalled", "BUSY", "GRIP", "S1_P", "S1_T", "S2_P", "S2_T", "SAFETY", "note",
                    ])

        self.node.create_subscription(OnRobotRGInput, status_topic, self._on_status, 10)
        self.action_client = ActionClient(self.node, GripperCommand, action_name)
        self.legacy_client = self.node.create_client(SetCommand, "/onrobot/sendCommand")
        self.restart_client = self.node.create_client(Trigger, "/onrobot/restartPower")

    def _on_status(self, msg) -> None:
        now = time.monotonic()
        decoded = decode_status(msg)
        with self.lock:
            self.latest_status = decoded
            self.last_status_time = now
            self.status_times.append(now)

    def get_snapshot(self) -> tuple[Optional[dict], float, float]:
        with self.lock:
            if not self.status_times:
                return None, float("inf"), 0.0
            age = time.monotonic() - self.last_status_time
            if len(self.status_times) >= 2:
                span = self.status_times[-1] - self.status_times[0]
                hz = (len(self.status_times) - 1) / span if span > 1e-6 else 0.0
            else:
                hz = 0.0
            return self.latest_status, age, hz

    def set_label(self, text: str) -> None:
        with self.lock:
            self.current_label = (text or "").strip() or "미지정"

    def get_label(self) -> str:
        with self.lock:
            return self.current_label

    def _append_csv(
        self,
        event: str,
        *,
        target_w: Optional[float] = None,
        target_f: Optional[float] = None,
        status_str: str = "",
        res_w: Optional[float] = None,
        reached: Optional[bool] = None,
        stalled: Optional[bool] = None,
        note: str = "",
    ) -> None:
        if self.csv_path is None:
            return
        snap, _, _ = self.get_snapshot()
        bits = (snap or {}).get("bits", {})
        row = [
            time.strftime("%Y-%m-%d %H:%M:%S"),
            self.get_label(),
            event,
            "" if target_w is None else f"{target_w:.1f}",
            "" if target_f is None else f"{target_f:.1f}",
            status_str,
            "" if snap is None else f"{snap['gwdf_mm']:.1f}",
            "" if snap is None else f"{snap['ggwd_mm']:.1f}",
            "" if snap is None else f"{snap['gfof_mm']:.1f}",
            "" if res_w is None else f"{res_w:.1f}",
            "" if reached is None else str(bool(reached)),
            "" if stalled is None else str(bool(stalled)),
            int(bool(bits.get("BUSY", False))),
            int(bool(bits.get("GRIP", False))),
            int(bool(bits.get("S1_P", False))),
            int(bool(bits.get("S1_T", False))),
            int(bool(bits.get("S2_P", False))),
            int(bool(bits.get("S2_T", False))),
            int(bool(bits.get("SAFETY", False))),
            note,
        ]
        try:
            with self.csv_path.open("a", newline="", encoding="utf-8") as fp:
                csv.writer(fp).writerow(row)
        except Exception:
            pass

    def log(self, text: str) -> None:
        ts = time.strftime("%H:%M:%S")
        lbl = self.get_label()
        line = f"[{ts}] [{lbl}] {text}"
        self.events.put(line)
        if self.log_path is not None:
            try:
                with self.log_path.open("a", encoding="utf-8") as fp:
                    fp.write(line + "\n")
            except Exception:
                pass

    def record_snapshot(self, note: str = "수동 스냅샷") -> None:
        snap, _, _ = self.get_snapshot()
        if snap is None:
            self.log("SNAPSHOT: 아직 /onrobot/status 수신 전")
            return
        btxt = " ".join(f"{k}={int(v)}" for k, v in snap["bits"].items())
        self.log(f"SNAPSHOT gwdf={snap['gwdf_mm']:.1f}mm ggwd={snap['ggwd_mm']:.1f}mm gfof={snap['gfof_mm']:.1f}mm | {btxt}")
        self._append_csv("SNAPSHOT", note=note)

    def send_action(self, width_mm: float, force_n: float) -> None:
        if not self.action_client.wait_for_server(timeout_sec=1.5):
            self.log(f"ERROR: 액션 서버 없음 ({self.action_name})")
            return
        goal = self._GripperCommand.Goal()
        # 실물 RG2는 0 mm가 +0.8497 rad이므로 URDF 0.7854 rad로 자르지 않고 전체 스트로크 전달
        goal.command.position = width_mm_to_joint_rad(width_mm, clamp_to_urdf=False)
        goal.command.max_effort = float(force_n)
        self._last_cmd_meta = (float(width_mm), float(force_n))
        self.log(
            f"ACTION GOAL -> width={width_mm:.1f} mm ({goal.command.position:.3f} rad), "
            f"max_effort={force_n:.1f} N"
        )
        self._append_csv("ACTION_GOAL", target_w=width_mm, target_f=force_n)
        fut = self.action_client.send_goal_async(goal)
        fut.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, fut) -> None:
        try:
            gh = fut.result()
        except Exception as exc:
            self.log(f"ERROR: goal 전송 실패 ({exc})")
            return
        if not gh.accepted:
            self.log("GOAL REJECTED")
            return
        with self.lock:
            self.active_goal_handle = gh
        rfut = gh.get_result_async()
        rfut.add_done_callback(self._on_result)

    def _on_result(self, fut) -> None:
        with self.lock:
            self.active_goal_handle = None
        try:
            wrapped = fut.result()
        except Exception as exc:
            self.log(f"ERROR: result 수신 실패 ({exc})")
            return
        status_names = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}
        status_str = status_names.get(wrapped.status, f"STATUS_{wrapped.status}")
        res = wrapped.result
        w_mm = joint_rad_to_width_mm(res.position)
        summary = {
            "status": wrapped.status,
            "status_str": status_str,
            "width_mm": w_mm,
            "effort": float(res.effort),
            "reached_goal": bool(res.reached_goal),
            "stalled": bool(res.stalled),
        }
        with self.lock:
            self.latest_result = summary
        self.log(
            f"RESULT [{status_str}] width={w_mm:.1f} mm, effort={res.effort:.1f} N, "
            f"reached={res.reached_goal}, stalled={res.stalled}"
        )
        tw, tf = self._last_cmd_meta
        self._append_csv(
            "ACTION_RESULT",
            target_w=tw,
            target_f=tf,
            status_str=status_str,
            res_w=w_mm,
            reached=res.reached_goal,
            stalled=res.stalled,
        )

    def cancel_active(self) -> None:
        with self.lock:
            gh = self.active_goal_handle
        if gh is None:
            self.log("CANCEL: 현재 진행 중인 액션 없음")
            return
        self.log("CANCEL 요청 전송 (rctr=8)")
        gh.cancel_goal_async()

    def send_legacy(self, cmd: str) -> None:
        if not self.legacy_client.wait_for_service(timeout_sec=1.5):
            self.log("ERROR: /onrobot/sendCommand 서비스 없음")
            return
        req = self._SetCommand.Request()
        req.command = str(cmd)
        self.log(f"LEGACY /onrobot/sendCommand -> {cmd!r}")
        fut = self.legacy_client.call_async(req)

        def _done(f):
            try:
                res = f.result()
                self.log(f"LEGACY 응답: success={res.success}, message={res.message!r}")
            except Exception as exc:
                self.log(f"ERROR: LEGACY 호출 실패 ({exc})")

        fut.add_done_callback(_done)

    def send_restart_power(self) -> None:
        if not self.restart_client.wait_for_service(timeout_sec=1.5):
            self.log("ERROR: /onrobot/restartPower 서비스 없음")
            return
        self.log("SAFETY RESET: /onrobot/restartPower 호출 (Compute Box 2~3초 재부팅)...")
        fut = self.restart_client.call_async(self._Trigger.Request())

        def _done(f):
            try:
                res = f.result()
                self.log(f"RESTART 응답: success={res.success}, message={res.message!r}")
            except Exception as exc:
                self.log(f"ERROR: RESTART 호출 실패 ({exc})")

        fut.add_done_callback(_done)


def run_status_cli(client: RG2TestClient, executor, spin_thread: threading.Thread) -> None:
    print("실시간 /onrobot/status 출력 중 (움직이지 않음, Ctrl+C 종료)")
    try:
        while True:
            snap, age, hz = client.get_snapshot()
            if snap is None:
                print("\r대기 중... (/onrobot/status 미수신)        ", end="", flush=True)
            else:
                flags = " ".join(
                    f"{name}={int(val)}" for name, val in snap["bits"].items()
                )
                print(
                    f"\r[age {age*1000:5.0f}ms | {hz:4.1f}Hz] "
                    f"gwdf={snap['gwdf_mm']:5.1f}mm ggwd={snap['ggwd_mm']:5.1f}mm "
                    f"gfof={snap['gfof_mm']:5.1f}mm | {flags}   ",
                    end="",
                    flush=True,
                )
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()


def run_gui(client: RG2TestClient, mock_node=None) -> None:
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    mode_tag = "MOCK" if mock_node is not None else "REAL/BRINGUP"
    root.title(f"RG2 Fork Tester [{mode_tag}]")
    root.geometry("640x560")

    # 상단 모드/상태 패널
    top = ttk.LabelFrame(root, text=f"실시간 상태 (/onrobot/status) — {mode_tag}", padding=10)
    top.pack(fill="x", padx=10, pady=(10, 6))

    metrics_var = tk.StringVar(value="수신 대기 중...")
    rate_var = tk.StringVar(value="0.0 Hz")
    ttk.Label(top, textvariable=metrics_var, font=("TkFixedFont", 12, "bold")).grid(
        row=0, column=0, columnspan=6, sticky="w"
    )
    ttk.Label(top, textvariable=rate_var, foreground="#555").grid(row=0, column=6, sticky="e")

    bit_labels = {}
    for col, (_, name) in enumerate(GSTA_BITS):
        lbl = tk.Label(
            top, text=name, width=8, relief="groove", bg="#d9d9d9", fg="#222", pady=4
        )
        lbl.grid(row=1, column=col, padx=3, pady=(8, 0))
        bit_labels[name] = lbl

    # 라벨 / 자동 녹화 패널
    rec_frame = ttk.LabelFrame(root, text="실험 라벨 / 메모 (자동 CSV · 로그 녹화 태그)", padding=8)
    rec_frame.pack(fill="x", padx=10, pady=4)
    label_var = tk.StringVar(value=client.get_label())

    def _on_label_change(*_):
        client.set_label(label_var.get())

    label_var.trace_add("write", _on_label_change)
    ttk.Label(rec_frame, text="대상 물체 / 상황:").pack(side="left")
    ttk.Entry(rec_frame, textvariable=label_var, width=22).pack(side="left", padx=6)
    for preset_lbl in ("빈손", "폼보드", "종이컵", "얇은_자", "S1_S2안전"):
        ttk.Button(
            rec_frame, text=preset_lbl, width=7, command=lambda v=preset_lbl: label_var.set(v)
        ).pack(side="left", padx=2)
    ttk.Button(
        rec_frame, text="스냅샷 기록", command=lambda: client.record_snapshot("GUI 수동 스냅샷")
    ).pack(side="right", padx=3)
    if client.csv_path is not None:
        client.log(f"자동 녹화 시작 -> {client.csv_path}")

    # 제어 패널
    ctrl = ttk.LabelFrame(root, text=f"GripperCommand 액션 ({client.action_name})", padding=10)
    ctrl.pack(fill="x", padx=10, pady=6)

    force_var = tk.DoubleVar(value=15.0)
    width_var = tk.DoubleVar(value=50.0)
    force_lbl = tk.StringVar(value="15.0 N")
    width_lbl = tk.StringVar(value="50.0 mm")

    def _sync_labels(*_):
        force_lbl.set(f"{force_var.get():.1f} N")
        width_lbl.set(f"{width_var.get():.1f} mm")

    force_var.trace_add("write", _sync_labels)
    width_var.trace_add("write", _sync_labels)

    ttk.Label(ctrl, text="힘 (max_effort):").grid(row=0, column=0, sticky="w")
    ttk.Scale(ctrl, from_=0.0, to=40.0, variable=force_var, orient="horizontal", length=280).grid(
        row=0, column=1, padx=8
    )
    ttk.Label(ctrl, textvariable=force_lbl, width=8).grid(row=0, column=2, sticky="w")
    preset = ttk.Frame(ctrl)
    preset.grid(row=0, column=3, padx=(8, 0))
    for fval in (10.0, 15.0, 25.0):
        ttk.Button(
            preset, text=f"{int(fval)}N", width=4, command=lambda v=fval: force_var.set(v)
        ).pack(side="left", padx=2)

    ttk.Label(ctrl, text="목표 폭 (width):").grid(row=1, column=0, sticky="w", pady=(8, 0))
    ttk.Scale(
        ctrl, from_=0.0, to=MAX_WIDTH_MM, variable=width_var, orient="horizontal", length=280
    ).grid(row=1, column=1, padx=8, pady=(8, 0))
    ttk.Label(ctrl, textvariable=width_lbl, width=8).grid(row=1, column=2, sticky="w", pady=(8, 0))

    btns = ttk.Frame(ctrl)
    btns.grid(row=2, column=0, columnspan=4, sticky="we", pady=(12, 0))
    ttk.Button(
        btns, text="열기 (100 mm)", command=lambda: client.send_action(100.0, force_var.get())
    ).pack(side="left", padx=3)
    ttk.Button(
        btns, text="닫기 (0 mm)", command=lambda: client.send_action(0.0, force_var.get())
    ).pack(side="left", padx=3)
    ttk.Button(
        btns,
        text="목표 폭 이동",
        command=lambda: client.send_action(width_var.get(), force_var.get()),
    ).pack(side="left", padx=3)
    tk.Button(
        btns,
        text="STOP / 취소",
        bg="#c62828",
        fg="white",
        activebackground="#b71c1c",
        activeforeground="white",
        padx=12,
        command=client.cancel_active,
    ).pack(side="right", padx=3)

    # 레거시 / 안전 해제 / Mock 옵션 패널
    extra = ttk.LabelFrame(root, text="하위 호환 (/onrobot/sendCommand) · 안전 해제 · Mock 옵션", padding=10)
    extra.pack(fill="x", padx=10, pady=6)
    ttk.Button(extra, text="Legacy 'o' (열기)", command=lambda: client.send_legacy("o")).pack(
        side="left", padx=3
    )
    ttk.Button(extra, text="Legacy 'c' (닫기)", command=lambda: client.send_legacy("c")).pack(
        side="left", padx=3
    )
    tk.Button(
        extra,
        text="안전 잠금 해제 (restartPower)",
        bg="#e67700",
        fg="white",
        activebackground="#d9480f",
        activeforeground="white",
        padx=10,
        command=client.send_restart_power,
    ).pack(side="left", padx=6)

    if mock_node is not None:
        obj_var = tk.BooleanVar(value=False)

        def _toggle_obj():
            val = 45.0 if obj_var.get() else None
            mock_node.gripper.set_virtual_object_mm(val)
            client.log(f"MOCK 가상 물체: {'45.0 mm 배치' if val else '제거'}")

        ttk.Checkbutton(
            extra, text="가상 물체 (45 mm에서 grip=1)", variable=obj_var, command=_toggle_obj
        ).pack(side="right", padx=4)

    # 로그 창
    log_frame = ttk.LabelFrame(root, text="액션 결과 / 이벤트 로그", padding=8)
    log_frame.pack(fill="both", expand=True, padx=10, pady=(6, 10))
    log_text = tk.Text(log_frame, height=12, state="disabled", font=("TkFixedFont", 9))
    scroll = ttk.Scrollbar(log_frame, command=log_text.yview)
    log_text.configure(yscrollcommand=scroll.set)
    log_text.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")

    def _poll():
        snap, age, hz = client.get_snapshot()
        if snap is not None and age < 1.5:
            metrics_var.set(
                f"gwdf: {snap['gwdf_mm']:5.1f} mm   "
                f"ggwd: {snap['ggwd_mm']:5.1f} mm   "
                f"gfof: {snap['gfof_mm']:5.1f} mm"
            )
            rate_var.set(f"{hz:.1f} Hz")
            for name, lbl in bit_labels.items():
                on = snap["bits"][name]
                if not on:
                    lbl.configure(bg="#d9d9d9", fg="#222")
                elif name == "BUSY":
                    lbl.configure(bg="#1976d2", fg="white")
                elif name == "GRIP":
                    lbl.configure(bg="#2e7d32", fg="white")
                else:
                    lbl.configure(bg="#d32f2f", fg="white")
        else:
            metrics_var.set("수신 대기 중 (/onrobot/status 미수신)")
            rate_var.set("0.0 Hz")

        lines = []
        while True:
            try:
                lines.append(client.events.get_nowait())
            except queue.Empty:
                break
        if lines:
            log_text.configure(state="normal")
            for line in lines:
                log_text.insert("end", line + "\n")
            log_text.see("end")
            log_text.configure(state="disabled")

        root.after(80, _poll)

    def _on_close():
        client.cancel_active()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    client.log("준비 완료. 버튼 클릭 전까지 그리퍼는 움직이지 않습니다.")
    root.after(80, _poll)
    root.mainloop()


def run_self_test(action_name: str) -> None:
    """헤드리스 자동 mock 검증: 상태/열기/물체 파지/취소/레거시."""
    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init()
    mock_node = _make_mock_node(action_name)
    client = RG2TestClient(action_name)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(mock_node)
    ex.add_node(client.node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    try:
        assert client.action_client.wait_for_server(timeout_sec=3.0)
        assert client.legacy_client.wait_for_service(timeout_sec=3.0)

        t0 = time.monotonic()
        while client.get_snapshot()[0] is None and time.monotonic() - t0 < 2.0:
            time.sleep(0.02)
        assert client.get_snapshot()[0] is not None

        def _wait_result(prev_obj, timeout=3.0):
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if client.latest_result is not None and client.latest_result is not prev_obj:
                    return client.latest_result
                time.sleep(0.02)
            raise AssertionError("Action result timeout")

        # 1) Open 25N
        prev = client.latest_result
        client.send_action(100.0, 25.0)
        r = _wait_result(prev)
        assert r["status"] == 4 and r["reached_goal"] and not r["stalled"], r
        assert math.isclose(mock_node.gripper.last_force_n, 25.0)

        # 2) Virtual object at 45mm, force 10N
        mock_node.gripper.set_virtual_object_mm(45.0)
        prev = client.latest_result
        client.send_action(0.0, 10.0)
        r = _wait_result(prev)
        assert r["status"] == 4 and r["stalled"] and not r["reached_goal"], r
        assert math.isclose(mock_node.gripper.last_force_n, 10.0)
        time.sleep(0.06)
        snap, _, _ = client.get_snapshot()
        assert snap["bits"]["GRIP"] is True, snap

        # 3) Cancel mid-motion
        mock_node.gripper.set_virtual_object_mm(None)
        prev = client.latest_result
        client.send_action(105.0, 15.0)
        time.sleep(0.12)
        client.cancel_active()
        r = _wait_result(prev)
        assert r["status"] == 5 and mock_node.gripper.last_cmd_type == 8, r

        # 4) Legacy service
        client.send_legacy("o")
        time.sleep(0.15)
        print("test_rg2_fork.py --self-test OK (status / open 25N / grip 10N / cancel / legacy)")
    finally:
        ex.shutdown()
        mock_node.destroy_node()
        client.node.destroy_node()
        rclpy.try_shutdown()


def _configure_local_dds() -> None:
    """`--mock`/`--self-test`는 로컬 전용이므로 유선 NIC 미연결 시에도 동작하도록 로컬 DDS를 사용."""
    import os
    from pathlib import Path

    local_xml = Path(__file__).resolve().parent / "config" / "cyclonedds" / "cyclonedds.xml"
    if local_xml.is_file():
        os.environ["CYCLONEDDS_URI"] = f"file://{local_xml}"
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"


def main() -> None:
    parser = argparse.ArgumentParser(description="OnRobot RG2 fork 테스트 GUI/CLI")
    parser.add_argument("--mock", action="store_true", help="내장 가짜(mock) 드라이버로 실행")
    parser.add_argument("--status", action="store_true", help="GUI 없이 상태 토픽만 출력")
    parser.add_argument("--self-test", action="store_true", help="헤드리스 자동 mock 검증")
    parser.add_argument(
        "--action-name",
        default="/onrobot/gripper_cmd",
        help="GripperCommand 액션 이름 (기본: /onrobot/gripper_cmd)",
    )
    parser.add_argument(
        "--record",
        default=None,
        help="자동 CSV/로그 저장 경로 (미지정 시 results/rg2_hw_<시각>.csv 자동 생성)",
    )
    parser.add_argument("--no-record", action="store_true", help="자동 CSV/로그 저장 끄기")
    args = parser.parse_args()

    if args.self_test:
        _configure_local_dds()
        run_self_test(args.action_name)
        return

    if args.mock:
        _configure_local_dds()

    record_csv = None
    if not args.no_record and not args.status:
        record_csv = args.record or f"results/rg2_hw_{time.strftime('%Y%m%d_%H%M%S')}.csv"

    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    try:
        rclpy.init()
        mock_node = _make_mock_node(args.action_name) if args.mock else None
        client = RG2TestClient(args.action_name, record_csv=record_csv)
    except Exception as exc:
        print(
            f"[오류] ROS 2 노드 초기화 실패: {exc}\n"
            "  힌트: ~/.config/cyclonedds/cyclonedds.xml이 연결되지 않은 유선 NIC(예: enp1s0)로 고정돼 있으면 발생합니다.\n"
            "        임시 실행: CYCLONEDDS_URI=\"file://$PWD/config/cyclonedds/cyclonedds.xml\" python3 test_rg2_fork.py",
            file=sys.stderr,
        )
        rclpy.try_shutdown()
        sys.exit(1)
    executor = MultiThreadedExecutor(num_threads=4)
    if mock_node is not None:
        executor.add_node(mock_node)
    executor.add_node(client.node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        if args.status:
            run_status_cli(client, executor, spin_thread)
        else:
            run_gui(client, mock_node=mock_node)
    finally:
        executor.shutdown()
        if mock_node is not None:
            mock_node.destroy_node()
        client.node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
