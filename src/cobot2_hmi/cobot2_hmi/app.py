#!/usr/bin/env python3
"""cobot2 canonical ROS 2 operator & debug HMI console (`ros2 run cobot2_hmi cobot2_hmi`)."""

from __future__ import annotations

import argparse
import signal
import tkinter as tk
from tkinter import ttk

from .camera_panel import CameraGraspPanel
from .force_panel import ForceMonitorPanel
from .log_panel import StructuredLogPanel
from .manual_panel import ManualControlPanel
from .ros_bridge import HmiRosBridge
from .task_config_panel import TaskAndConfigPanel


def run_hmi(
    *,
    rgb_topic: str = "/camera/color/image_raw",
    grasp_overlay_topic: str = "/cobot2/grasp_overlay",
    seg_overlay_topic: str = "/seg/overlay",
    use_compressed: bool = False,
) -> None:
    bridge = HmiRosBridge(
        rgb_topic=rgb_topic,
        grasp_overlay_topic=grasp_overlay_topic,
        seg_overlay_topic=seg_overlay_topic,
        use_compressed=use_compressed,
    )

    root = tk.Tk()
    root.title("cobot2 Canonical ROS 2 HMI (Action · Service · Dynamic Params · 2-Step Closed-Loop)")
    sw = max(800, int(root.winfo_screenwidth()))
    sh = max(600, int(root.winfo_screenheight()))
    win_w = min(1480, max(960, int(sw * 0.94)))
    win_h = min(980, max(640, int(sh * 0.88)))
    root.geometry(f"{win_w}x{win_h}+{max(0, (sw - win_w) // 2)}+{max(0, (sh - win_h) // 4)}")
    root.minsize(920, 620)
    is_fs = False

    def _toggle_fs(_event=None) -> None:
        nonlocal is_fs
        is_fs = not is_fs
        root.attributes("-fullscreen", is_fs)

    def _exit_fs(_event=None) -> None:
        nonlocal is_fs
        if is_fs:
            is_fs = False
            root.attributes("-fullscreen", False)

    root.bind("<F11>", _toggle_fs)
    root.bind("<Escape>", _exit_fs)

    topbar = ttk.Frame(root, padding=(8, 6))
    topbar.pack(fill="x")
    lbl_status = ttk.Label(
        topbar,
        text="상태: 연결 대기 중... (grasp_estimator_node & task_executor_node 기동 확인)",
        font=("Sans", 10, "bold"),
        foreground="#1c7ed6",
    )
    lbl_status.pack(side="left", fill="x", expand=True)

    btn_stop = tk.Button(
        topbar,
        text="■ 비상 정지 (Action Cancel / Fail-Hold)",
        bg="#c92a2a",
        fg="white",
        activebackground="#a61e4d",
        activeforeground="white",
        font=("Sans", 10, "bold"),
        padx=14,
        pady=4,
        command=bridge.send_stop,
    )
    btn_stop.pack(side="right", padx=4)

    body = ttk.Frame(root, padding=6)
    body.pack(fill="both", expand=True)
    body.columnconfigure(0, weight=1)
    body.columnconfigure(1, weight=1)
    body.rowconfigure(0, weight=1)

    left_col = ttk.Frame(body)
    left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
    cam_panel = CameraGraspPanel(left_col, bridge)
    cam_panel.pack(fill="x", pady=(0, 4))
    force_panel = ForceMonitorPanel(left_col, bridge)
    force_panel.pack(fill="both", expand=True)

    right_col = ttk.Frame(body)
    right_col.grid(row=0, column=1, sticky="nsew")
    # 수동 조그 탭의 RG2 버튼이 눌리지 않도록 탭은 자연 높이를 유지하고, 하단 로그 칸도 최소 높이를 보장합니다.
    right_col.rowconfigure(0, weight=0)
    right_col.rowconfigure(1, weight=1, minsize=125)
    right_col.columnconfigure(0, weight=1)

    nb = ttk.Notebook(right_col)
    nb.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
    task_panel = TaskAndConfigPanel(nb, bridge)
    manual_panel = ManualControlPanel(nb, bridge)
    nb.add(task_panel, text=" 태스크 실행 · Dynamic Params ")
    nb.add(manual_panel, text=" 수동 조그 · 임의 좌표 · RG2 ")

    log_panel = StructuredLogPanel(right_col, bridge)
    log_panel.grid(row=1, column=0, sticky="nsew")

    def _poll() -> None:
        cam_panel.refresh()
        force_panel.refresh()
        task_panel.refresh()
        manual_panel.refresh()
        log_panel.refresh()
        with bridge.lock:
            tel = dict(bridge.latest_telemetry)
        if tel:
            busy_txt = f"실행 중 ({tel.get('active_task_id')})" if tel.get("busy") else "대기 (IDLE)"
            lbl_status.configure(
                text=f"환경={tel.get('environment')} | {busy_txt} | phase={tel.get('active_phase')} | "
                f"파지={tel.get('holding_object')} | 외력상한={tel.get('safety_max_force_n', 20.0):.1f}N",
                foreground="#d9480f" if tel.get("busy") else "#2b8a3e",
            )
        root.after(70, _poll)

    closing = False

    def _safe_close() -> None:
        nonlocal closing
        if closing:
            return
        closing = True
        try:
            root.destroy()
        except Exception:
            pass

    def _on_sigint(_signum, _frame) -> None:
        try:
            root.after(0, _safe_close)
        except Exception:
            _safe_close()

    signal.signal(signal.SIGINT, _on_sigint)
    root.protocol("WM_DELETE_WINDOW", _safe_close)
    bridge.log(
        "INFO",
        "준비 완료. [관찰자세 (LOOKOUT)] 후 클릭(PCA) 또는 두 손가락 드래그로 타깃을 지정하고 ExecuteTask를 실행하세요.",
    )
    root.after(70, _poll)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        _safe_close()
    finally:
        bridge.shutdown()


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="cobot2 Canonical ROS 2 HMI console")
    parser.add_argument("--rgb-topic", default="/camera/color/image_raw")
    parser.add_argument("--grasp-overlay-topic", default="/cobot2/grasp_overlay")
    parser.add_argument("--seg-overlay-topic", default="/seg/overlay")
    parser.add_argument("--compressed", action="store_true", help="실기 LAN 대역폭 보호: /compressed JPEG 토픽 구독")
    parsed, _ = parser.parse_known_args(args=args)
    run_hmi(
        rgb_topic=parsed.rgb_topic,
        grasp_overlay_topic=parsed.grasp_overlay_topic,
        seg_overlay_topic=parsed.seg_overlay_topic,
        use_compressed=bool(parsed.compressed),
    )


if __name__ == "__main__":
    main()
