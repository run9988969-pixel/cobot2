"""실시간 손목 외력(Fx/Fy/Fz/|F|) 모니터링 차트 + 안전 임계선 + 피크 홀드 패널."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import List, Tuple

from .ros_bridge import HmiRosBridge


class ForceMonitorPanel(ttk.LabelFrame):
    """고속 Tkinter Canvas 기반 실시간 외력 스크롤 모니터 (matplotlib 지연 없음)."""

    def __init__(self, parent, bridge: HmiRosBridge) -> None:
        super().__init__(parent, text="실시간 손목 외력 모니터링 (/rt_topic/external_tcp_force)", padding=6)
        self.bridge = bridge

        # 상단 수치/버튼 바
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 4))

        self.lbl_fx = tk.Label(top, text="Fx: +0.0 N", fg="#ff6b6b", bg="#1e1e1e", padx=6, font=("Monospace", 9, "bold"))
        self.lbl_fy = tk.Label(top, text="Fy: +0.0 N", fg="#51cf66", bg="#1e1e1e", padx=6, font=("Monospace", 9, "bold"))
        self.lbl_fz = tk.Label(top, text="Fz: +0.0 N", fg="#4dabf7", bg="#1e1e1e", padx=6, font=("Monospace", 9, "bold"))
        self.lbl_fn = tk.Label(top, text="|F|: 0.0 N", fg="#ffd43b", bg="#1e1e1e", padx=6, font=("Monospace", 9, "bold"))
        self.lbl_pk = tk.Label(top, text="Peak: 0.0 N", fg="#ffa94d", bg="#1e1e1e", padx=6, font=("Monospace", 9))
        self.lbl_lim = tk.Label(top, text="상한: 20.0 N", fg="#ff8787", bg="#1e1e1e", padx=6, font=("Monospace", 9))
        for w in (self.lbl_fx, self.lbl_fy, self.lbl_fz, self.lbl_fn, self.lbl_pk, self.lbl_lim):
            w.pack(side="left", padx=2)

        ttk.Button(
            top, text="F/T 영점", width=8,
            command=lambda: self.bridge.call_trigger_async(self.bridge.srv_tare_ft, "F/T 영점 보정"),
        ).pack(side="right", padx=2)
        ttk.Button(
            top, text="피크 리셋", width=8, command=self.bridge.reset_peak_force
        ).pack(side="right", padx=2)

        # 스크롤 차트 캔버스
        self.canvas = tk.Canvas(self, width=620, height=135, bg="#14161a", highlightthickness=1, highlightbackground="#343a40")
        self.canvas.pack(fill="x", expand=False)

    def refresh(self) -> None:
        with self.bridge.lock:
            fx, fy, fz, fn = self.bridge.latest_force_n
            pk = self.bridge.peak_force_n
            hist: List[Tuple[float, float, float, float, float]] = list(self.bridge.force_history)
            limit_n = float(self.bridge.latest_telemetry.get("safety_max_force_n", 20.0))

        self.lbl_fx.configure(text=f"Fx:{fx:+5.1f}N")
        self.lbl_fy.configure(text=f"Fy:{fy:+5.1f}N")
        self.lbl_fz.configure(text=f"Fz:{fz:+5.1f}N")
        ratio = fn / max(limit_n, 1.0)
        fn_bg = "#7a1c1c" if ratio >= 0.80 else ("#6b4e16" if ratio >= 0.50 else "#1e1e1e")
        self.lbl_fn.configure(text=f"|F|:{fn:5.1f}N", bg=fn_bg)
        self.lbl_pk.configure(text=f"Peak:{pk:5.1f}N")
        self.lbl_lim.configure(text=f"상한:{limit_n:4.1f}N")

        c = self.canvas
        w = max(300, c.winfo_width())
        h = max(110, c.winfo_height())
        c.delete("all")

        # 세로 범위: [-y_max, +y_max] (안전 상한의 1.25배 또는 피크 반영)
        y_max = max(25.0, limit_n * 1.25, min(80.0, pk * 1.15))
        pad_l, pad_r, pad_t, pad_b = 38, 10, 10, 12
        plot_w = max(10, w - pad_l - pad_r)
        plot_h = max(10, h - pad_t - pad_b)

        def _y(val: float) -> float:
            clamped = max(-y_max, min(y_max, val))
            return pad_t + plot_h * 0.5 * (1.0 - clamped / y_max)

        # 격자 + 0 N 기준선 + 안전 상한선(±limit_n)
        y0 = _y(0.0)
        c.create_line(pad_l, y0, w - pad_r, y0, fill="#495057", width=1)
        for v_tick in (-y_max, -y_max * 0.5, 0.0, y_max * 0.5, y_max):
            yt = _y(v_tick)
            c.create_line(pad_l, yt, w - pad_r, yt, fill="#252930", dash=(2, 4))
            c.create_text(pad_l - 4, yt, text=f"{v_tick:+.0f}", anchor="e", fill="#868e96", font=("Monospace", 7))

        for lim_sign in (1.0, -1.0):
            yl = _y(lim_sign * limit_n)
            c.create_line(pad_l, yl, w - pad_r, yl, fill="#fa5252", dash=(6, 4), width=1)
        c.create_text(w - pad_r - 4, _y(limit_n) - 6, text=f"LIMIT {limit_n:.0f}N", anchor="e", fill="#ff8787", font=("Monospace", 7, "bold"))

        if len(hist) < 2:
            c.create_text(w * 0.5, h * 0.5, text="외력 데이터 수신 대기 중...", fill="#6c757d", font=("Sans", 9))
            return

        t_end = hist[-1][0]
        window_s = 10.0
        series_spec = [
            (1, "#ff6b6b", 1),  # Fx
            (2, "#51cf66", 1),  # Fy
            (3, "#4dabf7", 1),  # Fz
            (4, "#ffd43b", 2),  # |F|
        ]
        for idx, color, width in series_spec:
            coords: List[float] = []
            for sample in hist:
                dt = t_end - sample[0]
                if dt > window_s:
                    continue
                x = pad_l + plot_w * (1.0 - dt / window_s)
                coords.extend((x, _y(sample[idx])))
            if len(coords) >= 4:
                c.create_line(*coords, fill=color, width=width)
