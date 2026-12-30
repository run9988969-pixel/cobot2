"""수동 카테시안/TCP 3축 회전 조그 · WASD/마우스 3D 트랙패드 · 관절 조그 · 임의 좌표 · RG2 제어 패널."""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk
from typing import List, Optional, Tuple

from .ros_bridge import HmiRosBridge
from .taught_poses import (
    HOME_JOINTS_DEG,
    TaughtPose,
    delete_taught_pose,
    load_taught_poses,
    save_taught_pose,
)


class ManualControlPanel(ttk.Frame):
    """`task_executor_node`의 `/cobot2/manual_move` 액션으로 안전 경계 아래 수동 조작 수행."""

    def __init__(self, parent, bridge: HmiRosBridge) -> None:
        super().__init__(parent, padding=4)
        self.bridge = bridge
        self._drag_origin: Optional[Tuple[int, int]] = None
        self._drag_btn: int = 0
        self._drag_arrow_id: Optional[int] = None
        self._wheel_accum_deg: float = 0.0
        self._wheel_after_id: Optional[str] = None
        self._key_bindings_attached: bool = False

        # 1) 현재 포즈 · 관절 실시간 텔레메트리 표시
        tel = ttk.LabelFrame(self, text="현재 로봇 상태 (/cobot2/telemetry)", padding=3)
        tel.pack(fill="x", pady=(0, 3))
        self.lbl_tcp = ttk.Label(tel, text="TCP (mm,°): 수신 대기 중...", font=("Monospace", 9))
        self.lbl_tcp.pack(anchor="w")
        self.lbl_jnt = ttk.Label(tel, text="Joints (°): 수신 대기 중...", font=("Monospace", 9))
        self.lbl_jnt.pack(anchor="w")
        self.lbl_rg2 = ttk.Label(tel, text="RG2: -- mm | holding=--", font=("Monospace", 9))
        self.lbl_rg2.pack(anchor="w")

        # 2) 카테시안/TCP 버튼 조그 + 좌표계 선택
        cjog = ttk.LabelFrame(self, text="카테시안 · TCP(그리퍼) 3축 회전 수동 조그 (짐벌 락 방지 행렬 회전)", padding=3)
        cjog.pack(fill="x", pady=(0, 3))

        frame_bar = ttk.Frame(cjog)
        frame_bar.pack(fill="x", pady=(0, 3))
        ttk.Label(frame_bar, text="조그 기준:").pack(side="left")
        self.jog_frame_var = tk.StringVar(value="base_link")
        ttk.Radiobutton(frame_bar, text="TCP (그리퍼 기준)", value="tcp", variable=self.jog_frame_var).pack(side="left", padx=3)
        ttk.Radiobutton(frame_bar, text="Base (로봇 베이스 기준)", value="base_link", variable=self.jog_frame_var).pack(side="left", padx=3)
        self.ignore_bounds = tk.BooleanVar(value=False)
        ttk.Checkbutton(frame_bar, text="작업경계 무시(주의)", variable=self.ignore_bounds).pack(side="right", padx=2)

        step_bar = ttk.Frame(cjog)
        step_bar.pack(fill="x", pady=(0, 2))
        ttk.Label(step_bar, text="이동(mm):").pack(side="left")
        self.lin_step = tk.DoubleVar(value=20.0)
        for v in (2.0, 5.0, 20.0, 50.0):
            ttk.Radiobutton(step_bar, text=f"{v:.0f}", value=v, variable=self.lin_step).pack(side="left", padx=2)
        ttk.Label(step_bar, text="회전(°):").pack(side="left", padx=(8, 0))
        self.rot_step = tk.DoubleVar(value=10.0)
        for v in (2.0, 5.0, 10.0, 20.0):
            ttk.Radiobutton(step_bar, text=f"{v:.0f}", value=v, variable=self.rot_step).pack(side="left", padx=2)

        grid_c = ttk.Frame(cjog)
        grid_c.pack(fill="x")
        axes = [
            ("X", 0, False),
            ("Y", 1, False),
            ("Z", 2, False),
            ("Rx", 0, True),
            ("Ry", 1, True),
            ("Rz", 2, True),
        ]
        # 2행×3축 배치로 수직 높이를 줄여 840px 창에서도 하단 RG2 버튼이 눌리지 않게 유지
        for r, (name, idx, is_rot) in enumerate(axes):
            row_i = 0 if r < 3 else 1
            col_off = (r % 3) * 3
            ttk.Label(grid_c, text=name, width=3).grid(row=row_i, column=col_off, padx=(4 if col_off else 2, 1), pady=1)
            ttk.Button(
                grid_c, text=f"-{name}", width=5,
                command=lambda i=idx, rot=is_rot: self._jog_pose_axis(i, -1.0, rot),
            ).grid(row=row_i, column=col_off + 1, padx=1, pady=1)
            ttk.Button(
                grid_c, text=f"+{name}", width=5,
                command=lambda i=idx, rot=is_rot: self._jog_pose_axis(i, +1.0, rot),
            ).grid(row=row_i, column=col_off + 2, padx=1, pady=1)

        # 3) WASD 키보드 & 마우스 3D 조그 트랙패드 (Deadman 안전 토글 내장)
        tpad = ttk.LabelFrame(self, text="WASD 키보드 · 마우스 드래그/휠 3D 조그 트랙패드", padding=3)
        tpad.pack(fill="x", pady=(0, 3))

        tp_top = ttk.Frame(tpad)
        tp_top.pack(fill="x", pady=(0, 3))
        self.kb_enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            tp_top,
            text="키보드/트랙패드 조그 ON (W/S·A/D=이동, R/F=상하, Q/E=Z비틀기, Esc=정지)",
            variable=self.kb_enabled,
            command=self._on_toggle_kb_jog,
        ).pack(side="left")

        tp_map = ttk.Frame(tpad)
        tp_map.pack(fill="x", pady=(0, 3))
        ttk.Label(tp_map, text="우클릭+휠 회전 배정:").pack(side="left")
        self.rot_map_mode = tk.StringVar(value="xy_wheel_z")
        ttk.Radiobutton(
            tp_map, text="우드래그=X·Y 기울기 / 휠=Z 손목비틀기", value="xy_wheel_z", variable=self.rot_map_mode
        ).pack(side="left", padx=3)
        ttk.Radiobutton(
            tp_map, text="우드래그=Y·Z 회전 / 휠=X 기울기", value="yz_wheel_x", variable=self.rot_map_mode
        ).pack(side="left", padx=3)

        tp_body = ttk.Frame(tpad)
        tp_body.pack(fill="x")
        self.pad_canvas = tk.Canvas(
            tp_body, width=250, height=70, bg="#141820", cursor="fleur",
            highlightthickness=1, highlightbackground="#3b4252",
        )
        self.pad_canvas.pack(side="left", padx=(0, 6))
        self._draw_trackpad_guide()

        help_lbl = ttk.Label(
            tp_body,
            text=(
                "• 좌클릭 드래그: XY 평면 이동 (거리 비례, 최대 ±60 mm)\n"
                "• 우클릭 드래그: 2축 회전 (거리 비례, 최대 ±30°)\n"
                "• 마우스 휠 ↑/↓: 3번째 축 회전 (±회전스텝°, 120ms 묶음 전송)\n"
                "• 동작 중(busy) 중복 입력은 자동 무시되어 큐 폭주를 방지합니다."
            ),
            font=("Sans", 8),
            justify="left",
        )
        help_lbl.pack(side="left", fill="x", expand=True)

        self.pad_canvas.bind("<ButtonPress-1>", lambda e: self._on_pad_press(e, 1))
        self.pad_canvas.bind("<B1-Motion>", self._on_pad_drag)
        self.pad_canvas.bind("<ButtonRelease-1>", lambda e: self._on_pad_release(e, 1))
        self.pad_canvas.bind("<ButtonPress-3>", lambda e: self._on_pad_press(e, 3))
        self.pad_canvas.bind("<B3-Motion>", self._on_pad_drag)
        self.pad_canvas.bind("<ButtonRelease-3>", lambda e: self._on_pad_release(e, 3))
        # Linux X11 wheel (Button-4/5) + cross-platform MouseWheel
        self.pad_canvas.bind("<Button-4>", lambda _e: self._on_pad_wheel(+1))
        self.pad_canvas.bind("<Button-5>", lambda _e: self._on_pad_wheel(-1))
        self.pad_canvas.bind("<MouseWheel>", lambda e: self._on_pad_wheel(+1 if e.delta > 0 else -1))

        # 4) 관절 조그 (±J1..J6)
        jjog = ttk.LabelFrame(self, text="관절 수동 조그 (MoveJ 상대 이동)", padding=3)
        jjog.pack(fill="x", pady=(0, 3))
        j_bar = ttk.Frame(jjog)
        j_bar.pack(fill="x", pady=(0, 2))
        ttk.Label(j_bar, text="관절 스텝(°):").pack(side="left")
        self.jnt_step = tk.DoubleVar(value=5.0)
        for v in (1.0, 5.0, 15.0):
            ttk.Radiobutton(j_bar, text=f"{v:.0f}", value=v, variable=self.jnt_step).pack(side="left", padx=3)

        grid_j = ttk.Frame(jjog)
        grid_j.pack(fill="x")
        for i in range(6):
            row_i = 0 if i < 3 else 1
            col_off = (i % 3) * 3
            ttk.Label(grid_j, text=f"J{i+1}", width=3).grid(row=row_i, column=col_off, padx=(4 if col_off else 2, 1), pady=1)
            ttk.Button(
                grid_j, text=f"-J{i+1}", width=5,
                command=lambda idx=i: self._jog_joint(idx, -1.0),
            ).grid(row=row_i, column=col_off + 1, padx=1, pady=1)
            ttk.Button(
                grid_j, text=f"+J{i+1}", width=5,
                command=lambda idx=i: self._jog_joint(idx, +1.0),
            ).grid(row=row_i, column=col_off + 2, padx=1, pady=1)

        # 5) 임의 절대 좌표 직접 이동
        abs_f = ttk.LabelFrame(self, text="임의 좌표 직접 이동 [X, Y, Z, Rx, Ry, Rz(ZYZ)]", padding=3)
        abs_f.pack(fill="x", pady=(0, 3))

        self.pose_vars: List[tk.DoubleVar] = [
            tk.DoubleVar(value=v) for v in (350.0, 0.0, 290.0, 0.0, 180.0, 0.0)
        ]
        p_row = ttk.Frame(abs_f)
        p_row.pack(fill="x", pady=(0, 3))
        for name, var in zip(("X", "Y", "Z", "Rx", "Ry", "Rz"), self.pose_vars):
            ttk.Label(p_row, text=name).pack(side="left", padx=(2, 1))
            ttk.Entry(p_row, textvariable=var, width=6).pack(side="left", padx=(0, 2))

        p_btns = ttk.Frame(abs_f)
        p_btns.pack(fill="x")
        ttk.Button(p_btns, text="현재 포즈 불러오기", command=self._fill_current_pose).pack(side="left", padx=2)
        ttk.Button(p_btns, text="좌표 이동 (MoveL)", command=self._move_abs_pose).pack(side="left", padx=2)
        ttk.Button(p_btns, text="관찰 자세 (LOOKOUT)", command=self._move_lookout).pack(side="left", padx=2)
        ttk.Button(p_btns, text="홈 자세 [0,0,90,0,90,0]", command=self._move_home).pack(side="left", padx=2)

        # 5-2) 개발/테스트용 티칭 포즈 저장 · 이동
        tp_f = ttk.LabelFrame(self, text="티칭 포즈 저장 · 이동 (개발/테스트용)", padding=3)
        tp_f.pack(fill="x", pady=(0, 3))
        self._taught_poses: dict[str, TaughtPose] = load_taught_poses()
        self.taught_name_var = tk.StringVar(value="")
        self.taught_sel_var = tk.StringVar(value="")

        tp_row1 = ttk.Frame(tp_f)
        tp_row1.pack(fill="x", pady=(0, 2))
        ttk.Label(tp_row1, text="이름:").pack(side="left", padx=(2, 2))
        ttk.Entry(tp_row1, textvariable=self.taught_name_var, width=16).pack(side="left", padx=(0, 4))
        ttk.Button(tp_row1, text="현재 포즈 저장", command=self._save_current_taught_pose).pack(side="left", padx=2)

        tp_row2 = ttk.Frame(tp_f)
        tp_row2.pack(fill="x")
        ttk.Label(tp_row2, text="목록:").pack(side="left", padx=(2, 2))
        self.cmb_taught = ttk.Combobox(
            tp_row2, textvariable=self.taught_sel_var, state="readonly", width=18,
            values=sorted(self._taught_poses.keys()),
        )
        self.cmb_taught.pack(side="left", padx=(0, 4))
        ttk.Button(tp_row2, text="관절 이동(MoveJ)", command=self._move_taught_joints).pack(side="left", padx=2)
        ttk.Button(tp_row2, text="직선 이동(MoveL)", command=self._move_taught_pose).pack(side="left", padx=2)
        ttk.Button(tp_row2, text="삭제", width=5, command=self._delete_taught_pose).pack(side="left", padx=2)

        # 6) RG2 그리퍼 수동 제어
        gf = ttk.LabelFrame(self, text="RG2 그리퍼 수동 제어 (/onrobot/gripper_cmd)", padding=4)
        gf.pack(fill="x")
        self.grip_w = tk.DoubleVar(value=90.0)
        g_row = ttk.Frame(gf)
        g_row.pack(fill="x")
        ttk.Scale(g_row, from_=0.0, to=110.0, variable=self.grip_w, orient="horizontal").pack(
            side="left", fill="x", expand=True, padx=4
        )
        self.lbl_gw = ttk.Label(g_row, text="90.0mm", width=8)
        self.lbl_gw.pack(side="left")
        ttk.Button(g_row, text="이동", width=6, command=lambda: self._move_grip(float(self.grip_w.get()))).pack(side="left", padx=2)
        ttk.Button(g_row, text="열기", width=5, command=lambda: self._move_grip(110.0)).pack(side="left", padx=2)
        ttk.Button(g_row, text="닫기", width=5, command=lambda: self._move_grip(0.0)).pack(side="left", padx=2)

    # ----- Trackpad & Keyboard Jog -----

    def _draw_trackpad_guide(self) -> None:
        c = self.pad_canvas
        w = int(c["width"])
        h = int(c["height"])
        cx, cy = w // 2, h // 2
        c.delete("guide")
        c.create_line(cx, 4, cx, h - 4, fill="#2e3440", dash=(2, 3), tags="guide")
        c.create_line(10, cy, w - 10, cy, fill="#2e3440", dash=(2, 3), tags="guide")
        active = bool(self.kb_enabled.get()) if hasattr(self, "kb_enabled") else False
        col = "#51cf66" if active else "#868e96"
        txt = "조그 트랙패드 [활성]" if active else "조그 트랙패드 (위 체크박스 ON 필요)"
        c.create_text(cx, 13, text=txt, fill=col, font=("Sans", 8, "bold"), tags="guide")
        c.create_text(cx, h - 10, text="좌드래그: XY이동 | 우드래그: 2축회전 | 휠: 3축회전", fill="#adb5bd", font=("Sans", 7), tags="guide")

    def _on_toggle_kb_jog(self) -> None:
        self._draw_trackpad_guide()
        top = self.winfo_toplevel()
        if not self._key_bindings_attached:
            top.bind("<KeyPress>", self._on_global_key, add="+")
            self._key_bindings_attached = True
        state_txt = "활성화(ON)" if self.kb_enabled.get() else "비활성화(OFF)"
        self.bridge.log("MANUAL", f"키보드/트랙패드 수동 조그 {state_txt} (기준={self.jog_frame_var.get()})")

    def _on_global_key(self, ev) -> None:
        if not self.kb_enabled.get():
            return
        # 숫자 입력창(Entry/Spinbox/Text)에 포커스가 있을 때는 타이핑 중 오작동 절대 방지
        w_cls = ev.widget.winfo_class() if ev.widget is not None else ""
        if w_cls in ("Entry", "TEntry", "Spinbox", "TSpinbox", "Text", "TCombobox"):
            return
        ks = (ev.keysym or "").lower()
        if ks in ("escape", "space"):
            self.bridge.send_stop()
            return
        lin = float(self.lin_step.get())
        rot = float(self.rot_step.get())
        d_mm = [0.0, 0.0, 0.0]
        d_deg = [0.0, 0.0, 0.0]
        if ks == "w":
            d_mm[0] = +lin
        elif ks == "s":
            d_mm[0] = -lin
        elif ks == "a":
            d_mm[1] = +lin
        elif ks == "d":
            d_mm[1] = -lin
        elif ks == "r":
            d_mm[2] = +lin
        elif ks == "f":
            d_mm[2] = -lin
        elif ks == "q":
            d_deg[2] = -rot
        elif ks == "e":
            d_deg[2] = +rot
        else:
            return
        self._send_jog(d_mm, d_deg, drop_if_busy=True)

    def _on_pad_press(self, ev, btn: int) -> None:
        if not self.kb_enabled.get():
            self.bridge.log("WARN", "트랙패드 조작 전 [키보드/트랙패드 조그 ON] 체크박스를 먼저 켜 주세요.")
            return
        self.pad_canvas.focus_set()
        self._drag_origin = (int(ev.x), int(ev.y))
        self._drag_btn = btn

    def _on_pad_drag(self, ev) -> None:
        if self._drag_origin is None:
            return
        x0, y0 = self._drag_origin
        if self._drag_arrow_id is not None:
            self.pad_canvas.delete(self._drag_arrow_id)
        color = "#4dabf7" if self._drag_btn == 1 else "#ffa94d"
        self._drag_arrow_id = self.pad_canvas.create_line(x0, y0, int(ev.x), int(ev.y), fill=color, width=3, arrow=tk.LAST)

    def _on_pad_release(self, ev, btn: int) -> None:
        if self._drag_origin is None or self._drag_btn != btn:
            return
        x0, y0 = self._drag_origin
        dx_px = float(ev.x - x0)
        dy_px = float(ev.y - y0)
        self._drag_origin = None
        self._drag_btn = 0
        if self._drag_arrow_id is not None:
            self.pad_canvas.delete(self._drag_arrow_id)
            self._drag_arrow_id = None
        if math.hypot(dx_px, dy_px) < 6.0:
            return

        if btn == 1:
            # 좌클릭 드래그: 위(-dy)=+X(전진), 우(+dx)=-Y(우측) -> 1 px = 0.6 mm (최대 ±60 mm)
            mx = max(-60.0, min(60.0, -dy_px * 0.6))
            my = max(-60.0, min(60.0, -dx_px * 0.6))
            self._send_jog([mx, my, 0.0], [0.0, 0.0, 0.0], drop_if_busy=True)
        elif btn == 3:
            # 우클릭 드래그: 1 px = 0.30 deg (최대 ±30 deg)
            a1 = max(-30.0, min(30.0, -dy_px * 0.30))
            a2 = max(-30.0, min(30.0, dx_px * 0.30))
            if self.rot_map_mode.get() == "yz_wheel_x":
                d_deg = [0.0, a1, a2]
            else:
                d_deg = [a1, a2, 0.0]
            self._send_jog([0.0, 0.0, 0.0], d_deg, drop_if_busy=True)

    def _on_pad_wheel(self, tick: int) -> None:
        if not self.kb_enabled.get():
            return
        step = float(self.rot_step.get()) * (1.0 if tick > 0 else -1.0)
        self._wheel_accum_deg = max(-30.0, min(30.0, self._wheel_accum_deg + step))
        if self._wheel_after_id is not None:
            self.after_cancel(self._wheel_after_id)
        self._wheel_after_id = self.after(120, self._flush_wheel_jog)

    def _flush_wheel_jog(self) -> None:
        self._wheel_after_id = None
        val = self._wheel_accum_deg
        self._wheel_accum_deg = 0.0
        if abs(val) < 0.2:
            return
        if self.rot_map_mode.get() == "yz_wheel_x":
            d_deg = [val, 0.0, 0.0]
        else:
            d_deg = [0.0, 0.0, val]
        self._send_jog([0.0, 0.0, 0.0], d_deg, drop_if_busy=True)

    # ----- Button Actions -----

    def _send_jog(self, delta_mm: List[float], delta_deg: List[float], *, drop_if_busy: bool = False) -> None:
        self.bridge.send_jog_pose(
            [round(float(v), 2) for v in delta_mm],
            [round(float(v), 2) for v in delta_deg],
            frame_id=self.jog_frame_var.get(),
            ignore_bounds=bool(self.ignore_bounds.get()),
            drop_if_busy=drop_if_busy,
        )

    def _jog_pose_axis(self, axis_idx: int, sign: float, is_rot: bool) -> None:
        d_mm = [0.0, 0.0, 0.0]
        d_deg = [0.0, 0.0, 0.0]
        if is_rot:
            d_deg[axis_idx] = float(self.rot_step.get()) * sign
        else:
            d_mm[axis_idx] = float(self.lin_step.get()) * sign
        self._send_jog(d_mm, d_deg, drop_if_busy=False)

    def _jog_joint(self, idx: int, sign: float) -> None:
        delta = [0.0] * 6
        delta[idx] = float(self.jnt_step.get()) * sign
        self.bridge.send_jog_joint(delta)

    def _fill_current_pose(self) -> None:
        with self.bridge.lock:
            pose = self.bridge.latest_telemetry.get("tcp_pose_mm")
        if not pose or len(pose) < 6:
            self.bridge.log("WARN", "아직 TCP 포즈 텔레메트리가 수신되지 않았습니다.")
            return
        for i in range(6):
            self.pose_vars[i].set(round(float(pose[i]), 1))

    def _move_abs_pose(self) -> None:
        try:
            goal = [float(v.get()) for v in self.pose_vars]
        except Exception as exc:
            self.bridge.log("ERROR", f"좌표 입력 오류: {exc}")
            return
        self.bridge.send_move_pose(goal, ignore_bounds=bool(self.ignore_bounds.get()))

    def _move_lookout(self) -> None:
        self.bridge.send_lookout()
        self.bridge.log("MANUAL", "관찰 자세(LOOKOUT) 이동 요청")

    def _move_home(self) -> None:
        self.bridge.send_move_joints(list(HOME_JOINTS_DEG))
        self.bridge.log("MANUAL", f"티칭 홈 자세 이동 요청: {list(HOME_JOINTS_DEG)}°")

    def _refresh_taught_combo(self, select_name: str = "") -> None:
        names = sorted(self._taught_poses.keys())
        self.cmb_taught.configure(values=names)
        if select_name and select_name in self._taught_poses:
            self.taught_sel_var.set(select_name)
        elif self.taught_sel_var.get() not in self._taught_poses:
            self.taught_sel_var.set(names[0] if names else "")

    def _save_current_taught_pose(self) -> None:
        name = self.taught_name_var.get().strip()
        if not name:
            self.bridge.log("WARN", "저장할 티칭 포즈 이름을 입력하세요.")
            return
        with self.bridge.lock:
            tel = dict(self.bridge.latest_telemetry)
        joints = tel.get("joints_deg")
        pose = tel.get("tcp_pose_mm")
        gw = tel.get("gripper_width_mm")
        if not joints or len(joints) < 6 or not pose or len(pose) < 6:
            self.bridge.log("WARN", "아직 관절각/TCP 포즈 텔레메트리가 수신되지 않았습니다.")
            return
        self._taught_poses = save_taught_pose(name, joints[:6], pose[:6], gripper_width_mm=gw)
        self._refresh_taught_combo(name)
        self.bridge.log("MANUAL", f"티칭 포즈 저장 완료: '{name}' J={joints[:6]} TCP={pose[:3]}")

    def _move_taught_joints(self) -> None:
        name = self.taught_sel_var.get().strip()
        entry = self._taught_poses.get(name)
        if entry is None:
            self.bridge.log("WARN", "이동할 티칭 포즈를 목록에서 선택하세요.")
            return
        self.bridge.send_move_joints(entry.joints_deg)
        self.bridge.log("MANUAL", f"티칭 포즈 '{name}' 관절 이동(MoveJ) 요청: {entry.joints_deg}°")

    def _move_taught_pose(self) -> None:
        name = self.taught_sel_var.get().strip()
        entry = self._taught_poses.get(name)
        if entry is None:
            self.bridge.log("WARN", "이동할 티칭 포즈를 목록에서 선택하세요.")
            return
        self.bridge.send_move_pose(entry.tcp_pose_mm, ignore_bounds=bool(self.ignore_bounds.get()))
        self.bridge.log("MANUAL", f"티칭 포즈 '{name}' 직선 이동(MoveL) 요청: {entry.tcp_pose_mm[:3]} mm")

    def _delete_taught_pose(self) -> None:
        name = self.taught_sel_var.get().strip()
        if name not in self._taught_poses:
            return
        self._taught_poses = delete_taught_pose(name)
        self._refresh_taught_combo()
        self.bridge.log("MANUAL", f"티칭 포즈 삭제 완료: '{name}'")

    def _move_grip(self, width_mm: float) -> None:
        self.grip_w.set(round(width_mm, 1))
        self.bridge.send_move_gripper(float(width_mm))

    def refresh(self) -> None:
        self._draw_trackpad_guide()
        self.lbl_gw.configure(text=f"{self.grip_w.get():5.1f}mm")
        with self.bridge.lock:
            tel = dict(self.bridge.latest_telemetry)
        if not tel:
            return
        p = tel.get("tcp_pose_mm")
        j = tel.get("joints_deg")
        w = tel.get("gripper_width_mm")
        h = tel.get("holding_object")
        gd = tel.get("gripper_grip_detected")
        if p and len(p) >= 6:
            self.lbl_tcp.configure(
                text=f"TCP: X={p[0]:6.1f} Y={p[1]:6.1f} Z={p[2]:6.1f} | ZYZ=({p[3]:5.1f},{p[4]:5.1f},{p[5]:5.1f})°"
            )
        if j and len(j) >= 6:
            self.lbl_jnt.configure(
                text=f"JNT: [{j[0]:5.1f}, {j[1]:5.1f}, {j[2]:5.1f}, {j[3]:5.1f}, {j[4]:5.1f}, {j[5]:5.1f}]°"
            )
        w_txt = f"{w:.1f} mm" if w is not None else "--"
        self.lbl_rg2.configure(
            text=f"RG2: {w_txt} | holding={h} (GRIP={gd}) | phase={tel.get('active_phase')}"
        )
