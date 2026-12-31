"""카메라 · 파지축 오버레이 · 클릭/드래그 · 6-DoF 반구 각도 다이얼 · 측면 집기높이(Zg) 시각 슬라이더 패널."""

from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import ttk
from typing import Optional, Tuple

from PIL import Image as PilImage, ImageTk

from cobot2_control.robot_tasks import GraspTarget, load_zone_config
from cobot2_perception.grasp_math import build_6dof_grasp_quat, decompose_6dof_grasp_quat
from .ros_bridge import HmiRosBridge, Pixel3DResult


class CameraGraspPanel(ttk.LabelFrame):
    """실기(1280x720) · Gazebo(640x480) 해상도 자동 스케일링 + 6-DoF 접근각 다이얼 & 집기높이 슬라이더."""

    CANVAS_W = 640
    CANVAS_H = 440

    def __init__(self, parent, bridge: HmiRosBridge) -> None:
        super().__init__(parent, text="가상/실기 D435i 영상 · 6-DoF 파지점·각도·집기높이 지정 (GT 0%)", padding=5)
        self.bridge = bridge
        self.zone_cfg = load_zone_config()
        self._floor_mm: float = float(self.zone_cfg.floor_z_mm)
        self._zones_path: Optional[str] = None
        self._zones_applied: bool = False
        self._zones_next_fetch: float = 0.0
        self._photo = None
        self._raw_w: int = 640
        self._raw_h: int = 480
        self._drag_start_canvas: Optional[Tuple[int, int]] = None
        self._drag_line_id: Optional[int] = None
        self._last_synced_target_stamp: float = 0.0

        # 6-DoF orientation state:
        #   elevation_deg: 90=수직 하향(-Z), 0=수평 정면 (내부 tilt_deg = 90 - elevation_deg)
        #   azimuth_deg:   0=+X 전방, +90=+Y 좌측, -90=-Y 우측
        self.elevation_deg_var = tk.DoubleVar(value=90.0)
        self.azimuth_deg_var = tk.DoubleVar(value=0.0)
        self.ent_yaw = tk.DoubleVar(value=0.0)  # 손목 회전(Roll / 수직 시 Yaw)
        self.use_6dof_dial = tk.BooleanVar(value=False)

        # 상단 모드 선택 바
        bar1 = ttk.Frame(self)
        bar1.pack(fill="x", pady=(0, 3))
        ttk.Label(bar1, text="화면:").pack(side="left")
        self.view_mode = tk.StringVar(value="grasp_overlay")
        for text, val in (("파지축 오버레이", "grasp_overlay"), ("원본 RGB", "rgb"), ("원격 Seg", "seg")):
            ttk.Radiobutton(bar1, text=text, value=val, variable=self.view_mode).pack(side="left", padx=3)
        self.lbl_fps = ttk.Label(bar1, text="RGB 0.0Hz", foreground="#495057")
        self.lbl_fps.pack(side="right", padx=4)

        bar2 = ttk.Frame(self)
        bar2.pack(fill="x", pady=(0, 3))
        ttk.Label(bar2, text="좌클릭:").pack(side="left")
        self.click_mode = tk.StringVar(value="pick")
        ttk.Radiobutton(bar2, text="파지점(드래그=축)", value="pick", variable=self.click_mode).pack(side="left", padx=2)
        ttk.Radiobutton(bar2, text="버튼 법선(PRESS)", value="surface_press", variable=self.click_mode).pack(side="left", padx=2)
        ttk.Radiobutton(bar2, text="2차/목표지점", value="dest", variable=self.click_mode).pack(side="left", padx=2)
        ttk.Radiobutton(bar2, text="클릭 상공 이동", value="move_above", variable=self.click_mode).pack(side="left", padx=2)
        self.pin_center_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar2, text="클릭=중심", variable=self.pin_center_var).pack(side="left", padx=2)
        self.drag_span_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar2, text="드래그=폭+축", variable=self.drag_span_var).pack(side="left", padx=2)
        ttk.Label(bar2, text="상공(mm):").pack(side="right")
        self.clearance_var = tk.DoubleVar(value=90.0)
        ttk.Spinbox(bar2, from_=30, to=250, increment=10, width=4, textvariable=self.clearance_var).pack(side="right", padx=2)

        # 카메라 캔버스 (실기 1280x720 등 임의 해상도를 자동 역변환)
        self.canvas = tk.Canvas(
            self, width=self.CANVAS_W, height=self.CANVAS_H, bg="#181a1f", cursor="crosshair",
            highlightthickness=1, highlightbackground="#495057",
        )
        self.canvas.pack()
        self._img_item = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<ButtonPress-1>", self._on_left_press)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_release)
        self.canvas.bind("<ButtonPress-3>", self._on_right_click)

        # 타깃 상태 표시줄 (고정 wraplength로 raw float/긴 라벨이 오른쪽 패널을 밀어내지 않도록 차단)
        self.lbl_primary = ttk.Label(
            self,
            text="주 타깃: 없음 (관찰자세 이동 후 물체 클릭 또는 드래그)",
            foreground="#0b7285",
            wraplength=self.CANVAS_W,
            justify="left",
        )
        self.lbl_primary.pack(fill="x", pady=(3, 1))
        self.lbl_secondary = ttk.Label(
            self,
            text="2차/목표 지점: 없음 (우클릭으로 배치/받침대 3D 지점 지정)",
            foreground="#5c7cfa",
            wraplength=self.CANVAS_W,
            justify="left",
        )
        self.lbl_secondary.pack(fill="x", pady=(0, 3))

        # ----- 6-DoF 접근 각도(방위각·고도각·롤) & 측면 집기높이(Zg) 시각 위젯 -----
        viz6 = ttk.LabelFrame(self, text="6-DoF 접근 각도 (방위각 · 고도각 · 시선일치) & 측면 집기높이(Zg)", padding=4)
        viz6.pack(fill="x", pady=(0, 3))

        ang_ctrl = ttk.Frame(viz6)
        ang_ctrl.pack(side="left", padx=(0, 8), fill="x", expand=True)

        top_a = ttk.Frame(ang_ctrl)
        top_a.pack(fill="x")
        ttk.Checkbutton(top_a, text="클릭 시 이 6-DoF 각도 고정", variable=self.use_6dof_dial).pack(side="left")
        self.lbl_6dof = ttk.Label(top_a, text="방위 +0° | 고도 90° | 회전 +0°", font=("Monospace", 8, "bold"))
        self.lbl_6dof.pack(side="right")

        p_row = ttk.Frame(ang_ctrl)
        p_row.pack(fill="x", pady=(2, 2))
        ttk.Button(p_row, text="수직 아래", width=8, command=lambda: self._set_6dof_preset(0.0, 0.0)).pack(side="left", padx=1)
        ttk.Button(p_row, text="사선 45°", width=8, command=lambda: self._set_6dof_preset(45.0, 0.0)).pack(side="left", padx=1)
        ttk.Button(p_row, text="정면 수평", width=8, command=lambda: self._set_6dof_preset(90.0, 0.0)).pack(side="left", padx=1)
        ttk.Button(p_row, text="현재 시선 일치", width=12, command=self._align_6dof_to_current_view).pack(side="left", padx=(4, 1))

        az_row = ttk.Frame(ang_ctrl)
        az_row.pack(fill="x")
        ttk.Label(az_row, text="방위(좌+/우-):", width=11).pack(side="left")
        ttk.Scale(
            az_row, from_=-180.0, to=180.0, variable=self.azimuth_deg_var, orient="horizontal", length=140,
            command=lambda _v: self._on_live_6dof_widget_changed(),
        ).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Spinbox(az_row, from_=-180, to=180, increment=5, width=5, textvariable=self.azimuth_deg_var, command=self._on_live_6dof_widget_changed).pack(side="left")

        el_row = ttk.Frame(ang_ctrl)
        el_row.pack(fill="x")
        ttk.Label(el_row, text="고도(수평0/하90):", width=11).pack(side="left")
        ttk.Scale(
            el_row, from_=0.0, to=90.0, variable=self.elevation_deg_var, orient="horizontal", length=140,
            command=lambda _v: self._on_live_6dof_widget_changed(),
        ).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Spinbox(el_row, from_=0, to=90, increment=5, width=5, textvariable=self.elevation_deg_var, command=self._on_live_6dof_widget_changed).pack(side="left")

        roll_row = ttk.Frame(ang_ctrl)
        roll_row.pack(fill="x")
        ttk.Label(roll_row, text="손가락회전°:", width=11).pack(side="left")
        ttk.Scale(
            roll_row, from_=-90.0, to=90.0, variable=self.ent_yaw, orient="horizontal", length=140,
            command=lambda _v: self._on_live_6dof_widget_changed(),
        ).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Spinbox(roll_row, from_=-90, to=90, increment=5, width=5, textvariable=self.ent_yaw, command=self._on_live_6dof_widget_changed).pack(side="left")

        # 우: 물체 측면 집기높이(Zg) 시각 막대 + 슬라이더
        z_box = ttk.Frame(viz6)
        z_box.pack(side="left", fill="x", expand=True)
        self.z_canvas = tk.Canvas(z_box, width=78, height=104, bg="#12161f", highlightthickness=1, highlightbackground="#3b4252")
        self.z_canvas.pack(side="left")
        self.z_canvas.bind("<ButtonPress-1>", self._on_zbar_mouse)
        self.z_canvas.bind("<B1-Motion>", self._on_zbar_mouse)

        z_ctrl = ttk.Frame(z_box)
        z_ctrl.pack(side="left", padx=(5, 0), fill="x", expand=True)
        self.lbl_zbar = ttk.Label(z_ctrl, text="집기높이(Zg): 자동 (상면-깊이)", font=("Sans", 8, "bold"))
        self.lbl_zbar.pack(anchor="w")
        zb_btns = ttk.Frame(z_ctrl)
        zb_btns.pack(anchor="w", pady=2)
        ttk.Button(zb_btns, text="자동", width=4, command=lambda: self._set_zg_ratio(None)).pack(side="left", padx=1)
        ttk.Button(zb_btns, text="상단", width=4, command=lambda: self._set_zg_ratio(0.75)).pack(side="left", padx=1)
        ttk.Button(zb_btns, text="중간", width=4, command=lambda: self._set_zg_ratio(0.50)).pack(side="left", padx=1)
        ttk.Button(zb_btns, text="하단", width=4, command=lambda: self._set_zg_ratio(0.22)).pack(side="left", padx=1)
        ttk.Label(z_ctrl, text="막대 위/아래 드래그로\n집을 높이를 직접 조절", font=("Sans", 8), foreground="#868e96").pack(anchor="w")

        # ----- 숫자 직접 편집 바 (정밀 미세 조정용) -----
        man = ttk.LabelFrame(self, text="파지 좌표 · 폭 · 집기높이(Zg) 수치 미세 편집", padding=4)
        man.pack(fill="x")

        row_a = ttk.Frame(man)
        row_a.pack(fill="x", pady=1)
        self.ent_label = tk.StringVar(value="")
        self.ent_x = tk.DoubleVar(value=370.0)
        self.ent_y = tk.DoubleVar(value=85.0)
        self.ent_z = tk.DoubleVar(value=190.0)
        self.ent_w = tk.DoubleVar(value=55.0)
        self.ent_h = tk.DoubleVar(value=90.0)
        self.ent_zg = tk.StringVar(value="")

        for lbl, var, w in (
            ("라벨", self.ent_label, 6),
            ("X", self.ent_x, 5),
            ("Y", self.ent_y, 5),
            ("Z상면", self.ent_z, 5),
            ("폭W", self.ent_w, 4),
            ("높이H", self.ent_h, 4),
            ("회전°", self.ent_yaw, 4),
            ("집기Zg", self.ent_zg, 5),
        ):
            ttk.Label(row_a, text=lbl).pack(side="left", padx=(2, 1))
            ttk.Entry(row_a, textvariable=var, width=w).pack(side="left", padx=(0, 2))

        row_b = ttk.Frame(man)
        row_b.pack(fill="x", pady=(3, 0))
        self.lock_manual_w_z = tk.BooleanVar(value=False)
        ttk.Checkbutton(row_b, text="클릭 시 수동 폭W·집기Zg 고정", variable=self.lock_manual_w_z).pack(side="left", padx=2)
        ttk.Button(row_b, text="추정값 불러오기", command=self._load_current_target).pack(side="left", padx=2)
        ttk.Button(row_b, text="수동 주 타깃 적용", command=self._apply_manual_primary).pack(side="left", padx=2)
        ttk.Button(row_b, text="2차 적용", command=self._apply_manual_secondary).pack(side="left", padx=2)
        ttk.Button(row_b, text="초기화", command=self._clear_targets).pack(side="right", padx=2)

        self._redraw_6dof_widgets()

    def _sync_floor_from_server(self) -> None:
        """서버(task_executor)가 사용 중인 zones 파일로 바닥 높이를 동기화합니다 (실기 29.5 mm / Gazebo 99 mm)."""
        if self._zones_applied:
            return
        if self._zones_path is None:
            now = time.monotonic()
            if now >= self._zones_next_fetch:
                self._zones_next_fetch = now + 5.0
                self.bridge.fetch_zones_config_path(lambda path: setattr(self, "_zones_path", path), timeout_sec=2.0)
            return
        self._zones_applied = True
        if not self._zones_path:
            return
        try:
            cfg = load_zone_config(self._zones_path)
        except Exception as exc:
            self.bridge.log("WARN", f"서버 zones 설정 읽기 실패 — 바닥 높이 {self._floor_mm:.1f} mm 유지: {exc}")
            return
        self.zone_cfg = cfg
        self._floor_mm = float(cfg.floor_z_mm)
        self._redraw_6dof_widgets()
        self.bridge.log("INFO", f"작업대 바닥 높이를 서버 설정으로 동기화했습니다: {self._floor_mm:.1f} mm")

    def _object_height_mm(self) -> float:
        """물체 높이(mm). 카메라 기준 상면 Z와 TCP 기준 바닥 Z의 영점 차이를 섞지 않도록 추정 높이를 사용합니다."""
        try:
            return max(15.0, float(self.ent_h.get()))
        except Exception:
            return 90.0

    # ----- Coordinate Mapping (Canvas <-> Raw Camera Resolution e.g. 1280x720 or 640x480) -----

    def _clamp_canvas(self, x: int, y: int) -> Tuple[int, int]:
        return max(0, min(self.CANVAS_W - 1, int(x))), max(0, min(self.CANVAS_H - 1, int(y)))

    def _canvas_to_raw_uv(self, cx: int, cy: int) -> Tuple[int, int]:
        cx_c, cy_c = self._clamp_canvas(cx, cy)
        ru = int(round(cx_c * float(self._raw_w) / float(self.CANVAS_W)))
        rv = int(round(cy_c * float(self._raw_h) / float(self.CANVAS_H)))
        return max(0, min(self._raw_w - 1, ru)), max(0, min(self._raw_h - 1, rv))

    # ----- 6-DoF Azimuth/Elevation & Side-Profile Zg Bar -----

    def _current_tilt_deg(self) -> float:
        return max(0.0, min(90.0, 90.0 - float(self.elevation_deg_var.get())))

    def _current_6dof_quat(self) -> Tuple[float, float, float, float]:
        return build_6dof_grasp_quat(
            self._current_tilt_deg(),
            float(self.azimuth_deg_var.get()),
            float(self.ent_yaw.get()),
        )

    def _set_6dof_preset(self, tilt_deg: float, azimuth_deg: float) -> None:
        self.elevation_deg_var.set(round(max(0.0, min(90.0, 90.0 - float(tilt_deg))), 1))
        self.azimuth_deg_var.set(round(float(azimuth_deg), 1))
        self.use_6dof_dial.set(tilt_deg > 0.5)
        self._on_live_6dof_widget_changed()

    def _align_6dof_to_current_view(self) -> None:
        with self.bridge.lock:
            q = self.bridge.latest_telemetry.get("tcp_quat_xyzw")
        if not q or len(q) != 4 or sum(v * v for v in q) < 1e-6:
            self.bridge.log("WARN", "현재 TCP 자세 텔레메트리가 없어 시선 일치를 수행할 수 없습니다.")
            return
        tilt, az, roll = decompose_6dof_grasp_quat(q)
        self.elevation_deg_var.set(round(max(0.0, min(90.0, 90.0 - tilt)), 1))
        self.azimuth_deg_var.set(round(az, 1))
        self.ent_yaw.set(round(roll, 1))
        self.use_6dof_dial.set(tilt > 0.5)
        self._on_live_6dof_widget_changed()
        self.bridge.log("INFO", f"현재 시선 일치 적용: 방위 {az:+.1f}°, 고도 {90.0 - tilt:.1f}°, 회전 {roll:+.1f}°")

    def _on_zbar_mouse(self, ev) -> None:
        top_y, bot_y = 16.0, 90.0
        frac = max(0.08, min(0.96, (bot_y - float(ev.y)) / (bot_y - top_y)))
        self._set_zg_ratio(frac)

    def _set_zg_ratio(self, ratio: Optional[float]) -> None:
        if ratio is None:
            self.ent_zg.set("")
        else:
            h_obj = self._object_height_mm()
            zg = max(self._floor_mm + 8.0, self._floor_mm + h_obj * float(ratio))
            self.ent_zg.set(f"{zg:.1f}")
        self._on_live_6dof_widget_changed()

    def _on_live_6dof_widget_changed(self) -> None:
        self._redraw_6dof_widgets()
        with self.bridge.lock:
            cur = self.bridge.primary_target
        if cur is not None and cur.grasp_ok and cur.base_mm:
            # 기존 타깃의 XY·폭·높이는 유지한 채 새 6-DoF 자세와 집기높이(Zg)를 즉시 반영
            zg_s = self.ent_zg.get().strip()
            zg_val = None
            if zg_s:
                try:
                    zg_val = float(zg_s)
                except ValueError:
                    zg_val = cur.grasp_z_mm
            updated = GraspTarget(
                grasp_ok=True,
                name=cur.name,
                stamp=time.time(),
                base_mm=list(cur.base_mm),
                quat_xyzw=list(self._current_6dof_quat()),
                width_mm=cur.width_mm,
                height_mm=cur.height_mm,
                angle_deg=round(float(self.ent_yaw.get()), 1),
                clearance_width_mm=cur.clearance_width_mm,
                side_mm=cur.side_mm,
                score=cur.score,
                source="manual_6dof_hmi",
                grasp_z_mm=zg_val,
            )
            self.bridge.send_manual_target(updated, slot="primary")

    def _redraw_6dof_widgets(self) -> None:
        el = float(self.elevation_deg_var.get())
        az = float(self.azimuth_deg_var.get())
        roll = float(self.ent_yaw.get())
        self.lbl_6dof.configure(text=f"방위 {az:+.0f}° | 고도 {el:.0f}° | 회전 {roll:+.0f}°")

        # 2) Side-profile Zg bar
        zc = self.z_canvas
        zc.delete("all")
        top_y, bot_y = 16.0, 90.0
        zc.create_line(8, bot_y, 70, bot_y, fill="#adb5bd", width=2)
        zc.create_text(39, 98, text=f"바닥 {self._floor_mm:.0f}", fill="#868e96", font=("Sans", 7))
        h_obj = self._object_height_mm()
        z_top = self._floor_mm + h_obj
        zc.create_rectangle(24, top_y, 54, bot_y, fill="#1f4e3d", outline="#3fb950", width=1)
        zc.create_text(39, 8, text=f"상면 {z_top:.0f}", fill="#69db7c", font=("Sans", 7))

        zg_s = self.ent_zg.get().strip()
        is_auto = True
        if zg_s:
            try:
                zg_mm = float(zg_s)
                is_auto = False
            except ValueError:
                zg_mm = max(self._floor_mm + 8.0, z_top - float(self.zone_cfg.grip_depth_mm))
        else:
            zg_mm = max(self._floor_mm + 8.0, z_top - float(self.zone_cfg.grip_depth_mm))
        is_locked = bool(self.lock_manual_w_z.get()) and (not is_auto)
        frac = max(0.0, min(1.0, (zg_mm - self._floor_mm) / h_obj))
        gy = bot_y - frac * (bot_y - top_y)
        col_g = "#ffd43b" if is_locked else "#39c5cf"
        zc.create_line(12, gy, 66, gy, fill=col_g, width=3)
        zc.create_polygon(12, gy - 4, 12, gy + 4, 19, gy, fill=col_g)
        zc.create_polygon(66, gy - 4, 66, gy + 4, 59, gy, fill=col_g)
        tag_mode = "수동 고정" if is_locked else ("서버 값 표시" if not is_auto else "자동")
        self.lbl_zbar.configure(text=f"집기높이 Zg = {zg_mm:.0f} mm ({tag_mode})")

    # ----- Camera Canvas Mouse Handlers -----

    def _on_left_press(self, ev) -> None:
        cx, cy = self._clamp_canvas(ev.x, ev.y)
        self._drag_start_canvas = (cx, cy)
        if self._drag_line_id is not None:
            self.canvas.delete(self._drag_line_id)
            self._drag_line_id = None

    def _on_left_drag(self, ev) -> None:
        if self._drag_start_canvas is None or self.click_mode.get() != "pick":
            return
        cx2, cy2 = self._clamp_canvas(ev.x, ev.y)
        cx1, cy1 = self._drag_start_canvas
        if self._drag_line_id is not None:
            self.canvas.delete(self._drag_line_id)
        self._drag_line_id = self.canvas.create_line(
            cx1, cy1, cx2, cy2, fill="#ffa94d", width=3, arrow=tk.LAST
        )

    def _on_left_release(self, ev) -> None:
        if self._drag_start_canvas is None:
            return
        cx1, cy1 = self._drag_start_canvas
        cx2, cy2 = self._clamp_canvas(ev.x, ev.y)
        self._drag_start_canvas = None
        if self._drag_line_id is not None:
            self.canvas.delete(self._drag_line_id)
            self._drag_line_id = None

        u1, v1 = self._canvas_to_raw_uv(cx1, cy1)
        u2, v2 = self._canvas_to_raw_uv(cx2, cy2)
        mode = self.click_mode.get()
        label = self.ent_label.get().strip() or "object"

        if mode == "dest":
            self._set_secondary_point(u1, v1, label=label if label != "object" else "place_spot")
            return

        if mode == "surface_press":
            self.bridge.send_surface_press_click(u1, v1, slot="primary", label=label if label != "object" else "button")
            self.bridge.log("PERCEPT", f"버튼 법선(PRESS) 요청: raw=({u1},{v1}) label='{label}'")
            return

        if mode == "move_above":
            clearance = float(self.clearance_var.get())
            self.bridge.log("MANUAL", f"클릭 지점 raw=({u1}, {v1}) 3D 역투영 후 상공 +{clearance:.0f} mm 이동 요청...")

            def _on_pt(res: Pixel3DResult) -> None:
                if not res.ok or res.base_mm is None:
                    self.bridge.log("ERROR", f"클릭 지점({u1},{v1}) 3D 깊이 역투영 실패")
                    return
                base_mm = res.base_mm
                self.bridge.log("MANUAL", f"클릭 3D 좌표 base={list(base_mm)} -> 상공 +{clearance:.0f} mm 이동")
                self.bridge.send_move_above_point(base_mm, z_offset_mm=clearance)

            self.bridge.query_pixel_3d(u1, v1, _on_pt)
            return

        is_drag = math.hypot(cx2 - cx1, cy2 - cy1) >= 12.0
        drag_uv = (u2, v2) if is_drag else None
        drag_span = bool(self.drag_span_var.get())
        pin = bool(self.pin_center_var.get()) or (drag_uv is not None and not drag_span)
        ov_w = None
        ov_zg = None
        # `ent_zg`는 직전 서버 추정 결과 표시 칸을 겸하므로, 체크박스 활성 시에만 수동 override로 재전송합니다.
        if self.lock_manual_w_z.get():
            zg_raw = self.ent_zg.get().strip()
            if zg_raw:
                try:
                    ov_zg = float(zg_raw)
                except ValueError:
                    self.bridge.log("WARN", f"집기Zg 값이 숫자가 아닙니다: {zg_raw!r}")
            try:
                ov_w = float(self.ent_w.get())
            except Exception:
                pass
        ov_quat = list(self._current_6dof_quat()) if (self.use_6dof_dial.get() and not is_drag) else None
        self.bridge.send_grasp_click(
            u1,
            v1,
            slot="primary",
            label=label,
            drag_uv=drag_uv,
            drag_defines_span=drag_span,
            override_width_mm=ov_w,
            override_grasp_z_mm=ov_zg,
            override_quat_xyzw=ov_quat,
            pin_click_center=pin,
        )
        if drag_uv is not None:
            mode_txt = "양쪽손가락(중심+축+폭)" if (drag_span and ov_w is None) else "수동 축+폭"
            self.bridge.log("PERCEPT", f"수동 드래그 요청[{mode_txt}]: raw=({u1},{v1})->({u2},{v2})")
        else:
            self.bridge.log("PERCEPT", f"파지점 클릭 요청: raw=({u1},{v1}) label='{label}'")

    def _set_secondary_point(self, u: int, v: int, *, label: str = "place_spot") -> None:
        """2차/목표 지점을 SAM/파지 추정 없이 단일 픽셀 3D 역투영으로 직접 지정합니다."""
        self.bridge.log("PERCEPT", f"2차/목표 지점 3D 역투영 요청: raw=({u}, {v}) label='{label}'")

        def _on_pt(res: Pixel3DResult) -> None:
            if not res.ok or res.base_mm is None:
                self.bridge.log("ERROR", f"2차/목표 지점({u},{v}) 3D 깊이 역투영 실패")
                return
            tgt = GraspTarget(
                grasp_ok=True,
                name=label or "place_spot",
                stamp=time.time(),
                base_mm=list(res.base_mm),
                width_mm=0.0,
                height_mm=0.0,
                angle_deg=0.0,
                side_mm=0.0,
                score=100.0,
                source="query_point_3d",
            )
            self.bridge.send_manual_target(tgt, slot="secondary")
            self.bridge.log(
                "PERCEPT",
                f"2차/목표 지점 등록 완료: {tgt.name} base={list(res.base_mm)} (query_point_3d)",
            )

        self.bridge.query_pixel_3d(u, v, _on_pt)

    def _on_right_click(self, ev) -> None:
        u, v = self._canvas_to_raw_uv(ev.x, ev.y)
        self._set_secondary_point(u, v, label="place_spot")

    def _load_current_target(self) -> None:
        with self.bridge.lock:
            t = self.bridge.primary_target
        if t is None or not t.base_mm:
            self.bridge.log("WARN", "불러올 주 타깃 추정값이 없습니다.")
            return
        self._sync_fields_from_target(t)

    def _sync_fields_from_target(self, t: GraspTarget) -> None:
        if not t.base_mm:
            return
        self.ent_label.set("" if t.name in ("object", "unknown") else t.name)
        self.ent_x.set(round(t.base_mm[0], 1))
        self.ent_y.set(round(t.base_mm[1], 1))
        self.ent_z.set(round(t.base_mm[2], 1))
        self.ent_w.set(round(t.width_mm, 1))
        self.ent_h.set(round(t.height_mm, 1))
        if t.quat_xyzw and len(t.quat_xyzw) == 4:
            tilt, az, roll = decompose_6dof_grasp_quat(t.quat_xyzw)
            self.elevation_deg_var.set(round(max(0.0, min(90.0, 90.0 - tilt)), 1))
            self.azimuth_deg_var.set(az)
            self.ent_yaw.set(roll)
        else:
            self.ent_yaw.set(round(t.angle_deg, 1))
        if not self.lock_manual_w_z.get():
            self.ent_zg.set("" if t.grasp_z_mm is None else f"{t.grasp_z_mm:.1f}")
        self._redraw_6dof_widgets()

    def _build_manual_target(self) -> Optional[GraspTarget]:
        try:
            x, y, z = float(self.ent_x.get()), float(self.ent_y.get()), float(self.ent_z.get())
            w, h, yaw = float(self.ent_w.get()), float(self.ent_h.get()), float(self.ent_yaw.get())
            zg_s = self.ent_zg.get().strip()
            zg = float(zg_s) if zg_s else None
        except Exception as exc:
            self.bridge.log("ERROR", f"수동 타깃 숫자 입력 오류: {exc}")
            return None
        return GraspTarget(
            grasp_ok=True,
            name=self.ent_label.get().strip() or "object",
            stamp=time.time(),
            base_mm=[x, y, z],
            quat_xyzw=list(self._current_6dof_quat()),
            width_mm=w,
            height_mm=h,
            angle_deg=yaw,
            side_mm=0.0,
            score=100.0,
            source="manual_hmi",
            grasp_z_mm=zg,
        )

    def _apply_manual_primary(self) -> None:
        gt = self._build_manual_target()
        if gt is not None:
            self.bridge.send_manual_target(gt, slot="primary")
            self.bridge.log(
                "PERCEPT",
                f"수동 6-DoF 주 타깃 적용: {gt.name} base={gt.base_mm} 방위={self.azimuth_deg_var.get():.0f}° 고도={self.elevation_deg_var.get():.0f}° 회전={gt.angle_deg:.0f}°",
            )

    def _apply_manual_secondary(self) -> None:
        gt = self._build_manual_target()
        if gt is not None:
            self.bridge.send_manual_target(gt, slot="secondary")
            self.bridge.log("PERCEPT", f"수동 2차 목표 적용: {gt.name} base={gt.base_mm}")

    def _clear_targets(self) -> None:
        self.bridge.clear_targets()
        self.ent_zg.set("")
        self._redraw_6dof_widgets()
        self.bridge.log("INFO", "선택된 타깃 및 오버레이를 초기화했습니다.")

    def refresh(self) -> None:
        self._sync_floor_from_server()
        vm = self.view_mode.get()
        with self.bridge.lock:
            if vm == "grasp_overlay":
                img = self.bridge.latest_grasp_overlay if self.bridge.latest_grasp_overlay is not None else self.bridge.latest_rgb
            elif vm == "seg":
                img = self.bridge.latest_seg_overlay if self.bridge.latest_seg_overlay is not None else self.bridge.latest_rgb
            else:
                img = self.bridge.latest_rgb
            t1 = self.bridge.primary_target
            t2 = self.bridge.secondary_target

        fps_rgb, fps_ov = self.bridge.get_camera_fps()
        self.lbl_fps.configure(text=f"RGB {fps_rgb:.1f}Hz ({self._raw_w}x{self._raw_h}) | Ov {fps_ov:.1f}Hz")

        if img is not None:
            h, w = img.shape[:2]
            self._raw_w, self._raw_h = int(w), int(h)
            pil = PilImage.fromarray(img)
            if (w, h) != (self.CANVAS_W, self.CANVAS_H):
                pil = pil.resize((self.CANVAS_W, self.CANVAS_H))
            self._photo = ImageTk.PhotoImage(pil)
            self.canvas.itemconfigure(self._img_item, image=self._photo)

        if self.bridge.estimate_busy:
            self.lbl_primary.configure(
                text="주 타깃: 파지점 추정 계산 중... (완료 전 태스크 실행 잠금)",
                foreground="#d9480f",
            )
        elif t1 is not None:
            if t1.grasp_ok and t1.stamp != self._last_synced_target_stamp and t1.source != "manual_6dof_hmi":
                self._last_synced_target_stamp = t1.stamp
                self._sync_fields_from_target(t1)
            zg_txt = f" Zg={t1.grasp_z_mm:.0f}" if t1.grasp_z_mm is not None else ""
            b1_txt = f"[{t1.base_mm[0]:.1f}, {t1.base_mm[1]:.1f}, {t1.base_mm[2]:.1f}]" if t1.base_mm else "None"
            self.lbl_primary.configure(
                text=f"주 타깃 [{t1.source}] {t1.name} | ok={t1.grasp_ok} | "
                f"base={b1_txt}{zg_txt} | W={t1.width_mm:.1f} H={t1.height_mm:.1f} 고도={self.elevation_deg_var.get():.0f}° 방위={self.azimuth_deg_var.get():+.0f}° 회전={t1.angle_deg:+.1f}°",
                foreground="#0b7285",
            )
        else:
            self.lbl_primary.configure(
                text="주 타깃: 없음 (관찰자세 이동 후 물체 클릭/드래그 또는 6-DoF 다이얼 지정)",
                foreground="#0b7285",
            )

        if t2 is not None:
            b2_txt = f"[{t2.base_mm[0]:.1f}, {t2.base_mm[1]:.1f}, {t2.base_mm[2]:.1f}]" if t2.base_mm else "None"
            self.lbl_secondary.configure(
                text=f"2차/목표 [{t2.source}] {t2.name} | base={b2_txt} H={t2.height_mm:.1f}mm"
            )
        else:
            self.lbl_secondary.configure(text="2차/목표 지점: 없음 (우클릭으로 임의 배치·받침대 지점 지정)")
