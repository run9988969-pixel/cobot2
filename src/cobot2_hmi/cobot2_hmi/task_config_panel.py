"""Wave 1/2 태스크 실행 · 임의 목적지 · 2스텝 Closed-Loop & ROS 2 Dynamic Parameters 설정 패널."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, List, Optional, Set, Tuple

from cobot2_control.robot_tasks import load_zone_config
from .ros_bridge import HmiRosBridge, RuntimeParamUpdate


class TaskAndConfigPanel(ttk.Frame):
    """Canonical ROS 2 ExecuteTask Action + SetParameters runtime tuning panel."""

    def __init__(self, parent, bridge: HmiRosBridge) -> None:
        super().__init__(parent, padding=6)
        self.bridge = bridge
        self.zone_cfg = load_zone_config()
        zone_names = sorted(self.zone_cfg.zones.keys()) or ["place_default", "safe_drop", "user_handover"]

        df = ttk.LabelFrame(self, text="배치 · 밀기 목적지 설정 (PLACE_AT / PUSH_SLIDE)", padding=6)
        df.pack(fill="x", pady=(0, 6))

        self.dest_mode = tk.StringVar(value="zone")
        self._last_secondary_obj_id: Optional[int] = None
        r1 = ttk.Frame(df)
        r1.pack(fill="x", pady=1)
        ttk.Radiobutton(r1, text="등록 구역:", value="zone", variable=self.dest_mode).pack(side="left")
        self.zone_var = tk.StringVar(value=zone_names[0])
        ttk.Combobox(r1, textvariable=self.zone_var, values=zone_names, width=15, state="readonly").pack(side="left", padx=4)
        ttk.Radiobutton(r1, text="우클릭 3D 지점", value="secondary", variable=self.dest_mode).pack(side="left", padx=6)

        r2 = ttk.Frame(df)
        r2.pack(fill="x", pady=(3, 0))
        ttk.Radiobutton(r2, text="직접 좌표:", value="custom_xyz", variable=self.dest_mode).pack(side="left")
        self.dx = tk.DoubleVar(value=420.0)
        self.dy = tk.DoubleVar(value=-120.0)
        self.dz = tk.DoubleVar(value=130.0)
        for lbl, var in (("X", self.dx), ("Y", self.dy), ("Z", self.dz)):
            ttk.Label(r2, text=lbl).pack(side="left", padx=(4, 1))
            ttk.Entry(r2, textvariable=var, width=6).pack(side="left")

        tf = ttk.LabelFrame(self, text="태스크 실행 (Action: /cobot2/execute_task)", padding=6)
        tf.pack(fill="x", pady=(0, 6))

        ho_row = ttk.Frame(tf)
        ho_row.pack(fill="x", pady=(0, 4))
        ttk.Label(ho_row, text="HANDOVER 해제:").pack(side="left")
        self.release_mode = tk.StringVar(value="hybrid")
        for m in ("hybrid", "force_pull", "confirm", "immediate"):
            ttk.Radiobutton(ho_row, text=m, value=m, variable=self.release_mode).pack(side="left", padx=2)
        self.var_closed_loop = tk.BooleanVar(value=False)
        ttk.Checkbutton(ho_row, text="2-Step 근접 재관측", variable=self.var_closed_loop).pack(side="right")

        btn_grid = ttk.Frame(tf)
        btn_grid.pack(fill="x")
        buttons = [
            ("관찰자세 (LOOKOUT)", "RETURN_LOOKOUT"),
            ("전달 (HANDOVER)", "HANDOVER"),
            ("지정 배치 (PLACE_AT)", "PLACE_AT"),
            ("물체 위 배치 (PLACE_ON)", "PLACE_ON_OBJECT"),
            ("트레이 정리 (TIDY)", "TIDY"),
            ("버튼 누르기 (PRESS)", "PRESS"),
            ("밀어 옮기기 (PUSH_SLIDE)", "PUSH_SLIDE"),
        ]
        for idx, (label, act) in enumerate(buttons):
            ttk.Button(btn_grid, text=label, width=21, command=lambda a=act: self._send_task(a)).grid(
                row=idx // 2, column=idx % 2, padx=3, pady=3, sticky="ew"
            )
        btn_grid.columnconfigure(0, weight=1)
        btn_grid.columnconfigure(1, weight=1)

        cf = ttk.LabelFrame(self, text="런타임 ROS 2 Dynamic Parameters (SetParameters 즉시 적용)", padding=6)
        cf.pack(fill="x", pady=(0, 6))

        defs = self.zone_cfg.defaults
        self.var_safety_f = tk.DoubleVar(value=float(defs.get("safety_max_force_n", 20.0)))
        self.var_touch_f = tk.DoubleVar(value=float(defs.get("touch_force_n", 8.0)))
        self.var_grip_f = tk.DoubleVar(value=float(defs.get("grip_force_n", 15.0)))
        self.var_grip_depth = tk.DoubleVar(value=float(self.zone_cfg.grip_depth_mm))
        self.var_travel_v = tk.DoubleVar(value=float(defs.get("travel_speed_mm_s", 40.0)))
        self.var_descend_v = tk.DoubleVar(value=float(defs.get("descend_speed_mm_s", 15.0)))
        self.var_manual_guard = tk.BooleanVar(value=True)
        self._dirty_params: Set[str] = set()
        self._suppress_dirty = False
        self._param_vars: Dict[str, tk.Variable] = {
            "safety_max_force_n": self.var_safety_f,
            "touch_force_n": self.var_touch_f,
            "grip_force_n": self.var_grip_f,
            "grip_depth_mm": self.var_grip_depth,
            "travel_speed_mm_s": self.var_travel_v,
            "descend_speed_mm_s": self.var_descend_v,
            "manual_force_guard": self.var_manual_guard,
            "enable_closed_loop_refine": self.var_closed_loop,
        }

        fields = [
            ("safety_max_force_n", "비상 외력 상한 (N):", self.var_safety_f, 5.0, 60.0, 2.0),
            ("touch_force_n", "접촉 감지력 touch (N):", self.var_touch_f, 2.0, 25.0, 1.0),
            ("grip_force_n", "그리퍼 파지력 grip (N):", self.var_grip_f, 5.0, 40.0, 1.0),
            ("grip_depth_mm", "파지 깊이 grip_depth (mm):", self.var_grip_depth, 10.0, 120.0, 5.0),
            ("travel_speed_mm_s", "이동 속도 (mm/s):", self.var_travel_v, 10.0, 150.0, 5.0),
            ("descend_speed_mm_s", "하강 속도 (mm/s):", self.var_descend_v, 5.0, 60.0, 5.0),
        ]
        for r, (key, lbl, var, lo, hi, inc) in enumerate(fields):
            ttk.Label(cf, text=lbl).grid(row=r, column=0, sticky="w", padx=2, pady=2)
            ttk.Spinbox(cf, from_=lo, to=hi, increment=inc, width=7, textvariable=var).grid(row=r, column=1, padx=4, pady=2)
            ttk.Scale(cf, from_=lo, to=hi, variable=var, orient="horizontal", length=130).grid(row=r, column=2, sticky="ew", padx=4)
            ttk.Button(cf, text="적용", width=5, command=lambda k=key: self._apply_single_param(k)).grid(row=r, column=3, padx=(2, 0), pady=2)
        cf.columnconfigure(2, weight=1)

        c_bot = ttk.Frame(cf)
        c_bot.grid(row=len(fields), column=0, columnspan=4, sticky="ew", pady=(4, 0))
        ttk.Checkbutton(c_bot, text="수동 조그 외력 가드", variable=self.var_manual_guard).pack(side="left")
        ttk.Button(c_bot, text="기본값 복원", width=9, command=self._reset_runtime_cfg).pack(side="right", padx=2)
        ttk.Button(c_bot, text="서버 동기화", width=9, command=lambda: self._sync_from_server(silent=False)).pack(side="right", padx=2)
        self.btn_apply_dirty = ttk.Button(c_bot, text="변경분 적용", width=14, command=self._apply_runtime_cfg)
        self.btn_apply_dirty.pack(side="right", padx=2)

        for key, var in self._param_vars.items():
            var.trace_add("write", lambda *_args, k=key: self._mark_dirty(k))
        self.after(300, lambda: self._sync_from_server(silent=True))

        rf = ttk.LabelFrame(self, text="인식 · 6-DoF 파라미터 (/cobot2_grasp_estimator)", padding=6)
        rf_p = rf
        rf_p.pack(fill="x", pady=(0, 6))
        self.var_grasp_algo = tk.StringVar(value="local_antipodal")
        self.var_sampling_mode = tk.StringVar(value="")
        self.var_max_appr_z = tk.DoubleVar(value=-0.08)

        ep_r1 = ttk.Frame(rf_p)
        ep_r1.pack(fill="x", pady=(0, 2))
        ttk.Label(ep_r1, text="알고리즘:").pack(side="left")
        cb_algo = ttk.Combobox(
            ep_r1,
            textvariable=self.var_grasp_algo,
            values=(
                "local_antipodal",
                "local_antipodal_6dof",
                "local_antipodal_6dof_world",
                "local_antipodal_6dof_hybrid",
                "gpg_6dof",
                "pca_2d",
            ),
            state="readonly",
            width=26,
        )
        cb_algo.pack(side="left", padx=(4, 8))
        # 알고리즘 별칭(_world/_hybrid)이 이전 샘플링 오버라이드에 덮어써지지 않도록 자동 초기화
        cb_algo.bind("<<ComboboxSelected>>", lambda _e: self.var_sampling_mode.set(""))
        ttk.Label(ep_r1, text="샘플링(빈값=자동):").pack(side="left")
        ttk.Combobox(
            ep_r1,
            textvariable=self.var_sampling_mode,
            values=("", "camera_cone", "world_z_cone", "hybrid"),
            state="readonly",
            width=12,
        ).pack(side="left", padx=4)

        ep_r2 = ttk.Frame(rf_p)
        ep_r2.pack(fill="x")
        ttk.Label(ep_r2, text="max_approach_z:").pack(side="left")
        ttk.Spinbox(ep_r2, from_=-1.0, to=1.0, increment=0.1, width=6, textvariable=self.var_max_appr_z).pack(side="left", padx=4)
        ttk.Button(ep_r2, text="수평허용(1.0)", width=11, command=lambda: self._apply_estimator_cfg(max_approach_z=1.0)).pack(side="left", padx=2)
        ttk.Button(ep_r2, text="적용", width=6, command=self._apply_estimator_cfg).pack(side="right", padx=2)
        ttk.Button(ep_r2, text="동기화", width=7, command=lambda: self._sync_estimator_from_server(silent=False)).pack(side="right", padx=2)
        self.after(500, lambda: self._sync_estimator_from_server(silent=True))

        rf = ttk.LabelFrame(self, text="핸드오버 확인 · Fail-Hold 복구 (Trigger Services)", padding=6)
        rf.pack(fill="x")
        r_row = ttk.Frame(rf)
        r_row.pack(fill="x")
        ttk.Button(r_row, text="수령 확인 (Confirm)", command=self.bridge.send_confirm).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(r_row, text="안전 배치 복구", command=lambda: self.bridge.call_trigger_async(self.bridge.srv_recover_place, "안전 배치 복구")).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(r_row, text="현재 위치 해제", command=lambda: self.bridge.call_trigger_async(self.bridge.srv_recover_rel, "현재 위치 해제")).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(r_row, text="트레이 초기화", command=lambda: self.bridge.call_trigger_async(self.bridge.srv_reset_tidy, "정리 트레이 초기화")).pack(side="left", fill="x", expand=True, padx=2)

    def _mark_dirty(self, key: str) -> None:
        if self._suppress_dirty:
            return
        self._dirty_params.add(key)
        self._update_apply_btn_label()

    def _update_apply_btn_label(self) -> None:
        n = len(self._dirty_params)
        self.btn_apply_dirty.configure(text=f"변경분 적용 ({n}건)" if n > 0 else "변경분 적용")

    def _build_runtime_update(self, keys: Set[str]) -> RuntimeParamUpdate:
        kwargs: Dict[str, object] = {}
        for k in keys:
            var = self._param_vars.get(k)
            if var is None:
                continue
            try:
                if k in ("manual_force_guard", "enable_closed_loop_refine"):
                    kwargs[k] = bool(var.get())
                else:
                    kwargs[k] = round(float(var.get()), 1)
            except Exception:
                continue
        return RuntimeParamUpdate(**kwargs)

    def _apply_single_param(self, key: str) -> None:
        update = self._build_runtime_update({key})
        self.bridge.send_runtime_config(update)
        self._dirty_params.discard(key)
        self._update_apply_btn_label()

    def _apply_runtime_cfg(self) -> None:
        if not self._dirty_params:
            self.bridge.log("INFO", "변경된 파라미터가 없습니다 (서버 현재 Dynamic Parameters 유지).")
            return
        keys = set(self._dirty_params)
        self.bridge.send_runtime_config(self._build_runtime_update(keys))
        self._dirty_params.clear()
        self._update_apply_btn_label()

    def _reset_runtime_cfg(self) -> None:
        defs = self.zone_cfg.defaults
        self._suppress_dirty = True
        try:
            self.var_safety_f.set(float(defs.get("safety_max_force_n", 20.0)))
            self.var_touch_f.set(float(defs.get("touch_force_n", 8.0)))
            self.var_grip_f.set(float(defs.get("grip_force_n", 15.0)))
            self.var_grip_depth.set(float(self.zone_cfg.grip_depth_mm))
            self.var_travel_v.set(float(defs.get("travel_speed_mm_s", 40.0)))
            self.var_descend_v.set(float(defs.get("descend_speed_mm_s", 15.0)))
            self.var_manual_guard.set(True)
            self.var_closed_loop.set(bool(defs.get("enable_closed_loop_refine", True)))
        finally:
            self._suppress_dirty = False
        self.bridge.send_runtime_config(self._build_runtime_update(set(self._param_vars.keys())))
        self._dirty_params.clear()
        self._update_apply_btn_label()

    def _sync_from_server(self, *, silent: bool = False) -> None:
        def _on_fetched(upd: Optional[RuntimeParamUpdate]) -> None:
            try:
                self.after(0, lambda u=upd: self._apply_fetched_params(u, silent=silent))
            except Exception:
                pass

        self.bridge.fetch_runtime_config(_on_fetched, timeout_sec=1.5 if silent else 2.5)

    def _apply_estimator_cfg(self, *, max_approach_z: Optional[float] = None) -> None:
        if max_approach_z is not None:
            self.var_max_appr_z.set(float(max_approach_z))
        try:
            maz = float(self.var_max_appr_z.get())
        except Exception:
            maz = -0.08
        self.bridge.send_estimator_config(
            grasp_algorithm=self.var_grasp_algo.get(),
            sampling_mode=self.var_sampling_mode.get(),
            max_approach_z=maz,
        )

    def _sync_estimator_from_server(self, *, silent: bool = False) -> None:
        def _on_fetched(cfg: Optional[Dict[str, Any]]) -> None:
            try:
                self.after(0, lambda c=cfg: self._apply_fetched_est_cfg(c, silent=silent))
            except Exception:
                pass

        self.bridge.fetch_estimator_config(_on_fetched, timeout_sec=1.5 if silent else 2.5)

    def _apply_fetched_est_cfg(self, cfg: Optional[Dict[str, Any]], *, silent: bool = False) -> None:
        if not cfg:
            if not silent:
                self.bridge.log("WARN", "/cobot2_grasp_estimator/get_parameters 응답 없음.")
            return
        if "grasp_algorithm" in cfg:
            self.var_grasp_algo.set(str(cfg["grasp_algorithm"]))
        if "grasp_6dof_sampling_mode" in cfg:
            self.var_sampling_mode.set(str(cfg["grasp_6dof_sampling_mode"]))
        if "grasp_6dof_max_approach_z" in cfg:
            self.var_max_appr_z.set(round(float(cfg["grasp_6dof_max_approach_z"]), 2))
        if not silent:
            self.bridge.log("INFO", f"인식 파라미터 동기화 완료: {cfg}")

    def _apply_fetched_params(self, upd: Optional[RuntimeParamUpdate], *, silent: bool = False) -> None:
        if upd is None:
            if not silent:
                self.bridge.log("WARN", "/cobot2_task_executor/get_parameters 응답 없음 — 로컬 기본값 유지.")
            return
        self._suppress_dirty = True
        try:
            for key, var in self._param_vars.items():
                val = getattr(upd, key, None)
                if val is not None:
                    var.set(val)
        finally:
            self._suppress_dirty = False
        self._dirty_params.clear()
        self._update_apply_btn_label()
        self.bridge.log(
            "INFO",
            f"서버 Dynamic Parameters 동기화 완료: grip={upd.grip_force_n}N, vel={upd.travel_speed_mm_s}mm/s, safety={upd.safety_max_force_n}N",
        )

    def _build_destination(self, secondary) -> Tuple[str, Optional[List[float]]]:
        mode = self.dest_mode.get()
        if mode == "zone":
            return self.zone_var.get(), None
        if mode == "secondary":
            if secondary is None or not secondary.base_mm:
                return "", None
            b = secondary.base_mm
            return "", [b[0], b[1], b[2], 0.0, 180.0, 0.0]
        return "", [float(self.dx.get()), float(self.dy.get()), float(self.dz.get()), 0.0, 180.0, 0.0]

    def _send_task(self, action: str) -> None:
        if action != "RETURN_LOOKOUT" and self.bridge.estimate_busy:
            self.bridge.log("WARN", f"{action}: 파지점 추정 계산 중입니다. 완료된 뒤 다시 실행하세요.")
            return
        with self.bridge.lock:
            t1 = self.bridge.primary_target
            t2 = self.bridge.secondary_target

        if action != "RETURN_LOOKOUT" and (t1 is None or not t1.grasp_ok):
            self.bridge.log("WARN", f"{action}: 먼저 카메라 영상에서 물체를 클릭하거나 수동 타깃을 적용하세요.")
            return

        dest_zone = ""
        dest_pose = None
        support = None
        if action in ("PLACE_AT", "PUSH_SLIDE"):
            dest_zone, dest_pose = self._build_destination(t2)
            if not dest_zone and dest_pose is None:
                self.bridge.log("WARN", f"{action}: 목적지가 비어 있습니다(우클릭 3D 지점 또는 구역/좌표 선택).")
                return
        elif action == "PLACE_ON_OBJECT":
            if t2 is None or not t2.grasp_ok:
                self.bridge.log("WARN", "PLACE_ON_OBJECT: 받침대 물체를 우클릭해 2차 목표로 먼저 지정하세요.")
                return
            support = t2

        if self._dirty_params:
            self.bridge.log(
                "WARN",
                f"미적용 파라미터 {len(self._dirty_params)}건({sorted(self._dirty_params)})이 있어 서버 현재값으로 실행합니다. 반영하려면 [변경분 적용]을 누르세요.",
            )
        self.bridge.send_task_goal(
            task_id=self.bridge.next_id(action.lower()),
            action=action,
            target=None if action == "RETURN_LOOKOUT" else t1,
            secondary=support,
            destination_zone=dest_zone,
            destination_pose_mm=dest_pose,
            release_mode=self.release_mode.get(),
            constraints=None,
            enable_closed_loop_refine=bool(self.var_closed_loop.get()),
        )
        self.bridge.log("INFO", f"ExecuteTask Action 전송: {action} (2-step={self.var_closed_loop.get()}, 서버 Dynamic Parameters 사용)")

    def refresh(self) -> None:
        """카메라 우클릭으로 새 2차/목표 지점이 지정되면 목적지 모드를 자동으로 '우클릭 3D 지점'으로 전환."""
        with self.bridge.lock:
            sec = self.bridge.secondary_target
        sec_id = id(sec) if (sec is not None and sec.grasp_ok and sec.base_mm) else None
        if sec_id is not None and sec_id != self._last_secondary_obj_id:
            self._last_secondary_obj_id = sec_id
            if self.dest_mode.get() != "secondary":
                self.dest_mode.set("secondary")
                self.bridge.log("INFO", "우클릭 3D 지점 수신 -> 목적지 모드를 '우클릭 3D 지점'으로 자동 전환했습니다.")
