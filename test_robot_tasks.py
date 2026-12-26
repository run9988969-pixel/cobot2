#!/usr/bin/env python3
"""Wave 1 로봇팔 태스크 실행기(`robot_tasks.py`) + `BagRecorder` 통합 테스트 GUI / Mock / CLI.

사용 예:
  # 1) 실기 없이 합동 Mock (M0609 + RG2 Fork) GUI로 직접 태스크/외력/확인/Fail-Hold/MCAP 체험
  python3 test_robot_tasks.py --mock

  # 2) 실기 또는 virtual 브링업 연결 GUI (버튼 클릭 전까지 움직이지 않음)
  python3 test_robot_tasks.py

  # 3) 헤드리스 합동 Mock + MCAP 녹화/CSV/재생 왕복 자동 E2E 검증
  python3 test_robot_tasks.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

from cobot2_control.bag_recorder import (
    BagRecorder,
    BagReplayer,
    PROFILE_DEBUG,
    PROFILE_TRAIN,
    export_mcap_to_csv,
    make_episode_dir,
)
from cobot2_control.m0609_arm import M0609Arm
from cobot2_control.robot_tasks import (
    DestinationSpec,
    ExecutionEvent,
    ExecutionJitter,
    GraspTarget,
    RG2ActionAdapter,
    TaskCommand,
    TaskExecutor,
    TaskPhase,
    TaskStatus,
    create_rg2_adapter,
    load_zone_config,
)
from cobot2_control.virtual_scene_pub import VirtualScenePublisher


def _configure_local_dds() -> None:
    """`--mock`/`--self-test`는 로컬 전용이므로 유선 NIC 미연결 시에도 동작하도록 로컬 DDS 적용."""
    local_xml = Path(__file__).resolve().parent / "config" / "cyclonedds" / "cyclonedds.xml"
    if local_xml.is_file():
        os.environ["CYCLONEDDS_URI"] = f"file://{local_xml}"
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"


def _make_combined_mock_nodes(namespace: str = "/dsr01", action_name: str = "/onrobot/gripper_cmd"):
    from test_m0609_arm import _make_mock_dsr_node
    from test_rg2_fork import _make_mock_node

    dsr_mock = _make_mock_dsr_node(namespace=namespace)
    rg2_mock = _make_mock_node(action_name=action_name)
    # 기본 가상 물체 폭 55 mm 배치 (GUI에서 변경 가능)
    rg2_mock.gripper.set_virtual_object_mm(55.0)
    return dsr_mock, rg2_mock


def _preset_targets() -> Dict[str, Dict[str, Any]]:
    return {
        "cup (keep_level, 12N)": {
            "target": GraspTarget(
                name="cup", base_mm=[380.0, 50.0, 189.0], height_mm=90.0, width_mm=60.0, angle_deg=10.0
            ),
            "mock_obj_mm": 60.0,
            "utterance": "컵 좀 가져다 줘",
        },
        "snack (부드러운 파지, 8N)": {
            "target": GraspTarget(
                name="snack", base_mm=[420.0, -40.0, 159.0], height_mm=60.0, width_mm=50.0, angle_deg=0.0
            ),
            "mock_obj_mm": 50.0,
            "utterance": "과자 좀 정리해 줘",
        },
        "remote (정밀 하강, 10N)": {
            "target": GraspTarget(
                name="remote", base_mm=[360.0, 80.0, 129.0], height_mm=30.0, width_mm=45.0, angle_deg=-15.0
            ),
            "mock_obj_mm": 45.0,
            "utterance": "리모컨 올려 줘",
        },
        "빈손 테스트 (GRASP_MISSED)": {
            "target": GraspTarget(
                name="box", base_mm=[400.0, 0.0, 159.0], height_mm=60.0, width_mm=55.0, angle_deg=0.0
            ),
            "mock_obj_mm": None,
            "utterance": "없는 물체 잡기 테스트",
        },
    }


def run_combined_e2e_suite(bag_root: Optional[Path] = None) -> Dict[str, Any]:
    """헤드리스 ROS 2 합동 Mock(M0609 + RG2 Fork) + MCAP 녹화/CSV/재발행 E2E 검증."""
    _configure_local_dds()
    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from std_msgs.msg import String

    owns_init = not rclpy.ok()
    if owns_init:
        rclpy.init()

    action_name = "/onrobot/gripper_cmd"
    dsr_mock, rg2_mock = _make_combined_mock_nodes(action_name=action_name)
    client_node = rclpy.create_node("cobot2_task_e2e_client")
    replay_sub_node = rclpy.create_node("cobot2_task_e2e_replay_sub")
    cb = ReentrantCallbackGroup()

    ex = MultiThreadedExecutor(num_threads=6)
    for n in (dsr_mock, rg2_mock, client_node, replay_sub_node):
        ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    arm = M0609Arm(
        client_node,
        use_rt_topics=True,
        rt_stale_s=0.5,
        spin_fn=time.sleep,
        callback_group=cb,
    )
    gripper = RG2ActionAdapter(
        client_node,
        action_name=action_name,
        spin_fn=time.sleep,
        callback_group=cb,
    )

    tmp_ctx = tempfile.TemporaryDirectory() if bag_root is None else None
    root_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(bag_root)

    try:
        # RT 토픽 및 RG2 액션 서버 준비 대기
        t0 = time.monotonic()
        while not arm.get_diagnostics()["rt_fresh"]["actual_tcp_position"]:
            if time.monotonic() - t0 > 3.0:
                raise AssertionError("Mock M0609 RT 토픽 미수신")
            time.sleep(0.02)
        assert gripper.wait_for_server(timeout_sec=3.0), "Mock RG2 액션 서버 미응답"

        cfg = load_zone_config()
        executor = TaskExecutor(arm, gripper, zone_config=cfg)
        fast_c = {"travel_speed_mm_s": 180.0, "descend_speed_mm_s": 120.0}

        cup = GraspTarget(
            name="cup", base_mm=[380.0, 50.0, 189.0], height_mm=90.0, width_mm=60.0, angle_deg=0.0
        )
        tray = GraspTarget(
            name="tray", base_mm=[460.0, 140.0, 149.0], height_mm=50.0, width_mm=80.0, angle_deg=0.0
        )

        # 1) HANDOVER (외력 당김 + MCAP 녹화)
        bag_dir = make_episode_dir(root_dir, "e2e_handover")
        rg2_mock.gripper.set_virtual_object_mm(60.0)
        dsr_mock.set_external_force(0.0, 0.0, 0.0)

        def _on_ev_handover(ev: ExecutionEvent) -> None:
            if ev.event == "await_handover_release":
                threading.Timer(0.15, lambda: dsr_mock.set_external_force(6.0, 0.0, 0.0)).start()

        executor.event_callback = _on_ev_handover
        with BagRecorder(client_node, bag_dir, profile=PROFILE_DEBUG, callback_group=cb) as rec:
            res_ho = executor.run(
                TaskCommand(
                    task_id="e2e-handover",
                    action="HANDOVER",
                    target=cup,
                    constraints=fast_c,
                    raw_utterance="컵 가져다 줘",
                    environment="mock",
                ),
                recorder=rec,
                check_ready=True,
                bag_path=str(bag_dir),
            )
            time.sleep(0.1)
        dsr_mock.set_external_force(0.0, 0.0, 0.0)
        assert res_ho.status == TaskStatus.SUCCEEDED and not res_ho.holding_object, res_ho

        # 2) PLACE_ON_OBJECT (소프트 터치 조기 정상 종료)
        rg2_mock.gripper.set_virtual_object_mm(60.0)

        def _on_ev_place_on(ev: ExecutionEvent) -> None:
            if ev.event == "place_on_descend_soft_touch":
                threading.Timer(0.12, lambda: dsr_mock.set_external_force(0.0, 0.0, 9.5)).start()

        executor.event_callback = _on_ev_place_on
        res_on = executor.run(
            TaskCommand(
                task_id="e2e-place-on",
                action="PLACE_ON_OBJECT",
                target=cup,
                secondary_target=tray,
                constraints=fast_c,
                environment="mock",
            )
        )
        dsr_mock.set_external_force(0.0, 0.0, 0.0)
        assert res_on.status == TaskStatus.SUCCEEDED, res_on
        assert "ForceExceed(z=" in res_on.message, res_on.message

        # 3) TIDY (슬롯 0)
        executor.event_callback = None
        rg2_mock.gripper.set_virtual_object_mm(50.0)
        res_tidy = executor.run(
            TaskCommand(
                task_id="e2e-tidy",
                action="TIDY",
                target=cup,
                constraints=fast_c,
                environment="mock",
            )
        )
        assert res_tidy.status == TaskStatus.SUCCEEDED and "슬롯 #0" in res_tidy.message, res_tidy

        # 4) TRANSPORT 중 취소 -> Fail-Hold 확인 -> recover_place_down() 복구
        rg2_mock.gripper.set_virtual_object_mm(60.0)
        cancel_ev = threading.Event()

        def _on_ev_cancel(ev: ExecutionEvent) -> None:
            if ev.phase == TaskPhase.TRANSPORT:
                threading.Timer(0.08, cancel_ev.set).start()

        executor.event_callback = _on_ev_cancel
        res_cancel = executor.run(
            TaskCommand(
                task_id="e2e-cancel",
                action="HANDOVER",
                target=cup,
                constraints={"travel_speed_mm_s": 80.0, "descend_speed_mm_s": 120.0},
                environment="mock",
            ),
            cancel_event=cancel_ev,
        )
        assert res_cancel.status == TaskStatus.CANCELED and res_cancel.holding_object is True, res_cancel
        assert gripper.is_holding() is True, "Fail-Hold 상태에서 RG2 GRIP 비트가 유지되어야 함"

        executor.event_callback = None
        res_rec = executor.recover_place_down(zone="safe_drop")
        assert res_rec.status == TaskStatus.SUCCEEDED and not res_rec.holding_object, res_rec

        # 5) MCAP 검사 + CSV 변환 + 선택 토픽 리매핑 재발행 왕복 검증
        info = BagReplayer.inspect(bag_dir)
        assert len(info["episode_contexts"]) == 1
        assert info["episode_contexts"][0]["raw_utterance"] == "컵 가져다 줘"
        assert len(info["primitive_cmds"]) >= 8
        assert len(info["task_events"]) >= 6
        assert info["counts"].get("/rt_topic/actual_tcp_position", 0) >= 5
        assert info["counts"].get("/onrobot/status", 0) >= 5

        csv_path = root_dir / "e2e_handover.csv"
        csv_rows = export_mcap_to_csv(bag_dir, csv_path)
        assert csv_rows >= 8

        replayed_msgs: List[str] = []
        replay_sub_node.create_subscription(
            String, "/replay/cobot2_event", lambda m: replayed_msgs.append(m.data), 20
        )
        BagReplayer.replay(
            client_node,
            bag_dir,
            topics=["/cobot2/task_event"],
            remap={"/cobot2/task_event": "/replay/cobot2_event"},
            speed=50.0,
        )
        time.sleep(0.15)
        assert len(replayed_msgs) >= 1

        return {
            "handover_force_pull": res_ho.status.value,
            "place_on_soft_touch": res_on.status.value,
            "tidy_slot0": res_tidy.status.value,
            "cancel_fail_hold": res_cancel.status.value,
            "recover_place_down": res_rec.status.value,
            "mcap_total_messages": info["total_messages"],
            "mcap_csv_rows": csv_rows,
            "mcap_replay_received": len(replayed_msgs),
        }
    finally:
        ex.shutdown()
        for n in (dsr_mock, rg2_mock, client_node, replay_sub_node):
            n.destroy_node()
        if owns_init:
            rclpy.try_shutdown()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def run_gui(
    client_node,
    arm: M0609Arm,
    gripper,
    *,
    dsr_mock=None,
    rg2_mock=None,
    virtual_mode: bool = False,
    callback_group=None,
) -> None:
    import tkinter as tk
    from tkinter import ttk

    cfg = load_zone_config()
    presets = _preset_targets()
    root = tk.Tk()
    if dsr_mock is not None:
        mode_tag = "MOCK (M0609 + RG2)"
        env_name = "mock"
    elif virtual_mode:
        mode_tag = "VIRTUAL (DRCF + RViz)"
        env_name = "virtual"
    else:
        mode_tag = "REAL/BRINGUP"
        env_name = "real"
    root.title(f"cobot2 Wave 1 Task Tester [{mode_tag}]")
    root.geometry("820x740")

    events_q: "queue.Queue[str]" = queue.Queue()
    cancel_event = threading.Event()
    confirm_event = threading.Event()
    worker_lock = threading.Lock()
    worker_busy = [False]
    fallback_in_flight = [False]
    last_bag_dir: List[Optional[Path]] = [None]
    task_seq = [0]

    def log(msg: str) -> None:
        events_q.put(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def _on_exec_event(ev: ExecutionEvent) -> None:
        hold_str = "HOLD" if ev.holding_object else "FREE"
        log(f"[{ev.phase.value:9s} | {hold_str}] {ev.event} {ev.detail if ev.detail else ''}")

    executor = TaskExecutor(arm, gripper, zone_config=cfg, event_callback=_on_exec_event)
    scene_pub = VirtualScenePublisher(client_node, cfg, topic="/cobot2/virtual_scene")
    default_secondary = GraspTarget(
        name="tray", base_mm=[460.0, 140.0, 149.0], height_mm=50.0, width_mm=80.0
    )
    default_preset = presets[next(iter(presets.keys()))]
    scene_pub.set_target(default_preset["target"], secondary=default_secondary)

    # 1) 실시간 상태 패널
    top = ttk.LabelFrame(root, text=f"실시간 로봇/그리퍼 상태 — {mode_tag}", padding=10)
    top.pack(fill="x", padx=10, pady=(10, 6))

    arm_var = tk.StringVar(value="M0609: 대기 중...")
    grip_var = tk.StringVar(value="RG2: 대기 중...")
    state_var = tk.StringVar(value="TaskExecutor: IDLE | holding=False | tidy_slots=[0,1,2,3] 비어있음")
    ttk.Label(top, textvariable=arm_var, font=("TkFixedFont", 10, "bold")).pack(anchor="w")
    ttk.Label(top, textvariable=grip_var, font=("TkFixedFont", 10)).pack(anchor="w", pady=(2, 2))
    ttk.Label(top, textvariable=state_var, font=("TkFixedFont", 9), foreground="#1565c0").pack(anchor="w")

    # 2) 태스크 실행 설정 패널
    cfg_frame = ttk.LabelFrame(root, text="Wave 1 태스크 실행", padding=10)
    cfg_frame.pack(fill="x", padx=10, pady=6)

    action_var = tk.StringVar(value="HANDOVER")
    preset_var = tk.StringVar(value=next(iter(presets.keys())))
    release_var = tk.StringVar(value="hybrid")
    record_var = tk.BooleanVar(value=True)
    profile_var = tk.StringVar(value=PROFILE_DEBUG)
    dart_var = tk.BooleanVar(value=False)
    viz_var = tk.BooleanVar(value=True)

    r1 = ttk.Frame(cfg_frame)
    r1.pack(fill="x", pady=2)
    ttk.Label(r1, text="태스크:").pack(side="left")
    ttk.Combobox(
        r1,
        textvariable=action_var,
        values=("HANDOVER", "PLACE_AT", "PLACE_ON_OBJECT", "TIDY", "RETURN_LOOKOUT", "PRESS (Wave2 예약)"),
        state="readonly",
        width=20,
    ).pack(side="left", padx=(4, 12))
    ttk.Label(r1, text="타깃 프리셋:").pack(side="left")
    ttk.Combobox(
        r1, textvariable=preset_var, values=tuple(presets.keys()), state="readonly", width=26
    ).pack(side="left", padx=(4, 12))
    ttk.Label(r1, text="해제 모드:").pack(side="left")
    ttk.Combobox(
        r1, textvariable=release_var, values=("hybrid", "force_pull", "confirm", "immediate"), state="readonly", width=11
    ).pack(side="left", padx=4)

    r2 = ttk.Frame(cfg_frame)
    r2.pack(fill="x", pady=(6, 2))
    ttk.Checkbutton(r2, text="MCAP 녹화", variable=record_var).pack(side="left")
    ttk.Combobox(
        r2, textvariable=profile_var, values=(PROFILE_DEBUG, PROFILE_TRAIN), state="readonly", width=8
    ).pack(side="left", padx=(4, 12))
    ttk.Checkbutton(r2, text="DART 오프셋 경유(±15mm)", variable=dart_var).pack(side="left", padx=4)
    ttk.Checkbutton(r2, text="RViz 가상 씬 발행", variable=viz_var).pack(side="left", padx=(10, 4))
    ttk.Button(
        r2,
        text="물체 씬 리셋",
        command=lambda: (
            scene_pub.set_target(
                None if presets[preset_var.get()]["mock_obj_mm"] is None else presets[preset_var.get()]["target"],
                secondary=default_secondary if action_var.get().startswith("PLACE_ON") else None,
            ),
            log("RViz 가상 씬 물체 위치 리셋"),
        ),
    ).pack(side="left", padx=4)

    def _run_task() -> None:
        with worker_lock:
            if worker_busy[0]:
                log("이미 태스크가 실행 중입니다. STOP 후 다시 시도하세요.")
                return
            worker_busy[0] = True
            cancel_event.clear()
            confirm_event.clear()

        raw_act = action_var.get().split()[0]
        p_info = presets[preset_var.get()]
        rel_mode = release_var.get()
        do_rec = record_var.get()
        prof = profile_var.get()
        use_dart = dart_var.get()

        if rg2_mock is not None:
            rg2_mock.gripper.set_virtual_object_mm(p_info["mock_obj_mm"])

        task_seq[0] += 1
        task_id = f"gui-{task_seq[0]:03d}-{raw_act.lower()}"

        def _work():
            rec: Optional[BagRecorder] = None
            bag_dir: Optional[Path] = None
            try:
                if do_rec:
                    bag_dir = make_episode_dir(Path("results") / "bags", task_id)
                    rec = BagRecorder(
                        client_node, bag_dir, profile=prof, callback_group=callback_group
                    )
                    last_bag_dir[0] = bag_dir
                    log(f"MCAP 녹화 시작 ({prof}): {bag_dir}")

                secondary = default_secondary if raw_act == "PLACE_ON_OBJECT" else None
                scene_pub.set_target(
                    None if p_info["mock_obj_mm"] is None else p_info["target"],
                    secondary=secondary,
                )

                # Mock에서는 체감 테스트하기 편한 속도 사용
                c_ov = {"travel_speed_mm_s": 80.0, "descend_speed_mm_s": 35.0} if dsr_mock is not None else None
                cmd = TaskCommand(
                    task_id=task_id,
                    action=raw_act,
                    target=p_info["target"],
                    secondary_target=secondary,
                    destination=DestinationSpec(),
                    constraints=c_ov,
                    release_mode=rel_mode,
                    raw_utterance=p_info["utterance"],
                    execution_jitter=ExecutionJitter(enabled=use_dart, dart_offset_xy_mm=15.0),
                    environment=env_name,
                )
                log(f"=== RUN {task_id} ({raw_act}, release={rel_mode}) ===")
                res = executor.run(
                    cmd,
                    cancel_event=cancel_event,
                    confirm_event=confirm_event,
                    recorder=rec,
                    bag_path=str(bag_dir) if bag_dir else None,
                )
                log(
                    f"=== RESULT [{res.status.value}] phase={res.phase.value} "
                    f"holding={res.holding_object} err={res.error_code!r} "
                    f"({res.duration_s:.2f}s) :: {res.message} ==="
                )
                if res.recovery_hint:
                    log(f"복구 안내: {res.recovery_hint}")
            except Exception as exc:
                log(f"예기치 않은 오류: {exc}")
            finally:
                if rec is not None:
                    stats = rec.close()
                    log(f"MCAP 저장 완료: total={stats['total_messages']} msgs -> {stats['output_dir']}")
                with worker_lock:
                    worker_busy[0] = False

        threading.Thread(target=_work, daemon=True).start()

    def _run_recover(kind: str) -> None:
        with worker_lock:
            if worker_busy[0]:
                log("실행 중인 태스크를 먼저 STOP 하세요.")
                return
            worker_busy[0] = True
            cancel_event.clear()

        def _work():
            try:
                if kind == "release":
                    res = executor.recover_release(cancel_event=cancel_event)
                else:
                    res = executor.recover_place_down(zone="safe_drop", cancel_event=cancel_event)
                log(f"RECOVER [{res.status.value}] holding={res.holding_object} :: {res.message}")
            finally:
                with worker_lock:
                    worker_busy[0] = False

        threading.Thread(target=_work, daemon=True).start()

    def _inspect_last_bag() -> None:
        bd = last_bag_dir[0]
        if bd is None or not bd.exists():
            log("검사할 최근 MCAP 녹화본이 없습니다.")
            return
        try:
            info = BagReplayer.inspect(bd)
            csv_out = bd.parent / f"{bd.name}.csv"
            rows = export_mcap_to_csv(bd, csv_out)
            log(
                f"MCAP 검사: {bd.name} | total={info['total_messages']} msgs | "
                f"dur={info['duration_s']:.2f}s | cmds={len(info['primitive_cmds'])} | "
                f"events={len(info['task_events'])} | CSV={csv_out} ({rows} rows)"
            )
        except Exception as exc:
            log(f"MCAP 검사 오류: {exc}")

    r3 = ttk.Frame(cfg_frame)
    r3.pack(fill="x", pady=(8, 0))
    ttk.Button(r3, text="태스크 실행", command=_run_task).pack(side="left", padx=3)
    ttk.Button(r3, text="사용자 확인 (Confirm)", command=lambda: (confirm_event.set(), log("CONFIRM 시그널 발송"))).pack(
        side="left", padx=3
    )
    ttk.Button(r3, text="복구: 안전 배치", command=lambda: _run_recover("place")).pack(side="left", padx=3)
    ttk.Button(r3, text="복구: 현재 해제", command=lambda: _run_recover("release")).pack(side="left", padx=3)
    ttk.Button(r3, text="정리 슬롯 리셋", command=lambda: (executor.tidy_slots.reset(), log("TIDY 슬롯 초기화"))).pack(
        side="left", padx=3
    )
    ttk.Button(r3, text="최근 MCAP→CSV", command=_inspect_last_bag).pack(side="left", padx=3)
    tk.Button(
        r3,
        text="STOP / Fail-Hold",
        bg="#c62828",
        fg="white",
        activebackground="#b71c1c",
        activeforeground="white",
        padx=10,
        command=lambda: (cancel_event.set(), log("STOP / 취소(Fail-Hold) 요청!")),
    ).pack(side="right", padx=3)

    # 3) Mock 전용 외력 주입 패널
    if dsr_mock is not None:
        mf = ttk.LabelFrame(root, text="Mock 실시간 외력 주입 (실행 도중 클릭하여 체험)", padding=10)
        mf.pack(fill="x", padx=10, pady=6)

        def _set_f(fx: float, fy: float, fz: float, label: str) -> None:
            dsr_mock.set_external_force(fx, fy, fz)
            log(f"MOCK 외력 설정 [{label}]: F=({fx:.1f}, {fy:.1f}, {fz:.1f}) N")

        ttk.Button(mf, text="핸드오버 당김 (+6 N)", command=lambda: _set_f(6.0, 0.0, 0.0, "당김")).pack(
            side="left", padx=3
        )
        ttk.Button(mf, text="소프트 터치 (Fz +9 N)", command=lambda: _set_f(0.0, 0.0, 9.0, "터치")).pack(
            side="left", padx=3
        )
        ttk.Button(mf, text="비상 충돌 (Fz +25 N)", command=lambda: _set_f(0.0, 0.0, 25.0, "충돌")).pack(
            side="left", padx=3
        )
        ttk.Button(mf, text="외력 리셋 (0 N)", command=lambda: _set_f(0.0, 0.0, 0.0, "리셋")).pack(
            side="left", padx=3
        )

    # 4) 로그 창
    lf = ttk.LabelFrame(root, text="단계 전이 / 실행 로그", padding=8)
    lf.pack(fill="both", expand=True, padx=10, pady=(6, 10))
    log_text = tk.Text(lf, height=16, state="disabled", font=("TkFixedFont", 9))
    scroll = ttk.Scrollbar(lf, command=log_text.yview)
    log_text.configure(yscrollcommand=scroll.set)
    log_text.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")

    def _poll():
        diag = arm.get_diagnostics()
        # virtual 모드(RT 미지원)에서도 대기 중 포즈/외력이 갱신되도록 1회씩만 안전 조회
        if (
            not worker_busy[0]
            and not fallback_in_flight[0]
            and not diag["rt_fresh"].get("actual_tcp_position", False)
        ):
            fallback_in_flight[0] = True

            def _refresh_idle():
                try:
                    arm.get_pose(timeout=0.4)
                    arm.get_tool_force(timeout=0.4)
                except Exception:
                    pass
                finally:
                    fallback_in_flight[0] = False

            threading.Thread(target=_refresh_idle, daemon=True).start()

        p = diag.get("pose")
        f = diag.get("force")
        if p is not None:
            f_txt = "--" if f is None else f"({f[0]:5.1f},{f[1]:5.1f},{f[2]:5.1f})N"
            arm_var.set(
                f"M0609 [{diag['source']:16s}] XYZ=({p[0]:6.1f},{p[1]:6.1f},{p[2]:6.1f}) "
                f"R=({p[3]:5.1f},{p[4]:5.1f},{p[5]:5.1f}) F={f_txt}"
            )
        gw = gripper.get_width_mm()
        grip_var.set(
            f"RG2: width={'--' if gw is None else f'{gw:5.1f} mm'} | grip_detected={gripper.is_holding()}"
        )
        avail = executor.tidy_slots.available_indices()
        state_var.set(
            f"TaskExecutor: {'RUNNING' if worker_busy[0] else 'IDLE'} | "
            f"holding={executor.holding_object} | tidy 빈 슬롯={avail}"
        )
        if viz_var.get():
            scene_pub.publish(
                tcp_pose_mm=p,
                holding=executor.holding_object,
                tidy_slots_snapshot=executor.tidy_slots.snapshot(),
            )

        while True:
            try:
                line = events_q.get_nowait()
            except queue.Empty:
                break
            log_text.configure(state="normal")
            log_text.insert("end", line + "\n")
            log_text.see("end")
            log_text.configure(state="disabled")
        root.after(100, _poll)

    def _on_close():
        cancel_event.set()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    log("준비 완료. 버튼 클릭 전까지 로봇/그리퍼는 움직이지 않습니다.")
    root.after(100, _poll)
    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 1 TaskExecutor + BagRecorder 통합 테스터")
    parser.add_argument("--mock", action="store_true", help="내장 합동 Mock(M0609 + RG2 Fork)으로 GUI 실행")
    parser.add_argument("--self-test", action="store_true", help="헤드리스 합동 Mock + MCAP E2E 검증")
    parser.add_argument("--namespace", default="/dsr01", help="M0609 네임스페이스 (기본: /dsr01)")
    parser.add_argument("--action-name", default="/onrobot/gripper_cmd", help="RG2 액션 이름")
    parser.add_argument(
        "--virtual-assume-grasp",
        action="store_true",
        help="mode:=virtual(gripper_virtual_node) RViz 리허설 전용 — 닫기 완료 시 파지 성공 가정",
    )
    args = parser.parse_args()

    if args.self_test:
        summary = run_combined_e2e_suite()
        print("ALL COMBINED E2E + MCAP TESTS PASSED!")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.mock:
        _configure_local_dds()

    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor

    try:
        rclpy.init()
        dsr_mock = rg2_mock = None
        if args.mock:
            dsr_mock, rg2_mock = _make_combined_mock_nodes(
                namespace=args.namespace, action_name=args.action_name
            )
        client_node = rclpy.create_node("cobot2_task_gui_client")
        cb = ReentrantCallbackGroup()
        arm = M0609Arm(
            client_node,
            namespace=args.namespace,
            use_rt_topics=True,
            spin_fn=time.sleep,
            callback_group=cb,
        )
        ex = MultiThreadedExecutor(num_threads=6)
        if dsr_mock is not None:
            ex.add_node(dsr_mock)
        if rg2_mock is not None:
            ex.add_node(rg2_mock)
        ex.add_node(client_node)
        th = threading.Thread(target=ex.spin, daemon=True)
        th.start()

        gripper = create_rg2_adapter(
            client_node,
            action_name=args.action_name,
            spin_fn=time.sleep,
            callback_group=cb,
            probe_timeout_s=1.5 if args.mock else 1.0,
            virtual_assume_grasp=bool(args.virtual_assume_grasp),
        )
    except Exception as exc:
        print(
            f"[오류] ROS 2 초기화 실패: {exc}\n"
            "  힌트: 유선 NIC 미연결 시 임시 실행:\n"
            "        CYCLONEDDS_URI=\"file://$PWD/config/cyclonedds/cyclonedds.xml\" python3 test_robot_tasks.py",
            file=sys.stderr,
        )
        rclpy.try_shutdown()
        sys.exit(1)

    try:
        run_gui(
            client_node,
            arm,
            gripper,
            dsr_mock=dsr_mock,
            rg2_mock=rg2_mock,
            virtual_mode=bool(args.virtual_assume_grasp),
            callback_group=cb,
        )
    finally:
        ex.shutdown()
        if dsr_mock is not None:
            dsr_mock.destroy_node()
        if rg2_mock is not None:
            rg2_mock.destroy_node()
        client_node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
