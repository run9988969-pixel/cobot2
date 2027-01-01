# 6-DoF 전이 · 아키텍처 결정 및 이슈 추적 문서

6-DoF 파지·동작 전이 및 시뮬레이션·제어 고도화 과정의 **아키텍처·모듈 수준 결정(`A-XX`)**과 **세부 이슈(`I-XX`)**를 **`배경/문제 정의 → 발견 근거 → 원인·대안 비교 → 채택 구조/변경 → 검증 → 잔여 한계·만료 조건`** 형식으로 누적 관리합니다.

*(구조적 기술 부채 전체 목록은 [known_issues_and_backlog.md](known_issues_and_backlog.md), 통합 아키텍처 계획은 [closed_loop_orchestrator_plan.md](closed_loop_orchestrator_plan.md) 참조)*

---

## 1. 아키텍처 · 모듈 수준 결정 및 전환 기록 (`A-01` ~ `A-06`)

| ID | 상태 | 결정 / 전환 주제 | 핵심 변화 및 경계 |
| :--- | :--- | :--- | :--- |
| **A-01** | 구현 중 | **4-DoF → 6-DoF 파이프라인 단계적 전이** | 인식(`grasp_6dof_selector.py`) → `PRESS` → `PICK` → **`PLACE_*`** 6-DoF 자세 보존(`T_obj_tcp`)·인출 대칭화 완료 |
| **A-02** | 채택 | **휴리스틱 우회 기각 → 물리·기하 기반 정석 전이** | `click_surface_bias` 기각. 클릭은 CC 시드로만 유지하고 `MoveJ` 정렬 + `-approach_axis` pull-out + 향후 NBV/누적 장애물 맵으로 해결 |
| **A-03** | 설계 확정 (미구현) | **MoveIt 2 점진 통합 및 단일 제어권 경계** | 1차: 읽기 전용 `compute_ik` + `check_state_validity`(제어권 영향 없음) / 2차: `cobot2_control` 하위 어댑터(`plan_only` 또는 상호 배타 전환) |
| **A-04** | 1차 완료 | **임시 가드 · 하드웨어 보정의 설정 외부화 계층** | `zones*.yaml` `robot_guards:` 단일 원본 + 만료/재측정 조건 명시 + 공통 헬퍼(`verify_ik_tcp_consistency`) 통합 |
| **A-05** | 부분 완료 | **HMI 표시 상태와 요청 입력 상태 분리** | `ent_zg` echo-back 차단(`97b096e`) 및 `sampling_mode` 별칭 초기화 완료. `ent_label` 표시/입력 분리 잔여 |
| **A-06** | 1차 완료 (NBV 잔여) | **배치(`PLACE_*`) 6-DoF 계약 및 다중 시점(NBV) 확장** | `compute_place_plan()` · `compute_place_on_object_pose()` 자세 보존 + `-approach_axis` pull-out 완료. `needs_nbv` → 다중 시점 장애물 누적 및 `ik_checker_fn` 연결 잔여 |

### A-03 목표 경계 구조 (`cobot2_control` 단일 제어권 + MoveIt 2 점진 결합)

```mermaid
flowchart TD
    UI["cobot2_hmi / task_orchestrator"] -->|"ExecuteTask / ManualMove / emergency_stop"| CTRL["cobot2_control (단일 제어권)"]
    CTRL -->|"1차(읽기 전용): compute_ik / check_state_validity"| MG_RO["MoveIt 2 move_group (SRDF + URDF 자가충돌)"]
    CTRL -->|"2차(자유 공간 계획): plan_only 또는 상호 배타 전환"| MG_PLAN["MoveIt 2 PlanningScene / OMPL"]
    CTRL -->|"접촉 구간: DESCEND / PULL-OUT / PRESS + F/T 가드"| DSR["dsr_controller2 / dsr_moveit_controller"]
```

- **A-01 (4-DoF → 6-DoF 전이 현황)**: 파지 추정은 `local_antipodal_6dof`가 구현되었으나 기본값은 아직 `local_antipodal`(4-DoF). 실행 계층은 `PRESS`와 `PICK` 비수직 진입/인출까지 6-DoF 전환됨(`is_topdown` 이중 분기는 전체 6-DoF 안정화 후 단일 계획기로 통일 예정). `PLACE_*`는 `pitch=180°` 수직 고정 상태.
- **A-02 (정석 vs 우회로 경계)**: 클릭 위치 법선을 접근 방향으로 강제하는 방식(`click_surface_bias`)은 사람 입력에 의존하는 shortcut으로 기각. 단일 시점 가림(I-06)은 NBV 및 누적 장애물 표현으로 해소.
- **A-03 (MoveIt 2 + `dsr_moveit2` 실확인 사항)**: `dsr_moveit_config_m0609`의 `moveit_controllers.yaml`은 `dsr_moveit_controller`(`action_ns: follow_joint_trajectory`)를 사용. 상위 노드가 `move_group`에 직접 이동 명령을 보내면 이중 제어권 충돌이 발생하므로, **1차는 읽기 전용 검사기로만 연결**하고 **2차 실행 연동은 반드시 `cobot2_control` 내부 어댑터로 격리**함. 실기 `dsr_moveit_controller`와 `dsr_controller2` 동시 로드/전환 제약은 2차 도입 시 실측 검증 필요.
- **A-04 (보정값의 만료 조건 원칙)**: 현재 하드웨어·드라이버 구성(M0609 + RG2 + D435i + 현재 DRCF 버전)이 유지되는 동안 상수로 쓰되, 코드 밖 YAML(`robot_guards:`)로 분리하고 재검증/제거 트리거(DRCF 업데이트, 그리퍼·패드 교체, MoveIt 자가충돌 도입 등)를 명시함.

---

## 2. 세부 이슈 추적 현황 (`I-01` ~ `I-07`)

| ID | 상태 | 제목 | 관련 커밋 / 산출물 |
| :--- | :--- | :--- | :--- |
| **I-01** | 해결 | 비수직 `PRESS` 손목 ZYZ `+90°` 누적 · `J3` 한계/자가충돌(`DRCF 1207`/`9012`) · 부팅 TCP 레이스 | `f745d28`, `runs/phase2_gz_live_verify/press_trace.json` |
| **I-02** | 해결 | HMI `ent_zg` 표시·입력 결합으로 인한 직전 `Zg` 값 echo-back 덮어쓰기 | `97b096e`, `runs/debug_cyl/{reproduced_stale_zg_205,actual_6dof_no_stale_zg}.png` |
| **I-03** | 해결 | `grasp_6dof_sampling_mode` 고정값이 `_world`/`_hybrid` 알고리즘 별칭을 덮어씀 | `97b096e`, `runs/phase2_6dof_pick_verify/summary.json` |
| **I-04** | 해결 | 비수직 6-DoF `PICK`의 `+Z` 수직 상승 충돌(`287.5 N`) → `MoveJ` 사전 정렬 + `-approach_axis` pull-out | `97b096e`, `runs/phase2_6dof_pick_verify/{before_plan,after_plan,summary}.json` |
| **I-05** | 부분 해결 | `fruits` 씬 `apple`/`pineapple` 스폰 겹침(`4.8 mm`) 및 구형 접촉 미세 진동 | `97b096e` (`cobot2_scene_fruits.sdf`) |
| **I-06** | 미해결 | 단일 시점 RGB-D 천장 가림으로 인한 `rg2_base_link` 충돌 사각지대 | `runs/debug_cyl/v2_{13s_world,71s_exec}.png` |
| **I-07** | 진행 중 (외부화 완료) | 임시 IK/자가충돌 가드 코드 하드코딩 및 `verify_ik_tcp_consistency` 중복 제거 | `64b08bd` (`zones*.yaml`, `m0609_arm.py`, `skills.py`, `executor.py`) |
| **I-08** | 미해결 (신규 실증) | `overhang_shelf` 측면 6-DoF 정적 파지/사전접근은 무충돌이나 **`MoveJ` 스윕 경로 충돌(`416.8 N`)** | `runs/phase2_overhang_pullout_verify/{02_cylinder_6dof_overlay.png,summary.json}` |
| **I-09** | 해결 | `PLACE` 6-DoF 자세 계약(`T_obj_tcp` 보존·`pull_out`) + `PICK`/`keep_level` `0.94` vs `0.85` 임계값 불일치 해소 | `runs/phase2_6dof_place_verify/{before_place,after_place,fruits_summary}.json` |

---

## I-01 — 비수직 `PRESS` 손목 ZYZ 누적 · `J3` 한계/자가충돌 · 부팅 TCP 레이스
- **문제 정의**: 벽면 수평 버튼 `PRESS` 시 클릭마다 손목 `J6`가 `+90°`씩 누적 회전하고, 벽면 인접 자세에서 `DRCF 1207`(`J3=150.2° > 150°`) 및 `DRCF 9012`(Body 2–4 자가충돌, `J3=144.2°`)가 발생. 또한 기동 직후 `/sim/register_tcp` 완료 전 외부 명령이 진입하면 `ACTIVE TCP=""` 상태로 벽면 충돌(`-834.8 N`).
- **발견 근거**: Gazebo `wall_press` 라이브 실행 로그(`press_trace.json`, `python3_158413_1798679545105.log`).
- **원인 · 기각 대안**:
  - `R_cur`에서 Rodrigues 최소 회전으로 만든 `R_min`은 이미 Doosan `link_6` TCP 프레임인데 `R_LINK6_TO_RG2.T` 보정이 포함된 `grasp_quat_to_doosan_zyz()`를 다시 호출함.
  - `task_executor_node`에서 `_auto_boot_lookout` 스레드가 `sleep(delay_s)` 이후에야 `_busy=True`를 잡아 초기 경쟁 창이 열림.
  - *기각*: `MoveL` 회전 진입 유지(손목 급변·특이점·벽면 충돌 위험).
- **변경 내용 (`f745d28`)**:
  - `skills.py`: `Rotation.from_matrix(R_min).as_euler("ZYZ", degrees=True)` 직접 변환, `clearance` 폴백 탐색, `8 mm` 잔류 외력 릴리스 후 `SAFETY_FORCE` 복원.
  - `m0609_arm.py`: `solve_ik_deg()` 손목 가중치 및 `J3` 필터 추가(I-07에서 YAML로 외부화).
  - `task_executor_node.py`: `__init__`에서 `_busy=True` 선점 및 `try/finally` 전체 감싸기.
  - `cobot2_scene_wall_press.sdf`: `front_task_wall` `X: 0.61 -> 0.77 m` 이격.
- **검증**: Gazebo `wall_press` 수평 버튼 `PRESS` `SUCCEEDED`, 3회 연속 `J6` 드리프트 `0.000°`.
- **잔여 한계 · 만료 조건**: `slanted_button_panel`은 `<static>true</static>` 강체라 `10 mm/s` 접촉 시 순간 `171.1 N` 스파이크 발생(스프링 `prismatic` 전환 후보). `J3` 필터는 MoveIt/FCL 자가충돌 검사 도입 시 제거 예정(I-07).

---

## I-02 — HMI `ent_zg` 표시·입력 결합 echo-back
- **문제 정의**: `surface_press`로 경사 버튼(`Z=205.6 mm`)을 클릭한 뒤 `local_antipodal_6dof` 모드로 전환해 선반 아래 원기둥(`Z=99~199 mm`)을 클릭하면, 파지점이 원기둥 위 허공(`Zg=206 mm`)에 생성됨.
- **발견 근거**: HMI 로그(`python3_157727_1798679537966.log`) 및 라이브 스냅샷 재현 (`runs/debug_cyl/reproduced_stale_zg_205.png` vs `actual_6dof_no_stale_zg.png`).
- **원인**: `camera_panel.py`의 `_sync_fields_from_target()`가 이전 서버 응답(`205.6 mm`)을 편집 칸 `ent_zg`에 채우고, `_on_left_release()`가 `lock_manual_w_z` 체크박스 해제 상태에서도 `ent_zg`를 `override_grasp_z_m`로 무조건 재전송함.
- **변경 내용 (`97b096e`)**: `ov_zg` 파싱·전송을 `if self.lock_manual_w_z.get():` 내부로 이동하고, `Zg` 막대 문구를 `수동 고정` / `서버 값 표시` / `자동`으로 구분.
- **검증**: `tests/test_phase1_infra.py::test_camera_panel_zg_override_guarded_by_lock` 통과 (`7/7`).
- **잔여 한계**: `ent_label`에도 동일한 서버 응답→다음 클릭 요청 재전송 패턴이 남아 있음(별도 정리 후보).

---

## I-03 — `grasp_6dof_sampling_mode` 고정값에 의한 알고리즘 별칭 덮어쓰기
- **문제 정의**: HMI에서 `local_antipodal_6dof_world` / `local_antipodal_6dof_hybrid`를 선택·적용해도 파지 접근 각도가 바뀌지 않음.
- **발견 근거**: 로그 `python3_162707_1798681832597.log`에 세 모드 모두 `grasp_6dof_sampling_mode='camera_cone'`으로 기록됨.
- **원인**: `grasp_estimator_node.py`는 `grasp_6dof_sampling_mode`가 비어 있지 않으면(`""`가 아니면) 알고리즘 접미사(`_world`/`_hybrid`)보다 우선 적용하는데, HMI가 이전 값(`camera_cone`)을 유지한 채 `적용`함.
- **변경 내용 (`97b096e`)**: `task_config_panel.py`에서 알고리즘 콤보박스 변경 시 `var_sampling_mode`를 `""`로 초기화하고 라벨을 `샘플링(빈값=자동):`으로 명시. `grasp_estimator_node.py`는 별칭 덮어쓰기 발생 시 경고 로그 출력.
- **검증**: Gazebo `fruits` 씬 실측(`runs/phase2_6dof_pick_verify/summary.json`)에서 `camera_cone`(`tilt=32.2°`), `world_alias`(`tilt=20.0°`), `hybrid_alias`(`tilt=26.1°`) 3종 분기 확인.

---

## I-04 — 비수직 6-DoF `PICK`의 `+Z` 상승 충돌 → `MoveJ` 사전 정렬 + `-approach_axis` pull-out
- **문제 정의**: 선반 아래 서 있는 원기둥을 비수직 6-DoF로 파지(`close_gripper`)한 직후 `LIFT/lift_object`에서 `287.5 N > 20.0 N` `FORCE_EXCEEDED` 발생.
- **발견 근거**: `python3_162661_1798681822892.log`, `runs/phase2_6dof_pick_verify/before_plan.json` (`has_pull_out=false`, `lift_delta=[0.0, 0.0, +142.2] mm`).
- **원인 · 기각 대안**:
  - `compute_pick_plan()`이 `pre_xyz`만 `-approach_axis`로 계산하고, 진입(`pick_up → pick_over`) 및 인출(`lift`)은 월드 `+Z` 기준을 그대로 사용함.
  - *기각*: 클릭 픽셀 표면 법선 편향(`click_surface_bias`) — 사용자 클릭에 의존하는 휴리스틱 우회로이므로 기각하고, 정석 6-DoF 실행 대칭화로 해결.
- **변경 내용 (`97b096e`)**:
  - `planners.py`: `_clamp_ray_to_bounds()`로 경계에서도 접근축 방향을 보존하고, `is_topdown=False`(`abs(approach_axis.z) < 0.94`)일 때 `pull_out`을 `-approach_axis` 직선 인출로 계산 후 해당 XY에서 수직 `lift`.
  - `executor.py`: 비수직 `PICK` 진입 시 `solve_ik_deg(sol_space=0..7)` + FK TCP 일관성 검증 통과 시 `MoveJ`(`pick_pre_align`) 사전 정렬, 파지 후 `pick_pull_out` → `pick_lift` 순차 실행.
- **검증**:
  - 단위/통합: `after_plan.json`(`dot(pull_out, -approach_axis)=1.000000`), `test_6dof_pick_pull_out_and_movej_pre_align` 통과 (`28/28`).
  - Gazebo 실물리(`fruits` 씬, `headless:=true`): `pick_pre_align_movej` → `descend_to_grasp` → `close_gripper` → `pull_out_object` → `lift_object` → `place_at_release` → **`SUCCEEDED`** (`runs/phase2_6dof_pick_verify/summary.json`).
- **잔여 한계**: `PLACE_AT`/`PLACE_ON_OBJECT` 배치 자세는 여전히 `pitch=180°` 수직 기준. `is_topdown` 분기(`0.94`)는 단일 6-DoF 계획기로 통일 시 제거 예정.

---

## I-05 — `fruits` 씬 `apple`/`pineapple` 스폰 겹침 및 구형 접촉 미세 진동
- **문제 정의**: `cobot2_scene_fruits.sdf` 기동 직후 `storage_box` 위 `apple`이 튕기며 미세 진동함.
- **발견 근거**: `cobot2_scene_fruits.sdf`에서 `apple (0.49, 0.32, r=0.036)`과 `pineapple (0.43, 0.34, r=0.032)` 중심 거리가 `63.2 mm < 68.0 mm`(`4.8 mm` 겹침). 테스트 중 `gui:=false` 오타로 `gz sim server` 3개 + `gui` 4개가 중복 기동되어 CPU 포화가 겹침.
- **변경 내용 (`97b096e`)**: `apple (0.55, 0.32)`, `pineapple (0.41, 0.34)`, `banana (0.37, 0.22)`로 이격하고 `gz sdf -k` `Valid.` 확인.
- **잔여 한계**: 순수 `<sphere>` 1점 접촉 + `mu=1.40`(감쇠 없음) 구조이므로 단일 GUI 창에서 미세 진동 잔존 여부를 재확인한 뒤 필요 시 접촉 감쇠/보조 평면 패드를 반영.

---

## I-06 — 단일 시점 RGB-D 천장 가림으로 인한 `rg2_base_link` 충돌 사각지대 *(미해결)*
- **문제 정의**: 선반(`overhang_shelf`) 아래에 쓰러진 원기둥 파지 시 `고도=90°`(수직) 후보가 충돌 필터를 통과하고 실제 `APPROACH` 중 선반에 충돌(`23.3 N`).
- **발견 근거**: 오프라인 지오메트리 재현에서 천장 아랫면(`Z=0.235`)·윗면(`Z=0.255`) 점이 보이면 `rg2_base_link`가 `198`점 충돌로 정상 탈락하나, 앞 모서리 두 점(`[0.4644, -0.130, 0.235/0.255]`)만 보이면 `hit=False`로 통과함 (`runs/debug_cyl/v2_{13s_world,71s_exec}.png`).
- **정석 대응 방향**: 클릭 편향 우회 대신 **NBV(자동 다중 시점 관측)** + **누적 장애물 포인트/복셀 맵**(또는 `PlanningScene`/OctoMap) 및 `grasp_6dof_selector.py`의 `ik_checker_fn` 연결로 해소.

---

## I-07 — 임시 IK/자가충돌 가드 외부화 및 중복 검증 헬퍼 통합 *(1차 완료)*
- **문제 정의**: `m0609_arm.py`(`138.0°`, `358.0°`, 가중치), `skills.py`(`65.0, 50.0`, `err_mm > 35.0`), `executor.py`(`err_mm > 35.0`, `min_grip_width_mm=4.0`)에 경험적 값과 동일 방어 로직이 하드코딩/중복되어 있음.
- **원인**: `wall_press` 테스트 중 `DRCF 1207`/`9012` 및 `/motion/ikin` 플랜지-TCP 불일치를 막기 위해 빠르게 추가된 가드들이 코드에 직접 남음.
- **변경 내용**:
  - `task_types.py`: `RobotGuardConfig` 데이터클래스 및 `ZoneConfig.robot_guards` 파싱 추가.
  - `zones.yaml`, `zones_real.yaml`: `robot_guards:` 섹션에 값과 **만료/재측정 조건** 명시.
  - `m0609_arm.py`: `verify_ik_tcp_consistency()` 공통 헬퍼 및 `M0609Arm.configure_ik_guards()` 추가.
  - `skills.py`, `executor.py`: 중복 `err_mm > 35.0` 제거 및 `robot_guards` 설정 참조로 전환.
- **만료 조건 및 MoveIt 전환 경계**:
  - **1차 MoveIt (읽기 전용 `compute_ik` + `check_state_validity`)**: `cobot2_control` → `dsr_controller2` 단일 제어권에 영향 없음. 연결 완료 시 `ik_j3_limit_deg=138.0` 및 `press_clearance_fallbacks_mm` 제거, `ik_other_joint_limit_deg`는 URDF `<limit>` 직접 파싱으로 대체.
  - **2차 MoveIt (`move_group` 자유 공간 궤적 계획)**: `cobot2_control` 내부/하위 어댑터(`plan_only` 또는 상호 배타 전환)로 격리해 `dsr_moveit_controller`(`follow_joint_trajectory`)와의 이중 제어권 충돌을 방지.
  - `ikin_tcp_consistency_tol_mm=35.0`은 DRCF 버전 변경 시, `min_grip_width_mm=4.0`은 그리퍼/패드 교체 시 재검증.

---

## I-08 — `overhang_shelf` `MoveJ` 사전 정렬 스윕 경로 충돌 *(미해결 · MoveIt 2 도입 근거 실증)*
- **문제 정의**: `wall_press` 씬에서 서 있는 `shelf_cylinder`를 측면에서 정면 관측해 6-DoF 파지를 추정(`tilt=76.1°`, `Zg=141.5 mm`, `W=45.4 mm`)한 뒤 `PLACE_AT`을 실행하면, `APPROACH/pick_pre_align_movej` 도중 `416.8 N > 20.0 N` `FORCE_EXCEEDED` 발생.
- **발견 근거**:
  - `runs/phase2_overhang_pullout_verify/02_cylinder_6dof_overlay.png`, `summary.json`, `gz_launch.log` (`bias_F=(0.00, 0.00, -11.31) N`, `GripperDA_v2 Z=222.0 mm` 정상 확인).
  - 정적 URDF 7-링크 바운딩 박스 검증 결과:
    - `pre_grasp` (`[416.9, -117.7, 170.4] mm`): `RG2 Y=[-123.1, +105.9] mm`, `Z=[162.0, 257.6] mm` → 선반 전면(`Y=-130.0 mm`) 대비 `6.9 mm` 여유.
    - `grasp` (`[429.8, -233.5, 141.5] mm`): `RG2 Y=[-238.9, -9.9] mm`, `Z=[133.1, 228.7] mm` → 선반 천장(`Z=235.0 mm`) 대비 `6.3 mm` 여유.
- **원인**: `local_antipodal_6dof`가 찾은 최종 파지·사전 접근 포즈는 모두 정적으로 무충돌이고 `solve_ik_deg(sol_space=2)`도 통과(`J3=109.5°`)했으나, 시작 시점(`[360, +50, 240] mm`)에서 `pre_grasp`로 넘어가는 **`MoveJ` 관절 보간 중간 궤적의 장애물 충돌 검사(swept-path check)가 없음**.
- **정석 해결 방향 (`A-03`)**: `MoveIt 2 PlanningScene` + OMPL(자유 공간 경로 계획)로 시작→`pre_grasp` 충돌 회피 경로를 생성한 뒤, 정밀 직선 구간(`descend`/`pull-out`)만 기존 `ArmStep`으로 수행.

---

## I-09 — `PLACE` / `PLACE_ON_OBJECT` 6-DoF 자세 계약 및 `0.85`/`0.94` 임계값 불일치 해소
- **문제 정의**: 측면·경사 6-DoF로 잡은 물체를 `PLACE_AT`/`PLACE_ON_OBJECT`할 때 정적 구역의 `pitch=180°`가 덮어써지며 물체가 눕혀지고, 해제 후 수직 `+Z` 후퇴가 놓인 물체 옆면을 긁음. 또한 라이브 검증 중 `orange(tilt=26.1°)`가 `PICK`(`0.94`)에서는 비수직인데 `apply_keep_level_pose`(`0.85`)에서는 수직으로 되돌아가는 `20°~32°` 사각 구간 발견.
- **발견 근거**:
  - `runs/phase2_6dof_place_verify/before_place.json`: `held_tilt=76.1°` → `place_on_tilt=0.0°` (`pitch=180.0°` 하드코딩).
  - 라이브 `fruits` 1차 실행 로그: `move_to_pre_grasp is_topdown=False` ↔ `place_at_transport is_topdown=True` (`ry=180.0°`).
- **변경 내용**:
  - `planners.py`: `TOPDOWN_COS_THRESH = 0.94` 단일 상수로 `apply_keep_level_pose` · `compute_pick_plan` · `compute_place_plan` 통일. `compute_place_plan()` 신규 추가(자세 보존 + `-approach_axis` 반직선 clamp `pull_out` 후 수직 `retreat`), `compute_place_on_object_pose()`도 `apply_keep_level_pose()` 경유.
  - `executor.py`: `_RunContext`에 `pick_is_topdown`/`pick_ori_zyz` 저장(초기 파지 및 `RefineGrasp` 이후 둘 다 갱신), `_execute_place_at_pose()`에 `compute_place_plan()` 및 `place_pull_out` 단계 연동.
- **검증**:
  - `after_place.json`: `place_on_tilt_deg=76.1°`, `dot(pull_out, -approach_axis)=1.000000`.
  - 단위·통합: `test_phase2b_integration.py` `8/8` 통과(`test_6dof_place_pose_contract_and_retreat_pull_out` 포함, `Cycle 1 6-DoF PLACE_AT → Cycle 2 4-DoF 무오염 → Cycle 3 6-DoF PLACE_ON_OBJECT`).
  - Gazebo 실물리(`fruits`, `headless:=true`): `pick_pull_out`(`[+13.2, +51.2, +107.8] mm`) ↔ `place_at_transport`(`is_topdown=False`, `ry=153.87°`) ↔ `place_at_pull_out`(`[+13.2, +51.2, +107.8] mm`) → **`SUCCEEDED`**.
- **별도 관찰(미수정)**: 회귀 실행 중 `tests/test_canonical_closed_loop.py::test_exp01_before_zslice_vs_after_urdf_mesh_scenarios_b_and_c` 1건(`cobot2_perception`, 미수정 패키지)에서 `center_error_xy_mm=21.89 mm < 6.0 mm` 실패 확인(별도 점검 필요).

---

## I-10 — View-Frame 6-DoF 앵커/깊이/점수 정석화 및 이동 실패 원인 상세 로깅
- **문제 정의**: `local_antipodal_6dof`(`camera_cone`)에서 측면에서 본 서 있는 병의 파지점이 상단 뚜껑(`W≈20~26 mm`, 얕은 삽입 깊이 `17~22 mm`)으로 편향되고, 사선 시점 바나나도 수직 방향(`tilt=20°`)으로 끌려 올라가는 현상. 동시에 `OUT_OF_WORKSPACE`/`ikin_failed`/`SHORT_STOP` 실패 시 위반 축·관절 한계 여부를 확인할 수 없음.
- **발견 근거**:
  - `runs/motion_diag_logging/sample_outputs.json`: `include_topdown_bonus=False`에서도 상단 뚜껑(`Z=236.0 mm, W=25.8 mm, grip_dist=22.4 mm`)이 1등.
  - `runs/phase2_6dof_viewframe_verify/before.json`: 월드 XY 투영 앵커 + `z_ref` 상면 고정 분기 + `w_compact` 좁은 폭 우대 + `upright` 수직 40% 가중이 4-DoF 편향을 유발.
- **변경 내용**:
  - `grasp_6dof_selector.py`: `camera_cone`/`hybrid` 전용 `_extract_view_frame_anchors()`(시선 수직 평면 적응형 격자 2~8 mm + `binary_closing` + `binary_fill_holes` + EDT → 3D 표면점 역투영), 상면 고정 분기 제거 및 직교 단면 폭 기반 가림 보정 삽입 깊이(`default_grip_depth_m=0.032 m`), `camera_cone` `cos(cam_angle)` 단독 정렬, `w_compact` `18~52 mm` 평탄 구간, 3D 클릭 친화도(`click_xyz_m`). (`world_z_cone`은 Mode A 대조군 유지.)
  - `grasp_geometry.py`: `click_xyz_m` 전달(`local_antipodal` 4-DoF 비회귀 유지).
  - `task_types.py`, `m0609_arm.py`, `planners.py`, `executor.py`, `task_executor_node.py`, `grasp_estimator_node.py`: 위반 축·범위(`describe_violation`), `solve_ik_deg` 해공간별 탈락 사유(`r_xy`, `r_3d`, `drcf_ikin_false`, `j3_limit`, `joint_limit`), `SHORT_STOP` 상태/IK 진단, `[6DoF:<mode>]` 점수 비교 로깅 추가.
- **검증 및 레포트용 개별 시각화 산출물**:
  - 정량: `runs/phase2_6dof_viewframe_verify/before.json` → `after.json` (병 측면 `Z=228→178 mm, W=26→60 mm, d=17→25 mm`; 바나나 사선 `tilt=20→61°, cam=44→22°, d=10→19 mm`; 블록 상방 `Z=133→113 mm, W=49→50 mm, d=12→28 mm, tilt=18→4°`).
  - 개별 PNG(추후 레포트 삽입용):
    - `runs/phase2_6dof_viewframe_verify/01_bottle_side_view_before_after.png`
    - `runs/phase2_6dof_viewframe_verify/02_banana_diag_on_box_before_after.png`
    - `runs/phase2_6dof_viewframe_verify/03_block_topdown_view_before_after.png`
  - 테스트: `test_phase2_6dof.py` + `test_phase2b_integration.py` **`16 passed`**.
- **잔여 과제**: `estimate_local_support_z_m()` AABB → 실루엣 링/평면 피팅 전환, 단일 시점 후면 가림 보정의 비대칭 물체 실기 검증.

---

## I-11 — Gazebo `J1`/`J3` 폭주·테이블 충돌 · `/tf` 진실원본 · 시계 동기화 · `topdown_bonus` 끝단 스침 해소
- **문제 정의**: `fruits` 씬 `-Y` 조그 중 `J1`이 `-19.0°`에서 멈추고, 빈 월드에서도 `J1`/`J3`가 속도 포화 후 상한(`+360°`/`+150°`)까지 폭주. 또한 `/tf`가 DRCF 가상 관절을 참조(`313 mm` 역투영 오차), `+1.798×10^9 s` 시계 오차 경고, `topdown_bonus` 끝단 스침 파지(`4.6~6.0 mm`) 발생.
- **상세 분석 리포트 (2계층 + Mermaid UML 4종)**: [`docs/gz_j1_tf_root_cause_report.md`](gz_j1_tf_root_cause_report.md)
- **근본 원인 및 변경 내용**:
  1. `cobot2_sim/prepare_gz_urdf.py` (신규): 외부 `dsr_description2` 무수정·무복제 상태에서 `joint_1..6` `<dynamics damping="5.0" friction="0.1"/>` 주입 (`sdformat`이 `<gazebo reference><dynamics>`를 무시하므로 XML `<joint><dynamics>` 직접 보강).
  2. `cobot2_sim/worlds/*.sdf` (6개 월드): `MF0609_2_0.dae` `<matrix>` 오프셋(`+171.45 mm`)으로 인한 `J1=-19.0°` `work_table` 충돌(`X_max=122.0 > 120.0 mm`, 전주 최악 `274.3 mm`) 해소를 위해 테이블 전면을 `X_min=0.280 m`로 후퇴(`fruits/smartphone` `X: 0.34→0.365`).
  3. `cobot2_sim/launch/cobot2_gazebo.launch.py`: `gz_jsb_spawner`(`joint_state_broadcaster`) 추가, `gazebo_connection` `gz/joint_states → gz_drcf_echo/joint_states` 리맵, `joint_state_publisher` `source_list`를 `/dsr01/gz/joint_states`로 전환, 시뮬/인식/제어 노드에 `use_sim_time: True` 주입.
  4. `grasp_6dof_selector.py` & `grasp_estimator_node.py`: `include_topdown_bonus=False`(Dynamic Param `grasp_6dof_include_topdown_bonus`), `min_grip_dist_m=0.008`(`8 mm`).
  5. 선행 보강 포함: `grasp_estimator_node.py` TF 스탬프 동기화, `cobot2_hmi` `estimate_busy` 실행 잠금, `cobot2_control` `[JOG_START]/[JOG_END]` `rotvec` 진단 로그.
- **검증**:
  - `pytest tests/test_phase1_infra.py tests/test_phase2_6dof.py tests/test_phase2b_integration.py -v` → **`24 passed`**.
  - `gz sdf -k` (`SDF_PATH` 지정) → **6개 월드 전건 `Valid.`**.
  - 헤드리스 Gazebo `fruits` E2E (`runs/gz_j1_tf_root_cause/after_e2e.json`): `-100 mm Y` 조그 `max|dsr_js - gz_js|=0.115°~0.194°`, `root_minus_gz=0.000°~0.022°`, `cam_mm=[0.0, -100.7, +0.1]`, `tf_time_warns=0`, `orange` `camera_cone` `xy_error=2.0 mm`, `grip_dist=29.3 mm`.
  - 개별 시각화 PNG: `runs/gz_j1_tf_root_cause/{01_gz_j1_j3_damping_before_after,02_link2_table_collision_sweep,03_jog_minus_y100_tf_sync_before_after,04_camera_cone_vs_topdown_bonus_before_after,after_orange_lookout}.png`.
- **알려진 운영 주의점**: `controller_manager/spawner` 전역 파일락 때문에 재기동 시 잔류 `dsr01_emulator` 컨테이너 정리(`docker rm -f dsr01_emulator`) 권장.

---

## I-12 — 4-DoF 공통 평면 채점·앵커 코어 기반 6-DoF 단계적 확장 (`4-DoF ⊂ 6-DoF`)
- **문제 정의**: 2단 원통(`pineapple`: 몸통 `Ø64×72` + 꼭지 `Ø44×40`) 영상 감사에서 `W=13.4~58.2 mm`, `grip_dist=9.7~28.0 mm`, `tilt=13.5°~69.4°`, `Z상면(255.2) < Zg(269.7)` 역전 및 `HANDOVER` `GRASP_MISSED (9.77 mm)` 발생.
- **상세 명세 (2계층 + Mermaid UML)**: [`docs/6dof_core4dof_alignment.md`](6dof_core4dof_alignment.md)
- **근본 원인 및 변경 내용**:
  - `grasp_selector.py`: 4-DoF 공통 평면 함수 `evaluate_plane_cross_section()`(±10 mm 스트립·5슬라이스 `polyfit`·끝단 여유), `compute_plane_candidate_scores()`(`center 30 + side 30 + corridor 20 + compact 10 + edge 10 + click 8`) 분리.
  - `grasp_6dof_selector.py`: 임의 `z_appr` 직교 TCP 2D 평면 `(u_v, v_v)`로 투영해 동일 4-DoF 코어 재사용(`|z_appr.z|>0.995`일 때 월드 XY 항등), `max_anchors=6`, 소폭 6-DoF 가점(`w_upright=8.0`, `w_depth=6.0`), `enable_palm_object_check`/`palm_collision_min_pts` 스위치 추가.
  - `grasp_geometry.py`: 6-DoF 표시 시 `Z상면`을 `p99`로 산출해 `Zg > Z상면` 역전 제거.
  - `tests/test_phase2_6dof.py`: `test_6dof_topdown_matches_4dof_core` 추가.
- **검증**:
  - `4-DoF ⊂ 6-DoF(-Z)`: `box_40x90` `ΔXY=0.0 mm / ΔW=0.0 mm / ΔYaw=0.0°`, `banana_curved` `ΔXY=1.8 mm / ΔW=0.2 mm / ΔYaw=0.0°`.
  - 실물리 Gazebo `fruits` `pineapple` (`runs/core4dof_6dof_verify/gz_pineapple_e2e.json`): `W=51.8~57.2 mm`, `grip_dist=25.5~26.4 mm`, `tilt=70.9°~73.0°`, `z_top=289.1 >= Zg=243.4 mm`, **`HANDOVER SUCCEEDED`**.
  - `pytest` 회귀 `25/25 passed` (기준선 체크포인트 `ee6d401` 대비).

---

## I-13 — Sim-to-Real 6-DoF 파지·세그멘테이션 분리 검증 및 연산 병목 해소 *(방식 B 반영 완료)*
- **문제 정의**: `storage_box` 위 `pineapple` 클릭 시 사선/얕은 파지(`roll=-30°`, `d=10.5 mm`), 이웃 물체(`banana`/상판) 이탈, `palm_object_collision=132/353`, `RefineGrasp` 타임아웃(`3.5 s`) 뒤늦은 덮어쓰기 발생.
- **상세 리포트 & 시각 해설서**:
  - [`docs/sim_to_real_grasp_segmentation_report.md`](sim_to_real_grasp_segmentation_report.md) / [`docs/sim_to_real_grasp_segmentation_report.html`](sim_to_real_grasp_segmentation_report.html)
  - [`docs/seg_mask_halo_and_corridor_explained.html`](seg_mask_halo_and_corridor_explained.html)
- **규명된 원인 4건 (단일 시점 가시 표면 전용 검증)**:
  1. **비-seg 클릭 모드 3D CC 상판 병합**: `pineapple`/`banana`/`apple` `pts_obj=27,346~37,395`, `support_z=99.0 mm` 오인식 → `gt_oracle` 분리 시 `support_z=181.0 mm` 자동 복원, `pineapple` `palm_col: 131→2`.
  2. **4-DoF `corridor_blocked` 중복 검사 + `self-halo` 누락**: `pineapple` `r<45 mm` 69점 중 `banana=0점`, `pineapple+12 mm=69/69 (100%)`. `smartphone` `gt_oracle`은 `GT+3 mm(111 mm)` 컷으로 자기 화면 `782점(111~115 mm)` 누출.
  3. **전 후보 7-링크 STL/FK/백분위 지연 (`cProfile`)**: `filter_points_base` `31.5%`, `evaluate_plane_cross_section` `21.7%`, `compute_rg2_link_transforms` `13.5%`, `cKDTree` `1.9%`.
  4. **화각 내 로봇 본체 혼입**: `orange` 좌하단 로봇 숄더가 `obs_pts`에 섞여 `obs_grasp=95~157`건 기각 *(후속 P2 과제)*.
- **적용된 단순화 수정 (방식 B — 레거시 분리 + 단일화)**:
  - `urdf_self_filter.py`: 정적 4-bar 링크 오프셋 사전 계산 및 `RotX` 직접 행렬 연산(`from_euler`/`np.eye` 반복 제거).
  - `grasp_selector.py`: 정렬된 `_local_connected_piece()` 배열의 `np.percentile()` → O(1) 인덱스 보간.
  - `grasp_6dof_selector.py`: `enable_corridor_check=False` 기본화(6-DoF는 실제 RG2 7-링크 STL 검사를 단일 진실 원본으로 사용, 4-DoF 기존 동작 유지) + 로컬 그리퍼 바운딩 박스 사전 컷.
  - `grasp_estimator_node.py`: `_backproject_roi_around_mask()` 단순 1줄 물리 팽창 제외(`exclude_halo_m=0.004`), `_srv_refine_grasp()` `generation` + ROS 시계 `header.stamp` 만료 가드.
- **Before → After 검증 (`runs/method_b_after/`)**:
  - `gt_oracle` 연산 시간 **2.2×~4.2× 단축** (`raw_cc` `orange` **5.0×**: `6.98→1.40 s`), **전 케이스 `0.53~1.40 s` (`3.5 s` 타임아웃 하회)**:
    - `pineapple`: `2.37→1.09 s`, `passed 117→209/315`, `best` 동일 (`W=56.0, d=28.0, roll=0°`)
    - `banana`: `2.65→0.89 s`, `passed 35→70/390`, `W=21.8, d=18.4, tilt=17.3°`
    - `apple`: `2.26→0.85 s`, `passed 124→170/213`
    - `orange`: `4.39→1.04 s`, `passed 81→110/234`, `best` 동일 (`W=54.1, d=25.8, roll=0°`)
    - `watermelon_slice`: `2.70→0.96 s`, `passed 50→76/328`, `best` 동일 (`W=49.2, d=22.6`)
    - `smartphone`: `1.64→0.71 s`, `passed 2→36/389`, `corridor_blocked 251→0`
  - 요약 차트: `runs/method_b_after/01_method_b_before_after_summary.png`.
- **후속 과제 (P2)**: 화각 내 로봇 팔 링크(`link_1..6`) self-filter 확장, 비-seg 폴백용 국부 수평 평면 마스킹, 장기적으로 표면 패치 샘플링 A/B 비교.

---

## I-14 — 클린시트 순수 6-DoF 코어 (`grasp_6dof_gpg.py` v1 → v2) 구현 및 실측 검증
- **배경**: 4-DoF 탁상 전제(`floor_z_m`, `support_z_m`, `body_z_cut`, `3D CC`, `corridor_blocked`, `heart_2d`, `is_topdown`) 의존을 완전히 끊는 독립 순수 Python 6-DoF 코어를 백지 설계·검증.
- **문서**: [`docs/clean_6dof_core_design.md`](clean_6dof_core_design.md) / [`docs/gpg_6dof_v1_report.html`](gpg_6dof_v1_report.html) / [`docs/gpg_6dof_v2_report.html`](gpg_6dof_v2_report.html)
- **v1 → v2 핵심 보완 (모두 `SE(3)` 불변 유지, 4-DoF 파라미터 0개)**:
  1. **적응 삽입 깊이 (`adaptive_insert_depth`)**: 고정 `(22, 32 mm)`가 `banana`(`Ø28`)·`watermelon_slice`(`28 mm`)를 뚫고 지지면에 박히던 문제(`112/113`, `42/56` 충돌) 해소 → `12 mm` 포함 관측 깊이 기반 선택.
  2. **RANSAC 임의 방향 유한 평면 보강 (`extract_scene_planes()`)**: 단일 시점 `scene_cloud`의 가려진 사각지대(`smartphone` 아래 테이블 `Z=99 mm` → v1 손가락 `Z=90 mm` 침범) 차단.
  3. **상면/전면 법선 분리 (`side_normal_max_approach_cos=0.85`)**: `normal_knn=18` 저노이즈 유지(`k=18` `10.0°` < `k=8` `16.4°`), 반대측 가림 시 `observed_single_side` 정상 처리.
  4. **열린 손가락 날 2-링크 실제 STL 관통 차단 (`finger_object_collision`)**: 초기 사각 띠 근사(`hw+6..22 mm`)가 `pineapple` 허리(`Z=237 mm`)를 오탐해 꼭지(`276 mm`)로 밀려난 문제를 실제 `RG2` 손가락 2-링크 STL 메쉬 충돌 검사로 교체해 해소.
- **검증**:
  - `pytest tests/test_gpg_6dof_core.py -v` → **`4/4 passed (1.28s)`** (AST 의존성·4-DoF 배제, `0°/90°/45°` `SE(3)` 불변성 `0.00°/0.00°/0.39°`, 가려진 RANSAC 평면 차단, 결정론).
  - 시각화: `runs/se3_invariance_vis/01_se3_table_wall_slope.png` (`0°/90°/45°`).
  - 6종 실측 v2.1 (`runs/gpg_v2_verify/summary.json`, **`0.28~0.79 s`** — `camera_cone` 대비 **3×~7× 빠름**):
    - `pineapple`: `0.62 s`, **`W=49.2`**, `Z=241.1`(허리 정중앙), `minZ=226.6`, `40/282` (`full_both`)
    - `banana`: `0.39 s`, **`W=14.5`**, `minZ=188.4`, **`1→18/294`** (`full_both`, 중심 복구)
    - `apple`: `0.76 s`, **`W=54.7`**, `minZ=227.1`, **`58/270`** (`full_both`, 적도 수평)
    - `orange`: `0.79 s`, **`W=60.9`**, `minZ=116.4`, **`37→64/270`** (`full_both`)
    - `watermelon_slice`: `0.52 s`, **`W=50.8`**(GT `52`), `minZ=114.5`, **`1→18/270`** (`observed_single_side`, 정중앙 복구)
    - `smartphone`: `0.28 s`, **`ok=False, needs_nbv=True`** (`0/270`, 안전 NBV 트리거).
- **다음 단계**: `grasp_estimator_node.py`에 옵션(`grasp_algorithm=gpg_6dof`) 연결 및 실물리 Gazebo 검증.

