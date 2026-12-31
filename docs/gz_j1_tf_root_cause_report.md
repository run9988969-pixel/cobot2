# Gazebo J1 정체·폭주 · TF 불일치 · 시계 오차 · 6-DoF 수직 편향 원인 분석 및 개선 리포트

> 본 문서는 2026-12-31 실기·시뮬레이션 계층 전수 점검에서 확인된 **조그 이동 이상(`-Y` 이동 시 카메라/로봇 궤적 왜곡), `J1` 폭주/정체, `/tf` 역투영 `313 mm` 오차, `+1.798×10^9 s` 시계 불일치, `topdown_bonus` 끝단 스침 파지**의 근본 원인과 개선 구조를 **2계층(개념 요약 + 상세 명세·수식·인터페이스)** 및 **복수 UML 다이어그램**으로 정리한 기술 리포트입니다.

---

## 1. 증상 요약 (Symptoms)

- **재현 환경**: Doosan M0609 + OnRobot RG2 + wrist RealSense D435i, ROS 2 Jazzy, Gazebo Harmonic(`gz-sim8 8.15.0`, `gz_ros2_control 1.2.20`, `DART` 1 ms), `scene:=fruits`.
- **관찰된 현상**:
  1. `base_link` 기준 `-Y` 수동 조그 실행 시 **로봇 `J1`이 `-18.9°~-19.1°` 부근에서 멈추는 동안** `dsr_controller2`와 텔레메트리는 목표값(`-34.37°`)까지 계속 진행된 것으로 표시됨.
  2. 빈 월드 단독 실험에서 `damping=0` 기본 M0609 관절이 속도 한계 포화 후 목표 각도를 지나쳐 상한(`J1=+360°`, `J3=+150°`)까지 폭주.
  3. `/tf` 및 `camera_color_optical_frame`이 실제 물리 Gazebo가 아닌 DRCF 가상 관절(`/dsr01/joint_states`)을 따라가며, 객체 클릭 역투영이 실제 위치 대비 최대 **`313 mm`** 어긋남.
  4. `cobot2_grasp_estimator`가 5초 간격으로 `깊이 영상 촬영 시각이 현재와 +1798694576.03초 차이 납니다` 경고를 출력하며 최신 TF 폴백으로 동작.
  5. `local_antipodal_6dof`(`camera_cone`) 선택 시에도 `topdown_bonus`가 **`4.6~6.0 mm` 끝단 스침 파지**로 `camera_cone` 정면 후보를 추월(`99.7` vs `99.3`).
- **원본 증거 자료**:
  - 영상 감사 프레임: [`v1_08s_before_minus_y.png`](../runs/video_layer_audit/v1_08s_before_minus_y.png), [`v1_30s_mid_minus_y.png`](../runs/video_layer_audit/v1_30s_mid_minus_y.png), [`v1_58s_after_minus_y.png`](../runs/video_layer_audit/v1_58s_after_minus_y.png), [`v3_82s_bottle_selected.png`](../runs/video_layer_audit/v3_82s_bottle_selected.png), [`v3_98s_exec_move1.png`](../runs/video_layer_audit/v3_98s_exec_move1.png), [`v3_103s_exec_descend.png`](../runs/video_layer_audit/v3_103s_exec_descend.png)
  - 뷰-프레임 6-DoF 개선(`I-10`) 기존 산출물: [`01_bottle_side_view_before_after.png`](../runs/phase2_6dof_viewframe_verify/01_bottle_side_view_before_after.png), [`02_banana_diag_on_box_before_after.png`](../runs/phase2_6dof_viewframe_verify/02_banana_diag_on_box_before_after.png), [`03_block_topdown_view_before_after.png`](../runs/phase2_6dof_viewframe_verify/03_block_topdown_view_before_after.png)
  - 정량 스냅샷: [`before_evidence.json`](../runs/gz_j1_tf_root_cause/before_evidence.json), [`after_e2e.json`](../runs/gz_j1_tf_root_cause/after_e2e.json)

---

## 2. 계층별 전수 점검 표 (Layer Audit Matrix)

| 계층 | 담당 모듈 | 기대 동작 | 실측 결과 (Before) | 판정 |
|---|---|---|---|---|
| **HMI** | `cobot2_hmi` (`ros_bridge.py`, `camera_panel.py`, `task_config_panel.py`) | 클릭·조그 요청 단일 전달, 추정 중 실행 잠금 | 조그 벡터 정상(`cmd_rotvec=[10,0,0]`, `d_xyz=[0,-20,0]`), 추정 중 중복 태스크 실행 가능 창 존재 | **보강 완료** (`estimate_busy` 잠금) |
| **Control** | `cobot2_control` (`task_executor_node.py`, `executor.py`) | `base_link` 순수 병진/회전 `MoveL` 실행 | `mid_rotvec=[5.08,0,0]`, `end_rotvec=[10,0,0]`로 **ZYZ 보간 결함 없음 확인** | **정상 확인** (진단 로그 추가) |
| **Bridge / TF** | `cobot2_gazebo.launch.py`, `dsr_bringup2/gazebo_connection.py` | 물리 Gazebo 관절 → `/tf` 및 시뮬레이션 시계 동기화 | `joint_state_broadcaster` 미스폰, `gazebo_connection`이 `/dsr01/gz/joint_states` 덮어씀, `/joint_states`가 DRCF 참조, `use_sim_time` 누락 | **결함 #2·#3** (수정 완료) |
| **Physics / URDF** | `m0609_rg2_camera_gz.urdf.xacro`, `dsr_description2` | `joint_1..6` 목표 각도 추종 및 폭주 방지 | `damping=0` 상태에서 속도 한계 포화 시 `J1=+178.7°→360°`, `J3=+150°` 폭주 | **결함 #1a** (수정 완료) |
| **World Geometry** | `cobot2_sim/worlds/*.sdf` | `J1` 전 작업 범위에서 테이블 간섭 없음 | `MF0609_2_0.dae` `<matrix>` 오프셋(`+171.45 mm`)으로 `J1=-19.0°`에서 `link_2`(`X=122.0 mm`)가 `work_table`(`X_min=120.0 mm`)과 충돌 | **결함 #1b** (수정 완료) |
| **Perception** | `cobot2_perception` (`grasp_6dof_selector.py`, `grasp_estimator_node.py`) | `camera_cone` 순수 시선 원뿔 기반 파지 및 깊이 확보 | `include_topdown_bonus=True` + `min_grip_dist=3 mm`로 `4.6~6.0 mm` 수직 끝단 스침이 우승 | **결함 #4** (수정 완료) |

---

## 3. UML 다이어그램 (Architecture · Sequence · State · Class)

### 3.1 컴포넌트 및 데이터 흐름도 (`flowchart LR` — Before 장애 지점 vs After 단일 진실원본)

```mermaid
flowchart LR
    HMI["cobot2_hmi\n(estimate_busy 잠금)"] -->|"ManualMove / ExecuteTask"| EXEC["cobot2_control\n(task_executor_node, use_sim_time)"]
    EXEC -->|"MoveL / MoveJ"| DSR["DRCF + dsr_controller2\n(/dsr01/joint_states, wall clock)"]
    DSR -->|"gazebo_connection\n(remap → gz_drcf_echo)"| CMD["/dsr01/gz/dsr_position_controller/commands\n(Float64MultiArray, rad)"]
    CMD -->|"prepare_gz_urdf\ndamping=5.0, friction=0.1"| GZ["Gazebo Harmonic DART\n(work_table X=[0.28..0.84] m)"]
    GZ -->|"joint_state_broadcaster\n(신규 스폰)"| GZJS["/dsr01/gz/joint_states\n(물리 단일 진실원본)"]
    GZJS --> JSP["joint_state_publisher\n(use_sim_time=True)"]
    RG2["/gripper_joint_states"] --> JSP
    JSP --> RSP["robot_state_publisher\n(/tf, sim clock)"]
    RSP --> EST["cobot2_grasp_estimator\n(stamp 동기화, camera_cone)"]
    GZ -->|"RGB-D /clock"| EST
```

- **핵심 경계 변화**:
  - `Before`: `DRCF /dsr01/joint_states → /tf`, `gazebo_connection → /dsr01/gz/joint_states`(덮어쓰기), `use_sim_time=False`(시계 분리).
  - `After`: `Gazebo DART → joint_state_broadcaster → /dsr01/gz/joint_states → joint_state_publisher → /tf`, `gazebo_connection` 출력은 `/dsr01/gz_drcf_echo/joint_states`로 격리, 시뮬레이션/인식/제어 노드는 `/clock` 시뮬레이션 시계 공유.

### 3.2 시퀀스 다이어그램 (`sequenceDiagram` — `-100 mm Y` 조그 및 객체 클릭 동기화)

```mermaid
sequenceDiagram
    autonumber
    participant U as HMI Operator
    participant C as task_executor_node
    participant D as dsr_controller2
    participant G as Gazebo DART + JSB
    participant T as JSP / RSP (/tf)
    participant P as grasp_estimator_node

    U->>C: ManualMove(jog, base_link, d_xyz=[0,-0.10,0])
    C->>D: MoveL (rotvec=[0,0,0])
    loop 100 Hz 제어 주기
        D->>G: Float64MultiArray (rad) via gazebo_connection
        G->>G: damping=5.0 + X_min=0.28m 무충돌 적분
        G->>T: /dsr01/gz/joint_states (sim stamp)
    end
    C-->>U: ManualMove Result (J1=-34.37° vs GZ -34.26°)

    U->>P: EstimateGrasp(click, orange)
    Note over U,P: ros_bridge.estimate_busy=True (중복 태스크 잠금)
    P->>T: lookup_transform(base_link, camera_optical, depth_stamp)
    T-->>P: 물리 Gazebo 기반 동기 TF (시계 오차 0 s)
    P->>P: select_best_grasp_6dof(camera_cone, min_grip_dist=8mm)
    P-->>U: GraspTarget (xy_err=2.0mm, grip_dist=29.3mm)
    Note over U,P: ros_bridge.estimate_busy=False
```

### 3.3 상태 전이도 (`stateDiagram-v2` — Gazebo 관절 안정성 & HMI 요청 가드)

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> VelocitySaturated: |Kp * (q_cmd - q) * f| > v_lim
    VelocitySaturated --> RunawayToLimit: damping == 0 (Before 결함 #1a)
    VelocitySaturated --> DampedConverge: damping == 5.0, friction == 0.1 (After)
    DampedConverge --> TableCollisionStall: work_table X_min=0.12m & J1 <= -19° (Before 결함 #1b)
    DampedConverge --> TargetSettled: work_table X_min=0.28m (|err| < 0.2°)
    TableCollisionStall --> [*]: DRCF-GZ 괴리(15.4°), 가짜 TF
    RunawayToLimit --> [*]: 상한 도달(J1=+360°, J3=+150°)
    TargetSettled --> [*]
```

### 3.4 클래스 및 설정 구조도 (`classDiagram` — 핵심 파라미터·불변식)

```mermaid
classDiagram
    class Grasp6DConfig {
        +str sampling_mode = "camera_cone"
        +bool include_topdown_bonus = False
        +float min_grip_dist_m = 0.008
        +float max_grip_dist_m = 0.045
        +float max_world_approach_z = -0.08
    }
    class Grasp6DCandidate {
        +str sampling_source
        +float grip_dist_m
        +float width_m
        +float tilt_deg
        +float cam_angle_deg
        +float score
    }
    class PrepareGzUrdf {
        +float damping = 5.0
        +float friction = 0.1
        +inject_joint_dynamics(urdf_xml) str
    }
    class RosBridge {
        -bool _estimate_in_flight
        +bool estimate_busy
        +request_grasp_estimate(...)
    }
    Grasp6DConfig --> Grasp6DCandidate : evaluates & filters
    PrepareGzUrdf ..> GazeboDART : patches joint_1..6 XML
    RosBridge ..> TaskConfigPanel : blocks non-lookout when busy
```

---

## 4. 근본 원인 및 모듈별 상세 명세 (2계층: 개념 + 명세/수식)

### 4.1 `cobot2_sim` / `prepare_gz_urdf.py` (`src/cobot2_sim/cobot2_sim/prepare_gz_urdf.py`)

#### A. 개념 요약
- **한 줄 역할**: 외부 로봇 URDF 원본을 건드리지 않고, Gazebo 물리 엔진이 관절 폭주를 일으키지 않도록 점성 감쇠와 마찰을 주입하는 전처리기.
- **입력 → 처리 → 출력**: `m0609_rg2_camera_gz.urdf.xacro` → `xacro` 확장 후 XML `<joint name="joint_1..6"><dynamics>` 속성 보강 → 표준 출력(`stdout`)으로 URDF 문자열 전달.
- **연결된 주변 모듈**: `cobot2_gazebo.launch.py`의 `Command(...)`가 `robot_state_publisher`와 `ros_gz_sim create`로 전달.

#### B. 상세 명세
- **계약 / 인터페이스**:
  | 이름 | 종류 | 입력 타입·단위 | 출력·부작용 |
  |---|---|---|---|
  | `inject_joint_dynamics` | `func` | `urdf_xml: str`, `damping: float (N·m·s/rad)`, `friction: float (N·m)` | 보강된 URDF XML (`str`), 6개 관절 미만 매칭 시 `RuntimeError` |
  | `prepare_gz_urdf` | `console_script` | `--damping`, `--friction`, `xacro_file`, `-- <xacro_args>` | `stdout` URDF XML |
- **핵심 변수 & 불변식**:
  - `damping=5.0`, `friction=0.1` (`damping >= 0`, `friction >= 0`): `<gazebo reference="joint_i"><dynamics>`는 `sdformat` URDF 파서가 무시하므로 반드시 `<joint><dynamics>` 요소를 직접 수정해야 함.
- **제어식 및 장애 원리**:
  - `gz_ros2_control 1.2.20` 위치 인터페이스는 내부적으로 속도 명령을 계산:
    $$v_{\text{cmd}} = \operatorname{clamp}\!\left(-K_p (q - q_{\text{cmd}}) f_{\text{cm}},\; -v_{\lim},\; +v_{\lim}\right)$$
    여기서 $K_p=0.1$, $f_{\text{cm}}=100\text{ Hz}$, $v_{\lim}=2.618\text{ rad/s}\;(150^\circ/\text{s}, J_1)$, $3.1416\text{ rad/s}\;(180^\circ/\text{s}, J_3)$.
  - `dsr_description2` 기본값 `damping=0`에서는 속도 포화 시 DART 서보 제약이 목표 각도를 지나쳐 상한까지 폭주(`J1: -45° → +45°` 명령에서 `+178.7° → +360°`, `J3: 0° → +80°`에서 `+150°`).
  - `damping=5.0 N·m·s/rad` 최대 저항 토크는 `J1` 최고속 기준 `5.0 × 2.618 = 13.09 N·m` (`effort=163 N·m`의 `8.0%`).
- **영향 범위 (Blast Radius)**: Gazebo URDF(`/dsr01/gz/robot_description`)에만 적용되며 실기 `dsr_description2` 및 DRCF URDF에는 영향 없음.
- **가정 & 한계 경계**: `joint_1..joint_6` 이름 규칙 전제. `gz_ros2_control` 상위 버전에서 내부 위치→속도 제어기가 교체되면 감쇠값 재평가 대상.

### 4.2 `cobot2_sim` / 월드 지오메트리 (`src/cobot2_sim/worlds/*.sdf`)

#### A. 개념 요약
- **한 줄 역할**: 작업대 앞쪽 모서리를 로봇 어깨 회전 반경 밖으로 물려 `J1`이 어느 각도로 돌아도 테이블에 부딪히지 않게 함.
- **입력 → 처리 → 출력**: 6개 월드 SDF의 `work_table`/`assistive_table` `top_col`/`top_vis` `X` 구간을 `[0.12, 0.84] m` → `[0.28, 0.84] m`로 후퇴(`tabletop` `[0.28, 0.735] m`, `assistive_room` `[0.28, 0.82] m`, `fruits/smartphone` `X: 0.34→0.365`).

#### B. 상세 명세
- **Collada `<matrix>` 포함 실측 계산식**:
  - `MF0609_2_0.dae` 내부 `<node><matrix>`에 `+171.4543 mm` Z 오프셋이 포함되어 있어, `J2=-5°`에서 `link_2` 메시가 `Z=[66.2, 611.6] mm` 영역에 놓임.
  - 테이블 상판 슬랩(`Z=[65, 105] mm`) 내 `link_2`의 `J1` 회전 스윕 결과:
    - $J_1 = 0^\circ \Rightarrow X_{\max} = +59.6\text{ mm}$
    - $J_1 = -19^\circ \Rightarrow X_{\max} = +122.0\text{ mm} > X_{\min}^{\text{before}}(120.0\text{ mm})$ (**정확히 실측 정체각 `-18.93°~-19.06°` 일치**)
    - $\max_{J_1 \in [-180^\circ, 180^\circ]} R_{\max} = 274.3\text{ mm} < X_{\min}^{\text{after}}(280.0\text{ mm})$ (`+5.7 mm` 전주 여유).
- **격리 검증 근거 (`task-7020`)**:
  - `orig`: `gz_J1 = -18.93°`, `no_ped`: `-18.93°`, `no_fruits`: `-18.93°`, **`no_tbl`: `-34.37°`**.
- **영향 범위**: 6개 시뮬레이션 월드(`fruits`, `tools`, `wall_press`, `mixed_lab`, `tabletop`, `assistive_room`), `gz sdf -k` 전건 `Valid.`. `floor_z_mm=99.0` 불변.

### 4.3 `cobot2_sim` / `cobot2_gazebo.launch.py` & `dsr_bringup2/gazebo_connection.py`

#### A. 개념 요약
- **한 줄 역할**: 화면(`/tf`)과 인식 노드가 가상 DRCF 추정값이 아니라 실제 Gazebo 물리 로봇과 동일한 시계(`/clock`)를 바라보게 연결.
- **변경 요약**:
  1. `gz_jsb_spawner`(`joint_state_broadcaster`) 추가 후 `gz_pos_ctrl_spawner` 연쇄 기동.
  2. `gazebo_connection` 출력 리맵: `gz/joint_states → gz_drcf_echo/joint_states` (DRCF 에코 충돌 차단).
  3. `joint_state_publisher` `source_list`: `["/dsr01/gz/joint_states", "/gripper_joint_states"]`.
  4. `use_sim_time: True` 주입 대상: `joint_state_pub`, `robot_state_pub`, `gz_rsp`, `gz_rg2_bridge`, `gz_ft_bridge_ideal`, `gz_ft_bridge_conservative`, `grasp_estimator`, `task_executor`.

#### B. 상세 명세
- **알려진 운영 주의점**: `controller_manager/spawner`는 전역 파일락(`~/.ros/locks/ros2-control-controller-spawner.lock`)을 사용하므로, 이전 `dsr01_emulator` 컨테이너가 잔류한 채 빠르게 재기동하면 `DRHWInterface` 핸드셰이크 실패로 `dsr_jsb_spawner`가 락을 점유해 `gz_jsb_spawner`까지 지연될 수 있음. 재기동 시 잔류 컨테이너(`docker rm -f dsr01_emulator`) 정리가 안전함.
- **영향 범위**: `/joint_states`, `/tf`, `/tf_static`, `/cobot2/grasp_overlay`, `/cobot2/estimate_grasp`. DRCF 측(`run_emulator`, `dsr_control_node`, `dsr_rsp`)은 기존 wall clock 유지.

### 4.4 `cobot2_perception` / `grasp_6dof_selector.py` & `grasp_estimator_node.py`

#### A. 개념 요약
- **한 줄 역할**: `camera_cone`(시선 원뿔) 모드에서 수직 보너스 후보가 몰래 끼어들어 물체 끝단만 살짝 스치는 파지를 고르는 현상을 차단.

#### B. 상세 명세
- **변경 필드 & 파라미터**:
  | 이름 | 위치 | Before | After | 이유 |
  |---|---|---|---|---|
  | `include_topdown_bonus` | `Grasp6DConfig` / Dynamic Param `grasp_6dof_include_topdown_bonus` | `True` (고정) | `False` (옵트인 노출) | 순수 시선 원뿔 유지 (`hybrid` 모드는 `world_z_cone`으로 수직 보완 유지) |
  | `min_grip_dist_m` | `Grasp6DConfig` (`_evaluate_candidate_pose`) | `0.003` (하드코딩) | `0.008` (`8 mm`) | `4.6~6.0 mm` 끝단 스침 파지 기각 |
- **패드 진입 깊이 계산식**:
  $$d_{\text{grip}} = \max\!\left(0,\; -P_{10}\!\left(p_{\text{tcp},z} \in \text{jaw}\right)\right), \quad d_{\text{grip}} \in [0.008,\; 0.045]\text{ m}$$
- **영향 범위**: `grasp_6dof_selector.py`, `grasp_estimator_node.py`, `tests/test_phase2_6dof.py`. 기존 4-DoF(`local_antipodal`) 회귀 영향 없음.

### 4.5 `cobot2_perception` / `cobot2_control` / `cobot2_hmi` 선행 보강(TF 스탬프 · 추정 잠금 · 조그 진단)
- `grasp_estimator_node.py`: `_latest_rgb_stamp` / `_decoded_rgb_stamp` 보존, `_tick_overlay()`와 `_estimate_from_click()`에 영상 촬영 스탬프(`rgb_stamp`/`depth_stamp`) 전달, `[6DoF]` 로그에 `t_dec`/`t_est` 기록.
- `task_executor_node.py` & `executor.py`: `[JOG_START]`/`[JOG_END]`에서 `cmd_rotvec`, `mid_rotvec`, `end_rotvec` 기록으로 ZYZ 회전 보간 오차 없음 입증.
- `ros_bridge.py` / `task_config_panel.py` / `camera_panel.py`: `estimate_busy` 플래그 및 `10.0 s` 타임아웃으로 파지점 추정 중 비-`RETURN_LOOKOUT` 태스크 실행 차단.

---

## 5. Before / After 검증 결과 & 개별 시각화 산출물

### 5.1 정량 비교 표

| 항목 | Before | After | 출처 |
|---|---:|---:|---|
| 빈 월드 `LOOKOUT J3` (명령 `80°`, `damping=0→5`) | `150.00°` (폭주) | `80.28°` | `task-6888` / `task-6928` |
| 빈 월드 `J1` (`-45°→+45°`, `damping=0→5`) | `178.68°` (폭주) | `45.00°` | `task-6888` / `task-6928` |
| `fruits` `-100 mm Y` 조그 `max\|dsr_js - gz_js\|` | `15.440°` (`J1=-18.93°` 정체) | **`0.115°~0.194°`** (`J1=-34.26°`) | `task-6780` / `after_e2e.json` |
| `fruits` `/joint_states` vs 물리 `gz_js` 최대 오차 | (DRCF 추종) | **`0.000°~0.022°`** | `after_e2e.json` |
| `-100 mm Y` 조그 카메라 `/tf` 변위 `(ΔX, ΔY, ΔZ)` | `(-11.8, -12.7, +22.4) mm` | **`(0.0, -100.7, +0.1) mm`** | `task-7001` / `after_e2e.json` |
| 시계 불일치 경고 횟수 (`+1.798×10^9 s`) | `25`회 / 세션 (5 s 주기) | **`0`회** | `python3_186254.log` / `after_gz_launch.log` |
| `camera_cone` `grip_dist` (실기 로그 vs 수정 후 `orange`) | `4.6~6.0 mm` (`topdown_bonus`) | **`29.3 mm`** (`camera_cone`, `XY=2.0 mm`) | `python3_186254.log` / `after_e2e.json` |
| `pytest` (`phase1_infra` + `phase2_6dof` + `phase2b_integration`) | - | **`24/24 passed`** | 본 작업 회귀 |
| SDF 월드 문법 검증 (`gz sdf -k`, `SDF_PATH` 지정) | - | **`6/6 Valid.`** | 6개 월드 전수 |

### 5.2 개별 원본 해상도 시각화 산출물

1. [`01_gz_j1_j3_damping_before_after.png`](../runs/gz_j1_tf_root_cause/01_gz_j1_j3_damping_before_after.png) — `damping=0` 폭주 vs `damping=5.0, friction=0.1` 수렴
2. [`02_link2_table_collision_sweep.png`](../runs/gz_j1_tf_root_cause/02_link2_table_collision_sweep.png) — `link_2` Collada 스윕 반경 vs `work_table X_min` (`120→280 mm`)
3. [`03_jog_minus_y100_tf_sync_before_after.png`](../runs/gz_j1_tf_root_cause/03_jog_minus_y100_tf_sync_before_after.png) — `-100 mm Y` 조그 관절 오차 및 카메라 `/tf` 변위
4. [`04_camera_cone_vs_topdown_bonus_before_after.png`](../runs/gz_j1_tf_root_cause/04_camera_cone_vs_topdown_bonus_before_after.png) — `topdown_bonus` 끝단 스침 vs 순수 `camera_cone`
5. [`after_orange_lookout.png`](../runs/gz_j1_tf_root_cause/after_orange_lookout.png) — 수정 후 `orange` 실시간 6-DoF 오버레이 (`XY=2.0 mm`, `W=62 mm`, `grip_dist=29.3 mm`)

### 5.3 직접 재현 및 확인 명령

```bash
# 1) 빌드 및 단위/통합 회귀 검증 (24건)
source scripts/ros_env.sh local 98
colcon build --symlink-install --packages-select cobot2_sim cobot2_perception cobot2_control cobot2_hmi
source install/setup.bash
pytest tests/test_phase1_infra.py tests/test_phase2_6dof.py tests/test_phase2b_integration.py -v

# 2) Gazebo fruits 씬 실행 (잔류 에뮬레이터 정리 권장)
docker rm -f dsr01_emulator 2>/dev/null || true
source scripts/ros_env.sh local 4
ros2 launch cobot2_sim cobot2_gazebo.launch.py scene:=fruits grasp_algorithm:=local_antipodal_6dof

# 3) 별도 터미널 HMI 실행
source scripts/ros_env.sh local 4
ros2 run cobot2_hmi cobot2_hmi
```
