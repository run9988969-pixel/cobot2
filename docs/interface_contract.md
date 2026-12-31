# cobot2 아키텍처 · 인터페이스 규약서 (`interface_contract.md`)

본 문서는 `cobot2` 저장소의 모든 패키지(`cobot2_msgs`, `cobot2_gaze`, `cobot2_perception`, `cobot2_control`, `cobot2_orchestrator`, `cobot2_hmi`, `cobot2_sim`) 및 외부 연동 모듈(시선 추적, 음성 인식)이 공통으로 준수하는 **계층 구조·프로세스 경계·정식 ROS 2 인터페이스 규약**입니다.

> [!IMPORTANT]
> 본 문서의 **정식 계약은 `cobot2_msgs` 타입 인터페이스**입니다. 외부 레거시 JSON 토픽을 변환하는 **경계 어댑터(`gaze_scene_adapter_node`, `voice_gateway_node`의 레거시 구독 기능)는 기존 병렬 개발 코드를 연결하기 위한 임시 전환 계층**이며, 통합 전환이 끝나면 제거됩니다.  
> **신규 및 후속 개발에서는 어댑터를 전제로 작업하지 않고 `cobot2_msgs` 인터페이스를 직접 발행·구독합니다.** 아직 정의되지 않은 메시지·동작이 필요할 경우 임의의 JSON 토픽을 추가하지 말고, 팀 상의 후 `cobot2_msgs`와 본 문서에 먼저 정의한 뒤 구현합니다.  
> 기존 기록된 기술 부채(`docs/known_issues_and_backlog.md`)는 단계적으로 해소할 수 있으나, 신규 통합 및 기능 추가에서는 본 규약을 벗어나는 **임시 우회로(Shortcut)나 신규 구조 부채를 도입하지 않습니다.**

---

## 1. 시스템 계층 구조 및 단일 제어권

```mermaid
flowchart LR
  subgraph External["외부/레거시 입력 (JSON 허용 경계)"]
    V_EXT["음성 인식 (STT/Vosk)\n/voice/keyword, /voice/text_input"]
    G_EXT["시선/스캔 (robot_scan, gaze_robot)\n/table/objects, /gaze/confirmed*"]
  end

  subgraph Adapters["얇은 경계 어댑터 계층"]
    VG["voice_gateway_node\n(내부 파싱 + CLI 입력 포트)"]
    GA["gaze_scene_adapter_node\n(JSON -> SI 타입 변환)"]
  end

  subgraph Core["Core 제어 · 조정 계층 (cobot2_msgs 전용, JSON 없음)"]
    ORCH["task_orchestrator_node\n(Stage A FSM / 추후 BT)"]
    PERC["grasp_estimator_node\n(RGB-D 파지점 추정)"]
    CTRL["task_executor_node\n(M0609/RG2 단일 제어권)"]
  end

  HMI["cobot2_hmi\n(운영/디버그 GUI)"]
  HW["로봇/그리퍼 드라이버 또는 cobot2_sim\n(/dsr01/*, /onrobot/*)"]

  V_EXT --> VG
  G_EXT --> GA
  VG -->|"/voice/events\n(VoiceEvent)"| ORCH
  GA -->|"/cobot2/scene_state\n/cobot2/gaze_selection"| ORCH
  ORCH -->|"/cobot2/estimate_grasp"| PERC
  ORCH -->|"/cobot2/execute_task"| CTRL
  HMI -->|"/cobot2/execute_task\n/cobot2/manual_move\n/cobot2/emergency_stop"| CTRL
  HMI -->|"/cobot2/estimate_grasp"| PERC
  CTRL --> HW
```

### 4계층 책임 분리
| 계층 | 허용 의존성 | 책임 | 금지 사항 |
| :--- | :--- | :--- | :--- |
| **순수 Python 도메인** (`voice_parser.py`, `scene_cache.py`, `orchestrator_fsm.py`, `grasp_selector.py` 등) | 표준 라이브러리, NumPy/SciPy/OpenCV | 파싱, 기하 계산, 상태 전이, 안전 판정 | `rclpy`, GUI, `json`(어댑터 제외) |
| **경계 어댑터** (`boundary_adapters.py`, `gaze_scene_adapter_node.py`) | `rclpy`, `cobot2_msgs`, `json` | 외부 프로토타입 JSON → REP-103 SI 정식 타입 번역 및 비정상 입력 차단 | 태스크 정책, 로봇 이동 명령 |
| **Core ROS 2 노드** (`task_orchestrator_node`, `grasp_estimator_node`, `task_executor_node`) | `rclpy`, `cobot2_msgs`, 표준 ROS 메시지 | 토픽/서비스/액션 조정, 단일 제어권 집행, 진단 상태 발행 | GUI 위젯 결합, JSON 문자열 파싱, 비표준 IPC |
| **GUI / 시뮬** (`cobot2_hmi`, `cobot2_sim`) | `rclpy`, `cobot2_msgs`, Tkinter / Gazebo | 시각화·사용자 조작 요청 / 물리·센서 시뮬레이션 | Core 도메인 로직 내장, 하드웨어 드라이버 직결 |

### 금지되는 비표준 결합
1. 동일 모듈의 복수 브랜치/폴더 중복 복제 (`gaze_robot/` 다중 사본 등)
2. GUI·음성·시선·사진 처리를 단일 프로세스에 강결합
3. `/dev/shm/*.npy` 등 임시 파일 폴링 IPC
4. 사용자 홈 절대경로(`/home/...`), 타 워크스페이스 `.venv` 하드코딩, 셸 `subprocess` 교차 호출
5. `cobot2_control` 외부에서의 로봇·그리퍼 직접 이동 명령

---

## 2. 단위 · 좌표계 · 파라미터 규약

- **REP-103 SI 단위**: 정식 `cobot2_msgs` 내부의 모든 물리량은 **미터(`m`), 라디안(`rad`), 초(`s`), 뉴턴(`N`)**을 사용합니다.
  - 레거시 JSON(`mm`, `deg`, `ns`) 변환은 **반드시 경계 어댑터에서만** 수행합니다.
- **좌표계**:
  - 기본 월드 좌표계: `base_link`
  - `GraspTarget.grasp_pose` 방향 규약: `+Z` = 접근 방향(손가락 끝 방향), `+Y` = 그리퍼 닫힘 축, `+X = Y × Z`
  - Doosan ZYZ 각도(`mm`, `deg`) 변환은 `cobot2_control` 하드웨어 어댑터 경계 내부로 한정합니다.
- **단일 원본 파라미터 원칙 (`<= 0.0` 의미)**:
  - `TaskGoalSpec`의 `grip_force_n`, `speed_m_s`, `safety_max_force_n`, `grip_depth_m`가 `0.0` 이하로 전달되면 **`task_executor_node`의 런타임 Dynamic Parameters**를 따릅니다.
  - 상위 노드(`task_orchestrator_node`, `cobot2_hmi`)는 명시적 오버라이드 의도가 없을 때 숨은 기본값 대신 `0.0`을 전송합니다.

---

## 3. 정식 `cobot2_msgs` 인터페이스 명세

### 3.1 메시지 (Messages)
| 메시지 | 대표 토픽 | 발행 → 구독 | 핵심 필드 및 의미 |
| :--- | :--- | :--- | :--- |
| `VoiceEvent.msg` | `/voice/events` | `voice_gateway_node` → `task_orchestrator_node` | `utterance_id`, `seq`, `kind`(`OBJECT=1`, `COMMAND=2`, `KEYWORD=3`, `END=4`, `CONTROL=5`), `is_deictic`, `role`, `canonical`, `raw_text`, `source` |
| `SceneObject.msg` | *(내포 타입)* | `SceneState.objects[]` | `id`, `label`, `position_m`, `width_m`, `length_m`, `height_m`, `yaw_rad`, `age_s`, `stale`, `near_cable`, `at_edge` |
| `SceneState.msg` | `/cobot2/scene_state` | `table_scene_node`(`cobot2_gaze`) 또는 전환용 `gaze_scene_adapter_node` → `task_orchestrator_node` | `arm_moving`, `seen_ratio`, `source`, `problem`, `objects[]` |
| `GazeSelection.msg` | `/cobot2/gaze_selection` | `gaze_node`(`cobot2_gaze`) 또는 전환용 `gaze_scene_adapter_node` → `task_orchestrator_node` | `confirmed`, `object_id`, `label`, `source`, `point_m`, `has_pixel`, `u`, `v`, `image_width`, `image_height`, `in_view`, `arm_moving`, `problem` |
| `GazeRequest.msg` | `/cobot2/gaze_request` | `voice_gateway_node`(`gaze_dialog`) → `gaze_node`(`voice`) | `action`(`LOOK`, `YES`, `NUMBER`, `DIRECTION`, `CANCEL`, `STOP`, `KEEP`, `HOME`, `OPEN`), `heard`(말하기 시작한 시각), `number`, `direction` |
| `GazeStatus.msg` | `/cobot2/gaze_status` | `gaze_node`(`voice`) → `voice_gateway_node`(`gaze_dialog`), `gaze_app`(말 안내) | `stage`(`idle` / `moving` / `masking` / `ask` / `cut` / `stopped` / `keyboard` 등), `number`, `count`, `problem`, `result_id`, `result` |
| `GazeView.msg` | `/cobot2/gaze_view` | `gaze_node` → `gaze_app` | 앱이 그릴 지금 시선, 보는 물건, 로봇 상태, 안내 글. **보여 주기 전용** (행동은 `/cobot2/gaze_selection`으로만) |
| `GazeInput.msg` | `/cobot2/gaze_input` | `gaze_app` → `gaze_node`, `collect_node` | 앱의 키, 클릭, 로봇 정지. `move_robot`이면 로봇이 움직일 수 있음. 0.2초마다 오는 `ALIVE`가 끊기면 로봇을 멈추고 끝냄 |
| `sensor_msgs/CompressedImage` | `/cobot2/gaze_picture/compressed` | `gaze_node`, `collect_node` → `gaze_app` | 앱에 보여 줄 질문·렌즈 보정·정확도 검사·학습 안내 그림 (`frame_id` = 그림 이름). 웹캠 사진(얼굴)은 보내지 않음 |
| `sensor_msgs/CompressedImage` | `/cobot2/gaze_webcam/compressed` | `gaze_node` → `gaze_app` | 시선 화살표를 그린 작은 웹캠 그림(480 px, 많아야 초당 10장). **얼굴이 나오므로 받는 앱이 있을 때만 보내고, 저장하거나 녹화하지 않음** |
| `VoiceStatus.msg` | `/cobot2/voice_status` | `voice_gateway_node` → `voice_window`(`cobot2_hmi`), `gaze_app` | `state`, `speaking`, `bars[]`, `live_text`, `question`(보내기 전에 한 번 더 묻는 명령: `press` / `pick`). 보는 창이 있을 때만 보냄 |
| `VoiceSentence.msg` | `/cobot2/voice_sentence` | `voice_gateway_node` → `voice_window`(`cobot2_hmi`), `gaze_app` | `id`, `text`, `source`, `status`, `receivers`, `events[]`, `error`. **표시 전용**이며 동작은 `/voice/events`로만 함 |
| `OrchestratorState.msg` | `/cobot2/orchestrator_state` | `task_orchestrator_node` → HMI/모니터 | `state`(`WATCHING_IDLE` / `PRE_CHECK` / `EXECUTING` / `RETRY` / `NEED_OPERATOR`), `active_task_id`, `active_utterance_id`, `last_action`, `last_error_code`, `retry_count`, `scene_object_count`, `has_gaze_selection`, `executor_busy`, `holding_object` |
| `GraspTarget.msg` | `/cobot2/primary_target` | `grasp_estimator_node` → HMI/실행기 | `grasp_ok`, `name`, `source`, `grasp_pose`, `approach_distance_m`, `width_m`, `height_m`, `clearance_width_m`, `score`, `recommended_force_n` |
| `TaskGoalSpec.msg` | *(내포 타입)* | `ExecuteTask.Goal` | `task_id`, `action`, `target`, `secondary_target`, `destination_zone`(`PLACE_HELD`는 `origin`도 받음), `destination_pose`, `release_mode`(`hybrid` / `force_pull` / `confirm` / `immediate`), `enable_closed_loop_refine` |
| `ArmTelemetry.msg` | `/cobot2/telemetry` | `task_executor_node` → HMI/오케스트레이터 | `busy`, `active_task_id`, `active_phase`, `holding_object`, `environment`, `tcp_pose`, `joint_positions_deg`, `external_wrench`, `gripper_width_m`, `telemetry_source`, `rt_hz` |
| `ButtonEvent.msg` | `/sim/button_event` | `cobot2_sim` → 모니터/테스트 | `name`, `pressed`, `displacement_m` |

- **`GazeSelection` 발행 규칙 (`gaze_node`)**: 사용자가 확정한 순간 `source="gaze_confirmed"`로 한 번, 그 뒤 `60 s` 동안 손목 카메라 화면에서의 위치를 `source="gaze_pixel"`로 초당 5번 보냅니다. 확정하지 않은 시선은 보내지 않습니다.
- **`gaze_node`의 로봇 이동 (`move_robot:=true`)**: `/cobot2/manual_move`의 `move_joints`와, 시선 보정 자세에서 돌아오는 길이 막혔을 때의 직선 이동 `jog`(`base_link`, 많아야 150 mm)만 요청하고(둘 다 `force_guard=true`), 정지는 `/cobot2/emergency_stop`과 Goal 취소를 이동이 끝날 때까지 되풀이합니다. 실행기가 `busy`이거나 물건을 잡고 있으면 요청하지 않습니다. 확정 결과는 기다리는 자세로 돌아온 뒤에 발행하고, 사용자가 돌아오는 이동을 멈췄으면 발행하지 않습니다.
- **시선 대화 (`gaze_dialog:=true` + `voice:=true`, 둘 다 기본 꺼짐)**: 사람의 말은 음성 노드가 해석하고, `gaze_node`에는 키보드와 같은 일을 하는 요청만 보냅니다. 물건에 시킨 명령은 `GazeStatus.result="confirmed"`를 받은 뒤에만 `/voice/events`로 나가므로 항상 `GazeSelection`이 먼저 나옵니다. 취소, 정지, 실패면 명령을 버립니다.
- **`gaze_app`의 '로봇 정지'**: 음성 칸의 버튼은 `voice_window`처럼 `/cobot2/emergency_stop`만 부릅니다. `ExecuteTask` 작업도 멈춥니다. 앱은 이동을 직접 요청하지 않습니다.
- **`GazeRequest.STOP`은 비상 정지가 아닙니다**: `gaze_node`가 시킨 카메라 이동만 멈춥니다(`gaze_node`가 `/cobot2/emergency_stop` 호출). `ExecuteTask` 작업에는 영향이 없습니다. `2 s` 넘은 요청은 버리지만 `STOP`은 늦어도 처리합니다. 두 노드를 다른 PC에서 켜면 시계를 맞춰야 합니다.
- **한 번 더 묻는 명령 (`gaze_dialog:=true`)**: "눌러줘"(`PRESS`)와 "집어줘"(`PICK_HOLD`)는 "정말로 …?"에 "응"이라고 해야 `/voice/events`로 나갑니다. 마이크, `/voice/submit_utterance`, 글 토픽 모두 같습니다. 이미 나뉘어 들어오는 `/voice/keyword`는 묻지 않습니다.
- **집은 다음 묻기 (`PICK_HOLD` → `PLACE_HELD`, 제안. 팀 합의 전)**: `PICK_HOLD`가 끝나면 오케스트레이터가 관찰 자세로 보내고 `WATCHING_IDLE` + `holding_object=true`가 됩니다. 이때만 `PLACE_HELD`를 받고, 다른 명령은 `HOLDING_OBJECT`로 거절하되 `WATCHING_IDLE`에 머뭅니다. 이상이 생겨 들고 있는 상태(Fail-Hold)는 전처럼 `NEED_OPERATOR`입니다. 음성 노드는 `/cobot2/orchestrator_state`를 보고 어디에 놓을지 묻습니다. 답이 없으면 계속 들고 30초마다 다시 묻고, 스스로 내려놓지 않습니다.
- **`PLACE_HELD`의 목적지**: `VoiceEvent`의 `destination` 키워드가 `gaze_point`(확정한 점), `origin`(집었던 자리), 구역 이름 중 하나여야 합니다. 없으면 `NO_DESTINATION`입니다. 점은 `GazeSelection.role="destination"`으로 **한 번만** 오고, 오케스트레이터가 30초 안에 한 번만 씁니다. 실행기는 잡은 방향과 높이를 그대로 쓰며, 작업대 위가 아니거나 팔이 닿지 않으면 **움직이기 전에** `PLACE_REJECTED`로 거절합니다(계속 들고 있음). 폭이 5 mm 넘게 줄었으면 `OBJECT_LOST`입니다.
- **`GazeRequest.LOOK_PLACE`**: 로봇이 물건을 든 동안 쓰며 **로봇을 움직이지 않습니다.** 지금 자리의 사진에서 시선이 테이블과 만나는 점을 `GazeStatus.stage="point"`로 묻습니다. `DIRECTION`은 점을 3 cm 옮깁니다. 점 둘레 8 cm가 보이고 비어 있어야 `YES`를 받습니다.
- **`GazeRequest.OPEN` ("헬로 로키")과 `SETUP_*`**: 시선 화면이 꺼져 있을 때 `gaze_app`이 받아, 먼저 설정할 것이 있는지 묻습니다. 묻는 동안 `gaze_app`이 `GazeStatus.stage="setup"`을 0.5초마다 보내고(시선 노드가 꺼져 있을 때만), 음성 노드가 물음을 말하고 답을 `SETUP_MAP`(테이블·벽 스캔), `SETUP_GAZE`(시선 보정), `SETUP_SKIP`(시작)으로 보냅니다. 앞의 둘은 화면의 안전 확인을 거쳐야 로봇이 움직입니다. `SETUP_SKIP`은 `gaze_node`를 `start:=wait`로 켜며, **3초 동안 알린 뒤 대기 자세로 이동을 요청합니다**(스페이스, Esc, `STOP`으로 막을 수 있음. 앱 설정이 '로봇 안 움직임'이면 이동 없음). 묻지 않은 답과 2초 지난 답은 버립니다.
- **표준 메시지 토픽 `/cobot2/table_view/compressed`** (`sensor_msgs/CompressedImage`, `table_scene_node` → `gaze_app`): 위에서 본 테이블 사진. PNG `bgra8`이며 네 번째 채널은 최신 정도(`0` 본 적 없음, `128` 예전 모습, `255` 지금 모습)입니다. 화면 표시용이라 구독자가 있을 때만 보냅니다.
- **표준 메시지 토픽 `/cobot2/scan_view/compressed`** (`sensor_msgs/CompressedImage`, `scan_node` → `gaze_app`): 웹캠 위치를 맞추는 동안의 두 카메라 화면. **얼굴이 나오므로 저장하거나 녹화하지 않습니다.**
- **동시 실행 금지**: 정식 노드와 기존 외부 시선 프로그램(+`gaze_scene_adapter_node`)을 함께 켜면 같은 토픽에 둘이 발행하므로 하나만 켭니다.

- **`SubmitUtterance`와 시선 대화**: `gaze_dialog`가 켜져 있으면 CLI 문장도 시선 대화가 먼저 받습니다. 대화가 받은 문장은 `accepted=true`, `event_count=0`입니다.

### 3.2 서비스 (Services)
| 서비스 | 이름 | 제공 노드 | 용도 |
| :--- | :--- | :--- | :--- |
| `SubmitUtterance.srv` | `/voice/submit_utterance` | `voice_gateway_node` | 마이크 부재 시 문장 주입용 입력 포트 (`text`, `source` → `accepted`, `utterance_id`, `event_count`, `summary`, `message`) |
| `std_srvs/SetBool` | `/cobot2/voice_listen` | `voice_gateway_node` | 음성 창과 앱의 말하기(`true`), 멈추기(`false`) 버튼. 시선 대화로 마이크를 듣고 있을 때만 `success=true` |
| `EstimateGrasp.srv` | `/cobot2/estimate_grasp` | `grasp_estimator_node` | `click` / `drag` / `manual_target` / `remote_seg` / `clear` 기반 6-DoF 파지점 추정 |
| `RefineGrasp.srv` | `/cobot2/refine_grasp` | `grasp_estimator_node` | 2-Step 근접 재관측 (실기 기본 `enable_closed_loop_refine: false`) |
| `QueryPoint3D.srv` | `/cobot2/query_point_3d` | `grasp_estimator_node` | 이미지 픽셀 `(u, v)` → `base_link` / 카메라 좌표계 3D 역투영 |
| `std_srvs/Trigger` | `/cobot2/emergency_stop` | `task_executor_node` | 진행 중인 Action·복구 서비스 종류와 무관한 직통 비상 정지 (Fail-Hold 유지) |
| `std_srvs/Trigger` | `/cobot2/orchestrator/reset` | `task_orchestrator_node` | `NEED_OPERATOR` → `WATCHING_IDLE` 수동 복귀 및 대기 버퍼 초기화 |

### 3.3 액션 (Actions)
| 액션 | 이름 | 제공 노드 | 용도 |
| :--- | :--- | :--- | :--- |
| `ExecuteTask.action` | `/cobot2/execute_task` | `task_executor_node` | 9개 태스크(`HANDOVER`, `PLACE_AT`, `PLACE_ON_OBJECT`, `TIDY`, `RETURN_LOOKOUT`, `PRESS`, `PUSH_SLIDE`, `PICK_HOLD`, `PLACE_HELD`) 실행 |
| `ManualMove.action` | `/cobot2/manual_move` | `task_executor_node` | `jog`, `move_pose`, `move_above_point`, `move_joints`, `jog_joint`, `move_gripper`, `lookout` 수동 제어 |
| `SegmentAll.action` | `/cobot2/segment_all` | `segment_action_server_node` | 스냅샷 한 장의 물체 후보 마스크 전체 반환 (시선 대상 선택용, 거르기·순위는 요청자 책임) |
| `RunScan.action` | `/cobot2/run_scan` | `scan_node`(`cobot2_gaze`) | 테이블·벽·웹캠 위치 스캔 (`job`: `CHECK`, `SCAN`, `HOME`, `WEBCAM`, `CABLES`, 못 본 곳 더 찍기 `CHECK_GAPS`·`GAPS`). 이동은 `ManualMove`로만 함. 취소하거나 부른 쪽이 사라지면 그 자리에 멈추고, 스스로 다시 움직이지 않음 |
| `SegmentAtPixel.action` | `/cobot2/segment_at_pixel` | `segment_action_server_node` | 단발성 원격 세그멘테이션 (스냅샷 우선, Goal ID 1:1 정합, `Cancel`·단계별 `Feedback` 지원) |

### 3.4 `SegmentAtPixel.action` 계약 설계 근거 (스냅샷 우선)
기존 `grasp_estimator_node` ↔ `universal_seg_tools` 사이의 `/seg/target_uv` ↔ `/seg/target_cloud` 비동기 토픽 쌍은 `request_id`가 없어 지연 도착 경합이 발생합니다. 이를 대체하기 위해 정식 `SegmentAtPixel.action`을 채택했으며, 별도의 `use_latest_frame` 플래그 없이 **스냅샷 우선(Snapshot-First)** 규칙으로 단순화했습니다.

- **기본 원칙 (`rgb.data` 포함)**: 요청자(`grasp_estimator_node` 등)가 클릭/시선 확정 시점의 정확한 `(rgb, depth, camera_info)` 스냅샷을 Goal에 담아 전달합니다. 로봇이 이동 중이거나 호스트 간 시계 오차가 존재하더라도 `(u, v)`와 픽셀·점군의 1:1 정합이 보장됩니다.
- **폴백 규칙 (`rgb.data` 비어 있음)**: CLI 수동 호출 등 요청자가 스냅샷을 생략한 경우에만 서버가 구독 중인 최신 동기 RGB-D 캐시를 사용합니다. 단, 2PC Wi-Fi 환경에서 무압축 카메라 스트림의 상시 유입으로 Action 전송 지연이 폭증하는 것을 막기 위해 `segment_action_server_node`의 **`subscribe_latest_topics` 파라미터 기본값은 `false`(스냅샷 전용)**이며, 캐시 폴백이 필요할 때만 `true`로 켭니다.
- **동시성 및 취소 보장**: `SegmentActionServerNode`는 `ReentrantCallbackGroup`을 사용해 추론 도중에도 `cancel_callback`을 즉시 처리하며, 내부 추론 백엔드는 `_infer_lock`으로 직렬화해 GPU 경합을 차단합니다. 클라이언트(`grasp_estimator_node`)는 타임아웃 시 `cancel_goal_async()`를 보내고 기존 `primary_target`을 덮어쓰지 않습니다.

```text
# Goal
std_msgs/Header header              # 대상 이미지 기준 시각 및 camera_optical_frame
string mode                         # point_prompt | auto_mask_nearest
int32 u                             # 클릭/시선 픽셀 X
int32 v                             # 클릭/시선 픽셀 Y
string class_hint                   # 선택: 오픈 어휘 프롬프트(예: "cup")
sensor_msgs/Image rgb               # 선택: 스냅샷 RGB (비어 있으면 서버 최신 프레임 사용)
sensor_msgs/Image depth             # 선택: 정렬 깊이(16UC1 mm / 32FC1 m)
sensor_msgs/CameraInfo camera_info  # 선택: 카메라 내부 파라미터
---
# Result
bool success
string error_code                   # "" | NO_FRAME | TARGET_NOT_FOUND | BACKEND_ERROR | TIMEOUT | CANCELED
string message
string label                        # 분리된 물체 이름
float32 score                       # 신뢰도(0.0~1.0)
sensor_msgs/Image mask              # MONO8 이진 마스크(255=대상, 0=배경)
sensor_msgs/PointCloud2 target_cloud  # optical frame [m] 대상 점군
---
# Feedback
string stage                        # ENCODING | SEGMENTING | BACKPROJECTING
float32 elapsed_s
```

- **향후 확장 관계**: Stage B/C(시선 추종·음성 스트리밍)에서는 위 단발성 계약을 유지하고, 실시간 상시 관찰이 필요한 경우에만 경량 모델(`YOLOE` 등) 기반 **연속 스트림 캐시 조회**(`/seg/detections_3d` `header.stamp` 신선도 기반)를 별도 경로로 추가합니다.
- **레거시 `auto` 토픽-RPC 경계**: `mode == "remote_seg"`(또는 노드 파라미터 `perception_mode=remote_seg`)는 정식 `SegmentAtPixel.action`만 사용합니다. 기존 `/seg/target_uv` 자동 포워딩은 `perception_mode=auto` 하위 호환용으로만 남아 있으며 팀 마이그레이션 완료 후 제거 대상입니다.

### 3.5 `SegmentAll.action` 계약 (사진 속 물체 후보 전체)
시선으로 고른 곳의 물체를 번호로 되물을 때는 한 점의 물체 하나가 아니라 **사진 속 후보 전체**가 필요합니다. 요청자마다 SAM 2를 따로 띄우면 GPU 메모리가 부족하므로 `segment_action_server_node` 한 곳에서 함께 처리합니다.

- **입력은 RGB 스냅샷 필수**: `rgb.data`가 비어 있으면 최신 프레임으로 대신하지 않고 `NO_FRAME`으로 거절합니다.
- **서버는 나누기만 담당**: 크기·깊이로 거르기, 시선과 가까운 순서, 번호는 요청자가 정합니다. 마스크 순서에는 의미가 없습니다.
- **마스크는 PNG**: 조각이 수십 개라 무압축 대신 `CompressedImage`(mono8, `255`=조각)로 보냅니다. 크기는 입력 `rgb`와 같습니다.
- **추론은 `SegmentAtPixel`과 같은 락으로 차례대로** 처리합니다. 기다리는 중과 추론 전후에 `Cancel`을 확인하며, SAM 2가 계산 중일 때는 그 계산이 끝난 뒤 `CANCELED`로 끝납니다.
- **백엔드**: `sam2`, `mock`이 지원하며 `yoloe`는 `BACKEND_ERROR`를 돌려줍니다.
- **SAM 2의 GPU 사용**: 추론할 때만 모델을 GPU에 올리고 끝나면 내려, 같은 GPU를 쓰는 시선 추적과 나눠 씁니다. 메모리가 부족하면 최대 `2.5 s` 기다린 뒤 `BACKEND_ERROR`로 끝납니다.

---

## 4. 음성 이벤트 모델 설계 근거

1. **파싱 위치는 음성 노드 내부, 출력은 순서 보존 토픽**:
   - 파싱 로직(`voice_parser.py`)을 원격 서비스로 분리하지 않고 헤드리스 음성 노드(`voice_gateway_node`) 내부에 배치합니다.
   - 마이크(STT/Vosk), `/voice/text_input`, CLI 입력 서비스(`SubmitUtterance.srv`)는 모두 **동일한 내부 파싱 → `/voice/events` 발행 경로**를 통과합니다.
   - `SubmitUtterance.srv`는 파싱 서버가 아니라, fire-and-forget 토픽만으로 확인하기 어려운 접수 여부·`utterance_id`·발행 요약을 CLI에 즉시 돌려주기 위한 대체 입력 포트입니다.
2. **`KIND_OBJECT` + `is_deictic=True` 채택 이유 (`KIND_THIS` 미분리)**:
   - 지시어(`"이거/그거/저거"`)와 직접 물체명(`"사과/망치"`)은 모두 상위 계층에서 **대상 슬롯(`role="target"`)**을 채웁니다.
   - 두 경우의 차이는 해석 전략(`is_deictic=True` → 시선 기반 조회, `False` → 씬 라벨 조회) 하나뿐이므로, `KIND_OBJECT` 단일 범주로 통일하면 오케스트레이터·향후 Behavior Tree·로깅 분기가 단순해집니다.
   - 기존 `/voice/this` 토픽과의 호환성은 `voice_gateway_node` 경계 어댑터에서 번역해 해결합니다.
3. **`KIND_END.raw_text`에 전체 문장 보존**:
   - 개별 토큰 이벤트(`OBJECT`, `COMMAND`, `KEYWORD`)의 `raw_text`는 표면 조각을 담고, 문장 종료 마커(`KIND_END`)의 `raw_text`는 **확정된 전체 원문**을 담습니다.
   - 별도 `full_text` 필드를 늘리지 않고도 MCAP·디버깅 로그 확인 및 Stage B(`Vosk` 스트리밍 → 최종 STT 확정 대조) 확장이 가능합니다.
4. **세션 제어와 비상 정지 분리**:
   - `"스톱"` 발화는 `KIND_CONTROL` / `canonical="STOP_LISTEN"`(듣기 종료)으로만 발행하며, 로봇 물리 정지는 반드시 `/cobot2/emergency_stop` 서비스로 분리합니다.

---

## 5. 기존 병렬 개발 전환용 임시 경계 어댑터 (통합 완료 후 제거 예정)

이미 작성된 외부 프로토타입 모듈을 재작성 없이 1차 연결하기 위해서만 아래 변환 어댑터를 사용합니다. **신규 개발 모듈은 아래 JSON 토픽 대신 3절의 정식 `cobot2_msgs` 토픽(`/voice/events`, `/cobot2/scene_state`, `/cobot2/gaze_selection`)을 직접 구현합니다.**

| 기존 레거시 토픽 (`std_msgs/String` JSON) | 임시 변환 모듈 | 출력 정식 토픽 | 단위 변환 / 주의 |
| :--- | :--- | :--- | :--- |
| `/table/objects` | `boundary_adapters.py` | `/cobot2/scene_state` | `x, y, height, size` `mm → m`, `angle` `deg → rad`, `t_ns` `ns → stamp` |
| `/gaze/confirmed` | `boundary_adapters.py` | `/cobot2/gaze_selection` | `point` 또는 `base_mm` `mm → m`; `selected=false` 무시 |
| `/gaze/confirmed_pixel` | `boundary_adapters.py` | `/cobot2/gaze_selection` | `point` `mm → m` + `u, v, width, height, in_view, arm_moving`; `arm_moving=true` 시 실행 차단 |
| `/voice/keyword` | `boundary_adapters.py` | `/voice/events` | `objects[] → KIND_OBJECT`, `destinations[] → KIND_KEYWORD` (옵션 `bridge_legacy_keyword_topic`) |

- **제어권 충돌 주의**: 현재 일부 시선/스캔 코드(`robot_look.py`, `scan_sweep.py`)는 `cobot2_control`을 거치지 않고 두산 `dsr_controller2` 이동 서비스(`/dsr01/dsr_controller2/motion/move_joint` 등)를 직접 호출합니다. `task_executor_node`와 동시에 이동 명령을 보내면 제어권 충돌이 발생하므로, 통합 전환 완료 전까지는 로봇 정지(`busy=false`, `arm_moving=false`) 상태 확인을 거쳐야 하며 장기적으로는 `ManualMove`/`ExecuteTask` 단일 제어권으로 통합합니다.
- **QoS 유의**: `/gaze/confirmed` 발행 측이 `TRANSIENT_LOCAL`을 사용할 경우 `gaze_scene_adapter_node` 또는 `orchestrator_stage_a.launch.py`에 `gaze_transient_local:=true`를 지정합니다. 기본값(`RELIABLE + VOLATILE`)은 `VOLATILE` 발행자와 호환됩니다.
- **비정상 입력 방어**: 깨진 JSON, `NaN`/`Inf`, 필수 필드 누락 입력은 예외로 노드를 중단시키지 않고 경고 로그 후 폐기합니다.

---

## 6. 안전 · 실패 전이 규약 (Stage A)

| 상황 | `holding_object` | 전이 상태 | 동작 |
| :--- | :---: | :--- | :--- |
| `SUCCEEDED` | `false` | `EXECUTING` (`RETURN_LOOKOUT`) → `WATCHING_IDLE` | 후속 복귀 완료 전까지 새 명령 차단 |
| `GRASP_MISSED` (1회차) | `false` | `RETRY` → `EXECUTING` | 최대 `max_grasp_missed_retries`(기본 `1`)회 자동 재시도 |
| `GRASP_MISSED` (재시도 초과) | `false` | `NEED_OPERATOR` | 자동 재시도 중단, 수동 확인 대기 |
| `GRASP_MISSED` | `true` | `NEED_OPERATOR` | 낙하 방지를 위해 **재시도 금지**, Fail-Hold 유지 |
| `FORCE_EXCEEDED` / `CANCELED` / `ARM_ERROR` | 무관 | `NEED_OPERATOR` | 즉시 중단 및 수동 해제(`/cobot2/orchestrator/reset`) 대기 |
| `NO_FRESH_GAZE` / `GAZE_ARM_MOVING` | `false` | `WATCHING_IDLE` | 로봇 이동 없이 경고 로그 및 요청 거절 |

---

## 7. 패키지 구조 및 단위 작업 완료 게이트

모든 신규 코드는 `src/<pkg>/` 표준 ROS 2 패키지 구조를 따르며 `package.xml`, `setup.py`/`CMakeLists.txt`, 설정 YAML을 같은 변경에서 동기화합니다.

통합 관련 모든 단위 작업 완료 시 아래 **5대 항목**을 코드·프로세스 기준으로 검토해 보고하고 [closed_loop_orchestrator_plan.md](closed_loop_orchestrator_plan.md)에 기록합니다.

1. **계층 분리**: 순수 Python / 경계 어댑터 / Core ROS 노드 / GUI·시뮬 경계 위반 `0`건
2. **프로세스·제어권 경계**: 노드 단일 책임(SRP), `cobot2_control` 단일 제어권 유지, 비표준 IPC·하드코딩 경로·셸 호출 `0`건
3. **표준 인터페이스 계약**: Core 내부 `cobot2_msgs` 정본 사용, JSON 파싱의 경계 외부 누출 `0`건
4. **패키지·디렉터리 구조**: 표준 레이아웃 준수, 중복 코드·임시 산출물 혼입 `0`건
5. **신규 기술 부채 (`Zero-New-Debt`)**: `docs/known_issues_and_backlog.md` 대비 신규 구조적 부채 `0`건
