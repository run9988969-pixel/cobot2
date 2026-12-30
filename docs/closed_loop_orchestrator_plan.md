# Closed-Loop Orchestrator & Phased Integration Plan

음성(`VoiceProcessing`), 시선·테이블 스캔(`eye_tracking/robot_scan`), 파지 실행(`cobot2_control` · `cobot2_perception`)을 **단일 상위 오케스트레이터(`task_orchestrator_node`)** 위에서 단계적으로 통합·고도화하기 위한 설계 계획서입니다.  
*(정식 메시지·서비스·액션 명세 및 전 작업자 공통 규약은 [interface_contract.md](interface_contract.md) 참조)*

---

## 1. 아키텍처 원칙

- **하위 실행 계층 무손상 유지**: `cobot2_control/task_executor_node` (`ExecuteTask`, `ManualMove`, `/cobot2/emergency_stop`, Fail-Hold)와 `cobot2_perception/grasp_estimator_node` (`EstimateGrasp`)는 원자적 실행·인식 서버로 유지합니다.
- **오케스트레이터가 시선·탐색 동작 방식을 결정**: 시선·테이블 인지 모듈이 로봇을 직접 제어하지 않고, 상위 오케스트레이터가 단계별 모드(Stage A → B → C)에 따라 시선/맵 정보를 조회해 `ExecuteTask`로 위임합니다.
- **경계 어댑터 분리 (임시 격리 → 정식 메시지 수렴)**:
  - 병렬 개발 중 외부 프로토타입 토픽(`/table/objects`, `/gaze/target`, `/gaze/confirmed` JSON 및 `/voice/command`, `/voice/this`, `/voice/keyword`)은 얇은 어댑터 계층에서 내부 정규 타입으로 변환해 소비합니다. JSON 파싱은 경계 어댑터 바깥(Core 로직)으로 누출하지 않습니다.
  - 통합 완료 후 `cobot2_msgs` 정식 메시지(`SceneState.msg`, `SceneObject.msg`, `VoiceEvent.msg`, `RunMission.action`)로 직결되면 임시 어댑터는 제거합니다.
- **음성 노드 내부 파싱 · 토픽 발행 · CLI 입력 포트 분리**:
  - 파싱 로직(지시어 `this`, 명령 `command`, 키워드 `keyword`)은 원격 서비스로 분리하지 않고 **헤드리스 음성 노드 내부 순수 Python 모듈**에 배치합니다.
  - 마이크(STT/Vosk) 또는 텍스트 입력이 들어오면 노드 내부에서 순차 파싱해 순서·문장 식별자(`utterance_id`, `seq`, `stamp`, `kind`, `content`)가 보존되는 타입화된 토픽으로 발행합니다. 이를 통해 Stage A(문장 단위)와 Stage B(`Vosk` 단어·토큰 스트리밍)가 동일한 출력 계약으로 호환됩니다.
  - 마이크 부재 환경에서의 CLI/테스트 주입용 서비스(예: `SubmitUtterance.srv`)는 파싱 서버가 아니라 **음성 노드의 대체 입력 포트**로 동작하며, 요청 문장을 받아 동일한 내부 파싱 → 토픽 발행 경로를 실행하고 접수 여부·`utterance_id`·발행 이벤트 요약만 반환합니다.
- **외부 브랜치 검역(Quarantine) 및 신규 부채 금지 (`Zero-New-Debt`)**:
  - 통합 시 아래 비표준 결합은 그대로 이식하지 않고 표준 ROS 2 경계로 분리한 뒤 반영합니다: ① 동일 모듈의 복수 브랜치/폴더 중복 복제(`gaze_robot/` 다중 사본), ② GUI·음성·시선·사진의 단일 프로세스 강결합, ③ `/dev/shm/*.npy` 등 임시 파일 폴링 IPC, ④ 개인 홈·타 워크스페이스 `.venv` 절대경로 하드코딩 및 셸 `subprocess` 교차 호출, ⑤ `cobot2_control` 외부에서의 로봇 직접 이동 명령.
  - 기존 기술 부채(`docs/known_issues_and_backlog.md`)는 보류할 수 있으나, 통합 과정에서 **신규 구조적 부채나 인터페이스 우회로를 추가하지 않습니다**.
- **동작 단위 분리 (FSM → BT 무손상 전환 대비)**:
  - 시선 조회, 파지 실행, 사후 검증, 복구 분기 등 개별 스킬 호출 로직은 ROS 비의존 순수 Python 함수/클래스로 분리해, Stage A/B의 경량 FSM에서 Stage C 이후 Behavior Tree(`py_trees`)로 전환할 때 재작성 비용을 최소화합니다.

---

## 2. 단계별 통합 및 시선·탐색 진화 계획

### Stage A — 초기 맵 스캔 + 명령 후 시선 확정 통합 (우선 구현 · 통합 검증)
*기존 `eye_tracking/robot_scan` (`live_table.py`, `gaze_live.py`) + `VoiceProcessing` 방식과의 즉시 호환·통합 검증 단계.*

1. **초기 씬 캐시**: 작업대 초기 스캔 결과(`/table/objects`)로 `SceneCache` 초기화.
2. **명령 수신**: `/voice/command` (`MOVE=1 → PLACE_AT`, `PRESS=2 → PRESS`, `BRING=3 → HANDOVER`) + `/voice/this` (같은 문장 `id`로 지시어 매칭) + `/voice/keyword` (도구·목적지) 수신.
3. **대상 확정**: 지시어 포함 시 `/gaze/confirmed` (또는 최신 `/gaze/target`)와 매칭해 대상 객체 좌표 확정 → 필요 시 `/cobot2/estimate_grasp` 호출.
4. **실행 및 복귀**: `ExecuteTask` 호출 (**`enable_closed_loop_refine=False`** 기본) → 완료 후 `RETURN_LOOKOUT`.
5. **안전 경계**: `GRASP_MISSED`만 `holding_object == False` 조건 하에 최대 1회 재시도 허용; `FORCE_EXCEEDED`, `CANCELED`(비상정지), `ARM_ERROR`, `holding_object == True` 실패는 즉시 `NEED_OPERATOR` (Fail-Hold).
6. **통합 테스트 방식**: 먼저 격리 도메인(`local 99`)에서 모의 `/table/objects`, `/gaze/confirmed`, `/voice/*` 발행기로 E2E 계약을 검증한 뒤, 실기에서 각 모듈을 함께 기동해 통합 확인.

### Stage B — 음성 토큰 스트리밍 기반 시선 선점 (`Early Latch`)
*Stage A 파이프라인 위에 지연 시간 개선만 비파괴적으로 추가.*

- **문제**: 문장 단위 STT(1.2 s 무음 + Whisper + LLM)는 발화 종료 후 3~5초가 걸려, 사용자가 *"이거 저기 옮겨줘"* 를 말한 뒤 시선을 읽으면 이미 다른 곳을 보고 있을 가능성이 높음.
- **설계**:
  - `VoiceProcessing` 내부의 로컬 `Vosk` 실시간 부분 텍스트(`live_text.py`)에서 `"이거/그거/저거"` 토큰이 감지되는 **즉시** 경량 시선 선점 이벤트(타임스탬프)를 발행.
  - 오케스트레이터/시선 어댑터는 **그 시점의 시선 후보 스냅샷을 미리 고정(Early Latch)** 해 보관.
  - 실제 로봇 동작 개시는 부정·정정 문장(`"해머 말고 드라이버"`, `"안 옮겨"`) 오작동 방지를 위해 **문장 확정 후** 수행하되, 대상 좌표는 선점해 둔 시선 스냅샷을 사용.

### Stage C — `WATCHING_IDLE` 동적 델타 갱신 + 사후 검증 + 능동 재탐색
*정적 맵 기반에서 일상 보조 로봇용 상시 Closed-Loop로 전환.*

- **`WATCHING_IDLE`**: `RETURN_LOOKOUT` 정지 상태(`ArmTelemetry.busy == False`, 이동 종료 후 `0.5 s` 안정화 이후)에서만 `1~2 Hz`로 `live_table` 또는 경량 3D CC를 돌려 **초기 맵 위에 바뀐 물체(`ADDED`/`MOVED`/`REMOVED`)만 델타 갱신**.
- **`VERIFY_POST_TASK`**: 태스크 완료 후 `LOOKOUT` 복귀 → 신선 1프레임으로 원래 위치 소실·목적지 배치 여부를 사후 판정.
- **다단 재탐색 (`TARGET_LOST` 확장)**: 근거리 깊이 사각지대 제자리 재촬영 대신 ① `MOVED` 벡터 기반 시야 이동 또는 `LOOKOUT` 복귀 재탐색 → ② 미발견 시 `NEED_OPERATOR`.
- **근접 하강 폐루프 (`enable_descent_tracking` 진화)**: 깊이 기반 근접 추적 대신 **RGB 2D 객체 추적·정렬**로 하강 중 XY 보정 슬롯 교체 검토.

---

## 3. 제어 구조 선택: FSM → Behavior Tree (`py_trees`) 전환 기준

| 단계 | 채택 구조 | 근거 |
| :--- | :--- | :--- |
| **Stage A · Stage B** | **경량 FSM (`orchestrator_fsm.py`)** | 상태 5~6개(`WATCHING_IDLE`, `PRE_CHECK`, `EXECUTING`, `VERIFY_POST_TASK`, `RETRY`, `NEED_OPERATOR`)로 선형 흐름이 명확하고 의존성 0으로 빠른 통합·단위 검증 가능. |
| **Stage C 진입 (전환 제안 시점)** | **Behavior Tree (`py_trees`)** | 아래 조건 중 **2개 이상**이 동시에 필요해지는 시점에 BT로 이식:<br>1. `EXECUTING` 도중 타깃 이동·시야 가림·음성 정정에 의한 **실시간 선점(Preemption)** 필요<br>2. 실패 시 **3단계 이상 다단 폴백**(예: RGB 재정렬 → 거리 확보 재관측 → LOOKOUT 재탐색 → 사용자 확인)<br>3. `WATCHING_IDLE` 백그라운드 관찰과 대화/확인 브랜치의 **병렬 평가(`Parallel`)** 필요 |

---

## 4. `RefineGrasp` 예외 처리(향후 실험 검증 과제)

깊이 기반 2-Step(`enable_closed_loop_refine`)은 실기에서 기본 `false`로 유지하며, 추후 근접 보정을 재실험할 때 아래 2가지 가설을 실기/시뮬 테스트로 검증합니다.

1. **`REFINE_IMPLAUSIBLE` 이원화 폴백**:
   - **높이 급증** (예: `+40 mm` 이상): 그리퍼 잔여 물체 또는 손/장애물 가림 가능성이 있으므로 하강 차단 또는 상방 거리 확보 후 재확인.
   - **높이·폭 급감** (예: 깊이 결손으로 `65 → 4 mm` 또는 `65 → 48 mm`): 근거리 스테레오 왜곡 가능성이 높으므로 **초기 Lookout 관측값으로 폴백**하거나 **D435i 최소 유효 거리(`≥ 30~35 cm`) 밖으로 상승 후 재관측**.
2. **`TARGET_LOST` 대응**:
   - `< 28 cm` 하드웨어 깊이 사각지대에서의 제자리 반복 촬영은 효과가 제한적이므로, **RGB 2D 객체 추적·정렬** 또는 **유효 거리 밖 재관측**으로 대체.

---

## 5. 보수적 시뮬레이션 노이즈 · 오차 · 지연 프로파일 (Real-to-Sim 실측 전)

실기 M0609 + RG2 + D435i 캘리브레이션 데이터가 확보되기 전까지는 이상값(`noise=0`, `latency=0`) 대신 아래 보수적(Worst-Case) 파라미터 프로파일을 설정 파일로 주입해 통합 내성을 검증합니다. 실측 데이터 확보 후 피팅 값으로 교체합니다.

| 축 | 현재 Gazebo 기본값 | 보수적 시뮬 권장 범위 | 검증 목적 |
| :--- | :--- | :--- | :--- |
| **D435i Depth** | `near=0.12 m`, `σ=2 mm`, 결측 0% | `near=0.28 m` 컷오프, `σ=4~5 mm`, 경계 드롭아웃 `3~5%`, Hand-Eye 오차 `±4 mm / ±1.5°` | 근거리 사각지대·스테레오 블리드·외삽 오차 내성 |
| **손목 F/T** | 노이즈 `0 N`, 바이어스 `0 N` | 가우시안 `σ=0.5 N` + 저주파 바이어스 `±1.2 N` | `touch_force_n` / `pull_threshold_n` 오탐·미탐 방지 |
| **접촉 마찰** | 테이블 `0.45`, 물체 `1.4~1.6`, 패드 `2.5` | 테이블–물체 `μ=0.22~0.35`, 패드–물체 `μ=0.55~0.85` | 미끄러짐·파지 슬립(`GRASP_MISSED`) 재시도 검증 |
| **지연 (Latency)** | `0 ms` | 제어/RT `50~100 ms`, 원격 세그/SAM 2 `1.0~3.0 s` | 타임아웃·촬영 시각 TF 매칭·동시 명령 경합 검증 |
| **시선 오차** | 없음 | 정적 편향 `1.5°` + 지터 `σ=2.5°` | 후보군 모호성 판정 및 재확인 분기 검증 |

---

## 6. 단위 작업 완료 시 의무 `[아키텍처·구조 검토 보고]` 게이트

통합 관련 모든 단위 작업 종료 시 아래 5개 항목을 실제 코드·프로세스·디렉터리 기준으로 점검해 보고 및 기록합니다.

1. **계층 분리**: 순수 Python 도메인 로직 / ROS 2 노드 어댑터 / GUI(`cobot2_hmi`) / 시뮬레이션(`cobot2_sim`) 간 경계 위반 0건
2. **프로세스·제어권 경계**: 노드 단일 책임(SRP), 로봇·그리퍼 `cobot2_control` 단일 제어권 유지, 비표준 IPC·하드코딩 경로·셸 호출 결합 0건
3. **표준 인터페이스 계약**: Core 내부 `cobot2_msgs` 타입 정본 사용, 외부 JSON 문자열 파싱이 경계 어댑터 외부로 누출되지 않음
4. **패키지·디렉터리 구조**: `src/<pkg>/` 표준 ROS 2 레이아웃 준수, 중복 코드·임시 산출물 혼입 0건, `package.xml`/`setup.py`/설정 파일 동기화 완료
5. **신규 기술 부채 0건 (`Zero-New-Debt`)**: `docs/known_issues_and_backlog.md` 대비 신규 구조적 부채·임시 우회로 추가 없음 확인

---

## 7. 단위 작업 아키텍처 검토 기록

### Unit 1 — Stage A 골격 (`cobot2_msgs` 확장 + `cobot2_orchestrator`, `2026-12-29`)
- **추가 인터페이스 (`cobot2_msgs`)**: `VoiceEvent.msg`, `SceneObject.msg`, `SceneState.msg`, `GazeSelection.msg`, `OrchestratorState.msg`, `SubmitUtterance.srv` (전체 REP-103 SI 단위: `m`, `rad`, `s`).
- **추가 패키지 (`src/cobot2_orchestrator/`)**:
  - 순수 Python 계층 (`rclpy` 미의존): `voice_parser.py`, `boundary_adapters.py`, `scene_cache.py`, `orchestrator_fsm.py`
  - ROS 2 노드 계층 (3개 독립 프로세스): `voice_gateway_node`, `gaze_scene_adapter_node`, `task_orchestrator_node`
  - 배선: `config/orchestrator_stage_a.yaml`, `launch/orchestrator_stage_a.launch.py`, `tests/test_orchestrator_stage_a.py`
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 순수 Python 4모듈 `rclpy` import `0`건 (`test_architecture_layer_separation_and_zero_shortcuts` AST 정적 검증).
  2. **프로세스·제어권 경계**: 통과 — 3개 독립 노드 분리, `task_orchestrator_node`는 `/cobot2/execute_task` 및 `/cobot2/emergency_stop`만 경유(로봇 직접 제어 `0`건), `/dev/shm`·`subprocess`·`/home/`·`co_op_2_ws` 패턴 `0`건. `task_orchestrator_node`는 역할별 `MutuallyExclusiveCallbackGroup` 3분리 + 전용 워커 스레드(`threading.Event` 대기, 콜백 내 `time.sleep` 없음).
  3. **표준 인터페이스 계약**: 통과 — `task_orchestrator_node.py` `json` import `0`건; 외부 JSON(`/table/objects`, `/gaze/confirmed`, `/gaze/confirmed_pixel`, `/voice/keyword`) 파싱은 `boundary_adapters.py`에만 격리. 수치 제약은 `0.0` 전달로 `task_executor_node` Dynamic Parameter 단일 원본 보존.
  4. **패키지·디렉터리 구조**: 통과 — 표준 `ament_python` 레이아웃, `package.xml`/`setup.py`/`setup.cfg`/`CMakeLists.txt` 즉시 동기화, `ros2 pkg executables` 3종 및 런치 인자 4종 스모크 통과.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건. *(향후 정리 메모: `boundary_adapters.py`의 순수 dataclass `SceneObjectData`/`SceneStateData`/`GazeSelectionData`는 실기 통합 전 별도 `models.py`로 분리하면 Core 노드가 어댑터 모듈 이름을 import하지 않아 가독성이 더 개선됨.)*
- **검증 근거**: `tests/test_orchestrator_stage_a.py` `5/5`, `tests/test_canonical_closed_loop.py` + `tests/test_pick_guards.py` `22/22` (총 `27/27` 통과), `runs/orchestrator_stage_a_verify_20261229.json`.

### Unit 2 — 보수적 시뮬 프로파일 & 실측 스캔 기반 Gazebo 월드 (`cobot2_sim`, `2026-12-29`)
- **추가·변경 파일**:
  - `src/cobot2_sim/config/sim_noise_conservative.yaml`: Real-to-Sim 실측 전 보수적 파라미터 단일 원본 (`depth_near=0.28 m`, `σ=5 mm`, `rg2_pad_mu=0.75`, `table_mu=0.28`, `object_mu=0.65`, `ft_noise=0.5 N`, `ft_bias=[0.6,-0.5,0.8] N`, `ft_latency=0.06 s`, 가상 시선 참조값 `1.5° + σ=2.5°`).
  - `src/cobot2_sim/urdf/m0609_rg2_camera_gz.urdf.xacro`: `depth_near_m`, `depth_noise_stddev`, `rg2_pad_mu` `xacro:arg` 외부화(기본값 `ideal` 유지).
  - `src/cobot2_sim/cobot2_sim/gz_ft_and_button_bridge.py`: `ft_noise_stddev_n`, `ft_bias_n`, `ft_latency_s` 파라미터 및 FIFO 지연 큐 추가(기본값 `0.0`).
  - `src/cobot2_sim/cobot2_sim/build_scan_world.py`: `workspace.json`·`live_table_setup.npz`·`live_table_clutter.npz` → Gazebo SDF 1.9 변환기 (`setup.py` `console_scripts` 등록).
  - `src/cobot2_sim/worlds/cobot2_real_scan_conservative.sdf`: 실측 작업대·뒷벽(`x=0.927 m`)·좌측 서랍·케이블 클러스터 `6`개·일상 물체 `4`종·웹캠 기준 마커 포함 (`table_z=0.0295 m`, `mu=0.28/0.65`).
  - `src/cobot2_sim/launch/cobot2_gazebo.launch.py`: `sim_profile` (`ideal | conservative`) 및 `floor_z_m` 인자 추가.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `build_scan_world.py`는 순수 Python/NumPy/OpenCV 오프라인 변환기(`rclpy` 미의존), 노이즈·지연 주입은 `cobot2_sim` 브리지 노드 내부에 국한.
  2. **프로세스·제어권 경계**: 통과 — 로봇 제어 경로 무변경, 외부 스캔 데이터는 CLI 인자로 주입(하드코딩 경로 `0`건, 바이너리 `.npz` 미커밋).
  3. **표준 인터페이스 계약**: 통과 — REP-103 SI(`m`, `rad`, `s`, `N`) 준수, `sim_noise_conservative.yaml` 단일 원본으로 `gz_ft_and_button_bridge` 파라미터 로드(타입 불일치 방지).
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_sim/` 표준 `ament_python` 레이아웃, `setup.py` 동기화 완료.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건. *(Gazebo GUI/헤드리스 실제 물리 스모크는 다음 E2E 통합 단계에서 수행 예정.)*
- **검증 근거**: `colcon build --packages-select cobot2_sim`, `build_scan_world` 생성(모델 `15`종) 및 XML/YAML 계약 검증 (`runs/conservative_sim_world_verify_20261229.json`), 런치 인자 스모크 통과.

### Unit 3 — 보수적 Gazebo 실물리 + Stage A 오케스트레이터 풀 E2E 관통 (`2026-12-29`)
- **추가 배선**: `src/cobot2_sim/launch/cobot2_gazebo.launch.py`에 `zones_config` 인자 전달 추가(`zones_real.yaml`과 `cobot2_real_scan_conservative.sdf`의 `floor_z=0.0295 m` 정합 확보).
- **실행 구성**: 헤드리스 Gazebo Harmonic (`sim_profile:=conservative`, `floor_z_m:=0.0295`, `enable_closed_loop_refine:=false`, `zones_real.yaml`, `cobot2_real_scan_conservative.sdf`) + `orchestrator_stage_a.launch.py`.
- **실측 결과**:
  - 보수적 F/T 실측(`400`샘플): `mean=[0.618, -0.518, 0.787] N`, `std=[0.524, 0.492, 0.495] N` (YAML 설정과 정합)
  - GT 미사용 RGB 검출 `cup` 픽셀 `(411, 227)` → `/gaze/confirmed_pixel` → `gaze_scene_adapter_node` → `task_orchestrator_node`
  - `/voice/submit_utterance` (`"이거 가져다 줘"`) → `object(this):THIS -> command:HANDOVER -> end:END`
  - `grasp_estimator_node`(`rgbd_click_3d_cc_antipodal`): `[0.3771, 0.0792, 0.0968] m` (`cup` 중심 대비 XY 오차 `3.0 mm`), `W=62.3 mm`, `open=84.3 mm`
  - `task_executor_node`: `close_gripper(15.0 N)` → `lift_object(holding_object=true)` → `move_to_handover([480, 0, 340])` → `await_handover_release(hybrid)` → `/cobot2/confirm_handover`(`ExternalSignal(user_confirm)`) → `task_succeeded` → 자동 `RETURN_LOOKOUT` → `WATCHING_IDLE` 복귀
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `gz_sim`·`grasp_estimator`·`task_executor`·`voice_gateway`·`gaze_scene_adapter`·`task_orchestrator` 완전 분리 기동.
  2. **프로세스·제어권 경계**: 통과 — `cobot2_control` 단일 제어권 유지, 오케스트레이터는 `/cobot2/execute_task`만 경유.
  3. **표준 인터페이스 계약**: 통과 — `zones_config` YAML 단일 원본 정합, `cobot2_msgs` 정식 타입 경유 E2E 관통.
  4. **패키지·디렉터리 구조**: 통과 — 검증 스크립트 및 산출물은 모두 미추적 `runs/conservative_gz_e2e/`에 보존.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.
- **검증 근거**: `runs/conservative_gz_e2e/{e2e_summary.json, camera_lookout_rgb.png, camera_gaze_target_mark.png, grasp_overlay.png}`.

### Unit 4 — 2PC 분산 E2E 검증 (원격 GPU 세그멘테이션 + 다회차 물리 시뮬레이션, `2026-12-29`)
- **실행 구성** (`ROS_DOMAIN_ID=44`, `rmw_fastrtps_cpp`, `SUBNET`):
  - GPU 추론 호스트(`NVIDIA GeForce RTX 5070`): `universal_seg_tools/seg_rgbd.launch.py` (`backend:=yoloe`, `model_path:=yoloe-11s-seg-pf.pt`, `device:=cuda:0`, `target_select_mode:=point_uv`)
  - 시뮬레이션·제어 호스트: 헤드리스 Gazebo Harmonic (`sim_profile:=conservative`, `floor_z_m:=0.0295`, `zones_real.yaml`, `perception_mode:=remote_seg`) + `orchestrator_stage_a.launch.py`
- **실측 결과**:
  - 원격 추론: 초기 로드 이후 **`7.3 ~ 47.3 ms`/프레임**, `/seg/detections_3d` `20`프레임 및 `/seg/target_cloud` `6,550 pts` 실제 2PC 송수신 확인 (`remote_seg_overlay.png` 마스크 정합 확인)
  - Cycle 1 (`cup`, `"이거 가져다 줘"`): `[0.3769, 0.0793, 0.0968] m`, `W=61.6 mm` → `HANDOVER`(`hybrid` 수령 확인) → 자동 `RETURN_LOOKOUT` → `WATCHING_IDLE` **성공**
  - Cycle 2 (`bottle`, `"이거 옮겨줘"`): `[0.4472, -0.0357, 0.1125] m`, `W=41.4 mm` → 인양 중 `FORCE_EXCEEDED`(`delta_n=39.4 N > 20.0 N`, `holding_object=true`) → **재시도 없이 즉시 `NEED_OPERATOR`(Fail-Hold) 전환** 확인
- **실제 분산 통합에서 발굴된 후속 개선 과제 3건**:
  1. **비동기 원격 세그 응답 경합**: `grasp_estimator_node`가 `/seg/target_uv`를 비동기로 보내는 동시에 로컬 3D CC 결과를 즉시 반환하므로, 추론·전송 지연 시 `/seg/target_cloud`가 `move_to_pre_grasp` 도중에 늦게 도착 (`cycle2`). → `mode="remote_seg"`에서 요청 ID/타임아웃 기반 동기 대기 또는 실행 중 늦은 결과 폐기 게이트 추가 필요.
  2. **합성 단순 도형 prompt-free 클래스 오라벨**: `yoloe-11s-seg-pf`가 무텍스처 원통/구를 `'stop light'`, `'traffic light'` 등으로 분류. → 시뮬 평가 시 텍스트 프롬프트(`classes:="cup,bottle,remote,apple"`) 또는 텍스처 자산 적용 검토.
  3. **원격 depth 타임스탬프 매칭 여유**: `mask_to_3d_node`에서 간헐적으로 `closest dt = 134 ~ 267 ms > max_depth_dt_s(100 ms)` 경고 발생. → 2PC 분산 환경에서는 `max_depth_dt_s`를 `0.25~0.30 s`로 조정하거나 압축 전송 병행 검토.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — GPU 추론 노드와 시뮬·제어·오케스트레이터가 물리 PC 및 프로세스 단위로 완전 분리.
  2. **프로세스·제어권 경계**: 통과 — `cobot2_control` 단일 제어권 유지, GPU 호스트는 세그 결과 토픽만 발행.
  3. **표준 인터페이스 계약**: 통과 — 표준 ROS 2 `PointStamped` / `PointCloud2` / `Detection3DArray` 및 `cobot2_msgs` 정식 계약으로 2PC 통신 완료.
  4. **패키지·디렉터리 구조**: 통과 — 검증 스크립트·산출물은 모두 미추적 `runs/remote_seg_gz_e2e/`에만 저장.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건. *(코드 미변경; 발굴 과제 3건은 후속 개선 항목으로 기록.)*
- **검증 근거**: `runs/remote_seg_gz_e2e/{summary.json, camera_lookout_rgb.png, remote_seg_overlay.png, grasp_overlay_cycle1_cup_handover.png, grasp_overlay_cycle2_bottle_place.png}`.

### Unit 5 — 정식 `SegmentAtPixel.action` 단발성 원격 세그멘테이션 구현 및 검증 (`2026-12-30`)
- **목적**: Unit 4에서 확인된 비동기 `/seg/target_uv` ↔ `/seg/target_cloud` 토픽-RPC 응답 경합을 임시 `Event` 패치 없이 정식 ROS 2 Action 계약으로 교체.
- **구현 내용**:
  - `cobot2_msgs/action/SegmentAtPixel.action` 추가(`sensor_msgs` 의존성 `CMakeLists.txt`·`package.xml` 동시 반영; `use_latest_frame` 제거, 스냅샷 우선 + 빈 `rgb.data` 시 서버 최신 동기 캐시 폴백).
  - `cobot2_perception/segment_backends.py`: `rclpy` 비의존 순수 Python 추론 백엔드(`mock` / `sam2` / `yoloe`) 및 `backproject_mask_to_cloud_xyz` 분리.
  - `cobot2_perception/segment_action_server_node.py`: 독립 Action 서버 노드(`/cobot2/segment_at_pixel`, `ReentrantCallbackGroup` + `_infer_lock` 직렬화로 추론 중 즉시 `Cancel` 수락 및 백엔드 경합 차단).
  - `cobot2_perception/grasp_estimator_node.py`: 별도 `MutuallyExclusiveCallbackGroup` 기반 `ActionClient` 연동 (`mode="remote_seg"` 및 `perception_mode=remote_seg` 경로에서 스냅샷 전송, 타임아웃 시 `cancel_goal_async()` 호출 및 기존 `primary_target` 미덮어쓰기).
  - `.gitignore`: `.env`, `.env.*` 추가.
- **검증 결과** (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리, `MultiThreadedExecutor(num_threads=6)`, `backend=mock`):
  - `colcon build --symlink-install --packages-select cobot2_msgs cobot2_perception`: 통과 (`18.1 s`)
  - `pytest tests/test_segment_action.py tests/test_orchestrator_stage_a.py tests/test_canonical_closed_loop.py tests/test_pick_guards.py -v`: **`32 passed` (`23.11 s`)**
  - Goal 내 스냅샷 1:1 분할: 피드백 `["ENCODING", "SEGMENTING", "BACKPROJECTING"]`, `1,495 pts`, `median_z_m=0.4`
  - 빈 `rgb.data` 서버 캐시 폴백: `1,495 pts`
  - 지연(`2.0 s`) Cancel 및 후속 Goal 격리: `cancel_error_code="CANCELED"`, `cancel_elapsed_s=0.17 s`, 후속 `next_goal_label="after_cancel"`
  - `GraspEstimatorNode` 종단(`/cobot2/estimate_grasp(mode="remote_seg")`): `source="segment_action:/cobot2/segment_at_pixel"`, `position_m=[0.4, -0.0, 0.15]`, 타임아웃(`1.0 s < 2.0 s`) 후 기존 `primary_target` `"cup"` 보존
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — AST 검사로 `segment_backends.py` 내 `rclpy`·`cobot2_msgs` 미의존 확인; `universal_seg_tools`에 `cobot2_msgs` 의존성 미추가.
  2. **프로세스·제어권 경계**: 통과 — `segment_action_server_node`는 추론·점군 역투영만 수행하고 로봇/그리퍼 제어권 침범 없음.
  3. **표준 인터페이스 계약**: 통과 — `mode="remote_seg"`는 정식 `SegmentAtPixel.action`만 경유하며 Goal ID 기반 1:1 정합·취소·피드백 보장.
  4. **패키지·디렉터리 구조**: 통과 — `cobot2_msgs`·`cobot2_perception` 표준 ROS 2 패키지 내 배치, `CMakeLists.txt`·`package.xml`·`setup.py` 동시 갱신.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건. *(미검증 경계: 실제 RTX 5070 `SAM 2` 추론 + 2PC DDS 전송 지연은 Unit 2에서 검증 예정.)*
- **검증 근거**: `runs/segment_action_unit1_verify_20261230.json`.

### Unit 6 — 2PC 실환경 `SAM 2` `SegmentAtPixel.action` 검증 (`2026-12-30`)
- **실행 구성**: `ROS_DOMAIN_ID=44`, `rmw_fastrtps_cpp`, `SUBNET` (노트북 `192.168.219.108` `wlp2s0` ↔ GPU 호스트 `192.168.219.107` `eno1`, `NVIDIA GeForce RTX 5070`, `sam2.1_s.pt`, `cobot2_isaac/runs/unit2_sam2/run_server.sh`, 입력 `camera_lookout_rgb.png` `640×480`, `cup (411, 227)`, `depth_encoding=16UC1`, `payload=1500.0 KB`)
- **실측 결과**:
  - `point_prompt` (워밍업 후 2회차): **`rtt_s=0.180 s`**, 추론(`SEGMENTING → BACKPROJECTING`) **`0.052 s`**, `mask_px=4,771`, `cloud_points=4,096`, `score=0.9` *(1회차 워밍업 `32FC1` 포함 `rtt_s=0.710 s`, 추론 `0.451 s`)*
  - `auto_mask_nearest`: **`rtt_s=2.025 s`**, 추론 **`1.851 s`**, `mask_px=4,871`, `cloud_points=4,096`, `score=0.9`
  - **결론**: 동일 마스크 정밀도에서 `point_prompt`가 GPU 추론 **35.6배**, 전체 왕복 **11.3배** 빠름. 기본 `remote_seg_timeout_s=4.0 s` 유지 가능.
- **실제 분산 환경에서 확인된 후속 과제**:
  1. GPU 호스트 `FASTRTPS_DEFAULT_PROFILES_FILE`(`/home/jsb/.ros/fastdds_whitelist.xml`)에 구 DHCP IP가 고정되어 `127.0.0.1`에만 바인딩되는 문제 확인(실행 스크립트에서 `unset`으로 격리).
  2. GPU 호스트 UDP 수신 버퍼 기본값(`net.core.rmem_default=212 KB`)이 대용량 `32FC1` 스냅샷(`2.15 MB`) 연속 전송 시 패킷 드롭을 유발 (`16UC1` `1.5 MB` 전환 후 양쪽 모드 연속 통과). 향후 `1280×720` 실기 스냅샷 대응 시 `sysctl` 버퍼 상향 및/또는 압축 전송 옵션 검토 필요.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 코어 코드 미변경, 실행 스크립트·프로브 모두 미추적 `runs/`에 격리.
  2. **프로세스·제어권 경계**: 통과 — GPU 호스트는 `SegmentAtPixel` Action 서버만 기동.
  3. **표준 인터페이스 계약**: 통과 — 정식 `SegmentAtPixel.action` 2PC 통신 검증 완료.
  4. **패키지·디렉터리 구조**: 통과 — 산출물 모두 미추적 `runs/unit2_sam2_2pc/`에 보존.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.
- **검증 근거**: `runs/unit2_sam2_2pc/{summary.json, overlay_point_prompt.png, overlay_auto_mask_nearest.png}`.

### Unit 7 — 선택적 마이크 캡처 · VAD · Whisper STT 연동 (`cobot2_orchestrator`, `2026-12-30`)
- **목적**: 마이크·OpenAI API 키가 없는 환경에서도 기존 CLI(`/voice/submit_utterance`) 경로를 100% 유지하면서, 헤드리스 `voice_gateway_node`에 선택적 실시간 마이크 입력 및 Whisper STT·보조 LLM 정규화 경로를 분리 추가.
- **구현 내용**:
  - `cobot2_orchestrator/voice_audio.py`: `rclpy`·`PyQt5`·`subprocess` 비의존 순수 Python 모듈 (`VoiceAudioConfig`, `EnergyVadSegmenter` pre-roll 포함, `OpenAIWhisperTranscriber`, `OpenAILlmNormalizer`, `MicCaptureWorker` 데몬 스레드). `sounddevice`·`openai`는 활성화 시점에만 지연 import.
  - `cobot2_orchestrator/voice_gateway_node.py`: 기본 비활성(`enable_mic: false`, `enable_llm_fallback: false`) 파라미터 추가. 마이크 전사 결과와 CLI 입력 모두 동일한 `_handle_transcript()`/`parse_utterance()` → `/voice/events` 순서 계약을 공유. LLM 보조 정규화는 규칙 파서에서 `KIND_COMMAND`가 없을 때만 개입하며 출력 문장을 다시 `parse_utterance()`에 통과시켜 이벤트 계약을 우회하지 않음.
  - `config/orchestrator_stage_a.yaml`: 선택적 마이크·STT·LLM 기본값 명시.
  - API 키 보안: 환경변수(`OPENAI_API_KEY`) 런타임 조회만 허용하며 코드·YAML·로그·예외·문서 어디에도 키 값을 저장하지 않음.
- **검증 결과** (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리):
  - `colcon build --symlink-install --packages-select cobot2_orchestrator`: 통과 (`2.18 s`)
  - YAML 스키마 검증(`ros__parameters` 17키): 통과
  - `pytest tests/test_voice_audio.py tests/test_orchestrator_stage_a.py tests/test_segment_action.py tests/test_canonical_closed_loop.py tests/test_pick_guards.py -v`: **`37 passed` (`23.23 s`)**
  - `EnergyVadSegmenter`: 무음 무시, 짧은 충격음(`0.1 s < 0.30 s`) 폐기, `pre-roll` 포함 16-bit mono WAV 방출, `reset()` 후 최대 길이(`1.20 s`) 강제 분할 확인
  - `VoiceGatewayNode`: 기본값에서 `_mic_worker is None`·`_llm_normalizer is None` 확인, `cli_unit3` / `mic_whisper` / `mic_whisper_llm` 3개 입력 경로 모두 동일한 `VoiceEvent` 순서 발행 확인
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — AST 검사로 `voice_audio.py` 내 `rclpy`·`PyQt5`·`subprocess`·하드코딩 경로/키 미포함 확인; GUI 병합 없음.
  2. **프로세스·제어권 경계**: 통과 — `voice_gateway_node`는 `/voice/events` 발행만 담당하며 로봇/그리퍼 제어권 침범 없음.
  3. **표준 인터페이스 계약**: 통과 — 마이크/CLI/LLM 보조 모두 동일한 `cobot2_msgs/VoiceEvent` 순서 계약 준수.
  4. **패키지·디렉터리 구조**: 통과 — `cobot2_orchestrator` 표준 패키지 내 배치, `config/orchestrator_stage_a.yaml` 동기 갱신.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건. *(미검증 경계: 실제 `sounddevice` 마이크 캡처 및 OpenAI Whisper/LLM API 실호출은 `sounddevice` 설치 및 런타임 `OPENAI_API_KEY` 주입 후 별도 확인 필요.)*
- **검증 근거**: `runs/voice_audio_unit3_verify_20261230.json`.

### Unit 8 — `16UC1` 깊이 스냅샷 최적화 및 2PC `SAM 2` + 보수적 헤드리스 Gazebo 전체 E2E 검증 (`2026-12-30`)
- **변경 내용**:
  - `cobot2_perception/grasp_estimator_node.py` (`_build_segment_snapshot_msgs`): 스냅샷 `depth`가 비어 있거나 비압축 `32FC1`일 때 mm 단위 `16UC1`(`2 B/px`)로 직렬화해 2PC Action 전송량을 50% 절감 (`1280×720`: `4.6 MB → ~2.3 MB`, `640×480`: `2.15 MB → 1.50 MB`).
  - `tests/test_segment_action.py`: `32FC1 → 16UC1` 변환 정밀도(`400 mm`) 및 바이트 수 절감 검증 추가.
- **빌드·회귀 검증**:
  - `colcon build --symlink-install --packages-select cobot2_perception`: 통과 (`2.10 s`)
  - `pytest tests/test_segment_action.py tests/test_voice_audio.py tests/test_orchestrator_stage_a.py tests/test_canonical_closed_loop.py tests/test_pick_guards.py -v`: **`37 passed` (`23.47 s`)**
- **2PC 분산 E2E 검증** (`ROS_DOMAIN_ID=44`, `rmw_fastrtps_cpp`, `SUBNET`, `remote_seg_fallback_local=false`, `remote_seg_timeout_s=4.0`):
  - **GPU 호스트**(`192.168.219.107`, `RTX 5070`, `Isaac Sim` 병행 구동 중 `~98%` GPU / 잔여 VRAM 충분): `SegmentActionServerNode(backend=sam2, sam2.1_s.pt, cuda:0)` — 미사용 상시 카메라 구독 비활성화(`rgb_topic:=/unused/rgb` 등)
  - **시뮬레이션 호스트**(`192.168.219.108`): 보수적 헤드리스 Gazebo(`cobot2_real_scan_conservative.sdf`, `floor_z=0.0295 m`, `zones_real.yaml`, `perception_mode=remote_seg`) + `orchestrator_stage_a.launch.py`
  - **결과**: **`success=True`, `used_remote_segment_action=True`, `elapsed=51.75 s`**
    - RGB 검출 `cup (411, 227)` → `/gaze/confirmed_pixel`(`in_view=true`) → `/voice/submit_utterance("이거 가져다 줘")` → `SegmentAtPixel.action`(`16UC1` 스냅샷, **로컬 폴백 없음**) → `pos=[0.3775, 0.083, 0.0975] m`, `W=53.6 mm`, `score=91.5`
    - `APPROACH -> DESCEND -> GRASP -> LIFT(holding=True) -> TRANSPORT -> DELIVER(holding=True)` → `/cobot2/confirm_handover` → `RELEASE -> RETREAT -> IDLE(holding=False)` → `WATCHING_IDLE` 복귀
- **실제 분산 E2E에서 추가 확인된 개선 사항**:
  - `segment_action_server_node`가 스냅샷 우선 모드인데도 `/camera/color/image_raw`·`/camera/aligned_depth_to_color/image_raw`를 상시 구독하면 Gazebo 무압축 스트림이 Wi-Fi를 통해 GPU 호스트(`net.core.rmem_default=212 KB`)로 유입되어 Action RTT가 `0.18 s → 9.2~15.3 s`로 폭증함. → 향후 `subscribe_latest_topics`(기본 `false` 또는 필요 시 `true`) 파라미터화로 상시 구독을 기본 차단하고, GPU 호스트 `sysctl` UDP 수신 버퍼 상향을 병행 권장.
  - *(투명성 명시: 이번 자동 E2E는 음성 노드 입력으로 `/voice/submit_utterance` CLI 서비스를 사용했으며, 실제 마이크 + Whisper STT 전사 경로는 직전 수동 테스트에서 별도 검증 완료.)*
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — Core 계층(`grasp_estimator_node.py`) 변경은 직렬화 경계 최적화에 한정.
  2. **프로세스·제어권 경계**: 통과 — `home-pc`는 `SegmentAtPixel` Action 서버만 수행, 제어권은 `cobot2_control` 단일 유지.
  3. **표준 인터페이스 계약**: 통과 — `remote_seg_fallback_local=false` 상태에서 정식 `SegmentAtPixel.action`만으로 `HANDOVER` 전체 사이클 완주.
  4. **패키지·디렉터리 구조**: 통과 — E2E 스크립트·로그·산출물은 모두 미추적 `runs/unit8_full_2pc_sam2_e2e/`에 보존.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.
- **검증 근거**: `runs/unit8_full_2pc_sam2_e2e/{summary.json, camera_lookout_rgb.png, camera_gaze_target_mark.png, grasp_overlay_cup_handover.png}`.

### Phase 1 — DoF 비의존 공통 인프라·버그 수정 (`2026-12-30`)
- **목적**: 실기 `Before` 베이스라인(`docs/experiments/baseline_before_6dof/report.md`)에서 확인된 4-DoF/6-DoF/학습 기반 공통 결함 5건 해소.
- **구현 내용**:
  1. **HMI 목표 지점 경로 분리 (`cobot2_hmi/camera_panel.py`)**: 좌클릭(`click_mode="dest"`)·우클릭(`_on_right_click`) 모두 `_set_secondary_point()`로 통합해 `EstimateGrasp(SAM 2)` 대신 `/cobot2/query_point_3d` → `send_manual_target(slot="secondary", source="query_point_3d", width_mm=0.0)` 경로 사용.
  2. **단발 세그 오버레이 발행 (`cobot2_perception/grasp_estimator_node.py`)**: `seg_overlay_topic`(기본 `/seg/overlay`) 및 `/compressed` 퍼블리셔 추가, 구독자가 있을 때만 `SegmentAtPixel` 응답 마스크를 스냅샷 RGB에 합성해 발행.
  3. **로컬 지지면 추정 및 박스 충돌 방지 (`grasp_geometry.py`, `grasp_estimator_node.py`, `planners.py`)**:
     - `estimate_local_support_z_m()`: 물체 주변 XY 링(`15~65 mm`) Z 히스토그램(`bin_m=6 mm`) 최빈 평면 중앙값으로 로컬 지지면을 추정해 반투명 뚜껑 하부 노이즈 및 가장자리 바닥 점군에 의한 높이 `H` 과대·과소 추정을 방지.
     - `_backproject_roi_around_mask()`: `SegmentAtPixel` 스냅샷 깊이에서 마스크 주변 ROI를 `base_link` 점군으로 역투영해 `all_roi_base`로 전달.
     - `compute_pick_plan()`: `support_z_mm = max(floor_z, spot[2] - height)`와 `top_z_mm = max(floor_z + height, spot[2])`를 반영해 받침대 위 물체의 `grip_z`·`above_z` 충돌 위험 제거.
  4. **해제·복구 개방 폭 클램핑 (`cobot2_control/executor.py`)**: `_safe_release_width_mm()`로 실측 폭 기준 해제(`place_open`: `actual_w + 30 mm`, `recover_open`: `actual_w + 35 mm`, 상한 `MAX_WIDTH_MM`, 미측정 시 `MAX_WIDTH_MM` 폴백) 적용. `GRASP_MISSED`의 `missed_reopen`은 기존 Wave 1 계약(`>= 100 mm`) 유지.
  5. **IK 도달 가능성 사전 검사 (`cobot2_control/m0609_arm.py`, `executor.py`, `fake_backends.py`)**: `M0609Arm.check_pose_reachable()`(`/dsr01/dsr_controller2/motion/ikin`, 후보 `sol_space=(2, 0)`)를 `APPROACH` 이전(`pick_above`, `pick_grip`)에 호출해 도달 불가 포즈를 `0 mm` 이동 상태에서 `UNREACHABLE_POSE`로 차단.
- **검증 결과** (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리):
  - `colcon build --symlink-install --packages-select cobot2_perception cobot2_control cobot2_hmi`: 통과.
  - `pytest tests/test_phase1_infra.py tests/test_pick_guards.py tests/test_segment_action.py tests/test_wave1_tasks.py -k "not test_ros2_combined_mock_e2e_and_mcap_roundtrip" -v`: **`38 passed, 1 deselected` (`64.39 s`)**. *(참고: `test_ros2_combined_mock_e2e_and_mcap_roundtrip`은 기존 누락 모듈 `test_robot_tasks` import로 미실행.)*
  - 실기 스냅샷(`bag/baseline_before_6dof/{01..04}`) 오프라인 Before/After 비교:
    - `01_banana_on_box`: `support_z=81.82 mm` (링 `1,907` pts), **`H: 116.0 → 35.6 mm`**, **`plan grip_z: 70.5 → 92.0 mm`** (박스 상면 대비 `-11.3 mm` 침범 해소 → `+10.2 mm` 상방).
    - `02_marker_on_floor` / `03_orange_on_floor_handover` / `04_hammer_next_to_driver`: 모두 `support_z=3.60 mm`(바닥), `grip_z=37.5 mm`로 기존 대비 변화 없음.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 순수 기하(`grasp_geometry.py`), 계획(`planners.py`), ROS 2 노드/어댑터(`grasp_estimator_node.py`, `m0609_arm.py`), HMI(`camera_panel.py`) 경계 유지.
  2. **프로세스·제어권 경계**: 통과 — IK 검사·해제 폭 제한 모두 `cobot2_control` 내부 수행, HMI는 `query_point_3d`·`manual_target` 클라이언트만 호출.
  3. **표준 인터페이스 계약**: 통과 — 기존 `cobot2_msgs`(`QueryPoint3D`, `EstimateGrasp`, `SegmentAtPixel`) 및 공식 `/dsr01/dsr_controller2/motion/ikin`, `/seg/overlay` 토픽 사용.
  4. **패키지·디렉터리 구조**: 통과 — 변경은 표준 ROS 2 패키지(`cobot2_perception`, `cobot2_control`, `cobot2_hmi`)와 `tests/test_phase1_infra.py`에 국한; 검증 산출물은 미추적 `runs/phase1_verify/`에 보존.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건. *(이식성 검사 통과: `/home/`, `/dev/shm`, `subprocess`, `sys.path`, `exec`/`eval` 미포함.)*
- **검증 근거**: `runs/phase1_verify/{before_metrics.json, after_metrics.json, 01_banana_on_box_after_support.png, 02_marker_on_floor_after_support.png, 03_orange_on_floor_handover_after_support.png, 04_hammer_next_to_driver_after_support.png}`.

### Phase 1 보강 — HMI 홈/관찰 자세 분리 및 개발/테스트용 티칭 포즈 저장·이동 (`2026-12-30`)
- **구현 내용**:
  - `cobot2_hmi/taught_poses.py`: `rclpy`·GUI 비의존 순수 Python 유틸 (`HOME_JOINTS_DEG=(0,0,90,0,90,0)`, `TaughtPose`, XDG 설정 경로 `~/.config/cobot2/taught_poses.json` 기반 CRUD + 원자적 쓰기 + 손상 JSON 복원).
  - `cobot2_hmi/ros_bridge.py`: 기존 `ManualMove.action`(`command_type="move_joints"`)용 타입 지정 메서드 `send_move_joints()` 추가 (`joint_speed_deg_s=None` 시 `0.0` 전달로 서버 Dynamic Parameter 단일 진실 공급원 유지).
  - `cobot2_hmi/manual_panel.py`: 기존 `"홈/관찰 자세"` 단일 버튼을 `관찰 자세 (LOOKOUT)`과 `홈 자세 [0,0,90,0,90,0]`으로 분리하고, 개발/테스트용 티칭 포즈 저장·선택·이동(`MoveJ`/`MoveL`)·삭제 UI 추가.
- **검증 결과**: `colcon build --symlink-install --packages-select cobot2_hmi` 통과 (`2.36 s`), `pytest tests/test_phase1_infra.py -v` **`6 passed` (`7.00 s`)**.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `taught_poses.py` 순수 Python 분리, ROS 통신은 `ros_bridge.py`에만 집중.
  2. **프로세스·제어권 경계**: 통과 — 로봇 이동은 모두 기존 `ManualMove` Action 경유.
  3. **표준 인터페이스 계약**: 통과 — 신규 JSON 토픽 없이 기존 `ManualMove(command_type="move_joints" | "move_pose" | "lookout")` 재사용.
  4. **패키지·디렉터리 구조**: 통과 — 사용자 저장 티칭 포즈는 XDG 설정 경로에 분리해 저장소 작업 트리 비오염.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건. *(이식성 검사 통과.)*

### 후속 설계 문서
- **Phase 2~4 (6-DoF 다중 후보 파지 · 7-링크 충돌 필터 · NBV · BT/RL 확장)**: [`docs/phase2_6dof_and_nbv_design.md`](phase2_6dof_and_nbv_design.md)

### Phase 2 (Step 2-A) — 순수 Python 6-DoF 다중 후보 선택기 및 7-링크 STL 충돌 필터 (`2026-12-30`)
- **목적**: 기존 4-DoF 상방 수직 파지(`local_antipodal`) 기본값을 100% 유지하면서, 사선·측면 접근과 7-링크 RG2 URDF STL 충돌 검증을 결합한 옵트인 6-DoF 선택기(`local_antipodal_6dof`) 구현.
- **구현 내용**:
  - `cobot2_perception/grasp_6dof_selector.py`: `rclpy`/`torch` 비의존 순수 도메인 모듈. 방식 B(`camera_cone`, 기본)·방식 A(`world_z_cone`)·`hybrid` 접근 방향 생성, TCP 로컬 `[x_orth, y_close, z_appr]` 단면·`grip_dist` 계산, 7-링크 RG2 STL 바닥/박스(`support_collision`) 및 파지·`50 mm` 사전접근 장애물(`obstacle_collision_grasp`/`pregrasp`)·손목 너클 충돌(`palm_object_collision`) 검사, `cKDTree` 고속 거리 계산, 100점 점수화 및 `argmax|softmax` · `needs_nbv` / `ik_checker_fn` / `ai_quality_fn` 훅 제공.
  - `cobot2_perception/grasp_geometry.py`, `grasp_math.py`, `__init__.py`: `grasp_algorithm="local_antipodal_6dof"`(`_world`, `_hybrid` 포함) 및 `camera_pos_base`·`config_6d`·`selection_6d_out` 연동(모든 후보 기각 시 `pca_2d` 무검증 폴백 없이 `grasp_ok=False` 반환).
- **검증 결과** (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리):
  - `colcon build --symlink-install --packages-select cobot2_perception && pytest tests/test_phase2_6dof.py tests/test_phase1_infra.py tests/test_segment_action.py tests/test_pick_guards.py -v`: **`26 passed` (`21.68 s`)**.
  - 오프라인 Before/After & A/B 검증(`python3 tests/test_phase2_6dof.py --save-viz`): 실기 4건(바나나·마커·오렌지·망치) 안전 파지 + 바닥 막대 충돌 기울기 40건 기각 + 상단 선반 원통에서 방식 A 실패(`0/54`, `needs_nbv=True`) 대비 방식 B 측면 파지(`9/48`, `tilt=83.2°`, `sc=83.9`) 성공 확인.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `grasp_6dof_selector.py`는 `rclpy`·`torch`·제어 의존성 `0`건.
  2. **프로세스·제어권 경계**: 통과 — 인식 모듈은 후보와 `needs_nbv` 신호만 계산.
  3. **표준 인터페이스 계약**: 통과 — `GraspEstimate`(`quat_xyzw`, `grasp_z_override_m`) 계약 유지, 노드·제어 연동은 Step 2-B로 분리.
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_perception/cobot2_perception/`, `tests/test_phase2_6dof.py`, `runs/phase2_6dof_verify/`(미추적).
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.
- **검증 근거**: `runs/phase2_6dof_verify/{after_6dof.json, *_6dof_overlay.png, *_3d_rg2_pose.png}`.

### Phase 2 (Step 2-B) — 6-DoF 노드·재관측·제어 플래너 연동 및 벽면 `PRESS` 일반화 (`2026-12-30`)
- **구현 내용**:
  - `cobot2_perception/grasp_estimator_node.py`: `grasp_algorithm`(`local_antipodal_6dof*` 허용), `grasp_6dof_sampling_mode`, `grasp_6dof_max_approach_z`(기본 `-0.08`) Dynamic Parameter 추가 및 클릭/`remote_seg`/`RefineGrasp` 경로에 `camera_pos_base`·`config_6d` 연결.
  - `cobot2_perception/grasp_refine.py`: 기울어진 6-DoF 타깃 재관측 시 `pca_2d` 대신 `local_antipodal_6dof` 유지(전체 충돌 시 `TARGET_LOST` 안전 반환).
  - `cobot2_control/planners.py`: `compute_pick_plan()`에서 박스 위 `target.grasp_z_mm` 이중 합산 제거(절대 `base_link` Z 계약 정합) 및 `apply_keep_level_pose()`에서 측면 6-DoF 파지 시 `ry=180°` 강제 대신 기울기 보존 + 월드 Z 회전 적용.
  - `cobot2_control/skills.py`: `_skill_press` 6-DoF `quat_xyzw` 접근축 웨이포인트 및 `ForceExceed("norm", ...)` 종료 조건 일반화(기존 수직 경로 호환 유지).
- **검증 결과** (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리):
  - `colcon build --symlink-install --packages-select cobot2_perception cobot2_control` 통과.
  - `pytest tests/test_phase2b_integration.py -v`: **`5 passed in 6.47s`** (`runs/phase2b_verify/summary.json`).
  - 회귀 suite(`test_phase2_6dof`, `test_phase1_infra`, `test_segment_action`, `test_pick_guards`, `test_wave1_tasks -k "not test_ros2_combined_mock_e2e_and_mcap_roundtrip"`): **`46 passed`** *(기등록 `test_robot_tasks` 누락 1건 제외)*.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 인식(`cobot2_perception`)은 6-DoF 추정·`needs_nbv` 로그, 제어(`cobot2_control`)는 계획·실행만 담당.
  2. **프로세스·제어권 경계**: 통과 — 로봇 이동은 `cobot2_control` 단일 유지.
  3. **표준 인터페이스 계약**: 통과 — 기존 `GraspTarget`(`quat_xyzw`, `grasp_z_mm`) 및 Dynamic Parameters 사용, 신규 JSON 토픽 없음.
  4. **패키지·디렉터리 구조**: 통과 — 변경은 표준 ROS 2 패키지(`cobot2_perception`, `cobot2_control`), `tests/test_phase2b_integration.py`, 미추적 `runs/phase2b_verify/`.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### Phase 2 (Step 2-C) — 벽면·경사면 버튼 표면 법선(`-normal`) 추정기 (`2026-12-30`)
- **구현 내용**:
  - `cobot2_perception/surface_normal.py`: `rclpy`·`torch` 비의존 순수 Python RANSAC+PCA 평면 법선 추정기(`fit_plane_normal_ransac`, `estimate_press_target_from_rgbd_click`, `build_approach_quat`, 품질 미달 시 `camera_ray_fallback` 선택 폴백).
  - `cobot2_perception/grasp_estimator_node.py`: 기존 `EstimateGrasp.srv`에 `mode in ("surface_press", "press")` 연동(`grasp_math.py`/`__init__.py` 재노출).
- **검증 결과** (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리):
  - `colcon build --symlink-install --packages-select cobot2_perception && pytest tests/test_surface_normal.py tests/test_phase2b_integration.py tests/test_phase2_6dof.py -v`: **`18 passed in 10.44s`**.
  - 합성 35° 사선 벽면+돌출 버튼(`normal_err=0.172°`, `ray_diff=34.58°`, `rms=1.205 mm`) → `_skill_press` 법선 직진·`ForceExceed("norm")` 완료, 실기 D435i 테이블 패치(`tilt_from_Z=3.64°`, `rms=1.837 mm`).
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `surface_normal.py` 순수 도메인 모듈 분리(`rclpy`·`torch` `0`건).
  2. **프로세스·제어권 경계**: 통과 — 인식 계층은 법선 기반 `GraspTarget`만 발행, 버튼 누르기는 `cobot2_control` `_skill_press` 수행.
  3. **표준 인터페이스 계약**: 통과 — 기존 `EstimateGrasp.srv` (`mode="surface_press"|"press"`) 재사용, 신규 토픽 없음.
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_perception/cobot2_perception/surface_normal.py`, `tests/test_surface_normal.py`, 미추적 `runs/surface_normal_verify/`.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### Gazebo 멀티 씬 프리셋 및 재사용 모델 자산 (`cobot2_sim`, `2026-12-30`)
- **목적**: 공구·과일·벽면 버튼·혼합 실환경 등 테스트 목적별 Gazebo Harmonic 씬을 런치 인자(`scene:=...`)만으로 전환해 4-DoF/6-DoF 파지 및 법선 기반 `PRESS`를 반복 검증할 수 있도록 모듈화.
- **재사용 SDF 1.9 모델 14종** (`src/cobot2_sim/models/<name>/`):
  - 과일·일상: `apple`, `banana`, `orange`, `pineapple`, `watermelon_slice`, `smartphone`, `storage_box`(높이 `82 mm`, 정적)
  - 공구·문구: `hammer`, `screwdriver`, `wrench`, `whiteboard_marker`, `tape_dispenser`
  - 벽면 기구: `elevator_panel`(스프링 `prismatic` 버튼 2종, `/sim/elevator_panel/joint_states` 발행, 법선 `-X`), `wall_hook`
- **런치 프리셋 (`src/cobot2_sim/launch/cobot2_gazebo.launch.py`)**:

| `scene:=` 값 | 월드 파일 | 주요 구성 |
| :--- | :--- | :--- |
| `assistive` *(기본)* | `cobot2_assistive_room.sdf` | 기존 보조 로봇 방 환경 |
| `tabletop` | `cobot2_tabletop.sdf` | 기존 기본 탁상 환경 |
| `real_scan` | `cobot2_real_scan_conservative.sdf` | 실측 스캔 기반 보수적 월드(`floor_z_m:=0.0295`) |
| `tools` | `cobot2_scene_tools.sdf` | 전면 벽(`elevator_panel`·`wall_hook` 2개) + 망치·드라이버·렌치·마커·테이프 |
| `fruits` | `cobot2_scene_fruits.sdf` | `storage_box`(바나나·사과·파인애플 적재) + 오렌지·수박조각·스마트폰 |
| `wall_press` | `cobot2_scene_wall_press.sdf` | `elevator_panel` + `wall_hook` + 경사 버튼 패널 + 상단 선반(`overhang_shelf`·`shelf_cylinder`) |
| `mixed_lab` | `cobot2_scene_mixed_lab.sdf` | 전면 벽·`storage_box`·과일·공구·마커·테이프 통합 배치 |

- **실행 예시**:
  ```bash
  source scripts/ros_env.sh local
  ros2 launch cobot2_sim cobot2_gazebo.launch.py scene:=wall_press grasp_algorithm:=local_antipodal_6dof grasp_6dof_max_approach_z:=1.0
  ros2 launch cobot2_sim cobot2_gazebo.launch.py scene:=mixed_lab grasp_algorithm:=local_antipodal_6dof
  # 명시적 월드 경로가 필요한 경우 world:= 인자가 scene:= 를 우선 덮어씀
  ```
- **검증 결과** (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리):
  - 정적 SDF 검증: 모델 `14`종 및 신규 월드 `4`종 모두 `SDF_PATH=<share>/cobot2_sim/models gz sdf -k` 오류·경고 `0`건.
  - 헤드리스 `gz sim --iterations 5` 로딩: 신규 월드 `4`종 모두 `rc=0`, 리소스·물리 오류 `0`건.
  - 실물리 런치 스모크(`auto_move_lookout:=true`, `grasp_algorithm:=local_antipodal_6dof`, `grasp_6dof_max_approach_z:=1.0`):
    - 초기 실행에서 `elevator_panel` 버튼 캡 관통(`1 mm`) 및 자식 링크 `pitch=90°`로 인한 프리즘 축 `-Z` 편향(`0.00033 m` 자중 처짐) 확인 → `x: -0.014 → -0.016` 및 `<xyz expressed_in="plate">1 0 0</xyz>`로 교정 후 재빌드·재검증.
    - 시각 점검에서 확인된 `hammer` 헤드 회전 오타(`roll=1.5708 → 0`, 타격부 분리 해소), `wall_press` `slanted_button_panel` 기울기 방향(`pitch=-0.52 → +0.52`, 지지대 추가), `overhang_shelf` 후면 지지 기둥 접지(`z=0.099 m`) 보정 후 SDF·헤드리스 재검증 통과.
    - `wall_press`: `btn_up_joint=0.0`, `btn_down_joint=0.0`, RGB/Depth `76`프레임(`depth_valid=91.7%`, `0.12~1.102 m`), `/cobot2/estimate_grasp` 서비스 활성, 치명 오류 `0`건.
    - `mixed_lab`: `btn_up_joint=0.0`, `btn_down_joint=0.0`, RGB/Depth `70`프레임(`depth_valid=91.71%`, `0.12~1.102 m`), `/cobot2/estimate_grasp` 서비스 활성, 치명 오류 `0`건.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 시뮬레이션 자산·월드는 `cobot2_sim` 내부에 격리.
  2. **프로세스·제어권 경계**: 통과 — 로봇 제어 경로 무변경, 기존 `ros_gz_bridge` 패턴 유지.
  3. **표준 인터페이스 계약**: 통과 — `/sim/elevator_panel/joint_states` (`sensor_msgs/JointState`), `grasp_algorithm`/`grasp_6dof_*` 기존 Dynamic Parameters 전달.
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_sim/models/`·`worlds/` 표준 배치 및 `setup.py` 설치 규칙 동기화 완료.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건. *(이식성 검사 통과: `/home/`, `/dev/shm`, `subprocess`, `sys.path`, `exec(`/`eval(` 0건.)*
- **검증 근거**: `runs/gazebo_multiscene_verify/{wall_press_summary.json, wall_press_rgb.png, wall_press_depth.png, mixed_lab_summary.json, mixed_lab_rgb.png, mixed_lab_depth.png}`.
