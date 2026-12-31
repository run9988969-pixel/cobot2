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

### `SegmentAll.action` — 사진 속 물체 후보 전체 나누기 (`cobot2_msgs`, `cobot2_perception`, `2026-12-30`)
- **배경**: 시선 대상 확인(번호로 되묻기)에 필요한 SAM 2 전체 분할을 시선 프로그램이 따로 띄우면 8 GB GPU에서 메모리가 부족해, `segment_action_server_node` 한 곳에서 함께 처리.
- **구현 내용**:
  - `cobot2_msgs/action/SegmentAll.action` 추가, 규약서 3.3·3.5절 동시 반영.
  - `segment_action_server_node`: `/cobot2/segment_all`(파라미터 `all_action_name`) 추가. `SegmentAtPixel`과 추론 락 공유, 취소·단계별 `Feedback` 지원.
  - `segment_backends.py`: `segment_all()` 추가(`sam2`, `mock`). SAM 2는 추론할 때만 GPU에 올리고 `points_batch_size=16`으로 줄여 같은 GPU를 시선 추적과 나눠 씀. 이 변경은 기존 `SegmentAtPixel`의 `sam2` 백엔드에도 적용됨.
- **검증 결과**:
  - `tests/test_segment_all.py` `4 passed` (마스크 형식, `NO_FRAME`, 깨진 영상, 추론 중·대기 중 취소, 취소 후 재요청).
  - 실제 `SAM 2`(`sam2.1_b`, RTX 4060 8 GB, 단일 PC 격리 도메인), D435i `1280×720` 사진 1장: 전체 `25`조각 첫 요청 `6.2 s`, 이후 `3.0 s`. 한 점 요청 `0.27~0.35 s`.
  - 기존 시험 중 `2`건은 이 변경과 무관하게 실패: `test_ros2_combined_mock_e2e_and_mcap_roundtrip`(이전 `main` `b210e77`에서도 실패), `test_live_segment_action_and_grasp_estimator_integration`(pip OpenCV `4.11`에서 `grasp_overlay.py`의 읽기 전용 배열 오류, 시스템 OpenCV `4.6`에서는 통과).
  - 미검증: 실제 로봇과 연결한 새 서버, 2PC 전송 시간.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `segment_backends.py`는 `rclpy` 비의존 유지(정적 검사 통과).
  2. **프로세스·제어권 경계**: 통과 — 기존 노드에 Action만 추가, 로봇 이동 명령 없음, 하드코딩 경로·셸 호출 `0`건.
  3. **표준 인터페이스 계약**: 통과 — 팀 합의 후 `cobot2_msgs`와 규약서에 정의, JSON 토픽 추가 `0`건.
  4. **패키지·디렉터리 구조**: 통과 — `CMakeLists.txt` 동기화, 모델 파일·산출물 미포함.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### `cobot2_gaze` 패키지 — 시선 추적·대상 확정·테이블 물체 (`2026-12-30`)
- **배경**: 저장소 밖 시선 프로그램(`gaze_robot`)은 JSON 토픽, 임시 파일 IPC, 자식 프로세스, 홈 절대경로에 의존. 그대로 복사하지 않고 정식 규약에 맞게 다시 구성.
- **구현 내용**:
  - 순수 Python: `gaze_geometry.py`, `calibration.py`(사람별 보정), `table_map.py`, `thing_finder.py`, `wrist_photo.py`, `question.py`, `live_view.py`, `gaze_model.py`(웹캠 → UniGaze-B), `data_store.py`.
  - `table_scene_node`: 손목 카메라 깊이 + TF → `SceneState` 직접 발행. 임시 파일 대신 `/cobot2/table_view/compressed`.
  - `gaze_node`: 웹캠 시선 → 손목 카메라의 현재 사진을 `/cobot2/segment_all`로 나눠 번호로 확인 → `GazeSelection` 직접 발행.
  - 사람별 보정과 스캔 자료는 저장소 밖 `data_dir`에서만 읽고 씀.
- **아직 옮기지 않은 것**: 로봇이 본 쪽으로 가서 찍기와 렌즈 시선 보정(`ManualMove` 경유로 구현 예정), 음성 대화, 스캔·웹캠 위치 보정 도구, 정확도 검사. 그전까지는 기존 프로그램으로 만든 스캔과 보정 자료를 사용.
- **검증 결과**:
  - `tests/test_gaze_package.py` `14 passed` (가짜 카메라·TF로 물체 찾기 → 시선 → 확정 → 발행, 팔 이동·카메라 끊김·화면 밖·취소·창과 키보드).
  - 기존 프로그램과 비교: 시선 모델 출력, 보정 방향, 시선이 닿는 곳, 테이블 물체, 물건 고르기 차이 `0`.
  - 실제 UniGaze·`SAM 2`와 저장된 D435i 사진으로 전체 흐름 확인(가짜 로봇). 시선 계산 초당 `42`장(RTX 4060).
  - 미검증: 실제 로봇, 실제 웹캠으로 사람이 보는 시험.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 순수 모듈의 ROS 비의존을 시험으로 검사.
  2. **프로세스·제어권 경계**: 통과 — 로봇 이동 명령 없음, 셸 호출·임시 파일 IPC·절대경로 `0`건(시험으로 검사). SAM 2와 테이블 처리는 별도 프로세스. 시선 창은 `gaze_node` 안에 있으나 계산 모듈과 분리되어 창 없이도 시험 가능.
  3. **표준 인터페이스 계약**: 통과 — `cobot2_msgs`와 표준 `CompressedImage`만 사용, JSON 토픽 `0`건.
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`, 개인 자료와 모델 파일 미포함.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### `cobot2_gaze` 로봇이 본 쪽으로 가서 찍기·렌즈 시선 보정 (`2026-12-30`)
- **구현 내용**:
  - 순수 Python: `arm_model.py`(M0609 위치 계산), `look_plan.py`(어느 쪽·길 검사·위치 맞추기), `look_flow.py`(가기 → 질문 → 돌아오기), `lens_looks.py`(렌즈 보기 보정).
  - ROS: `arm_mover.py`(`ManualMove`·`/cobot2/emergency_stop` 클라이언트), `robot_look.py`(계획·이동·사진을 잇는 별도 스레드).
  - 자세·속도·간격은 `config/look.yaml`. 기본값은 이동 꺼짐(`move_robot:=false`).
- **안전 규칙**: 출발 전에 팔 전체와 웹캠·테이블·벽·사람 쪽 간격, 본 적 있는 물건과의 간격, 관절값과 TF의 일치를 검사. 아무 키, 창 닫기, `SIGINT`/`SIGTERM`/`SIGHUP`, 화면 `1 s` 멈춤에 정지. 멈춘 뒤에는 사람이 시킬 때만 이동.
- **검증 결과**:
  - `tests/test_gaze_robot.py` `21 passed` — 실제 `TaskExecutorNode`에 가짜 팔을 끼워 이동·정지(출발 직전 정지 포함)·거절·종료 신호·전체 창 흐름 확인. `tests/test_gaze_package.py` `14 passed`.
  - 기존 프로그램과 비교: 팔 위치, 방향 고르기 `401/401`, 자세 사이의 길, 위치 맞추기 판정 `558/558` 일치.
  - 미검증: 실제 로봇, 실제 사람. 외력 정지는 실행기 설정(`20 N`)을 따르므로 기존 프로그램(`15 N`)보다 둔함.
  - 한계: 이동 중 작업 실행기 프로세스가 죽거나 `gaze_node`가 강제 종료(`SIGKILL`)되면 소프트웨어로 멈출 수 없음. 비상정지 필요.
- **아직 옮기지 않은 것**: 음성 대화, 스캔·웹캠 위치 보정 도구, 정확도 검사.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 계획·순서는 ROS 비의존(시험으로 검사).
  2. **프로세스·제어권 경계**: 통과 — 로봇을 움직이는 것은 `cobot2_control`뿐. `cobot2_hmi`처럼 요청만 보냄. `subprocess`는 알림음 재생(`beep.py`)에만 사용.
  3. **표준 인터페이스 계약**: 통과 — 새 메시지 없음.
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`, `config/`.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 시선 대화: 말로 물건 확인하고 시키기 (`2026-12-30`)
- **구현 내용**:
  - `voice_gateway_node`에 `gaze_dialog`(기본 꺼짐)를 추가. 순수 Python: `gaze_words.py`(말), `gaze_dialog.py`(대화 순서), `dialog_listener.py`(호출어·말소리 판정·짧은 말·녹음), `speaker.py`(안내 음성), `make_speech.py`(안내 음성 만들기).
  - `gaze_node`에 `voice`(기본 꺼짐)를 추가: `voice_link.py`. 말로 한 요청은 키보드와 같은 길(`LookFlow`, `Question`)을 지남.
  - 새 메시지 `GazeRequest.msg`, `GazeStatus.msg`. 명령 해석은 `voice_parser.py`를 그대로 쓰고, STT는 `voice_audio.py`의 것을 씀.
- **안전 규칙**: 확정하고 로봇이 돌아온 뒤에만 명령 발행. 정지 요청은 화면과 상관없이 받는 즉시 처리하고 앞의 요청·명령을 모두 버림. 멈춘 뒤에는 "대기 자세로"만, 길이 위험할 때는 키보드만 받음. 오래된 요청은 버림.
- **검증 결과**:
  - `tests/test_voice_dialog.py` `81 passed` — 실제 `VoiceGatewayNode`·`GazeNode`·`TaskExecutorNode`(가짜 팔)를 이어 확정 뒤 발행 순서, 이동 중 정지, 다시 부르기, 취소를 확인.
  - 만든 목소리를 실제 호출어·VAD·Vosk 모델에 넣어 확인: 관계없는 말 6개에서 로봇 요청 `0`건.
  - 미검증: 실제 마이크로 하는 전체 대화, 실제 로봇, 실제 Whisper 호출.
- **알게 된 문제 (`voice_parser.py`, 고치지 않음)**: "멈춰줘", "이거 안 옮겨줘"의 "줘"를 `HANDOVER`로, "두 번째"의 "두"를 `PLACE_AT`으로 해석함. 시선 대화는 `gaze_words.commands()`로 먼저 거르지만, `gaze_dialog`를 끈 마이크·CLI 경로에는 그대로 남아 있음.
- **아직 옮기지 않은 것**: 음성 창(PyQt 화면), 스캔·웹캠 위치 보정 도구, 정확도 검사.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 새 순수 모듈의 ROS·GUI 비의존을 시험으로 검사.
  2. **프로세스·제어권 경계**: 통과 — 음성 노드는 로봇을 움직이지 않고 요청만 보냄. `subprocess` `0`건.
  3. **표준 인터페이스 계약**: 통과 — 새 메시지 2개를 `docs/interface_contract.md`에 등록, JSON 토픽 `0`건. **메시지 추가는 팀 합의 필요.**
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_orchestrator/`, `src/cobot2_gaze/`. 모델·소리 파일 미포함.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 캘리브레이션 창, 정확도 검사, 음성 창 (`2026-12-30`)
- **구현 내용**:
  - `cobot2_gaze`: `scan_node`(화면 없음, `RunScan.action`)가 테이블·벽 스캔, 웹캠 위치 보정, 전선 기억을 함. `calibration_window`(PyQt5)는 따로 도는 창이며 일을 시키고 멈추기만 함.
  - `gaze_node`에 정확도 검사(`T`)와 손 조절 키를 추가. 학습 자료 모으기(`collect.py`), 하루 성적표(`daily_report.py`).
  - `table_scene_node`: 카메라가 그 뒤를 보게 되면 사라진 물건을 잊고, 벽을 보는 동안에는 테이블을 재지 않음.
  - `cobot2_hmi`의 `voice_window`: 보여 주기만 하는 음성 창. `voice_gateway_node`는 `VoiceStatus.msg`, `VoiceSentence.msg`로 알림.
- **안전 규칙**: 움직이기 전에 전체 길을 검사하고 이동마다 다시 검사. 취소, 창이 사라짐, 종료 신호, 남이 팔을 움직임이면 그 자리에 멈추고 스스로 다시 움직이지 않음.
- **검증 결과** (실제 `TaskExecutorNode`에 가짜 팔):
  - `tests/test_gaze_scan.py` `35 passed`, `tests/test_gaze_calibration_window.py` `8 passed`, `tests/test_gaze_tools.py` `8 passed`, `tests/test_voice_window.py` `8 passed`. 앞 단계 시험(`test_gaze_package` `15`, `test_gaze_robot` `21`, `test_voice_dialog` `81`)도 통과.
  - 기존 프로그램과 저장된 실제 스캔으로 비교: 스캔 그림 차이 `0`, 웹캠 위치 차이 `1.2 mm`·`1.8 mm`, 정확도 계산 같음.
  - launch로 켠 창을 강제로 끝내면 `2 s` 안에 `scan_node`도 끝남.
  - 미검증: 실제 로봇 스캔, 실제 웹캠·마이크·소리.
- **기존 프로그램과 다른 점**: 일부 정지 뒤 자동으로 돌아오던 것을 사람이 '시작 자세로 복귀'를 누를 때만 돌아오게 함. `/dsr01/error` 알람 구독은 옮기지 않음(정지 판단은 `task_executor_node`의 상태·힘 감시에 맡김). 음성 창과 캘리브레이션 창은 한 창의 탭이 아니라 따로 뜸.
- **옮기지 않은 것**: 음성 창의 사진 탭(저장된 사진 + CLIP 이름), 3D 지도와 rosbag 녹화 도구.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 새 계산 모듈의 ROS 비의존을 시험으로 검사. 창과 로봇 이동은 다른 프로세스.
  2. **프로세스·제어권 경계**: 통과 — 이동은 `ManualMove`, 정지는 `/cobot2/emergency_stop`. `subprocess`는 알림음과, 창이 같은 패키지의 시선 화면을 켤 때만 사용(패키지 사이 셸 호출 `0`건).
  3. **표준 인터페이스 계약**: 통과 — 새 타입 3개와 `GazeRequest.OPEN`을 `docs/interface_contract.md`에 등록, JSON 토픽 `0`건. **팀 합의 필요.**
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`, `src/cobot2_hmi/`. 개인 자료·모델 미포함.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 빈 곳 더 찍기, `eye_tracking/robot_scan` 코드 정리 (`2026-12-30`)
- **배경**: `eye_tracking/robot_scan`의 프로그램은 로봇을 직접 움직이고, 한 프로세스에 화면·추론·이동이 섞여 있고, 표준 패키지 밖에 있어 이 문서의 규칙과 맞지 않았음.
- **구현 내용**:
  - `cobot2_gaze`: 스캔에서 못 본 곳을 찾아가 찍는 일을 규칙에 맞춰 새로 만듦. `free_space.py`(순수 Python: 빈 칸 지도, 다음 자세와 길 고르기), `gap_run.py`(순서), `scan_node`의 일 `CHECK_GAPS`·`GAPS`, 캘리브레이션 창의 '빈 곳 더 찍기'.
  - `eye_tracking/robot_scan`의 파이썬 파일 30개를 지우고 작업대에서 잰 설정 파일만 남김. 옛 파일이 어디로 갔는지는 `docs/gaze/README.md`.
- **안전 규칙**: 깊이 사진으로 비었다고 확인한 곳만 지나감. 20분 안의 스캔, 시작 자세, 웹캠 위치가 있어야 시작. 한 장마다 지도를 고치고 길을 다시 검사. 가는 길에 새 물건이 보이면 멈추고 찍은 뒤 다시 계획. 취소하면 그 자리에 멈춤. 카메라가 보지 않는 쪽에서 오는 사람은 알 수 없음.
- **검증 결과** (실제 `TaskExecutorNode`에 가짜 팔):
  - `tests/test_gaze_gaps.py` `18`개 통과.
  - 전체 시험 `265`개 중 `263`개 통과. 실패 `2`개는 이 작업 전부터 실패하던 것(`test_live_segment_action_and_grasp_estimator_integration`, `test_ros2_combined_mock_e2e_and_mcap_roundtrip`).
  - 저장된 실제 스캔 1개로 계산만 해 봄: 다음 자세가 나옴(계산 `0.2 s` 이하, 준비 약 `7 s`).
  - 미검증: 실제 로봇, 실제 카메라.
- **옮기지 않은 것**: 정밀 지도(rosbag 필요), 3D 지도와 rosbag 녹화, 사람 찾기와 얼굴 가리기. (앱 화면과 배경 그림은 다음 항목에서 옮김)
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 지도와 계획은 ROS·GUI 비의존.
  2. **프로세스·제어권 경계**: 통과 — 이동은 `ManualMove`(`move_joints`), 정지는 `/cobot2/emergency_stop`. 창은 일을 시키기만 함.
  3. **표준 인터페이스 계약**: 통과 — 새 타입과 JSON 토픽 없음. `RunScan`에 일 2개를 더해 `docs/interface_contract.md`에 적음. **팀 합의 필요.**
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`. 규칙 밖의 옛 코드 삭제. 스캔 사진 미포함.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 아이트래킹 앱 (`2026-12-30`)
- **구현 내용**:
  - `cobot2_gaze`의 `gaze_app`(PyQt5, `launch/app.launch.py`): 작업 공간 그림 위의 시선 화면과 캘리브레이션 창을 한 창에 넣음. `scene_view.py`(그리기, ROS 비의존), `app_link.py`(토픽), `scene_picture.py`(배경 그림, 순수 Python).
  - `gaze_node`의 `app_screen`(기본 꺼짐): 창을 띄우지 않고 앱과 토픽으로 주고받음(`screen.py`). 옛 앱의 유닉스 소켓과 `/dev/shm` 파일을 없앰.
- **안전 규칙**: '로봇 정지'와 이동 중의 모든 키는 받는 즉시 처리. 앱의 소식이 2초 끊기면 로봇을 멈추고 끝냄. 0.5초 넘게 밀린 키는 버림. 실시간 화면에서는 스페이스, `Esc`, `C`, `Q`만 받음.
- **검증 결과** (실제 `TaskExecutorNode`에 가짜 팔): `tests/test_gaze_app.py` `7`개 통과(보기 → 질문 → 확정, 정지, 앱이 사라짐). 저장된 실제 스캔으로 배경 그림 확인. 미검증: 실제 로봇, 실제 웹캠.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 그리기와 그림 계산은 ROS 비의존, 화면과 시선 추론은 다른 프로세스. *(2026-12-31 정정: 앱으로 켤 때만 맞았음. 단독 창과 `collect.py`는 화면과 추론이 한 프로세스였음 → 다음 항목에서 고침)*
  2. **프로세스·제어권 경계**: 통과 — 앱은 요청만 보냄. 같은 패키지의 시선 노드를 켤 때만 `subprocess` 사용(캘리브레이션 창과 같은 코드).
  3. **표준 인터페이스 계약**: 통과 — `GazeView.msg`, `GazeInput.msg`를 `docs/interface_contract.md`에 등록, JSON 토픽 `0`건. **팀 합의 필요.**
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 시선 화면을 앱 하나로, `eye_tracking/` 정리, 앱 시작 스크립트 (`2026-12-31`)
- **배경**: 규칙과 다시 대조해 위 두 항목의 점검이 틀렸던 것을 찾음. `gaze_node`의 단독 창과 `collect.py`가 화면·추론을 한 프로세스에서 돌렸고, 계산 코드 여러 곳이 `json`을 직접 썼으며, `src/` 밖에 옛 코드가 남아 있었음.
- **구현 내용**:
  - 단독 창(OpenCV)과 `calibration.launch.py`, `gaze.launch.py`를 없앰. 창은 `gaze_app` 하나. 정확도 검사는 앱의 '설정'으로, 학습 자료 모으기는 화면 없는 `collect_node`로 옮김. 단독 창에만 있던 손 조절 키(방향키, `S`, `Y`, `P`, `0`)는 없앰.
  - JSON 파일은 `json_files.py`에서만 읽고 씀(시험으로 막음). 다른 패키지와 브랜치에 함께 쓰라고 만든 저장 코드는 없음. `bag_recorder.py`, `taught_poses.py`, `boundary_adapters.py`는 각자 용도가 달라 가져다 쓰지 않음.
  - `eye_tracking/`의 옛 파이썬 8개를 지움(깃 기록 `12588e9`). 작업대에서 잰 값은 `src/cobot2_gaze/config/site/`, 기록과 결과는 `docs/gaze/`로 옮김(내용 그대로).
  - `scripts/start_gaze_app.sh`: 이 PC에 작업 실행기가 없으면 따로 된 터미널에서 켠 뒤 앱을 엶. 로봇을 여러 PC가 함께 쓰므로 기본은 `unicast 4`. 통신 설정이 다르거나 시뮬레이션이 같은 통신망에 있으면 켜지 않음.
- **검증 결과**: 실제 `TaskExecutorNode`에 가짜 팔, 노트북, 파일마다 따로 실행. `287`개 중 `286`개 통과. 실패 1개는 전부터 실패하던 `test_ros2_combined_mock_e2e_and_mcap_roundtrip`(`GRIPPER_OCCUPIED`, 가짜 그리퍼가 접근 중에 폭 60 mm를 알림). 노트북에서는 `test_gaze_calibration_window` 2개와 `test_gaze_scan` 1개가 60초 제한을 넘겨, 제한을 400초로 늘린 복사본으로 통과를 확인함(저장소의 제한은 그대로). `test_start_gaze_app` 13개는 가짜 명령으로 확인. 시험별 목적과 내용은 `docs/gaze/시험기록.md`. MSI(원래 제한, CycloneDDS)에서는 `287`개 중 `284`개 통과: 위 1개, `test_live_segment_action_and_grasp_estimator_integration`(OpenCV 4.11), 가끔 실패하는 `test_voice_dialog` 1개. 모든 노드를 MSI에서 따로 켠 통합 시험(가짜 팔, 저장된 사진, 글자 입력): `PLACE_AT` 3/3 성공, 이동 중 정지 5/5, GPU 최대 `5.3 GB`. 미검증: 실제 로봇, 웹캠, 마이크, 모니터, MSI에서의 시작 스크립트.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — PyQt5는 앱 쪽 파일 5개에만, OpenCV 창 `0`개. 시선 추론과 화면은 항상 다른 프로세스.
  2. **프로세스·제어권 경계**: 통과 — 앱이 켜는 것은 같은 패키지의 노드뿐. 작업 실행기는 코드가 아니라 사람이 실행하는 시작 스크립트가 켬.
  3. **표준 인터페이스 계약**: 새 타입 없음. 이미 등록한 토픽의 보내는 쪽과 받는 쪽을 고쳐 적음. 앞서 더한 메시지와 액션의 **팀 합의는 아직 받지 않음.**
  4. **패키지·디렉터리 구조**: 통과 — `src/` 밖의 시선 코드 `0`개.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건. 앞 두 항목에서 빠뜨린 부채를 해소함.

### 앱의 정밀 맵 (`2026-12-31`)
- **배경**: 옛 앱의 정밀 맵(`fine_map.py`)은 rosbag 녹화가 있어야 해서 12-30에 옮기지 않았음. 앱에 필요하다는 요청으로 다시 넣음.
- **구현 내용**: `ScanRun`이 자세 사이를 이동하는 동안 압축 사진·깊이·카메라 위치를 0.25초마다 모아 `scans/<이름>/moving/`에 남김(사람 앞으로 갈 때부터는 남기지 않음, 남기지 못해도 스캔은 계속). `fine_picture.py`(순수 Python)가 그것으로 배경 그림을 그림. 앱 '설정'에서 만들고 보통 맵과 바꿔 봄. 로봇 이동 방식과 길 검사는 바꾸지 않음. 이 그림은 보기 위한 것이고 길을 고르는 데 쓰지 않음.
- **검증 결과**: MSI(`local 87`, 가짜 팔)에서 스캔 35, 앱 10, 빈 곳 촬영 18, 패키지 15, 로봇 21개 통과. 보정 창은 처음에 9개 중 1개 실패(`test_after_a_good_scan_cables_then_webcam`, 로봇 위치를 받지 못함). 그 시험만 새 코드와 이전 코드로 6번씩, 파일 전체를 새 코드로 5번 다시 돌려 모두 통과했고 원인은 모름. 12-29 실제 스캔의 이동 중 사진 151장으로 22초, 화면에서 본 곳 35% → 43%. 실제 로봇으로 스캔하며 사진을 남기는 것은 아직 확인하지 않음.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 그림 계산은 ROS·PyQt5 비의존. 사진을 모으는 것은 `wrist_camera.py`(구독만).
  2. **프로세스·제어권 경계**: 통과 — 앱은 같은 패키지의 계산을 다른 프로세스로 낮은 순위로 켬. 로봇 명령 없음.
  3. **표준 인터페이스 계약**: 새 타입과 토픽 없음.
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`. 사진은 자료 폴더에만 저장.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 스캔 없이 시작 자세에서 맵 넓히기 (`2026-12-31`)
- **배경**: 빈 곳 촬영은 20분 안에 한 테이블 스캔이 있어야만 시작했음. 로봇이 찍고 붙이며 갈 수 있는 곳을 스스로 넓히면 되므로 그 조건을 없앰.
- **구현 내용**: 새 스캔이 없으면 시작 자세의 팔 겉면에서 10 cm(`scan.yaml`의 `clear_start`)와 거기서 찍은 사진만 알고 시작함. 나머지 길 검사는 전과 같음(본 적 없는 칸은 막힌 곳). 아는 곳이 좁을 때를 위해 작은 걸음을 더함. 시작 전 창에서 사람이 15 cm를 확인함. 이동 중 사진도 남기고, 끝나면 앱이 정밀 맵을 만듦. `RunScan`은 바꾸지 않음(`CHECK_GAPS`, `GAPS`의 뜻만 넓어짐).
- **검증 결과**: 계산만 한 모의 30가지 배치에서 닿은 적 없음(가장 가까운 간격 50 mm). 가짜 팔 시험 결과는 `docs/gaze/시험기록.md`. 실제 로봇은 아직 확인하지 않음.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 지도와 길 계산(`free_space.py`, `gap_run.py`)은 ROS·PyQt5 비의존.
  2. **프로세스·제어권 경계**: 통과 — 이동은 전처럼 `ManualMove`로만. 시작은 사람이 확인해야 함.
  3. **표준 인터페이스 계약**: 새 타입과 토픽 없음.
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 집은 다음 묻기: `PICK_HOLD`, `PLACE_HELD` (`2026-12-31`)
- **배경**: 물건을 확정한 뒤 무엇을 할지, 집은 뒤 어디에 놓을지를 하나씩 묻고 싶다는 요청. 기존 태스크는 집기와 놓기가 한 번에 이어져 중간에 물을 수 없었음.
- **구현 내용**: 실행기에 두 태스크를 더함. `PICK_HOLD`는 들어 올린 채로 끝나고, `PLACE_HELD`는 잡은 높이와 방향을 기억해 고른 점, 집었던 자리, 구역에 놓음. 갈 수 없는 곳은 움직이기 전에 거절함. 들고 있을 때 다른 태스크는 시작하지 않음(좁은 물체는 기존 이동용 닫힘 검사로 알 수 없었음). 놓을 점은 `cobot2_gaze`가 로봇을 움직이지 않고 지금 사진에서 고르며, 둘레 8 cm가 비어 있어야 함.
- **검증 결과**: MSI(`local`, 가짜 팔, 글 입력)에서 말 → 집기 → 점 고르기 → 내려놓기까지 통과. 실제 로봇, 마이크, 웹캠으로는 아직 확인하지 않음. `test_ros2_combined_mock_e2e_and_mcap_roundtrip`은 이 변경 전 코드에서도 똑같이 실패함.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `place_question.py`, `gaze_dialog.py`, `orchestrator_fsm.py`는 ROS 비의존.
  2. **프로세스·제어권 경계**: 통과 — 집기와 놓기는 `ExecuteTask`로만. 시선 노드는 든 동안 이동을 요청하지 않음.
  3. **표준 인터페이스 계약**: `TaskGoalSpec.action`에 값 2개, `GazeSelection.role`, `GazeRequest.LOOK_PLACE`를 더함. **팀 합의는 아직 받지 않음.** 메시지가 바뀌어 모든 PC가 다시 빌드해야 함.
  4. **패키지·디렉터리 구조**: 통과 — 기존 패키지 안에만 더함.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 정밀 맵을 맵 화면에서 이어 만들기, 시작 자세로, 닿는 범위 (`2026-12-31`)
- **배경**: '정밀 맵 만들기'를 누르면 캘리브레이션 창이 열리고 진행이 보이지 않아 고장으로 보였음. 한 번에 다 넓히지 못해 사람이 여러 번 눌러야 했음.
- **구현 내용**: 앱이 맵 화면에 그대로 있으면서 검사, 촬영, 그리기의 진행과 정지 버튼을 보임. `gap_run.py`는 더 찍을 곳이 거의 없을 때까지 이어 하고(한 번에 120장, 30분까지), 다시 시키면 마지막 사진이 20분 안인 맵에서 이어 감. 시작 자세가 아니면 사람의 확인 뒤 시작 자세로 먼저 감. '시작 자세로' 버튼을 더함. 테이블 높이에서 손끝이 닿는 범위를 점선 두 개로 그리고 따로 켜고 끔(표시만, 길 검사에 쓰지 않음).
- **검증 결과**: MSI(`local 87`, 가짜 팔)에서 관련 시험 `114`개 모두 통과. 계산만 한 모의 9가지 배치에서 닿은 적 없음(가장 가까운 간격 57 mm), 모두 시작 자세로 돌아옴. 자세한 것은 `docs/gaze/시험기록.md`. 실제 로봇은 아직 확인하지 않음.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 이어 하기와 멈춤 판단, 닿는 범위 계산(`gap_run.py`, `arm_model.py`)은 ROS·PyQt5 비의존.
  2. **프로세스·제어권 경계**: 통과 — 이동은 전처럼 `ManualMove`로만. 앱은 `RunScan`을 부를 뿐이고 시작은 사람이 확인해야 함.
  3. **표준 인터페이스 계약**: 새 타입과 토픽 없음.
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 돌려 보는 3D 맵 (`2026-12-31`)
- **배경**: 평면 그림으로는 물건의 높이와 빈 곳을 알기 어려움.
- **구현 내용**: 사진들의 깊이를 4 mm 칸으로 합쳐 면으로 만들고(`solid_map.py`), 앱에서 마우스로 돌려 봄(`solid_view.py`). 보기 전용이며 길 검사와 시선 계산에 쓰지 않음. 새로 설치하는 것 없음.
- **검증 결과**: 실제 사진으로 MSI에서 27초, 면 약 23만 개. 시험 `4`개 통과. MSI 화면에서 직접 열어 보는 것은 아직 확인하지 않음.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `solid_map.py`는 ROS·PyQt5 비의존, 화면은 `solid_view.py`.
  2. **프로세스·제어권 경계**: 통과 — 로봇을 움직이지 않음. 만들기는 따로 뜬 프로세스에서 함.
  3. **표준 인터페이스 계약**: 새 타입과 토픽 없음.
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 시선 보정 자세에서 돌아오는 길: MoveJ가 막히면 MoveL (`2026-12-31`)
- **배경**: 실제 로봇이 시선 보정의 마지막 자세에서 홈으로 돌아오지 못함. 바로 가는 관절 이동이 웹캠에 너무 가까워 거절되었고(기준 60 mm), '시작 자세로'는 관절이 186도 돌아야 해서 거절됨.
- **구현 내용**: `look_plan.py`가 관절 이동으로 바로, 막히면 직선으로 50~150 mm 물러난 뒤 관절 이동, 그것도 막히면 다른 렌즈 자세를 거치는 길을 차례로 찾고 모두 검사함. 없으면 전처럼 거절함. 직선 이동은 `arm_mover.py`의 `slide()`가 `ManualMove`의 `jog`(`base_link`)로 부탁함. '시작 자세로'도 렌즈 자세에서는 같은 길을 씀.
- **검증 결과**: MSI(`local 87`, 실제 작업 실행기와 가짜 팔)에서 관련 시험 `122`개 모두 통과(로봇·스캔 60, 나머지 62). 실제 카메라 위치로 계산한 16가지 길이 모두 웹캠과 65 mm 이상. 실제 로봇은 아직 확인하지 않음.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — 길 고르기(`look_plan.py`, `scan_plan.py`)는 ROS 비의존, 이동 부탁은 `arm_mover.py`.
  2. **프로세스·제어권 경계**: 통과 — 직선 이동도 `ManualMove`로만. 로봇 제어기에 직접 명령하지 않음.
  3. **표준 인터페이스 계약**: 있던 `jog` 명령을 씀. 새 타입과 토픽 없음.
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.

### 맵 기능과 집기·음성 합치기 (`2026-12-31`)
- **배경**: `feat/gaze-map`(정밀 맵 이어 만들기, 3D 맵, 시선 보정 자세에서 돌아오기)과 `main`(음성, 집기·내려놓기)이 따로 앱을 고쳐 한쪽 기능만 쓸 수 있었음.
- **구현 내용**: `feat/gaze-map`의 `d051058`을 합침. 겹친 `gaze_app.py`는 양쪽의 화면, 메뉴, 저장 항목을 모두 남김. 새 기능은 넣지 않음.
- **검증 결과**: MSI(`local 88`, 가짜 팔)에서 시험 파일 20개, `379`개 중 `377`개 통과. 실패 2개(`test_live_segment_action_and_grasp_estimator_integration`, `test_ros2_combined_mock_e2e_and_mcap_roundtrip`)는 합치기 전 `main`의 인식·제어 코드로도 똑같이 실패함. 실제 로봇, 웹캠, 마이크로는 아직 확인하지 않음.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `solid_map.py`는 ROS·PyQt5 비의존, 화면은 `solid_view.py`.
  2. **프로세스·제어권 경계**: 통과 — 이동은 `ManualMove`와 `ExecuteTask`로만.
  3. **표준 인터페이스 계약**: 새 타입과 토픽 없음. 시선 노드가 `jog`도 요청하게 된 것이 `docs/interface_contract.md`에 빠져 있어 고쳐 적음. 앞서 더한 메시지의 **팀 합의는 아직 받지 않음.**
  4. **패키지·디렉터리 구조**: 통과 — 기존 패키지 안에만 더함.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: 합치면서 생긴 것은 `0`건. 전부터 남은 문제: 먼 배경을 클릭해도 확정됨(`WristPhoto.place`에 거리 제한 없음), 스캔 없이 정밀 맵을 시작하면 물건에 닿을 수 있음(모의).

### 먼 배경은 고를 수 없게 하기 (`2026-12-31`)
- **배경**: 확인 사진에서 먼 배경을 클릭해도 그대로 확정됨. 실제 시험에서 약 5.5 m 떨어진 곳이 확정된 적이 있음.
- **구현 내용**: `question.py`에서 로봇 중심부터 수평으로 `1100 mm`보다 먼 클릭은 거절하고 거리를 알려 줌. 자동으로 찾은 물건도 그보다 멀면 번호를 붙이지 않음. 로봇이 카메라로 보러 가는 동작은 바꾸지 않음. 높이는 거리에 넣지 않으므로 110 cm 안이라도 팔이 못 닿을 수 있고, 그것은 전처럼 작업 실행기가 거절함.
- **검증 결과**: MSI(`local 88`, 가짜 팔)에서 시선·음성·집기 시험 파일 6개, `217`개 모두 통과(새 시험 2개 포함). 지금까지의 확정 기록 중 최근 것은 모두 수평 `955 mm` 이하라 막히지 않음. 실제 로봇은 아직 확인하지 않음.
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `question.py`는 ROS·PyQt5 비의존.
  2. **프로세스·제어권 경계**: 통과 — 로봇을 움직이는 코드는 바꾸지 않음.
  3. **표준 인터페이스 계약**: 새 타입, 토픽, `problem` 값 없음(있던 `not_found`를 씀).
  4. **패키지·디렉터리 구조**: 통과 — `src/cobot2_gaze/`.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건. 위 합치기 기록에 남긴 '먼 배경' 문제를 해결함.

### 본 자리에서 바로 집기, 닿는 높이로 물체 위로 가기 (`2026-12-31`)
- **배경**: 실제 로봇에서 "집어줘"가 `DRCF 1206 NOT REACHABLE`로 멈춤. 대기 자세 높이(`Z=424 mm`)를 유지한 채 수평 `541 mm`의 물체 위로 가려 했고, 그 높이에서는 닿지 않음. 사전 검사는 이 위치를 보지 않았고, 확인해 보니 `motion/ikin`이 닿지 않는 포즈에도 `success=True`를 줌.
- **구현 내용**:
  1. `m0609_arm.py` `check_pose_reachable()`: `ikin`의 관절값을 `fkin`으로 되짚어 목표와 `2 mm`, `1도` 안에서 같을 때만 닿는 것으로 봄. 제어기의 거절(`success=False`)이 '가능'으로 처리되던 것도 고침.
  2. `executor.py` `_execute_pick()`: 지금 높이로 닿지 않으면 닿는 높이로 낮춰 물체 위로 감. 접근 높이(`pick_above`)보다 낮추지 않음. 드는 자세(`pick_lift`)도 출발 전에 검사함.
  3. `cobot2_gaze`: 말로 시작해 테이블 물건을 확정하면 대기 자세로 돌아가지 않고 본 자리에서 다음 명령을 기다림(사용자 제안). 키보드로 시작했거나, 취소했거나, 벽·서랍이면 전처럼 돌아옴. 그 뒤 집기가 로봇을 옮겼으면 아는 자세인지 다시 확인하고 움직임.
- **검증 결과**: MSI(`local 88`, 가짜 팔)에서 관련 시험 파일 14개 중 13개 모두 통과. 나머지 `test_wave1_tasks.py`는 `21`개 중 `test_ros2_combined_mock_e2e_and_mcap_roundtrip` 1개 실패(전부터 실패). 고치기 전 코드로는 새 시험이 같은 `NOT REACHABLE`로 실패함을 확인. 실제 제어기에 계산만 요청해 `Z=424, 404, 384 mm`는 불가, `364 mm` 이하는 가능, 고른 높이는 `344 mm`로 나옴. **고친 뒤 실제 로봇을 움직여 집는 것은 아직 확인하지 않음.**
- **5대 항목 점검 결과**:
  1. **계층 분리**: 통과 — `look_flow.py`는 ROS 비의존, 제어기 서비스 호출은 `m0609_arm.py`에만 있음.
  2. **프로세스·제어권 경계**: 통과 — 시선 쪽이 이동을 끝낸 뒤에만 확정을 알리므로 두 노드가 동시에 움직이지 않음.
  3. **표준 인터페이스 계약**: 새 타입, 토픽, 필드 없음.
  4. **패키지·디렉터리 구조**: 통과 — 기존 패키지 안에만 더함.
  5. **신규 기술 부채 (`Zero-New-Debt`)**: `0`건.
