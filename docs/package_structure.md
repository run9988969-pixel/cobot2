# 파트 분담 · 패키지 구조 · 인터페이스 계약 설계

> [!NOTE]
> 최신 정식 `cobot2_msgs` 인터페이스 명세(Msg 9종 / Srv 4종 / Action 4종), REP-103 SI 단위 규약, 계층 분리 규칙 및 임시 전환 어댑터 범위는 **[`docs/interface_contract.md`](interface_contract.md)**가 단일 정본입니다. 본 문서는 팀 파트 분담과 점진적 패키지 전환 배경을 보존합니다.

팀원들이 각 파트를 병렬로 개발하면서도 브랜치 충돌과 통합 비용을 최소화할 수 있도록 **폴더 경계, 파트 간 입출력 계약, 점진적 ROS 2 패키지화 전략**을 정리한 문서입니다.

---

## 1. 팀 파트 분담과 책임 경계

```text
[Part 1: 시선 추적] ──(target_uv / 3D ray)──▶ [Part 2: 인식 · 파지점]
                                                       │
                                                (GraspTarget)
                                                       ▼
[Part 4: 음성 · UI · FSM] ──(TaskCommand)──▶ [Part 3: 로봇팔 태스크 실행]
            ▲                                          │
            └──────────(TaskResult / Event)────────────┘
```

| 파트 | 담당 범위 | 현재 경로 / 브랜치 | 담당 외 영역 (경계) |
| --- | --- | --- | --- |
| **Part 1. 시선 추적** | 웹캠 화각 보정, 3D 시선 벡터 추정(`UniGaze-B`), 응시 지점/방향 발행 | `eye_tracking/`<br>(`feat/eye-tracking`, `feat/camera-calibration`) | 세그멘테이션, 로봇/그리퍼 제어 |
| **Part 2. 인식 · 파지점** | 2D/3D 세그멘테이션, 후보 파지점 생성(기존/`pca_2d`/Cornell), 안전 필터·100점 채점 | `src/universal_seg_tools/`, `pca_2d/`, `grasp_select.py`<br>(`feat/modular-grasp`) | 로봇/그리퍼 직접 구동 |
| **Part 3. 로봇팔 태스크 실행** | M0609 비동기 어댑터, RG2 브링업 어댑터, `ArmStep`+`GripStep` 프리미티브, 태스크 실행(`HANDOVER`/`PLACE_AT`/`PLACE_ON_OBJECT`/`TIDY`), 외력 감시·Fail-Hold 취소, `BagRecorder` | `m0609_arm.py`, `rg2_gripper.py`, `test_*.py` → 추후 `src/cobot2_control/`<br>(`feat/robot-control-foundation`) | 시선/세그멘테이션 모델 직접 import, STT 파싱 |
| **Part 4. 음성 · UI · FSM** | STT + 의도/슬롯 파싱(`가져다 줘`/`올려 줘`/`정리해 줘`/`멈춰`), 확인 UI/TTS, 상위 상태머신 | 추후 `src/cobot2_hri/` | `dsr_controller2`/Modbus 직접 호출 |

> **하드웨어-소프트웨어 경계 안내**: 로봇 팔·그리퍼 제어와 상태 조회는 기본적으로 브링업 ROS 인터페이스(`/dsr01/dsr_controller2/*`, `/rt_topic/*`, `/onrobot/*`)와 Part 3 어댑터를 통해 진행합니다. 하위 통신(Modbus 등)을 직접 다뤄야 하는 상황이 생기면, 포트 충돌이나 시뮬·실기 호환성 영향을 고려해 **이유를 정리하고 팀원과 먼저 상의해 주세요.**

---

## 2. 파트 간 고정 데이터 계약 (Interface Contracts)

Part 3(로봇팔 태스크 실행)는 **시선/세그멘테이션/음성의 내부 모델이 무엇으로 바뀌더라도 아래 3개 계약만 유지되면 코드 수정 없이 동작**하도록 설계합니다.

### 2.1 `GraspTarget` (Part 2 → Part 3)

기존 `feat/modular-grasp`의 `/selected_object` JSON과 **하위 호환**되도록 필드를 맞춥니다.

```json
{
  "grasp_ok": true,
  "reason": "",
  "name": "cup",
  "stamp": 1798180000.123,
  "frame_id": "camera_color_optical_frame",
  "camera_mm": [12.4, -35.0, 480.2],
  "height_mm": 95.0,
  "width_mm": 62.0,
  "angle_deg": -15.0,
  "side_mm": 0.0,
  "score": 84,
  "from": "Cornell",
  "recommended_force_n": 15.0
}
```

- `frame_id`가 생략되면 기존 관례대로 `camera_color_optical_frame` (`camera_mm`)으로 해석하고, `base_link` 기준 좌표가 준비된 경우 `base_mm` 필드도 함께 허용합니다.
- `grasp_ok == false`이면 Part 3는 이동을 시작하지 않고 `reason`을 그대로 `TaskResult`에 반환합니다.
- `recommended_force_n`은 선택 필드이며 생략 시 기본 파지력(`15.0 N`)을 사용합니다.

### 2.2 `TaskCommand` (Part 4 → Part 3)

```json
{
  "task_id": "20261225-001",
  "action": "HANDOVER",
  "target": { "...GraspTarget..." },
  "destination": {
    "zone": "user_handover",
    "base_pose_mm": null
  },
  "grip_force_n": 15.0,
  "speed_mm_s": 30.0,
  "release_mode": "force_pull"
}
```

| 필드 | 허용 값 | 설명 |
| --- | --- | --- |
| `action` | `HANDOVER` / `PLACE_ON` / `TIDY` / `RETURN_LOOKOUT` | 실행할 로봇팔 태스크 |
| `destination.zone` | `user_handover`, `place_default`, `tidy_tray`, ... | 설정 YAML에 등록된 사전 정의 구역명 *(또는 `base_pose_mm` 6D 좌표 직접 지정)* |
| `release_mode` | `force_pull` / `confirm` / `immediate` | `HANDOVER` 해제 방식 (사용자 당김 외력 감지 / 음성·버튼 확인 / 즉시 해제) |

- **중단(`"멈춰/취소"`)**: 별도 `TaskCommand`가 아니라 **진행 중인 실행에 대한 즉시 취소 시그널(`cancel_event` / ROS Action cancel)** 로 전달해 어느 단계에서든 즉시 `arm.stop()` + **그리퍼 Fail-Hold**로 진입합니다.

### 2.3 `TaskResult` & `ExecutionEvent` (Part 3 → Part 4 / UI / HMI)

```json
{
  "task_id": "20261225-001",
  "status": "SUCCEEDED",
  "phase": "RETREAT",
  "holding_object": false,
  "error_code": "",
  "message": "물체 전달 및 복귀 완료"
}
```

- `phase`: `PRECHECK` → `APPROACH` → `DESCEND` → `GRASP` → `LIFT` → `TRANSPORT` → `DELIVER` → `RELEASE` → `RETREAT`
- `holding_object`: 취소(`CANCELED`)나 오류(`FAILED`) 시 **그리퍼가 물체를 아직 잡고 있는지(Fail-Hold)** 여부를 명시해, 상위 FSM/UI가 안전한 후속 복구 안내를 할 수 있게 합니다.
- `error_code`: `""`, `NOT_READY`, `INVALID_TARGET`, `OUT_OF_WORKSPACE`, `OBSTACLE_BLOCKED`, `GRASP_MISSED`, `FORCE_EXCEEDED`, `CANCELED`, `ARM_ERROR`, `GRIPPER_ERROR`

---

## 3. 점진적 저장소 · 패키지 구조 전환 전략

지금 당장 모든 파일을 한꺼번에 옮기면 진행 중인 팀 브랜치(`feat/modular-grasp`, `feat/camera-calibration`)와 대규모 머지 충돌이 납니다. 따라서 **2단계로 점진 전환**합니다.

### 1단계 (현재 ~ 팀 브랜치 1차 머지 전): 평탄 구조 + 경계 폴더 유지

```text
cobot2/
├── config/
│   └── cyclonedds/                # 팀 공용 DDS 설정 (완료)
├── docs/
│   ├── system_architecture.md     # 전체 시스템 아키텍처
│   ├── onrobot_fork_plan.md       # RG2 드라이버 fork 설계/공유 절차
│   ├── real_hw_test_plan.md       # 실기 통합 테스트 런북
│   ├── package_structure.md       # 본 문서 (파트 경계 · 데이터 계약)
│   └── robot_task_design.md       # ArmStep/GripStep · 태스크 · Raw MCAP 녹화 상세 설계
├── src/
│   └── universal_seg_tools/       # 내재화한 ROS 2 패키지 (ament_python, 완료)
├── pca_2d/                        # 2D PCA 순수 파이썬 모듈
├── m0609_arm.py                   # [Part 3] M0609 비동기 어댑터
├── rg2_gripper.py                 # [Part 3] RG2 브링업 래퍼
├── test_m0609_arm.py              # [Part 3] M0609 GUI/Mock/CLI 테스터
├── test_rg2_fork.py               # [Part 3] RG2 fork GUI/Mock/CLI 테스터
└── (Wave 1 예정) robot_tasks.py   # [Part 3] ArmStep/GripStep & TaskExecutor + BagRecorder
```

### 2단계 (완료): `colcon build` 기반 표준 ROS 2 패키지화 (`src/cobot2_*`)

팀원 브랜치(`feat/modular-grasp`, `feat/eye-tracking`, `feat/camera-calibration`, `feat/robot-scan`)와 파일 경로 충돌이 없는 `src/cobot2_*` 하위 구조로 정석 패키지 승격을 완료했습니다.

```text
cobot2/
├── bag/                           # MCAP 에피소드 저장 루트 (.gitignore 제외)
├── config/
│   ├── cyclonedds/                # 팀 공용 CycloneDDS 템플릿
│   └── rviz/                      # RViz 리허설 설정
├── docs/                          # 설계서 · 런북 · engineering_casebook.html
├── scripts/
│   └── ros_env.sh                 # 터미널 local/lan DDS 전환 헬퍼
└── src/
    ├── cobot2_msgs/               # [계약] 타입화된 .msg / .srv / .action IDL 패키지 (정본: docs/interface_contract.md)
    ├── cobot2_perception/         # [Part 2] GT-Free RGB-D 6-DoF 파지 + 2스텝 RefineGrasp.srv + 선택적 /selected_object 브리지
    ├── cobot2_control/            # [Part 3] ArmStep/GripStep + 좁은 폭 이동 + ExecuteTask/ManualMove Action + Dynamic Params + BagRecorder
    ├── cobot2_orchestrator/       # [조정] Stage A 헤드리스 오케스트레이터(voice_gateway_node, task_orchestrator_node, 임시 전환 어댑터)
    ├── cobot2_sim/                # [시뮬] Gazebo Harmonic 월드 · URDF · 이벤트 기반 Launch · RG2/F/T 브리지 · worst-case 프로파일
    ├── cobot2_hmi/                # [HMI] Action/Service/Dynamic Parameter 클라이언트 기반 모듈형 콘솔
    └── universal_seg_tools/       # [공통] 2D 세그멘테이션 + mask_to_3d_node
```

---

## 4. 브랜치 운영 및 머지 순서 가이드

| 브랜치 | 담당 | 머지 전 확인 사항 |
| --- | --- | --- |
| `feat/eye-tracking` → `feat/camera-calibration` | Part 1 (시선) | `eye_tracking/` 단독 경로라 타 파트와 충돌 거의 없음 |
| `feat/modular-grasp` | Part 2 (파지점) | `docs/architecture.md`는 `docs/system_architecture.md`와 경로가 달라 충돌 없음 (`README.md`, `.gitignore`만 정리) |
| `feat/robot-control-foundation` | Part 3 (로봇팔 제어) | 실기 검증([`real_hw_test_plan.md`](real_hw_test_plan.md)) 후 `main` 반영 |
| `feat/rg2-client-v2` *(예정)* | Part 3 (로봇팔 제어) | `onrobot-ros2` fork 실기 통과·팀 공유 후 별도 분기해 `rg2_gripper.py` 단순화 |
| `feat/robot-tasks` *(Wave 1 예정)* | Part 3 (로봇팔 제어) | `ArmStep`/`GripStep` 기반 태스크 실행기 및 `BagRecorder` 구현 + 합동 Mock E2E 테스트 ([`robot_task_design.md`](robot_task_design.md)) |

---

## 5. Part 3 (로봇팔 태스크 실행) 독립 개발 · 검증 루프

타 파트(시선·음성·세그멘테이션)가 아직 통합되지 않은 상태에서도 Part 3는 아래 순서로 독립 개발할 수 있습니다.

1. **오프라인 합동 Mock**: `MockDsrControllerNode` + `MockOnRobotRGNode` 위에서 가짜 `GraspTarget` / `TaskCommand`를 주입해 `HANDOVER` / `PLACE_ON` / `TIDY` / 중간 취소(Fail-Hold) / 외력 감지를 100% 자동 검증
2. **`virtual` 브링업 검증**: `m0609_rg2_bringup` (`mode:=virtual`)에서 RViz로 경로·자세·시퀀스 시각 확인
3. **실기 클릭 E2E**: 마우스 클릭 또는 수동 JSON으로 `GraspTarget`을 넣어 실기 `M0609 + RG2` 검증
4. **타 파트 연결**: Part 2의 `/selected_object`(또는 `grasp/target`)와 Part 4의 `TaskCommand` 토픽/액션만 리매핑해 바로 통합
