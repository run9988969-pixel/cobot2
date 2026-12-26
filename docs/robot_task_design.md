# 로봇팔 Task 실행 상세 설계서 (`ArmStep` + `GripStep` + `BagRecorder`)

보조공학 로봇팔(`M0609 + RG2 + D435i`)에서 **1차 알고리즘 동작을 안전하게 확보하면서도, 추후 Closed-loop 제어 · MoveIt 2 · VLM · 모방학습(IL) · 강화학습(Residual RL) · Isaac Sim 데이터 증폭으로 자연스럽게 확장**할 수 있도록 설계한 문서입니다.

---

## 1. 핵심 설계 철학

1. **액추에이터 기준 2-원자 통일 모델 (`ArmStep` + `GripStep`)**
   - FrankaPy *(Zhang et al., 2020)* 의 모듈 분리(`TrajectoryGenerator` + `FeedbackController` + `TerminationHandler`)를 채택하되, 1차 실행 백엔드는 M0609 내장 보간기(`amovel` + RT 외력 감시)로 안정성을 확보합니다.
   - HRI 맥락(음성·버튼·시선)은 동작 계층에 넣지 않고 추상 이벤트(`external_signal`)로만 분리합니다.
2. **안전 가드레일은 최하단 고정**
   - 1차 알고리즘이든 추후 IL/RL 정책이든 `M0609Arm`·`RG2Gripper`의 작업 영역, 외력 상한, 취소 시 **Fail-Hold** 가드를 통과해야 합니다.
3. **실행은 프리미티브로, 녹화는 Raw MCAP 저수준 + 원본 맥락으로**
   - 특정 학습 모델 포맷에 종속되지 않도록 `rosbag2_py`로 Raw MCAP 1종만 수집하고, 학습 시 모델별 변환 어댑터로 사후 조립합니다.

---

## 2. 통일 원자 프리미티브 구조

### 2.1 `ArmStep` (팔 이동 · 자세 유지 · 외력 감시)

별도의 `hold_until` 같은 예외 프리미티브를 두지 않고, **모든 팔 동작을 3부품 조합 1개 모델로 통일**합니다.

```text
ArmStep = Generator (목표/유지) + Controller (제어 방식) + Termination (정상 종료 조건) + Constraints (실행 제약)
```

| 부품 | 1차 구현 (Supervisory-loop) | 2·3차 확장 (Closed-loop / 학습) |
| --- | --- | --- |
| **Generator** *(어디로 / 무엇을)* | `TargetPose(6D)`, `TargetJoints(6D)`, `HoldCurrent` *(변위 0 유지)* | `MoveItBackend` *(장애물 회피 곡선)*, `ServoPolicy` *(MAPLE `Atomic` Δ 스텝, ACT/Diffusion/Residual RL)* |
| **Controller** *(가는 동안 제어)* | `POSITION` (`amovel` / `amovej`, `sync_type=1`) | `COMPLIANCE` (`TaskComplianceCtrl` / `SetDesiredForce`), `SERVO_STREAM` (`servol_stream` / `speedl_stream`) |
| **Termination** *(정상 완료 조건)* | `ReachPose(pos_tol_mm, rot_tol_deg)` *(6D 전체)*<br>`ForceExceed(axis_or_vec, threshold_n)` *(축·벡터 일반화)*<br>`ExternalSignal(event)` *(추상 외부 트리거)*<br>`Timeout(s)`, `AnyOf(...)` | 시각 서보 정렬 완료, 학습된 성공 판별기(Success Classifier) |
| **Constraints** *(지켜야 할 규칙)* | 속도(`vel`), `keep_level`, `safety_max_force_n`, `workspace_bounds` | Closed-loop 실시간 오차 목표(ReKep 제약), 잔차(Residual) 클램프 |

- **`Termination`의 축 일반화**: `ReachPose`는 Z 전용이 아니라 **6D 전체**이며, `ForceExceed`는 `-Z`(내려놓기/버튼 누르기), `+X`/`-Y`(밀기/벽면 정렬), `norm`(당김·충돌 감지) 등 **임의 방향 벡터**를 지원합니다.
- **정상 종료 vs 비상 정지 구분**:
  - `Termination`의 `ForceExceed`(예: `-Z` 8 N 소프트 터치, 당김 4 N)는 **의도된 정상 완료**입니다.
  - `Constraints.safety_max_force_n`(예: 20 N) 초과는 **비상 정지(`ArmForceExceeded`)** 로 분기합니다.

### 2.2 `GripStep` (그리퍼 폭 · 힘 제어 + 사후 검증)

```python
GripStep(
    width_mm=0.0,        # 목표 폭 (0..110 mm)
    force_n=15.0,        # 목표 파지력 (onrobot-ros2 fork max_effort 반영)
    expect_object=True,  # Post-condition: True면 닫힌 뒤 grip_detected=False 시 GRASP_MISSED
)
```

- `expect_object=True`: 파지(`pick`) 단계에서 빈손 실패를 즉시 감지
- `expect_object=False`: 버튼 누르기(`PRESS`)·밀기(`PUSH_SLIDE`) 준비로 빈손 닫기 허용

### 2.3 `constraints` 규격 (정적 규칙 → VLM/Closed-loop 공통 언어)

| 그룹 | 필드 | 역할 |
| --- | --- | --- |
| **자세 · 경로** | `keep_level`, `approach_clearance_mm`, `delivery_yaw_offset_deg` | 물 든 컵 수평 유지, 도구 손잡이 사용자 방향 회전 |
| **속도 · 힘** | `travel_speed_mm_s`, `descend_speed_mm_s`, `grip_force_n`, `touch_force_n`, `pull_threshold_n` | 물체 재질별 파지력(`8~25 N`)·접촉력(`5~10 N`) 조절 |
| **안전 · 복구** | `safety_max_force_n`, `fail_hold` *(기본 `True`)*, `max_retries`, `workspace_bounds` | 하드 안전 상한 및 중단 시 물체 낙하 방지 |

- 1차에는 물체 라벨 기반 기본 룰 테이블(`cup` → `keep_level=True`)로 채우고, 2차에는 VLM이 장면 이미지·발화 원문을 보고 `constraints` JSON을 생성하도록 확장합니다.

---

## 3. 태스크 카탈로그 (넓은 정의 · 단계적 구현)

`SkillRegistry`에 전체 태스크 계약을 먼저 열어 두고, 미구현 항목은 `NOT_IMPLEMENTED`를 반환하며 단계적으로 채웁니다.

| Wave | 태스크 | `ArmStep` + `GripStep` 레시피 | 비고 |
| --- | --- | --- | --- |
| **Wave 1 (1차 착수)** | **`HANDOVER`**<br>(`"가져다 줘"`) | `pick` → `ArmStep(전달구역, keep_level)` → **`ArmStep(HoldCurrent, AnyOf(Force("norm", pull_n), ExternalSignal))`** → `GripStep(open)` → `ArmStep(후퇴)` | 하이브리드 해제(외력 당김 OR 상위 확인 시그널) |
| **Wave 1** | **`PLACE_AT`**<br>(`"여기에 놔 줘"`) | `pick` → `ArmStep(목적지 상공)` → **`ArmStep(목적지, AnyOf(ReachPose, Force("-z", touch_n)))`** → `GripStep(open)` → `ArmStep(상승)` | 지정 위치 + 소프트 터치 복합 종료 |
| **Wave 1** | **`PLACE_ON_OBJECT`**<br>(`"~ 위에 올려 줘"`) | `pick` → 2차 대상 물체 상면 정렬 → **`ArmStep(상면 목표, AnyOf(ReachPose, Force("-z", touch_n)))`** → `GripStep(open)` → `ArmStep(상승)` | 2차 `GraspTarget` 상면 `z_top` 기반 |
| **Wave 1 → 2** | **`TIDY`**<br>(`"정리해 줘"`) | 정리 트레이 슬롯 관리자 + `PLACE_AT` | Wave 1 단일 물체 → Wave 2 다중 슬롯 순차 루프 |
| **Wave 1** | **`RETURN_LOOKOUT`** | `ArmStep(TargetJoints(lookout_joints), ReachPose)` | 관찰 자세 복귀 |
| **Wave 2 (확장)** | **`PUSH_SLIDE`** | `GripStep(close, expect_object=False)` → 측면 접근 → `ArmStep(목표, AnyOf(ReachPose, Force(axis, limit)))` | 12 mm 미만 파지 불가 물체 끌어오기 |
| **Wave 2** | **`PRESS`** | `GripStep(close, expect_object=False)` → 버튼 상공 → `ArmStep(하강, Force("-z", press_n))` → 복귀 | 버튼/스위치 누르기 |
| **Wave 2** | **`POUR_TILT`** | 파지 후 기울이기 + VLM/ReKep 제약 연동 | 2차 연구 항목 |
| **Wave 3 (학습 교체)** | **접촉 · 비정형 스킬** | `ArmStep`의 `Generator`만 **ACT / Diffusion Policy / Residual RL** 로 교체 | 유연 물체 파지, `INSERT`, 서랍/뚜껑, 적응형 핸드오버 |

---

## 4. 단계별 중단 · 안전(Fail-Hold) 복구 전이표

어느 단계에서든 `cancel_event` 또는 `safety_max_force_n` 초과가 발생하면 즉시 `arm.stop()`을 실행하고, **`fail_hold=True` 기본 정책으로 그리퍼를 열지 않고 파지 상태를 유지**합니다.

| 중단 시점 (`phase`) | `holding_object` | 즉시 조치 | 권장 복구 동작 (`RECOVER`) |
| --- | --- | --- | --- |
| `PRECHECK` / `APPROACH` / `DESCEND` | `False` | 즉시 `arm.stop()` | 수직 안전 상승 후 `RETURN_LOOKOUT` |
| `GRASP` | 확인 필요 (`grip_detected`) | `gripper.cancel()` + `arm.stop()` | `GRASP_MISSED`면 `GripStep(open)` → 상승(옵션 재시도) |
| `LIFT` / `TRANSPORT` / `DELIVER` | **`True` (Fail-Hold)** | 즉시 `arm.stop()`, **그리퍼 유지** | 상위 UI/음성으로 `"잡고 있는 물체를 내려놓을까요 / 그대로 전달할까요?"` 확인 후 안전 배치 또는 해제 |
| `RELEASE` / `RETREAT` | `False` | 즉시 `arm.stop()` | 안전 확인 후 `RETURN_LOOKOUT` |

---

## 5. 구역 · 파라미터 외부화 (`config/zones.yaml` 초안)

하드코딩을 피하기 위해 작업 공간과 구역 좌표는 별도 YAML로 관리합니다.

```yaml
workspace:
  floor_z_mm: 99.0           # 실기 --floor 실측값으로 갱신
  area_x_mm: [200.0, 650.0]
  area_y_mm: [-350.0, 350.0]
  lookout_joints_deg: [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]

zones:
  user_handover:
    base_pose_mm: [480.0, 0.0, 380.0, 0.0, 135.0, 0.0]
  place_default:
    base_pose_mm: [420.0, 200.0, 160.0, 0.0, 180.0, 0.0]
  tidy_tray:
    slots_base_pose_mm:
      - [360.0, -220.0, 150.0, 0.0, 180.0, 0.0]
      - [460.0, -220.0, 150.0, 0.0, 180.0, 0.0]
```

---

## 6. 데이터 녹화 · 재생 · 학습 전환 파이프라인 (`rosbag2_py` Raw MCAP)

### 6.1 수집 · 재생 계층 (`BagRecorder` / `BagReplayer`, CLI 미사용)

ROS 2 Jazzy 기본 `rosbag2_py` (`SequentialWriter` / `SequentialReader`, 스토리지 `mcap`)를 파이썬 코드로 직접 제어합니다.

- **실행기가 함께 기록하는 내부 맥락 토픽 (JSON `std_msgs/String`)**:
  - `/cobot2/episode_context`: `task_id`, **사용자 발화 원문(`raw_utterance`) + 대화 이력**, 시선 원문(`target_uv`/3D ray), `GraspTarget`(물체 기준 상대 좌표 포함), `constraints`, 환경(`real`/`virtual`/`isaac_sim`)
  - `/cobot2/primitive_cmd`: 각 `ArmStep`/`GripStep` 파라미터 및 의도된 제어 목표(`u_base`)
  - `/cobot2/task_event`: `phase` 전이, `success`, `error_code`, `holding_object`, **사람 취소/개입 시점**
- **프로필 기반 선택 녹화**:
  - `profile="debug"`: `/rt_topic/*`, `/onrobot/status`, `/cobot2/task_event`, `/cobot2/primitive_cmd` *(경량, 이미지 제외)*
  - `profile="train"`: 위 항목 + `/camera/color/image_raw`(또는 compressed), 선택 `/camera/aligned_depth_to_color/...`, `/camera/color/camera_info`, `/seg/detections`(주변 객체 맥락), `/cobot2/episode_context`
- **재생 어댑터 (`BagReplayer`)**: `SequentialReader`로 원하는 토픽만 골라 재발행해 RViz/Mock 디버깅에 활용합니다.

### 6.2 오프라인 모델별 변환 어댑터 (사후 조립)

Raw MCAP에 손실 없이 저장한 뒤, 학습 모델이 정해지면 오프라인 변환기로 조립합니다.

| 변환기 | 입력 (MCAP) | 출력 용도 |
| --- | --- | --- |
| `mcap_to_lerobot.py` | 20~50 Hz 동기화 `wrist RGB` + `state(q, dq, tcp, force, gripper)` + `action(Δpose, grip)` | **ACT / Diffusion Policy / SmolVLA** (`LeRobot` Parquet + MP4) |
| `mcap_to_vlm_sft.py` | `raw_utterance` + `wrist RGB` + `seg/detections` → `constraints` / 계획 JSON | **VLM 맥락 판단 · 제약 생성** |
| `mcap_to_csv.py` | `rt_topic` + `onrobot/status` + `task_event` | 디버깅 그래프 · 리포트 |

### 6.3 직선 이동 데이터 한계 완화 & 시뮬레이션 활용 전략

- **사후 노이즈 덮어쓰기 지양**: 녹화된 포즈에 임의 노이즈를 더하면 손목 카메라 이미지와 행동이 어긋납니다(Visual-Action Mismatch).
- **실행 시점 다양화 (실기 + Isaac Sim)**: 시작 자세, 접근 각도, 경유 높이, 물체 배치를 바꿔 실제 실행하며 녹화하고, 의도적 오프셋(`±1~3 cm`) 후 중심으로 보정해 잡는 **복구 궤적(DART 패턴)** 을 섞습니다.
- **MoveIt 2 백엔드 전환**: 테이블 장애물 회피가 필요할 때 `ArmStep`의 `Generator`를 `MoveItBackend`로 교체하면 자연스러운 곡선 회피 궤적 데이터도 자동 축적됩니다.
- **시뮬레이션 증폭 & 잔차 학습**: Isaac Sim(ROS 2 Bridge로 ABI 격리)에서 물체 중심 서브태스크 기준 도메인 랜덤화로 대량 데이터를 증폭하고(MimicGen 패턴), 접촉 구간만 Residual RL / HIL-SERL로 정밀화합니다.

---

## 7. 참고 문헌 및 프레임워크

- **Kroemer et al. (JMLR 2021)** — *A Review of Robot Learning for Manipulation*: 스킬 프리미티브(사전조건·제어기·종료조건·파라미터) 정식화
- **FrankaPy** *(Zhang et al., 2020)* — `Skill = TrajectoryGenerator + FeedbackController + TerminationHandler` 모듈 분리
- **MAPLE** *(Nasiriany et al., ICRA 2022)* — 행동 프리미티브(`Reach`/`Grasp`/`Push`/`Open`/`Atomic`) + 계층적 RL
- **MimicGen** *(Mandlekar et al., CoRL 2023)* & **Isaac Lab Mimic** — 물체 중심 서브태스크 기반 소수 시연 → 대규모 시뮬 데이터 증폭
- **Residual RL** *(Johannink et al., ICRA 2019)* & **HIL-SERL** *(Luo et al., 2024~2025)* — 기본 제어기 위 미세 잔차 학습 및 사람 개입 결합
- **ReKep** *(Huang et al., CoRL 2024)* — VLM 기반 3D 키포인트 제약(`constraints`) 생성 + 실시간 Closed-loop 최적화
