# 고급 조작 확장 로드맵: 지식 표현(Neo4j · 온톨로지 · 3DSG) · 장애물 회피 · 6DoF 파지 · Closed-loop

Wave 1(정적 테이블 · Top-down 파지 · 고정 구역 · Supervisory-loop) 이후, **장애물 회피 · 물체 특징별 파지 전략 · 복합 환경 추론 · 실행 중 환경 변화(Closed-loop) 대응**으로 확장하기 위한 기술 조사 및 준비 설계 문서입니다.

---

## 1. 환경 · 물체 · 동작 지식 표현: Neo4j vs YAML 온톨로지 vs KnowRob vs 3D 씬 그래프

다른 팀·학계·실무에서 물체 특성, 공간 관계, 동작 규칙을 저장·추론하는 대표 방식 4가지를 비교합니다.

### 1.1 기술 비교표 (실무 · 논문 기준)

| 접근 방식 | 대표 도구 / 논문 | 강점 | 한계 / 주의점 | `cobot2` 적합 단계 |
| --- | --- | --- | --- | --- |
| **경량 파일 온톨로지 + 인메모리 씬 그래프** | YAML/JSON + Python 클래스 계층 | 별도 DB 서버/JVM 불필요, Git 버전 관리·단위 테스트 용이, 조회 지연 < 0.1 ms | 다중 세션 이력 축적, 복잡한 멀티홉(multi-hop) 관계 질의·GraphRAG에 약함 | **Wave 1.5 (즉시 적용)** |
| **속성 그래프 DB (LPG)** | **Neo4j** + Cypher + `n10s`(Neosemantics) + GraphRAG | ① ROS 2 `TF2`/객체 속성 구조와 1:1 매핑<br>② 공간 관계(`ON`, `NEXT_TO`, `BLOCKING`) + 어포던스 + **과거 실행 성공/실패 이력** 영속 저장<br>③ LLM/VLM **GraphRAG** 연동으로 할루시네이션 감소 | ① JVM/컨테이너 상시 메모리(~0.5–1 GB) 및 운영 복잡도<br>② **실시간 제어 루프(30~100 Hz) 안에 DB 쿼리 금지** — 반드시 고수준 계획(1~5 Hz) 계층에만 사용 | **Wave 2 (다중 물체 · 이력 · LLM 연동 시)** |
| **형식 논리 온톨로지 (RDF / OWL)** | **KnowRob**, University of Bremen (ICRA 2025 *3D Scene Graphs + Robot Ontologies / USD*) | 엄밀한 자동 추론(Reasoner), 표준화된 USD·URDF 의미 매핑, 미지 복합 명령("아침 준비") 분해 | Prolog/OWL 학습 곡선 높고 스키마 변경 비용이 큼 | 참고 패턴 (필요 시 Neo4j `n10s`로 경량 도입) |
| **개방 어휘 3D 씬 그래프 (3DSG)** | **SayPlan** *(CoRL 2023/2024)*, **ConceptGraphs** *(ICRA 2024)*, **Hydra** *(MIT)*, **RoboEXP** *(2024)* | RGB-D + 세그멘테이션으로 동적 공간 관계(`cup ON tray`, `bottle BLOCKING mug`) 자동 구축, LLM 컨텍스트 압축, 기대 상태 vs 실측 상태 비교로 **실패 감지 & 재계획** | 고정 테이블 수준에서는 풀 Hydra까지 불필요 — `/seg/detections_3d` 기반 경량 씬 그래프로 축소 적용이 효율적 | **Wave 2 (동적 공간 관계 · 빈 슬롯 · 실패 재계획)** |

### 1.2 `cobot2` 권장 아키텍처: 백엔드 교체 가능한 공통 그래프 스키마

1차부터 Neo4j 컨테이너에 강하게 묶이기보다, **공통 지식 질의 인터페이스(`SceneKnowledgeStore`)와 그래프 스키마를 먼저 고정**해 두면 1.5차(YAML/인메모리) → 2차(Neo4j) 전환 시 상위 플래너와 `TaskExecutor` 코드를 건드리지 않고 백엔드만 교체할 수 있습니다.

```text
[Node 종류]
  (:ObjectClass {name, parent})          # Container -> OpenContainer -> Cup
  (:ObjectInstance {id, label, base_mm, width_mm, height_mm, state})
  (:Property {name})                     # liquid_filled, fragile, deformable, sharp
  (:Affordance {name})                   # top_grasp, side_grasp, push_slide, press
  (:Zone {name, base_pose_mm, capacity}) # user_handover, tidy_tray_slot_0
  (:Episode {task_id, action, status, error_code, force_n})

[Edge 종류]
  (inst)-[:INSTANCE_OF]->(cls)-[:SUBCLASS_OF]->(parent)
  (cls)-[:HAS_PROPERTY]->(prop)
  (cls)-[:AFFORDS {preferred_force_n, approach}]->(aff)
  (instA)-[:ON | NEXT_TO | BLOCKING]->(instB)
  (inst)-[:LOCATED_IN]->(zone)
  (ep)-[:ACTED_ON {outcome}]->(inst)
```

- **역할 분리 원칙**:
  - **지식 저장소 (YAML 또는 Neo4j, 1~5 Hz 계획 계층)**: 태스크 시작 전 1회 질의해 `Constraints`, 허용 파지 전략, 차단 장애물 목록(`BLOCKING`), 빈 정리 슬롯을 산출합니다.
  - **제어 실행기 (`robot_tasks.py`, 30~100 Hz)**: DB를 직접 호출하지 않고, 계획 계층이 내려준 정적 스냅샷(`TaskCommand` + `Constraints`)만 실행합니다.

---

## 2. 장애물 회피 & 이동 알고리즘 (MoveIt 2 + OctoMap)

### 2.1 현재 환경 준비 현황 확인
- 현재 워크스페이스 환경에 **`ros-jazzy-moveit-*` 2.12.4** (`OMPL`, `CHOMP`, `STOMP`, `moveit_ros_move_group`, `moveit_ros_occupancy_map_monitor`)와 `dsr_moveit2/dsr_moveit_config_m0609`가 이미 설치되어 있습니다.
- `ros-jazzy-moveit-servo`는 필요 시 추가 설치합니다.

### 2.2 실무 적용 시 핵심 주의점 3가지
1. **통합 URDF 기반 SRDF 필수**:
   - `dsr_moveit_config_m0609`는 **M0609 팔 단독 URDF** 기준이므로, 그대로 쓰면 RG2 그리퍼와 손목 D435i 브라켓의 충돌을 계산하지 못합니다.
   - `m0609_rg2_bringup`의 통합 URDF(팔 + RG2 + 브라켓 + D435i) 기준으로 전용 MoveIt 설정(`m0609_rg2_moveit_config`)을 구성해야 합니다.
2. **OctoMap 해상도와 Self-Filter**:
   - D435i 점군(`/camera/depth/color/points`)으로 실시간 OctoMap을 갱신할 때 복셀 해상도는 **`2~4 cm`**가 CPU 부하와 회피 정밀도의 현실적 균형점입니다.
   - 로봇 링크 **Self-filter**를 반드시 활성화해야 손목 카메라가 자기 링크를 장애물로 오인해 멈추는 현상을 방지할 수 있습니다.
3. **하이브리드 `ArmStep` 통합 (`MoveItBackend`)**:
   - 모든 짧은 접근·하강을 MoveIt으로 돌리면 경로가 불필요하게 돌아가므로, `ArmStep`의 `TrajectoryGenerator` 슬롯에 **`MoveItBackend`**를 추가해 **장거리 이동(`TRANSPORT`)이나 장애물(`BLOCKING`)이 감지된 구간만 MoveIt 곡선 궤적**으로 생성하고, 직전 정밀 하강(`DESCEND`)은 직선(`amovel`) + 외력 감시를 유지합니다.

---

## 3. 물체 특징별 6DoF 파지 방식 확장

현재 Part 2(`grasp_select.py`: PCA 2D + Cornell)는 위에서 내려다보는 **2.5D Top-down**에 최적화되어 있어, 측면 파지(큰 컵·병·손잡이)나 기울어진 물체에 한계가 있습니다.

| 모델 계열 | 입력 | 특징 | ROS 2 손목 카메라 적용 포인트 |
| --- | --- | --- | --- |
| **Contact-GraspNet** | 부분 점군 + 세그멘테이션 마스크 | 미지 물체·복잡한 클러터에서 6DoF 접촉점 분포 예측, 커뮤니티 ROS 2 래퍼 다수 | 세그멘테이션 마스크로 타깃 점군만 추출해 추론 속도 확보 |
| **AnyGrasp** | RGB-D 점군 | GraspNet-1B 기반, 강체/유연 물체 모두 강건, 시간적 일관성 우수 (`anygrasp_ros`) | 4060 GPU에서 실시간성 양호, 라이선스 확인 필요 |
| **GraspGen** | 점군 + 그리퍼 모델 | 확산 트랜스포머 기반, 다중 그리퍼(RG2 포함) 일반화 | TensorRT 최적화 시 저지연 추론 가능 |

- **선행 계약 확장 (`GraspTarget`)**: 1차 `camera_mm`/`angle_deg` 하위 호환을 유지하면서, 2차에 선택 필드 `approach_type: "top" | "side" | "custom"` 및 `grasp_candidates_6d: [{pose_6d, score, width_mm}]`를 열어 두면 MoveIt IK + 충돌 검사를 통과하는 1순위 후보를 자동 선택할 수 있습니다.

---

## 4. 실행 중 환경 변화 대응: Closed-loop 제어 전략

### 4.1 현재 `dsr_controller2` 저수준 준비도 (로컬 코드 확인 완료)
`~/cobot2_ws/src/doosan-robot2/dsr_controller2/src/dsr_controller2.cpp`에 이미 Closed-loop용 서비스·토픽이 모두 구현되어 있습니다:
- **순응/힘 제어 (`ControllerType.COMPLIANCE`)**:
  - `/dsr01/dsr_controller2/force/task_compliance_ctrl` (6축 강성 조절)
  - `/dsr01/dsr_controller2/force/set_desired_force` (방향별 목표 힘 추종)
- **실시간 연속 스트리밍 (`ControllerType.SERVO_STREAM`)**:
  - `/dsr01/dsr_controller2/servol_stream`, `servol_rt_stream` (위치 증분 스트림)
  - `/dsr01/dsr_controller2/speedl_stream`, `speedl_rt_stream` (데카르트 속도 스트림)

### 4.2 대표 Closed-loop 기법 비교 (2024–2025 기준)

| 기법 | 핵심 원리 | 학습 필요 | 주기 | 적합한 보조공학 구간 |
| --- | --- | --- | --- | --- |
| **Look-then-Move 재관측 + Compliance** | 접근 상공 1회 재측정 + 접촉 구간 `task_compliance_ctrl` | 없음 | 1~5 Hz (외부) + 제어기 내부 순응 | **Stage 1 (단기)**: 컵 내려놓기, 가벼운 오차 흡수 |
| **Hybrid Visual Servoing (IBVS+PBVS) + MoveIt Servo** | RGB-D 특징/3D 오차 → Jacobian 속도 명령 → `speedl_stream` + OctoMap 충돌 감속 | 없음 | 20~50 Hz (시각) / 100 Hz+ (서보) | **Stage 2 (중기)**: 밀리는 물체 추적, **움직이는 사용자 손 위치로 동적 `HANDOVER`** |
| **ReKep** *(Huang et al., CoRL 2024)* | VLM이 3D 키포인트 제약 Python 함수 생성 → 실시간 최적화 $SE(3)$ 출력 | Zero-shot | ~10 Hz | **Stage 2–3**: 물 따르기(`POUR_TILT`), 복잡한 자세 제약 |
| **ACT / Diffusion Policy / SmolVLA** | MCAP→LeRobot 데이터로 손목 RGB + 상태 → 행동 청크 직접 예측 | 오프라인 시연 필요 | 10~30 Hz | **Stage 3**: 유연 물체, 비정형 파지 |
| **HIL-SERL / Residual RL** *(Luo et al., 2024–2025)* | 기본 제어기/시각 서보 위에 사람 개입 기반 온라인 오프폴리시 RL | 1~2.5시간 실기/시뮬 | 10~20 Hz+ | **Stage 3**: 정밀 삽입(`INSERT`), 서랍·뚜껑 등 접촉 고난도 스킬 |

### 4.3 `cobot2`에서의 3단계 점진적 전환 경로
1. **Stage 1 (Wave 1.5 — 실기 직후)**: `m0609_arm.py`에 `set_compliance()` / `release_compliance()`를 추가해 `ControllerType.COMPLIANCE`를 활성화하고, 파지 직전 상공(`above`)에서 1회 재관측(Pre-grasp re-centering)을 붙입니다.
2. **Stage 2 (Wave 2)**: `m0609_arm.py`에 `stream_speedl()`을 추가해 `ControllerType.SERVO_STREAM`을 열고, 손목 D435i(타깃 정렬)와 외부 웹캠(사용자 손 위치 추적) 기반 PBVS/IBVS + MoveIt Servo 충돌 감속을 적용합니다.
3. **Stage 3 (Wave 3)**: `BagRecorder(profile="train")`로 실기 + Isaac Sim(MimicGen/DART) 데이터를 축적한 뒤 `mcap_to_lerobot.py`로 변환해 접촉·비정형 구간만 `ArmStep`의 `Generator`를 학습 정책으로 교체합니다. 이때 최하단 `StopFlags` 안전 가드레일(`safety_max_force_n`, `workspace_bounds`, `cancel_event`, Fail-Hold)은 그대로 유지합니다.
