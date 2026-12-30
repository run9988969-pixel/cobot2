# 보조공학 로봇팔 프로젝트 시스템 아키텍처

몸이 불편한 사용자의 일상 작업을 보조하는 로봇팔 프로젝트의 전체 구조, 공통 비전·카메라 모듈 구성, 팀 브랜치 자산 정리, 통합 리스크 및 단계별 진행 방식을 정리한 문서입니다.

- **대상 하드웨어**: Doosan M0609, OnRobot RG2 그리퍼, Intel RealSense **D435i** (wrist cam), 별도 웹캠, 마이크
- **컴퓨팅 환경**: 4060 컴퓨터(GPU/실기 제어 중심) + 다른 노트북(보조/UI/개발용)
- **기본 시나리오**: 웹캠 기반 시선 추적 + 세그멘테이션으로 목표 물체 선택 → 음성 명령(`가져다 줘`, `올려 줘`, `정리해 줘`, `멈춰/취소`)으로 실행
- **ROS 2 환경**: Ubuntu 24.04 / ROS 2 Jazzy (DDS: 유선 스위치 기반 로컬 LAN 권장, Wi-Fi는 보조 용도)
- **네트워크/DDS 주의**: 대용량 RGB/Depth/`PointCloud2` 전송 시 커널 IP 단편화(`IpReasmFails`) 드롭을 막기 위해 CycloneDDS `FragmentSize=1400B`, `MaxMessageSize=65500B`, 소켓 버퍼 `64MB` 이상 설정을 권장합니다.

> **파일명 안내**: `feat/modular-grasp` 브랜치의 `docs/architecture.md`(모듈 구조·파지점 채점 상세 설명)와 충돌을 피하기 위해 전체 시스템 아키텍처 문서는 `docs/system_architecture.md`로 분리합니다.

---

## 1. 전체 설계 원칙

1. **시선과 음성의 역할 분리 (오작동 방지)**
   - **시선**: 연속적이고 노이즈가 있으므로 **후보 물체 지목 + 시각 피드백**에만 사용합니다.
   - **음성**: `"가져다 줘"` 등 명령을 **확정 트리거**로 사용해 쳐다보기만 해도 로봇이 움직이는 오선택(Midas Touch)을 방지합니다.
2. **Look-then-Move 고정 측정**
   - 로봇이 관찰 자세로 정지했을 때만 D435i depth/점군을 다중 프레임으로 모아 파지 포즈를 확정합니다.
3. **ROS 껍데기와 순수 Python 로직 분리 + 범용 모듈 내재화**
   - 세그멘테이션(`universal_seg_tools`), 웹캠 퍼블리셔(`camera_publisher`), zero-`cv_bridge` 변환 등 재사용 가능한 모듈은 별도 외부 워크스페이스 의존 없이 `cobot2` 내부 패키지로 임베드/구조화합니다.
   - 파지 채점·시선 추정·기하 연산 같은 핵심 로직은 ROS 의존성을 배제해 단독 테스트/교체가 가능하게 유지합니다.
   - **협업 경계 원칙**: 하드웨어(그리퍼 등) 제어와 상태 조회는 기본적으로 ROS 인터페이스(`/onrobot/*` 등)를 통해 진행합니다. 만약 경계를 넘어 하위 통신(Modbus 등)을 직접 다뤄야 한다면, 충돌이나 시뮬·실기 호환성 영향을 고려해 **먼저 필요한 이유를 정리하고 팀원과 상의**합니다.
4. **단계적 검증**
   - 시선·음성을 한 번에 붙이지 않고, `클릭 선택 Pick & Place` → `시선 교체` → `음성/FSM 통합` → `고도화` 순서로 각 단계를 독립 검증합니다.

---

## 2. 시스템 아키텍처

```mermaid
flowchart LR
  subgraph Input["입력 계층"]
    D435i["D435i Wrist Cam (RGB + Aligned Depth + CameraInfo)"]
    WEBCAM["별도 웹캠 (camera_publisher)"]
    MIC["마이크 (사용자 음성)"]
  end

  subgraph Perception["인식 계층 (공통 비전 모듈 + 시선/음성)"]
    SEG["seg_node (YOLOE / FastSAM)"]
    M3D["mask_to_3d_node (target 선택 -> 점군 복원)"]
    GAZE["gaze_selector (UniGaze-B 3D 시선 벡터 + 좌표 어댑터)"]
    STT["voice_intent_node (STT + 의도/슬롯 파싱)"]
  end

  subgraph Core["제어 및 오케스트레이션 (cobot2)"]
    FSM["task_orchestrator (FSM: 확인/실행/취소)"]
    UI["user_ui (오버레이/선택 표시/안내/취소키)"]
    GRASP["grasp_planner (TF2 base_link + 다중 후보 파지 채점 + 장애물 검사)"]
    EXEC["motion_gripper_adapter (dsr_controller2 + onrobot_rg_control)"]
  end

  D435i --> SEG
  D435i --> M3D
  SEG -->|"seg/label_map, seg/detections"| M3D
  SEG -->|"seg/overlay"| UI
  WEBCAM --> GAZE
  GAZE -->|"타깃 선택 (seg/target_uv 등)"| M3D
  GAZE -->|"응시 상태"| UI
  MIC --> STT
  STT -->|"{action, target, dest, cancel}"| FSM
  M3D -->|"seg/target_cloud, seg/detections_3d"| GRASP
  M3D -->|"선택 라벨/상태"| FSM
  FSM -->|"확인/안내"| UI
  FSM --> GRASP
  GRASP -->|"GraspPose + 안전 검사 결과"| EXEC
  EXEC -->|"완료/실패/힘 이벤트"| FSM
```

### 시선 추적 방식과 파이프라인 호환성

현재는 팀의 시선 추적 브랜치(`feat/eye-tracking`, `feat/camera-calibration`)에서 진행 중인 **3D 시선 벡터 추정 방식**을 기본으로 추진합니다.

- 시선 모듈(또는 얇은 어댑터)이 최종적으로 **D435i 기준 타깃 선택**(`seg/target_uv` 픽셀 좌표, 또는 `detections_3d` 기반 최근접 객체 ID)만 맞춰 출력하면, **`seg_node` → `mask_to_3d_node` → 음성 → FSM → 파지 → 로봇/그리퍼 제어 파이프라인은 동일하게 유지**됩니다.
- 방식에 따라 달라지는 부분은 아래 경계 계층으로 한정됩니다.
  - **어댑터/좌표 변환**: 외부 3D 공간 좌표로 시선 교점을 구하는 경우 `웹캠 ↔ 로봇/작업대 외부 캘리브레이션`과 `base_link → D435i (u, v)` 재투영(또는 3D 최근접 객체 선택 모드 추가)이 필요합니다.
  - **캘리브레이션/UI**: 외부 캘리브레이션 중심인지, 화면 응시 보정 중심인지에 따라 초기 보정 절차와 UI 역할이 달라집니다.
- *참고(대안)*: 추후 필요 시 모니터에 D435i 오버레이 영상을 띄우고 웹캠 시선을 화면 `(u, v)`로 매핑해 `seg/target_uv`에 직접 연결하는 **화면 기반 시선 추적(Screen-space gaze)** 방식도 고려할 수 있습니다. (손목 카메라 자세가 바뀌어도 화면-픽셀 매핑이 유지되며, 외부 3D 캘리브레이션 부담을 줄일 수 있음.)

---

## 3. 노드 배치 가이드 (역할 기준)

특정 PC의 IP나 개별 노트북 사양에 종속되지 않도록 **역할 기준으로 분리**합니다.

| 실행 위치 | 권장 배치 노드 | 비고 |
| --- | --- | --- |
| **4060 컴퓨터** *(GPU / 실기 연결)* | `m0609_rg2_bringup`, RealSense D435i 드라이버, `seg_node` (`cuda:0`), `mask_to_3d_node`, 시선 추적(`UniGaze-B` 등 GPU 모델), `voice_intent_node`(GPU STT 시), `grasp_planner`, `motion_gripper_adapter` | 대용량 RGB-D 처리, GPU 추론, 로봇/그리퍼 제어 지연 최소화 |
| **다른 노트북** *(보조 / UI / 개발)* | `user_ui`(시각 확인·오버레이·취소 키), 원격 RViz2 모니터링, 필요 시 웹캠 `camera_publisher` 및 경량 CPU 시선 추적(MediaPipe) | PC 간 이미지 전달이 필요한 토픽만 `compressed` 전송 사용 권장 |

> 실제 배치 시 USB 장치(D435i, 웹캠, 마이크)가 어느 PC에 물리적으로 연결되는지에 따라 해당 퍼블리셔 노드 위치는 자유롭게 옮길 수 있습니다.

---

## 4. 모듈 구성 (공통 내재화 모듈 vs `cobot2` 고유 자산)

### 4.1 프로젝트에 임베드할 공통 비전·카메라·DDS 모듈

별도 외부 워크스페이스 의존 없이 `cobot2` 저장소 안에서 바로 빌드·실행할 수 있도록 아래 모듈 형태로 구성합니다 (`cv_bridge` 미사용으로 ML 가상환경 ABI 충돌 회피).

| 모듈 / 설정 | 역할 | 상태 / 통합 시 확인 사항 |
| --- | --- | --- |
| `universal_seg_tools` | RGB-D → 인스턴스 세그멘테이션(`YOLOE`/`FastSAM`) → `mask_to_3d_node`(스탬프 페어링 + depth 링 버퍼 + `seg/target_uv` → `PointCloud2` / `Detection3DArray`) | `seg_node`·`mask_to_3d_node`·`seg_rgbd.launch.py`·`use_sensor_qos` 옵션까지 준비 완료. **현재 `YOLOE`/`FastSAM` 단일 프레임 + raw depth 기준**이므로 `compressedDepth`나 `YOLO-World + SAM 2` 추적이 필요하면 별도 확장 |
| `camera_publisher` | 별도 웹캠(`/dev/video*`)을 네임스페이스 분리(`user_cam` 등)로 발행 | `raw` + `compressed` 동시 발행 지원. 웹캠 연결 PC와 GPU 추론 PC를 분리할 때 사용 |
| CycloneDDS 설정 템플릿 | IP 단편화 방지(`FragmentSize=1400B`, `MaxMessageSize=65500B`, 소켓 버퍼 `64MB`) | 팀원 전체 PC에 1회 적용해 대용량 영상/점군 드롭 차단 |

**구성 방식**
- 필요한 패키지(`universal_seg_tools`, `camera_publisher`)와 DDS 설정만 `cobot2` 내부 디렉터리(`src/` 또는 `third_party/`, `config/cyclonedds/`)에 임베드해 팀원 모두가 단일 저장소만으로 실행할 수 있게 유지합니다.

### 4.2 `cobot2` 고유 자산 (브랜치별 현황)

| 출처 | 파일 / 모듈 | ROS 의존 | 활용 방향 |
| --- | --- | --- | --- |
| `feat/eye-tracking` + `feat/camera-calibration` | `gaze_screen.py`, `gaze_record.py`, `evaluate.py`, `adapters_gpu.py`, `camera_calib.py`, `gv_landmarks.py`, `gv_eval.py` | 없음 (순수 Python) | **UniGaze-B 3D 시선 벡터**(1.3°, 1.6 cm, 9칸 86%, 연구/시연용 라이선스 주의) + 보정판 없는 화각 보정(`camera_calib.py`). 추후 얇은 ROS 2 래퍼 노드로 감싸 토픽 발행 연결 |
| `feat/modular-grasp` | `grasp_select.py`, `grconvnet.py`, `grconvnet_cornell.pt`, `measurer.py`, `recognizer.py`, `view.py`, `config.py` | 없음 (순수 Python) | **3종 후보(기존/PCA/Cornell) + 안전 필터 + 100점 채점 + 히스테리시스(`KEEP`)** 로직 핵심 자산. `side_mm` 장애물 검사 포함 |
| `feat/modular-grasp` | `camera_node.py` | ROS 2 (`cv_bridge` 사용) | `compressedDepth`(12바이트 헤더 제거) 디코딩 아이디어는 유용하나, `.venv` ABI 안전을 위해 zero-`cv_bridge` 순수 NumPy 변환으로 대체 권장 |
| `main` | [`pca_2d/grasp_2d_pca.py`](../pca_2d/grasp_2d_pca.py) | 없음 (순수 Python) | `doosan_z`, RG2 기본값(`MAX_WIDTH=95mm`), 다중 프레임 원형 평균. `grasp_select.py`에서 이미 후보로 통합 중 |
| `main` / `feat/modular-grasp` | [`pick_lift.py`](../pick_lift.py) | ROS 2 + 직접 Modbus | 안전 게이트/`GetToolForce` 힘 감지/상태 확인 로직 계승, **그리퍼 제어는 브링업 ROS 인터페이스(`/onrobot/*`)로 전환** |
| `main` (과도기) | [`rg2_gripper.py`](../rg2_gripper.py) | ROS 2 (`onrobot_rg_msgs`) | 현재 `onrobot-ros2` 무수정 상태용 임시 래퍼. **`onrobot-ros2` fork 적용 후 추측 로직을 걷어내고 단순화 예정** |

> `universal_seg_tools`의 기본 백엔드는 현재 단일 프레임 `YOLOE` / `FastSAM`만 등록되어 있습니다(`YOLO-World`와 stateful `SAM 2` 추적은 아직 미구현). Look-then-Move에서는 단일 프레임 `YOLOE`로 시작하고, 추적이 꼭 필요할 때만 `recognizer.py`의 `YOLO-World + SAM 2`를 유지하거나 별도 추적 래퍼로 분리하는 편이 단순합니다.

---

## 5. 주요 토픽 / 서비스 인터페이스

| 구간 | 토픽 / 서비스 | 타입 | 비고 |
| --- | --- | --- | --- |
| Wrist Cam | `/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`, `/camera/aligned_depth_to_color/camera_info` | `Image`, `CameraInfo` | 정렬 해상도와 `camera_info` 일치 여부 확인 필수 |
| Webcam | `user_cam/camera/image_raw` *(또는 `/compressed`)* | `Image` / `CompressedImage` | 분산 배치 시 `camera_publisher` 사용 |
| Segmentation | `seg/label_map` (`16UC1`), `seg/detections`, `seg/overlay` | `Image`, `Detection2DArray` | `det.id == label_map` 픽셀 값 |
| Target Selection | `seg/target_uv` *(기본 픽셀 입력)* | `geometry_msgs/PointStamped` | 초기 마우스 클릭 / 시선 추적 교체 지점. 3D 교점 방식이면 어댑터 또는 `detections_3d` 최근접 선택 모드 사용 |
| 3D Object | `seg/target_cloud`, `seg/detections_3d` | `PointCloud2`, `Detection3DArray` | 카메라 optical frame `[m]` → `grasp_planner`에서 TF2로 `base_link` 변환 |
| Grasp Plan (예정) | `grasp/pose`, `grasp/meta` | `PoseStamped`, JSON `String` | `GraspCandidate` 규약(`pos_m`, `R_tcp`, `width_m`, `score`, `is_valid`, `reason`) 호환 |
| Gripper 상태 (fork 예정) | `/onrobot/status` | `onrobot_rg_msgs/OnRobotRGInput` (50 Hz) | `gwdf` 실제 폭, `gsta` 비트(`Busy`, `Grip detected`, `S1/S2/Safety`) 손실 없이 발행 |
| Gripper 명령 (fork 예정) | `GripperCommand` 액션 + `/onrobot/sendCommand` | `control_msgs/action/GripperCommand`, `SetCommand` | 액션은 `max_effort` 반영 및 중간 `cancel` 지원; `sendCommand`는 하위 호환 유지 ([fork 설계안](onrobot_fork_plan.md)) |
| Voice Intent | `hri/voice_intent` | JSON `String` 또는 커스텀 msg | `{action, target, destination, confidence, raw_text}` |

### 음성 명령 슬롯 (초기 룰 기반)

| 사용자 발화 예 | Intent | 동작 흐름 |
| --- | --- | --- |
| `"가져다 줘"` | `HANDOVER` | 선택 물체 파지 → 사용자 안전 전달 위치로 저속 이동 → 힘/토크 변화 또는 확인 후 해제 |
| `"올려 줘"` | `PLACE_ON` | 선택 물체 파지 → 지정된 올려놓기 구역(또는 2차 지목 대상) 위에 배치 |
| `"정리해 줘"` | `TIDY` | 선택 물체(또는 지정 클래스 목록) → 정리 트레이/박스 구역으로 순차 이동 |
| `"멈춰"`, `"취소"` | `CANCEL` | 어느 상태에서든 즉시 `MoveStop` 후 `IDLE` 복귀 (음성 + 키보드 + 하드웨어 E-Stop 병행) |

> 초기에는 지연·디버깅·안정성 확보를 위해 **룰/키워드 기반 Intent 파서**로 시작하고, 자유 발화 대응이 필요해지면 LLM 파서를 폴백으로 붙이는 것을 권장합니다.

---

## 6. 통합 전 확인해야 할 리스크 및 주의사항

1. **그리퍼 제어 경로 통일 (`onrobot-ros2` fork + 브링업 ROS 인터페이스)**
   - 현재 브링업 저장소 확인 결과 `doosan-robot2`는 `ROKEY-SPARK/doosan-robot2_jazzy` fork를 고정해 쓰고 있으며, `onrobot-ros2`는 원본(`ABC-iRobotics/onrobot-ros2`, `c6e3903`) 그대로입니다.
   - `onrobot-ros2` 원본은 `comModbusTcp.py`가 이미 `force`/`busy`/`grip`/`width`를 지원하지만, 상위 노드(`OnRobotRGControllerServer.py`)가 이를 버리고 문자열 `SetCommand`만 노출합니다(시작 기본 힘 `40 N` 고정, `/rg6_controller` 하드코딩, `max_effort` 무시).
   - **방향**: `onrobot-ros2`를 fork해 `/onrobot/status`(`OnRobotRGInput`) 발행 + `GripperCommand` `max_effort`/취소 반영 + `/onrobot/default_force` 파라미터화를 적용합니다. 상세 설계·실기 테스트 계획·팀 배포 절차는 [`onrobot_fork_plan.md`](onrobot_fork_plan.md)에 정리했습니다.
   - **협업 규칙**: 그리퍼는 기본적으로 `/onrobot/*` ROS 인터페이스를 통해 다룹니다. 하위 통신(Modbus 등)을 직접 다뤄야 하는 상황이 생기면 **이유를 정리해 팀원과 먼저 상의**합니다.
   - *일정*: 실기 테스트 통과 후 fork를 GitHub에 공개하고 팀과 공유합니다(`virtual` 모드 `gripper_virtual_node.py`도 같은 계약으로 맞출지 함께 결정).
2. **D435i 브라켓 / URDF / Hand-Eye 캘리브레이션**
   - `m0609_rg2_bringup` 통합 URDF(`m0609_with_rg2_camera.urdf.xacro`)는 D435 브라켓 기준이며, 드라이버 설정에는 **D435i `"Motion Module failure"` 방지를 위해 IMU(`enable_accel`, `enable_gyro`)가 꺼져 있습니다**.
   - `T_gripper2camera.npy`는 실물 D435i 브라켓 기준으로 확보·검증하고, `mask_to_3d_node`의 `min_depth_m`은 D435i 최소 깊이 특성(약 `0.28~0.30 m` 근방)에 맞춰 튜닝합니다.
3. **2D PCA 파지의 한계 보완**
   - `pca_2d` 자체는 주변 물체 간섭 검사가 없습니다. `grasp_select.py` / `measurer.py`의 `side_mm` 장애물 검사, `pick_lift.py`의 `GetToolForce` 힘 감지, 작업 영역(`AREA_X/Y`) 제한을 함께 유지합니다.
4. **카메라 해상도/정렬 일치 & `compressedDepth` 호환**
   - `realsense2_camera`에서 color/depth 프로파일이 달라도 `align_depth.enable: True`일 때 정렬된 depth와 `camera_info`가 `seg/label_map` 해상도와 1:1로 맞는지 확인합니다.
   - 원격 PC에서 `compressedDepth`를 쓸 경우 `mask_to_3d_node`에 압축 depth 디코딩을 추가하거나 CycloneDDS 단편화 설정으로 raw 전송을 검증합니다.
5. **시선 모델 라이선스**
   - `UniGaze`, `PureGaze`, `GazeTR`, `L2CS-Net`은 비상업 라이선스이므로 연구·시연 용도로 사용하며, 제품화 시 재검토가 필요합니다(가중치는 저장소에 올리지 않음).

---

## 7. 단계별 진행 로드맵

| 단계 | 목표 | 완료 기준 (검증) |
| --- | --- | --- |
| **Phase 0. 기반 정리** | 공통 모듈(`universal_seg_tools`, `camera_publisher`, CycloneDDS 설정) 임베드, `onrobot_rg_control` 서비스 호출 래퍼 확인, D435i Hand-Eye 캘리브레이션, 4060 컴퓨터 ↔ 다른 노트북 DDS 통신 확인 | 합성 RGB-D 테스트 통과, 양 PC 간 토픽 송수신(`IpReasmFails` 0건), `base_link` 점군 정합 확인 |
| **Phase 1. 클릭 기반 Pick & Place** | `bringup` + `seg_rgbd` + 마우스 클릭 `seg/target_uv` + `grasp_select.py`(또는 `pca_2d`) + `dsr_controller2`/`onrobot_rg_control` | `virtual` → `--check` → 실기에서 클릭한 물체 파지 및 배치/전달 성공 |
| **Phase 2. 시선 추적 연동** | `camera_publisher`(분산 시) + `eye_tracking`(UniGaze-B 3D 시선 벡터 + `camera_calib.py`) ROS 래퍼 + 좌표 어댑터 연동 | **하위 파지/제어 코드 수정 없이** 클릭 대신 시선으로 타깃 선택 성공 |
| **Phase 3. 음성 명령 & FSM 통합** | `voice_intent_node` + `task_orchestrator` FSM + 확인/취소 UI·피드백 | `응시 → 선택 표시 → 음성 명령 → 확인/실행 → 전달/취소` E2E 동작 |
| **Phase 4. 보조공학 고도화** | `"정리해 줘"` 다중 물체 루프, 핸드오버 힘 감지 해제, 미파지 재시도 및 재관찰 자세 | 시나리오별 성공률·지연 측정 및 데모 안정화 |

---

## 8. 팀 합의가 필요한 열린 항목 (Open Decisions)

- [ ] `feat/modular-grasp`, `feat/camera-calibration` 브랜치를 `main`에 합칠 순서 및 `cobot2` ROS 2 패키지 디렉터리 구조 전환 시점
- [ ] 시선 추적 ROS 래퍼의 최종 출력 인터페이스 확정 (`seg/target_uv` vs `detections_3d` 최근접 3D 좌표)
- [ ] 인식 파이프라인 기본 조합 결정 (`YOLOE` 단일 프레임 Look-then-Move vs `YOLO-World + SAM 2` 실시간 추적 유지)
- [ ] `onrobot-ros2` fork 실기 테스트 통과 후 GitHub 공개 및 팀원 워크스페이스 동기화 (`onrobot_fork_plan.md` 참고)
- [ ] `GripperCommand` 액션 이름 확정 및 `virtual` 모드(`gripper_virtual_node.py`) 동일 인터페이스 반영 여부
- [ ] `onrobot` 핸드오버 안전 해제 조건(힘 임계치 vs 음성/버튼 확인)
- [ ] `"올려 줘"` / `"정리해 줘"` 목적지 좌표 관리 방식(고정 구역 vs 2차 지목)
- [ ] D435i 실물 기준 Hand-Eye 캘리브레이션 파일 확보 및 공유
