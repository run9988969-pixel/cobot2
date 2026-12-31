# cobot2 (협동2)

로봇 카메라 화면에서 물체를 찾고, 두산 M0609 로봇과 OnRobot RG2 그리퍼로 집어 올리는 코드입니다.

> **실행 전 필수: 개발 환경 설정 & 최신 통합 기준선 안내 (2026-12-29 기준)**
>
> 공식 통합 기준 브랜치는 **`main`** 입니다. (`feat/robot-tasks-share`는 2026-12-28 시점의 구 스냅샷으로 더 이상 갱신하지 않습니다.)  
> 처음 받거나 동기화하는 경우 **실행·개발 전에 아래 순서대로 환경과 규약을 확인하세요.** 상세 설치 절차는 [`docs/team_setup_guide.md`](docs/team_setup_guide.md), 정식 인터페이스 계약은 [`docs/interface_contract.md`](docs/interface_contract.md), 시각적 사용 설명서는 [`docs/user_guide.html`](docs/user_guide.html)에 정리되어 있습니다.
>
> 1. **브랜치·포크 동기화**: `cobot2` **`main`** 브랜치 + OnRobot RG2 드라이버 포크 `https://github.com/jsbzzz/onrobot-ros2.git` (`feat/rg2-status-and-action`)
> 2. **DDS 멀티캐스트 플러딩 차단 (실기 단절 방지)**:
>    - 단일 PC(실기·Gazebo·Mock): 모든 터미널에 **`source scripts/ros_env.sh local`**
>    - 멀티 PC(M0609/RG2와 동일 스위치·공유기): [`config/cyclonedds/cyclonedds_unicast.xml`](config/cyclonedds/cyclonedds_unicast.xml)을 `~/.config/cyclonedds/`에 복사해 PC IP를 채운 뒤 **`source scripts/ros_env.sh unicast`**
> 3. **실기 고대역폭 방지**: 앱·HMI 실행 시 `--compressed` 옵션 사용 및 `dsr_controller2.yaml` 50 Hz RT(`rt_timer_ms: 20`) 확인
> 4. **신규 개발 인터페이스 원칙**: 모든 신규·후속 개발은 임시 JSON 어댑터가 아닌 **`cobot2_msgs` 정식 인터페이스([`docs/interface_contract.md`](docs/interface_contract.md))**를 직접 구현합니다. 미정의 메시지·동작이 필요하면 각자 JSON 토픽을 추가하지 말고 상의 후 `cobot2_msgs`와 규약서에 먼저 정의합니다.
>
> **최근 주요 변경 요약 (`main`, 2026-12-26~29)**:
> - **패키지 구조 정리**: `src/cobot2_msgs`, `cobot2_perception`, `cobot2_control`, `cobot2_orchestrator`, `cobot2_hmi`, `cobot2_sim`, `universal_seg_tools`
> - **오케스트레이터 Stage A & 정식 계약**: `VoiceEvent`·`SceneState`·`SceneObject`·`GazeSelection`·`OrchestratorState`·`SubmitUtterance.srv` 추가, 헤드리스 노드 3종(`voice_gateway_node`, `gaze_scene_adapter_node`, `task_orchestrator_node`) 분리 *(레거시 JSON 어댑터는 기존 병렬 개발 코드 전환용 임시 계층)*
> - **파지·인식**: `local_antipodal`(`distanceTransform` + 국소 단면·회랑 회피, 실기 MAE `19.12 → 4.16 mm`), 3D 깊이 단차 분리(`14 mm`), 물리 반경 2-존 자가-테두리/블리드 필터, URDF STL Self-Filter, 촬영 시각(`depth_stamp`) TF 조회
> - **제어·태스크·드라이버**: `ArmStep`+`GripStep` 프리미티브, `ExecuteTask`/`ManualMove` Action, 7종 태스크, 직통 `/cobot2/emergency_stop`, `GRASP_MISSED` 빈손 닫힘 감지, `GRIPPER_OCCUPIED` 교차 검증, `Constraints.copy_with()` 필드 누락 수정(`2-Step OFF` 반영), `HANDOVER` `hybrid` 모드 기본화, `zones_real.yaml` 분리
> - **시뮬레이션(`cobot2_sim`)**: Real-to-Sim 실측 캘리브레이션 전 과낙관 검증을 방지하기 위한 worst-case 노이즈/마찰/지연 프로파일(`sim_profile:=conservative`), 실측 스캔 높이맵 SDF 변환기(`build_scan_world`), Gazebo `use_rt_topic_pub: false` 오버라이드, `zones_config` 런치 인자 추가
> - **HMI 콘솔**: WASD·3D 트랙패드 조그(`base_link` 기본), 6-DoF 반구 다이얼 & `Zg` 바, 지연 디코딩·`12 Hz` 스로틀, 타입 전용 브리지 메서드, 행별 `[적용]`·`[변경분 적용]`·`GetParameters` 자동 동기화, `HANDOVER hybrid`, 반응형 레이아웃 및 RG2 버튼 눌림 수정
> - **온보딩 가이드**: 저장소 루트 [`AGENTS.md`](AGENTS.md)에 환경 설정·아키텍처 경계·`Zero-New-Debt` 검토 규칙이 요약되어 있습니다.

## 문서 및 추가 구성

| 경로 | 설명 |
|---|---|
| [`docs/interface_contract.md`](docs/interface_contract.md) | **정식 아키텍처 · 인터페이스 규약서** (`cobot2_msgs` 전 항목, REP-103 SI 단위, 계층 분리, 단일 제어권, 임시 전환 어댑터 범위) |
| [`docs/closed_loop_orchestrator_plan.md`](docs/closed_loop_orchestrator_plan.md) | Stage A → B → C 폐루프 오케스트레이터 진화 계획, worst-case 시뮬 프로파일 기준, 단위 작업별 5대 아키텍처 검토 기록 |
| [`docs/known_issues_and_backlog.md`](docs/known_issues_and_backlog.md) | 미해결 과제, 보류된 기술 부채, 6-DoF 경사 파지 진입 순서 등 차기 마일스톤 정리 |
| [`docs/team_setup_guide.md`](docs/team_setup_guide.md) | **전체 환경 세팅 & 단계별 검증 가이드** (포크·RT·비동기 설계 근거, 멀티 PC 분산 실행, 런치/노드 옵션표, 체크리스트, 문제 해결) |
| [`docs/user_guide.html`](docs/user_guide.html) | **시각적 사용 설명서** (3-계층 구조도, Gazebo/실기 탭 명령, WASD·3D 트랙패드, 6-DoF 다이얼/Zg 바, `real_hw_assistant`, GitHub 공유 분류표) |
| [`docs/gaze_voice_guide.md`](docs/gaze_voice_guide.md) | **시선·음성 사용 설명서** (준비물, 빌드, 켜는 순서, 키와 말, 알려진 문제, 안 될 때) |
| [`docs/engineering_casebook.html`](docs/engineering_casebook.html) | 용어·기호 사전 + 프로젝트 사건별 문제 인식·검증 근거·설계 전환 아카이브 (브라우저 열람용, 사건 1~10) |
| [`docs/experiments/exp01_self_filter_zslice_vs_urdf_mesh/report.md`](docs/experiments/exp01_self_filter_zslice_vs_urdf_mesh/report.md) | **Exp 01** Before(`Z-slice`) vs After(`URDF STL Mesh + tf2`) 정량·시각 비교 슬라이드 및 MCAP 에피소드 대시보드 |
| [`docs/experiments/exp02_rgbd_3d_depth_edge_segmentation/report.md`](docs/experiments/exp02_rgbd_3d_depth_edge_segmentation/report.md) | **Exp 02** Before(`2D 이진 연결 성분`) vs After(`3D 깊이 단차 14mm 그래프 분리`) 케이스별 원본 PNG·비교 슬라이드·JSON 지표 |
| [`docs/system_architecture.md`](docs/system_architecture.md) | 보조공학 로봇팔 전체 시스템 아키텍처, 모듈 배치, 리스크, 단계별 로드맵 |
| [`docs/onrobot_fork_plan.md`](docs/onrobot_fork_plan.md) | `onrobot-ros2` 드라이버 fork 설계안, 오프라인 검증 현황, 팀 공유 절차 *(실기 검증 후 GitHub 공유 예정)* |
| [`docs/real_hw_test_plan.md`](docs/real_hw_test_plan.md) | 실기 통합 테스트 런북 (`real_hw_assistant` 대화형 캘리브레이션, RG2 5단계, M0609 4단계, D435i 2단계, Wave 1 5단계) |
| [`docs/package_structure.md`](docs/package_structure.md) | 팀 4파트 분담, 브랜치·폴더 경계, 고정 데이터 계약 및 패키지화 전략 |
| [`docs/robot_task_design.md`](docs/robot_task_design.md) | `ArmStep`+`GripStep` 통일 프리미티브, 태스크 카탈로그, Fail-Hold 복구, `rosbag2_py` Raw MCAP 녹화/학습 확장 설계 |
| [`docs/advanced_manipulation_roadmap.md`](docs/advanced_manipulation_roadmap.md) | Neo4j·온톨로지·3D 씬 그래프, MoveIt 2(통합 URDF/OctoMap), 6DoF 파지, Closed-loop 전환 조사 및 로드맵 |
| [`docs/multimodal_affordance_learning_roadmap.md`](docs/multimodal_affordance_learning_roadmap.md) | *(비공식 확장 로드맵)* 멀티모달(언어·시선) 상태 매핑 · 부위 어포던스/대체 도구 추론 · 가림 탐색 · IL/RL 단계적 시나리오 초안 |
| [`docs/simulation_test_guide.md`](docs/simulation_test_guide.md) | 실기 전 3단계 가상 테스트 가이드 (RViz 가상 씬 · Gazebo Harmonic · Isaac Sim 5.1.0) |
| `src/cobot2_msgs/` | 표준 ROS 2 타입 인터페이스 패키지 (msg 13종, srv 4종, action 5종 — 상세 명세는 [`docs/interface_contract.md`](docs/interface_contract.md)) |
| `src/cobot2_orchestrator/` | Stage A 헤드리스 오케스트레이터 패키지 (`voice_gateway_node`(선택: 말로 물건을 확인하는 시선 대화), `task_orchestrator_node`, 전환용 임시 `gaze_scene_adapter_node`) |
| `src/cobot2_gaze/` | 웹캠 시선 추적과 대상 확정(`gaze_node` → `/cobot2/gaze_selection`, 선택 시 `ManualMove`로 카메라를 본 쪽으로 이동), 손목 카메라 기반 테이블 물체 목록(`table_scene_node` → `/cobot2/scene_state`). 실행 방법은 [`src/cobot2_gaze/README.md`](src/cobot2_gaze/README.md). 화면은 아이트래킹 앱(`gaze_app`) 하나이며 `scripts/start_gaze_app.sh`로 켬 |
| [`docs/gaze/`](docs/gaze/README.md) | 시선 모델을 고르기까지의 실험 기록과 결과 |
| `src/cobot2_perception/` | GT-Free RGB-D 6-DoF 파지 추정, 장애물 회랑 간극 계산, 2스텝 근접 재관측(`RefineGrasp.srv`) 및 선택적 `/selected_object` 경계 브리지 |
| `src/cobot2_control/` | `ArmStep`+`GripStep` 태스크 실행기, 좁은 폭 이동·`Pre-grasp` 지연 개방, `ExecuteTask`/`ManualMove` Action 서버, Dynamic Parameters, `bag/` Raw MCAP 녹화기 |
| `src/cobot2_sim/` | Gazebo Harmonic 실물리 시뮬레이션 패키지 (일상 월드, 통합 URDF, 이벤트 기반 `cobot2_gazebo.launch.py`, RG2/F/T 브리지, `verify_gazebo_e2e`) |
| `src/cobot2_hmi/` | 표준 ROS 2 Action/Service/Dynamic Parameter 클라이언트 기반 모듈형 HMI 콘솔 (`ros2 run cobot2_hmi cobot2_hmi`) |
| `src/universal_seg_tools/` | 내재화한 범용 2D/3D 세그멘테이션 패키지 (`YOLOE`/`FastSAM` + `mask_to_3d_node`) |
| `scripts/ros_env.sh` | 터미널 DDS/워크스페이스 전환 헬퍼 (`source scripts/ros_env.sh local` / `unicast` / `lan` / `status`) |
| `config/cyclonedds/` | IP 단편화 방지용 팀 공용 CycloneDDS 설정 및 대화형 스크립트 (`setup_cyclonedds.sh`) |
| `config/rviz/virtual_scene.rviz` | `/cobot2/virtual_scene` 마커가 기본 활성화된 RViz 리허설 설정 |
| `config/rviz/self_filter_debug.rviz` | RG2 7개 링크 URDF STL Self-Filter 마커(`/cobot2/self_filter_markers`) · 색상 점군(`/cobot2/self_filter_cloud`) 실시간 RViz2 디버그 설정 |
| `tests/` | 6-DoF·2스텝 Closed-Loop·ROS 2 Action/Service/Dynamic Parameter 통합 pytest 스위트 |

### 빠른 환경 세팅 (실기 · Gazebo 공통)

상세 단계별 완료 확인 명령과 문제 해결표는 [`docs/team_setup_guide.md`](docs/team_setup_guide.md)를 참고하세요.

#### 1) 저장소 클론 및 `onrobot-ros2` 포크 반영
상위 제어에서 직접 Modbus(`192.168.1.1:502`)로 우회하지 않고 **표준 ROS 2 인터페이스**로 RG2를 안전하게 제어하기 위해 포크(`feat/rg2-status-and-action`: 레지스터 `268` 상태 비트마스크, `ggwd`/`gwdf` 정합, `/onrobot/gripper_cmd` Action + 중복 Goal 거절, `pymodbus 3.x` `restartPower` 크래시 수정)를 사용합니다.

```bash
# 드라이버 워크스페이스에 onrobot-ros2 포크 반영
git clone -b feat/rg2-status-and-action https://github.com/jsbzzz/onrobot-ros2.git ~/cobot2_ws/src/onrobot-ros2

# cobot2 공식 통합 기준 브랜치 (main)
cd ~/workspace/cobot2
git fetch origin && git checkout main && git pull --ff-only origin main
```

#### 2) `doosan-robot2` RT 토픽 설정 (`50 Hz`)
동기 서비스 폴링 경합·지연을 줄이고 외력 정지 및 실시간 텔레메트리를 안정적으로 받기 위해 `~/cobot2_ws/src/doosan-robot2/dsr_controller2/config/dsr_controller2.yaml`에 아래 값을 확인하세요 (`actual_joint_position` 중복 제거 필수: `300 → 250 msgs/s`).

```yaml
      use_rt_topic_pub: true
      rt_timer_ms: 20                      # 50 Hz (서비스 콜백 큐 여유 확보)
      rt_topic_keys:
        - actual_tcp_position
        - actual_tcp_velocity
        - actual_joint_position
        - external_tcp_force
        - robot_state
```

#### 3) 빌드 (`--symlink-install`)
```bash
cd ~/cobot2_ws && source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select onrobot_rg_control

cd ~/workspace/cobot2 && source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
colcon build --symlink-install --packages-select cobot2_msgs cobot2_perception cobot2_control cobot2_orchestrator cobot2_hmi cobot2_sim
```

#### 4) 네트워크 / DDS 격리 (`scripts/ros_env.sh`)
- **단일 PC (실기·Gazebo·Mock)**: 모든 터미널에서 반드시 `local` 모드를 source합니다.
  ```bash
  source ~/workspace/cobot2/scripts/ros_env.sh local
  ```
- **멀티 PC (M0609/RG2와 동일 스위치·공유기)**: PC당 1회 유니캐스트 XML을 생성한 뒤(`AllowMulticast=false`, **PC IP만** 입력·로봇/그리퍼 IP 제외) 모든 터미널에서 `unicast` 모드를 source합니다.
  ```bash
  # 최초 1회
  ./config/cyclonedds/setup_cyclonedds.sh --unicast --peers <MAIN_PC_IP>,<LAPTOP_IP_1>,<LAPTOP_IP_2>
  # 이후 터미널마다 (모드 전환 시 ros2 daemon stop && ros2 daemon start)
  source ~/workspace/cobot2/scripts/ros_env.sh unicast 4
  ```
  > `ros_env.sh lan`은 `AllowMulticast=true` 템플릿을 사용하므로 M0609/RG2 공유 스위치·공유기에서는 사용하지 마세요.

### 표준 ROS 2 패키지 실행 (Gazebo + HMI)

```bash
# 터미널 1: 로컬 격리 + Gazebo Harmonic 실물리 + RViz2 Self-Filter 디버그 동시 기동 (MCAP 녹화 포함)
source scripts/ros_env.sh local
ros2 launch cobot2_sim cobot2_gazebo.launch.py \
  rviz:=true rviz_config:=config/rviz/self_filter_debug.rviz record_bag:=true

# 터미널 2: 모듈형 운영·디버그 HMI 콘솔 실행
source scripts/ros_env.sh local
ros2 run cobot2_hmi cobot2_hmi

# (선택) 실행 중 Before ↔ After 실시간 A/B 전환 및 녹화된 MCAP 대시보드 생성
source scripts/ros_env.sh local
ros2 param set /cobot2_grasp_estimator self_filter_mode z_slice      # Exp 01 Before 비교
ros2 param set /cobot2_grasp_estimator self_filter_mode urdf_mesh    # Exp 01 After 복귀
ros2 param set /cobot2_grasp_estimator depth_edge_jump_m 0.0         # Exp 02 Before(2D 연결성분) 비교
ros2 param set /cobot2_grasp_estimator depth_edge_jump_m 0.014       # Exp 02 After(3D 14mm 단차 분리) 복귀
ros2 run cobot2_perception plot_mcap_episode bag/<episode_dir> docs/experiments/mcap_check.png
```

### 실기 (Real Hardware: `M0609 + RG2 + D435i`) 기동 및 캘리브레이션

> **안전 수칙**: 티칭펜던트(TP)에서 **TCP = `GripperDA_v2` (Z ≈ 208 mm), Tool Weight ≈ 1.4 kg** 활성화 후 자동(Auto) 모드로 전환하세요. 브링업 재기동 시에는 `5~10초` 대기합니다.

```bash
# 1) 터미널 1: 실기 브링업 기동 (멀티 PC일 때는 unicast 4로 교체)
source ~/workspace/cobot2/scripts/ros_env.sh local
ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=192.168.1.100 camera:=true rviz:=false

# 2) 터미널 2: cobot2 실기 앱 노드(인식 + 실행기, zones_real.yaml / floor_z_m=0.0036 / compressed 기본)
source ~/workspace/cobot2/scripts/ros_env.sh local
ros2 launch cobot2_control cobot2_real_app.launch.py record_bag:=false

# 3) 터미널 3: 프리플라이트 감사(--check-only, 로봇 움직임 0 mm)
source ~/workspace/cobot2/scripts/ros_env.sh local
ros2 run cobot2_control real_hw_assistant --check-only --compressed --tcp-z-mm 208.0 --expected-tcp GripperDA_v2

# 4) 터미널 4: HMI 콘솔 기동 (압축 토픽 지연 디코딩 · 12 Hz 스로틀 · base_link 기본 조그)
source ~/workspace/cobot2/scripts/ros_env.sh local
ros2 run cobot2_hmi cobot2_hmi --compressed
```

### 주요 노드 개별 실행 · 멀티 PC 분산 배치

- **PC A (브링업/제어)**: `m0609_rg2_bringup` + `ros2 run cobot2_control task_executor_node --ros-args -p environment:=real -p zones_config:=$(ros2 pkg prefix cobot2_control)/share/cobot2_control/config/zones_real.yaml -p use_rt_topics:=true -p auto_move_lookout:=false`
- **PC B (GPU/운영)**: `ros2 run universal_seg_tools seg_node` / `mask_to_3d_node` (선택) + `ros2 run cobot2_perception grasp_estimator_node --ros-args -p perception_mode:=auto -p floor_z_m:=0.0036 -p use_compressed:=true` + `ros2 run cobot2_hmi cobot2_hmi --compressed`
- **런치 인자 상세 및 비동기 이동(`sync_type=1`: `amovel`/`amovej`) 설계 근거**: [`docs/team_setup_guide.md`](docs/team_setup_guide.md) 참고

> **하드웨어-소프트웨어 경계 안내**: 로봇·그리퍼 제어와 상태 조회는 기본적으로 브링업 ROS 인터페이스(`/dsr01/dsr_controller2/*`, `/onrobot/*`)를 통해 진행합니다. 만약 이 경계를 넘어 하위 통신(Modbus 등)을 직접 다뤄야 한다면, 충돌이나 시뮬·실기 호환성 영향을 고려해 **왜 필요한지 이유를 정리한 뒤 팀원과 먼저 상의해 주세요.**

---

## 기존 단일 스크립트 실행 구성

| 파일 | 하는 일 | 로봇이 움직이나 |
|---|---|---|
| `live_click.py` | 카메라 화면에서 클릭한 물체의 이름을 찾고 계속 따라감 | 아니요 |
| `live_object.py` | 클릭한 물체의 위치·높이·폭을 재서 `/selected_object` 토픽으로 보냄 | 아니요 |
| `pick_lift.py` | 선택된 물체를 집어 올렸다가 제자리에 내려놓음 | **예** |

```text
로봇 카메라 → live_object.py → /selected_object → pick_lift.py → 로봇 + 그리퍼
              (물체 클릭, 측정)                    (안전 검사, 집기)
```

`live_click.py`는 물체 인식만 따로 시험해 보는 프로그램이라, 로봇으로 집을 때는 필요하지 않습니다.

## 환경

- Ubuntu 24.04, ROS 2 Jazzy, Python 3.12
- Intel RealSense 카메라 (ROS 2 토픽으로 영상 수신)
- 두산 M0609 + ROS 2 드라이버(`dsr_msgs2`), OnRobot RG2 (`pick_lift.py`만)
- 확인한 패키지 버전: `ultralytics 8.4.254`, `torch 2.16.0`, `opencv-python 4.11.0.86`, `numpy 1.26.4`, `scipy 1.11.4`, `pymodbus 3.6.9`

---

## 1. live_click.py

물체를 마우스로 클릭하면 이름과 모양을 찾고, 다음 화면에서도 같은 물체를 계속 따라갑니다.

### 동작 순서

1. **YOLO-World**가 `TARGETS`에 적은 이름의 물체를 찾습니다.
2. **YOLOE**가 목록에 없는 물체까지 추가로 찾습니다.
3. 클릭한 점이 들어 있는 상자를 작은 것부터 최대 4개 확인합니다.
4. **SAM 2**가 물체의 모양을 구하고 기억해, 새 화면에서 다시 찾습니다.
5. 맞는 이름이 없으면 `?`로 표시하고 모양만 따라갑니다.

### 준비

아래 모델 파일 3개를 코드와 같은 폴더에 둡니다. `live_object.py`도 같은 파일을 사용합니다. 용량이 커서 저장소에는 넣지 않았습니다.

- `yolov8s-worldv2.pt`
- `yoloe-11l-seg-pf.pt`
- `sam2.1_b.pt`

### 실행

카메라 노드를 먼저 켠 뒤 실행합니다.

```bash
source /opt/ros/jazzy/setup.bash
python3 live_click.py
```

| 조작 | 기능 |
|---|---|
| 왼쪽 클릭 | 물체 고르기 |
| `r` | 고르기 취소 |
| `s` | 화면을 `results/` 폴더에 저장 |
| `q` / `Esc` | 끝내기 |

### 설정값

| 이름 | 기본값 | 의미 |
|---|---|---|
| `TOPIC` | `/camera/color/image_raw` | 카메라 토픽 |
| `TARGETS` | hammer, wrench, apple 등 | 먼저 찾을 물체 이름 (영어) |
| `WORLD_CONF` | 0.15 | YOLO-World 확신 기준 |
| `ALL_CONF` | 0.25 | YOLOE 확신 기준 |
| `SAM_SIZE` | 1024 | 느리면 640으로 줄임 (작은 물체에 약해짐) |

---

## 2. live_object.py

`live_click.py`의 기능에 **깊이 카메라 측정**을 더한 프로그램입니다. 고른 물체의 3D 위치와 크기를 계속 재서 토픽으로 보냅니다.

### 동작 순서

1. 같은 순간의 컬러 사진과 깊이 사진을 받습니다.
2. 클릭한 물체를 찾아 따라갑니다. `TARGETS`에 적은 이름을 먼저 확인합니다.
3. 깊이 사진에서 가장 넓은 평면을 찾아 **작업대**로 봅니다.
4. 작업대를 기준으로 물체의 높이와 위치를 잽니다.
5. 10도씩 돌려 보며 폭이 좁고 주변에 걸리는 것이 적은 **잡는 방향**을 고릅니다.
6. 결과를 `/selected_object` 토픽으로 보냅니다.

### 실행

```bash
source /opt/ros/jazzy/setup.bash
python3 live_object.py
```

조작 방법은 `live_click.py`와 같습니다. `s`를 누르면 사진과 함께 측정값이 `results/objects.csv`에 저장됩니다.

화면의 빨간 선은 잡을 위치와 방향이고, `H`는 높이, `W`는 폭(mm)입니다. `no depth`가 나오면 거리를 재지 못한 것입니다.

### 필요한 카메라 토픽

- `/camera/color/image_raw`
- `/camera/aligned_depth_to_color/image_raw` (컬러에 맞춘 깊이)
- `/camera/color/camera_info`

### 설정값

| 이름 | 기본값 | 의미 |
|---|---|---|
| `TARGETS` | pineapple, kiwi, hammer 등 | 먼저 찾을 물체 이름 (영어) |
| `WORLD_CONF`, `ALL_CONF` | 0.15, 0.25 | YOLO-World, YOLOE 확신 기준 |
| `SAM_SIZE` | 1024 | 느리면 640으로 줄임 |
| `ROTATE` | True | False면 그리퍼를 돌리지 않음 |

---

## 3. pick_lift.py

선택된 물체의 위치를 로봇 좌표로 바꾸고, 안전 검사를 통과하면 집어 올립니다.

> ⚠️ **실제 로봇이 움직입니다.** 주변을 비우고 비상정지 버튼을 잡은 상태에서 실행하세요.
> 기본값은 `ASK = False`라서 **단계마다 묻지 않고 끝까지 진행합니다.** 처음에는 `ASK = True`로 바꾸세요.

### 동작 순서

1. 로봇 상태, TCP 이름, 자동 모드, 다른 로봇 프로그램이 켜져 있는지 확인
2. 물체 위치를 8번 재서 흔들리지 않는지 확인
3. 카메라 좌표를 로봇 베이스 좌표로 변환하고 이동 위치 계산
4. 그리퍼를 열고 물체 위로 이동
5. 천천히 내려가 잡고, 잡혔는지 확인
6. 들어 올린 뒤 제자리에 내려놓기

### 준비

- 두산 로봇 드라이버 실행 (서비스 이름이 `/dsr01/dsr_controller2/`로 시작)
- `robot_control` 패키지의 그리퍼 코드(`robot_control.onrobot`). 이 저장소에는 없습니다.
- 카메라-그리퍼 보정 파일 `T_gripper2camera.npy` (**자기 로봇에서 직접 보정한 값**)
- `live_object.py`를 켜고 집을 물체를 클릭해 둔 상태
- 로봇에 TCP `GripperDA_v2` 설정, 그리퍼는 수직 아래 방향

### 실행

ROS 2와 로봇 작업 공간을 `source`한 터미널에서 실행합니다.

```bash
python3 pick_lift.py --floor   # 현재 TCP 높이 읽기 (움직이지 않음)
python3 pick_lift.py --check   # 위치 계산과 검사만 (움직이지 않음)
python3 pick_lift.py           # 실제로 집기 (로봇이 움직임)
```

반드시 `--check`로 계산된 위치를 확인한 뒤 실제로 실행하세요.

### 받는 데이터

`/selected_object` (`std_msgs/String`, JSON)

| 항목 | 의미 |
|---|---|
| `name` | 물체 이름 |
| `stamp` | 촬영 시각 (초) |
| `visible` | 지금 보이는지 |
| `confidence`, `box` | 확신 정도 (0~1), 화면 속 상자 (픽셀) |
| `camera_mm` | 카메라 기준 잡을 위치 [x, y, z] (mm) |
| `distance_mm` | 카메라에서 물체까지의 거리 (mm) |
| `height_mm`, `width_mm` | 물체 높이, 잡을 폭 (mm) |
| `side_mm` | 손가락이 내려갈 자리의 장애물 높이 (mm) |
| `angle_deg` | 그리퍼를 돌릴 각도 |

### 설정값

| 이름 | 기본값 | 의미 |
|---|---|---|
| `FLOOR_Z` | 99 | 작업대 높이 (mm). **환경마다 다시 재야 함** |
| `TCP_NAME` | `GripperDA_v2` | 로봇에 설정된 TCP 이름 |
| `CALIBRATION` | `~/cobot2_ws/...` | 보정 파일 경로 |
| `SPEED`, `SLOW` | 30, 10 | 이동 속도, 내려갈 때 속도 (mm/s) |
| `GRIP_DEPTH` | 75 | 물체 윗면에서 손가락이 내려가는 깊이 (mm) |
| `GRIP_FORCE` | 100 | 잡는 힘 (100 = 10 N) |
| `MAX_WIDTH` | 95 | 잡을 수 있는 최대 폭 (mm) |
| `MAX_PUSH` | 15 | 내려가다 이만큼 힘이 변하면 멈춤 (N) |
| `AREA_X`, `AREA_Y` | (200, 650), (-350, 350) | 물체를 집으러 가도 되는 범위 (mm) |

그리퍼 주소 `192.168.1.1:502`는 `pick()` 함수 안에 적혀 있습니다.

### 멈추는 경우

- 물체 위치가 흔들리거나 최신 값이 오지 않을 때
- 물체가 너무 낮거나, 잡을 수 없는 폭이거나, 정한 범위 밖일 때
- 손가락이 내려갈 자리에 다른 물체가 있을 때
- 내려가다 무언가에 닿은 것으로 보일 때
- 로봇 상태가 이상하거나 이동이 너무 오래 걸릴 때

이 검사는 보조 수단이며 **비상정지 버튼을 대신하지 않습니다.**
