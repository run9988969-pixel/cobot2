# 실기 전 가상 테스트 가이드 (RViz 가상 씬 · Gazebo Harmonic · Isaac Sim)

실물 로봇(`M0609 + RG2 + D435i`)이 없거나 안전 검증을 먼저 마쳐야 할 때, **검증 목적에 맞게 3단계 시뮬레이션 환경을 선택**할 수 있도록 정리한 문서입니다.

---

## 1. 어떤 환경을 언제 쓰면 좋은가?

| 단계 | 환경 | 검증 가능한 것 | 한계 | 실행 위치 / 준비 상태 |
| --- | --- | --- | --- | --- |
| **Tier 1 (가장 빠름)** | `mode:=virtual` (DRCF 3.0.1) + **RViz 가상 씬** (`virtual_scene_pub.py`) | 실제 두산 IK/경로/특이점, `keep_level`, `tidy_slots`, `HOLD/RELEASE` 동작, Fail-Hold 복구 시퀀스, MCAP 기록 | 물리 충돌·중력·미끄럼·외력·카메라 영상 없음 (`service_fallback`만 동작) | **즉시 실행 가능** (현재 노트북) |
| **Tier 2 (중간·실물리 E2E)** | **Gazebo Harmonic** (`gz sim` 8.15.0, `ros_gz`) | DART 1 ms 중력·마찰·접촉·외력(125 Hz 손목 F/T), 가상 D435i RGB-D, 물리 스톨 기반 RG2 파지 판정(`virtual_assume_grasp=false`), 스프링 스위치 누르기(`PRESS`), GT 미사용 클릭→모델→태스크 E2E | 실사 조명·유체·변형체 시뮬레이션 및 대량 GPU 병렬 RL은 Isaac Sim이 유리 | **즉시 실행·검증 완료** (`sim/gazebo/launch_cobot2_gazebo.py` + `click_grasp_e2e.py`) |
| **Tier 3 (고충실도·학습)** | **Isaac Sim 5.1.0** + ROS 2 Bridge | 고품질 물리 접촉/마찰/외력, 손목 RGB-D 실감 렌더링, `DART`/`MimicGen` 대량 데이터 증폭, Closed-loop·RL 검증 | Python 3.11(Isaac Sim) vs Python 3.12(ROS 2 Jazzy) ABI 분리를 위해 **반드시 ROS 2 Bridge로 통신**해야 함 | **GPU 데스크탑**(RTX 계열)에서 실행 권장 |

---

## 2. Tier 1: RViz 가상 씬 + `mode:=virtual` 바로 실행

작업대(`floor_z_mm`), 작업 영역 경계 박스, 구역(`user_handover`, `place_default`, `safe_drop`), `tidy_tray` 슬롯 4칸, 타깃 물체(집으면 TCP를 따라 이동, 놓으면 그 위치에 유지)를 `/cobot2/virtual_scene` `MarkerArray`로 함께 띄웁니다.

```bash
# 터미널 1: 가상 브링업 (RViz 창 끔 -> 아래 터미널에서 전용 설정으로 띄움)
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  ros2 launch m0609_rg2_bringup bringup.launch.py mode:=virtual rviz:=false

# 터미널 2: 가상 씬 마커가 미리 켜진 전용 RViz 실행 (cobot2_ws 메시 경로 source 필수)
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  rviz2 -d ~/workspace/cobot2/config/rviz/virtual_scene.rviz

# 터미널 3: Wave 1 Task GUI (virtual 리허설 + RViz 가상 씬 발행 기본 ON)
cd ~/workspace/cobot2
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  python3 test_robot_tasks.py --virtual-assume-grasp
```

> 기존 `bringup.launch.py mode:=virtual`(RViz 포함)을 그대로 띄웠다면 RViz 좌측 하단 **`Add → By topic → /cobot2/virtual_scene → MarkerArray`**만 추가해도 똑같이 보입니다.  
> 실기 PC와 같은 네트워크에 있을 때는 `~/.config/cyclonedds/cyclonedds.xml`의 `<Discovery><Peers>`가 `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`를 우회해 실기·가상 토픽이 충돌(RViz 순간이동)할 수 있습니다. `mode:=virtual` 실행 시 아래처럼 `<Peers>`가 없는 프로젝트 공용 설정을 함께 지정하세요:
> `CYCLONEDDS_URI="file://$HOME/workspace/cobot2/config/cyclonedds/cyclonedds.xml" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`

---

## 3. Tier 2: Gazebo Harmonic (`gz sim` 8.15.0) 실물리 + GT-Free E2E 시뮬레이션

실물 로봇과 **동일한 ROS 2 토픽·서비스·액션 계약**으로 물리 접촉·중력·외력·가상 D435i RGB-D 카메라를 검증하는 통합 환경입니다. 시뮬레이터 내부 정답(GT) 좌표를 실행기에 넘기지 않고, 실제 카메라 영상·깊이·`tf2`(또는 별도 `4060 컴퓨터`의 세그멘테이션 모델 출력)만으로 파지점을 계산해 태스크를 수행합니다.

### 3.1 월드 및 로봇 구성
- **일상 보조공학 월드** ([`src/cobot2_sim/worlds/cobot2_assistive_room.sdf`](../src/cobot2_sim/worlds/cobot2_assistive_room.sdf)):
  - 작업대(`Z = 0.099 m`, `src/cobot2_control/config/zones.yaml` 정합), 정리 트레이(`tidy_tray`), 코스터(`coaster_plate`, `PLACE_ON_OBJECT`), 스탠드(`desk_lamp` 장애물)
  - 물리 강체 일상 물체 9종: `mug`(머그컵), `water_bottle`(생수병), `cup`(컵), `remote`(리모컨), `medicine_bottle`(약통), `snack_box`(과자 상자), `smartphone`(스마트폰), `spoon_tool`(긴 스푼), `flat_card`(6 mm 얇은 카드 — `PUSH_SLIDE`)
  - 물리 스프링 스위치 패널(`switch_panel`): `call_button` / `lamp_switch` (14 mm 스트로크, `1100 N/m` 스프링, `>= 4 mm` 눌림 시 `/sim/button_events` 발행 — `PRESS`)
- **통합 로봇 URDF** ([`src/cobot2_sim/urdf/m0609_rg2_camera_gz.urdf.xacro`](../src/cobot2_sim/urdf/m0609_rg2_camera_gz.urdf.xacro)):
  - M0609 (`gz_ros2_control` 100 Hz) + DRCF 3.0.1 에뮬레이터 (`gazebo_connection` 동기화, 기동 시 `GripperDA_v2` Z=222 mm TCP 자동 등록)
  - 손목 6축 Force/Torque 센서 (125 Hz + 5-샘플 중앙값 필터 → `/rt_topic/external_tcp_force`, 100 Hz 컨트롤러 앨리어싱 방지)
  - 가상 D435i RGB-D (`640×480` 15 Hz → `/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`, `/camera/color/camera_info`, `/camera/depth/color/points`)
  - OnRobot RG2 (Gazebo Harmonic 네이티브 6축 `JointPositionController` + [`gz_rg2_bridge_node.py`](../src/cobot2_sim/cobot2_sim/gz_rg2_bridge_node.py) → `/onrobot/gripper_cmd`, `/onrobot/status`, `virtual_assume_grasp:=false` 실물리 스톨 파지 판정)

### 3.2 실행 방법 A — 노트북 단독 (표준 ROS 2 패키지 + 모듈형 HMI 콘솔)

`cobot2_gazebo.launch.py`는 이벤트 기반(`OnProcessExit`)으로 Gazebo, DRCF, RG2/F/T 브리지, `cobot2_perception` (`grasp_estimator_node`), `cobot2_control` (`task_executor_node`)을 순서대로 기동합니다.

```bash
# 터미널 1: 로컬 격리 환경 전환 + Gazebo Harmonic 실물리 + 인식/제어 노드 기동
source scripts/ros_env.sh local
ros2 launch cobot2_sim cobot2_gazebo.launch.py

# 터미널 2: 모듈형 운영·디버그 HMI 콘솔 실행 (Action/Service/Dynamic Parameters 클라이언트)
source scripts/ros_env.sh local
ros2 run cobot2_hmi cobot2_hmi
```

1. **`관찰자세 (LOOKOUT)`**를 눌러 가상 D435i가 작업대를 내려다보게 합니다.
2. **파지점·축 지정**: 영상에서 **좌클릭**(RGB-D PCA 자동 추정), **좌클릭 드래그**(두 손가락 중심·닫힘축 `Yaw`·폭 직접 지정), **RViz2 Publish Point(`/clicked_point`)**, 또는 하단 **수동 직접 지정 바** 중 원하는 방식을 선택합니다. 오버레이에 물체 폭(초록)과 최소 사전 개방 폭(청록)이 실시간 표시됩니다.
3. **2스텝 Closed-Loop 파지 실행**: `2-Step 근접 재관측 ON` 상태에서 태스크(`HANDOVER`, `PLACE_AT`, `PLACE_ON_OBJECT`, `TIDY`, `PRESS`, `PUSH_SLIDE`)를 실행하면 **좁은 그리퍼 폭(20 mm)으로 이동 → Pre-grasp 도착 → 근접 `RefineGrasp.srv` 재관측 & 장애물 회랑 클램핑 → 최소 폭 사전 개방 → 단거리 하강 파지** 순으로 동작합니다.
4. **런타임 Dynamic Parameters & 수동 제어**: 브링업 재기동 없이 ROS 2 `SetParameters`로 `외력 상한(5~60 N)`·속도·2스텝 재관측을 즉시 바꿀 수 있으며, 우측 **`수동 조그 · 임의 좌표 · RG2`** 탭과 좌측 **실시간 외력 그래프 + 색상 로그 콘솔**로 상태를 확인합니다.
5. GUI 없이 자동 E2E 검증만 돌릴 때:
   ```bash
   # 터미널 1에서 headless:=true 로 기동 후
   source scripts/ros_env.sh local
   ros2 launch cobot2_sim cobot2_gazebo.launch.py headless:=true rviz:=false
   # 터미널 2에서 자동 E2E (센서·TF·GT-Free EstimateGrasp·2스텝 Closed-Loop PLACE_AT + PRESS) 실행
   source scripts/ros_env.sh local
   ros2 run cobot2_sim verify_gazebo_e2e --run-pick --run-press
   ```

### 3.3 실행 방법 B — 분산 실행 (`다른 노트북` Gazebo ↔ `4060 컴퓨터` 인식/HMI)

표준 ROS 2 패키지(`cobot2_perception`, `cobot2_control`, `cobot2_sim`, `cobot2_hmi`)가 타입 인터페이스(`cobot2_msgs`)로만 통신하므로 `source scripts/ros_env.sh lan <DOMAIN_ID>`로 전환해 `4060 컴퓨터`와 `다른 노트북`에 자유롭게 분산 배치할 수 있습니다.

```bash
# [다른 노트북] Gazebo + task_executor_node 기동 (인식 노드는 4060 컴퓨터로 분리)
source scripts/ros_env.sh lan 4
ros2 launch cobot2_sim cobot2_gazebo.launch.py start_estimator:=false

# [4060 컴퓨터 - 터미널 1] 세그멘테이션 모델 실행
source scripts/ros_env.sh lan 4
ros2 launch universal_seg_tools seg_rgbd.launch.py target_select_mode:=point_uv

# [4060 컴퓨터 - 터미널 2] 파지 추정 + 2스텝 RefineGrasp 노드 실행
source scripts/ros_env.sh lan 4
ros2 run cobot2_perception grasp_estimator_node --ros-args -p perception_mode:=auto

# [다른 노트북 또는 4060 컴퓨터] 모듈형 HMI 콘솔 실행
source scripts/ros_env.sh lan 4
ros2 run cobot2_hmi cobot2_hmi
```

> **참고**: 헤드리스 검증에서 `PLACE_AT` (머그컵 GT-free 클릭 → 물리 스톨 파지 `GRIP=1` → 15.7 cm 인양 → `place_default` 배치)와 `PRESS` (스프링 `call_button` 4.02 mm 물리 눌림 + `ForceExceed(z=6.33N>=6.00N)` 종료 후 원복)까지 실제 물리 왕복을 확인했습니다. (참고용 경량 초기 월드 [`sim/gazebo/cobot2_tabletop.sdf`](../sim/gazebo/cobot2_tabletop.sdf)도 유지되어 있습니다.)

---

## 4. Tier 3: Isaac Sim 5.1.0 (GPU 데스크탑) 연동 준비 설계

고충실도 물리 접촉·외력·시각 서보·대량 학습 데이터(`MimicGen`/`DART` + `BagRecorder(profile="train")`) 검증은 **GPU 데스크탑의 Isaac Sim 5.1.0**을 사용하는 것이 가장 효율적입니다.

### 4.1 환경 분리 원칙 (ABI 충돌 방지)
- Isaac Sim 내부 파이썬은 **Python 3.11**, ROS 2 Jazzy 기본 파이썬은 **Python 3.12**입니다.
- **같은 프로세스에서 `import rclpy`와 `isaacsim`을 섞지 않고**, Isaac Sim 내장 **ROS 2 Bridge(Action Graph)**를 통해 아래 표준 ROS 2 토픽으로만 `cobot2`와 통신합니다.

### 4.2 Isaac Sim 씬 구성 & 브리지 계약
1. **로봇 임포트**: `m0609_with_rg2_camera.urdf.xacro`를 `xacro`로 정적 URDF 변환 후 Isaac Sim URDF Importer로 USD 생성 (`Fix Base = True`, Self-Collision 활성화, RG2 손가락 마찰계수 ≥ 1.0).
2. **월드 배치**: `sim/gazebo/cobot2_tabletop.sdf`와 동일한 `base_link` 기준 좌표계로 작업대(`z = 0.099 m`), `cup`/`snack`/`remote`/`place_tray` 배치 (이후 도메인 랜덤화 대상).
3. **ROS 2 Bridge 토픽 계약 (Part 2·3 코드 무수정 연동 목표)**:
   - 카메라 출력: `/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`, `/camera/color/camera_info`
   - 상태 출력: `/joint_states`, `/onrobot/status` (또는 `/onrobot_joint_states`), `/rt_topic/actual_tcp_position`, `/rt_topic/external_tcp_force`, `/rt_topic/robot_state`
   - 제어 입력: `/dsr01/dsr_controller2/*` 브리지 어댑터(또는 `m0609_arm.py`의 `ArmBackend` 프로토콜을 구현한 경량 `IsaacJointBackend`) + `/onrobot/gripper_cmd`
4. **녹화·학습 파이프라인 연결**:
   - `task_executor_node.py` 실행 시 `environment:=isaac_sim`, `record_bag:=true`, `bag_profile:=train`으로 Raw MCAP 수집 → 추후 `mcap_to_lerobot.py` / `mcap_to_vlm_sft.py`로 변환.

---

## 5. 다음 확장 체크리스트
- [x] Tier 1: `virtual_scene.rviz` + `test_robot_tasks.py --virtual-assume-grasp`로 Wave 1 5종(`HANDOVER`, `PLACE_AT`, `PLACE_ON_OBJECT`, `TIDY`, `RETURN_LOOKOUT`) 구성 및 검증
- [x] Tier 2: `sim/gazebo/urdf/m0609_rg2_camera_gz.urdf.xacro` (`gz_ros2_control` + `rgbd_camera` + F/T + RG2 6축), `launch_cobot2_gazebo.py`, `click_grasp_e2e.py`, `verify_gazebo_e2e.py` 구현 및 헤드리스 물리 `PLACE_AT`/`PRESS` 검증 완료
- [ ] Tier 2 확장: `4060 컴퓨터` 원격 `universal_seg_tools` 실망 연동 테스트 및 MoveIt 2 통합 SRDF/OctoMap 연결
- [ ] Tier 3: GPU 데스크탑에서 `cobot2_tabletop.usd` + ROS 2 Bridge Action Graph 구성 및 `BagRecorder(profile="train")` 1회 왕복 검증
