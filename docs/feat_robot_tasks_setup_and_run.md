# `feat/robot-tasks` 모듈별 의존성 · 설치 · 실행 가이드

`feat/robot-tasks` 브랜치의 6-DoF 파지·제어·시뮬레이션 모듈을 단일 PC(CPU/Gazebo) 또는 2PC 분산(제어·시뮬 호스트 + GPU 인식 호스트) 환경에서 설치·빌드·실행·검증하는 절차입니다.

> **참고**: 공식 통합 기준선(`main`)과 병합하기 전의 6-DoF 개발 브랜치 문서입니다. 병합 후 공통 설치 절차는 [`docs/team_setup_guide.md`](team_setup_guide.md) 및 [`docs/interface_contract.md`](interface_contract.md)를 우선 기준으로 삼습니다.

---

## 1. 모듈 구성 및 의존성 요약

| 패키지 | 역할 및 주요 실행 파일 | 필수 의존성 | 선택/외부 의존성 |
| :--- | :--- | :--- | :--- |
| `cobot2_msgs` | 정식 ROS 2 메시지·서비스·액션 (`GraspTarget`, `EstimateGrasp`, `RefineGrasp`, `QueryPoint3D`, `ExecuteTask`, `ManualMove`, `SegmentAtPixel`) | `rosidl_default_runtime`, `std_msgs`, `geometry_msgs`, `sensor_msgs`, `action_msgs` | — |
| `cobot2_perception` | `grasp_estimator_node`, `segment_action_server_node`, `legacy_selected_object_bridge`, 시각화 CLI(`run_exp01_self_filter`, `run_exp02_depth_edge`, `plot_mcap_episode`) | `rclpy`, `ament_index_python`, `cobot2_msgs`, `cv_bridge`, `tf2_ros`, `vision_msgs`, `visualization_msgs`, `python3-numpy`, `python3-scipy`, `python3-opencv`, `python3-matplotlib` | `onrobot_rg_description` (7-링크 RG2 STL 자가/씬 충돌 검사용), GPU PC 전용 `contact_graspnet_pytorch` ([`requirements-cgn.txt`](../src/cobot2_perception/requirements-cgn.txt)) |
| `cobot2_control` | `task_executor_node`, `real_hw_assistant` | `rclpy`, `ament_index_python`, `cobot2_msgs`, `control_msgs`, `tf2_ros`, `rosbag2_py`, `python3-numpy`, `python3-scipy`, `python3-yaml` | `dsr_msgs2` (`doosan-robot2`), `onrobot-ros2` 포크(`feat/rg2-status-and-action`) |
| `cobot2_orchestrator` | `voice_gateway_node`, `gaze_scene_adapter_node`, `task_orchestrator_node` | `rclpy`, `ament_index_python`, `cobot2_msgs`, `geometry_msgs`, `std_msgs`, `std_srvs`, `launch`, `launch_ros` | — |
| `cobot2_hmi` | `cobot2_hmi` (운영·디버그 GUI) | `rclpy`, `cobot2_msgs`, `cobot2_control`, `cv_bridge`, `python3-numpy`, `python3-pil`, `python3-tk` | — |
| `cobot2_sim` | Gazebo Harmonic 시뮬레이션 (`gz_rg2_bridge_node`, `gz_ft_and_button_bridge`, `gz_seg_gt_node`, `prepare_gz_urdf`, `verify_gazebo_e2e`, `build_scan_world`) | `ros_gz_sim`, `ros_gz_bridge`, `rclcpp_components`, `depth_image_proc`, `image_transport`, `compressed_image_transport`, `compressed_depth_image_transport`, `cobot2_msgs`, `cobot2_control`, `cobot2_perception`, `tf2_ros`, `control_msgs` | — |
| `universal_seg_tools` | `seg_node`, `mask_to_3d_node` | `rclpy`, `geometry_msgs`, `sensor_msgs`, `vision_msgs`, `python3-opencv`, `python3-numpy` | GPU 세그멘테이션 백엔드 모델(`YOLOE`/`FastSAM` 등) |

---

## 2. 사전 설치 및 빌드

### 2.1 시스템·브링업 워크스페이스 (`~/cobot2_ws`)

ROS 2 Jazzy 환경 기준으로 OnRobot RG2 드라이버 포크와 Doosan RT 토픽 설정을 먼저 맞춥니다.

```bash
# OnRobot RG2 드라이버 포크 (레지스터 268 비트마스크, ggwd/gwdf, /onrobot/gripper_cmd Action)
git clone -b feat/rg2-status-and-action https://github.com/jsbzzz/onrobot-ros2.git ~/cobot2_ws/src/onrobot-ros2

cd ~/cobot2_ws && source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select onrobot_rg_control onrobot_rg_description
```

`~/cobot2_ws/src/doosan-robot2/dsr_controller2/config/dsr_controller2.yaml`에서 아래 값을 확인합니다.
- `use_rt_topic_pub: true`
- `rt_timer_ms: 20` (`50 Hz`)
- `rt_topic_keys` 내 중복 `actual_joint_position` 제거

### 2.2 `cobot2` 저장소 빌드 (`feat/robot-tasks`)

```bash
cd ~/workspace/cobot2
git fetch origin && git checkout feat/robot-tasks && git pull

source /opt/ros/jazzy/setup.bash
source ~/cobot2_ws/install/setup.bash
rosdep install --from-paths src --ignore-src -r -y

colcon build --symlink-install --packages-select \
  cobot2_msgs cobot2_perception cobot2_control cobot2_orchestrator cobot2_hmi cobot2_sim
```

### 2.3 선택: GPU 인식 호스트의 Contact-GraspNet 의존성

CPU 전용 환경(`gpg_6dof`, `local_antipodal`, `cgn_mock_mode:=true`)에서는 설치하지 않습니다. CUDA가 구성된 GPU 인식 호스트에서만 [`src/cobot2_perception/requirements-cgn.txt`](../src/cobot2_perception/requirements-cgn.txt)에 따라 설치합니다.

```bash
pip install "torch>=2.1" "torchvision>=0.16"
pip install --no-build-isolation git+https://github.com/elchun/contact_graspnet_pytorch.git
# 체크포인트 가중치(*.pt, *.ckpt)는 저장소 외부 경로 또는 Git 미추적 디렉터리에 보관합니다.
```

> **주의**: `src/cobot2_perception/cobot2_perception/grasp_cgn_backend.py`는 `sys.path` 변조나 런타임 패키지 자동 설치를 수행하지 않으며, `grasp_algorithm=contact_graspnet` 호출 시점에만 `contact_graspnet_pytorch`를 지연 로드합니다.

---

## 3. DDS 격리 및 `scripts/ros_env.sh` (필수)

모든 터미널에서 실행 전에 반드시 `scripts/ros_env.sh`를 source합니다.

- **단일 PC** (Gazebo, Mock, 단일 PC 실기):
  ```bash
  source scripts/ros_env.sh local 4
  ```
- **2PC 분산** (M0609 `192.168.1.100` · RG2 `192.168.1.1`과 동일 스위치 공유):
  1. [`config/cyclonedds/cyclonedds_unicast.xml`](../config/cyclonedds/cyclonedds_unicast.xml)을 양쪽 호스트의 `~/.config/cyclonedds/cyclonedds_unicast.xml`에 복사합니다.
  2. `<Peers>` 항목에 **PC IP만** 입력합니다(로봇·그리퍼 IP 제외, `AllowMulticast=false` 유지).
  3. 양쪽 모든 터미널에서 동일한 도메인 ID로 실행합니다.
     ```bash
     source scripts/ros_env.sh unicast 4
     ```

> **중요 (7-링크 RG2 STL 로드)**: 오프라인 스크립트나 노드 실행 시 `source scripts/ros_env.sh`를 생략하면 `ament_index_python`이 `onrobot_rg_description`을 찾지 못해 7-링크 RG2 STL 자가/씬 충돌 검사가 비활성화됩니다.

---

## 4. 실행 방법

### 4.1 단일 PC: Gazebo + `gpg_6dof` 기준선

```bash
# 터미널 1: Gazebo Harmonic + Seg GT + 클릭 스냅샷 저장
source scripts/ros_env.sh local 4
ros2 launch cobot2_sim cobot2_gazebo.launch.py \
  scene:=fruits \
  sim_profile:=conservative \
  enable_seg_gt:=true \
  perception_mode:=remote_seg \
  grasp_algorithm:=gpg_6dof \
  save_click_snapshot:=true

# 터미널 2: 운영·디버그 HMI
source scripts/ros_env.sh local 4
ros2 run cobot2_hmi cobot2_hmi
```

### 4.2 2PC 분산: 제어·시뮬 호스트 + GPU 인식 호스트 (`contact_graspnet`)

별도 Action 서버를 추가하지 않고 기존 `grasp_estimator_node` 1개만 GPU 인식 호스트에서 실행합니다.

**제어·시뮬 호스트** (`grasp_estimator_node` 중복 방지 위해 `start_estimator:=false`):
```bash
source scripts/ros_env.sh unicast 4
ros2 launch cobot2_sim cobot2_gazebo.launch.py \
  scene:=fruits \
  start_estimator:=false \
  enable_seg_gt:=true
```

**GPU 인식 호스트**:
```bash
source scripts/ros_env.sh unicast 4
ros2 run cobot2_perception grasp_estimator_node --ros-args \
  -p use_sim_time:=true \
  -p perception_mode:=remote_seg \
  -p grasp_algorithm:=contact_graspnet \
  -p cgn_checkpoint_dir:=/path/to/cgn_ckpt \
  -p cgn_filter_mode:=filtered \
  -p robot_tcp_z_m:=0.222 \
  -p use_compressed:=true \
  -p save_click_snapshot:=true
```

- **HMI 콘솔(제어·시뮬 호스트)**: `ros2 run cobot2_hmi cobot2_hmi --compressed` (`cobot2_gazebo.launch.py`가 기본 `enable_compressed_camera:=true`로 `/camera/color/image_raw/compressed` 및 `/camera/aligned_depth_to_color/image_raw/compressedDepth`를 자동 발행)

- **CPU 환경 연결 스모크**: `cgn_mock_mode:=true`를 추가하면 모델 설치 없이 노드 간 서비스/토픽 왕복을 검증할 수 있습니다.
- **실기 연결 시**: `use_sim_time:=false`, `robot_tcp_z_m:=0.208`, `use_compressed:=true`로 전환하고 `segment_action_server_node`를 함께 기동합니다.
- **연결 확인**:
  ```bash
  ros2 service list | grep /cobot2/estimate_grasp
  ros2 node info /cobot2_grasp_estimator | head -n 25
  ```

### 4.3 실기 읽기 전용 사전 점검 (로봇 이동 0 mm)

```bash
source scripts/ros_env.sh local 4
ros2 run cobot2_control real_hw_assistant --check-only --compressed --tcp-z-mm 208.0 --expected-tcp GripperDA_v2
```

### 4.4 런타임 A/B 파라미터 전환

노드 재시작 없이 `grasp_estimator_node` 알고리즘과 필터를 전환할 수 있습니다.

```bash
ros2 param set /cobot2_grasp_estimator grasp_algorithm gpg_6dof          # 또는 contact_graspnet
ros2 param set /cobot2_grasp_estimator cgn_filter_mode raw               # 또는 filtered
ros2 param set /cobot2_grasp_estimator robot_min_reach_margin_m 0.050    # M0609 손목 중심 리치 마진(m)
```

---

## 5. `grasp_estimator_node` 주요 6-DoF 파라미터

| 파라미터 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `grasp_algorithm` | `local_antipodal` | `local_antipodal`, `local_antipodal_6dof(_world\|_hybrid)`, `gpg_6dof`, `contact_graspnet`, `pca_2d` |
| `enable_wrist_reach_filter` | `true` | `gpg_6dof`/`contact_graspnet` 외부 주입 손목 중심 최대 리치 필터 활성화 |
| `robot_shoulder_z_m` | `0.1345` | M0609 `joint_1` Z 높이 (`dsr_description2`) |
| `robot_max_reach_m` | `0.779` | M0609 최대 링크 합 (`L2 + L3 = 0.411 + 0.368`) |
| `robot_flange_d6_m` | `0.121` | M0609 `joint_6` 플랜지 오프셋 |
| `robot_tcp_z_m` | `0.222` | Gazebo `GripperDA_v2` 기준 (실기 `0.208` 오버라이드) |
| `robot_min_reach_margin_m` | `0.050` | `grasp`/`pre_grasp` 손목 중심 최소 여유 거리(m) |
| `cgn_checkpoint_dir` | `""` | Contact-GraspNet 체크포인트 디렉터리 |
| `cgn_filter_mode` | `filtered` | `raw`(모델 1위 그대로) / `filtered`(폭·리치·7-STL·자유공간 게이트 적용) |
| `cgn_max_width_m` | `0.095` | RG2 최대 가용 파지 폭(m) |
| `cgn_panda_grasp_depth_m` | `0.1034` | Panda gripper base → 패드 접촉 중심 `+Z` 오프셋(m) |
| `cgn_local_regions` / `cgn_forward_passes` | `true` / `1` | Contact-GraspNet 추론 옵션 |
| `cgn_device` / `cgn_mock_mode` | `cuda` / `false` | 추론 디바이스 및 CPU 연결 검증용 mock 플래그 |

> **Contact-GraspNet 좌표계 정규화 규약**: `Panda`(`+Z`=접근, `+X`=개폐, 원점=플랜지 기준) → `cobot2`(`+Z`=접근, `+Y`=닫힘, `+X=-Panda_Y`, `det=+1`, 원점=`p_base + 0.1034·Z`).

---

## 6. 오프라인 벤치마크 및 진단 로그

### 6.1 스냅샷 오프라인 비교 (`scripts/benchmark_cgn_vs_gpg.py`)

`runs/live_clicks/` 스냅샷은 Git 미추적(`.git/info/exclude`)이므로 별도 호스트에서 벤치마크할 때 `scp`/`rsync`로 복사합니다.

```bash
# 실제 GPU 체크포인트 비교 (7-STL 활성화를 위해 ros_env.sh 필수)
source scripts/ros_env.sh local 99
python3 scripts/benchmark_cgn_vs_gpg.py \
  --checkpoint-dir /path/to/cgn_ckpt \
  --out-dir runs/cgn_vs_gpg_real

# CPU 환경 파이프라인 스모크
source scripts/ros_env.sh local 99
python3 scripts/benchmark_cgn_vs_gpg.py --mock --limit 6 --out-dir runs/cgn_vs_gpg_mock
```

### 6.2 자동 검증 테스트

```bash
source scripts/ros_env.sh local 99
pytest tests/test_gpg_6dof_core.py tests/test_cgn_backend.py tests/test_phase2b_integration.py -v
```

### 6.3 실행 로그 추적 (`~/.ros/log/`)

```bash
grep -E "\[IK_CANDIDATES\]|\[ARM_STEP_END\]|\[gpg_6dof:remote_seg\]|\[cgn:remote_seg\]|GRASP_MISSED" ~/.ros/log/python3_*.log | tail -n 40
```

---

## 7. 현재 브랜치 기준 알려진 제약

- `contact_graspnet` 분기는 현재 `remote_seg` 경로(`SegmentAtPixel` 마스크·깊이 스냅샷 1:1 정합)에 연결되어 있습니다.
- `gpg_6dof`는 `p2–p98` AABB 중심 + 통과 후보 내 `full_both` 우선 정렬을 최소 기준치로 사용하며, 단일 시점 가림으로 `orange`/`pineapple`/`banana`에서는 `observed_single_side` 위주로 통과합니다.
- `tests/test_wave1_tasks.py::test_ros2_combined_mock_e2e_and_mcap_roundtrip`는 기존 외부 모듈 `test_robot_tasks` 미포함으로 실패하는 상태입니다.
- `origin/main` 통합 시 `skills.py`(6-DoF `PRESS` vs `PICK_HOLD`/`PLACE_HELD`), `docs/closed_loop_orchestrator_plan.md` 충돌 해소 및 `cobot2_msgs` 전체 재빌드가 필요합니다.
