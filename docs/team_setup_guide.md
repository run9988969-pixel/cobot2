# cobot2 전체 환경 세팅 & 단계별 검증 가이드 (팀원 공유용)

> **필독 — 먼저 환경 설정부터 완료하고 최신 기준선(`main`)을 확인하세요 (2026-12-29 기준)**
> - **공식 통합 기준 브랜치**: `origin/main` (`cobot2`) + `https://github.com/jsbzzz/onrobot-ros2.git` (`feat/rg2-status-and-action`). *(구 스냅샷 `feat/robot-tasks-share`는 더 이상 갱신하지 않습니다.)*
> - **신규 개발 인터페이스 원칙**: 모든 신규·후속 개발은 임시 JSON 어댑터가 아닌 **`cobot2_msgs` 정식 인터페이스([`docs/interface_contract.md`](interface_contract.md))**를 직접 사용합니다.
> - **네트워크 격리 필수**: 단일 PC는 `source scripts/ros_env.sh local`, M0609/RG2와 같은 스위치·공유기를 쓰는 멀티 PC는 [`config/cyclonedds/cyclonedds_unicast.xml`](../config/cyclonedds/cyclonedds_unicast.xml) 설정 후 `source scripts/ros_env.sh unicast`를 먼저 적용해야 `DRCF 3014`·`Modbus 502` 단절을 막을 수 있습니다.
> - **최근 주요 업데이트 요약 (2026-12-26~29)**:
>   - **패키지 구조 & Stage A 오케스트레이터**: `cobot2_msgs` / `cobot2_perception` / `cobot2_control` / `cobot2_orchestrator` / `cobot2_hmi` / `cobot2_sim` / `universal_seg_tools` 표준 ROS 2 패키지화, 정식 인터페이스 규약서(`docs/interface_contract.md`) 수립
>   - **RG2 드라이버 포크 & M0609 제어 안정화**: 상태 비트마스크(`268`)·폭 레지스터·`pymodbus 3.x` 재기동·동시 Goal 거절 수정, RT `50 Hz`, 빈손 닫힘 미끄러짐(`GRASP_MISSED`), `GRIPPER_OCCUPIED` 교차 검증, 직통 `/cobot2/emergency_stop`, `Constraints.copy_with()` 필드 누락 수정, `HANDOVER` `hybrid` 모드 기본화, `zones_real.yaml` 분리
>   - **파지 알고리즘(`local_antipodal`)**: `distanceTransform` 기반 내부 능선 + 국소 단면·회랑 회피(실기 5케이스 MAE `19.12 → 4.16 mm`), 물리 반경 2-존 자가-테두리/블리드 필터(`inner 3.0 mm` / `bleed 5.5 mm & z_p90 <= +26 mm`), 촬영 시각(`depth_stamp`) TF 조회
>   - **HMI & 시뮬레이션**: `--compressed` 지연 디코딩·`12 Hz` 스로틀, 타입 전용 브리지 메서드, 행별 `[적용]`·`[변경분 적용]`·`GetParameters` 자동 동기화, 반응형 레이아웃 및 RG2 버튼 눌림 수정, worst-case 노이즈/마찰/지연 Gazebo 프로파일(`sim_profile:=conservative`) 추가

두산 **M0609** + OnRobot **RG2** (`feat/rg2-status-and-action` 포크) + RealSense **D435i** 환경에서 `cobot2` 인식·제어·HMI 스택을 처음부터 세팅하고 **각 단계마다 완료 여부를 직접 검증**할 수 있는 절차입니다.

---

## Step 1. 워크스페이스 구조 및 저장소 클론

권장 디렉터리 구성:
```text
~/cobot2_ws/src/
  ├── doosan-robot2        # 두산 M0609 ROS 2 드라이버 (Jazzy)
  ├── m0609_rg2_bringup    # 팔 + RG2 + D435i 통합 브링업
  └── onrobot-ros2         # RG2 Modbus/Action 드라이버 포크 (feat/rg2-status-and-action)

~/workspace/cobot2/        # cobot2 제어 · 인식 · HMI 패키지
```

### `onrobot-ros2` 포크(`feat/rg2-status-and-action`)를 사용하는 이유
상위 제어에서 직접 Modbus(`192.168.1.1:502`)로 우회하지 않고 **표준 ROS 2 인터페이스**만으로 RG2를 안전하게 제어하기 위해 아래 4건을 수정한 포크를 사용합니다.

| 항목 | 원본 `onrobot-ros2` | 포크 (`feat/rg2-status-and-action`) |
|---|---|---|
| 상태 토픽 (`/onrobot/status`) | `busy`, `grip`, `gwdf`, `safety` 미발행 또는 레지스터 `268` 비트마스크 오파싱 | `268` 상태 비트마스크(`busy`, `grip_detected`, `S1/S2`, `safety`) 정확 파싱 및 발행 |
| 폭 레지스터 (`ggwd` / `gwdf`) | 두 값 순서 혼동으로 오프셋 적용 폭 오측정 | `ggwd`(미적용) / `gwdf`(오프셋 적용 실제 폭) 정합 수정 |
| 표준 Action (`/onrobot/gripper_cmd`) | 단순 서비스(`'o'`/`'c'`) 중심이라 목표 폭·힘·진행 상태 추측 필요 | `GripperCommand` Action 제공 + 동작 중 중복 Goal 거절(`GOAL REJECTED`) |
| `pymodbus 3.x` 호환 | `/onrobot/restartPower` 호출 시 `write_register(..., values=...)` 인자 오류로 노드 크래시 | `pymodbus 3.x` 시그니처 수정으로 안전 잠금 해제 서비스 정상 동작 |

*(기존 `/onrobot/sendCommand` `'o'`/`'c'` 하위 호환은 그대로 유지됩니다.)*

### 실행
```bash
# 1) 드라이버 워크스페이스에 onrobot-ros2 포크 브랜치 반영
# (최초 클론 시)
git clone -b feat/rg2-status-and-action https://github.com/jsbzzz/onrobot-ros2.git ~/cobot2_ws/src/onrobot-ros2

# (이미 클론되어 있는 경우)
cd ~/cobot2_ws/src/onrobot-ros2
git remote add fork https://github.com/jsbzzz/onrobot-ros2.git 2>/dev/null || true
git fetch fork
git checkout -B feat/rg2-status-and-action fork/feat/rg2-status-and-action

# 2) cobot2 저장소 최신화 (공식 통합 기준 브랜치: main)
cd ~/workspace/cobot2
git fetch origin
git checkout main
git pull --ff-only origin main
```

### 완료 확인
```bash
git -C ~/cobot2_ws/src/onrobot-ros2 log --oneline -n 3
git -C ~/workspace/cobot2 log --oneline -n 3
```
- `onrobot-ros2`에 `fix(rg2): 실기 Modbus 상태 비트마스크...` (`67044fc`) 또는 이후 커밋이 보이면 정상입니다.

---

## Step 2. `doosan-robot2` RT 토픽 설정 확인

### RT 토픽(`50 Hz`)을 설정해야 하는 이유
- **서비스 폴링의 한계**: `use_rt_topic_pub: false`(기본값)에서는 위치·외력을 매번 동기 서비스로 조회해야 하므로, 이동 중 응답 지연과 `dsr_controller2` 콜백 큐 경합이 발생합니다.
- **50 Hz(`rt_timer_ms: 20`) 선택 이유**: 외력 정지·실시간 텔레메트리에 충분한 주기를 확보하면서도 서비스 콜백 큐 여유를 남기기 위한 균형값입니다.
- **중복 키 제거**: `rt_topic_keys`에 `actual_joint_position`이 중복되면 불필요한 발행량이 늘어(`300 → 250 msgs/s`) 반드시 제거해야 합니다.
- **자동 폴백**: RT 토픽이 비활성화된 환경에서도 `task_executor_node`는 자동으로 서비스 폴백으로 동작하도록 설계되어 있습니다.

실기에서 50 Hz 고속 TCP 위치·속도·외력·로봇 상태를 받기 위해 `~/cobot2_ws/src/doosan-robot2/dsr_controller2/config/dsr_controller2.yaml`에 아래 설정을 확인/반영합니다.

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
> **주의**: `actual_joint_position`이 중복으로 들어가 있지 않은지 확인하세요. (중복 제거 시 `300 → 250 msgs/s`)

### 완료 확인
```bash
grep -n -A 8 "use_rt_topic_pub" ~/cobot2_ws/src/doosan-robot2/dsr_controller2/config/dsr_controller2.yaml
```

---

## Step 3. 빌드 (`--symlink-install`)

```bash
# 1) 드라이버 워크스페이스 (onrobot-ros2 수정 반영)
cd ~/cobot2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select onrobot_rg_control

# 2) cobot2 워크스페이스
cd ~/workspace/cobot2
source /opt/ros/jazzy/setup.bash
source ~/cobot2_ws/install/setup.bash
colcon build --symlink-install --packages-select \
  cobot2_msgs cobot2_perception cobot2_control cobot2_orchestrator cobot2_hmi cobot2_sim
```

### 완료 확인
```bash
source /opt/ros/jazzy/setup.bash
source ~/cobot2_ws/install/setup.bash
source ~/workspace/cobot2/install/setup.bash
ros2 pkg list | grep -E "onrobot_rg_control|cobot2_"
```
- `onrobot_rg_control`, `cobot2_control`, `cobot2_hmi`, `cobot2_msgs`, `cobot2_orchestrator`, `cobot2_perception`, `cobot2_sim` 7개 패키지가 모두 출력되면 정상입니다.

---

## Step 4. 네트워크 / DDS 격리 설정 (`scripts/ros_env.sh`)

> **중요 (실기 단절 방지)**: M0609(`192.168.1.100`)와 OnRobot RG2(`192.168.1.1`)는 일반 TCP 통신이지만, **동일 스위칭 허브에 CycloneDDS `AllowMulticast=true`가 켜지면** 카메라·깊이·RT 토픽 멀티캐스트가 스위치 전체로 쏟아져 하트비트 알람(`3014`)과 Modbus(`502`) 타임아웃이 동시에 발생합니다.

- **단일 PC로 실기 테스트할 때**: 모든 터미널에서 반드시 `local` 모드로 source합니다.
  ```bash
  source ~/workspace/cobot2/scripts/ros_env.sh local
  ```
  - ROS 2 토픽(카메라/HMI/TF/RT)은 `127.0.0.1` 내부에만 격리되고, 로봇/그리퍼 TCP 통신만 유선 LAN으로 나갑니다.
- **멀티 PC (GPU PC 연동)일 때**: 먼저 PC당 1회 유니캐스트 설정 XML을 생성합니다 (`<AllowMulticast>false</AllowMulticast>`, 로봇/그리퍼 IP는 제외하고 통신할 PC IP만 입력).
  ```bash
  # 최초 1회: 실제 PC IP만 쉼표로 입력 (127.0.0.1 자동 포함)
  cd ~/workspace/cobot2
  ./config/cyclonedds/setup_cyclonedds.sh --unicast --peers <MAIN_PC_IP>,<LAPTOP_IP_1>,<LAPTOP_IP_2>

  # 이후 모든 터미널에서 실행
  source ~/workspace/cobot2/scripts/ros_env.sh unicast 4
  ```
  > **주의**: `ros_env.sh lan`은 `cyclonedds.xml`(`AllowMulticast=true`)을 사용하므로 M0609/RG2와 공유하는 스위치·공유기에서는 사용하지 마세요.

### 완료 확인
```bash
source ~/workspace/cobot2/scripts/ros_env.sh status
```
- **단일 PC (`local`)**: `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, `CYCLONEDDS_URI=<unset>`
- **멀티 PC (`unicast`)**: `ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET`, `CYCLONEDDS_URI=file:///home/<user>/.config/cyclonedds/cyclonedds_unicast.xml` (`ROS_DOMAIN_ID=4`)

---

## Step 5. 실기 브링업 · TCP 확인 · 앱/HMI 기동

> **안전 수칙**: 티칭펜던트(TP)에서 **TCP = `GripperDA_v2` (Z ≈ 208 mm), Tool Weight ≈ 1.4 kg** 활성화 후 자동(Auto) 모드로 전환하세요. 브링업을 종료한 뒤 다시 켤 때는 DRCF RT 세션 정리를 위해 **5~10초 대기**합니다.

```bash
# [터미널 1] 실기 브링업 (CPU 절약: 기본 RViz 끔)
source ~/workspace/cobot2/scripts/ros_env.sh local
ros2 launch m0609_rg2_bringup bringup.launch.py \
  mode:=real host:=192.168.1.100 camera:=true rviz:=false
```

### Step 5-1. TCP & 드라이버 생존 1초 확인 (새 터미널)
```bash
source ~/workspace/cobot2/scripts/ros_env.sh local
ros2 service call /dsr01/dsr_controller2/tcp/get_current_tcp dsr_msgs2/srv/GetCurrentTcp "{}"
timeout 2 ros2 topic hz /onrobot/status
timeout 2 ros2 topic hz /rt_topic/external_tcp_force
```
- `info: 'GripperDA_v2'`, `/onrobot/status` ≈ `50 Hz`, `/rt_topic/external_tcp_force` ≈ `50 Hz`가 나오면 정상입니다.

### Step 5-2. 앱 노드 & HMI 기동
```bash
# [터미널 2] 인식 + 제어 앱 노드 (실기 압축 영상 + 지연 디코딩 + zones_real.yaml 기본 적용)
cd ~/workspace/cobot2
source scripts/ros_env.sh local
ros2 launch cobot2_control cobot2_real_app.launch.py record_bag:=false

# [터미널 3] HMI 콘솔
cd ~/workspace/cobot2
source scripts/ros_env.sh local
ros2 run cobot2_hmi cobot2_hmi --compressed
```

---

## 멀티 PC 환경 구성 및 분산 실행 가이드 (`unicast`)

로봇·그리퍼·카메라 브링업의 CPU 부하를 분산하거나 GPU PC에서 세그멘테이션(`universal_seg_tools`)·HMI를 실행할 때 사용합니다. **단일 스위치/공유기에 M0609(`192.168.1.100`)와 RG2(`192.168.1.1`)가 함께 물려 있다면 반드시 `unicast` 모드로 실행해야 합니다.**

### 권장 역할 배치 예시

```text
[브링업/제어 PC] (유선 LAN)
  ├── m0609_rg2_bringup (M0609 + RG2 + D435i)
  └── cobot2_task_executor (안전 가드 · ExecuteTask/ManualMove)

[연산/운영 PC (GPU)] (유선 LAN)
  ├── universal_seg_tools (선택: seg_node + mask_to_3d_node)
  ├── cobot2_grasp_estimator (RGB-D 파지 추정 · RefineGrasp.srv)
  └── cobot2_hmi --compressed (운영 콘솔 · 지연 디코딩)
```

> **주의**: `AllowMulticast=false` 설정에서 `<Peers>`에는 **ROS 2를 실행하는 PC IP만** 넣으세요. 로봇(`192.168.1.100`)과 그리퍼(`192.168.1.1`) IP는 넣지 않습니다.

### 1) 모든 참여 PC에서 1회 설정
```bash
cd ~/workspace/cobot2
# 모든 참여 PC의 유선 LAN IP를 쉼표로 동일하게 지정 (127.0.0.1 자동 포함)
./config/cyclonedds/setup_cyclonedds.sh --unicast --peers <MAIN_PC_IP>,<LAPTOP_IP_1>,<LAPTOP_IP_2>
```
- 유선 LAN과 Wi-Fi가 동시에 켜진 PC라면 `--nic <유선_NIC_이름>` 옵션을 함께 지정해 DDS가 Wi-Fi로 나가지 않게 고정하세요 (`ip -br a`로 인터페이스 이름 확인).

### 2) 모든 PC의 모든 터미널에서 실행
```bash
source ~/workspace/cobot2/scripts/ros_env.sh unicast 4
# 이전 모드(local/lan)에서 전환했다면 데몬 캐시를 1회 초기화
ros2 daemon stop && ros2 daemon start
```

### 3) 분산 실행 명령 예시
```bash
# [PC A: 브링업 + 제어]
# 터미널 1: 실기 브링업
source ~/workspace/cobot2/scripts/ros_env.sh unicast 4
ros2 launch m0609_rg2_bringup bringup.launch.py \
  mode:=real host:=192.168.1.100 camera:=true rviz:=false

# 터미널 2: 태스크 실행기만 단독 실행
source ~/workspace/cobot2/scripts/ros_env.sh unicast 4
ros2 run cobot2_control task_executor_node --ros-args \
  -p environment:=real \
  -p namespace:=/dsr01 \
  -p zones_config:=$(ros2 pkg prefix cobot2_control)/share/cobot2_control/config/zones_real.yaml \
  -p use_rt_topics:=true \
  -p auto_move_lookout:=false \
  -p enable_closed_loop_refine:=true \
  -p record_bag:=false

# [PC B: 인식 + HMI (GPU PC 등)]
# 터미널 1: 파지 추정기만 단독 실행 (압축 영상 구독)
source ~/workspace/cobot2/scripts/ros_env.sh unicast 4
ros2 run cobot2_perception grasp_estimator_node --ros-args \
  -p perception_mode:=auto \
  -p self_filter_mode:=urdf_mesh \
  -p floor_z_m:=0.0036 \
  -p use_compressed:=true

# 터미널 2: HMI 콘솔
source ~/workspace/cobot2/scripts/ros_env.sh unicast 4
ros2 run cobot2_hmi cobot2_hmi --compressed
```

### 4) 멀티 PC 통신 확인
- 각 PC에서 `source ~/workspace/cobot2/scripts/ros_env.sh status` 출력에 `ROS_DOMAIN_ID=4`, `ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET`, `CYCLONEDDS_URI=file:///home/<user>/.config/cyclonedds/cyclonedds_unicast.xml` 확인
- **PC B**에서 **PC A**의 노드·토픽이 보이는지 확인:
  ```bash
  ros2 node list
  timeout 2 ros2 topic hz /onrobot/status
  timeout 2 ros2 topic hz /rt_topic/external_tcp_force
  ```
- 보이지 않으면 방화벽(`ufw`), PC별 `ROS_DOMAIN_ID` 일치 여부, `<Peers>` IP 오타, `ros2 daemon stop && ros2 daemon start` 여부를 먼저 점검합니다.

---

## 핵심 제어 설계 참고: 비동기 이동 (`sync_type=1`: `amovel` / `amovej`)

*(드라이버 포크 및 RT 토픽 상세 근거는 위 [Step 1](#step-1-워크스페이스-구조-및-저장소-클론) · [Step 2](#step-2-doosan-robot2-rt-토픽-설정-확인)에 정리되어 있습니다.)*

- `cobot2_control`의 [`m0609_arm.py`](../src/cobot2_control/cobot2_control/m0609_arm.py)는 모든 직선·관절 이동 명령을 **항상 비동기(`sync_type=1`)**로 전송합니다.
- **동기(`sync_type=0`) 사용 시 문제**: 이동이 끝날 때까지 `dsr_controller2` 서버 콜백 그룹과 `rt_timer`가 블로킹되어, 이동 중 외력 상한 감지나 취소·비상 정지(`motion/move_stop`) 응답이 늦어지거나 막힙니다.
- **비동기 + 외부 감시 구조**: 이동 명령은 즉시 반환하고, 상위 실행기가 RT 토픽(또는 폴백)으로 포즈·외력(`ΔF`)·취소 신호·타임아웃을 계속 감시하다가 조건 충족 시 즉시 `motion/move_stop`(`stop_mode=2` Soft Stop)을 호출합니다.

---

## 패키지 · 노드별 역할 설명 및 개별 실행 명령

일괄 런치(`cobot2_real_app.launch.py`, `cobot2_gazebo.launch.py`) 대신 특정 노드만 띄워 디버깅하거나 분산 배치할 때 사용합니다.

### 주요 런치 파일 인자 정리

#### `cobot2_control/cobot2_real_app.launch.py` (실기 · Virtual 브링업용)
| 인자 | 기본값 | 설명 |
|---|---|---|
| `environment` | `real` | `real` / `virtual` |
| `namespace` | `/dsr01` | 두산 컨트롤러 네임스페이스 |
| `perception_mode` | `auto` | `auto` / `remote_seg` / `local_rgbd_pca` |
| `self_filter_mode` | `urdf_mesh` | `urdf_mesh`(URDF STL 7-링크) / `z_slice`(비교용) |
| `floor_z_m` | `0.0036` | 실기 D435i 깊이 기준 작업대 Z `[m]` |
| `zones_config` | `zones_real.yaml` | 실기 TCP 기준 작업공간/구역 YAML 경로 |
| `auto_move_lookout` | `false` | 시작 시 자동 관찰자세 이동 여부(실기는 안전상 `false`) |
| `enable_closed_loop_refine` | `true` | 2-Step 근접 재관측(`RefineGrasp.srv`) |
| `use_compressed` | `true` | 실기 LAN 대역폭 보호용 압축 이미지/깊이 구독 |
| `record_bag` / `bag_profile` | `true` / `debug` | `bag/` MCAP 자동 녹화 여부 및 프로파일(`debug` / `train`) |
| `start_legacy_bridge` | `false` | `/selected_object` 레거시 브리지 동시 기동 |
| `rviz_debug` / `rviz_config` | `false` / `self_filter_debug.rviz` | Self-Filter 디버그 RViz2 동시 기동 |

#### `cobot2_sim/cobot2_gazebo.launch.py` (Gazebo Harmonic 시뮬레이션용)
| 인자 | 기본값 | 설명 |
|---|---|---|
| `headless` | `false` | GUI 없이 `gz sim` 서버만 실행 |
| `rviz` / `rviz_config` | `false` / `""` | RViz2 동시 기동 및 설정 파일 지정 |
| `start_executor` / `start_estimator` | `true` / `true` | 제어/인식 노드 개별 기동 여부 |
| `auto_move_lookout` | `true` | 시뮬 시작 시 자동으로 관찰자세 이동 |
| `perception_mode` / `self_filter_mode` | `auto` / `urdf_mesh` | 실기와 동일 인터페이스 |
| `enable_closed_loop_refine` | `true` | 2-Step 근접 재관측 활성화 |
| `record_bag` / `bag_profile` / `bag_dir` | `false` / `debug` / `""` | MCAP 녹화 설정 (`bag_dir` 비우면 `<ws>/bag`) |
| `world` / `host` / `rt_host` | 기본 월드 / `127.0.0.1` | SDF 월드 및 DRCF 에뮬레이터 주소 |

### 1) `cobot2_perception` — 인식 · 파지 추정
| 실행 파일 (`ros2 run cobot2_perception ...`) | 역할 | 주요 파라미터 / 비고 |
|---|---|---|
| `grasp_estimator_node` | RGB-D(또는 압축 토픽)와 TF를 받아 3D 깊이 단차 분리(`14 mm`), URDF 7-링크 Self-Filter, 물리 반경 2-존 스테레오 블리드 필터, `local_antipodal` 파지 추정 및 `RefineGrasp.srv` 근접 재관측 수행 | `perception_mode`(`auto`/`local_rgbd_pca`/`remote_seg`), `grasp_algorithm`(`local_antipodal`/`pca_2d`), `self_filter_mode`(`urdf_mesh`/`z_slice`), `depth_edge_jump_m`(`0.014`), `floor_z_m`(`0.0036` 실기 / `0.099` Gazebo), `use_compressed`(`true`/`false`) |
| `legacy_selected_object_bridge` | 기존 `/selected_object` JSON 토픽 호환용 선택적 브리지 | 기본 비활성 (`start_legacy_bridge:=true`로 기동) |
| `plot_mcap_episode` | 녹화된 `bag/<episode_dir>` MCAP 에피소드 대시보드 PNG 생성 | `ros2 run cobot2_perception plot_mcap_episode bag/<dir> out.png` |
| `run_exp01_self_filter` / `run_exp02_depth_edge` | Exp 01(Self-Filter) · Exp 02(3D 깊이 단차) 재현·비교 시각화 유틸 | 오프라인 비교 리포트 생성용 |

```bash
# 개별 실행 예시 (실기 기준)
ros2 run cobot2_perception grasp_estimator_node --ros-args \
  -p perception_mode:=auto \
  -p self_filter_mode:=urdf_mesh \
  -p grasp_algorithm:=local_antipodal \
  -p floor_z_m:=0.0036 \
  -p use_compressed:=true

# 실행 중 실시간 파라미터 전환 예시
ros2 param set /cobot2_grasp_estimator grasp_algorithm pca_2d
ros2 param set /cobot2_grasp_estimator self_filter_mode z_slice
```

### 2) `cobot2_control` — 태스크 실행 · 안전 가드 · 진단 도구
| 실행 파일 (`ros2 run cobot2_control ...`) | 역할 | 주요 파라미터 / 옵션 |
|---|---|---|
| `task_executor_node` | `ArmStep`+`GripStep` 통일 프리미티브 기반 7종 태스크(`RETURN_LOOKOUT`, `HANDOVER`, `PLACE_AT`, `PLACE_ON_OBJECT`, `TIDY`, `PRESS`, `PUSH_SLIDE`), `ExecuteTask`/`ManualMove` Action 서버, 외력/작업영역 가드, `GRASP_MISSED` 빈손 감지, 선택적 MCAP 녹화 | `environment`(`real`/`virtual`), `namespace`(`"/dsr01"`), `zones_config`, `use_rt_topics`, `auto_move_lookout`, `enable_closed_loop_refine`, `record_bag`, `bag_profile`(`debug`/`train`), Dynamic Parameters(`safety_max_force_n`, `grip_force_n`, `touch_force_n`, `travel_speed_m_s`, `descend_speed_m_s`, `grip_depth_m` 등) |
| `real_hw_assistant` | DDS·M0609·RG2 포크·D435i·Hand-Eye TF·TCP·작업대 높이(`floor_z_mm`) 점검 및 대화형 캘리브레이션 도구 | `--check-only`(무동작 감사), `--compressed`, `--tcp-z-mm 208.0`, `--expected-tcp GripperDA_v2`, `--namespace /dsr01` |
| `bag_recorder` | 독립 실행형 MCAP 녹화 유틸 | 보통 `task_executor_node`의 `record_bag:=true`로 연동 |
| `virtual_scene_pub` | 실기/Gazebo 없이 RViz 가상 씬 마커 발행 리허설용 | `/cobot2/virtual_scene` 마커 출력 |

```bash
# 개별 실행 예시 (실기 기준)
ros2 run cobot2_control task_executor_node --ros-args \
  -p environment:=real \
  -p zones_config:=$(ros2 pkg prefix cobot2_control)/share/cobot2_control/config/zones_real.yaml \
  -p use_rt_topics:=true \
  -p auto_move_lookout:=false \
  -p record_bag:=false

# 런치 파일(grasp_estimator + task_executor 일괄) 주요 인자
ros2 launch cobot2_control cobot2_real_app.launch.py \
  use_compressed:=true floor_z_m:=0.0036 record_bag:=false rviz_debug:=false
```

### 3) `cobot2_hmi` — 운영 · 수동 조그 · 디버그 콘솔
| 실행 파일 (`ros2 run cobot2_hmi ...`) | 역할 | 주요 옵션 |
|---|---|---|
| `cobot2_hmi` | 카메라 클릭/드래그 타깃 지정, `ExecuteTask`/`ManualMove` 호출, 6-DoF 반구 다이얼/`Zg` 바, `base_link` 기본 수동 조그, 시작 시 `GetParameters` 자동 동기화 및 행별/변경분 파라미터 적용, 지연 디코딩(`12 Hz` 스로틀) | `--compressed`(실기 권장), `--rgb-topic`, `--grasp-overlay-topic`, `--seg-overlay-topic` |

```bash
ros2 run cobot2_hmi cobot2_hmi --compressed
```

### 4) `universal_seg_tools` — 원격 2D/3D 세그멘테이션 (GPU PC 권장)
| 실행 파일 (`ros2 run universal_seg_tools ...`) | 역할 | 주요 연동 토픽 |
|---|---|---|
| `seg_node` | 범용 2D 세그멘테이션(`YOLOE` / `FastSAM`) 및 오버레이 발행 | `/seg/overlay` (HMI에서 확인 가능) |
| `mask_to_3d_node` | 2D 마스크 + 정렬 깊이를 3D 점군/검출 정보로 변환해 파지 추정기로 전달 | `/seg/target_uv`, `/seg/target_cloud`, `/seg/detections_3d` |

```bash
ros2 run universal_seg_tools seg_node
ros2 run universal_seg_tools mask_to_3d_node
```

### 5) `cobot2_sim` — Gazebo Harmonic 시뮬레이션
| 실행 파일 / 런치 | 역할 |
|---|---|
| `ros2 launch cobot2_sim cobot2_gazebo.launch.py` | Gazebo Harmonic 월드 + 통합 URDF + 브리지 + 인식/제어 노드 일괄 기동 (`rviz:=true`, `record_bag:=true` 선택) |
| `gz_rg2_bridge_node` | 시뮬 RG2 그리퍼 상태/명령 브리지 (`/onrobot/*` 인터페이스 호환) |
| `gz_ft_and_button_bridge` | 시뮬 외력(`/rt_topic/external_tcp_force`) 및 버튼 이벤트 브리지 |
| `verify_gazebo_e2e` | Gazebo E2E 자동 검증 스크립트 |

---

## Step 6. 최종 기능 점검 체크리스트

1. **사전 진단 스크립트 통과 확인**
   ```bash
   source ~/workspace/cobot2/scripts/ros_env.sh local
   ros2 run cobot2_control real_hw_assistant --check-only --compressed --tcp-z-mm 208.0 --expected-tcp GripperDA_v2
   ```
   - M0609, RG2 Fork 액션, D435i `1280×720`, Hand-Eye TF, RG2 7/7 링크 TF가 모두 `[정상]`이면 완료.
2. **그리퍼 단품 확인**: `열기(110 mm) → 100 mm`, `닫기(0 mm) → ~1 mm`, `busy` 중 중복 목표 `GOAL REJECTED`.
3. **수동 조그 확인**: HMI `수동 조그` 탭(기본 `Base`)에서 `±Z 20 mm` 즉시 이동 확인.
4. **파지 알고리즘 A/B 전환 확인**:
   ```bash
   ros2 param set /cobot2_grasp_estimator grasp_algorithm local_antipodal  # 기본(국소 평행면·회랑 탐색)
   ros2 param set /cobot2_grasp_estimator grasp_algorithm pca_2d           # 기존(전역 2D PCA 비교용)
   ```
5. **태스크 1회 완주 확인**: 물체 클릭(또는 드래그) → 빈 바닥 우클릭(`● 우클릭 3D 지점` 자동 전환 확인) → `PLACE_AT` → `HANDOVER`(손으로 당겨 해제).

---

## 자주 겪는 문제 빠른 해결

| 증상 | 원인 | 해결 |
|---|---|---|
| 알람 `3014` 하트비트 손실 + RG2 `502` 타임아웃 동시 발생 | 공용 LAN의 `AllowMulticast=true` 플러딩 | 모든 터미널 `source scripts/ros_env.sh local` |
| `/onrobot/restartPower` 호출 시 드라이버 크래시 | 구버전 `onrobot-ros2` `pymodbus 3.x` 버그 | `feat/rg2-status-and-action` 브랜치 최신 pull & 재빌드 |
| `GRIP` 버튼 상시 초록 / `0 mm` 닫기가 `~8 mm`에서 정지 | 구버전 Modbus 상태 비트마스크 오파싱 & URDF 클램핑 | `feat/rg2-status-and-action` 최신 pull & 재빌드 |
| `base=[...]` Z가 작업대와 다름 | 실기 TCP 바닥(`29.5 mm`) vs Gazebo(`99.0 mm`) | `cobot2_real_app.launch.py` 기본값(`zones_real.yaml`, `floor_z_m:=0.0036`) 사용 확인 |
| `Ctrl+C`로 HMI 창이 안 닫힘 | 구버전 Tkinter 시그널 미처리 | 최신 `cobot2_hmi` 재빌드 후 확인 |
