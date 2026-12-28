# cobot2 전체 환경 세팅 & 단계별 검증 가이드 (팀원 공유용)

> **필독 — 먼저 환경 설정부터 완료하고 최신 변경 사항을 확인하세요 (2026-12-28 기준)**
> - **공유 브랜치**: `origin/feat/robot-tasks-share` (`cobot2`) + `https://github.com/jsbzzz/onrobot-ros2.git` (`feat/rg2-status-and-action`)
> - **네트워크 격리 필수**: 단일 PC는 `source scripts/ros_env.sh local`, M0609/RG2와 같은 스위치·공유기를 쓰는 멀티 PC는 [`config/cyclonedds/cyclonedds_unicast.xml`](../config/cyclonedds/cyclonedds_unicast.xml) 설정 후 `source scripts/ros_env.sh unicast`를 먼저 적용해야 `DRCF 3014`·`Modbus 502` 단절을 막을 수 있습니다.
> - **최근 주요 업데이트 요약 (2026-12-26~28)**:
>   - **패키지 구조 정리**: `cobot2_msgs` / `cobot2_perception` / `cobot2_control` / `cobot2_hmi` / `cobot2_sim` / `universal_seg_tools` 표준 ROS 2 패키지화 *(내부 모듈 세분화 및 타 파트 인터페이스 최종 합의는 후속 진행 예정)*
>   - **RG2 드라이버 포크 & M0609 제어 안정화**: 상태 비트마스크(`268`)·폭 레지스터·`pymodbus 3.x` 재기동·동시 Goal 거절 수정, RT `50 Hz`, 빈손 닫힘 미끄러짐(`GRASP_MISSED`), `PUSH_SLIDE` 수직 정렬·중심 오프셋, `safe_drop` Z 하향, `zones_real.yaml` 분리
>   - **파지 알고리즘(`local_antipodal`)**: `distanceTransform` 기반 내부 능선 + 국소 단면·회랑 회피(실기 5케이스 MAE `19.12 → 4.16 mm`), 물리 반경 2-존 자가-테두리/블리드 필터(`inner 3.0 mm` / `bleed 5.5 mm & z_p90 <= +26 mm`)
>   - **HMI 개선**: `--compressed` 지연 디코딩·`12 Hz` 스로틀, 타입 전용 브리지 메서드(`send_jog_pose`, `send_move_gripper` 등), 행별 `[적용]`·`[변경분 적용 (N건)]`·시작 시 `GetParameters` 자동 동기화, `base_link` 기본 조그, `Ctrl+C` 깔끔 종료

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

# 2) cobot2 저장소 최신화 (팀 공유 브랜치: feat/robot-tasks-share)
cd ~/workspace/cobot2
git fetch origin
git checkout feat/robot-tasks-share
git pull --ff-only origin feat/robot-tasks-share
```

### 완료 확인
```bash
git -C ~/cobot2_ws/src/onrobot-ros2 log --oneline -n 3
git -C ~/workspace/cobot2 log --oneline -n 3
```
- `onrobot-ros2`에 `fix(rg2): 실기 Modbus 상태 비트마스크...` (`67044fc`) 또는 이후 커밋이 보이면 정상입니다.

---

## Step 2. `doosan-robot2` RT 토픽 설정 확인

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
  cobot2_msgs cobot2_perception cobot2_control cobot2_hmi
```

### 완료 확인
```bash
source /opt/ros/jazzy/setup.bash
source ~/cobot2_ws/install/setup.bash
source ~/workspace/cobot2/install/setup.bash
ros2 pkg list | grep -E "onrobot_rg_control|cobot2_"
```
- `onrobot_rg_control`, `cobot2_control`, `cobot2_hmi`, `cobot2_msgs`, `cobot2_perception` 5개 패키지가 모두 출력되면 정상입니다.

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
