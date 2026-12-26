# 실기 통합 테스트 런북 (`M0609 + RG2 + D435i`)

실기 환경이 준비되었을 때 현장에서 순서대로 실행·판정할 수 있도록 정리한 검증 프로토콜입니다.

> **안전 전제**: 모든 동작 단계는 주변 작업 공간을 비우고 **물리 비상정지(E-Stop) 버튼을 손에 쥔 상태**에서 진행합니다. 움직임이 없는 읽기·진단 단계를 먼저 통과한 뒤 동작 단계로 넘어갑니다.

---

## 0. 사전 준비 (Pre-flight)

### 0.1 네트워크 / DDS 확인
- 4060 컴퓨터와 다른 노트북 간 통신 시 IP 단편화(`IpReasmFails`)를 막기 위해 팀 공용 설정 적용을 권장합니다:
  ```bash
  ./config/cyclonedds/setup_cyclonedds.sh
  ```
- 유선 NIC가 빠졌거나 기존 데몬이 멈춘 경우:
  ```bash
  ps aux | grep ros2-daemon          # 이전 데몬 잔존 시 kill <PID>
  ros2 daemon stop && ros2 daemon start
  ros2 topic list
  ```

### 0.2 브링업 및 RT 토픽 설정 확인
1. **로봇 펜던트 상태**: 자동 모드(`mode=1`), 대기 상태(`state=1`), TCP **`GripperDA_v2`** 확인
2. **M0609 RT 토픽 활성화 (선택 권장, `mode:=real` 전용)**:
   - 저장소에 포함된 오버라이드 파일 [`../config/real_hw/dsr_rt_override.yaml`](../config/real_hw/dsr_rt_override.yaml)을 사용하면 원본 브링업 파일을 직접 수정하지 않고 100 Hz 상태·외력 스트림을 켤 수 있습니다 *(참고: RT 토픽이 꺼져 있어도 `task_executor`와 `cobot2_hmi`는 1 Hz `get_tool_force()` 폴백으로 외력 모니터·안전 정지가 정상 동작합니다)*.
3. **브링업 기동 (터미널 1 — 4060 컴퓨터)**:
   ```bash
   source /opt/ros/jazzy/setup.bash
   source ~/cobot2_ws/install/setup.bash
   ros2 launch m0609_rg2_bringup bringup.launch.py \
     mode:=real host:=<로봇_IP> rt_host:=<RT_IP> camera:=true
   ```
   *(DRCF 3.0+ 제어기는 `rt_host`가 실제 RT 인터페이스 IP와 일치해야 접속됩니다.)*

### 0.3 `cobot2` 실기 코어 노드 기동 & 대화형 프리플라이트/캘리브레이션 도우미 (필수 1순위)

실기 첫 동작 전, **한글 설명이 단계별로 함께 출력되는 대화형 점검·캘리브레이션 도우미(`real_hw_assistant`)**로 통신·TF·TCP(`222 mm`)·작업대 바닥 높이(`floor_z_mm`)·소폭 TCP 조그를 순서대로 확인합니다.

```bash
# 터미널 2: cobot2 실기 앱 노드(인식 + 태스크 실행기, 가상 스텁 없음) 기동
cd ~/workspace/cobot2
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash && source install/setup.bash
ros2 launch cobot2_control cobot2_real_app.launch.py record_bag:=true bag_profile:=debug

# 터미널 3-A: [무동작 점검] 로봇을 1 mm도 움직이지 않고 통신·해상도(1280x720)·7링크 TF·TCP(222 mm)·작업대 평면만 즉시 감사
ros2 run cobot2_control real_hw_assistant --check-only

# 터미널 3-B: [대화형 캘리브레이션] 단계별 설명과 함께 TCP 자동 등록 → 비접촉 깊이 vs 종이 접촉 floor_z_mm 교차 보정 → ±5° 안전 마이크로 조그
ros2 run cobot2_control real_hw_assistant

# 터미널 4: 운영·디버그 HMI 콘솔 기동 (1280x720 자동 스케일 보정 · TCP 3축 WASD/트랙패드 조그 · 6-DoF 반구 다이얼/Zg 바 내장)
ros2 run cobot2_hmi cobot2_hmi
```

| 도우미 단계 | 자동 점검 및 대화형 캘리브레이션 항목 | 실기 위험 방지 효과 |
| --- | --- | --- |
| **1단계. 통신·해상도 감사** | DDS 환경, `/dsr01/dsr_controller2/*`, RG2 액션(`/onrobot/gripper_cmd`), D435i `1280×720` RGB-D + `CameraInfo`, RT 스트림 주파수 | 브링업 누락·해상도 불일치·DDS 격리 실수를 동작 전에 즉시 차단 |
| **2단계. TF · RG2 7링크 확인** | `base_link ← camera_color_optical_frame` Hand-Eye 체인 및 `UrdfMeshSelfFilter`용 RG2 7개 충돌 메쉬 링크 `/tf` 수신 확인 | 2스텝 근접 재관측(`RefineGrasp.srv`) 시 그리퍼 손가락 자기 관측 100% 제거 보장 |
| **3단계. 활성 TCP `222 mm` 교차 검증** | 제어기 현재 TCP(`GripperDA_v2`) 조회 + `tool0` 대비 끝단 거리(`≈ 222.0 mm`) 대조, 미등록 시 1키 자동 등록 | 플랜지(`Z=0`) 기준 하강으로 인한 작업대 충돌 원천 차단 |
| **4단계. `floor_z_mm` 깊이+접촉 교차 보정** | ① 관찰 자세에서 D435i 깊이 평면 RANSAC/분위수로 비접촉 `floor_z_depth_mm` 및 테이블 기울기 측정<br>② 종이 한 장 마찰 접촉 시 TCP `Z`(`floor_z_touch_mm`)와 대조하여 **Hand-Eye Z 외참수 오차(`ΔZ`)** 진단 후 런타임 즉시 반영 | 실기 장착 높이 차이 보정 + 첫 파지 전 카메라 Hand-Eye 높이 오차 사전 검수 |
| **5~6단계. 외력 영점 & `±5°` 마이크로 조그** | `/cobot2/tare_ft` 영점 보정 후 공중 안전 위치에서 TCP 기준 `±5°` 회전(짐벌 락 없는 회전행렬 합성) 및 `±10 mm` 이동 확인, `bag/real_hw_preflight_*.json` 리포트 저장 | `ry=180°` 수직 자세 회전 특이점 부재 확인 및 감사 증적 자동 보존 |

---

## Track A. OnRobot RG2 Fork 검증 (5단계)

**대상**: `~/cobot2_ws/src/onrobot-ros2` (`feat/rg2-status-and-action` 브랜치)  
**도구**: [`../test_rg2_fork.py`](../test_rg2_fork.py)

```bash
source /opt/ros/jazzy/setup.bash
source ~/cobot2_ws/install/setup.bash

# 1) 무동작 상태 확인 (SSH 가능)
python3 test_rg2_fork.py --status

# 2) 대화형 GUI 테스트 (버튼 클릭 전까지 움직이지 않음)
python3 test_rg2_fork.py
```

| 단계 | 수행 절차 | 합격 기준 (Pass) |
| --- | --- | --- |
| **A1. 상태 · 실측 폭 · 안전 스위치** | `--status` 실행 후 자로 실제 손가락 폭 측정 및 S1/S2 안전 스위치 확인 | `/onrobot/status`가 ~50 Hz로 수신됨. `gwdf` 또는 `ggwd`가 실측 폭과 **±2 mm 이내** 일치. S1/S2 조작 시 `gsta` 비트 반응 확인 |
| **A2. 빈 손 열기/닫기** | 물체 없이 GUI에서 `열기(110 mm)` → `닫기(0 mm)` → `열기` (`15 N`) | 이동 중 `BUSY` 점등(`0→1→0`), 완료 시 `reached=True`, `stalled=False`, 닫힌 상태에서 `GRIP=0` |
| **A3. 물체 파지 & 힘 비교** | ① 일반 강체 물체를 `10 N` vs `25 N`으로 파지<br>② 얇은 물체(3 mm 이하 카드/자 등) 파지 | ① 힘 체감 차이 확인, `stalled=True`, `GRIP=1`, `gwdf`가 물체 폭과 일치<br>② 얇은 물체에서도 하드웨어 `GRIP=1` 정상 판정 |
| **A4. 이동 중 즉시 취소** | 열기 또는 닫기 시작 직후 빨간 **`STOP / 취소`** 버튼 클릭 | 즉시 정지(`rctr=8`), 로그에 `RESULT [CANCELED]` 출력 |
| **A5. 하위 호환 & 기본 힘** | `Legacy 'o'` / `Legacy 'c'` 호출, 노드 기동 직후 기본 파지력 확인 | `/onrobot/sendCommand` 정상 동작. 시작 기본 힘이 `40 N`이 아닌 `15 N`(`default_force`) 수준 |

- **Track A 전체 Pass 시 후속 조치**:
  1. [`onrobot_fork_plan.md`](onrobot_fork_plan.md) 6절 절차대로 `onrobot-ros2` fork를 GitHub에 공개하고 팀에 적용 방법 공유
  2. 별도 브랜치에서 [`../rg2_gripper.py`](../rg2_gripper.py)의 추측 로직(`wait_until_settled`, 폭 기반 `is_holding`)을 제거하고 `/onrobot/status` + `/onrobot/gripper_cmd` 기반으로 단순화

---

## Track B. Doosan M0609 어댑터 검증 (4단계)

**대상**: [`../m0609_arm.py`](../m0609_arm.py) (`dsr_controller2` 무수정)  
**도구**: [`../test_m0609_arm.py`](../test_m0609_arm.py)

```bash
source /opt/ros/jazzy/setup.bash
source ~/cobot2_ws/install/setup.bash

# 1) 무동작 RT/폴백 진단 및 CSV 기록
python3 test_m0609_arm.py --status --record results/m0609_diag.csv

# 2) 대화형 GUI 테스트 (버튼 클릭 전까지 움직이지 않음)
python3 test_m0609_arm.py --record results/m0609_hw_test.csv
```

| 단계 | 수행 절차 | 합격 기준 (Pass) |
| --- | --- | --- |
| **B1. 무동작 진단 & TCP 대조** | `--status` 실행 + GUI에서 `check_ready() 점검` 클릭. RViz TCP 좌표와 `TCP: X/Y/Z` 대조 | `use_rt_topic_pub: true`일 때 배지가 **`RT TOPIC`**, `RT ~100 Hz`, `fallback: 0` 유지. `check_ready OK` 통과. RViz/컨트롤러 TCP 일치 |
| **B2. 소폭 비동기 이동 & 즉시 취소** | 속도 `20~30 mm/s`, 폭 `20 mm`로 `Z +` → `Z -` 이동. 이어서 `40~50 mm` 이동 도중 **`STOP / 취소`** 클릭 | 정상 이동 시 `ARRIVED` 및 `fallback: 0` 유지. 취소 시 즉시 감속 정지 + `CANCELED` 출력 |
| **B3. 외력 정지 & CSV 검증** | `외력 정지`를 `10~15 N`으로 설정하고 저속(`15 mm/s`) 이동 중 손으로 가볍게 저항(또는 스펀지 접촉) | 임계치 초과 즉시 `move_stop` + `FORCE STOP` 출력. `results/m0609_hw_test.csv`에 `move_line_force_exceeded` 및 `source=rt_topic` 기록 확인 |
| **B4. 브링업 재기동 안정성** | 브링업을 `Ctrl+C`로 종료 후 5~10초 뒤 재실행 (`2~3회`) | RT 스트림 재접속 실패 없이 정상 복구 *(실패 시 `disconnect_rt_control` 주석 영향으로 기록하고 패치 여부 판단)* |

---

## Track C. D435i 정렬 및 작업대 기준 확인 (2단계)

| 단계 | 수행 절차 | 합격 기준 (Pass) |
| --- | --- | --- |
| **C1. 세그멘테이션 RGB-D 정합** | `ros2 launch universal_seg_tools seg_rgbd.launch.py rgb_topic:=/camera/color/image_raw depth_topic:=/camera/aligned_depth_to_color/image_raw camera_info_topic:=/camera/aligned_depth_to_color/camera_info device:=cuda:0 min_depth_m:=0.28 use_sensor_qos:=false` 실행 | 해상도 불일치 에러 없이 `seg/overlay`, `seg/target_cloud`, `seg/detections_3d` 정상 발행. RViz에서 점군이 실제 물체와 정합 |
| **C2. `FLOOR_Z` & Hand-Eye 확인** | 작업대 표면에 TCP를 맞춘 뒤 `python3 pick_lift.py --floor`로 `FLOOR_Z` 실측. `T_gripper2camera.npy` 확보 후 알려진 기준 물체 1개로 `base_link` 좌표 오차 측정 | 계산된 `base_link` 위치와 실측 물체 중심 오차가 허용 범위(예: `±10 mm` 이내) |

---

## Track D. Wave 1 통합 태스크 · 외력 캘리브레이션 · MCAP 부하 검증 (5단계)

Track A~C(단품) 통과 후, [`../robot_tasks.py`](../robot_tasks.py)·[`../bag_recorder.py`](../bag_recorder.py)·[`../config/zones.yaml`](../config/zones.yaml)을 실기에서 검증하고 현장 파라미터를 확정하는 통합 트랙입니다.

**도구**: [`../test_robot_tasks.py`](../test_robot_tasks.py) (실기 연결 GUI), [`../task_executor_node.py`](../task_executor_node.py)

```bash
source /opt/ros/jazzy/setup.bash
source ~/cobot2_ws/install/setup.bash

# 1) 실기 연결 Task GUI (버튼 클릭 전까지 움직이지 않음)
python3 test_robot_tasks.py

# 2) 또는 ROS 2 통합 실행 노드 기동 (Part 2/4 토픽·서비스 연동)
python3 task_executor_node.py --ros-args -p record_bag:=true -p bag_profile:=debug
```

| 단계 | 수행 절차 | 측정할 값 & 합격 기준 (Pass) |
| --- | --- | --- |
| **D0. 외력 부호 & 노이즈 바닥 실측** | ① 스펀지/작업대에 `-Z` 저속(`10 mm/s`) 접촉 시 `/rt_topic/external_tcp_force`의 `ΔFz` 부호 확인<br>② 빈손 vs `300 g`/`500 g` 하중을 들고 이동·회전(`ry=180° ↔ 135°`)할 때 `||ΔF||` 최대 변동폭 기록 | `ΔFz` 부호(`+` vs `-`) 확정. 이동 중 노이즈 바닥 대비 `touch_force_n`, `pull_threshold_n`, `ForceExceed.sustained_s`, `safety_max_force_n` 안전 여유(최소 2× 이상) 확인 |
| **D1. `zones.yaml` 현장 티칭 & 빈손 리허설** | C2의 `floor_z_mm` 반영 후 `user_handover`, `place_default`, `safe_drop`, `tidy_tray` 4슬롯 좌표를 현장에서 티칭하고 빈손 저속(`20 mm/s`) 순회 | 모든 구역에서 특이점·관절 한계·케이블 꼬임·충돌 없이 `RETURN_LOOKOUT` 및 구역 이동 완료 |
| **D2. Wave 1 소프트 터치 & 파지 검증** | 스펀지·종이컵 등 연질 물체로 `PLACE_AT`, `PLACE_ON_OBJECT`, `TIDY` 실행. 빈 공간 지정으로 `GRASP_MISSED` 동작 확인 | 소프트 터치 `ForceExceed` 조기 정상 종료 확인, `GRASP_MISSED` 시 자동 재열기+안전 상승 확인, `cup` `keep_level=True`(`ry=180°`) 유지 |
| **D3. `HANDOVER` 하이브리드 & Fail-Hold 검증** | ① 전달 위치에서 사람이 살짝 당길 때 해제 확인<br>② 수령 없이 타임아웃 시 그리퍼 유지 확인<br>③ `TRANSPORT` 중 `STOP` 클릭 후 `recover_place_down` / `recover_release` 실행 | 당김 시 정상 해제, 타임아웃 및 `STOP` 시 **`holding_object=True`(그리퍼 안 열림)** + `StopFlags` 기록, 복구 명령으로 안전 해제 완료 |
| **D4. `train` MCAP 부하 & Closed-loop 스모크 체크** | ① `BagRecorder(profile="train")`(D435i RGB-D + RT 100 Hz + RG2 50 Hz) 동시 녹화 30초 수행 후 `bag_recorder.py inspect` 실행<br>② `dsr_controller2`의 `force/task_compliance_ctrl` 및 `servol_stream` 가용성 스모크 확인 | 녹화 중 제어 루프 지연·카메라 FPS 드롭 없음, MCAP 무결성(`episode_context`/`primitive_cmd`/`task_event` 전량) 확인, 2차 Closed-loop 인터페이스 응답 기록 |

### Track D 실기 파라미터 확정 시트 (`config/zones.yaml` 갱신용)

| 파라미터 | 초기 초안 | 실기 측정값 | 측정 조건 메모 |
| --- | --- | --- | --- |
| `floor_z_mm` | `99.0` | | `pick_lift.py --floor` |
| `ΔFz` 접촉 부호 (`+z` / `-z`) | `"z"` (절대값) | | 스펀지 수직 접촉 시 |
| 빈손 이동 중 최대 `||ΔF||` 노이즈 | — | | 속도 `40 mm/s` |
| `300 g` 하중 이동/회전 최대 `||ΔF||` | — | | 물 든 컵 기준 |
| `touch_force_n` / `sustained_s` | `8.0 N` / `0.0 s` | | 노이즈 바닥 기반 튜닝 |
| `pull_threshold_n` | `4.0 N` | | 체감 당김 테스트 |
| `safety_max_force_n` | `20.0 N` | | 충돌 정지 테스트 |

---

## 문제 발생 시 즉시 롤백 절차

- **`onrobot-ros2` 원본 복구**:
  ```bash
  cd ~/cobot2_ws/src/onrobot-ros2
  git checkout main   # c6e3903 원본
  cd ~/cobot2_ws && colcon build --symlink-install --packages-select onrobot_rg_control
  ```
- **`dsr_controller2` RT 토픽 끄기**: `dsr_controller2.yaml`에서 `use_rt_topic_pub: false`로 복원 (`m0609_arm.py`는 코드 수정 없이 서비스 폴백으로 자동 동작).

---

## 실기 검증 결과 기록표

| 날짜 | 항목 | 결과 (PASS / FAIL) | 실측 메모 (오차, Hz, 증상) |
| --- | --- | --- | --- |
| | A1. RG2 상태 · 실측 폭 · S1/S2 | | |
| | A2. RG2 빈 손 열기/닫기 | | |
| | A3. RG2 파지 힘(`10N`/`25N`) · 얇은 물체 | | |
| | A4. RG2 이동 중 `cancel` | | |
| | A5. RG2 `Legacy` 회귀 · 기본 힘 `15N` | | |
| | B1. M0609 RT 수신 · `check_ready` · TCP 대조 | | |
| | B2. M0609 소폭 `amovel` · 즉시 `STOP` | | |
| | B3. M0609 외력 정지 · CSV 기록 | | |
| | B4. M0609 브링업 재기동 RT 안정성 | | |
| | C1. D435i `seg_rgbd` 정합 | | |
| | C2. `FLOOR_Z` · Hand-Eye 오차 | | |
| | D0. 외력 부호 & 노이즈 바닥 실측 | | |
| | D1. `zones.yaml` 티칭 · 빈손 리허설 | | |
| | D2. Wave 1 소프트 터치 · `GRASP_MISSED` | | |
| | D3. `HANDOVER` · Fail-Hold · 복구 | | |
| | D4. `train` MCAP 부하 · Closed-loop 스모크 | | |
