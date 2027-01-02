# Track A 실기 통합 실행 · 시연 시나리오 · 촬영 환경 런북

Doosan **M0609** + OnRobot **RG2** + 손목 **RealSense D435i** + 웹캠 시선·음성 통합 파이프라인(**4-DoF `local_antipodal` 정식 본선**)의 현장 기동, 프리플라이트 검증, 시연 시나리오 연출 및 영상 촬영 환경 구성을 단일 문서로 정리한 운영 런북입니다.  
*(브라우저용 시각 가이드 및 인터랙티브 체크리스트는 동일 경로의 [`track_a_demo_runbook.html`](track_a_demo_runbook.html) 참조)*

> **필수 안전 원칙**
> 1. 로봇 전원 인가 이후 모든 단계에서 운용자 1인은 **물리 비상정지(E-Stop) 버튼을 손에 쥔 상태**를 유지합니다.
> 2. 티칭펜던트의 활성 TCP(**`GripperDA_v2`**)와 페이로드(**`~1.4 kg`**) 설정은 코드에서 임의로 덮어쓰지 않으며, 첫 이동 전 반드시 **무동작(0 mm) 프리플라이트 점검**을 통과해야 합니다.
> 3. 동일 스위치/공유기에 M0609(`192.168.1.100`)와 RG2(`192.168.1.1`)가 연결된 망에서는 멀티캐스트 폭주(`DRCF 3014`, `Modbus 502` 타임아웃) 방지를 위해 반드시 **`local`(단일 PC) 또는 `unicast`(멀티 PC, `AllowMulticast=false`)** 격리를 적용합니다.

---

## 0. 현장 사전 점검 및 네트워크(DDS) 고정

### 0.1 하드웨어 및 티칭펜던트 확인
- [ ] 작업대 위 불필요한 공구·케이블 간섭 제거 및 그리퍼 손가락 사이 빈손 상태 확인
- [ ] 두산 티칭펜던트: **Auto(자동) 모드**, 서보 ON 대기 상태, 활성 TCP = **`GripperDA_v2`**, 페이로드 ≈ **`1.4 kg`**
- [ ] 손목 RealSense D435i USB 3.x 연결 확인 (USB 2.0 포트 연결 시 해상도·FPS 제한 발생)
- [ ] 시선 추적 사용 시: 사용자 정면 웹캠(Logitech C270 등) 삼각대/모니터 고정 (캘리브레이션 이후 위치 이동 금지)

### 0.2 DDS 통신 모드 선택 (전 터미널 동일 적용 필수)

| 구성 형태 | 적용 명령 (모든 터미널 공통) | 설명 |
| :--- | :--- | :--- |
| **단일 PC 운용** (권장 기본) | `source scripts/ros_env.sh local 4` | `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`로 외부 LAN으로의 DDS 패킷 송출을 원천 차단 |
| **멀티 PC 운용** (제어 PC + GPU 추론 PC) | `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`<br>`source scripts/ros_env.sh unicast 4` | `~/.config/cyclonedds/cyclonedds_unicast.xml` 기반 유니캐스트 전용 통신 (`AllowMulticast=false`) |

#### 멀티 PC(`unicast`) 구성 시 최초 1회 설정 (제어 PC · GPU 추론 PC 양쪽 모두 수행)
1. CycloneDDS RMW 패키지 및 커널 UDP 수신 버퍼(64 MB) 확인:
   ```bash
   sudo apt install -y ros-jazzy-rmw-cyclonedds-cpp
   sudo sysctl -w net.core.rmem_max=67108864 net.core.wmem_max=67108864
   ```
2. 유니캐스트 설정 파일 복사 및 `<Peers>`에 **참여 PC의 IP만** 기입 (**주의: 로봇 `192.168.1.100`, 그리퍼 `192.168.1.1`은 절대 넣지 않음**):
   ```bash
   mkdir -p ~/.config/cyclonedds
   cp config/cyclonedds/cyclonedds_unicast.xml ~/.config/cyclonedds/cyclonedds_unicast.xml
   ```
   ```xml
   <!-- ~/.config/cyclonedds/cyclonedds_unicast.xml 내 <Peers> 예시 -->
   <Peers>
     <Peer address="127.0.0.1"/>
     <Peer address="192.168.1.201"/> <!-- 제어 PC IP -->
     <Peer address="192.168.1.202"/> <!-- GPU 추론 PC IP -->
   </Peers>
   ```
3. 기존 다른 설정으로 떠 있던 ROS 2 데몬 초기화:
   ```bash
   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
   source scripts/ros_env.sh unicast 4
   ros2 daemon stop && ros2 daemon start
   ```

---

## 1. 단계별 노드 기동 런북 (터미널 순서 고정)

> 아래 예시에서 멀티 PC 환경은 `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp && source scripts/ros_env.sh unicast 4`, 단일 PC 환경은 `source scripts/ros_env.sh local 4`로 통일합니다.

### Step 1 — [T1: 제어 PC] 로봇 · 그리퍼 · 손목 D435i 브링업
```bash
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4

ros2 launch m0609_rg2_bringup bringup.launch.py \
  mode:=real host:=192.168.1.100 rt_host:=<제어PC_로봇망_IP> camera:=true rviz:=false
```
- 확인: `/dsr01/dsr_controller2/*`, `/onrobot/status`(~50 Hz), `/camera/color/image_raw/compressed`, `/camera/aligned_depth_to_color/image_raw/compressedDepth` 토픽 생성 확인.

### Step 2 — [T2: 제어 PC] 4-DoF 파지 추정기 + 태스크 실행기 기동
*(기동 자체만으로는 로봇이 움직이지 않음: `auto_move_lookout:=false`, `zones_real.yaml` 자동 로드)*
```bash
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4

ros2 launch cobot2_control cobot2_real_app.launch.py \
  perception_mode:=remote_seg \
  use_compressed:=true \
  record_bag:=true \
  bag_profile:=debug
```
- 기본 활성화 계약: `grasp_algorithm=local_antipodal`(4-DoF 내접원 중심축 + 회랑 여유폭), `self_filter_mode=urdf_mesh`(RG2 7-링크 STL), `enable_closed_loop_refine=false`(근거리 D435i 사각지대 오차 방지), `floor_z_m=0.0036`(D435i 비접촉 평면 초기값), `zones_real.yaml`(`floor_z_mm=29.5`, `min_z_mm=31.0`).

### Step 3 — [T3: 제어 PC] 0 mm 무동작 프리플라이트 점검 (필수 통과 게이트)
```bash
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4

ros2 run cobot2_control real_hw_assistant \
  --check-only --compressed --tcp-z-mm 208.0 --expected-tcp GripperDA_v2
```
- **통과 기준**: 브링업 서비스·RT 스트림·RG2 7링크 TF·`GripperDA_v2` TCP 오프셋·카메라 압축 스트림 전부 `OK` 출력.
- *(선택)* 작업대나 로봇 거치 높이가 이전 실측(`zones_real.yaml`)과 달라진 경우에만 `--check-only`를 빼고 대화형 도우미(`ros2 run cobot2_control real_hw_assistant --compressed`)로 비접촉 깊이 `floor_z_m` 및 종이 마찰 접촉 `floor_z_mm`을 재측정합니다.

### Step 4 — [T4: GPU 추론 PC] SAM 2 세그멘테이션 액션 서버 기동
```bash
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4
# SAM 2 / PyTorch가 별도 가상환경에 설치된 경우 PYTHONPATH 추가:
# export PYTHONPATH="$HOME/<venv>/lib/python3.12/site-packages:$PYTHONPATH"

ros2 run cobot2_perception segment_action_server_node --ros-args \
  -p backend:=sam2 \
  -p model_path:=/path/to/sam2.1_b.pt \
  -p device:=cuda:0 \
  -p subscribe_latest_topics:=false
```

### Step 5 — 운용 인터페이스 선택 (모드 A: HMI 단독 콘솔 / 모드 B: 시선·음성 통합 앱)

#### [모드 A — T5: 제어 PC] HMI 콘솔 기반 정밀 제어·단독 시연 (가장 안정적인 기본 시연)
```bash
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4

ros2 run cobot2_hmi cobot2_hmi --compressed
```
1. HMI 우측 상단 **`[관찰자세 (LOOKOUT)]`** 클릭 → 로봇이 `[0, -5, 80, 0, 105, 0]` 관찰 자세로 이동.
2. 카메라 패널에서 대상 물체 **좌클릭** → 원격 SAM 2 분할 마스크(`/seg/overlay`) 및 4-DoF 파지 중심·폭·회랑 오버레이(`/cobot2/grasp_overlay`) 확인.
3. 배치 목적지가 필요한 태스크(`PLACE_AT`)는 빈 작업대 위치를 **우클릭**(`우클릭 3D 지점` 자동 전환)하거나 구역(`place_default`) 선택 후 실행.

#### [모드 B — T5 & T6: 제어 PC] 시선 추적 + 음성 대화 통합 E2E 시연
1. `~/.config/cobot2/gaze_app.env` 경로 점검 (`config/gaze_app.env.example` 기준 `GAZE_DATA`, `GAZE_PYTHON`, `WAKE_WORD_MODEL`, `LIVE_TEXT_MODEL`, `SPEECH_DIR`, `OPENAI_KEY_FILE` 확인).
2. **[T5] 시선·음성 통합 앱 기동**:
   ```bash
   cd ~/workspace/cobot2
   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
   scripts/start_gaze_app.sh "" "" unicast 4
   ```
   *(자리나 사용자가 바뀐 경우 앱 `설정 → 캘리브레이션`에서 테이블·벽·웹캠·렌즈 시선 보정 4점을 먼저 완료)*
3. **[T6] 상위 태스크 오케스트레이터 연결** *(실제 파지·배치 명령 전달, 음성 노드 중복 방지를 위해 `use_voice_gateway:=false` 필수)*:
   ```bash
   cd ~/workspace/cobot2
   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
   source scripts/ros_env.sh unicast 4

   ros2 launch cobot2_orchestrator orchestrator_stage_a.launch.py \
     use_voice_gateway:=false use_legacy_adapters:=false
   ```
4. **시선·음성 운용 시 필수 주의사항**:
   - 대상 물체와 내려놓을 빈 공간은 **관찰 자세의 손목 카메라 화각 안**에 있어야 정확한 폭 측정과 배치 검증(주변 8 cm 간섭 체크)이 동작합니다.
   - 음성 정지 명령으로 **`"멈춰줘"`를 발화하지 않습니다** (기존 파서 규칙상 전달 명령과 혼동될 수 있으므로 정지 시에는 `"멈춰"`·앱의 `[로봇 정지]` 버튼·물리 E-Stop을 사용).

---

## 2. 시연 시나리오 대본 (촬영 컷 구성: Scene 1 ~ 4)

발표 영상에서 **① 멀티모달 E2E 통합 완성도**, **② 4-DoF `local_antipodal` 파지 정밀도**, **③ 힘 제어·Fail-Hold 안전 설계**가 모두 드러나도록 아래 4개 컷 순서로 촬영하는 구성을 권장합니다.

| 컷 | 시연 주제 | 초기 배치 | 실행 흐름 (액션) | 영상 핵심 강조 포인트 |
| :--- | :--- | :--- | :--- | :--- |
| **Scene 1** | **시선·음성 기반 대표 E2E**<br>(`PICK_HOLD → PLACE_HELD` 및 `HANDOVER`) | 골든존 중앙(`X≈420, Y≈-40 mm`)에 머그컵/약통 1개, 우측(`Y≈+150 mm`) 빈 공간 확보 | 1) 물체 응시 후 *"로키"* → *"맞아"* → *"집어줘"* → *"응"* (`PICK_HOLD` 후 `LOOKOUT` 복귀)<br>2) 빈 공간 응시 후 *"여기에 내려줘"* → *"맞아"* (`PLACE_HELD` 소프트 터치 배치)<br>3) 이어서 *"이거 가져다줘"*(`HANDOVER`) 실행 후 사용자가 물체를 살짝 당겨(`≥ 5.5 N`) 수령 | 카메라 재탐색 없는 일관된 시선-SAM 2-파지 연결, 배치 시 바닥 충격 없는 소프트 터치(`8.0 N`), 당김 감지 즉시 그리퍼 해제 |
| **Scene 2** | **다중 인접 물체 정밀 파지 & 정리**<br>(`TIDY` 순차 수납) | 골든존에 물체 2~3개(약통, 과일 모형, 소형 상자)를 `35~50 mm` 간격으로 근접 배치 | 각 물체를 순차 지정해 `TIDY` 실행 → `tidy_tray` 슬롯 `#0 → #1 → #2` 자동 할당 및 배치 | 3D 깊이 단차(`14 mm`) 객체 분리, `distanceTransform` 내접원 축 기반 정밀 파지점, 인접 장애물 회랑 폭에 맞춘 최소 개방 폭 제어 |
| **Scene 3** | **비파지 조작 스킬**<br>(`PUSH_SLIDE` 또는 `PRESS`) | 작업대 중앙에 넓거나 얇은 상자(`PUSH_SLIDE`) 또는 소프트 버튼(`PRESS`) 배치 | `PUSH_SLIDE`(목적지 방향으로 손가락 닫고 수직 정렬 후 `W/2 + 9 mm` 오프셋 밀기) 또는 `PRESS`(빈손 닫기 후 힘 제한 하강 누르기) 실행 | 단순 Pick & Place 외 파지 불가 형상/스위치까지 단일 `ArmStep`+`GripStep` 프리미티브로 처리 |
| **Scene 4** | **안전 아키텍처 실증**<br>(`Fail-Hold` & 안전 복구) | 가볍고 깨지지 않는 대상물(종이컵/스펀지/플라스틱 통) 1개 파지 후 이송 중 연출 | `PLACE_AT` 또는 `HANDOVER` 이송(`TRANSPORT`) 도중 정지 명령(또는 손목 가벼운 외력 저항 `> 20 N`) 인가 → 정지 확인 후 `/cobot2/recover_place_down` 호출 | 비상 정지/외력 초과 시 **물체를 공중에서 떨어뜨리지 않고 파지 유지(`Fail-Hold`)** 후 `safe_drop` 구역으로 안전 하강 해제 |

---

## 3. 작업대 배치 규격 및 촬영 환경 세팅

### 3.1 작업대 골든존 및 `zones_real.yaml` 구역 배치 규격 (`base_link` 기준)

```text
                    [사용자 좌석 & 정면 웹캠 (X ≈ +850~1000 mm, Y ≈ 0 mm)]
                                         ▲
                                         │ 사용자 전달 (user_handover: X=480, Y=0, Z=340)
   ┌─────────────────────────────────────┼─────────────────────────────────────┐
   │  +Y 우측 구역 (로봇 기준 왼쪽)      │      -Y 좌측 구역 (로봇 기준 오른쪽)│
   │                                     │                                     │
   │  • place_default (420, +200, Z=95)  │  • tidy_tray 4슬롯 (Z=85):          │
   │  • safe_drop     (380, +180, Z=38)  │    #0(360,-220)  #1(460,-220)       │
   │                                     │    #2(360,-120)  #3(460,-120)       │
   │          ┌──────────────────────────┴──────────────────────────┐          │
   │          │     ★ 시연 물체 배치 골든존 (Golden Zone) ★        │          │
   │          │       X = 340 ~ 520 mm,  Y = -100 ~ +140 mm         │          │
   │          │  (LOOKOUT 손목 카메라 화각 중앙 & D435i 거리 ≥32cm) │          │
   │          └──────────────────────────┬──────────────────────────┘          │
   │                                     │                                     │
   └─────────────────────────────────────┼─────────────────────────────────────┘
                                    [M0609 베이스 (0, 0)]
```

- **D435i 최소 유효 깊이 확보**: 관찰 자세(`LOOKOUT`, TCP `Z ≈ 297 mm`, 카메라 렌즈 `Z ≈ 360~390 mm`)에서 물체 상면이 카메라 렌즈로부터 **최소 `300 mm` 이상** 떨어지도록 물체 높이는 **`30 ~ 120 mm`** 범위를 사용합니다 (`> 140 mm` 고층 물체는 근거리 스테레오 사각지대 진입 가능).
- **시연 권장 물체**: 무광 불투명 재질, 파지 폭 **`25 ~ 80 mm`**, 질량 **`50 ~ 500 g`** (세라믹/플라스틱 머그컵, 약통, 과일 모형, 소형 종이 상자).
- **시연 배제 물체**: 투명 생수병/유리컵(적외선 깊이 투과), 유광 검은색 금속(깊이 결측), 폭 `> 85 mm` 대형 물체, 높이 `< 15 mm` 초박형 카드.
- **조명 및 배경**: 직사광선(창가 적외선 간섭)을 피한 실내 확산 조명 유지; 음성 인식 사용 시 주변 소음 최소화 및 마이크 거리 `30~50 cm` 유지.

### 3.2 영상 촬영 및 로그 동시 기록 세팅
1. **외장 메인 카메라 (삼각대 고정, 1080p 30/60fps)**:
   - 로봇 베이스 기준 **대각선 전방 45° (`+X, +Y` 또는 `+X, -Y` 외곽)** 높이에 배치하여 **로봇 팔 전신 궤적 + 작업대 물체 + 사용자의 시선/손 전달 장면**이 한 프레임에 들어오도록 구도 고정.
2. **PC 화면 녹화 (OBS Studio 또는 Ubuntu 기본 화면 녹화)**:
   - 화면 좌측: `cobot2_hmi`(또는 `gaze_app`의 웹캠 시선 화살표 + 로봇 카메라 뷰).
   - 화면 우측: `/cobot2/grasp_overlay`(파지 중심·내접원 축·회랑 폭 시각화) + 상태 이벤트 로그 패널.
   - 편집 싱크 팁: 각 Take 시작 직후 그리퍼를 1회 열었다 닫거나 `LOOKOUT` 이동 시작 시점을 외장 카메라와 화면 녹화의 타임라인 기준점(Clapper)으로 사용.
3. **ROS 2 에피소드 백업**:
   - `cobot2_real_app.launch.py record_bag:=true bag_profile:=debug` 유지 시 매 태스크의 `episode_context`, `primitive_cmd`, `task_event`가 워크스페이스 `bag/` 하위에 자동 기록되어 사후 정량 분석 자료로 활용 가능.

---

## 4. 현장 비상 복구 및 트러블슈팅 치트시트

### 4.1 즉시 복구 서비스 명령 (제어 PC 아무 터미널)
```bash
# 1) 소프트웨어 즉시 정지 (물체 파지 중이면 Fail-Hold 유지)
ros2 service call /cobot2/emergency_stop std_srvs/srv/Trigger "{}"

# 2) Fail-Hold 정지 후 물체를 들고 있을 때 safe_drop(380, 180)에 안전 하강 후 그리퍼 개방
ros2 service call /cobot2/recover_place_down std_srvs/srv/Trigger "{}"

# 3) 손으로 물체를 잡은 상태에서 그리퍼만 즉시 개방
ros2 service call /cobot2/recover_release std_srvs/srv/Trigger "{}"

# 4) 손목 F/T 센서 외력 드리프트 발생 시 영점 재보정 (정지·무접촉 상태에서 실행)
ros2 service call /cobot2/tare_ft std_srvs/srv/Trigger "{}"

# 5) TIDY 시연 반복 촬영 전 슬롯(#0~#3) 점유 초기화
ros2 service call /cobot2/reset_tidy_slots std_srvs/srv/Trigger "{}"
```

### 4.2 주요 현장 이상 증상별 즉시 조치

| 증상 | 원인 | 즉시 조치 |
| :--- | :--- | :--- |
| HMI 카메라 화면이 멈추거나 `0 Hz` | 터미널 간 `RMW_IMPLEMENTATION` / `ROS_DOMAIN_ID` 불일치 또는 무압축 구독 | 모든 터미널 `echo $RMW_IMPLEMENTATION`이 `rmw_cyclonedds_cpp`인지 확인하고 `cobot2_hmi --compressed` 및 `use_compressed:=true` 적용 |
| `DRCF 3014` 또는 RG2 `Modbus 502` 응답 지연 | 공유 스위치 망에서 멀티캐스트 DDS 트래픽 유입 | 즉시 `unicast 4`(`AllowMulticast=false`) 또는 단일 PC `local 4`로 전환, `<Peers>`에 로봇/그리퍼 IP가 들어가 있지 않은지 확인 |
| 허공 이동 중 `FORCE_EXCEEDED` 오작동 | 케이블 장력 또는 손목 F/T 초기 바이어스 누적 | 정지 상태에서 `/cobot2/tare_ft` 호출 후 재시도 (필요 시 HMI에서 `safety_max_force_n` `20 → 25 N` 소폭 조정) |
| 파지 위치가 실제 물체보다 위/아래로 어긋남 | 작업대 높이와 `floor_z_m` / `floor_z_mm` 불일치 | `ros2 run cobot2_control real_hw_assistant --compressed`로 비접촉 깊이 평면 및 종이 접촉 바닥 높이 재측정 |
| 원격 세그 응답 타임아웃 (`SegmentAtPixel`) | GPU PC의 `segment_action_server_node` 미기동 또는 첫 추론 CUDA 워밍업 | T4 터미널 로그 확인 후 HMI에서 빈 클릭 1회로 SAM 2 CUDA 워밍업 완료 뒤 본 촬영 진행 |

---

## 부록: 실기 투입 전 오프라인 Gazebo 리허설 명령 (단일 PC 격리)

실기 연결 전 노트북 단독으로 동일 4-DoF 파이프라인과 HMI 동작을 점검할 때 사용합니다.
```bash
# 터미널 1: Gazebo + 16UC1 압축 카메라 + 4-DoF 파지 추정기 + 태스크 실행기
source scripts/ros_env.sh local 99
ros2 launch cobot2_sim cobot2_gazebo.launch.py scene:=assistive enable_seg_gt:=true perception_mode:=remote_seg

# 터미널 2: 압축 토픽 기반 HMI 콘솔
source scripts/ros_env.sh local 99
ros2 run cobot2_hmi cobot2_hmi --compressed
```
