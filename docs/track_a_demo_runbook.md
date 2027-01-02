# Track A 실기 통합 실행 · 시연 시나리오 · 촬영 환경 런북

Doosan **M0609** + OnRobot **RG2** + 손목 **RealSense D435i** + 웹캠 시선·음성 통합 파이프라인(**4-DoF `local_antipodal` 정식 본선**)의 현장 기동, 작업대·구역 실측, 시연 시나리오 및 영상 촬영 구성을 정리한 운영 런북입니다.

---

## 0-A. GPU 노트북 · 개인 PC · 스마트폰 동시 열람용 웹서버 (런북 `:8080` + 현장 티칭 스튜디오 `:8090`)

동일 네트워크에 연결된 **GPU 노트북·개인 PC·스마트폰 브라우저**에서 ① 실행 런북 체크리스트(`:8080`)와 ② 실시간 카메라·좌표 티칭·그리퍼 조작·동작 전이 북마크·선택 토픽 MCAP 녹화 웹 스튜디오(`:8090`, `common_ros_ws/robot_field_studio`)를 함께 사용할 수 있습니다.

```bash
# 1) 정적 실행 런북 + 체크리스트 공유 웹서버 (:8080)
cd ~/workspace/cobot2
python3 scripts/serve_runbook.py --port 8080

# 2) [선택 권장] 모바일/PC 현장 좌표+사진 티칭 · 그리퍼 · 전이 북마크 · 선택 MCAP 스튜디오 (:8090)
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4
source ~/workspace/common_ros_ws/install/setup.bash
ros2 run robot_field_studio studio_node --profile config/field_studio_cobot2.yaml --port 8090 --output-dir runs/field_studio_live
```
- 런북(`http://<호스트_IP>:8080/`)은 ROS 노드 상태와 무관하게 상시 열리며, 상단 버튼으로 같은 호스트의 `:8090` 현장 스튜디오를 바로 열 수 있습니다.
- 현장 스튜디오(`:8090`)에서 로봇을 수동 이동한 뒤 스마트폰으로 **`[📍 현재 좌표 + 사진 저장]`**을 누르면 `zones_real.yaml` 형식의 `zones:` 블록이 자동 생성되고 카메라 스냅샷이 함께 저장됩니다.

---

## 0-B. 필수 안전 원칙 및 사전 점검

> **필수 안전 원칙**
> 1. 로봇 서보 ON 이후 모든 단계에서 운용자 1인은 **물리 비상정지(E-Stop) 버튼을 손에 쥔 상태**를 유지합니다.
> 2. 티칭펜던트의 활성 TCP(**`GripperDA_v2`**)와 페이로드(**`~1.4 kg`**) 설정은 코드에서 덮어쓰지 않으며, 첫 이동 전 반드시 **무동작(0 mm) 프리플라이트 점검**을 통과해야 합니다.
> 3. **`zones_real.yaml` 미실측 주의**: 저장소의 `src/cobot2_control/config/zones_real.yaml` 내 정적 구역(`user_handover`, `place_default`, `safe_drop`, `tidy_tray`) 좌표는 임시 초기값입니다. 특히 정면(`+X`)은 폼보드 가벽이고 사용자·웹캠·GPU 노트북은 **로봇 우측(`-Y`)**에 위치하므로, 정적 구역 태스크나 `recover_place_down`을 쓰기 전 **Step 3-B에서 현장 실측값으로 먼저 갱신**해야 합니다.

### 0.1 하드웨어 및 작업대 주변 간섭 확인
- [ ] 메인 흰색 폼보드 작업대 위 배선(회색/검은색 케이블)을 가장자리로 테이핑 고정 (파지·배치 영역 침범 제거)
- [ ] **우측(`-Y`) 간섭 확인**: 시선 추적 웹캠 스탠드(`X≈615, Y≈-309, Z≈463 mm`) 및 GPU 노트북 모니터가 로봇 팔 스윕 반경 안으로 밀려 들어오지 않았는지 확인
- [ ] **정면(`+X`) 간섭 확인**: 흰색 폼보드 가벽(`X≈895~927 mm`, 엘리베이터 버튼 인쇄물·투명 걸쇠 부착)은 접촉 시 밀리거나 파손되므로 전방 여유 확보
- [ ] **좌측(`+Y`) 간섭 확인**: 반투명 수납함 및 상단 3단 투명 플라스틱 서랍장(`Y≥330 mm`) 모서리 간섭 확인
- [ ] 두산 티칭펜던트: **Auto(자동) 모드**, 대기 상태, 활성 TCP = **`GripperDA_v2`**, 페이로드 ≈ **`1.4 kg`**
- [ ] 손목 RealSense D435i USB 3.x 포트 연결 확인

### 0.2 DDS 통신 모드 선택 (전 터미널 동일 적용 필수)

| 구성 형태 | 적용 명령 (모든 터미널 공통) | 설명 |
| :--- | :--- | :--- |
| **단일 PC 운용** (GPU 노트북 단독 구동 시 권장) | `source scripts/ros_env.sh local 4` | `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`로 로봇 스위치 쪽 DDS 패킷 유입 원천 차단 |
| **멀티 PC 운용** (GPU 노트북 + 개인 PC 연동 시) | `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`<br>`source scripts/ros_env.sh unicast 4` | `~/.config/cyclonedds/cyclonedds_unicast.xml` 기반 유니캐스트 전용 통신 (`AllowMulticast=false`) |

#### 멀티 PC(`unicast 4`) 사용 시 최초 1회 설정 (양쪽 PC 모두 수행)
```bash
sudo apt install -y ros-jazzy-rmw-cyclonedds-cpp
sudo sysctl -w net.core.rmem_max=67108864 net.core.wmem_max=67108864
mkdir -p ~/.config/cyclonedds
cp -n config/cyclonedds/cyclonedds_unicast.xml ~/.config/cyclonedds/cyclonedds_unicast.xml
```
- `~/.config/cyclonedds/cyclonedds_unicast.xml`의 `<Peers>`에는 **GPU 노트북과 개인 PC의 IP만** 기입합니다 (**M0609 `192.168.1.100`, RG2 `192.168.1.1` 절대 추가 금지**).
- 설정 변경 직후 양쪽 PC에서 `ros2 daemon stop && ros2 daemon start`를 1회 실행합니다.

---

## 1. 단계별 노드 기동 및 현장 구역 실측 런북

> 단일 PC(GPU 노트북 단독) 운용 시에는 각 블록의 `export RMW_IMPLEMENTATION=...` + `source scripts/ros_env.sh unicast 4` 두 줄을 **`source scripts/ros_env.sh local 4`** 한 줄로 대체합니다.

### Step 1 — [T1: 로봇 연결 PC] 로봇 · 그리퍼 · 손목 D435i 브링업
```bash
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4

ros2 launch m0609_rg2_bringup bringup.launch.py \
  mode:=real host:=192.168.1.100 rt_host:=<로봇망_PC_IP> camera:=true rviz:=false
```

### Step 2 — [T2: 로봇 연결 PC] 4-DoF 파지 추정기 + 태스크 실행기 기동
*(기동 시 로봇 정지 유지: `auto_move_lookout:=false`)*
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

### Step 3-A — [T3: 로봇 연결 PC] 0 mm 무동작 프리플라이트 점검 (필수 게이트)
```bash
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4

ros2 run cobot2_control real_hw_assistant \
  --check-only --compressed --tcp-z-mm 208.0 --expected-tcp GripperDA_v2
```

### Step 3-B — 현장 작업대 높이(`floor_z`) 및 `zones_real.yaml` 구역 실측 (최초 1회 필수)
현재 `src/cobot2_control/config/zones_real.yaml`의 정적 구역은 실제 작업대(정면 가벽 / 우측 웹캠·노트북·사용자 / 좌측 투명 서랍장) 기준으로 측정되어 있지 않으므로 아래 순서로 먼저 맞춥니다:

1. **작업대 바닥 높이(`floor_z_m` / `floor_z_mm`) 실측**:
   - 흰색 메인 폼보드 작업대 중앙을 비운 뒤 아래 대화형 도우미를 실행해 비접촉 깊이 평면 `floor_z_m`과 종이 접촉 `floor_z_mm`을 확인합니다:
     ```bash
     ros2 run cobot2_control real_hw_assistant --compressed
     ```
2. **정적 구역(`zones_real.yaml`) 안전 좌표 티칭**:
   - HMI(`ros2 run cobot2_hmi cobot2_hmi --compressed`)를 켜고 수동 조그(저속)로 각 위치의 안전함을 눈으로 확인한 뒤 상단 텔레메트리의 `TCP [X, Y, Z, Rx, Ry, Rz]` 값을 읽어 `src/cobot2_control/config/zones_real.yaml`에 반영합니다:
     - **`safe_drop` (최우선 필수 — 비상 복구 `/cobot2/recover_place_down` 목적지)**: 흰색 메인 작업대 안쪽 중 전선·좌측 수납함(`+Y`)·우측 노트북(`-Y`)과 모두 떨어진 빈 평면 (`Z = floor_z_mm + 10 mm` 부근, `[X, Y, Z, 0.0, 180.0, 0.0]`).
     - **`place_default` (기본 내려놓기 구역)**: 메인 작업대 내 빈 평면 (`Z = floor_z_mm + 65 mm` 부근).
     - **`user_handover` (사용자 전달 구역)**: 정면(`+X` 가벽)이 아니라 **로봇 우측(`-Y`) 사용자 방향**으로 잡되, **웹캠 스탠드(`X≈615, Y≈-309, Z≈463`) 및 GPU 노트북 화면과 최소 `150 mm` 이상 이격**된 우측 전방 허공 지점으로 지정합니다.
     - **`tidy_tray`**: `TIDY` 시연을 수행할 경우 메인 작업대 위에 놓은 트레이 4칸 중심으로 갱신합니다.
   - `zones_real.yaml` 저장 후 T2(`cobot2_real_app.launch.py`)를 재시작하면 즉시 반영됩니다 (`--symlink-install` 적용 상태).

### Step 4 — [T4: GPU 노트북] SAM 2 세그멘테이션 액션 서버 기동
```bash
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4

ros2 run cobot2_perception segment_action_server_node --ros-args \
  -p backend:=sam2 \
  -p model_path:=/path/to/sam2.1_b.pt \
  -p device:=cuda:0 \
  -p subscribe_latest_topics:=false
```

### Step 5 — 운용 인터페이스 기동 (모드 A: HMI 콘솔 / 모드 B: 시선·음성 통합)

#### [모드 A — T5] HMI 단독 콘솔 시연 (정적 구역 미사용 시에도 우클릭 3D 지점으로 즉시 `PLACE_AT` 가능)
```bash
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4

ros2 run cobot2_hmi cobot2_hmi --compressed
```
- `[관찰자세 (LOOKOUT)]` 이동 → 카메라 뷰에서 물체 **좌클릭**(SAM 2 + 4-DoF 파지 추정) → 흰색 작업대 빈 곳 **우클릭**(`우클릭 3D 지점` 자동 선택) → `PLACE_AT` 실행.

#### [모드 B — T5 & T6] 시선 추적 + 음성 대화 통합 E2E 시연
```bash
# [T5: GPU 노트북] 시선·음성 통합 앱 (~/.config/cobot2/gaze_app.env 설정 필요)
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
scripts/start_gaze_app.sh "" "" unicast 4

# [T6] 상위 태스크 오케스트레이터 연결 (음성 노드 중복 방지를 위해 use_voice_gateway:=false 필수)
cd ~/workspace/cobot2
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source scripts/ros_env.sh unicast 4
ros2 launch cobot2_orchestrator orchestrator_stage_a.launch.py \
  use_voice_gateway:=false use_legacy_adapters:=false
```
- **시선·음성 주의사항**:
  - 물체와 내려놓을 빈 자리는 관찰 자세 손목 카메라 화면 안(흰색 메인 작업대 위)에 있어야 폭 측정 및 8 cm 주변 간섭 검사가 정상 작동합니다.
  - 정지 시 **`"멈춰줘"`라고 발화하지 않습니다** (`"멈춰"`, 앱의 `[로봇 정지]` 버튼, 또는 물리 E-Stop 사용).

---

## 2. 실제 시연 환경 평면도 및 공간 제약 규격

*(로봇 뒤에서 정면 폼보드 가벽 `+X`를 바라보는 시점 기준 — `cobot2_gaze/config/site/workspace.json` 실측치 및 실제 작업대 배치 반영)*

```text
           ┌───────────────────────────────────────────────────────────┐
           │     정면(+X ≈ 895~927 mm) 수직 흰색 폼보드 가벽            │
           │  [좌: 엘리베이터 1·2·3 버튼 인쇄] [중앙: 걸쇠] [우: ▲·▼ 인쇄]│
           │   ※ 접촉 시 파손/밀림 위험 → 전방 최소 80~150 mm 이격     │
           └─────────────────────────────┬─────────────────────────────┘
                                         │ (+X 전방)
  ┌──────────────────────┐ ┌─────────────┴───────────────────────────┐ ┌─────────────────────────┐
  │ 좌측면 (+Y ≥ 330 mm) │ │   중앙 흰색 폼보드 메인 작업대           │ │ 우측면 (-Y ≤ -300 mm)    │
  │                      │ │   (X ≈ 0~890 mm, Y ≈ -300~+320 mm)      │ │                         │
  │ • 반투명 리빙박스    │ │                                         │ │ • C270 시선 추적 웹캠    │
  │ • 상단 3단 투명      │ │  ┌───────────────────────────────────┐  │ │   (X≈615, Y≈-309, Z≈463)│
  │   플라스틱 서랍장    │ │  │ ★ 주 시연 골든존 (불투명 평면) ★  │  │ │ • GPU 노트북 (MSI)      │
  │ • 그 위 물체 배치    │ │  │   X = 300~560 mm, Y = -180~+200 mm│  │ │ • 사용자 위치           │
  │   (사과·파인애플·    │ │  │  (해머·드라이버·마카·과일 모형 등)│  │ │                         │
  │    바나나·렌치 등)   │ │  └───────────────────────────────────┘  │ │ ※ 웹캠·노트북 모니터    │
  │                      │ │                                         │ │   충돌 주의 (Y < -280)  │
  │ ※ 투명 아크릴 IR투과 │ │  ※ 상단 배선은 가벽 가장자리로 고정     │ │ ※ HANDOVER는 우측 전방  │
  │   & 상공 Z≥350 확보  │ │                                         │ │   안전 허공 현장 티칭   │
  └──────────────────────┘ └────────────────────┬────────────────────┘ └─────────────────────────┘
                                         (+Y ◄──┼──► -Y)
                                        [M0609 베이스 (0, 0)]
```

### 공간별 운용·시연 주의점
1. **중앙 흰색 폼보드 작업대 (주 시연 영역)**:
   - 불투명 무광 흰색 바닥이라 D435i 깊이 품질과 SAM 2 분할 경계가 가장 깨끗합니다.
   - 현장에 비치된 **해머, 드라이버, 보드마카, 수박 조각·오렌지·바나나·사과·파인애플 모형, 테이프 디스펜서** 모두 4-DoF `local_antipodal` 파지 시연에 적합합니다. *(단, 가벽 아래를 지나는 회색/검은색 케이블이 물체 마스크와 겹치지 않게 뒤쪽으로 정리)*
2. **좌측(`+Y`) 반투명 수납함 & 3단 투명 플라스틱 서랍장**:
   - 투명 아크릴 서랍장은 D435i 적외선 패턴이 투과·반사되어 깊이 결측이나 바닥 높이 왜곡이 생길 수 있습니다.
   - 안정적인 Track A 본 시연에서는 물체를 흰색 메인 작업대 위에 두고 진행하거나, 수납함 상단 시연 시 불투명 시트/받침 위 영역을 사용하고 상공 이동 고도(`Z ≥ 350 mm`)를 확보합니다.
3. **정면(`+X`) 폼보드 가벽 (걸쇠 & 인쇄된 엘리베이터 버튼)**:
   - 시선 추적의 벽면 타깃 확인 시연에는 그대로 활용 가능하나, 가벽이 고정 벽체가 아닌 폼보드이므로 물리 접촉(`PRESS`)을 실행할 때는 가벽 뒤쪽 지지 여부를 먼저 확인하거나 접촉 직전 정지 설정을 권장합니다.
4. **우측(`-Y`) 웹캠 · GPU 노트북 · 사용자 영역**:
   - 사용자가 로봇 정면이 아니라 **우측(`-Y`)**에 앉아 웹캠을 바라보므로, `HANDOVER`(건네주기) 시에는 Step 3-B에서 우측 전방 허공(웹캠 스탠드 및 노트북 상판과 간섭 없는 위치)으로 `user_handover` 구역을 맞춘 뒤 실행합니다.

---

## 3. 시연 시나리오 대본 및 촬영 세팅

### 3.1 현장 소품 기반 추천 촬영 4컷

| 컷 | 시연 주제 | 초기 배치 (현장 소품 기준) | 실행 흐름 | 영상 핵심 포인트 |
| :--- | :--- | :--- | :--- | :--- |
| **Scene 1** | **시선·음성 대상 확정 & 지정 위치 배치** (`PICK_HOLD → PLACE_HELD`) | 흰색 작업대 중앙에 과일 모형(오렌지/수박 조각) 또는 해머 1개, 옆 빈 공간 확보 | 물체 응시 후 *"로키" → "맞아" → "집어줘" → "응"* → 빈 작업대 응시 후 *"여기에 내려줘" → "맞아"* | 우측 사용자 시선 추적(웹캠 뷰) + 손목 카메라 SAM 2 분할 + 바닥 충격 없는 8 N 소프트 터치 배치 |
| **Scene 2** | **다중 인접 공구·과일 정밀 파지** (`local_antipodal`) | 해머·드라이버·보드마카·수박 조각을 `35~50 mm` 간격으로 근접 배치 | 비대칭/긴 형상(해머 손잡이, 바나나, 수박 조각)을 차례로 선택해 빈 구역으로 `PLACE_AT` (또는 티칭 완료 시 `TIDY`) | `distanceTransform` 내접원 중심축으로 비정형 물체 중심 파지 + 인접 물체 회랑 여유폭 자동 클램핑 |
| **Scene 3** | **사용자 전달 (`HANDOVER`) 또는 밀기 (`PUSH_SLIDE`)** | 작업대 위 대상물 1개 (`user_handover` 우측 안전 좌표 티칭 완료 상태) | `HANDOVER` 이동 후 우측(`-Y`) 사용자가 물체를 가볍게 당겨(`≥ 5.5 N`) 수령 해제 (또는 `PUSH_SLIDE` 측면 밀기) | 힘 센서 변화량 감지에 의한 자연스러운 사람-로봇 물체 전달 |
| **Scene 4** | **비상 정지 · 외력 제한 `Fail-Hold` & 안전 복구** | 가벼운 과일 모형 파지 후 이송(`TRANSPORT`) 중 연출 (`safe_drop` 실측 완료 상태) | 이송 중 정지 명령(또는 외력 `> 20 N`) 인가 → 공중 파지 유지(`Fail-Hold`) 확인 → `/cobot2/recover_place_down` 호출 | 정지 시 물체 낙하 원천 방지 및 `safe_drop` 소프트 터치 복구 |

### 3.2 촬영 카메라 앵글 & 화면 녹화 구성
- **외장 촬영 카메라**: **로봇 우측 후방 또는 좌측 전방 대각선**에서 **로봇 팔 전신 + 중앙 흰색 작업대 + 우측(`-Y`) 사용자/웹캠 및 정면 가벽**이 한 프레임에 들어오도록 고정 (우측 GPU 노트북 모니터 뒷면이 작업대를 가리지 않는 높이 확보).
- **화면 녹화**: GPU 노트북(시선·웹캠 화살표 + 음성 대화 창) 및 HMI(`/cobot2/grasp_overlay` 파지축 오버레이 + 실행 상태 로그) 동시 녹화. Take 시작 시 그리퍼 개폐 1회로 외장 영상과 편집 싱크를 맞춥니다.

---

## 4. 현장 비상 복구 명령 치트시트

```bash
# 즉시 정지 (물체 파지 중이면 Fail-Hold 유지)
ros2 service call /cobot2/emergency_stop std_srvs/srv/Trigger "{}"

# Fail-Hold 정지 후 safe_drop 구역(Step 3-B 실측 필수)에 안전 하강 배치 및 개방
ros2 service call /cobot2/recover_place_down std_srvs/srv/Trigger "{}"

# 손으로 물체를 잡은 상태에서 그리퍼만 즉시 개방
ros2 service call /cobot2/recover_release std_srvs/srv/Trigger "{}"

# 무접촉 정지 상태에서 손목 F/T 센서 영점 재보정
ros2 service call /cobot2/tare_ft std_srvs/srv/Trigger "{}"

# TIDY 슬롯 점유 초기화
ros2 service call /cobot2/reset_tidy_slots std_srvs/srv/Trigger "{}"
```
