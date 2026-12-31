# 시선·음성 사용 설명서

물건을 바라보고 "로키, 이거 옮겨줘"라고 말하면, 어떤 물건인지 확인한 뒤 로봇 작업으로 넘기는 기능의 사용법입니다.
노드와 토픽의 자세한 내용은 [`src/cobot2_gaze/README.md`](../src/cobot2_gaze/README.md)와 [`interface_contract.md`](interface_contract.md)에 있습니다.

> **안전**
> - 로봇이 움직이는 단계에서는 **비상정지를 손에 듭니다.** 화면의 정지 버튼과 "멈춰"는 비상정지를 대신하지 않습니다.
> - 카메라에 보인 적 없는 물건과 사람은 피하지 못합니다.
> - 6번(집기까지 연결)은 아래 [알려진 문제](#알려진-문제)를 읽은 뒤 팀원과 함께 켭니다.

## 전체 흐름

```text
웹캠 ─→ gaze_node ──(확정한 물건: /cobot2/gaze_selection)──┐
           ↕ 확인 대화                                      ├─→ task_orchestrator_node ─→ 작업 실행기 ─→ 로봇
마이크 ─→ voice_gateway_node ──(명령: /voice/events)────────┘
```

앱, 시선, 음성, 로봇 제어는 서로 다른 프로그램입니다. 하나가 꺼져도 나머지는 계속 돌기 때문에 하나씩 켜서 확인할 수 있습니다.

## 1. 준비물

| 필요한 것 | 설명 |
| :--- | :--- |
| 로봇, 카메라 | M0609, RG2, 손목 RealSense, 사람을 보는 웹캠(C270) |
| 시선용 파이썬 | `torch`, `mediapipe`, `unigaze`가 있는 가상환경. UniGaze 가중치는 비상업용 라이선스 |
| SAM 2 모델 | `sam2.1_b.pt` 같은 가중치 파일과 `ultralytics` |
| 시선 자료 폴더 | 스캔, 사람별 보정, 얼굴 모델. 구성은 `src/cobot2_gaze/cobot2_gaze/data_store.py` 맨 위 참고 |
| 음성 | 호출어 모델(`.tflite`), Vosk 한국어 모델, 안내 음성 폴더, `OPENAI_API_KEY` |

모델, 얼굴 자료, 스캔, API 키는 **저장소에 없습니다.** 각자 준비하고, 커밋하지 마세요.
로봇이 지나갈 자세와 벽 위치(`config/look.yaml`, `config/scan.yaml`)는 지금 자리에 맞춘 값입니다. 로봇이나 벽의 위치가 다르면 다시 정해야 합니다.

## 2. 빌드

메시지가 늘었으므로 코드를 받은 뒤 다시 빌드합니다.

```bash
cd ~/workspace/cobot2
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
colcon build --base-paths src --packages-select cobot2_msgs cobot2_perception cobot2_gaze cobot2_hmi cobot2_orchestrator
```

로봇 없이 확인하기(가짜 팔):

```bash
source scripts/ros_env.sh local 99
python3 -m pytest tests/test_voice_dialog.py -k team_orchestrator -v
```

## 3. 로봇과 SAM 2 켜기

아래 명령은 각각 새 터미널에서 실행합니다. **모든 터미널의 통신 설정이 같아야 합니다.** 로봇을 `unicast`로 켰으면 모두 `unicast 4`, `local`로 켰으면 모두 `local 4`입니다.
티칭펜던트에서 TCP `GripperDA_v2`, 무게 약 1.4 kg, 자동 모드를 먼저 확인합니다.

```bash
# 로봇, 그리퍼, 카메라
source scripts/ros_env.sh unicast 4
ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=192.168.1.100 camera:=true rviz:=false
```

```bash
# 집는 자세 계산과 작업 실행기 (켜는 것만으로는 움직이지 않음)
source scripts/ros_env.sh unicast 4
ros2 launch cobot2_control cobot2_real_app.launch.py record_bag:=false
```

```bash
# SAM 2: 사진 속 물건 나누기
source scripts/ros_env.sh unicast 4
ros2 run cobot2_perception segment_action_server_node --ros-args -p backend:=sam2 -p model_path:=<sam2.1_b.pt 경로>
```

## 4. 아이트래킹 앱 (시선 + 음성)

처음 한 번만 이 PC의 설정 파일을 만들고, 시선 자료와 음성 모델의 위치를 적습니다.

```bash
mkdir -p ~/.config/cobot2 && cp -n config/gaze_app.env.example ~/.config/cobot2/gaze_app.env
```

그다음부터는 명령 하나로 시선과 음성이 함께 켜지고, 한 창에 나옵니다.

```bash
scripts/start_gaze_app.sh
```

위치나 통신 설정을 바로 줄 수도 있습니다: `scripts/start_gaze_app.sh <시선 자료 폴더> <가상환경>/bin/python unicast 4` (다른 PC와 함께 쓰지 않을 때만 `local`)

- 오른쪽에는 사용자 웹캠(빨간 화살표가 보는 방향)과 로봇팔 카메라가 나옵니다. 웹캠은 '시작'을 누른 뒤에 보입니다. '설정'의 '카메라 화면 끄기'로 접을 수 있습니다.
- 카메라 아래의 **'지금 할 수 있는 말'**은 상태에 따라 바뀝니다(대기, 로봇 이동 중, "이 물체가 맞나요?", 멈춤 등). 카메라 화면을 꺼도 남습니다.
- **웹캠 그림에는 얼굴이 나옵니다.** 저장하지 않지만 ROS 토픽(`/cobot2/gaze_webcam/compressed`)으로 보내므로, `unicast`로 연결된 다른 PC에서도 받아 볼 수 있습니다. 카메라 화면을 끄면 보내지 않습니다.
- 화면 위쪽은 시선, 아래쪽은 음성입니다. 아래 칸에 듣는 상태, 말한 문장, 알아들은 명령이 나오고 '말하기/멈추기', '지난 말', '로봇 정지'를 쓸 수 있습니다.
- 앱을 닫으면 음성도 꺼집니다. 작업 실행기는 남습니다.
- 로봇 브링업, 카메라, SAM 2(3번)는 따로 켭니다.
- 음성 노드가 이미 켜져 있으면 그것을 쓰고, 예전 음성 프로그램이 켜져 있으면 음성을 켜지 않고 알려 줍니다.

작업 실행기가 꺼져 있으면 따로 된 터미널에서 켠 뒤 앱을 엽니다. 통신 설정이 다르거나 시뮬레이션이 섞여 있으면 켜지 않고 이유를 알려 줍니다.

**처음이거나 자리가 바뀌었을 때**

1. '설정'에서 캘리브레이션을 열고, 시선을 쓸 사람과 안경 여부를 고릅니다.
2. 필요한 항목(테이블, 벽, 웹캠 위치, 시선)을 체크하고 **시작**을 누릅니다.
3. 안전 계산이 끝나면 확인 창에 체크하고 **로봇 시작**을 누릅니다. 이때부터 로봇이 움직입니다.
4. 사진의 초록 표시가 웹캠 위에 있는지 확인합니다. 아니면 사진에서 웹캠을 클릭합니다.
5. 시선 보정 화면에서 **로봇 카메라의 렌즈**를 보며 스페이스를 누르고, 소리가 날 때까지 봅니다. 네 곳을 반복합니다.

**물건 고르기 ('시작')**

처음에는 로봇 이동 없이 켜서 확인합니다.

1. 물건을 바라보고 `스페이스`를 누릅니다.
2. 사진의 물건에 번호가 붙으면 숫자나 클릭으로 고릅니다.
3. `Y`로 확정합니다. `N`은 없음입니다.

| 키 | 하는 일 |
| :--- | :--- |
| `스페이스` | 본 곳 확인하기. 로봇 이동을 켰으면 로봇이 그쪽으로 가서 찍음 |
| 움직이는 중 아무 키 | 그 자리에 멈춤 |

멈춘 뒤 로봇은 스스로 돌아오지 않습니다. 주변을 확인하고 '시작 자세로 복귀'를 누르거나 "대기 자세로"라고 말합니다.

## 5. 음성 쓰기

4번의 설정 파일에 `WAKE_WORD_MODEL`이 있으면 앱과 함께 켜집니다. API 키는 `OPENAI_KEY_FILE`에 적은 파일에서 읽습니다. 키가 없으면 "마이크 안 씀"이 나옵니다.

음성만 따로 켤 때:

```bash
source scripts/ros_env.sh unicast 4
ros2 launch cobot2_orchestrator voice_dialog.launch.py window:=true \
  wake_word_model:=<호출어.tflite> live_text_model:=<Vosk 한국어 모델 폴더> speech_dir:=<안내 음성 폴더>
```

`speech_dir`는 소리 파일이 **바로 들어 있는** 폴더입니다(예: `.../speech/F1`).

| 말 | 하는 일 |
| :--- | :--- |
| "헬로 로키" | 꺼진 시선 화면 켜기 (앱이 켜져 있을 때). 묻지 않고 **로봇 움직임을 쓰는 상태**로 켜지므로 비상정지를 먼저 손에 듭니다. 켜는 것만으로는 움직이지 않습니다. '설정'에서 '로봇 안 움직임'으로 바꿀 수 있습니다 |
| "로키" / "로키, 이거 옮겨줘" | 보던 물건을 확인하고 "이 물체가 맞나요?" 하고 묻기 |
| "맞아" | 확정하고, 말해 둔 명령 보내기 |
| "3번", "왼쪽" | 다른 물건으로 바꾸기 |
| "대기 자세로" | 기다리는 자세로 돌아가기 |
| "취소" / "멈춰" | 그만두기 / 카메라를 보내는 로봇 멈추기 |

- 듣는 상태에서 말한 문장은 글자로 바꾸려고 **OpenAI로 전송됩니다.** 주변 사람의 말도 들어갈 수 있으니 미리 알리세요.
- 음성만 따로 켰으면 음성 창을 닫아도 계속 듣습니다. 끝내려면 그 터미널에서 `Ctrl+C`를 누릅니다.
- 주변 소리에 반응하면 설정 파일의 `MIC_NEAR_PEAK`(따로 켤 때는 `mic_near_peak:=`)를 6000처럼 높이고, 내 말을 못 들으면 낮춥니다(기본 4500).

## 6. 집기까지 연결

**켜면 확정한 물건을 실제로 집습니다.** 음성 노드가 둘이 되지 않게 `use_voice_gateway:=false`를 꼭 붙입니다.

```bash
source scripts/ros_env.sh unicast 4
ros2 launch cobot2_orchestrator orchestrator_stage_a.launch.py use_voice_gateway:=false use_legacy_adapters:=false
```

| 말 | 지금 하는 동작 |
| :--- | :--- |
| "이거 옮겨줘" | 기본 위치(`place_default`)에 내려놓기 |
| "이거 가져다줘", "집어줘", "치워줘" | 사람에게 건네주기 |

- 물건 하나만 놓고 시작하고, 내려놓을 자리를 비워 둡니다.
- 물건이 손목 카메라 화면 안에 있어야 폭과 방향을 잽니다.
- 집는 중에 멈추려면 앱 아래 음성 칸의 '로봇 정지'나 비상정지를 누릅니다. **"멈춰줘"라고 말하지 마세요.** 지금은 건네주기로 알아듣습니다.

## 알려진 문제

2026-12-30 기준입니다. 가짜 팔 시험은 통과했고, 실제 로봇에서는 3~5번까지만 해 봤습니다.

| 문제 | 조심할 것 |
| :--- | :--- |
| 클릭한 곳의 **거리를 확인하지 않음.** 실제 시험에서 약 5.5 m 떨어진 배경이 확정됨 | 고치기 전에는 6번을 켜지 않기 |
| 옆 벽은 시선 오차가 큼 (8.4도, 23.9도). 앞 서랍은 0.6도. 모두 한 번씩만 잰 값 | 번호로 다시 고르기 |
| 실제 마이크로는 명령("옮겨줘")까지 보내기를 아직 성공하지 못함. 마이크 소리가 끊기고 주변 말이 섞임 | 조용한 곳에서 마이크 가까이 말하기 |
| 물건이 손목 카메라 화면 밖이면 폭을 모른 채 그리퍼를 약 27 mm만 열고 집으려 함 | 화면 안에 있는 물건만 고르기 |
| "멈춰줘", "치워줘"가 건네주기로 해석됨 (기존 음성 해석 규칙) | 위 표의 말만 쓰기 |
| 새 창의 스캔, 웹캠 위치 보정, 정확도 검사와 실제 집기는 실제 로봇에서 아직 안 해 봄 | 처음에는 느리게, 두 사람이 함께 |

## 안 될 때

| 증상 | 확인할 것 |
| :--- | :--- |
| 로봇 위치나 카메라 영상이 자꾸 끊긴다고 나옴 | 모든 터미널에 `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`가 있는지 (`echo $RMW_IMPLEMENTATION`) |
| 로봇이나 카메라를 못 찾음 | 모든 터미널이 같은 `unicast 4` 또는 `local 4`인지 |
| 창이 바로 꺼짐 (`exit code -6`) | 최신 코드로 `cobot2_gaze`를 다시 빌드했는지 |
| "마이크 안 씀" | 그 터미널에 `OPENAI_API_KEY`가 있는지 |
| 안내 대신 알림음만 남 | `speech_dir`가 소리 파일이 바로 있는 폴더인지 |
| "먼저 꺼 주세요" | 예전 시선·스캔 프로그램이 켜져 있는지 |
| 같은 말에 두 번 반응 | 다른 PC까지 포함해 음성 노드가 하나인지 |
