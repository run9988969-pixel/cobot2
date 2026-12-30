# voice_processing

말한 문장에서 로봇 명령(옮겨줘, 눌러줘, 가져와줘)과 "이거" 같은 지시어, 도구와 목적지 키워드를 뽑아 화면에 보여 주고, ROS2 토픽으로 보내는 프로그램입니다. (ROS2 Jazzy, Python 3.12)

![화면](screen.png)

## 실행

```bash
source ~/ws/install/setup.bash
ros2 launch voice_processing voice.launch.py
```

1. "스타트" 또는 "hello rokey"라고 말하거나 **말하기** 버튼을 누릅니다.
2. 문장을 말합니다. 말하는 동안 임시 글자가 회색으로 나오고, 말이 끝나면 3~4초 뒤 정확한 문장으로 바뀝니다. 1.2초 조용하면 한 문장이 끝난 것으로 보고 처리합니다. 한 문장은 최대 15초입니다.
3. 알아들은 명령은 번호로 `/voice/command`에, "이거", "그거", "저거"는 `true`로 `/voice/this`에, 도구와 목적지는 `/voice/keyword`에 전송되고 문장 기록에 나옵니다. 멈출 때까지 이어서 여러 문장을 말할 수 있습니다.
4. "오른쪽"이나 "3번 선택"이라고 말하면 오른쪽 아래 사진에서 가리키는 객체가 바뀝니다. [방향과 번호](#방향과-번호)를 봅니다.
5. "스톱"이라고 말하거나 **멈추기** 버튼을 누릅니다. 60초 동안 말이 없으면 자동으로 멈춥니다.

"해머를 pos1에 둬, 스톱"처럼 붙여 말하면 앞 문장은 전송하고 멈춥니다. "스톱"은 듣기를 멈추는 말이며, 로봇을 세우지 않습니다.

녹음한 음성과 인식된 문장은 OpenAI 서버로 전송됩니다. 전송되는 것은 듣기를 시작한 뒤부터 멈출 때까지의 소리이고, 대기 중의 소리는 전송하지 않습니다. 임시 글자, "스타트", 대기 중의 방향 말은 이 컴퓨터 안에서 처리합니다.

| 화면 | 내용 |
|---|---|
| 마이크 | 말할 때만 주파수 막대(왼쪽이 낮은 음)가 움직이고, 말하지 않으면 평평한 선 |
| 명령 | 알아들은 명령이나 지시어의 칸이 3초 동안 초록색으로 켜지고, 이번 실행에서 알아들은 횟수가 올라감 |
| 방금 말한 문장 | 가장 최근 결과. 회색 글자는 아직 확정되지 않은 임시 글자 |
| 말한 문장 기록 | 지난 실행까지 포함해 최근 100건 |
| 로그 | 실행 과정과 오류 |

## 모듈

```
main.py ─ 로그, 화면, 통신, 처리 과정을 켜고 끔
  └ pipeline.py ─ 아래 모듈을 순서대로 연결
      microphone → speech_detector → wakeup_word → STT → voice_command → direction_word → this_word → robot_command → keyword_extraction → keyword_sender
```

| 파일 (`voice_processing/`) | 역할 |
|---|---|
| `settings.py` | **설정.** 토픽, 키워드 목록, 시간, 모델 이름, API 키 찾기 |
| `microphone.py` | **마이크.** 장치를 고르고 소리를 읽음 |
| `speech_detector.py` | **말소리 판정.** 말하는 중인지 판단하고 주파수 막대를 계산 |
| `wakeup_word.py` | **호출어.** "hello rokey" 감지 |
| `live_text.py` | **실시간 글자.** 말하는 도중의 임시 글자, 대기 중 "스타트"와 방향 감지 (Vosk). 로봇 명령 판단에는 쓰지 않음 |
| `STT.py` | **음성 인식.** 소리를 문장으로 변환 (Whisper) |
| `voice_command.py` | **조작용 말.** 문장에서 "스톱" 같은 말을 골라냄 |
| `direction_word.py` | **방향과 번호.** "오른쪽", "밑으로 두 번", "3번 선택" 같은 말을 찾음 |
| `robot_command.py` | **로봇 명령.** "옮겨줘" 같은 말을 찾아 번호로 변환 |
| `this_word.py` | **지시어.** "이거", "그것", "저거" 같은 말을 찾음 |
| `keyword_extraction.py` | **키워드.** 문장에서 도구와 목적지만 추출 (gpt-4o) |
| `keyword_sender.py` | **통신.** ROS2 토픽으로 전송 |
| `voice_log.py` | **로그.** 로그 파일과 문장 기록 저장 |
| `window.py` | **화면** |
| `pipeline.py`, `main.py` | **연결과 시작** |

화면 오른쪽의 사진 두 장은 옆 폴더 [`picture_point/`](../picture_point/README.md)에서 만들고, `main.py`가 음성 화면에 붙입니다. 사진에 쓰는 모델은 [`model/`](../model/README.md)에 있습니다.

### 오른쪽 화면의 탭

`main.py`가 폴더별 모듈을 탭으로 붙입니다.

| 탭 | 폴더 | 내용 |
|---|---|---|
| 사진 | `picture_point/` | 사진 두 장. 말로 객체를 옮기고 고름 |
| gaze_robot | [`gaze_robot/`](../gaze_robot/README.md) | 보정하고, 바라본 물건을 로봇 카메라로 다시 보고 고르기 |

> **gaze_robot은 실제 로봇을 움직입니다.** 프로그램을 켜거나 탭을 여는 것만으로는 아무것도 시작하지 않습니다. "시작"이나 "실시간 보기"를 누른 뒤 확인 창에서 한 번 더 답해야 움직입니다.

- 처음에는 테이블 촬영, 벽 촬영, 웹캠 위치, 시선 순서로 보정하고, 그다음 "실시간 보기"를 씁니다. 로봇 브링업과 손목 카메라(RealSense)는 먼저 켜 두어야 합니다.
- 준비물이 없으면 탭에 무엇이 없는지 나오고 시작할 수 없습니다. 모델과 파이썬 환경은 `./install.sh --vision`이 준비합니다. 없는 모델을 자동으로 내려받지는 않습니다.
- 시선 화면이 켜져 있으면 누르는 키가 모두 그쪽으로 갑니다. 이동 중에는 아무 키나 누르면 멈춥니다(화살표는 받은 프로그램의 규칙을 따름). 사진 탭을 볼 때는 화살표와 Space만 사진에 쓰고, 나머지 키는 로봇 정지입니다.
- "로봇 정지"는 어느 탭에서나 보입니다. 촬영 중이면 촬영을 멈추고, 시선 화면에서는 로봇만 멈추고 화면은 남깁니다. "끝내기"를 누르거나 음성 프로그램을 끄면 로봇을 멈춘 뒤 끝납니다. **비상정지를 대신하지는 않습니다.**
- 받은 파일은 고치지 않았습니다. 붙이려고 추가한 파일은 `gaze_panel.py`(탭), `in_window.py`(창 대신 탭에 보여 주기), `in_app_scan_sweep.py`(음성 프로그램이 꺼지면 촬영도 멈추기), `gaze_config.py`(위치), `ros_env.sh`, `map_python.sh`, `__init__.py`입니다.
- 폴더 안의 `.venv`, `.venv-map`, `models`, `face_landmarker.task`와 `scans/20261224_210933_sweep`은 이미 있는 파일을 이어 준 링크이고, 없으면 탭이 다시 만듭니다. 촬영 결과는 `scans/`, 사람별 보정은 `results/`에 쌓입니다.
- "오른쪽", "3번 선택" 같은 말은 아직 사진 탭에만 적용됩니다.

그 밖에 `msg/`는 메시지 패키지, `build.sh`는 빌드, `install.sh`는 다른 PC 설치, `launch/`는 실행 파일, `resource/`는 호출어와 실시간 글자 모델, `test/`는 테스트, `.env`는 API 키(공유 금지)입니다.

## 시끄러운 곳에서 말소리 듣기

`speech_detector.py`가 0.08초마다 지금 소리가 "가까이에서 말하는 소리"인지 판정합니다.

목소리 판정에는 **Silero VAD** 모델을 씁니다. 소리가 사람 목소리일 확률을 0~1로 알려 주는 모델로, 호출어에 쓰는 openWakeWord에 함께 들어 있고 이 컴퓨터 안에서만 동작합니다. 아래 처리는 이 프로그램에서 직접 작성한 코드입니다.

1. **판정 초기화:** 이 모델은 소음을 계속 들으면 둔해져서 가까운 말소리도 놓칩니다. 그래서 1초 조용할 때마다 처음 상태로 되돌립니다.
2. **소음과 크기 비교:** 최근 8초의 소리로 주변 소음 크기를 잽니다. 목소리 확률이 0.5를 넘고 소음보다 3배 넘게 커야 말하기 시작으로 봅니다. 말하는 도중에는 2배만 넘어도 이어진 것으로 봅니다. 옆 사람 말소리를 거르기 위한 것입니다.
3. **짧은 소리 버리기:** 말소리가 약 0.1초보다 짧으면 잡음으로 보고 버립니다. 버리기 전에 실시간 글자가 방향 말이면 포인트는 옮깁니다.
4. **뒤쪽 소음 자르기:** 말이 끝난 뒤의 소음은 0.25초만 남기고 보냅니다. 소음이 길면 Whisper가 "시청해 주셔서 감사합니다" 같은 없는 말을 만들기 때문입니다.

소음을 지우거나 마이크 음량을 키우지는 않으므로, OpenAI로 보내는 녹음에는 말하는 동안의 주변 소음이 그대로 들어갑니다. 마이크 가까이에서 말하는 것이 가장 효과적입니다.

| `settings.py` 값 | 지금 | 바꾸면 |
|---|---|---|
| `START_RATIO` | 3.0 | 낮추면 작은 목소리도 듣지만 옆 사람 말도 더 들어오고, 높이면 반대 |
| `KEEP_RATIO` | 2.0 | 말이 중간에 끊기면 낮춤 |
| `SPEECH_THRESHOLD` | 0.5 | 목소리가 아닌 소리에 반응하면 높임 |
| `MIN_SPEECH_SECONDS` | 0.09 | 짧은 잡음이 문장으로 들어오면 높임 |

바꾼 뒤에는 다시 빌드합니다. `voice.log`에 10초마다 주변 소음 크기, 최대 소리 크기, 최대 목소리 확률이 남으니 이 값을 보고 정하면 됩니다.

## 토픽

| 토픽 | 형식 | 방향 | 내용 |
|---|---|---|---|
| `/voice/command` | `voice_command_msgs/msg/VoiceCommand` | 보냄 | 로봇 명령 |
| `/voice/this` | `voice_command_msgs/msg/VoiceThis` | 보냄 | "이거, 그거, 저거"를 들으면 `true` |
| `/voice/keyword` | `std_msgs/msg/String` | 보냄 | 도구와 목적지 JSON |
| `/voice/text_input` | `std_msgs/msg/String` | 받음 | 마이크 대신 문장을 넣어 시험할 때 사용 |

### 명령

| 번호 | 이름 | 같은 명령으로 보는 말 (예) |
|---|---|---|
| 1 (`MOVE`) | 옮겨줘 | 옮겨, 옮겨 줘, 옮겨주세요, 옮겨라, 옮기세요, 옮겨줄래 |
| 2 (`PRESS`) | 눌러줘 | 눌러, 눌러주세요, 눌러라, 누르세요 |
| 3 (`BRING`) | 가져와줘 | 가져와, 가져와주세요, 가져오세요, 가지고 와, 가져다줘, 갖다줘 |

"옮기지 마", "안 옮겨", "옮겨 말고"는 명령으로 보지 않습니다. 한 문장에 명령이 여러 개면 말한 순서대로 하나씩 보냅니다. 말은 `settings.py`의 `COMMANDS`에서 바꿉니다.

메시지는 `VoiceProcessing/msg/VoiceCommand.msg`에 있습니다. 폴더 이름은 `msg`지만 ROS2 패키지 이름은 `voice_command_msgs`라서, 코드에서는 `voice_command_msgs`로 불러옵니다. 보내는 내용과 받는 예제는 [msg/README.md](../msg/README.md)에 정리했습니다.

| 필드 | 형식 | 내용 |
|---|---|---|
| `stamp` | `builtin_interfaces/Time` | 보낸 시각 |
| `id` | `uint32` | 문장 번호. 로그의 #번호와 같음 |
| `command` | `int32` | 명령 번호 |
| `name` | `string` | 명령 이름 (예: 옮겨줘) |
| `text` | `string` | 알아들은 문장 전체 |

```bash
ros2 topic echo /voice/command
```

### 이거, 그거, 저거

이거, 이것, 그거, 그것, 저거, 저것 중 하나가 문장에 있으면 `VoiceThis` 메시지를 문장당 한 번 보냅니다. `data`는 항상 `true`이고, 이 말이 없으면 아무것도 보내지 않습니다. "이거 옮겨줘"는 `true`와 명령 번호 1이 모두 나가고, 두 메시지의 `id`가 같습니다. 필드 설명은 [msg/README.md](../msg/README.md#voicethis-이거-그거-저거)에 있습니다.

```bash
ros2 topic echo /voice/this
```

### 방향과 번호

방향과 번호 선택은 이 프로그램의 사진에서만 쓰고 ROS2로 보내지 않습니다.

| 방향 | 알아듣는 말 (예) |
|---|---|
| 위 | 위, 위로, 위쪽으로, 상단, 상단으로 |
| 아래 | 아래, 아래로, 아래쪽으로, 밑으로, 하단, 하단으로 |
| 왼쪽 | 왼쪽, 왼쪽으로, 왼편, 좌측으로 |
| 오른쪽 | 오른쪽, 오른쪽으로, 오른편, 우측으로 |

- "오른쪽으로 이동해줘", "오른쪽 객체로"도 됩니다. "오른쪽 두 번", "2번", "두 칸", "두 번째"처럼 횟수를 붙이면 그만큼 옮기고, 도중에 객체가 더 없으면 마지막 객체에서 멈춥니다. "오른쪽 위로"는 오른쪽으로 한 번, 위로 한 번 옮깁니다.
- 방향은 "스타트"로 듣기를 시작하지 않아도 됩니다. 대기 중에는 이 컴퓨터 안에서만 알아듣고(Vosk), 듣는 중에는 Whisper 문장을 먼저 보고 거기에 방향이 없으면 임시 글자에서도 찾습니다.
- "왼쪽에 있는 해머를 옮겨줘"처럼 물건을 설명하는 말이나 "오른쪽 말고"는 방향 지시로 보지 않습니다.
- "오른쪽으로 옮겨줘"는 포인트를 옮기고, "옮겨줘"가 들어 있으므로 명령 1번도 보냅니다.
- "3번 선택", "삼번 선택해줘", "3번 객체로 이동"이라고 말하면 위 사진의 3번 객체로 바로 옮깁니다. "오른쪽 3번"은 횟수입니다. 없는 번호면 그대로 두고 알려 줍니다.
- 번호는 위에서 아래로, 같은 줄에서는 왼쪽부터 매깁니다.
- 말은 `settings.py`의 `DIRECTIONS`에서 바꿉니다. "삐트로"처럼 "밑으로"를 잘못 들은 글자는 `HEARD_AS`에 추가합니다. 객체를 고르는 방법은 [picture_point/README.md](../picture_point/README.md#음성으로-옮기기)에 있습니다.

### 키워드

```json
{"objects": ["hammer", "screwdriver"], "destinations": ["pos2", "pos1"], "text": "hammer는 pos2에 두고 screwdriver는 pos1에 둬", "stamp": 1798442846.60}
```

- 순서는 말한 순서입니다. 한쪽이 비거나 개수가 다를 수 있으니 받는 쪽에서 확인해야 합니다.
- `stamp`는 보낸 시각(유닉스 초)입니다.
- 목록에 없는 단어는 버리고, 남는 키워드가 없으면 보내지 않습니다.

받은 내용 확인:

```bash
ros2 topic echo --full-length /voice/keyword
```

말하지 않고 시험 (OpenAI API를 호출합니다):

```bash
ros2 topic pub --once -w 1 /voice/text_input std_msgs/msg/String "{data: '해머를 pos1으로 옮겨줘'}"
```

다른 노드에서 받기:

```python
from voice_command_msgs.msg import VoiceCommand, VoiceThis

self.create_subscription(VoiceCommand, "/voice/command", self.on_command, 10)
self.create_subscription(VoiceThis, "/voice/this", self.on_this, 10)
self.create_subscription(String, "/voice/keyword", self.on_keyword, 10)

def on_command(self, msg):
    if msg.command == VoiceCommand.MOVE:
        print("옮기기", msg.text)

def on_this(self, msg):
    print(msg.data, msg.word)          # True 이거

def on_keyword(self, msg):
    data = json.loads(msg.data)
    print(data["objects"], data["destinations"])
```

받는 쪽에도 메시지 패키지가 있어야 합니다. `~/cobot2_ws`에는 이름이 같은 `voice_processing` 패키지가 따로 있으니, 그쪽 노드에서 받을 때는 메시지 패키지만 불러옵니다.

```bash
source ~/cobot2_ws/install/setup.bash
source ~/ws/install/voice_command_msgs/share/voice_command_msgs/package.bash
```

다른 PC에서 받을 때는 [다른 PC에 설치](#다른-pc에-설치)를 봅니다.

## 로그

`logs/`의 `voice_날짜` 폴더 안에 한 시간마다 새 파일로 쌓입니다. 그 시간에 기록이 없으면 파일도 없습니다. 위치는 환경 변수 `VOICE_LOG_DIR`로 바꿀 수 있습니다.

```
logs/
└── voice_2026-12-28/
    ├── 16_voice.log        16시대의 로그
    ├── 16_history.jsonl    16시대에 말한 문장
    ├── 17_voice.log
    └── 17_history.jsonl
```

| 파일 | 내용 |
|---|---|
| `시_voice.log` | 실행 환경, 상태 변화, 오류 원인 |
| `시_history.jsonl` | 말한 문장, 키워드, 전송 결과, 걸린 시간. 한 줄에 한 건 |

문장마다 `#번호`가 붙습니다. 기록 파일의 `id`와 같은 번호라서 한 건의 흐름을 따라갈 수 있습니다.

```bash
grep -r '#3 ' logs/
```

```bash
grep -r -A 30 -E 'ERROR|CRITICAL' logs/
```

파일은 자동으로 지워지지 않으니, 오래된 날짜 폴더는 직접 지우면 됩니다. API 키는 로그에서 가려집니다. 말한 문장은 그대로 남으니 로그를 공유할 때 확인해 주세요.

## 설정

- **API 키**: `.env`에 `OPENAI_API_KEY=...`로 적습니다. 환경 변수가 있으면 그 값을 먼저 씁니다.
- **키워드, 시간, 기준값**: `settings.py`에서 바꾸고 다시 빌드합니다.
- **말소리 기준**: [시끄러운 곳에서 말소리 듣기](#시끄러운-곳에서-말소리-듣기)를 봅니다.
- **마이크**: `VOICE_MIC_DEVICE`에 번호나 이름을 넣습니다. 번호는 `python3 -m voice_processing.microphone`으로 봅니다.
- **ROS 도메인**: 통신할 컴퓨터끼리 `ROS_DOMAIN_ID`가 같아야 합니다. 이 컴퓨터는 `~/.bashrc` 마지막 값인 4를 씁니다.

## 빌드와 테스트

`VoiceProcessing` 폴더 안에서 실행합니다.

```bash
./build.sh
```

워크스페이스에서 `colcon build`만 실행하면 안쪽에 있는 `msg/`는 빌드되지 않습니다. colcon은 패키지 폴더 안의 다른 패키지를 찾지 않기 때문입니다. 메시지를 고쳤을 때는 `build.sh`를 씁니다.

```bash
python3 -m pytest
```

## 다른 PC에 설치

Ubuntu 24.04와 [ROS2 Jazzy](https://docs.ros.org/en/jazzy/Installation.html)가 먼저 설치되어 있어야 합니다. 마이크를 쓰는 PC 한 대에서만 음성 프로그램을 실행하고, 나머지는 받기만 하는 구성을 권합니다.

사용자 이름이나 폴더 위치가 달라도 됩니다. 파일 위치는 모두 `VoiceProcessing` 폴더를 기준으로 찾습니다. 다만 `VoiceProcessing` 폴더의 이름은 그대로 두고, `src` 폴더 안에 있어야 합니다.

**1. 깃에서 받기**

```bash
git clone -b voice https://github.com/run9988969-pixel/cobot2.git
```
```bash
cd cobot2/src/VoiceProcessing
```

이미 받았다면 그 폴더에서 `git pull`을 합니다. 아래 명령은 모두 `VoiceProcessing` 폴더 안에서 실행합니다.

**2. 필요한 만큼 설치**

| 명령 | 쓰는 PC | 설치하는 것 |
|---|---|---|
| `./install.sh` | 음성만 | 시스템 패키지(PyQt5, OpenCV, 한글 글꼴 Noto CJK), 파이썬 패키지(Vosk 포함), 한국어 실시간 글자 모델(약 87MB), 호출어 모델, 빌드 |
| `./install.sh --vision` | 음성 + 사진 + gaze_robot | 위의 것 전부와 SAM 2, CLIP, 얼굴, 시선 모델(약 870MB), 따로 만든 파이썬 환경(약 7GB), open3d |
| `./install.sh --receiver` | 명령을 받기만 함 | 메시지 패키지만 |
| `./install.sh --check` | 모두 | 설치하지 않고 빠진 것만 알려 줌 |

- 여러 번 실행해도 됩니다. 이미 있는 것은 건너뛰고, 끊긴 모델은 이어 받습니다.
- 시스템 패키지를 설치할 때 비밀번호를 물어볼 수 있습니다.
- 음성 프로그램을 쓰는 PC는 끝난 뒤 `.env`에 OpenAI API 키를 넣습니다. 음성 인식에는 인터넷이 필요합니다.
- `--vision`에는 빈 디스크 15GB 이상과 NVIDIA 그래픽카드가 필요합니다. 그래픽카드가 없으면 CPU용으로 설치되지만 매우 느립니다. 시선 모델 UniGaze는 **비상업용 라이선스**입니다.
- SAM 2, CLIP, 시선 모델은 깃에 없고 각 공식 배포처에서 받으며, 받은 뒤 원본과 같은지 확인합니다. 얼굴 모델은 깃에 있습니다.
- 사진은 깃에 있습니다. 새 사진은 `picture_point/picture/12-28_1746/`처럼 날짜 폴더를 만들어 넣습니다.

**3. 실행.** `cobot2` 폴더(`src`의 위)에서:

```bash
source install/setup.bash
```
```bash
ros2 launch voice_processing voice.launch.py
```

### gaze_robot 탭을 쓰려면 더 필요한 것

- 웹캠 Logitech C270, 손목 카메라(RealSense)와 두산 로봇 패키지를 빌드한 워크스페이스
- 로봇 패키지(`dsr_msgs2`)와 팀 메시지(`cobot2_msgs`)는 `~/cobot2_ws`, 지금 불러온 ROS2 환경, 홈 폴더 안의 워크스페이스 순서로 저절로 찾습니다. 다른 곳에 있으면 실행하기 전에 `export GAZE_ROBOT_SETUP=/위치/install/setup.bash`처럼 알려 줍니다. 팀 메시지는 `GAZE_TEAM_SETUP`입니다.
- **로봇 자세, 손목 카메라 값, 작업대와 벽 위치는 gaze_robot을 만든 팀의 로봇과 작업대에서 잰 값입니다.** 컴퓨터만 바꾸고 같은 로봇을 쓰면 그대로 두고, 로봇이나 작업대가 다르면 [`SETUP.md`](../gaze_robot/SETUP.md)를 보고 먼저 고칩니다. 안 고치고 움직이면 부딪칠 수 있습니다.
- 테이블, 벽, 웹캠 위치, 시선 보정은 그 PC에서 새로 합니다.

### PC끼리 통신되게 하기

- 두 PC의 `ROS_DOMAIN_ID`가 같아야 합니다. 이 PC는 4입니다.
- `RMW_IMPLEMENTATION`도 `rmw_cyclonedds_cpp`로 맞춥니다.
- 이 PC의 ROS2는 **유선랜**(`enp2s0f1`, 192.168.1.124)만 씁니다. 다른 PC도 같은 유선 네트워크에 연결해야 하고, 와이파이로만 연결하면 통신되지 않습니다. 설정은 `~/.config/cyclonedds/cyclonedds.xml`에 있습니다.
- 이 설정 파일을 다른 PC에 복사했다면 `NetworkInterface name`을 그 PC의 랜카드 이름으로 바꿉니다. 이름은 `ip -br addr`로 봅니다.

받는 PC에서 확인:

```bash
export ROS_DOMAIN_ID=4 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source ~/ws/install/setup.bash
ros2 topic echo /voice/command
```
