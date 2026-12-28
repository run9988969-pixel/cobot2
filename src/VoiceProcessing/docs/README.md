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
3. 알아들은 명령은 번호로 `/voice/command`에, "이거", "그거", "저거"는 `true`로 `/voice/this`에, 도구와 목적지는 `/voice/keyword`에 전송되고 화면에 나옵니다. 멈출 때까지 이어서 여러 문장을 말할 수 있습니다.
4. "스톱"이라고 말하거나 **멈추기** 버튼을 누릅니다. 60초 동안 말이 없으면 자동으로 멈춥니다.

"해머를 pos1에 둬, 스톱"처럼 붙여 말하면 앞 문장은 전송하고 멈춥니다. "스톱"은 듣기를 멈추는 말이며, 로봇을 세우지 않습니다.

녹음한 음성과 인식된 문장은 OpenAI 서버로 전송됩니다. 전송되는 것은 듣기를 시작한 뒤부터 멈출 때까지의 소리이고, 대기 중의 소리는 전송하지 않습니다. 임시 글자와 "스타트"는 이 컴퓨터 안에서 처리합니다.

| 화면 | 내용 |
|---|---|
| 마이크 | 말할 때만 주파수 막대(왼쪽이 낮은 음)가 움직이고, 말하지 않으면 평평한 선 |
| 명령 | 알아들은 명령이나 지시어의 칸이 3초 동안 초록색으로 켜지고, 이번 실행에서 알아들은 횟수가 올라감 |
| 방금 말한 문장, 뽑은 키워드 | 가장 최근 결과. 회색 글자는 아직 확정되지 않은 임시 글자 |
| 말한 문장 기록 | 지난 실행까지 포함해 최근 100건 |
| 로그 | 실행 과정과 오류 |

## 모듈

```
main.py ─ 로그, 화면, 통신, 처리 과정을 켜고 끔
  └ pipeline.py ─ 아래 모듈을 순서대로 연결
      microphone → speech_detector → wakeup_word → STT → voice_command → this_word → robot_command → keyword_extraction → keyword_sender
```

| 파일 (`voice_processing/`) | 역할 |
|---|---|
| `settings.py` | **설정.** 토픽, 키워드 목록, 시간, 모델 이름, API 키 찾기 |
| `microphone.py` | **마이크.** 장치를 고르고 소리를 읽음 |
| `speech_detector.py` | **말소리 판정.** 말하는 중인지 판단하고 주파수 막대를 계산 |
| `wakeup_word.py` | **호출어.** "hello rokey" 감지 |
| `live_text.py` | **실시간 글자.** 말하는 도중의 임시 글자, 대기 중 "스타트" 감지 (Vosk). 명령 판단에는 쓰지 않음 |
| `STT.py` | **음성 인식.** 소리를 문장으로 변환 (Whisper) |
| `voice_command.py` | **조작용 말.** 문장에서 "스톱" 같은 말을 골라냄 |
| `robot_command.py` | **로봇 명령.** "옮겨줘" 같은 말을 찾아 번호로 변환 |
| `this_word.py` | **지시어.** "이거", "그것", "저거" 같은 말을 찾음 |
| `keyword_extraction.py` | **키워드.** 문장에서 도구와 목적지만 추출 (gpt-4o) |
| `keyword_sender.py` | **통신.** ROS2 토픽으로 전송 |
| `voice_log.py` | **로그.** 로그 파일과 문장 기록 저장 |
| `window.py` | **화면** |
| `pipeline.py`, `main.py` | **연결과 시작** |

그 밖에 `msg/`는 메시지 패키지, `build.sh`는 빌드, `install.sh`는 다른 PC 설치, `launch/`는 실행 파일, `resource/`는 호출어와 실시간 글자 모델, `test/`는 테스트, `.env`는 API 키(공유 금지)입니다.

## 시끄러운 곳에서 말소리 듣기

`speech_detector.py`가 0.08초마다 지금 소리가 "가까이에서 말하는 소리"인지 판정합니다.

목소리 판정에는 **Silero VAD** 모델을 씁니다. 소리가 사람 목소리일 확률을 0~1로 알려 주는 모델로, 호출어에 쓰는 openWakeWord에 함께 들어 있고 이 컴퓨터 안에서만 동작합니다. 아래 처리는 이 프로그램에서 직접 작성한 코드입니다.

1. **판정 초기화:** 이 모델은 소음을 계속 들으면 둔해져서 가까운 말소리도 놓칩니다. 그래서 1초 조용할 때마다 처음 상태로 되돌립니다.
2. **소음과 크기 비교:** 최근 8초의 소리로 주변 소음 크기를 잽니다. 목소리 확률이 0.5를 넘고 소음보다 3배 넘게 커야 말하기 시작으로 봅니다. 말하는 도중에는 2배만 넘어도 이어진 것으로 봅니다. 옆 사람 말소리를 거르기 위한 것입니다.
3. **짧은 소리 버리기:** 말소리가 약 0.15초보다 짧으면 잡음으로 보고 버립니다.

소음을 지우거나 마이크 음량을 키우지는 않으므로, OpenAI로 보내는 녹음에는 주변 소음이 그대로 들어갑니다. 마이크 가까이에서 말하는 것이 가장 효과적입니다.

| `settings.py` 값 | 지금 | 바꾸면 |
|---|---|---|
| `START_RATIO` | 3.0 | 낮추면 작은 목소리도 듣지만 옆 사람 말도 더 들어오고, 높이면 반대 |
| `KEEP_RATIO` | 2.0 | 말이 중간에 끊기면 낮춤 |
| `SPEECH_THRESHOLD` | 0.5 | 목소리가 아닌 소리에 반응하면 높임 |
| `MIN_SPEECH_SECONDS` | 0.15 | 짧은 잡음이 문장으로 들어오면 높임 |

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

`~/ws/src/VoiceProcessing/logs/`의 `voice_날짜` 폴더 안에 한 시간마다 새 파일로 쌓입니다. 그 시간에 기록이 없으면 파일도 없습니다. 위치는 환경 변수 `VOICE_LOG_DIR`로 바꿀 수 있습니다.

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
grep -r '#3 ' ~/ws/src/VoiceProcessing/logs/
```

```bash
grep -r -A 30 -E 'ERROR|CRITICAL' ~/ws/src/VoiceProcessing/logs/
```

파일은 자동으로 지워지지 않으니, 오래된 날짜 폴더는 직접 지우면 됩니다. API 키는 로그에서 가려집니다. 말한 문장은 그대로 남으니 로그를 공유할 때 확인해 주세요.

## 설정

- **API 키**: `.env`에 `OPENAI_API_KEY=...`로 적습니다. 환경 변수가 있으면 그 값을 먼저 씁니다.
- **키워드, 시간, 기준값**: `settings.py`에서 바꾸고 다시 빌드합니다.
- **말소리 기준**: [시끄러운 곳에서 말소리 듣기](#시끄러운-곳에서-말소리-듣기)를 봅니다.
- **마이크**: `VOICE_MIC_DEVICE`에 번호나 이름을 넣습니다. 번호는 `python3 -m voice_processing.microphone`으로 봅니다.
- **ROS 도메인**: 통신할 컴퓨터끼리 `ROS_DOMAIN_ID`가 같아야 합니다. 이 컴퓨터는 `~/.bashrc` 마지막 값인 4를 씁니다.

## 빌드와 테스트

```bash
~/ws/src/VoiceProcessing/build.sh
```

`~/ws`에서 `colcon build`만 실행하면 안쪽에 있는 `msg/`는 빌드되지 않습니다. colcon은 패키지 폴더 안의 다른 패키지를 찾지 않기 때문입니다. 메시지를 고쳤을 때는 `build.sh`를 씁니다.

```bash
cd ~/ws/src/VoiceProcessing && python3 -m pytest
```

## 다른 PC에 설치

Ubuntu 24.04와 [ROS2 Jazzy](https://docs.ros.org/en/jazzy/Installation.html)가 먼저 설치되어 있어야 합니다. 마이크를 쓰는 PC 한 대에서만 음성 프로그램을 실행하고, 나머지는 받기만 하는 구성을 권합니다.

**1. 이 PC에서 묶기.** API 키(`.env`), 로그, 큰 모델 파일은 빼고 묶습니다.

```bash
tar -C ~/ws/src --exclude=.env --exclude=logs --exclude='vosk-model-*' -czf ~/voice.tar.gz VoiceProcessing
```

**2. 다른 PC로 `voice.tar.gz`를 옮긴 뒤 풀기.** 워크스페이스가 `~/ws`가 아니면 경로를 바꿉니다.

```bash
mkdir -p ~/ws/src && tar -C ~/ws/src -xzf voice.tar.gz
```

**3-A. 음성 프로그램을 실행하는 PC**

```bash
cd ~/ws/src/VoiceProcessing && ./install.sh
```

시스템 패키지를 설치할 때 비밀번호를 물어볼 수 있습니다. 끝나면 `.env`에 OpenAI API 키를 넣습니다. 음성 인식에는 인터넷이 필요합니다.

**3-B. 명령을 받기만 하는 PC** (예: 로봇을 움직이는 PC). 메시지 패키지만 빌드하며, Vosk와 API 키는 필요 없습니다.

```bash
cd ~/ws/src/VoiceProcessing && ./install.sh --receiver
```

**상태 확인.** 설치하지 않고 빠진 것만 알려 줍니다.

```bash
./install.sh --check
```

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
