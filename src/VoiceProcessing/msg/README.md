# 음성 메시지

음성 프로그램이 보내는 메시지는 두 가지이고, 서로 다른 토픽으로 나갑니다.

| 메시지 | 토픽 | 언제 | 보내는 값 |
|---|---|---|---|
| [VoiceCommand](VoiceCommand.msg) | `/voice/command` | 옮겨줘, 눌러줘, 가져와줘를 들었을 때 | 번호 1, 2, 3 |
| [VoiceThis](VoiceThis.msg) | `/voice/this` | 이거, 이것, 그거, 그것, 저거, 저것을 들었을 때 | `true` |

폴더 이름은 `msg`지만 ROS2 패키지 이름은 `voice_command_msgs`입니다. 코드와 명령에서는 `voice_command_msgs`를 씁니다.

## VoiceCommand: 명령 번호

| 필드 | 형식 | 내용 | 예 |
|---|---|---|---|
| `stamp` | `builtin_interfaces/Time` | 보낸 시각 | `sec: 1798446229` |
| `id` | `uint32` | 문장 번호. 화면과 로그의 #번호와 같음 | `7` |
| `command` | `int32` | 명령 번호 | `1` |
| `name` | `string` | 명령 이름 | `옮겨줘` |
| `text` | `string` | 알아들은 문장 전체. "스타트", "스톱"은 뺌 | `해머를 pos1으로 옮겨주세요` |

### 번호의 뜻

| 번호 | 상수 | 이름 | 같은 명령으로 보는 말 (예) |
|---|---|---|---|
| 1 | `MOVE` | 옮겨줘 | 옮겨, 옮겨주세요, 옮기세요 |
| 2 | `PRESS` | 눌러줘 | 눌러, 눌러주세요, 누르세요 |
| 3 | `BRING` | 가져와줘 | 가져와, 가져오세요, 갖다줘 |

## VoiceThis: 이거, 그거, 저거

| 필드 | 형식 | 내용 | 예 |
|---|---|---|---|
| `stamp` | `builtin_interfaces/Time` | 보낸 시각 | `sec: 1798449111` |
| `id` | `uint32` | 문장 번호. 같은 문장의 VoiceCommand `id`와 같음 | `1` |
| `data` | `bool` | 항상 `true` | `true` |
| `word` | `string` | 들은 말 | `이거` |
| `text` | `string` | 알아들은 문장 전체 | `이거 옮겨주세요` |

- 이 말이 없는 문장에서는 아무것도 보내지 않습니다. **`false`는 보내지 않습니다.**
- 한 문장에 여러 번 나와도 한 번만 보내고, `word`에는 처음 나온 말을 넣습니다.
- "이거 옮겨줘"라고 하면 `/voice/this`에 `true`를 먼저 보내고 바로 이어서 `/voice/command`에 1을 보냅니다. 토픽이 서로 달라 도착 순서는 바뀔 수 있으니, 짝은 `id`로 맞춥니다.
- "이거를", "저것도"처럼 조사가 붙은 말과 "이걸", "이건", "이게" 같은 줄임말도 같은 말로 봅니다. "이게 뭐야"처럼 물건을 가리키지 않는 말에도 보냅니다.

## 언제 보내나

- 한 문장이 끝나고 글자로 바뀐 뒤에 보냅니다. 말이 끝나고 보통 4~5초 걸립니다.
- 한 문장에 명령이 여러 개면 말한 순서대로 하나씩 보내고, `id`는 모두 같습니다.
- 명령도 지시어(이거, 그거, 저거)도 없는 문장은 보내지 않습니다. "스톱"은 듣기만 멈추고 메시지는 보내지 않으니, **로봇 정지 신호로 쓸 수 없습니다.**
- 보낼 때 받는 노드가 없으면 그 메시지는 사라집니다. 받는 노드를 먼저 켜 두세요.

## 받아 보기

```bash
source ~/ws/install/setup.bash
ros2 topic echo /voice/command
```

```bash
ros2 topic echo /voice/this
```

`/voice/command`에 나오는 내용:

```
stamp:
  sec: 1798446229
  nanosec: 499561182
id: 1
command: 1
name: 옮겨줘
text: 해머를 pos1으로 옮겨주세요
---
```

`/voice/this`에 나오는 내용:

```
stamp:
  sec: 1798449111
  nanosec: 537312328
id: 1
data: true
word: 이거
text: 이거 옮겨주세요
---
```

받는 노드 (Python):

```python
import rclpy
from rclpy.node import Node
from voice_command_msgs.msg import VoiceCommand, VoiceThis


class VoiceReceiver(Node):
    def __init__(self):
        super().__init__("voice_receiver")
        self.create_subscription(VoiceCommand, "/voice/command", self.on_command, 10)
        self.create_subscription(VoiceThis, "/voice/this", self.on_this, 10)

    def on_command(self, msg):
        if msg.command == VoiceCommand.MOVE:
            print("옮기기:", msg.text)
        elif msg.command == VoiceCommand.PRESS:
            print("누르기:", msg.text)
        elif msg.command == VoiceCommand.BRING:
            print("가져오기:", msg.text)

    def on_this(self, msg):
        if msg.data:
            print("지시어:", msg.word, "/", msg.text)


rclpy.init()
rclpy.spin(VoiceReceiver())
```

받는 패키지의 `package.xml`에는 `<depend>voice_command_msgs</depend>`를 넣습니다.

## 도구와 목적지

도구(hammer 등)와 목적지(pos1 등)는 이 메시지들에 들어 있지 않고, `/voice/keyword` 토픽에 `std_msgs/msg/String` JSON으로 따로 나갑니다. 같은 문장이라도 명령보다 1~3초 늦게 도착합니다. 자세한 내용은 [전체 README](../docs/README.md#키워드)에 있습니다.

## 고치고 빌드하기

`.msg` 파일을 고치면 보내는 PC와 받는 PC 모두 다시 빌드해야 합니다. 명령 번호를 바꾸거나 늘릴 때는 `voice_processing/settings.py`의 `COMMANDS`도 같이 고칩니다.

```bash
~/ws/src/VoiceProcessing/build.sh
```

받기만 하는 PC는 `build.sh --msg`를 씁니다.
