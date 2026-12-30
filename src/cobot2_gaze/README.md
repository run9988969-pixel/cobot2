# cobot2_gaze

웹캠으로 사람이 보는 곳을 계산하고, 확정한 물건의 위치를 `/cobot2/gaze_selection`으로 보냅니다. 기본으로는 로봇을 움직이지 않고, `move_robot:=true`일 때만 카메라를 본 쪽으로 보냅니다.

| 노드 | 하는 일 | 보내는 것 |
| :--- | :--- | :--- |
| `gaze_node` | 웹캠 시선 계산, 물건 번호로 확인 | `/cobot2/gaze_selection` (`move_robot`이면 `/cobot2/manual_move` 요청) |
| `table_scene_node` | 손목 카메라로 테이블 물체 찾기 | `/cobot2/scene_state`, `/cobot2/table_view/compressed` |

## 준비물
- 로봇 브링업(`/tf`), 손목 RealSense(압축 컬러, 정렬 깊이), 웹캠(C270)
- SAM 2 서버: `cobot2_perception`의 `segment_action_server_node` (`backend:=sam2`)
- 로봇이 움직이게 하려면 작업 실행기(`cobot2_control`의 `task_executor_node`)
- `torch`, `mediapipe`, `unigaze`가 있는 파이썬 환경. UniGaze 가중치는 비상업용 라이선스입니다.
- 시선 자료 폴더(`data_dir`): 스캔, 사람별 보정, 얼굴 모델 파일. 구성은 `data_store.py` 맨 위를 보세요. 개인 자료이므로 저장소에 올리지 않습니다.

## 실행
```bash
source scripts/ros_env.sh local 4     # 여러 PC면 unicast
ros2 launch cobot2_gaze gaze.launch.py data_dir:=<시선 자료 폴더> python:=<가상환경>/bin/python
```

1. 로봇 카메라가 물건을 보고 있는 상태에서 물건을 바라봅니다.
2. 스페이스를 누르면 지금 사진의 물건에 번호가 붙습니다. 본 곳이 사진 밖이면 알려 줍니다.
3. 숫자나 클릭으로 고르고 `Y`로 확정합니다. `N`은 없음, 창에서 `Q`는 닫기입니다.

### 로봇이 보러 가게 하기
**비상정지를 손에 들고** 실행 줄 끝에 `move_robot:=true`를 붙입니다. 카메라에 보인 적 없는 물건과 사람은 피하지 못합니다.

- 스페이스: 본 쪽(아래, 옆 벽, 앞 서랍)으로 가서 찍고 묻습니다. 답하면 기다리는 자세로 돌아온 뒤에 결과를 보냅니다.
- 움직이는 동안 아무 키나 누르면 멈춥니다. 멈춘 뒤에는 다시 시킬 때만 움직입니다.
- 질문 화면에서 방향키: 카메라를 40 mm 옮겨 다시 찍습니다. 잘린 물건을 고르면 옮겨서 다시 찍을지 묻습니다.
- `C`: 렌즈를 네 자리에서 보고 시선 보정을 새로 합니다.
- `Q`: 준비자세로 보내고 닫습니다. `Esc`: 그 자리에 둔 채 닫습니다.

자세, 속도, 벽 위치, 지킬 간격은 `config/look.yaml`에 있습니다. 로봇이나 벽을 옮기면 다시 정해야 합니다.

움직이는 도중에 작업 실행기가 꺼지면 이 프로그램으로는 멈출 수 없습니다. 이때는 비상정지를 누르세요.

### 말로 하기
실행 줄에 `voice:=true`를 더하고, 다른 터미널에서 음성 노드를 켭니다. `move_robot:=true`와 함께면 **말로 실제 로봇이 움직입니다.**

```bash
ros2 launch cobot2_orchestrator voice_dialog.launch.py wake_word_model:=<호출어.tflite> live_text_model:=<Vosk 한국어 모델 폴더> speech_dir:=<안내 음성 폴더>
```

| 말 | 하는 일 |
| :--- | :--- |
| "로키" / "로키, 이거 옮겨줘" | 말하기 시작한 때 보던 곳을 확인하고 "이 물체가 맞나요?" 하고 묻기 |
| "맞아" | 정하기. 로봇이 돌아온 뒤 미리 말한 명령을 `/voice/events`로 보냄. 없으면 무엇을 할지 묻기 |
| "왼쪽", "3번" | 다른 물건으로 바꾸기 |
| "대기 자세로" | 로봇을 기다리는 자세로 돌려보내기 |
| "취소" / "멈춰" | 그만두기 / 카메라를 보내는 로봇 멈추기. **비상정지를 대신하지 않습니다** |

- 길 가까이에 물건이 보일 때는 화면을 보고 키보드로만 답합니다. 멈춘 뒤에는 "대기 자세로"만 받습니다.
- 문장은 `OPENAI_API_KEY`로 OpenAI에 보내 알아듣습니다. 짧은 말은 이 컴퓨터 안에서 알아듣습니다.
- `task_orchestrator_node`까지 켜져 있으면 확인한 물건으로 실제 작업이 시작됩니다.
- 마이크 없이 시험: `gaze_dialog:=true`로 켠 음성 노드에 `/voice/submit_utterance`로 문장을 넣습니다.
- 안내 문장을 바꾸면 `ros2 run cobot2_orchestrator make_speech <Supertonic 3 모델 폴더> <안내 음성 폴더>`로 다시 만듭니다. AI 목소리임을 숨기면 안 됩니다(OpenRAIL-M).

기존 시선 프로그램과 함께 켜지 마세요. 웹캠을 함께 쓸 수 없고 같은 토픽에 둘이 보내게 됩니다.
