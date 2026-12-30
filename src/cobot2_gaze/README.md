# cobot2_gaze

웹캠으로 사람이 보는 곳을 계산하고, 확정한 물건의 위치를 `/cobot2/gaze_selection`으로 보냅니다. 기본으로는 로봇을 움직이지 않고, `move_robot:=true`일 때만 카메라를 본 쪽으로 보냅니다.

처음 쓰는 사람은 [시선·음성 사용 설명서](../../docs/gaze_voice_guide.md)부터 보세요.

| 노드 | 하는 일 | 보내는 것 |
| :--- | :--- | :--- |
| `gaze_node` | 웹캠 시선 계산, 물건 번호로 확인 | `/cobot2/gaze_selection` (`move_robot`이면 `/cobot2/manual_move` 요청) |
| `scan_node` | 테이블·벽 스캔, 웹캠 위치 보정 (`/cobot2/run_scan`) | `/cobot2/manual_move` 요청 |
| `calibration_window` | 위 일을 시키고 시선 화면을 켜는 창 | `/cobot2/run_scan` 요청 |
| `gaze_app` | 아이트래킹 앱: 작업 공간 그림 위의 시선 화면 + 캘리브레이션 창 | `/cobot2/gaze_input`, `/cobot2/run_scan` 요청 |
| `table_scene_node` | 손목 카메라로 테이블 물체 찾기 | `/cobot2/scene_state`, `/cobot2/table_view/compressed` |

## 준비물
- 로봇 브링업(`/tf`), 손목 RealSense(압축 컬러, 정렬 깊이), 웹캠(C270)
- SAM 2 서버: `cobot2_perception`의 `segment_action_server_node` (`backend:=sam2`)
- 로봇이 움직이게 하려면 작업 실행기(`cobot2_control`의 `task_executor_node`)
- `torch`, `mediapipe`, `unigaze`가 있는 파이썬 환경. UniGaze 가중치는 비상업용 라이선스입니다.
- 시선 자료 폴더(`data_dir`): 스캔, 사람별 보정, 얼굴 모델 파일. 구성은 `data_store.py` 맨 위를 보세요. 개인 자료이므로 저장소에 올리지 않습니다.

## 아이트래킹 앱
시선 화면과 캘리브레이션 창을 한 창에서 씁니다. 준비물과 주의할 점은 아래 캘리브레이션 창과 같습니다.

```bash
source scripts/ros_env.sh local 4     # 로봇을 unicast로 켰으면 unicast 4
ros2 launch cobot2_gaze app.launch.py data_dir:=<시선 자료 폴더> python:=<가상환경>/bin/python
```

- '시작'을 누르고 로봇도 움직일지 고르면 시선이 작업 공간 그림 위에 원뿔로 나옵니다. 스페이스나 '여기 확인하기'로 본 곳을 확인합니다.
- 캘리브레이션, 빈 곳 더 찍기, 보는 사람 고르기, 점수표는 오른쪽 위 '설정'에 있습니다. 점수표의 숫자는 어림값입니다.
- 로봇이 움직이는 동안에는 아무 키나 누르면 멈춥니다. 앱이 꺼지면 시선 노드와 스캔 노드가 로봇을 멈춥니다. **비상정지를 대신하지 않습니다.**
- 배경 그림은 스캔할 때 함께 만들어집니다. 예전 스캔은 `python3 -m cobot2_gaze.scene_picture <스캔 폴더>`로 만듭니다. 사람이 찍혔을 수 있으니 남에게 보이기 전에 확인합니다.
- 정확도 검사(`T`)와 손 조절 키는 앱에서 받지 않습니다. 아래 '실행'의 시선 창을 쓰세요.

## 캘리브레이션 창
작업 실행기와 손목 카메라를 켠 뒤 실행합니다. **로봇이 움직이므로 비상정지를 손에 듭니다.** 창에서 고르고, 확인 창을 모두 체크해야 움직입니다.

```bash
source scripts/ros_env.sh local 4
ros2 launch cobot2_gaze calibration.launch.py data_dir:=<시선 자료 폴더> python:=<가상환경>/bin/python
```

| 항목 | 하는 일 | 다시 할 때 |
| :--- | :--- | :--- |
| 테이블, 벽 | 로봇이 돌며 찍어 위에서 본 그림을 만듦. 테이블이 비어 있었으면 전선 위치도 기억 | 테이블, 벽, 로봇, 전선을 옮김 |
| 웹캠 위치 | 사람 얼굴이 웹캠과 로봇 카메라에 함께 보이게 찍어 웹캠 위치 계산. 사진에서 맞는지 확인 | 웹캠을 옮김 |
| 시선 | 렌즈를 네 자리에서 보고 사람마다 보정 | 사람이나 안경이 바뀜, 웹캠 위치를 다시 잼 |

- 정지(`Esc`)하거나 창이 사라지면 그 자리에 멈춥니다. 돌아가려면 '시작 자세로 복귀'를 누릅니다.
- 지나갈 자세, 속도, 막을 곳은 `config/scan.yaml`에 있습니다. 새 물건과 사람은 피하지 못합니다.
- 음성 노드가 켜져 있으면 "헬로 로키"로 '실시간 보기'를 켤 수 있습니다. 로봇을 움직일지는 화면에서 고릅니다.

### 빈 곳 더 찍기
스캔에서 못 본 곳을 로봇이 스스로 찾아가 찍습니다. 20분 안에 한 스캔이 있어야 하고, 시작 자세에서 시작합니다. 창의 '빈 곳 더 찍기'를 누르거나 아래처럼 시킵니다.

```bash
ros2 action send_goal /cobot2/run_scan cobot2_msgs/action/RunScan "{job: 5}" --feedback   # 계산만, 로봇 안 움직임
ros2 action send_goal /cobot2/run_scan cobot2_msgs/action/RunScan "{job: 6}" --feedback   # 로봇이 움직임
```

- 깊이 사진으로 빈 것을 확인한 곳으로만 지나갑니다. 본 적 없는 곳은 막힌 곳으로 봅니다.
- 한 장 찍을 때마다 새로 본 것을 더해 다음 자리를 다시 정합니다. 가는 길에 새 물건이 보이면 멈추고, 찍고, 길을 다시 찾습니다.
- 카메라가 보지 않는 쪽에서 들어오는 사람은 알아채지 못합니다. **비상정지를 손에 들고 지켜봅니다.**
- 사진은 새 폴더(`<시각>_gaps`)에 저장하고, 원래 스캔은 바꾸지 않습니다. 장수, 시간, 지킬 간격은 `config/scan.yaml`의 `gaps`에 있습니다.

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

### 조절과 정확도 검사
| 키 | 하는 일 |
| :--- | :--- |
| `T` | 정확도 검사: 테이블에 그린 점을 순서대로 보기. 결과는 `results/gaze_table_test/` (점을 그린 뒤 테이블을 다시 스캔해야 함) |
| 방향키, `0` | 시선을 0.5도씩 옮기기, 되돌리기 |
| `S` / `Y`, `P` | 부드럽게 켜고 끄기 / 좌우, 위아래 뒤집기 |

```bash
<가상환경>/bin/python -m cobot2_gaze.collect --data-dir <시선 자료 폴더>     # 학습 자료 모으기 (얼굴 사진은 이 PC에만 저장, 로봇 안 움직임)
python3 -m cobot2_gaze.daily_report --data-dir <시선 자료 폴더>             # 오늘 기록으로 성적표 만들기
```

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
- 음성 창: 위 줄에 `window:=true`를 붙이거나 `ros2 run cobot2_hmi voice_window`. 말한 문장은 이 PC의 `~/.local/share/cobot2/voice`에만 남습니다.
- 마이크 없이 시험: `gaze_dialog:=true`로 켠 음성 노드에 `/voice/submit_utterance`로 문장을 넣습니다.
- 안내 문장을 바꾸면 `ros2 run cobot2_orchestrator make_speech <Supertonic 3 모델 폴더> <안내 음성 폴더>`로 다시 만듭니다. AI 목소리임을 숨기면 안 됩니다(OpenRAIL-M).

기존 시선 프로그램과 함께 켜지 마세요. 웹캠을 함께 쓸 수 없고 같은 토픽에 둘이 보내게 됩니다.
