# cobot2_gaze

웹캠으로 사람이 보는 곳을 계산하고, 확정한 물건의 위치를 `/cobot2/gaze_selection`으로 보냅니다. **로봇을 움직이지 않습니다.**

| 노드 | 하는 일 | 보내는 것 |
| :--- | :--- | :--- |
| `gaze_node` | 웹캠 시선 계산, 물건 번호로 확인 | `/cobot2/gaze_selection` |
| `table_scene_node` | 손목 카메라로 테이블 물체 찾기 | `/cobot2/scene_state`, `/cobot2/table_view/compressed` |

## 준비물
- 로봇 브링업(`/tf`), 손목 RealSense(압축 컬러, 정렬 깊이), 웹캠(C270)
- SAM 2 서버: `cobot2_perception`의 `segment_action_server_node` (`backend:=sam2`)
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

기존 시선 프로그램과 함께 켜지 마세요. 웹캠을 함께 쓸 수 없고 같은 토픽에 둘이 보내게 됩니다.
