# gaze_select: 바라본 물건 고르기

물건을 바라보고 Space를 누르면 로봇 손목 카메라가 그쪽으로 가서 사진을 찍고, 바라본 물건을 골라 "이거 맞나요?"라고 묻습니다. 맞다고 답하면 물건의 위치를 `/gazed_object` 토픽으로 보냅니다.

- 물건 이름을 쓰지 않고 SAM 2로 모양만 나누므로, 학습하지 않은 물건도 고를 수 있습니다.
- 물건을 집거나 누르는 동작은 들어 있지 않습니다.

> **실제 로봇이 움직입니다.** 비상정지 버튼에 손을 두고 실행하세요. 길에 있는 물건은 카메라로 본 것만 알고, 사람은 피하지 못합니다. 이동 중에는 Space와 방향키가 아닌 키(예: Enter)로 멈춥니다.

## `robot_scan`과의 관계

`feat/robot-scan` 브랜치의 `eye_tracking/robot_scan`과 목적이 비슷하지만 방식이 다른 별도 프로그램입니다.

| | `gaze_select` (이 폴더) | `robot_scan` |
|---|---|---|
| 시작 전 준비 | 로봇 자세 4곳에서 렌즈 바라보기 | 테이블과 벽 스캔, 구멍과 스티커 바라보기 |
| 후보 찾기 | 그 자리에서 찍은 사진을 SAM 2로 나누기 | 스캔한 지도의 물체, 스티커, 구멍 |
| 결과 토픽 | `/gazed_object` | `/gaze/confirmed` |

**두 프로그램 모두 로봇을 움직이므로 동시에 켜지 마세요.** HMI나 태스크 실행기처럼 로봇을 움직이는 다른 프로그램도 마찬가지입니다.

## 준비

1. ROS 2 Jazzy, 두산 로봇 브링업(`dsr_msgs2`), RealSense(`/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`)
2. 시스템 파이썬에 `ultralytics`, `opencv-python`, `scipy`, `Pillow`
3. 시선 모델 UniGaze-B: `eye_tracking/`의 `adapters_gpu.py`와 그 설치 환경 (`feat/eye-tracking` 브랜치)
4. SAM 2 모델 파일 `sam2.1_b.pt`: 아래 "SAM 2 모델 받기"의 명령으로 받기
5. 웹캠 (시험에는 Logitech C270 사용)
6. **`gaze_config.py`에서 파일 위치, 웹캠 이름, 화각, TCP 이름을 자기 PC에 맞게 고치기.** 손목 카메라 보정값은 C-4조 로봇의 것이므로 다른 로봇이면 새로 구하기

### SAM 2 모델 받기

162 MB라서 GitHub의 파일 크기 제한(100 MB)을 넘어 저장소에는 넣지 못했습니다. 따로 학습한 모델이 아니라 Ultralytics가 배포하는 파일 그대로이므로, 아래 명령으로 같은 파일을 받을 수 있습니다.

```bash
mkdir -p ~/yolo_world_test
wget -O ~/yolo_world_test/sam2.1_b.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_b.pt
```

다른 폴더에 두려면 `gaze_config.py`의 `SAM2_MODEL`을 그 위치로 고치세요.

로봇 자세(`record_poses.py`의 `POSES`, `follow_surface.py`의 `VIEWS`)는 C-4조 작업대에서 잰 값입니다. 로봇, 작업대, 벽의 위치가 다르면 그대로 쓰지 말고 다시 재야 합니다. 이동만 확인하려면 `python3 record_poses.py --lap`을 쓰세요.

그래픽 메모리는 시선 모델과 SAM 2를 함께 켰을 때 약 5 GB를 씁니다.

## 실행

```bash
source /opt/ros/jazzy/setup.bash
source ~/cobot2_ws/install/setup.bash
python3 follow_surface.py --user P02 --learn-shift   # 처음 쓰는 사람
python3 follow_surface.py --user P02                 # 두 번째부터
```

| 옵션 | 기능 |
|---|---|
| `--learn-shift` | 확인한 물건 6개 이상으로 개인 치우침을 재서 `shift.json`에 저장 |
| `--skip-calib` | 마지막 보정을 다시 사용 (웹캠과 자리가 그대로일 때만) |
| `--click` | SAM 2 없이 본 곳을 직접 클릭해 오차 재기 |
| `--all-poses` | 렌즈를 4곳이 아니라 9곳에서 보기 |
| `--no-learn` | 확인한 물건을 보정에 쓰지 않기 |
| `--spots` | 위치를 재 둔 곳도 보고 시작하기. `[{"name", "place": [x, y, z], "picture"}]` 형식의 `spots.json`이 있어야 함 |
| `--speed 10` | 관절 속도 (도/초, 5~30) |

이름에는 실명 대신 `P01` 같은 번호를 쓰세요.

## 순서와 키

1. 로봇이 4곳을 돌고, 자세마다 카메라 렌즈를 바라봅니다.
2. 물건을 보며 Space를 누르고 소리가 날 때까지 계속 봅니다 (2초).
3. 로봇이 벽, 서랍, 바닥 중 본 쪽으로 갑니다.
4. 시선과 가장 가까운 물건이 1번으로 표시됩니다.

| 키 | 하는 일 |
|---|---|
| `Y` | 맞음 |
| 화살표 | 그쪽 옆 물건으로 옮기기 |
| 숫자 | 그 번호의 물건으로 옮기기 |
| `C` | 번호가 없는 물건을 직접 클릭하기 |
| `N` | 화면에 없음 |

고른 물건이 화면 끝에서 잘려 있으면, Space로 확인받고 카메라를 옮겨 다시 찍습니다.

## 토픽 `/gazed_object`

`std_msgs/String` 안에 JSON으로 보냅니다. 마지막 값을 보관하므로 받는 쪽은 QoS를 `transient_local`로 하면 나중에 켜도 받습니다.

```json
{"selected": true, "id": "20261229_112018_P01_07", "stamp": 1798511971.4, "view": "아래", "how": "yes",
 "base_mm": [501.1, 151.0, 113.3], "camera_distance_mm": 450, "depth_filled": 0.99}
```

| 필드 | 내용 |
|---|---|
| `selected` | 고른 물건이 있으면 `true`. 새로 바라보거나 `N`을 누르거나 프로그램이 끝나면 `false`와 `reason` |
| `base_mm` | `base_link` 기준 X, Y, Z (mm). **카메라에 보인 면의 가운데이며 집는 점이 아님** |
| `how` | `yes` = 확인한 물건, `click` = 직접 클릭 |
| `camera_distance_mm`, `depth_filled` | 카메라에서 물건까지 거리, 물건 안에서 깊이가 재진 비율 |

> **이 위치로 집거나 누르기 전에 실제 로봇에서 자로 확인하세요.** 손목 카메라 보정값을 다듬은 값으로 바꾼 뒤의 실제 로봇 시험은 아직 하지 않았습니다 (아래 "손목 카메라 보정값").

카메라에서 25 cm~1 m 밖이거나, 깊이가 60%도 안 재졌거나, 다시 찍어도 잘려 있으면 위치 대신 `reason`을 보냅니다.
아직 `cobot2_msgs/GraspTarget`과 연결되어 있지 않습니다. `/selected_object`와 이름을 다르게 한 것은 `pick_lift.py`가 바로 집으려고 하지 않게 하기 위해서입니다.

```bash
ros2 topic echo /gazed_object std_msgs/msg/String --full-length
```

## 시험 결과 (2026-12-29, 실제 로봇, 한 사람)

| 항목 | 결과 |
|---|---|
| 확인한 물건 중 처음부터 맞은 것 | 26개 중 20개 (나머지 6개는 옮겨서 맞음) |
| 본 방향(벽, 서랍, 바닥) | 11번 모두 맞음 |
| 시험별 평균 시선 오차 | 1.9~4.5° (4.5°는 2번만 본 시험) |

물건 결과는 네 번의 시험을 합친 것이고, 앞의 두 번은 방향 고르는 방식이 지금과 달랐습니다.

위 숫자는 이전 손목 카메라 보정값(팀 파일)으로 시험한 결과입니다.

### 손목 카메라 보정값

팀 파일 `T_gripper2camera.npy` 대신, 여러 자세에서 찍은 스캔 사진이 서로 가장 잘 겹치도록 다듬은 `T_tcp_camera_refined.npy`를 씁니다. 카메라 위치가 공구 축 방향으로 약 50 mm, 각도가 3.4° 다릅니다. 저장된 시험 기록을 두 값으로 다시 계산한 결과입니다.

| 항목 | 팀 파일 | 다듬은 값 |
|---|---|---|
| 테이블 높이 (0 근처여야 함) | 약 50 mm | 약 -1 mm |
| 평균 시선 오차 (45번) | 2.3° | 1.8° |
| 처음부터 맞은 물건 (26개) | 20개 | 20개 |

팀 파일로 만든 `surfaces.npz`, `around.npz`, `shift.json`, `spots.json`이 있다면 함께 쓰지 말고 새로 만들어야 합니다.

### 아직 확인하지 못한 것과 한계

- 손목 카메라 보정값을 바꾼 뒤에는 저장된 사진과 가짜 로봇으로만 확인했습니다.
- 잘린 물건 다시 찍기는 **가짜 로봇에서만** 시험했습니다.
- 다른 사람, 다른 PC에서는 시험하지 않았습니다.
- 그리퍼에 가려진 물건은 위치가 조금 어긋날 수 있습니다.
- 화면 끝에서 잘렸고 보이는 부분이 100 mm를 넘는 물건과, 바탕과 색이 비슷한 물건에는 번호가 붙지 않습니다.

## 파일

| 파일 | 역할 |
|---|---|
| `follow_surface.py` | **실행하는 프로그램.** 보정, 이동, 물건 고르기 |
| `gaze_config.py` | PC와 환경에 맞춰 바꾸는 값 |
| `T_tcp_camera_refined.npy` | 손목 카메라 보정값 (TCP 기준 4x4, mm) |
| `direction.py` | 벽, 서랍, 바닥 중 본 쪽 고르기 |
| `objects.py` | SAM 2 조각에서 물건만 골라 번호 붙이기 |
| `target_topic.py` | `/gazed_object`로 보내기 |
| `calib.py`, `arm.py` | 시선 보정 계산, 팔이 지나갈 길 계산 |
| `gaze_worker.py`, `sam_worker.py` | 시선 모델, SAM 2 실행 (자동으로 켜짐) |
| `record_poses.py`, `record_lens.py`, `score_lens.py` | 렌즈를 바라보는 녹화와 채점 |

## 개인정보

`recordings/`와 `follow/`에는 얼굴과 주변 사람 사진이, `shift.json`에는 개인 시선 보정값이 저장됩니다. `.gitignore`로 막아 두었으니 저장소에 올리지 마세요.
