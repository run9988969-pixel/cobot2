# cobot2 (협동2)
1
로봇 카메라 화면에서 물체를 찾고, 두산 M0609 로봇과 OnRobot RG2 그리퍼로 집어 올리는 코드입니다.

| 파일 | 하는 일 | 로봇이 움직이나 |
|---|---|---|
| `live_click.py` | 카메라 화면에서 클릭한 물체의 이름을 찾고 계속 따라감 | 아니요 |
| `live_object.py` | 클릭한 물체에서 가장 잡기 좋은 점을 골라 `/selected_object` 토픽으로 보냄 | 아니요 |
| `pick_lift.py` | 선택된 물체를 집어 올렸다가 제자리에 내려놓음 | **예** |
| `live_grasp.py` | 잡는 점을 정하는 세 방식을 화면에서 비교 | 아니요 |
| `fps_yolo.py`, `fps_sam2.py` | YOLO-World, SAM 2의 속도를 각각 재기 | 아니요 |

![시스템 구조도](docs/module_architecture.png)

자세한 구조, 동작 흐름도, 잡는 점을 고르는 기준은 [docs/architecture.md](docs/architecture.md)에 있습니다.

### 파일 구성

직접 실행하는 파일이 아래 파일들을 `import`해서 씁니다. (`live_click.py`는 혼자 동작합니다.)

| 종류 | 파일 | 역할 |
|---|---|---|
| 설정 | `config.py` | 토픽 이름, 높이·폭 기준, 배점, 로봇 속도. **값은 여기에서만 바꿈** |
| 노드 | `camera_node.py` | 카메라 토픽 받기, 결과 보내기 |
| 연산 | `recognizer.py` | 이름과 모양 찾기 (YOLO + SAM 2) |
| 연산 | `measurer.py` | 작업대, 높이, 폭 재기 |
| 연산 | `grasp_select.py` | 후보를 모아 최종 점 고르기 |
| 연산 | `pca_2d/`, `grconvnet.py` | PCA 후보, Cornell 모델 구조 |
| 화면 | `view.py` | 그리기, 저장 |

`live_click.py`는 물체 인식만 따로 시험해 보는 프로그램이라, 로봇으로 집을 때는 필요하지 않습니다.

## 환경

- Ubuntu 24.04, ROS 2 Jazzy, Python 3.12
- Intel RealSense 카메라 (ROS 2 토픽으로 영상 수신)
- 두산 M0609 + ROS 2 드라이버(`dsr_msgs2`), OnRobot RG2 (`pick_lift.py`만)
- 확인한 패키지 버전: `ultralytics 8.4.254`, `torch 2.16.0`, `opencv-python 4.11.0.86`, `numpy 1.26.4`, `scipy 1.11.4`, `pymodbus 3.6.9`

---

## 1. live_click.py

물체를 마우스로 클릭하면 이름과 모양을 찾고, 다음 화면에서도 같은 물체를 계속 따라갑니다.

### 동작 순서

1. **YOLO-World**가 `TARGETS`에 적은 이름의 물체를 찾습니다.
2. **YOLOE**가 목록에 없는 물체까지 추가로 찾습니다.
3. 클릭한 점이 들어 있는 상자를 작은 것부터 최대 4개 확인합니다.
4. **SAM 2**가 물체의 모양을 구하고 기억해, 새 화면에서 다시 찾습니다.
5. 맞는 이름이 없으면 `?`로 표시하고 모양만 따라갑니다.

### 준비

아래 모델 파일 3개를 코드와 같은 폴더에 둡니다. `live_object.py`도 같은 파일을 사용합니다. 용량이 커서 저장소에는 넣지 않았습니다. 잡는 점을 고르는 `grconvnet_cornell.pt`(약 7 MB)는 저장소에 들어 있습니다.

- `yolov8s-worldv2.pt`
- `yoloe-11l-seg-pf.pt`
- `sam2.1_b.pt`

### 실행

카메라 노드를 먼저 켠 뒤 실행합니다.

```bash
source /opt/ros/jazzy/setup.bash
python3 live_click.py
```

| 조작 | 기능 |
|---|---|
| 왼쪽 클릭 | 물체 고르기 |
| `r` | 고르기 취소 |
| `s` | 화면을 `results/` 폴더에 저장 |
| `q` / `Esc` | 끝내기 |

### 설정값

| 이름 | 기본값 | 의미 |
|---|---|---|
| `TOPIC` | `/camera/color/image_raw` | 카메라 토픽 |
| `TARGETS` | hammer, wrench, apple 등 | 먼저 찾을 물체 이름 (영어) |
| `WORLD_CONF` | 0.15 | YOLO-World 확신 기준 |
| `ALL_CONF` | 0.25 | YOLOE 확신 기준 |
| `SAM_SIZE` | 1024 | 느리면 640으로 줄임 (작은 물체에 약해짐) |

---

## 2. live_object.py

`live_click.py`의 기능에 **깊이 카메라 측정**을 더한 프로그램입니다. 고른 물체의 3D 위치와 크기를 계속 재서 토픽으로 보냅니다.

### 동작 순서

1. 같은 순간의 컬러 사진과 깊이 사진을 받습니다.
2. 클릭한 물체를 찾아 따라갑니다. `TARGETS`에 적은 이름을 먼저 확인합니다.
3. 깊이 사진에서 가장 넓은 평면을 찾아 **작업대**로 봅니다.
4. 작업대를 기준으로 물체의 높이와 위치를 잽니다.
5. 세 방식(현재 방식, PCA, GR-ConvNet Cornell)의 후보를 모아 못 잡는 곳을 빼고, 점수가 가장 높은 **최종 점**을 고릅니다.
6. 최종 점을 `/selected_object` 토픽으로 보냅니다. 잡을 곳이 없으면 위치 대신 이유를 보냅니다.

### 실행

```bash
source /opt/ros/jazzy/setup.bash
python3 live_object.py
```

조작 방법은 `live_click.py`와 같습니다. `s`를 누르면 사진과 함께 측정값이 `results/objects.csv`에 저장됩니다.

화면의 **노란 점이 로봇에 보내는 최종 점**입니다. 빨간 선은 기존 방식의 결과로, 비교용이며 보내지 않습니다. `H`는 높이, `W`는 폭(mm)입니다. `no depth`가 나오면 거리를 재지 못한 것입니다.

### 필요한 카메라 토픽

- `/camera/color/image_raw/compressed`
- `/camera/aligned_depth_to_color/image_raw/compressedDepth` (컬러에 맞춘 깊이)
- `/camera/color/camera_info`

통신량을 줄이려고 압축 영상을 받습니다. 카메라를 켠 PC에 `image_transport_plugins`가 있어야 압축 토픽이 나옵니다.
깊이는 반드시 `compressedDepth`를 사용합니다. 이름이 비슷한 `/compressed`는 JPEG이라 거리값이 망가집니다.

### 설정값 (`config.py`)

| 이름 | 기본값 | 의미 |
|---|---|---|
| `USE_COMPRESSED` | True | True면 압축 영상, False면 원본(raw) 영상 받기 |
| `TARGETS` | pineapple, kiwi, hammer 등 | 먼저 찾을 물체 이름 (영어) |
| `WORLD_CONF`, `ALL_CONF` | 0.15, 0.25 | YOLO-World, YOLOE 확신 기준 |
| `SAM_SIZE` | 1024 | 느리면 640으로 줄임 |
| `ROTATE` | True | False면 기존 방식(빨강)에서 방향을 돌려 보지 않음 |
| `MIN_HEIGHT` | 12 | 이보다 낮으면 집지 않음 (mm) |
| `MIN_WIDTH`, `MAX_WIDTH` | 5, 95 | 잡을 수 있는 폭의 범위 (mm) |
| `MAX_BLOCK` | 5 | 손가락 자리에 허용하는 장애물 높이 (mm) |
| `WEIGHTS` | 40, 25, 25, 10 | 무게중심, 나란한 면, Cornell, 가장자리 배점 |
| `KEEP` | 10 | 새 후보가 이만큼 더 높을 때만 최종 점을 바꿈 |

`MIN_HEIGHT`, `MIN_WIDTH`, `MAX_WIDTH`, `MAX_BLOCK`은 `pick_lift.py`도 함께 씁니다.

---

## 3. pick_lift.py

선택된 물체의 위치를 로봇 좌표로 바꾸고, 안전 검사를 통과하면 집어 올립니다.

> ⚠️ **실제 로봇이 움직입니다.** 주변을 비우고 비상정지 버튼을 잡은 상태에서 실행하세요.
> 기본값은 `ASK = False`라서 **단계마다 묻지 않고 끝까지 진행합니다.** 처음에는 `config.py`에서 `ASK = True`로 바꾸세요.
>
> 최종 점(노랑)으로 집는 것은 **아직 실제 로봇으로 시험하지 않았습니다.** 녹화 장면과 가짜 로봇으로만 확인했습니다.

### 동작 순서

1. 로봇 상태, TCP 이름, 자동 모드, 다른 로봇 프로그램이 켜져 있는지 확인
2. 물체 위치를 8번 재서 흔들리지 않는지 확인
3. 카메라 좌표를 로봇 베이스 좌표로 변환하고 이동 위치 계산
4. 그리퍼를 열고 물체 위로 이동
5. 천천히 내려가 잡고, 잡혔는지 확인
6. 들어 올린 뒤 제자리에 내려놓기

### 준비

- 두산 로봇 드라이버 실행 (서비스 이름이 `/dsr01/dsr_controller2/`로 시작)
- `robot_control` 패키지의 그리퍼 코드(`robot_control.onrobot`). 이 저장소에는 없습니다.
- 카메라-그리퍼 보정 파일 `T_gripper2camera.npy` (**자기 로봇에서 직접 보정한 값**)
- `live_object.py`를 켜고 집을 물체를 클릭해 둔 상태
- 로봇에 TCP `GripperDA_v2` 설정, 그리퍼는 수직 아래 방향

### 실행

ROS 2와 로봇 작업 공간을 `source`한 터미널에서 실행합니다.

```bash
python3 pick_lift.py --floor   # 현재 TCP 높이 읽기 (움직이지 않음)
python3 pick_lift.py --check   # 위치 계산과 검사만 (움직이지 않음)
python3 pick_lift.py           # 실제로 집기 (로봇이 움직임)
```

반드시 `--check`로 계산된 위치를 확인한 뒤 실제로 실행하세요.

### 받는 데이터

`/selected_object` (`std_msgs/String`, JSON)

| 항목 | 의미 |
|---|---|
| `name` | 물체 이름 |
| `stamp` | 촬영 시각 (초) |
| `visible` | 지금 보이는지 |
| `confidence`, `box` | 확신 정도 (0~1), 화면 속 상자 (픽셀) |
| `grasp_ok` | 잡을 곳이 있는지. `false`면 `pick_lift.py`가 집지 않고 멈춤 |
| `reason` | 잡을 곳이 없는 이유 (`grasp_ok`가 `false`일 때만) |
| `camera_mm` | 카메라 기준 잡을 위치 [x, y, z] (mm) |
| `distance_mm` | 카메라에서 물체까지의 거리 (mm) |
| `height_mm`, `width_mm` | 물체 높이, 잡을 폭 (mm) |
| `side_mm` | 손가락이 내려갈 자리의 장애물 높이 (mm) |
| `angle_deg` | 그리퍼를 돌릴 각도 |
| `score`, `from` | 최종 점의 점수와 후보를 낸 방식 |

`camera_mm`부터 아래 항목은 `grasp_ok`가 `true`일 때만 들어 있습니다.

### 설정값 (`config.py`)

| 이름 | 기본값 | 의미 |
|---|---|---|
| `FLOOR_Z` | 99 | 작업대 높이 (mm). **환경마다 다시 재야 함** |
| `TCP_NAME` | `GripperDA_v2` | 로봇에 설정된 TCP 이름 |
| `CALIBRATION` | `~/cobot2_ws/...` | 보정 파일 경로 |
| `SPEED`, `SLOW` | 30, 10 | 이동 속도, 내려갈 때 속도 (mm/s) |
| `GRIP_DEPTH` | 75 | 물체 윗면에서 손가락이 내려가는 깊이 (mm) |
| `GRIP_FORCE` | 100 | 잡는 힘 (100 = 10 N) |
| `FLOOR_GAP` | 8 | 작업대에서 최소한 띄울 높이 (mm) |
| `MAX_PUSH` | 15 | 내려가다 이만큼 힘이 변하면 멈춤 (N) |
| `AREA_X`, `AREA_Y` | (200, 650), (-350, 350) | 물체를 집으러 가도 되는 범위 (mm) |

그리퍼 주소 `192.168.1.1:502`는 `pick()` 함수 안에 적혀 있습니다.

### 멈추는 경우

- 최종 점(노란 점)이 없을 때
- 물체 위치가 흔들리거나 최신 값이 오지 않을 때
- 물체가 너무 낮거나, 잡을 수 없는 폭이거나, 정한 범위 밖일 때
- 손가락이 내려갈 자리에 다른 물체가 있을 때
- 내려가다 무언가에 닿은 것으로 보일 때
- 로봇 상태가 이상하거나 이동이 너무 오래 걸릴 때

이 검사는 보조 수단이며 **비상정지 버튼을 대신하지 않습니다.**

---

## 4. 비교와 속도 측정

모두 화면에만 보여 주며 로봇에는 아무것도 보내지 않습니다. 정확한 속도를 재려면 `live_object.py`를 끄고 실행하세요.

```bash
python3 live_grasp.py   # 1 현재 방식, 2 PCA, 3 Cornell, 4 모두 보기
python3 fps_yolo.py     # YOLO-World만의 속도 (클릭하지 않아도 됨)
python3 fps_sam2.py     # SAM 2만의 속도 (물체를 클릭하면 시작)
```

## 출처

- `grconvnet.py`와 `grconvnet_cornell.pt`: [skumra/robotic-grasping](https://github.com/skumra/robotic-grasping) (BSD 3-Clause, [grconvnet_LICENSE.txt](grconvnet_LICENSE.txt)). 가중치는 원본 모델에서 값만 옮겨 저장한 것입니다.
- `pca_2d/`: 팀원이 정리한 `echo_trash`의 2D PCA 방식 ([설명](pca_2d/README.md))
