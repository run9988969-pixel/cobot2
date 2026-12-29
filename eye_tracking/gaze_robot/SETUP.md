# 다른 PC에 설치하기

이 폴더(`eye_tracking/gaze_robot`)만으로 시선 프로그램을 쓰기 위한 준비입니다. 버전은 지금 쓰는 PC(RTX 4060 Laptop 8GB)의 것이고, 모델 파일 주소는 2026-12-29에 확인했습니다. **새 PC에서 처음부터 설치해 본 적은 아직 없습니다.**

## 1. 장비와 기본 환경
- Ubuntu 24.04, ROS 2 Jazzy, Python 3.12, NVIDIA 그래픽카드
- 웹캠 Logitech C270 (프로그램이 이름으로 찾음)
- 두산 M0609 + RG2 (TCP 이름 `GripperDA_v2`), 손목 RealSense D435i

```bash
sudo apt install python3-venv python3-pyqt5 fonts-noto-cjk ros-jazzy-realsense2-camera ros-jazzy-cv-bridge ros-jazzy-image-transport-plugins ros-jazzy-rmw-cyclonedds-cpp
```

## 2. 코드 받기
```bash
git clone -b feat/gaze-only --single-branch https://github.com/run9988969-pixel/cobot2.git ~/cobot2_gaze
cd ~/cobot2_gaze/eye_tracking/gaze_robot
```

아래 3, 4번은 모두 이 폴더 안에서 합니다.

## 3. 가상환경
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
git clone https://github.com/ut-vision/UniGaze third_party/UniGaze
git -C third_party/UniGaze checkout 9c240fbe
.venv/bin/pip install --no-deps -e third_party/UniGaze/unigaze_easy
```

`--no-deps`를 빼면 UniGaze가 예전 `timm 0.3.2`를 요구해 버전이 바뀝니다. 지금 쓰는 PC에서는 `timm 1.0.32`로 동작합니다.

```bash
python3 -m venv --system-site-packages .venv-map
.venv-map/bin/pip install -r requirements-map.txt
```

## 4. 모델 파일
```bash
mkdir -p models/face_geometry scans ~/yolo_world_test
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
curl -L -o models/face_geometry/canonical_face_model.obj https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj
curl -L -o ~/yolo_world_test/sam2.1_b.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_b.pt
```

- SAM 2 모델을 다른 곳에 두면 `SAM2_MODEL` 환경 변수로 위치를 알려 줍니다.
- 시선 모델(UniGaze-B, 약 330MB)은 처음 실행할 때 자동으로 받습니다. 비상업용 라이선스입니다.

## 5. 로봇 쪽
- `~/cobot2_ws`: `doosan-robot2`, `onrobot-ros2`, `m0609_rg2_bringup`을 빌드합니다.
- `~/co_op_2_ws/cobot2`: 이 저장소의 `feat/robot-tasks-share` 브랜치를 받아 빌드합니다. 팀 메시지 `cobot2_msgs`를 **이 위치**에서 찾습니다. 자세한 순서는 그 브랜치의 `docs/team_setup_guide.md`에 있습니다.
- `~/cobot2_ws/src/cobot2/robot_control/resource/T_gripper2camera.npy`: 손목 카메라 값. 이 저장소에 없으므로 원래 PC에서 복사합니다. 촬영할 때 씁니다.
- 모든 터미널에서 `ROS_DOMAIN_ID`와 `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`를 팀과 같게 합니다.

## 6. 처음 켤 때
1. `python3 robot_scan/robot_look.py --check` : 가는 길 계산만, 로봇은 안 움직임
2. `python3 robot_scan/calib_ui.py` 창에서 테이블 촬영, 벽 촬영, 웹캠 위치, 시선 순서로 진행 (**촬영 때 로봇이 움직임**)

촬영 결과, 웹캠 위치, 시선 보정은 복사하지 말고 새로 합니다. 시선 보정은 사람마다 합니다. 로봇, 책상, 손목 카메라가 그대로면 이 폴더의 로봇 자세와 손목 카메라 값은 그대로 씁니다.

## 7. 다른 프로그램과 연결
| 토픽 (`std_msgs/String`, JSON) | 내용 |
|---|---|
| `/gaze/confirmed` | 확인한 물건의 `point` [x, y, z], 로봇 기준 mm. 한 번 |
| `/gaze/confirmed_pixel` | 같은 곳의 지금 로봇 카메라 픽셀 `u`, `v`. 확인 뒤 60초 동안 1초에 5번 |

`confirmed_pixel`은 `in_view`가 true, `arm_moving`이 false, `problem`이 비어 있을 때만 쓰세요. 이 프로그램도 카메라를 옮기려고 로봇을 직접 움직이므로, 팔이 멈춘 뒤에 다른 로봇 작업을 보내야 합니다. 음성, 시선, 로봇을 이어 주는 프로그램은 아직 없습니다.
