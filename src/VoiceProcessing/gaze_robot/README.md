# gaze_robot: 캘리브레이션 (gaze_test 움직임)

바라본 물건을 로봇의 손목 카메라로 다시 보고, 번호로 골라 확인하는 프로그램입니다. **이 폴더에 필요한 코드가 모두 들어 있습니다.** 다른 PC에 설치하는 방법은 [SETUP.md](SETUP.md)에 있습니다.

`feat/robot-scan` 브랜치의 `robot_scan`을 복사해서 로봇의 대기 자세와 움직임, 물건 고르는 화면을 `feat/gaze-select`의 `gaze_select`와 같게 만든 것입니다.

> **실제 로봇이 움직입니다.** 비상정지를 손에 들고 쓰세요. 원본 캘리브레이션, `gaze_select`, 다른 로봇 프로그램과 동시에 켜지 마세요.

## 원본과 다른 점
| | 원본 `robot_scan` | `gaze_robot` |
|---|---|---|
| 대기 자세 | 시작한 자리 | `[0, -5, 60, 0, 125, 0]` (위로 올라간 자세) |
| 보러 가는 곳 | 테이블, 벽 | 아래, 옆 벽, 앞 서랍 |
| 도착한 뒤 | 바로 사진 | 본 곳을 화면 가운데로 맞추고 사진 (안전할 때만) |
| 후보 | SAM 2 물건, 스캔 물체, 시선이 닿은 곳 | SAM 2가 나눈 물건만 (시선과 가까운 순, 최대 9개) |
| 잘린 물건 | - | 물어본 뒤 카메라를 옮겨 다시 찍기 |

팔 전체의 충돌 검사, 힘 감시, 아무 키나 누르면 멈추는 기능은 원본 것을 그대로 씁니다.

## 준비
가상환경, 모델 파일, 로봇 패키지는 [SETUP.md](SETUP.md)를 따라 준비합니다.

- `robot_scan/surfaces.npz`, `around.npz`(카메라로 본 방의 모양)와 `results/`(사람별 보정)는 저장소에 없고, 쓰면서 만들어집니다. 처음에는 방의 모양을 모르므로 로봇이 갈 길이 비었는지 직접 보세요.
- 로봇 자세(`robot_scan/moves.py`), 손목 카메라 값(`T_tcp_camera_refined.npy`), `workspace.json`은 우리 로봇과 방에 맞춘 값입니다. 다른 곳에서는 고쳐야 합니다.

카메라는 이렇게 켭니다.

```bash
ros2 run realsense2_camera realsense2_camera_node --ros-args -r __ns:=/ -r __node:=camera -p enable_color:=true -p enable_depth:=true -p depth_module.depth_profile:=848x480x30 -p rgb_camera.color_profile:=1280x720x30 -p align_depth.enable:=true -p enable_rgbd:=false -p enable_sync:=true -p pointcloud.enable:=false -p enable_accel:=false -p enable_gyro:=false -p initial_reset:=true
```

## 실행
```bash
python3 robot_scan/calib_ui.py            # 보정과 실시간 보기 창
python3 robot_scan/robot_look.py --check  # 가는 길이 안전한지 계산만 (로봇은 안 움직임)
```

실시간 보기에서 "로봇 움직임"을 고르면:

| 키 | 하는 일 |
|---|---|
| 스페이스 | 대기 자세가 아니면 대기 자세로, 대기 자세면 지금 보는 곳으로 이동 |
| 이동 중 아무 키 | 정지 |
| 숫자 / 클릭 | 그 번호의 물건 / 직접 고르기 |
| 스페이스, Y | 맞음 |
| 방향키 | 카메라를 4 cm 옮겨 다시 찍기 (**로봇이 움직임**) |
| N, Esc | 고르지 않고 대기 자세로 |
| Q / Esc (실시간 보기) | 준비자세로 보내고 닫기 / 그대로 닫기 |

확인한 물건은 `/gaze/confirmed`로 나갑니다. 화면 끝에서 잘린 채 확인한 물건은 내보내지 않습니다. 집는 동작은 없습니다.

## 파일
- `robot_scan/moves.py`: 자세, 이동 거리, 안전 규칙
- `robot_scan/robot_look.py`: 실제 이동, 정지, 사진
- `robot_scan/direction.py`: 아래, 옆 벽, 앞 서랍 중 어디를 봤는지
- `robot_scan/gaze_confirm.py`, `gaze_sam.py`: 물건 나누기와 고르는 화면
- 나머지는 원본과 같거나 문구만 다릅니다. 자세한 설명은 `feat/robot-scan` 브랜치의 `eye_tracking/robot_scan/README.md`에 있습니다.

## 확인한 것 (2026-12-29)
- 실제 로봇: 앞 서랍 보기, 방향키, 돌아오기, 준비자세. 촬영 4번 동안 카메라가 죽지 않음
- 가짜 로봇만: 옆 벽, 아래, 잘린 물건 다시 찍기, 이동 중 정지, 길 막힘, 렌즈 보정
