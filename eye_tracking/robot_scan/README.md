# robot_scan: 로봇 + RealSense 스캔 녹화

로봇이 움직이는 동안 **ROS 토픽 전부**와 **로봇 상태값**을 그대로 저장한다. 계산은 하지 않는다.
자세 보간, 시간 차이 보정, 3D 지도, 보정값 검증 같은 계산은 모두 나중에 이 데이터로 한다.
그래서 새 계산 방법을 시험할 때 다시 녹화할 필요가 없다.

**이 프로그램은 로봇에 이동 명령을 보내지 않는다.** 로봇은 팀원이 티치 펜던트나 별도 동작 프로그램으로
움직인다. 팀 README의 안전 수칙(비상정지 버튼, `--check` 먼저)을 따른다.

## 저장하는 것
| 내용 | 방법 |
|---|---|
| 모든 ROS 토픽: 컬러, 깊이(원본, 컬러 정렬), 적외선 2개, IMU, camera_info, tf, 로봇 드라이버가 내는 토픽 | `ros2 bag record --all-topics` (mcap) |
| 로봇 자세 | 드라이버가 내보내는 `/dsr01/joint_states`(100Hz)와 `/tf`가 bag에 같이 저장됨 |
| (선택) 로봇 읽기 전용 서비스(`/dsr01/.../get_*`) 응답 | `--poll-robot`을 줄 때만. **기본은 꺼짐** (아래 주의) |
| 표시(marker) | 녹화 중 글자 입력 + Enter → `/scan_log/marker`, `markers.jsonl` |
| 설정·환경 | `meta.json`: 실행 옵션, 컴퓨터, ROS_DOMAIN_ID, 시작·끝 시점의 토픽·서비스·노드 목록, 서비스별 실제 호출 속도와 지연, bag 정보 |
| 노드 파라미터 | `params/`: 카메라, 로봇 노드의 `ros2 param dump` |
| 손목 카메라 보정 파일 | `calib/`: `T_gripper2camera.npy` 복사본과 sha256 (파일이 있을 때만) |

- `move_*`처럼 `get_`으로 시작하지 않는 서비스는 호출하지 않는다.
- 서비스마다 요청은 한 번에 하나만 보낸다. 응답이 늦으면 다음 요청을 건너뛰어 드라이버에 요청이 쌓이지 않는다.
- **영상은 기본으로 압축본을 저장한다**(`--images compressed`). 원본 영상은 네트워크로 받으면 프레임이 빠지기 때문이다.
  - 컬러: `/camera/color/image_raw/compressed` (JPEG, 손실 압축, 약 6MB/s)
  - 깊이: `/camera/depth/image_rect_raw/compressedDepth`, `/camera/aligned_depth_to_color/image_raw/compressedDepth` (16비트 PNG, **무손실**, 각 약 3MB/s)
  - `--images raw`는 원본만, `--images both`는 둘 다 저장한다.
- 항상 빼는 것: `theora`, `ffmpeg` 영상, `/camera/depth/color/points`, `/camera/rgbd`. 점군과 rgbd는 깊이, 컬러, camera_info로 똑같이 다시 만들 수 있다. 직접 정하려면 `--exclude '정규식'`(빈 값이면 전부 저장).
- RealSense가 `frame's time domain is HARDWARE_CLOCK` 경고를 내면 영상의 header 시각은 **카메라 내부 시계**이고 가끔 0으로 돌아갈 수 있다. 이때는 bag의 수신 시각(녹화 컴퓨터 시계)과 header 시각을 스트림별로 맞춰서 나중에 변환한다. 두 시각 모두 bag에 저장된다.
- 그 밖의 모든 시각은 녹화 컴퓨터의 시계(`time.time_ns`)다. 로봇 컴퓨터와 녹화 컴퓨터가 다르면 시계를 맞출 것(chrony). 남는 차이는 나중에 데이터로 보정한다.

## 실행
ROS를 source한 터미널에서 **시스템 python3**로 실행한다(`.venv` 아님).
```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=<로봇과 같은 값>
cd ~/eyetrack
python3 robot_scan/scan_record.py --name scan01 --note "TCP 고정, 방향 회전, 작업대에 컵 2개"
```
| 옵션 | 기능 |
|---|---|
| `--start-camera` | RealSense도 같이 켬(컬러, 깊이, 정렬 깊이, 적외선 2개, IMU 모두 켬). 이미 켜져 있으면 쓰지 말 것 |
| `--camera-arg K:=V` | 카메라 실행 인자 추가. 예: 팀 토픽 이름(`/camera/color/...`)에 맞추려면 `--camera-arg camera_namespace:=` |
| `--robot-ns dsr01` | 두산 드라이버 이름공간 |
| `--poll-robot` | 로봇 서비스도 호출 (기본 꺼짐) |
| `--fast-hz 30`, `--slow-hz 1` | 호출 속도 |
| `--duration N` | N초 뒤 자동 종료 (기본: q + Enter 또는 Ctrl+C) |
| `--compress` | zstd 압축 저장(디스크 절약, CPU 사용 증가) |
| `--calib 경로` | 보정 파일 위치 (기본: 팀 `pick_lift.py`와 같은 경로) |

녹화 중 `sweep start`처럼 글자를 치고 Enter를 누르면 그 시각에 표시가 남는다.

## 멈춘 자세 사진 (scan_record.py)
녹화하면서 **로봇이 멈출 때마다** 원본 프레임을 한 장씩 무손실 PNG로 저장한다(`--no-photos`로 끔).
- 찍는 때: ① 스윕의 도착 표시를 받고 0.3초 뒤 ② `/dsr01/joint_states`로 봤을 때 0.5° 넘게 움직인 뒤 0.5초 동안 멈춰 있으면(펜던트로 움직여도 됨, `--no-auto-photo`로 끔) ③ `p` + Enter
- `snaps/<번호>_<이름>/`: `color.png`(1280×720, 8비트), `depth_aligned.png`(컬러에 맞춘 깊이, 16비트), `depth.png`(848×480, 16비트), `frames.json`(프레임 시각, camera_info), `pose.json`(사진 순간의 관절각, 사진 찍는 동안 관절 변화와 정지 여부, 스윕 표시에 담긴 posx·posj)
- 원본 이미지는 카메라가 같은 컴퓨터에 있을 때 쓴다. 한 장에 약 0.4초, 약 1.3MB.
- 사진을 다 저장한 뒤에 녹화를 끝낸다.

## 결과 폴더
`scans/<날짜_시각>_<name>/`에 `bag/`, `robot_poll.jsonl`, `markers.jsonl`, `meta.json`, `params/`, `calib/`, 실행 로그가 생긴다.
`scans/`는 방 안 영상이 들어 있고 용량이 커서 저장소에 올리지 않는다(.gitignore).

## 용량
기본(압축) 설정이면 컬러 + 깊이 2개로 약 **12MB/s, 1분에 0.7GB**이다. `--images raw`는 약 190MB/s(1분에 11GB)이다.

## 확인한 것 (2026-12-24, GPU 컴퓨터)
- RealSense를 같이 켜고 녹화: 카메라 토픽, IMU(약 200Hz), tf_static, 표시가 bag에 저장됨. 시험 때는 주변이 찍히지 않게 이미지 토픽을 빼고 녹화했다. 이미지 토픽은 저장 없이 30fps로 나오는 것만 확인했다.
- 가짜 로봇 서비스로 호출 확인: 빠른 묶음 30.0Hz, 느린 묶음 1.0Hz, 실패 0, `move_line`은 호출하지 않음.
- **아직 못 한 것**: 실제 두산 드라이버 연결(이 컴퓨터에는 `dsr_msgs2`가 없음), 이미지 전부 저장 시 디스크 쓰기 속도.

## 주의: 서비스 호출 (2026-12-24)
실제 로봇에서 서비스 24개를 동시에(빠른 묶음 30Hz) 호출한 직후, 드라이버가 서비스에 응답하지 않게 되고 로봇 연결이 끊겼다.
호출이 원인인지는 확인하지 못했지만, 그 뒤로 서비스 호출은 기본으로 끈다.
자세는 `/dsr01/joint_states`(100Hz)와 `/tf`로 충분히 계산할 수 있다. `--poll-robot`은 원인을 확인하기 전까지 쓰지 않는다.

## scan_sweep.py: 작은 반경 회전 동작
**명령권이 있는 컴퓨터에서만**, 비상정지 버튼을 잡은 사람이 있을 때 실행한다.

- 움직일 때는 **녹화(`scan_record.py`)를 자동으로 켜고 끈다**(`--no-record`로 끔). 녹화는 같은 폴더에 저장된다.
- 실행할 때마다 `scans/<날짜_시각>_sweep/`(검사만 하면 `_sweep_check`)에 `sweep_plan.json`(자세별 목표·관절·이동량·문제), `sweep_log.txt`(화면 출력 전체), `sweep_events.jsonl`(이동 시작·도착 시각과 위치)을 남긴다.
- 기본은 **한 번 실행하면 확인 없이 끝까지** 돈다(검사 통과 → 녹화 시작 → 3초 카운트다운 → 17개 자세 → 녹화 종료 → 결과 요약 출력). Ctrl+C로 언제든 멈춘다. `--confirm`은 시작 전 Enter 한 번, `--step`은 자세마다 Enter(q = 중단).

- 회전 중심은 현재 TCP(`GripperDA_v2`)에서 공구 축을 따라 **105mm 뒤**(손가락 끝과 플랜지 사이)다. 그래서 손가락 끝과 카메라가 둘 다 작은 원을 그린다.
- 컨트롤러의 TCP는 새로 만들거나 바꾸지 않는다. 회전 중심은 이 프로그램이 계산하고, 각 목표는 지금 TCP의 `move_line`으로 보낸다.
- 순서는 공구 X축 기울이기 ±, Y축 기울이기 ±, 대각선 4방향, Z축 돌리기 ± 이다. 축이 바뀔 때마다 시작 자세로 돌아온다. 각 자세에서 1초 멈춘다.
- 기본값은 기울기 15°, 돌리기 45°, 직선 20mm/s, 회전 10°/s다.

```bash
source /opt/ros/jazzy/setup.bash; source ~/cobot2_ws/install/setup.bash
python3 robot_scan/scan_sweep.py --check     # 계산과 검사만. 로봇은 움직이지 않음
python3 robot_scan/scan_sweep.py --note "작업대: 컵 2개"   # Enter를 누르면 녹화와 함께 움직임
python3 robot_scan/scan_sweep.py --step      # 자세마다 Enter로 진행
```

**멈춘 자세 사진**: 녹화 프로그램(`scan_record.py`)이 찍는다. 스윕은 자세마다 도착 표시를 보내고, 사진이 저장됐다는 표시(`photo_done`)를 받은 뒤 다음 자세로 간다.

**움직이기 전 검사** (하나라도 걸리면 아무것도 움직이지 않음)
- 다른 로봇 프로그램이 없음, TCP가 `GripperDA_v2`, 자동 모드, 대기 상태 (팀 `pick_lift.py`와 같음)
- 그리퍼가 아래를 향함 (10° 이내)
- 모든 자세: TCP가 작업 범위 안(`pick_lift.py`와 같은 범위), 손가락 끝·플랜지·카메라가 시작 높이보다 30mm 넘게 내려가지 않음, 컨트롤러 역기구학 성공, 관절 한계 15° 여유, 5축 10° 이상(특이점), 관절이 시작보다 90° 넘게 바뀌지 않음

**움직이는 중 감시**: 초당 10번, 한 번에 하나씩 상태·힘·위치를 확인한다. 상태 이상, 힘 변화 15N 초과, 시간 초과, 목표 전에 멈춤이면 정지 명령(`move_stop`)을 보낸다.
녹화에서 구간을 나눌 수 있게 `/scan_log/marker`에 `move_start`, `arrived` 등을 남긴다.

**오프라인 확인 (2026-12-24)**: 실제 시작 자세(TCP 367, 4, 214 mm, 아래 방향)로 계산하면 회전 중심은 모든 자세에서 그대로이고(오차 1e-13 mm), 손가락 끝·플랜지는 최대 27mm, 카메라는 기울기에서 최대 39mm, 돌리기에서 63mm 움직인다. 카메라는 공구 축 옆에 붙어 있어서, 카메라 쪽으로 기울이면 24mm 내려간다. 2026-12-24 실제 로봇에서 17개 자세를 모두 돌고 시작 자세로 돌아옴(0.0mm, 0.00°). 이때는 녹화를 켜지 않아 데이터가 없다.

## build_map.py: 3D 지도 (오프라인)
```bash
source /opt/ros/jazzy/setup.bash
.venv-map/bin/python robot_scan/build_map.py scans/<세션>      # 약 1분 40초, 메모리 약 6.6GB
```
`.venv-map`은 Open3D 0.20을 넣은 가상환경이다(`python3 -m venv --system-site-packages .venv-map && .venv-map/bin/pip install open3d`). ROS 패키지(rosbag2, tf2)는 시스템 것을 그대로 쓴다.

순서
1. **카메라 장착값 다듬기**: 자세가 다른 사진끼리 깊이 표면(점-면 거리)과 컬러 SIFT 특징점(3D 점-점 거리)이 겹치도록 `T_tcp_camera`를 맞춘다. 작업대가 평평하면 깊이만으로는 공구 축 방향 오차가 안 보이므로 컬러 특징점이 필요하다. 시작값은 세션에 복사된 팀 파일이고, 결과는 `map/T_tcp_camera_refined.npy`에 새로 저장한다(팀 파일은 그대로).
2. **tool0 → TCP**: 사진 순간의 posx와 녹화된 tf(base_link → tool0)로 고정 변환을 구한다. 이후 영상 프레임의 자세는 tf로 구한다.
3. **영상 시간 지연**: 움직이는 중의 프레임이 사진 지도와 가장 잘 겹치는 시간 차이를 찾는다.
4. **지도**: 영상(정렬 깊이 + 같은 시각의 컬러)과 사진을 Open3D VoxelBlockGrid(TSDF)로 합친다. Open3D 0.20의 `ScalableTSDFVolume`은 빈 지도를 내서 쓰지 않는다.

결과 `map/`: `mesh.ply`, `cloud.ply`(로봇 베이스 좌표, mm), `topdown.png`(위에서 본 컬러, 2mm/픽셀), `height.png`(높이), `T_tcp_camera_refined.npy`, `report.json`

### 첫 결과 (2026-12-24, 세션 20261224_210933_sweep)
- 장착값: 사진끼리 깊이 어긋남 중앙값 2.26 → 1.08mm, 컬러 특징점(4,778쌍) 3D 어긋남 14.4 → 1.3mm.
  변화량은 **공구 축 방향 약 +50mm, 회전 3.4°**. 다른 스윕(20261224_210244)의 사진으로 따로 계산해도 0.3mm·0.01° 안에서 같은 값.
  다듬은 값이면 카메라가 플랜지보다 약 27mm 앞(URDF 장착값 약 22mm와 비슷), 팀 파일대로면 플랜지보다 23mm 뒤(손목 안쪽)라 물리적으로 맞지 않는다.
  다듬은 값으로는 작업대 면이 로봇 좌표 z ≈ 0mm(로봇이 작업대에 고정돼 있으므로 맞음), 팀 파일로는 z ≈ 50mm.
- tool0 → TCP: 사진 17장 사이 차이 1.8mm, 0.1°.
- 영상 시간 지연: +8ms(사실상 0). 움직이는 중의 프레임도 사진 지도와 0.56mm로 맞음.
- 지도: 영상 2,149프레임 + 사진 17장, 점 10만 개, 삼각형 19만 개. 사진과 지도의 차이 중앙값 1.5mm.
