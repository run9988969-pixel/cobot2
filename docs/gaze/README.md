# 시선 추정 실험 기록 (1~3차, 로봇 스캔)

> **실험과 시험의 목적, 내용, 결과는 [시험기록.md](시험기록.md)에 모았습니다.**
>
> **지금 쓰는 프로그램은 [`src/cobot2_gaze`](../../src/cobot2_gaze/README.md)입니다.** 이 폴더는 모델을 고르기까지의 기록입니다.
> 아래에 나오는 파이썬 파일은 팀 패키지 규칙에 맞춰 이 브랜치에서 지웠습니다. 화면 시선 실험 코드(`evaluate.py`, `gaze_record.py`, `camera_calib.py` 등)는 깃 기록 `12588e9`의 `eye_tracking/`에, 로봇 스캔 코드는 `0a2c64a`에 있습니다.

사용자가 바라보는 대상을 웹캠으로 추정해 로봇에게 전달하는 시스템의 시선 추정 부분입니다. 현재 단계는 **화면 시선 추적 실험으로 시선 추정 모델을 비교**하고(1차, 2차 완료), 화면 밖으로 넘어가기 위해 **3D 시선 벡터로 화면을 맞히는 것**입니다(3차 완료).

- 로봇 구성: 두산 M0609, OnRobot RG2, 손목 RealSense D435i
- 물체 인식과 파지점은 다른 팀 담당
- 용도: 손을 쓰기 어려운 분을 돕는 보조용, 연구, 시연
- 제약: 작업 공간을 특정할 수 없어 마커나 보정판을 쓰지 않음, 사용자가 손으로 조작하지 않아도 되는 구조

## 로봇 스캔과 3D 지도 (2026-12-24 밤, GPU 컴퓨터)

> 아래 프로그램들은 2026-12-30에 [`src/cobot2_gaze`](../../src/cobot2_gaze/README.md)로 옮겼습니다. 이 절은 그때의 기록입니다.

| 예전 파일 | 지금 (`src/cobot2_gaze`) |
| :--- | :--- |
| `scan_sweep.py`, `scan_record.py`(사진) | `scan_node` (이동은 `/cobot2/manual_move`) |
| `fine_map.py` | `fine_picture.py` (정밀 맵). 녹화 대신 스캔 이동 중에 남긴 사진을 쓴다 |
| `auto_map.py`, `fill_photos.py` | `free_space.py`, `gap_run.py` (찍으며 맵 넓히기) |
| `photo_mosaic.py`, `webcam_calib.py`, `scene_map.py` | `mosaic.py`, `webcam_pose.py`, `scene_picture.py` |
| `calib_ui.py`, `gaze_app.py`, `app_link.py` | `gaze_app` (아이트래킹 앱) |
| `gaze_live.py`, `gaze_confirm.py`, `robot_look.py`, `gaze_zero.py` | `gaze_node` |
| `live_table.py` | `table_scene_node` |
| `gaze_sam.py` | `cobot2_perception`의 `segment_action_server_node` |
| `gaze_collect.py`, `evaluate.py`(로봇 스캔) | `collect_node`, `accuracy.py`, `daily_report.py` |

옮기지 않은 것: 3D 지도와 rosbag 녹화(`build_map.py`, `view_map.py`, `scan_record.py`), 사람 찾기와 얼굴 가리기(`people.py`, `face_mask.py`).

손목 RealSense로 작업대를 스캔해 로봇 베이스 좌표의 3D 지도를 만든다. 나중에 시선 벡터를 이 지도에 쏘아 물체를 고르기 위한 준비.

- `scan_record.py`: ROS 토픽 전부(압축 컬러, 무손실 깊이, 관절 각도, tf)를 bag으로 녹화하고, 로봇이 멈출 때마다 원본 사진을 저장. 로봇에 명령을 보내지 않음
- `scan_sweep.py`: **로봇이 움직임.** TCP 105mm 뒤를 중심으로 17자세(기울기 ±15°, 대각선, Z축 ±45°). 움직이기 전 검사와 움직이는 중 감시 포함. 명령권이 있는 컴퓨터에서, 비상정지 버튼을 잡은 사람이 있을 때만. 기본은 확인 없이 끝까지 돌므로 처음에는 `--check`, `--step`
- `build_map.py`: 오프라인 지도(Open3D TSDF). 카메라 장착값 다듬기, 영상 시간 지연, 지도
- `gaze_live.py`: 웹캠 시선(UniGaze-B)을 로봇 좌표로 바꿔 테이블·벽 사진 위에 실시간으로 표시. 기본은 영상을 저장하지 않고 로봇도 쓰지 않음. 평가는 [eval/eval_20261228.md](eval/eval_20261228.md)
- `gaze_live.py --robot`: **로봇이 움직임.** 보고 스페이스를 누르면 로봇이 그 자리를 손목 카메라로 보여 주고 맞는지 물어봄(`gaze_confirm.py`, `robot_look.py`). 비상정지 버튼을 잡은 사람이 있을 때만
- `calib_ui.py`: 스캔, 보정, 실시간 보기, 학습 자료 모으기를 버튼으로 실행
- `gaze_collect.py`: 시선 학습 자료 모으기. **얼굴 사진을 저장하므로** `data/`는 저장소에 넣지 않음. 첫 학습 모델은 평소 자세에서 나아지지 않아 적용하지 않음
- 12-29 진행 기록: [진행기록_2026-12-29.md](진행기록_2026-12-29.md)
- 12-28 진행 기록: [진행기록_2026-12-28.md](진행기록_2026-12-28.md)
- 결과(세션 `20261224_210933_sweep`): 스윕 반복 오차 0.1mm, 영상 시간 지연 +8ms, 지도와 사진 차이 1.5mm
- **팀 카메라 보정값(`T_gripper2camera.npy`)이 공구 축 방향으로 약 50mm, 3.4° 어긋난 것으로 보임.** 다듬은 값이면 작업대가 z ≈ 0mm, 팀 파일이면 50mm. 다른 스윕으로도 0.3mm 안에서 같은 값. 팀 파일은 바꾸지 않았고 팀원과 상의 필요
- **주의**: 로봇 드라이버 서비스 24개를 30Hz로 동시에 호출한 직후 로봇 연결이 끊김. 서비스 호출은 기본으로 꺼 둠(`--poll-robot` 쓰지 말 것)
- 녹화(`scans/`)는 방 안 영상이 들어 있고 커서 저장소에 넣지 않음

## 3차: 카메라 보정과 시선 벡터 (2026-12-24)

- 노트북 내장 웹캠 가로 화각 **약 66°**(95% 64.7~69.4°). 보정판·줄자 없이 화면을 접었다 펴서 구함(`camera_calib.py`). 실제 앉은 거리는 약 67cm
- 시선을 3D 벡터(눈 위치 + 모델 각도)로 계산하고 화면과 만나는 점으로 채점: **UniGaze-B 1.3°, 1.6cm, 9칸 86%**(기울기+쏠림 보정). 화면 회귀(1.9cm)보다 좋고, 보정값이 각도라 화면 밖 물체에도 쓸 수 있음
- 원본 수치: [eval/gaze_vector_eval.csv](eval/gaze_vector_eval.csv), 자세한 내용: [진행기록_2026-12-24_3차.md](진행기록_2026-12-24_3차.md)

## 2차 비교 결과 (2026-12-24)

**UniGaze-B가 1위**입니다(녹화 12개 평균 1.90cm, 2.5°, 9칸 적중 84%). 2위는 PureGaze와 L2CS-Net이 비슷하고, GazeTR은 후보에서 빼는 것을 제안합니다. 참가자 2명(P01, P02), 조건마다 녹화 2개라 조건별 차이는 아직 경향 정도입니다.

| 모델 | 정확도 | 각도 | 9칸 적중 | 아래 줄 오차 | 떨림 SD | P01 (8개) | P02 (4개) |
|---|---|---|---|---|---|---|---|
| **UniGaze-B** | **1.90cm** | **2.5°** | **84%** | **1.84cm** | **0.78cm** | 2.32cm | 1.06cm |
| PureGaze | 2.58cm | 3.3° | 80% | 3.08cm | 1.31cm | 2.45cm | 2.83cm |
| L2CS-Net | 2.77cm | 3.6° | 79% | 3.00cm | 1.19cm | 2.92cm | 2.46cm |
| MediaPipe | 3.95cm | 5.1° | 61% | 3.60cm | 1.17cm | 4.37cm | 3.11cm |
| GazeTR | 3.98cm | 5.2° | 56% | 3.21cm | 1.64cm | 4.57cm | 2.80cm |

- 각도(°)는 눈까지 거리를 45cm(MediaPipe 내부 가정)로 놓고 cm를 바꾼 값입니다. 3차에서 구한 실제 거리는 약 67cm라 **실제 각도 오차는 이 표의 약 2/3**입니다(UniGaze-B 약 1.7°). cm와 순위는 그대로입니다
- 녹화 조건: 노트북, 웹캠 화면 위. P01은 안경 있음·없음 × 고개 고정·자유 × 2, P02(안경 안 씀)는 고개 고정·자유 × 2
- 딥러닝 모델 4개는 GPU 컴퓨터(RTX 4060 Laptop)에서만 실행합니다. GPU 없는 노트북에서는 MediaPipe만 돌립니다
- 원본 수치: [eval/summary.csv](eval/summary.csv), 해석과 조건별 표: [진행기록_2026-12-24.md](진행기록_2026-12-24.md)

### 1차 비교 (2026-12-23)

1차 녹화 2개는 녹화 창이 전체 화면으로 뜨지 않아(400×225) 손으로 키운 상태였습니다. 기록된 점 위치와 실제로 보인 위치가 다를 수 있어 cm 수치는 믿기 어렵고, 같은 녹화 안의 순위만 참고합니다. 수치는 [eval/summary_1차_2026-12-23.csv](eval/summary_1차_2026-12-23.csv)에 남겨 두었습니다(UniGaze-B 1위, PureGaze 2위).

## 라이선스 주의

| 모델 | 라이선스 | 상업 사용 |
|---|---|---|
| MediaPipe | Apache 2.0 | 가능 |
| UniGaze | MG-NC-RAI-2.0 | 불가 |
| GazeTR | CC BY-NC-SA 4.0 | 불가 |
| PureGaze | CC BY-NC | 불가 |
| L2CS-Net | 코드 MIT, 가중치는 Gaze360 학습 | 불가 |

연구와 시연에는 문제없지만, 제품화할 때는 다시 검토해야 합니다. 가중치는 저장소에 올리지 않습니다.

## 구성

### 코드별 쓰임새

| 코드 | 하는 일 | 실행하는 곳 | 입력 → 출력 |
|---|---|---|---|
| `eyetrack.py` | 첫 데모. 홍채 위치로 상하좌우와 깜빡임 판정 | 노트북·GPU 컴퓨터 | 웹캠 → 화면 표시 |
| `gaze_screen.py` | 실시간 화면 시선 추적(MediaPipe, 17점 보정, 9점 검증, 쏠림 보정). 다른 코드가 쓰는 공통 부분(웹캠 고르기·열기, 카메라 이름, 전체 화면, 화면 크기)도 여기 있음 | 노트북·GPU 컴퓨터 | 웹캠 → 화면 표시, `data/` |
| `gaze_record.py` | 평가용 녹화(약 1분 30초). 전체 화면, 대기 화면(안경·고개 조건, 주의사항), `--head still/free`. 모델은 돌리지 않음 | 노트북·GPU 컴퓨터 | 웹캠 → `recordings/<녹화>/video.avi`, `frames.csv`(프레임별 점 위치), `meta.json`(조건, 카메라 이름·해상도) |
| `evaluate.py` | 같은 녹화로 모든 모델을 같은 조건에서 평가(17점 보정 회귀 → 화면 좌표) | MediaPipe는 어디서나, 딥러닝 모델은 **GPU 컴퓨터만** | 녹화 → `features_<모델>.npz`(모델 출력 캐시), `eval_<모델>.json`, `eval/summary.csv` |
| `adapters_gpu.py` | 딥러닝 모델 4개(L2CS-Net, PureGaze, GazeTR, UniGaze-B)를 `evaluate.py`에 연결. 얼굴 정규화 포함 | **GPU 컴퓨터만** | `evaluate.py`가 불러 씀 |
| `camera_calib.py` | 웹캠 화각 보정. 카메라를 5~10°씩 움직였다 멈추기를 반복(보정판·줄자 없음). 움직임별 카메라 회전 각도도 표시 | 각 카메라에서 한 번 | 웹캠 → `camera_intrinsics.json`(카메라 이름·해상도별), `camera_calib_debug.npz`(진단, 저장소 제외) |
| `gv_landmarks.py` | 시선 벡터 평가용 얼굴 점 추출(채점 구간 프레임만, MediaPipe) | 노트북·GPU 컴퓨터 | 녹화 → `recordings/<녹화>/gv_landmarks.npz` |
| `gv_eval.py` | 시선 벡터 평가: 카메라를 원점으로 눈 3D 위치 + 모델 각도 → 화면과 만나는 점. 보정 없음·쏠림·기울기+쏠림. 화각은 녹화의 카메라 이름으로 `camera_intrinsics.json`에서 고름 | 노트북·GPU 컴퓨터(캐시만 읽음) | `gv_landmarks.npz` + `features_*.npz` + `eval_*.json` → `eval/gaze_vector_eval.csv` |
| `robot_scan/` | 손목 RealSense 스캔 녹화(`scan_record.py`), 로봇 스윕(`scan_sweep.py`, **로봇이 움직임**), 3D 지도(`build_map.py`) | 로봇 명령권이 있는 컴퓨터(오늘은 GPU 컴퓨터). 지도는 `.venv-map`(Open3D) | ROS 토픽 → `scans/<세션>/`(저장소 제외) → `map/`(지도, 다듬은 카메라 장착값) |

### 작업 순서

1. **카메라마다 한 번**: `camera_calib.py`로 화각 보정 → `camera_intrinsics.json`
2. **녹화**: `gaze_record.py --user P0n --head still|free --note "..."` (참가자는 코드로, 얼굴 영상은 동의 후 내부 보관)
3. **화면 좌표 평가(1·2차)**: `evaluate.py`. 노트북은 `--models mediapipe`, 딥러닝 모델은 녹화를 GPU 컴퓨터로 보내 실행. 보정한 카메라면 `--hfov calib`을 붙이면 ETH 모델 3개가 그 카메라의 화각으로 정규화함(결과는 `_hfov` 이름으로 따로 저장)
4. **시선 벡터 평가(3차)**: `gv_landmarks.py` → `gv_eval.py`. 3번에서 만든 캐시를 읽기만 함
5. 결과는 `eval/`, 해석은 `진행기록_*.md`

### 결과와 문서

| 파일 | 내용 |
|---|---|
| `camera_intrinsics.json` | 카메라 이름·해상도별 초점거리와 화각 (노트북 내장 웹캠 66.1°, GPU 컴퓨터 내장 웹캠 66.7°, 외부 웹캠 Logitech C270 52.2°) |
| `eval/summary.csv` | 2차 평가 결과 (일부만 평가하면 해당 녹화·모델 줄만 바뀜) |
| `eval/summary_1차_2026-12-23.csv` | 1차 평가 결과 |
| `eval/gaze_vector_eval.csv` | 3차 시선 벡터 평가 결과 (녹화 12개 × 모델 4개 × 화각 70°·보정 화각, `feat_src`로 계산 방식 구분) |
| `eval/summary_hfov_calib.csv` | ETH 모델 3개를 보정 화각으로 다시 돌린 화면 회귀 결과 (`evaluate.py --hfov calib`) |
| `진행기록_2026-12-23.md` | 1차: 작업 흐름, 문제와 해결, 결정 사항 |
| `진행기록_2026-12-24.md` | 2차: 녹화 창 문제, 2차 녹화와 결과, 해석 |
| `진행기록_2026-12-24_3차.md` | 3차: 카메라 보정, 시선 벡터 평가, 2차 각도 정정 |
| `환경설정_및_인수인계.md` | 설치, 외부 저장소·가중치 받는 법, 장비별 설정 |
| `eyetracking_explained.html` | MediaPipe 원리와 판단 로직 |
| `model_comparison.html` | 평가 지표, 모델별 단점·보완점, 1차 선정 기준 |
| `gaze_models_explained.html` | 딥러닝 모델 4개(L2CS-Net, PureGaze, GazeTR, UniGaze) 원리와 결과 |

저장소에 올리지 않는 것: 얼굴 영상(`recordings/`, `data/`), 모델 가중치(`models/`, `face_landmarker.task`), 외부 저장소(`third_party/`). 이유와 받는 방법은 [환경설정 문서](환경설정_및_인수인계.md)에 있습니다.

## 설치

시선용 파이썬 환경은 [`requirements-gpu.txt`](../../src/cobot2_gaze/requirements-gpu.txt)와 [환경설정 문서](환경설정_및_인수인계.md)를 따릅니다. 참가자는 실명 대신 코드(P01 등)로 기록하고, 얼굴 영상은 본인 동의를 받아 내부에서만 보관합니다.

## 3차 때 적은 다음 할 일

1. 참가자 늘리기(P03~): 평소 안경 쓰는 사람은 안경 쓴 조건을 기본으로, 원래 안 쓰는 사람도 따로. 본 녹화 전에 연습 녹화 1번
2. 2위 후보 정하기(PureGaze, L2CS-Net), GazeTR 제외 여부 결정
3. 카메라 위치 비교(화면 위 / 눈높이 아래)
4. 자세 변화 대응: 다시 보정하는 기능이나 고개 움직임 보정 검토
5. UniGaze-B로 실시간 데모 연결 (GPU 컴퓨터), 떨림 필터 비교
6. 화면 밖 실제 작업 공간 평가: 눈에서 60cm, 80cm, 1m에 물체를 놓고 측정. 3차의 각도 보정을 그대로 적용
7. GPU 컴퓨터 웹캠도 화각 보정, 보정 화각으로 딥러닝 모델 입력을 다시 만들어 재평가, 녹화·평가 코드가 `camera_intrinsics.json`을 읽도록 연결
