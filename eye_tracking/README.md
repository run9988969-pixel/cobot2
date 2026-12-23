# 아이트래킹 (협동2 · 시선 추정 파트)

사용자가 바라보는 대상을 웹캠으로 추정해 로봇에게 전달하는 시스템의 시선 추정 부분입니다. 현재 단계는 **화면 시선 추적 실험으로 시선 추정 모델을 1차 비교**하는 것입니다.

- 로봇 구성: 두산 M0609, OnRobot RG2, 손목 RealSense D435i
- 물체 인식과 파지점은 다른 팀 담당
- 용도: 손을 쓰기 어려운 분을 돕는 보조용, 연구, 시연
- 제약: 작업 공간을 특정할 수 없어 마커나 보정판을 쓰지 않음, 사용자가 손으로 조작하지 않아도 되는 구조

## 1차 비교 결과 (2026-12-23)

**UniGaze-B가 두 녹화 모두 1위(오차 약 1cm, 1.4°), PureGaze가 안정적인 2위**입니다. 참가자 1명, 녹화 2개 결과라 참가자를 늘려 다시 확인해야 합니다.

| 모델 | 녹화 | 정확도 | 9칸 적중 | 3° 이내 | 아래 줄 오차 | 떨림 SD | GPU 처리 속도 |
|---|---|---|---|---|---|---|---|
| **UniGaze-B** | 노트북 | **1.13cm (1.43°)** | **100%** | **100%** | **1.00cm** | 0.88cm | 50fps |
| PureGaze | 노트북 | 1.82cm (2.30°) | 89% | 72% | 2.36cm | 1.27cm | 56fps |
| MediaPipe | 노트북 | 2.19cm (2.76°) | 78% | 61% | 1.93cm | 0.66cm | 129fps |
| GazeTR | 노트북 | 2.74cm (3.45°) | 94% | 44% | 2.75cm | 1.53cm | 53fps |
| L2CS-Net | 노트북 | 3.16cm (3.97°) | 72% | 22% | 3.70cm | 1.03cm | 25fps |
| **UniGaze-B** | GPU 컴퓨터 | **0.94cm (1.38°)** | **100%** | **100%** | **1.28cm** | 0.76cm | 50fps |
| PureGaze | GPU 컴퓨터 | 1.76cm (2.58°) | 100% | 61% | 2.00cm | 1.05cm | 55fps |
| GazeTR | GPU 컴퓨터 | 2.29cm (3.36°) | 94% | 33% | 3.27cm | 1.17cm | 55fps |
| L2CS-Net | GPU 컴퓨터 | 2.30cm (3.36°) | 83% | 50% | 2.97cm | 1.10cm | 25fps |
| MediaPipe | GPU 컴퓨터 | 3.59cm (5.25°) | 78% | 22% | 3.86cm | 0.43cm | 119fps |

- 처리 속도는 RTX 4060 Laptop 기준이며, MediaPipe는 CPU로 동작합니다.
- 원본 수치: [results/summary.csv](results/summary.csv)
- 지표 정의와 선정 기준: [docs/model_comparison.html](docs/model_comparison.html)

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

| 파일 | 내용 |
|---|---|
| `gaze_screen.py` | 실시간 화면 시선 추적 (MediaPipe, 17점 보정, 9점 검증, 쏠림 보정) |
| `gaze_record.py` | 평가용 녹화. 영상과 프레임별 점 위치만 저장하고 모델은 돌리지 않음 |
| `evaluate.py` | 녹화 영상으로 모든 모델을 같은 조건에서 평가 |
| `adapters_gpu.py` | L2CS-Net, PureGaze, GazeTR, UniGaze 어댑터 |
| `eyetrack.py` | 첫 데모 (상하좌우 방향, 깜빡임) |
| `results/summary.csv` | 평가 결과 |
| `docs/진행기록_2026-12-23.md` | 작업 흐름, 문제와 해결, 결정 사항 |
| `docs/환경설정_및_인수인계.md` | 설치, 외부 저장소·가중치 받는 법, 장비별 설정 |
| `docs/eyetracking_explained.html` | MediaPipe 원리와 판단 로직 |
| `docs/model_comparison.html` | 평가 지표, 모델별 단점·보완점, 1차 선정 기준 |

저장소에 올리지 않는 것: 얼굴 영상(`recordings/`, `data/`), 모델 가중치(`models/`, `face_landmarker.task`), 외부 저장소(`third_party/`). 이유와 받는 방법은 [.gitignore](.gitignore)와 [환경설정 문서](docs/환경설정_및_인수인계.md)에 있습니다.

## 설치와 실행

```bash
cd eye_tracking
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

.venv/bin/python gaze_screen.py                                 # 실시간 데모
.venv/bin/python gaze_record.py --user P01 --note "조건 메모"   # 녹화 (약 70초)
.venv/bin/python evaluate.py                                    # 전체 녹화 × 전체 모델 평가
```

GPU 모델은 `requirements-gpu.txt`와 [환경설정 문서](docs/환경설정_및_인수인계.md)를 따라 설치합니다. 참가자는 실명 대신 코드(P01 등)로 기록하고, 얼굴 영상은 본인 동의를 받아 내부에서만 보관합니다.

## 다음 할 일

1. 참가자와 녹화 늘리기: 3~5명, 안경 유무, 카메라 위치(화면 위 / 눈높이 아래)
2. UniGaze-L, H 시험 (정확도와 RTX 4060에서의 속도)
3. 딥러닝 모델에 떨림 필터를 적용했을 때 비교
4. UniGaze-B로 실시간 데모 연결 (GPU 컴퓨터)
5. 화면 밖 실제 작업 공간 평가 설계 (그리퍼 좌표를 정답으로 쓰는 방식)
