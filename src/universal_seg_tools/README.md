# universal_seg_tools

프로젝트에 종속되지 않고 재사용할 수 있도록 **3계층 구조**로 설계한 범용 ROS 2 인스턴스 세그멘테이션 패키지입니다.

- **Layer 1 (ROS 비의존 코어)**: 순수 Python/NumPy/OpenCV 백엔드 인터페이스, 이미지 유틸리티, 3D 역투영 기하, 합성 테스트 픽스처, 시각화 유틸리티 (`rclpy` 의존성 없음)
- **Layer 2 (얇은 단일 책임 ROS 2 노드)**:
  - `seg_node` (Stage 1) — `topic` 실시간 입력(최신 프레임 유지/드롭, `raw`/`compressed`)과 `file` 단일 이미지 입력(1회 추론 후 캐시 재발행) 지원
  - `mask_to_3d_node` (Stage 2) — 동일 `stamp` 짝짓기 + Depth 링 버퍼 매칭으로 `seg/target_cloud` 및 `seg/detections_3d` 발행
- **Layer 3 (Launch 조립)**: 상대 토픽 기반 리매핑과 워크스페이스 `.venv/bin/python` 자동 탐지로 다른 프로젝트에서 코드 수정 없이 조립

`cv_bridge`를 사용하지 않고 NumPy ↔ `sensor_msgs/Image` 직접 변환을 사용합니다.

## 구조

```text
universal_seg_tools/
├── universal_seg_tools/
│   ├── backends/                    # [Layer 1] ROS 비의존 추론 백엔드
│   │   ├── base.py                  # SegInstance, BaseSegBackend, filter_and_assign_ids, 모델 캐시 경로 해석
│   │   ├── ultralytics_utils.py     # Ultralytics Results → SegInstance 공통 변환
│   │   ├── fastsam_backend.py       # FastSAM-s (class-agnostic / 선택적 텍스트 프롬프트)
│   │   ├── yoloe_backend.py         # YOLOE (prompt-free -pf / 텍스트 프롬프트 오픈 어휘)
│   │   └── factory.py               # create_backend(), register_backend() 레지스트리
│   ├── image_utils.py               # [Layer 1] label_map(16UC1) 생성, 오버레이 렌더링, 파일 로드, 리사이즈
│   ├── geometry.py                  # [Layer 1] 마스크 침식, 핀홀 역투영, IQR, 복셀 다운샘플, 타깃 선택
│   ├── test_fixtures.py             # [Layer 1] 결정론적 합성 RGB-D 박스 및 다중 객체 테스트 픽스처
│   ├── viz_utils.py                 # [Layer 1] Depth 컬러맵, 마스크 침식 비교, 2x2 역투영 리포트 PNG
│   ├── ros_utils.py                 # [Layer 2 보조] Image / CompressedImage / Depth / PointCloud2 / Detection2D·3D 변환 (cv_bridge 미사용)
│   ├── seg_node.py                  # [Layer 2] Stage 1: topic / file 지원 단일 책임 세그멘테이션 노드
│   └── mask_to_3d_node.py           # [Layer 2] Stage 2: stamp 짝짓기 + Depth 링 버퍼 매칭 3D 역투영 노드
├── config/
│   ├── seg_params.yaml              # seg_node 기본 파라미터
│   └── mask_to_3d_params.yaml       # mask_to_3d_node 기본 파라미터
├── docs/
│   └── mask_to_3d_design.md         # Stage 2 설계 문서
├── launch/
│   ├── seg_only.launch.py           # [Layer 3] Stage 1 단독 실행 (+ .venv Python 자동 탐지)
│   └── seg_rgbd.launch.py           # [Layer 3] Stage 1 + Stage 2 통합 실행 (RGB/Depth/CameraInfo 리매핑)
└── test/
    ├── test_universal_seg_tools.py  # Stage 1 단위 테스트
    ├── test_geometry.py             # Stage 2 기하 및 메시지 변환 단위 테스트
    ├── test_viz_utils.py            # 합성 픽스처·시각화 유틸 단위 테스트
    └── test_mask_to_3d_node.py      # mask_to_3d_node 합성 토픽 종단간 테스트
```

### 토픽 인터페이스 (상대 경로 — `namespace` 또는 런치 리매핑 사용)

#### Stage 1 (`seg_node`)
| 방향 | 토픽 | 타입 | 설명 |
|---|---|---|---|
| 입력 (`topic` 모드) | `image` | `sensor_msgs/Image` 또는 `CompressedImage` | `image_transport:=raw` (`bgr8`/`rgb8`/`bgra8`/`rgba8`/`mono8`) 또는 `compressed` (JPEG/PNG) |
| 출력 | `seg/label_map` | `sensor_msgs/Image` (`16UC1`) | `0`=배경, `1..N`=인스턴스 ID (점수 높은 인스턴스가 겹침 우선) |
| 출력 | `seg/detections` | `vision_msgs/Detection2DArray` | `det.id`가 `seg/label_map` 픽셀 값과 1:1 일치 (`results[0].hypothesis.class_id`=라벨) |
| 출력 (선택) | `seg/overlay` | `sensor_msgs/Image` (`bgr8`) | 반투명 마스크·윤곽선·bbox·라벨 시각화 (`publish_overlay:=true`) |

#### Stage 2 (`mask_to_3d_node`)
| 방향 | 토픽 | 타입 | 설명 |
|---|---|---|---|
| 입력 | `seg/label_map` | `sensor_msgs/Image` (`16UC1`) | Stage 1 출력과 동일 `stamp`로 짝짓기 |
| 입력 | `seg/detections` | `vision_msgs/Detection2DArray` | Stage 1 출력과 동일 `stamp`로 짝짓기 |
| 입력 | `depth/image_rect_raw` | `sensor_msgs/Image` (`16UC1`/`32FC1`) | **RGB와 1:1 정렬된 실제 거리 데이터** (컬러 히트맵 아님). 링 버퍼 최근접 매칭 |
| 입력 | `depth/camera_info` | `sensor_msgs/CameraInfo` | 최신값 독립 캐시 (`fx, fy, cx, cy`) |
| 입력 (선택) | `seg/target_uv` | `geometry_msgs/PointStamped` | `point_uv` 모드용 픽셀 좌표 `(point.x=u, point.y=v)` (시선/클릭 연동) |
| 출력 | `seg/target_cloud` | `sensor_msgs/PointCloud2` (`x, y, z`) | 선택된 단일 타깃 점군 (optical frame, `[m]`) |
| 출력 (선택) | `seg/detections_3d` | `vision_msgs/Detection3DArray` | 전체 객체 3D 중심·크기 박스 (`publish_detections_3d:=true`) |

### QoS 및 처리 방식
- **`topic` 모드**: `use_sensor_qos:=true`일 때 `qos_profile_sensor_data` 사용. CPU 추론 지연으로 큐가 밀리지 않도록 단일 슬롯 최신 프레임 버퍼(이전 대기 프레임 드롭) + 별도 워커 스레드로 동작합니다.
- **`file` 모드**: 추론을 **1회만** 수행한 뒤 `RELIABLE + TRANSIENT_LOCAL` QoS로 결과를 발행하고, `file_publish_rate_hz > 0`(기본 `1.0`)이면 캐시된 결과를 주기적으로 재발행해 `rqt_image_view` 등 늦게 붙은 구독자도 즉시 확인할 수 있습니다 (`0.0`이면 1회만 발행).

## 가상환경(`.venv`) 및 모델 가중치

ML 의존성(`torch`, `ultralytics`, `opencv-python`)은 시스템 Python을 건드리지 않고 워크스페이스 `.venv`에 격리 설치되어 있습니다 (`numpy<2` 고정으로 ROS 2 Jazzy와 호환).

- `launch/seg_only.launch.py`는 `VIRTUAL_ENV` 또는 상위 디렉터리의 `.venv/bin/python`을 자동 탐지해 `prefix`로 실행합니다.
- 가중치 파일명만 지정한 경우(예: `FastSAM-s.pt`, `yoloe-11s-seg-pf.pt`, `yoloe-11s-seg.pt`) 저장소를 더럽히지 않도록 `~/.cache/universal_seg_tools/models/`에 캐싱됩니다.

## 빌드

```bash
cd ~/workspace/common_ros_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select universal_seg_tools
source install/setup.bash
```

## 실행 예시

### 1) 단일 이미지 파일 테스트 (`file` 모드)
```bash
# FastSAM (범용 객체 분할, class-agnostic)
ros2 launch universal_seg_tools seg_only.launch.py \
  input_mode:=file image_path:=/path/to/test.jpg backend:=fastsam

# YOLOE prompt-free (별도 클래스 지정 없이 오픈 어휘 분할 + 라벨링)
ros2 launch universal_seg_tools seg_only.launch.py \
  input_mode:=file image_path:=/path/to/test.jpg backend:=yoloe

# YOLOE 텍스트 프롬프트 (원하는 클래스만 분할)
ros2 launch universal_seg_tools seg_only.launch.py \
  input_mode:=file image_path:=/path/to/test.jpg backend:=yoloe classes:="cup,bottle,person"
```

### 2) 실시간 카메라/Depth 토픽 연결 (`topic` 모드)
```bash
# 예: RGB/Depth 카메라 또는 스테레오 좌측 카메라 토픽 연결 (네임스페이스·리매핑으로 교체 가능)
ros2 launch universal_seg_tools seg_only.launch.py \
  input_mode:=topic image_topic:=/camera/left/image_raw backend:=yoloe conf:=0.3 imgsz:=640

# Wi-Fi 환경에서 RealSense 압축 토픽 사용 (image_transport:=compressed)
ros2 launch universal_seg_tools seg_only.launch.py \
  input_mode:=topic image_transport:=compressed \
  image_topic:=/camera/color/image_raw/compressed backend:=yoloe conf:=0.3 imgsz:=640
```

결과 확인:
```bash
ros2 run rqt_image_view rqt_image_view /seg/overlay
ros2 topic echo /seg/detections --once
```

### 3) Stage 1 + Stage 2 통합 실행 (`seg_rgbd.launch.py`)
```bash
# RealSense D455 (RGB + Aligned Depth → seg/target_cloud + seg/detections_3d)
ros2 launch universal_seg_tools seg_rgbd.launch.py \
  rgb_topic:=/camera/color/image_raw \
  depth_topic:=/camera/aligned_depth_to_color/image_raw \
  camera_info_topic:=/camera/aligned_depth_to_color/camera_info \
  backend:=yoloe min_depth_m:=0.45 target_select_mode:=highest_score

# stereo_camera_tools 연동
ros2 launch universal_seg_tools seg_rgbd.launch.py \
  rgb_topic:=/camera/left/image_rect \
  depth_topic:=/camera/depth/image_rect_raw \
  camera_info_topic:=/camera/depth/camera_info \
  backend:=yoloe

# 향후 시선 추적/클릭 연동 (seg/target_uv PointStamped 기반)
ros2 launch universal_seg_tools seg_rgbd.launch.py \
  target_select_mode:=point_uv target_uv_topic:=/seg/target_uv
```

### 4) 주요 파라미터 / 런치 인자
기본값은 [`config/seg_params.yaml`](config/seg_params.yaml) 및 [`config/mask_to_3d_params.yaml`](config/mask_to_3d_params.yaml)에 정의되어 있습니다.

| 인자 | 기본값 | 설명 |
|---|---|---|
| `input_mode` | `topic` | `topic` 또는 `file` |
| `image_transport` | `raw` | `topic` 모드 입력 타입: `raw` (`Image`) 또는 `compressed` (`CompressedImage`) |
| `image_topic` | `image` | 상대 입력 토픽 `image`의 리매핑 대상 |
| `image_path` | `""` | `file` 모드에서 읽을 이미지 경로 |
| `file_publish_rate_hz` | `1.0` | `file` 모드 캐시 재발행 주기 (`0.0`=1회 발행) |
| `backend` | `fastsam` | `fastsam` 또는 `yoloe` |
| `model_path` | `""` | 가중치 경로 오버라이드 (빈 값이면 백엔드 기본 모델 사용) |
| `classes` | `""` | 쉼표 구분 텍스트 프롬프트 (예: `"cup,bottle"`) |
| `device` | `cpu` | 추론 장치 (`cpu`, `cuda:0` 등) |
| `conf` / `iou` | `0.35` / `0.7` | confidence 및 NMS IoU 임계값 |
| `imgsz` | `640` | 모델 입력 해상도 |
| `publish_overlay` | `true` | `seg/overlay` 시각화 발행 여부 |
| `preview_width` | `0` | `seg/overlay` 리사이즈 폭 (`0`=원본 유지) |
| `use_sensor_qos` | `true` | `true`=`BEST_EFFORT`, `false`=`RELIABLE` (RealSense/RViz2 기본 호환 시 `false` 권장) |
| `python_executable` | `""` | 실행 Python 경로 강제 지정 (빈 값이면 `.venv` 자동 탐지) |

## 다른 프로젝트에서 확장/재사용하는 방법

1. **코드 수정 없이 Launch 조립 (권장, 대부분 케이스)**
   다른 패키지의 런치에서 `IncludeLaunchDescription`으로 `seg_only.launch.py`를 포함시키고 `namespace`와 `image_topic`만 리매핑합니다.
2. **Layer 1 코어 직접 import (커스텀 서비스·로직 필요 시)**
   ```python
   from universal_seg_tools.backends import create_backend
   from universal_seg_tools.image_utils import build_label_map, render_overlay

   backend = create_backend('yoloe', classes=['cup', 'bottle'], device='cpu')
   instances = backend.predict(image_bgr)
   label_map = build_label_map(instances, image_bgr.shape[:2])
   ```
3. **커스텀 모델 백엔드 추가**
   `BaseSegBackend`를 상속해 `predict(image_bgr) -> List[SegInstance]`를 구현하고 `register_backend('my_model', ...)`로 등록하면 `seg_node` 수정 없이 교체할 수 있습니다.

## 테스트

`torch`/`ultralytics`는 lazy import 처리되어 있으므로 시스템 Python의 `colcon test`로도 단위 테스트가 통과합니다.

```bash
colcon test --packages-select universal_seg_tools
colcon test-result --verbose
```

## 설계 · 인터페이스 문서
- Stage 2 설계 문서 (`stamp` 짝짓기 + Depth 링 버퍼): [`docs/mask_to_3d_design.md`](docs/mask_to_3d_design.md)
- 워크스페이스 전체 인식 → 파지 직전 규약: [`../../docs/perception_to_grasp_interface.md`](../../docs/perception_to_grasp_interface.md)
