# Stage 2 — Step 2 설계 문서 (`mask_to_3d_node`)

`universal_seg_tools`에서 **Layer 1 (`geometry.py`)**의 순수 3D 기하 함수를 감싸 **실시간 RGB-D + 세그멘테이션 토픽**을 처리하는 **Layer 2 (`mask_to_3d_node`)** 구현 전 설계안입니다.

---

## 1. 아키텍처 및 데이터 흐름

```text
[RGB Image] ──► seg_node (Stage 1, 무수정)
                  ├─ seg/label_map  (Image, 16UC1) ─────┐  동일 stamp 짝짓기
                  └─ seg/detections (Detection2DArray) ─┘  (pending dict)
                                                             │
[Aligned Depth] ──► depth/image_rect_raw (16UC1/32FC1) ──► 링 버퍼 (최근접 |t_d - t_rgb| <= max_dt)
                                                             │
[CameraInfo]    ──► depth/camera_info (최신값 캐시) ───────► mask_to_3d_node (Stage 2)
[Gaze/Click]    ──► seg/target_uv (PointStamped, 선택) ────►   ├─► seg/target_cloud  (PointCloud2)
                                                               └─► seg/detections_3d (Detection3DArray)
```

### 설계 포인트
1. **3-way `ApproximateTimeSynchronizer` 대신 `stamp` 짝 + Depth 링 버퍼 매칭**:
   - 3개 토픽을 한꺼번에 `ApproximateTimeSynchronizer`로 묶으면 하나만 스탬프가 튀거나 드롭돼도 **로그 없이 전체 프레임이 버려지는 침묵 장애**가 나기 쉽습니다.
   - `seg/label_map`과 `seg/detections`는 같은 `seg_node` 콜백에서 **동일 `stamp`**로 나오므로 `stamp` 키로 정확히 짝짓고,
   - `depth/image_rect_raw`는 짧은 링 버퍼(`depth_buffer_size=15`)에 쌓아 **`|t_depth - t_rgb| <= max_depth_dt_s` (`0.10 s`)** 조건의 가장 가까운 프레임을 찾습니다. 매칭 실패 시 최소 시간차(`ms`)를 throttled 경고로 출력해 원인을 즉시 알 수 있습니다.
   - `depth/camera_info`는 고정 해상도에서 거의 변하지 않으므로 **최신 값을 별도 구독으로 캐시**합니다.
2. **`depth/image_rect_raw`의 의미**:
   - 컬러 히트맵(`depth/image_color`, `bgr8`)이 아니라 **픽셀마다 실제 거리 숫자(`16UC1` mm 또는 `32FC1` m)**가 담긴 원본 깊이 데이터입니다.
   - 이 토픽명은 **상대 입력 슬롯**이므로 런치에서 RGB와 1:1 정렬된 Depth 토픽으로 리매핑합니다 (D455: `/camera/aligned_depth_to_color/image_raw`, `stereo_camera_tools`: `/camera/depth/image_rect_raw`).
3. **향후 시선 추적 / 마우스 클릭 직결 구조**:
   - `target_select_mode == "point_uv"`일 때 `seg/target_uv` (`geometry_msgs/PointStamped`, `point.x=u, point.y=v`)의 최신 좌표를 읽어 `label_map[v, u]`로 `target_id`를 고릅니다.
   - 나중에 시선 추적 노드만 붙이면 `mask_to_3d_node`와 하위 파지(`2D PCA`) 코드는 수정 없이 그대로 재사용됩니다.
4. **QoS 호환성 (`BEST_EFFORT` 기본)**:
   - `use_sensor_qos:=true`일 때 우리 노드(`seg_node`, `mask_to_3d_node`)는 **`BEST_EFFORT` (`qos_profile_sensor_data`)**를 사용합니다.
   - ROS 2 규칙상 `RELIABLE` 발행(RealSense 기본값) → `BEST_EFFORT` 구독(우리)과 `BEST_EFFORT` 발행(`stereo_camera_tools`, Isaac Sim, `seg_node`) → `BEST_EFFORT` 구독(우리)이 모두 호환됩니다.
5. **제로 `cv_bridge`**:
   - 모든 메시지 변환은 이미 검증된 `ros_utils.py`의 순수 NumPy 헬퍼를 그대로 재사용합니다.

---

## 2. 생성 · 수정할 파일 목록

| 구분 | 파일 | 역할 |
|---|---|---|
| **신규 (Layer 2)** | `universal_seg_tools/mask_to_3d_node.py` | `stamp` 짝짓기 + Depth 링 버퍼 매칭, `CameraInfo` 캐시, `target_uv` 구독, `geometry.py` 호출, `PointCloud2`·`Detection3DArray` 발행 |
| **신규 (설정)** | `config/mask_to_3d_params.yaml` | 깊이 범위, 침식, IQR, 복셀, `max_depth_dt_s`, `depth_buffer_size`, 타깃 선택 모드 기본값 |
| **신규 (런치)** | `launch/seg_rgbd.launch.py` | `seg_node` + `mask_to_3d_node` 통합 실행 (`rgb_topic`, `image_transport`, `depth_topic`, `camera_info_topic`, `namespace` 리매핑) |
| **수정 (패키지)** | `setup.py`, `package.xml` | `mask_to_3d_node` entry_point 등록, `geometry_msgs` 의존성 추가 (`message_filters` 불필요) |
| **신규 (테스트)** | `test/test_mask_to_3d_node.py` | 합성 토픽 퍼블리셔 → `mask_to_3d_node` → `seg/target_cloud`·`seg/detections_3d` 수신 종단간 검증 (`point_uv`, 빈 마스크, 해상도 불일치 포함) |
| **수정 (문서)** | `README.md` (패키지·루트) | Stage 2 토픽·파라미터·실행 예시(RealSense D455 / `stereo_camera_tools` / 합성 테스트) 추가 |

---

## 3. 토픽 인터페이스 (상대 경로 — `namespace`로 분리)

| 방향 | 토픽 | 메시지 타입 | 설명 |
|---|---|---|---|
| 입력 | `seg/label_map` | `sensor_msgs/Image` (`16UC1`) | `0`=배경, `1..N`=인스턴스 ID |
| 입력 | `seg/detections` | `vision_msgs/Detection2DArray` | `det.id` == `label_map` 픽셀 값 |
| 입력 | `depth/image_rect_raw` | `sensor_msgs/Image` (`16UC1`/`32FC1`) | **RGB와 1:1 정렬된 Depth** (`aligned_depth_to_color` 등) |
| 입력 | `depth/camera_info` | `sensor_msgs/CameraInfo` | 최신값 캐시 (`fx, fy, cx, cy`) |
| 입력 (선택) | `seg/target_uv` | `geometry_msgs/PointStamped` | `point_uv` 모드용 픽셀 좌표 `(point.x=u, point.y=v)` |
| 출력 | `seg/target_cloud` | `sensor_msgs/PointCloud2` (`x, y, z`) | 선택된 단일 타깃 점군 (optical frame, `[m]`) |
| 출력 (선택) | `seg/detections_3d` | `vision_msgs/Detection3DArray` | 전체 객체 3D 중심·크기 박스 (`publish_detections_3d:=true`) |

---

## 4. 콜백 처리 흐름 (`_on_synced`)

1. 캐시된 `CameraIntrinsics` 확인 (없으면 throttled warning 후 스킵).
2. `label_map_msg_to_array()`, `depth_msg_to_meters()`, `detections_msg_to_meta()`로 NumPy / 순수 Python 변환.
3. `label_map.shape != depth_m.shape`면 경고 후 스킵 *(정렬 안 된 Depth 연결을 즉시 포착)*.
4. `select_target_id(...)`로 `target_id` 결정.
5. `target_id`가 유효하면 `mask = (label_map == target_id)` → `mask_depth_to_points_3d()` → `seg/target_cloud` 발행.
   - 유효 타깃이나 점이 없을 때도 `publish_empty_cloud:=true`면 빈 `PointCloud2`를 발행해 파이프라인 생존 여부를 구분 가능.
6. `publish_detections_3d:=true`면 각 `det`(최대 `max_objects_3d`)에 대해 `mask_depth_to_points_3d()` + `build_object_3d()`를 실행해 `seg/detections_3d` 발행.
7. 출력 헤더는 `depth_msg.header.stamp`, `depth_msg.header.frame_id or label_msg.header.frame_id`를 유지.

---

## 5. 주요 파라미터 (`config/mask_to_3d_params.yaml`)

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `max_depth_dt_s` | `0.10` | `seg` 스탬프 대비 Depth 링 버퍼 최근접 허용 시간차 [s] |
| `depth_buffer_size` | `15` | Depth 링 버퍼 최대 보관 프레임 수 |
| `erode_px` | `3` | 마스크 경계 침식 반경 [px] |
| `min_depth_m` / `max_depth_m` | `0.15` / `4.0` | 유효 깊이 범위 [m] (D455 실기는 `min_depth_m:=0.45~0.52` 권장) |
| `iqr_k` / `min_iqr_m` | `1.5` / `0.01` | Z축 IQR 이상치 제거 계수 및 평면 하한 [m] |
| `voxel_size_m` | `0.01` | 복셀 다운샘플 간격 [m] (`0.0`이면 비활성) |
| `min_points` | `20` | 최소 유효 점 수 (침식·IQR 폴백 기준) |
| `target_select_mode` | `"highest_score"` | `highest_score` / `class_name` / `center` / `point_uv` |
| `target_class` | `""` | `class_name` 모드 대상 라벨 |
| `publish_detections_3d` | `true` | 전체 객체 `seg/detections_3d` 발행 여부 |
| `max_objects_3d` | `20` | 프레임당 3D 복원 최대 객체 수 (CPU 부하 제한) |
| `publish_empty_cloud` | `false` | 타깃 미검출 시 빈 `PointCloud2` 발행 여부 |
| `use_sensor_qos` | `true` | `qos_profile_sensor_data` 사용 여부 |

---

## 6. 검증 계획

1. **단위·합성 토픽 종단간 테스트 (`test/test_mask_to_3d_node.py`)**
   - `test_fixtures.make_synthetic_rgbd_box()`로 합성 `label_map`, `detections`, `depth`(`16UC1`), `camera_info`, `target_uv`를 발행 → `mask_to_3d_node`가 `seg/target_cloud`와 `seg/detections_3d`를 정확한 중심/크기로 발행하는지 확인
   - 해상도 불일치 스킵 및 `point_uv` 타깃 변경 동작 확인
2. **실기 D455 / Isaac Sim 테스트 (연결 시)**
   - `seg_rgbd.launch.py`로 `/camera/color/image_raw` + `/camera/aligned_depth_to_color/image_raw` + `/camera/aligned_depth_to_color/camera_info` 리매핑 후 RViz2에서 `seg/target_cloud` 정합 확인
