# echo_trash 2D PCA 파지 알고리즘 정리 (`cobot2` 참고·이식용)

`echo_trash`에서 실제 검증에 사용한 **2D PCA 기반 Top-Down 파지 포즈 추정** 핵심 로직을
로봇/시뮬레이터 비종속 단일 모듈([`grasp_2d_pca.py`](grasp_2d_pca.py))과 문서로 정리했습니다.

> 기존 `cobot2` 파일(`live_click.py`, `live_object.py`, `pick_lift.py`)은 수정하지 않았습니다.

---

## 1. `echo_trash` 원본 파일 위치

| 파일 (`~/workspace/echo_trash/src/echo_trash_manipulation/echo_trash_manipulation/`) | 역할 |
|---|---|
| `vision_pick/grasp_pose_estimator.py` | 2D PCA 본체 (`compute_world_xy_pca`, `normalize_pi_yaw`, `circular_mean_pi_yaw`, `build_topdown_2fgp20_rotation`, `estimate_grasp_single_frame`, `fuse_multiframe_estimates`) |
| `vision_pick/config.py` | `EstimatorConfig` 기본 파라미터 |
| `vision_pick/transforms.py` | 좌표 변환(`T_world_cam_opt`, `invert_se3`, `rotmat_to_quat_wxyz`) |
| `nodes/arm_ros_interface.py` | ROS `PointCloud2` → `estimate_grasp_pose_from_cloud()` 래퍼 |
| `planners/__init__.py` | `VisionPick2DPcaPlanner` (`BaseGraspPlanner` 어댑터) |

---

## 2. 알고리즘 단계별 원리

입력은 **로봇 베이스(`base_link`, `+Z` 위쪽, 단위 `m`) 기준으로 변환된 타깃 물체의 3D 표면 점군 `pts_base: (N, 3)`** 입니다.

### Step 1. 바닥 노이즈 제거 & Z축 IQR 이상치 제거 (`filter_floor_and_iqr`)
1. `z < floor_z_m + floor_point_margin_m` 인 바닥 근처 점을 제거합니다.
2. Z값의 $Q_1, Q_3$로 $\text{IQR} = \max(Q_3 - Q_1,\; \text{min\_iqr\_m})$ 을 구해
   $[Q_1 - k\cdot\text{IQR},\; Q_3 + k\cdot\text{IQR}]$ ($k=1.5$) 밖의 앞/뒤 튐 점을 제거합니다.
   - `min_iqr_m=0.010` 하한을 두어, 평면/양자화 깊이맵에서 $Q_1 == Q_3$일 때도 원거리 스파이크를 걸러냅니다.

### Step 2. XY 중심 추정 & Z 파지 깊이 클램핑 (`_estimate_xy_center`, `estimate_grasp_2d_pca`)
- **XY 중심**:
  - `use_min_area_rect_center=True` (기본): `cv2.minAreaRect`로 2D 외곽 박스의 중심을 구합니다(단일 시점 카메라가 비스듬히 볼 때 한쪽 면에 점이 몰려 생기는 편향을 줄임). OpenCV가 없으면 `median`으로 폴백합니다.
- **Z 높이**:
  - $z_{\text{surface}} = \text{percentile}(z,\; 75\%)$
  - $z_{\text{grasp}} = \max(z_{\text{surface}} - d_{\text{insert}},\; z_{\text{floor}} + d_{\text{clearance}})$

### Step 3. 월드 XY 평면 투영 2D PCA (`compute_world_xy_pca`)
1. 점군의 `(x, y)`만 떼어 평균을 빼고 2×2 공분산 행렬을 계산합니다.
2. `np.linalg.eigh(cov)`는 고유값을 **오름차순**으로 반환합니다:
   - **`eigvecs[:, 0]` (최소 분산 축 = 단축)**: 평행 그리퍼 **조(jaw)가 닫히는 방향**
   - **`eigvecs[:, 1]` (최대 분산 축 = 장축)**: 물체가 길게 놓인 방향
3. $\text{yaw} = \text{atan2}(v_{\text{minor},y}, v_{\text{minor},x})$를 대칭 평행 그리퍼용 **`[-π/2, +π/2]`** 범위로 정규화합니다.
4. 각 축으로 투영한 `5% ~ 95%` 퍼센타일 폭을 `width_minor_m`, `length_major_m`로 사용합니다(극단 이상치 방어).

### Step 4. Top-Down 회전 행렬 구성 (`build_topdown_rotation`)
그리퍼 좌표축 규약을 `tool_convention` 파라미터로 선택할 수 있게 분리했습니다.

| `tool_convention` | 접근 축 (월드 `[0, 0, -1]`) | 닫힘 축 | 나머지 축 | 사용 대상 |
|---|---|---|---|---|
| **`"doosan_z"`** *(기본)* | **`+Z_tcp`** | `+Y_tcp` | `+X = Y × Z` | **`cobot2` M0609 + RG2** |
| `"2fgp20_x"` | `+X_tcp` | `+Y_tcp` | `+Z = X × Y` | `echo_trash` M0609 + 2FGP20 |

### Step 5. 다중 프레임 시간 융합 (`fuse_multiframe_pca`)
정지 상태(Look-then-Move)에서 $N=3\sim8$ 프레임을 모아 흔들림과 각도 튐을 줄입니다.
- **위치**: 축별 중앙값 `np.median(positions, axis=0)`
- **안정성 게이트**: `max(std(positions)) <= max_pos_std_m` (`0.015 m`)
- **π-주기 원형 평균 Yaw**:
  $$\bar{\theta} = \frac{1}{2}\,\text{atan2}\!\left(\text{mean}(\sin 2\theta),\; \text{mean}(\cos 2\theta)\right)$$
  - 일반 산술평균이면 `+89°`와 `-89°`의 평균이 `0°`로 망가지지만, $2\theta$로 감아 평균하면 평행 그리퍼 기준 동일한 `±90°`로 정확히 수렴합니다.

---

## 3. 파라미터 비교: `echo_trash` (2FGP20) vs `cobot2` (RG2)

| 파라미터 | `echo_trash` (2FGP20 / 쓰레기봉투) | `cobot2` 기본값 (RG2 / 테이블) | 비고 |
|---|---|---|---|
| `max_gripper_open_m` | `0.330` m | **`0.095` m** | `pick_lift.py`의 `MAX_WIDTH = 95 mm`와 일치 |
| `d_insert_m` | `0.145` m | **`0.040` m** | 봉투 심층 하강 vs 일반 강체(물체별 조정 필요) |
| `finger_floor_clearance_m` | `0.110` m | **`0.020` m** | `floor_z_m` 대비 최소 안전 여유 |
| `floor_point_margin_m` | `0.025` m | **`0.015` m** | 테이블 높이 실측 후 조정 |
| `width_occlusion_scale` | `1.12` | **`1.00`** | 단일 시점 가려짐 보정 계수 |
| `tool_convention` | `"2fgp20_x"` | **`"doosan_z"`** | Doosan TCP `+Z` 하향 기준 |
| `max_pos_std_m` | `0.015` m | `0.015` m | 다중 프레임 정지 검증 기준 |

---

## 4. `cobot2` 기존 코드와 비교 · 연동 포인트

현재 [`../live_object.py`](../live_object.py)는 깊이 평면을 찾은 뒤 **10°씩 회전하며 폭이 좁고 간섭이 적은 각도를 탐색**합니다.
2D PCA는 탐색 없이 공분산 고유분해 1회로 닫힘 축을 바로 계산하므로 연산이 매우 빠릅니다.

`Pca2DResult` → `cobot2` `/selected_object` (JSON, mm/deg) 매핑:

| `Pca2DResult` | `/selected_object` 대응 | 변환 |
|---|---|---|
| `pos_m` `[x, y, z]` | `camera_mm` / 로봇 베이스 좌표 | `× 1000.0` *(단, `grasp_2d_pca` 입력을 베이스 좌표계로 먼저 변환해야 함)* |
| `width_minor_m` | `width_mm` | `× 1000.0` |
| `yaw_deg` | `angle_deg` | 그대로 (`[-90°, +90°]`) |

---

## 5. 실행 확인 (자체 테스트)

```bash
cd ~/workspace/cobot2
python3 pca_2d/grasp_2d_pca.py
```

회전된 합성 직사각형(`장축 30°`, `단축 -60°`, `폭 60 mm`, `길이 200 mm`)에 바닥 노이즈와 `0.8 m` 스파이크를 섞어, 단일 추정과 `±89°` 래핑 원형 평균을 모두 검증합니다.

## 6. 한계 및 주의사항
- **원형/정사각형 물체**: 두 고유값이 비슷해($\lambda_1 \approx \lambda_2$) 단축 방향이 프레임마다 튈 수 있으므로 다중 프레임 융합 또는 고정 각도 폴백이 필요합니다.
- **측면 가려짐**: 단일 RGB-D 시점에서는 물체 뒷면이 비어 중심과 폭이 앞쪽으로 치우칠 수 있습니다(`use_min_area_rect_center`, `width_occlusion_scale`로 완화).
- **장애물 회피 없음**: `echo_trash`의 `2D PCA` 자체는 주변 물체 간섭을 검사하지 않습니다. `cobot2`의 `side_mm`처럼 손가락 진입 영역 장애물 검사는 별도로 유지하는 것이 안전합니다.
