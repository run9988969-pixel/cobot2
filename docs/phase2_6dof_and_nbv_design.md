# Phase 2~4 설계 및 검증 문서 — 6-DoF 다중 후보 파지 · NBV 능동 인식 · BT/RL 확장

- **기준 브랜치 / 커밋**: `feat/robot-tasks` (`bc643dd` 기반 Step 2-B 노드·제어 연동 반영)
- **적용 대상**: `cobot2_perception` · `cobot2_control` *(Step 2-A/2-B 완료)*, `cobot2_orchestrator` *(Phase 3~4)*
- **단위·좌표 규약**: REP-103 SI (`m`, `rad`, `base_link` 기준; 문서 표기상 `mm`/`°` 병기)

---

## 1. 좌표계 및 역할 분리 원칙

관측 위치(카메라)와 파지 후보(그리퍼)는 **서로 다른 질문**을 다루므로 좌표계와 모듈 책임을 명확히 분리합니다.

| 계층 | 담당 역할 | 좌표계 기준 | 설명 |
|---|---|---|---|
| **관측 (NBV / Look-at)** | 카메라 시점 이동 결정 (Phase 3) | 물체 중심 구면좌표 `(r, elevation, cam_azimuth)` | 물체 반구 상의 카메라 위치에서 물체 중심을 바라보도록 `Look-at` 포즈 생성 |
| **파지 후보 생성 (6-DoF)** | 접근 방향 샘플링 (Phase 2) | **`camera_cone` (`v_ray` 시선 원뿔)** 또는 **`world_z_cone` (`base_link` 수직 원뿔)** | `v_ray = normalize(p_obj - p_cam)` 기준으로 관측면에 집중(`camera_cone`)하거나 월드 `-Z` 기준 고정(`world_z_cone`) 후 `base_link` 회전행렬 `R_grasp`로 변환 |
| **TCP 로컬 평가** | 단면 폭 · 파지 깊이 · 충돌 검사 (Phase 2) | **후보 TCP 로컬 좌표계** `[x_orth, y_close, z_appr]` | `R_grasp`로 점군을 회전해 패드 접촉 깊이(`grip_dist`), 횡단 폭 `W_loc`, 7-링크 RG2 STL 충돌을 측정 |
| **경로 실행 (Control)** | 웨이포인트 이동 · 안전 감시 (`cobot2_control`) | `base_link` (`ArmStep` + `GripStep`) | 단일 제어권 유지. 평가기(`cobot2_perception`)는 로봇을 직접 움직이지 않고 신호(`needs_nbv`)만 반환 |

> **6-DoF RG2 손끝 좌표 축 규약**:
> - `+Z_tool` (`approach_axis`): 그리퍼 손목에서 손끝·물체 내부로 들어가는 접근 방향 (수직 하향 시 `[0, 0, -1]`)
> - `+Y_tool` (`closing_axis`): 왼손/오른손 평행 핑거 개방·파지 닫힘 축
> - `+X_tool` (`orth`): `Y_tool × Z_tool` (패드 폭 방향 `±10 mm`)

---

## 2. 전체 아키텍처 (Phase 2 → Phase 3 → Phase 4)

```mermaid
flowchart TD
    A["타깃 지정 (클릭 / 시선 / 음성)"] --> B["현재 시야 점군 확보 (0회 이동 우선)"]
    B --> C["Phase 2: grasp_6dof_selector.py<br/>(6-DoF 후보 샘플링 + 7-링크 STL 충돌 필터)"]
    C --> D{"needs_nbv == False?<br/>(score >= 60.0)"}
    D -- "예 (즉시 파지)" --> E["Phase 2/Control: IK 검사 + 5-웨이포인트 실행"]
    D -- "아니오 (가림/충돌/저득점)" --> F{"NBV 예산 남음?<br/>(max_views <= 2~3)"}
    F -- "예" --> G["Phase 3: 반구 시점 이동(Look-at) → 재촬영<br/>(선택: 이전 점군과 누적)"]
    G --> C
    F -- "아니오" --> H["후순위 복구: PUSH_SLIDE (Push-to-Grasp) 또는 안전 포기·보고"]
```

- **현재 시야 우선 원칙**: 타깃이 지정됐다고 무조건 관측 자세로 먼저 이동하지 않고, 현재 시야에서 바로 유효한 6-DoF 후보가 나오면 즉시 파지해 불필요한 지연을 피합니다.
- **시점 이동 전략 (실기 vs 학습)**:
  - **실기 / 배포**: 결정적 순서(현재 시야 → 고도 상승/반대 방위 `2~3`개 후보 중 `IK + 이동 거리` 최적 시점)로 예측 가능성과 속도를 확보합니다.
  - **Isaac Sim 학습(Phase 4)**: 반구 위 초기 관측 위치와 `MOVE_TO_NBV_k` 행동을 무작위화(Domain Randomization)해 시점 의존성을 줄입니다.

---

## 3. Phase 2 상세 사양 — `grasp_6dof_selector.py` (`Step 2-A` 구현 완료)

기존 4-DoF([`grasp_selector.py`](../src/cobot2_perception/cobot2_perception/grasp_selector.py))는 기본값(`grasp_algorithm="local_antipodal"`)으로 그대로 유지하고, **`grasp_algorithm = "local_antipodal_6dof"`** (및 `"local_antipodal_6dof_world"`, `"local_antipodal_6dof_hybrid"`, `config_6d`) 옵트인 전략으로 순수 Python 모듈(`rclpy`·`torch` 비의존)을 분리 구현했습니다.

### 3.1 모듈 경계 및 기존 유틸 재사용
- **신규 도메인 모듈**: [`src/cobot2_perception/cobot2_perception/grasp_6dof_selector.py`](../src/cobot2_perception/cobot2_perception/grasp_6dof_selector.py) (`Grasp6DConfig`, `Grasp6DCandidate`, `Grasp6DSelection`, `generate_approach_directions`, `select_best_grasp_6dof`)
- **기존 유틸 재사용**:
  - `grasp_selector.py`: `_extract_interior_anchors()` (`distanceTransform` 내부 중심·능선), `_local_connected_piece()`, `AntipodalConfig`
  - `urdf_self_filter.py`: `UrdfMeshSelfFilter.from_rg2_urdf()` (7-링크 OnRobot RG2 STL `ConvexHull`), `compute_rg2_link_transforms()` (4-절 링크 FK), `filter_points_base()`, `fingertip_points_base()`, `get_world_meshes()`
  - `grasp_geometry.py`: `compute_minimal_open_width_m()`, `estimate_local_support_z_m()`, `estimate_grasp_from_cloud_base(..., camera_pos_base, config_6d, selection_6d_out)`, `estimate_grasp_from_rgbd_click(..., T_base_cam[:3, 3] 자동 전달)`
  - Facade 재노출: [`grasp_math.py`](../src/cobot2_perception/cobot2_perception/grasp_math.py), [`__init__.py`](../src/cobot2_perception/cobot2_perception/__init__.py)

### 3.2 후보 방향 샘플링 전략 (`sampling_mode`: `camera_cone` vs `world_z_cone` vs `hybrid`)

세 전략은 **접근 방향 벡터(`approach_axis`) 생성 함수 `generate_approach_directions()`만 다르고**, 나머지 파이프라인(앵커 추출 · TCP 로컬 `grip_dist` · 7-링크 URDF STL 충돌 필터 · IK 필터 · 100점 점수 · `argmax|softmax` · `needs_nbv`)을 동일하게 공유합니다.

| 항목 | 방식 A: `world_z_cone` (월드 `-Z` 원뿔) | 방식 B: `camera_cone` (시선 원뿔, 기본) |
|---|---|---|
| **중심축** | 월드 수직 하향 `[0, 0, -1]` | `v_ray = normalize(p_obj - p_cam)` (`카메라 → 물체`) |
| **방향 분포** | `tilt ∈ (0°, 20°, 38°)` × `azimuth ∈ (0°, 90°, 180°, 270°)` (9방향) | `v_ray`(`0°`) + 보너스 수직(`[0,0,-1]`) + `22°` 정오각(5) + `44°` 반위상 정오각(5) (중복 `<= 10°` 병합, 최대 12방향) + 역접근 필터(`z_appr[2] <= -0.08`) |
| **장점** | 카메라 위치 미제공 시에도 동작, IK·손목 안정적인 상방 중심 | 실제 관측면에 100% 집중해 **미관측 후면 헛후보 `0`개**, 상단 선반 아래 등 측면 파지(`~83°`) 자연 해결 |
| **조합·폴백** | `sampling_mode="hybrid"`: `camera_cone` 우선 + `world_z_cone` 합집합 후 `<= 10°` 중복 제거 | `camera_pos_base` 미제공 시 `v_ray=[0,0,-1]` 폴백 |

*(참고 개념 비교 시각화: `runs/phase2_6dof_design_compare/{method_a_world_z_cone.png, method_b_camera_cone.png}`)*

### 3.3 전처리 · TCP 로컬 `grip_dist` · 7-링크 STL 충돌 필터
1. **전처리 (`_prepare_target_and_obstacles`)**:
   - 4-DoF와 동일하게 저고도 스테레오-블리드 스커트 제거(`body_z_cut = support_z + clip(0.25 * H, 6 mm, 12 mm)`), 본체 `> 1,500` pts 시 균일 스트라이드 다운샘플링.
   - 주변 ROI(`neighbor_roi_base`)에서 바닥 노이즈(`z < support_z + 6 mm`) 및 원거리(`> 28 cm`)를 제외한 뒤 `4 mm` 복셀 다운샘플링 + `scipy.spatial.cKDTree` 구축.
2. **TCP 로컬 변환 & `grip_dist` (`_compute_anchor_grasp_center`, `_evaluate_candidate_pose`)**:
   - 각 내부 앵커(최대 `3`개: `dt_center`/`click`/`ridge`) 주변에서 접근축 `z_appr` 방향으로 진입 표면 `p_entry` (`8%` 분위수) 탐색 후, 측면 접근(`-z_appr[2] < 0.70`) 시 상면 밀집 편향을 피한 기하학적 높이 중앙(`support_z + 0.5*H`)을 기준으로 `p_grasp` 생성.
   - 후보 회전 `R_grasp` (`roll ∈ {-60, -30, 0, 30, 60, 90}°` + 국소 PCA 부축 각도) 적용 후, RG2 손가락 패드 실질 접촉 구간(`|x_orth| <= 10 mm`, `z_tcp ∈ [-45 mm, +10 mm]`)에서 연결 조각 폭 `W_loc ∈ [5, 94] mm` 및 삽입 깊이 `grip_dist ∈ [3, 45] mm` 산출.
   - 개방 폭별 4-절 링크 손가락 끝 오프셋(`tip_z_m`: `20 mm→231.8 mm`, `50 mm→227.5 mm`, `80 mm→217.6 mm`)을 빼서 `T_base_rg2_base` 배치 (`open_width`는 손끝 하부 인접 회랑 `z_tcp ∈ [-28 mm, +10 mm]` 기준으로 제한).

### 3.4 하드 안전 필터 (단계별 탈락 사유 집계)
| 탈락 코드 | 판정 기준 | 목적 |
|---|---|---|
| `no_ray_surface` / `no_strip_points` / `no_jaw_contact` | 접근 광선 근접점 또는 패드 띠 내 유효 점(`< 6`) 부족 | 허공 파지 · 단면 결손 차단 |
| `width_out_of_range` / `grip_dist_out_of_range` | `W_loc ∉ [5, 94] mm` 또는 `grip_dist ∉ [3, 45] mm` | RG2 물리 스트로크·파지 깊이 한계 이탈 차단 |
| `corridor_blocked` | 하부 회랑 간극이 `W_loc + 8 mm` 확보 불가 | 인접 물체 사이 끼임 차단 |
| `support_collision` | 닫힘/열림/사전접근(`-50 mm`) 전체 7-링크 STL 정점 `min_z < support_z_m - 4 mm` | 기울임 접근 시 손가락·너클·손목의 바닥/박스 충돌 차단 |
| `obstacle_collision_grasp` / `obstacle_collision_pregrasp` | 파지 포즈 또는 `50 mm` 사전접근 포즈 7-링크 STL(`+4 mm` 패딩) 내 장애물 점 존재 | 이웃 물체 · 상단 선반 등 진입 경로 충돌 차단 |
| `palm_object_collision` | 손바닥·너클 5-링크(`+2 mm`) 내 대상 물체 점 `≥ 2` | 과도한 진입으로 손등/너클이 물체를 누르는 충돌 차단 |
| `ik_unreachable` *(선택 훅)* | `ik_checker_fn(p_grasp, quat_xyzw)`가 `False` 반환 | 도달 불가 포즈 사전 제거 |

> **안전 불변식**: `local_antipodal_6dof*` 실행 시 모든 6-DoF 후보가 기각(`sel6d.best is None`)되면 `pca_2d` 등 충돌 미검사 폴백으로 넘어가지 않고 **`grasp_ok=False`**와 NBV 필요 사유를 즉시 반환합니다.

### 3.5 점수화 (100점 + 클릭/AI 보정) 및 NBV·RL 공용 출력 계약
- **점수 항목 (`Grasp6DCandidate.parts`)**:
  - `center` (`25`): EDT 내부 중심 비율(`65%`) + 닫힘축 대칭 정렬(`35%`)
  - `side` (`25`): 패드 접촉 슬라이스 `x_orth` 3밴드 폭 편차(`taper_std`) 및 좌우 대칭 평행성
  - `clearance` (`25`): 지지면 여유(`min_mesh_z - (support_z - 4 mm)`, `15 mm` 포화) `50%` + 장애물 최소 거리(`25 mm` 포화) `50%`
  - `compact` (`10`): 필요 이상 넓은 대각선 절단 대신 콤팩트 폭(`15→90 mm`) 선호
  - `upright` (`15`): `world_z_cone`은 `cos(tilt)`, `camera_cone`/`hybrid`는 `0.6*cos(cam_angle) + 0.4*cos(tilt)`
  - `click` (`+6`): 클릭 지점 근접 보너스 (`30 mm` 가우시안 감쇠)
  - `ai` (`ai_quality_fn` + `ai_weight` 훅): Phase 4 학습 가치함수 결합용
- **선택 및 반환 계약 (`Grasp6DSelection`)**:
  - `best`: 선택된 최적/샘플 후보 (`sample_mode = "argmax" | "softmax"` + `softmax_temperature`, `rng_seed`)
  - `top_candidates` (상위 `10`개) · `candidate_probs` (softmax 확률 분포, 합 `1.0`)
  - `needs_nbv: bool` (`best is None` 또는 `best.score < nbv_score_threshold`, 기본 `60.0`) · `nbv_reason`, `total_evaluated`, `passed_count`, `rejected_reasons`

---

## 4. Phase 3 — Behavior Tree(BT) 기반 NBV · Push-to-Grasp 오케스트레이션

단순 `if/else`나 FSM으로 재관측·밀기·실패 복구를 묶으면 상태 전이가 빠르게 복잡해지므로, Phase 3에서는 `cobot2_orchestrator`에 경량 **Behavior Tree** (`Sequence` / `Fallback` / `Retry`) 구조를 도입합니다.

```mermaid
flowchart LR
    R["Fallback: 물체 파지 달성"] --> B1["1. 현재 시점 6-DoF 평가 & 실행<br/>(needs_nbv == False)"]
    R --> B2["2. Retry(2): NBV Look-at 이동<br/>→ 재촬영(누적) → 6-DoF 평가 & 실행"]
    R --> B3["3. PUSH_SLIDE 위치·자세 변경<br/>→ 재관측 → 6-DoF 평가 & 실행"]
    R --> B4["4. 안전 포기 · 관찰 자세 복귀 · 보고"]
```

- **모션 플래너 선택 (단순 이동 우선 → 필요 시 MoveIt 2 확장)**:
  - Phase 2~3 초기에는 기존 `ArmStep`(`MoveJ`/`MoveL` + `/motion/ikin` 사전 검사 + 안전 높이 경유 + 7-링크 RG2 충돌 검사)을 사용해 오버헤드를 최소화합니다.
  - 선반 내부·밀집 장애물 사이에서 **팔 상완/전완 링크 전체의 3D 경로 회피**가 필수 요구사항이 될 때, 제어 경계는 그대로 둔 채 모션 플래너 백엔드로 `MoveIt 2`를 선택 도입합니다.

---

## 5. Phase 4 — RL/POMDP 확장 방향 (Joint Grasp + NBV Policy)

- Phase 2의 `top_candidates` / `candidate_probs`와 Phase 3의 `nbv_view_actions`를 단일 행동 공간(`GRASP_i` ∪ `MOVE_TO_NBV_k`)으로 묶어 Isaac Sim 병렬 환경에서 학습할 수 있습니다.
- 시점 이동 액션에 작은 시간 비용 패널티(`-c_view`)를 부여하면, 정책이 **낮은 점수의 후보를 즉시 시도할지 vs 추가 시점 이동 비용을 감수하고 재관측할지** 확률적으로 판단하는 정책으로 자연스럽게 확장됩니다.
- 실기 배포 시에는 항상 7-링크 STL 충돌 필터, `/motion/ikin` 사전 검사, 외력 비상 정지(Fail-Hold) 하드 가드를 유지합니다.

---

## 6. Step 2-A 오프라인 검증 결과 및 산출물 (`2026-12-30`)

- **실행 명령 (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리)**:
  - 빌드 및 회귀 테스트: `colcon build --symlink-install --packages-select cobot2_perception && pytest tests/test_phase2_6dof.py tests/test_phase1_infra.py tests/test_segment_action.py tests/test_pick_guards.py -v` → **`26 passed` (`21.68 s`)**
  - 오프라인 비교 및 3D/RGB PNG 생성: `python3 tests/test_phase2_6dof.py --save-viz`
- **Before (4-DoF) vs After (6-DoF 방식 A/B) 정량 비교** (`runs/phase2_6dof_verify/after_6dof.json`):

| 케이스 | 4-DoF (`local_antipodal`) | 방식 A (`world_z_cone`) | 방식 B (`camera_cone`, 기본) |
|---|---|---|---|
| `01_banana_on_box` | `W=21.5 mm`, `117.9 ms` | `W=22.0 mm`, `tilt=0.0°`, `sc=100.6`, `328.9 ms` | `W=21.7 mm`, `tilt=26.1°`, `sc=100.5`, `flr_mgn=+20.8 mm`, `419.7 ms` |
| `02_marker_on_floor` | `W=24.1 mm`, `82.2 ms` | `W=31.2 mm`, `tilt=20.0°`, `sc=93.6`, `support_rej=68`, `356.1 ms` | `W=29.8 mm`, `tilt=19.0°`, `sc=92.9`, `support_rej=103`, `flr_mgn=+8.0 mm`, `433.7 ms` |
| `03_orange_on_floor_handover` | `W=71.6 mm`, `115.8 ms` | `W=70.2 mm`, `tilt=0.0°`, `sc=97.0`, `525.0 ms` | `W=70.1 mm`, `tilt=1.3°`, `cam=0.0°`, `sc=97.0`, `flr_mgn=+36.0 mm`, `659.1 ms` |
| `04_hammer_next_to_driver` | `W=23.5 mm`, `101.6 ms` | `W=23.5 mm`, `tilt=0.0°`, `sc=99.1`, `359.2 ms` | `W=23.5 mm`, `tilt=0.0°`, `sc=98.8`, `obs_d=44.8 mm`, `418.1 ms` |
| `05_flat_bar_floor_guard` | — | — | `W=28.0 mm`, `tilt=0.0°`, `sc=89.7`, `support_rej=40/58` |
| `06_overhang_shelf_cylinder` | 상단 선반 미차단 한계 | **실패 (`0/54`, `needs_nbv=True`, `obstacle=34`, `corridor=20`)** | **성공 (`9/48`, `tilt=83.2°`, `cam=0.0°`, `W=48.0 mm`, `sc=83.9`)** |

- **개별 원본 산출물 (`runs/phase2_6dof_verify/`, Git 미추적)**:
  - 정량 요약: `runs/phase2_6dof_verify/after_6dof.json`, `runs/phase2_6dof_verify/before_4dof.json`
  - 실기 4건 개별 오버레이 & 3D 7-링크 STL 포즈 PNG: `runs/phase2_6dof_verify/{01_banana_on_box, 02_marker_on_floor, 03_orange_on_floor_handover, 04_hammer_next_to_driver}_{6dof_overlay, 3d_rg2_pose}.png`
  - 합성 경계 2건 3D 7-링크 STL 포즈 PNG: `runs/phase2_6dof_verify/05_flat_bar_3d_rg2_pose.png`, `runs/phase2_6dof_verify/06_overhang_shelf_camera_cone_3d.png`
## 7. Step 2-B 노드·제어 연동 완료 요약 (`2026-12-30`)

- **인식 노드 및 근접 재관측 연동**:
  - `grasp_estimator_node.py`: Dynamic Parameter `grasp_algorithm`(`local_antipodal | local_antipodal_6dof(_world|_hybrid) | pca_2d`), `grasp_6dof_sampling_mode`, `grasp_6dof_max_approach_z`(기본 `-0.08`, 수평/벽면 작업 시 `0.0~1.0` 완화) 추가; 클릭·`remote_seg`·`RefineGrasp` 경로에 `camera_pos_base` 및 `config_6d` 전달; `needs_nbv` 진단 로그 출력.
  - `grasp_refine.py`: 기울어진 6-DoF 타깃 재관측 시 `pca_2d` 강등 대신 `local_antipodal_6dof` 유지(전체 충돌 시 `TARGET_LOST` 안전 반환).
- **제어 플래너 및 스킬 정합**:
  - `planners.py` (`compute_pick_plan`): `target.grasp_z_mm`를 `base_link` 절대 Z 계약으로 정합해 박스 위(`support_z_mm > floor_z`) 이중 합산 버그 제거(`support_z_mm + floor_gap_mm` 하한 보장).
  - `planners.py` (`apply_keep_level_pose`): 수직/근수직 파지(`|R_cur[2,2]| >= 0.85`)는 기존 `ry=180°` 유지를 보존하고, 측면 6-DoF 파지(`|R_cur[2,2]| < 0.85`)는 `ry=180°` 강제 대신 현재 기울기를 유지한 채 월드 Z축으로만 회전해 용기 전도를 방지.
  - `skills.py` (`_skill_press`): 6-DoF `quat_xyzw` 제공 시 접근축(`+Z_tool`) 기준 사전 후퇴·진입 웨이포인트 및 방향 비의존 `ForceExceed("norm", touch_force_n)` 종료 적용 (`quat_xyzw=None` 수직 경로 호환 유지).
  - 작업 영역 정책: `zones.yaml`(Gazebo)과 `zones_real.yaml`(실기) 모두 X/Y·상한 Z를 M0609 물리 반경(`±850 mm`, `max_z=850 mm`)으로 완화하고 바닥 충돌 하한(`min_z_mm`)만 유지.
- **검증 근거**:
  - `colcon build --symlink-install --packages-select cobot2_perception cobot2_control` 통과.
  - `tests/test_phase2b_integration.py`: **`5 passed in 6.47s`** (`runs/phase2b_verify/summary.json`: 측면 컵 `HANDOVER` 수평 유지 `R[2,2]=0.0`, 벽면 버튼 `PRESS` `press_above X=380.0 mm` / `ForceExceed(norm=10.00N>=6.00N)`, 3회차 무오염 완료).
  - 회귀 suite(`test_phase2_6dof`, `test_phase1_infra`, `test_segment_action`, `test_pick_guards`, `test_wave1_tasks -k "not test_ros2_combined_mock_e2e_and_mcap_roundtrip"`): 직전 전체 실행 기준 **`46 passed`** *(기등록 `test_robot_tasks` 누락 1건 제외)*.
- **다음 단계 (Phase 3)**: Gazebo/실기 6-DoF 동적 파라미터 실환경 검증 및 Phase 3 Behavior Tree 기반 NBV·`PUSH_SLIDE` 복구 루프 구현.

### Step 2-C — 벽면·경사면 버튼 표면 법선(`-normal`) 추정기 (`2026-12-30`)
- **모듈**: `src/cobot2_perception/cobot2_perception/surface_normal.py` (`rclpy`·`torch` 비의존 순수 Python; `grasp_math.py`/`__init__.py` 재노출)
- **알고리즘**: 클릭 지점 주변 3D 반경(`65 mm`) 점군에 결정적 시드 RANSAC 평면 피팅(`inlier_thresh=4 mm`, `80회`) + PCA 최소 고유벡터 정밀화를 수행해 돌출 버튼·노이즈를 배제한 벽면 정면 법선(`normal`, 부호는 카메라 방향 정렬)과 진입 자세(`z_appr = -normal`, `quat_xyzw`)를 생성. 품질 미달(`inlier < 0.45` 또는 `rms > 3.5 mm`) 시 `fallback_to_ray=True`에 한해 `camera_ray_fallback`으로 전환.
- **노드 연동**: `grasp_estimator_node.py` `_srv_estimate_grasp`에 `mode in ("surface_press", "press")` 추가(신규 토픽·JSON 없이 기존 `EstimateGrasp.srv` 재사용).
- **검증 결과** (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리):
  - `pytest tests/test_surface_normal.py tests/test_phase2b_integration.py tests/test_phase2_6dof.py -v`: **`18 passed in 10.44s`**
  - 합성 35° 사선 벽면+돌출 버튼(`+12 mm`): `normal_err = 0.172°`, `ray_diff = 34.58°`, `inlier = 0.9019`, `rms = 1.205 mm`, `_skill_press` 법선 후퇴(`|Y| < 8 mm`) 및 `ForceExceed(norm)` 종료 확인
  - 실기 D435i 테이블 패치(`02_marker_on_floor_snapshot.npz`): `tilt_from_Z = 3.64°`, `ray_diff = 17.69°`, `inlier = 0.8007`, `rms = 1.837 mm`
  - 산출물 (`runs/surface_normal_verify/`, Git 미추적): `summary.json`, `wall_button_normal_3d.png`, `real_table_normal_3d.png`
