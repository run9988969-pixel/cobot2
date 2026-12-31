# Sim-to-Real 6-DoF 파지·세그멘테이션 분리 검증 및 병목 분석 리포트

> **대상 모듈**: `cobot2_perception` (`grasp_geometry.py`, `grasp_estimator_node.py`, `grasp_6dof_selector.py`, `grasp_selector.py`, `urdf_self_filter.py`), `cobot2_control` (`task_executor_node.py`)
> **HTML 버전**: [`docs/sim_to_real_grasp_segmentation_report.html`](sim_to_real_grasp_segmentation_report.html)
> **연계 이슈**: [`docs/6dof_issue_tracker.md`](6dof_issue_tracker.md) (`I-13`)
> **검증 기준**: Gazebo Harmonic `cobot2_scene_fruits.sdf` (M0609 + RG2 + D435i `640×480`), `HEAD=ebe6d2f` + 평가 스크립트(`scripts/capture_grasp_snapshot.py`, `scripts/render_grasp_3d_gif.py`, `scripts/eval_gt_vs_cc_ablation.py`)

---

## 1. 요약 (Executive Summary)

받침대(`storage_box`, 상면 `Z=181.0 mm`) 위 `pineapple`에서 발생한 ① 사선/얕은 파지, ② 이웃 물체(`banana`/상판) 이탈, ③ `palm_object_collision` 과다 기각, ④ `RefineGrasp` 타임아웃 뒤늦은 덮어쓰기 현상을 **3D 다각도 시각화(GIF)**와 **6개 물체 × 3모드(`raw_cc` / `gt_oracle` / `gt_oracle_noisy`) 분리 실험**으로 규명했다.

| 핵심 발견 | 정량 근거 | 영향 범위 |
| :--- | :--- | :--- |
| **1. 비-seg 클릭 모드 3D CC 상판 병합** | 박스 위 3종 `raw_cc` 점군 수 `27,346~37,395`(정상 `3,601~5,493`), `support_z=99.0 mm` 오인식 → `pineapple` `palm_object_collision=131/349` | `remote_seg` 미가동 시 지지면(박스/선반) 위 물체 전반 |
| **2. GT 마스크 분리 시 6-DoF 코어 정상 동작** | `pineapple` `gt_oracle`: `support_z=181.0 mm` 자동 복원, `palm_col: 131→2`, `W=56.0 mm`, `d=28.0 mm`, `roll=0.0°`, `cam=22.0°` (노이즈 `σ=1.5 mm` 드리프트 `0.8 mm`) | `6/6` 물체(박스 위 3 + 테이블 위 3) 모두 자연스러운 파지 산출 |
| **3. `remote_seg` / `gt_oracle` 경계 링 `corridor_blocked` 과다 기각** | `raw_cc`는 `3.0~5.5 mm` self-halo를 제거하나 `remote_seg`·`gt_oracle`은 마스크 바깥 경계가 `obs_pts`에 남아 `corridor_blocked` 급증 (`pineapple: 11→122`, `banana: 5→149`, `smartphone: 18→251`, 통과 `2/381`) | 세그멘테이션 기반 6-DoF 운영 경로(`grasp_estimator_node._backproject_roi_around_mask`) |
| **4. 진짜 연산 병목은 `pts_obj`가 아닌 전 후보 STL 충돌 검사** | `gt_oracle`로 점군을 1/5로 줄여도 `t_est=1.64~4.39 s` (`orange raw_cc=6.98 s`). `cProfile`: `filter_points_base` `32%` + `evaluate_plane_cross_section` `22%` + `compute_rg2_link_transforms` `13%` | `RefineGrasp` `3.5 s` 타임아웃 초과 및 뒤늦은 `/cobot2/primary_target` 덮어쓰기 |
| **5. 화각 내 로봇 본체 혼입** | `orange` 좌하단에 로봇 숄더/링크가 찍히며 `obstacle_collision_grasp=95~157`건 기각 | 비-정면 시점에서 본체가 화각에 들어오는 실기/시뮬 공통 상황 |

---

## 2. 계층 1 — 개념 요약 (파이프라인 구조 & 단일 시점 가시성)

### 2.1 비-seg 클릭 모드 vs `remote_seg` vs 평가용 `gt_oracle` 경계

```mermaid
flowchart LR
    D["단일 시점 D435i RGB-D\n(640x480 depth_m + TF)"] --> CC["비-seg 클릭 모드\n(grasp_geometry.py)"]
    D --> SEG["remote_seg 모드\n(grasp_estimator_node.py)"]
    D --> GT["평가 하네스 gt_oracle\n(scripts/eval_gt_vs_cc_ablation.py)"]

    CC -->|"floor_z+4mm 위\n3D CC (edge_jump=14mm)\n[박스 상판 병합 발생!]"| CORE["estimate_grasp_from_cloud_base()\n+ select_best_grasp_6dof()"]
    SEG -->|"마스크 점군 직입력\n+ ROI 역투영 (self-halo 누락!)"| CORE
    GT -->|"역투영 가시 점군 중\nSDF 체적 필터 (+3mm)\n[GT+노이즈 분리 검증]"| CORE

    CORE --> SUP["estimate_local_support_z_m()\n(링 Z 히스토그램 최빈 평면)"]
    CORE --> STL["RG2 7-링크 URDF STL\n충돌·회랑폭 검사"]
```

- **`segment_3d_depth_connected_components()`는 비-seg 클릭 모드에서만 호출**된다(`grasp_geometry.py#L702`).
- `remote_seg` 모드(`grasp_estimator_node.py#L1165-L1185`)는 마스크 점군을 곧바로 `estimate_grasp_from_cloud_base()`로 전달하므로 상판 병합이 일어나지 않는다.
- `estimate_local_support_z_m()`(`grasp_geometry.py#L306-L375`)는 이미 정상 구현되어 있으며, 상판이 `pts_obj`에 빨려 들어가지 않으면 `181.0 mm`를 자동으로 복원한다.

### 2.2 역투영 GT의 단일 시점 가시성 검증

`scripts/eval_gt_vs_cc_ablation.py`의 `gt_oracle`은 메쉬 내부나 가려진 뒷면을 샘플링하지 않고, **카메라에 실제로 관측된 `depth_m` 역투영 점군**만 SDF 경계(`pad_m=0.003 m`)로 필터링한다.

| 검증 항목 (`pineapple`) | 실측값 | 해석 |
| :--- | :--- | :--- |
| 총 점군 수 | `5,493 pts` | 단일 시점 `640×480` 관측 표면 |
| 카메라 전면 향 점 (`dot((p - c), v_cam) > 0`) | `5,366 pts (97.7%)` | 전면 가시 반구 표면만 포함 |
| `dot <= -5 mm` | `66 pts (1.2%)` | 하향 시선에서 관측된 꼭지 상단 평면 |
| `Y` 범위 (중심 `340 mm`, 반지름 `32 mm`) | `305.1 ~ 363.5 mm` | 전면 `308 mm` 포함, 후면 `372 mm` 미포함 |
| `Z` 범위 (`storage_box` 상면 `181.0 mm`) | `178.4 ~ 291.2 mm` | `pad_m=3 mm` 접합 틈새 스커트는 `support_z + 2~12 mm`에서 즉시 제거 |

---

## 3. 계층 2 — 정량 실험 결과 (`6개 물체 × 3모드`)

### 3.1 실험 환경 및 조건
- **씬**: `cobot2_scene_fruits.sdf` (Gazebo Harmonic, `use_sim_time=True`, 로봇 `0 mm` 이동 스냅샷 캡처 후 원래 자세 복귀)
- **카메라 포즈**:
  - 박스 위 3종(`pineapple`, `banana`, `apple`): `cam_pos_base=[0.3471, -0.1344, 0.4494]`, `J=[-38.95, 15.20, 84.72, 48.95, 116.75, -30.93]°`
  - 테이블 위 3종(`orange`, `watermelon_slice`, `smartphone`): `cam_pos_base=[0.0249, -0.3714, 0.4494]`, `ΔJ1=-65°` (동일 높이·부각)
- **노이즈 모델 (`gt_oracle_noisy`)**: 시선 단위벡터 방향 가우시안 깊이 노이즈 `σ=1.5 mm` (`rng seed=42`)
- **알고리즘**: `local_antipodal_6dof`, `Grasp6DConfig(sampling_mode="camera_cone", include_topdown_bonus=False, min_grip_dist_m=0.008)`
- **원본 수치 JSON**:
  - `runs/gt_vs_cc_ablation/ablation_summary.json`
  - `runs/gt_vs_cc_ablation_table/ablation_summary.json`

### 3.2 전체 비교표

| 물체 (위치·형상) | 모드 | 점군 수 | `support_z` (mm) | 통과/평가 | 주요 기각 사유 | 중심 `(X, Y, Z)` (mm) | `W` (mm) | `d` (mm) | `cam`/`tilt`/`roll` (°) | `t_est` (ms) |
| :--- | :--- | ---: | ---: | ---: | :--- | :---: | ---: | ---: | :---: | ---: |
| **pineapple** | `raw_cc` | **27,346** | **99.0** | 107/349 | `palm=131`, `bad_w=64` | `(420.5, 326.2, 187.8)` | 43.4 | 35.2 | `44 / 68 / -167` | 2,048.9 |
| 박스 위 `Ø64×72` | `gt_oracle` | 5,493 | **181.0** | 117/315 | `corridor=122`, `palm=2` | **`(406.7, 334.7, 239.6)`** | **56.0** | **28.0** | **`22 / 68 / 0`** | 2,368.4 |
| GT `[410, 340, 217]` | `gt_noisy` | 5,493 | 181.0 | 118/314 | `corridor=113`, `palm=4` | `(406.9, 334.0, 239.3)` | 55.4 | 28.4 | `22 / 68 / 0` | 2,497.1 |
| **banana** | `raw_cc` | **37,395** | **99.0** | 95/386 | `bad_w=220`, `palm=27` | `(371.0, 219.8, 199.4)` | 32.4 | 30.5 | `44 / 64 / 0` | 1,765.2 |
| 박스 위 `Ø28` 곡면 | `gt_oracle` | 5,112 | **181.0** | 35/390 | `corridor=149`, `sup=125` | `(349.1, 211.2, 191.6)` | **22.0** | **18.7** | `44 / 17 / -30` | 2,654.0 |
| GT `[370, 220, 195]` | `gt_noisy` | 5,112 | 181.0 | 41/389 | `corridor=139`, `sup=127` | `(367.0, 215.2, 191.7)` | 22.8 | 18.9 | `44 / 17 / -30` | 2,802.2 |
| **apple** | `raw_cc` | **31,150** | **99.0** | 88/348 | `bad_w=129`, `palm=72` | `(531.3, 315.1, 222.3)` | 58.9 | 30.8 | `44 / 43 / 60` | 1,728.7 |
| 박스 위 `Ø72` 구 | `gt_oracle` | 3,601 | **181.0** | 124/213 | `corridor=60`, `obs_pre=14` | **`(544.0, 308.5, 222.5)`** | **52.9** | **25.9** | **`44 / 48 / 0`** | 2,260.3 |
| GT `[550, 320, 217]` | `gt_noisy` | 3,601 | 181.0 | 157/264 | `corridor=63`, `obs_pre=20` | `(548.5, 312.9, 219.7)` | 62.4 | 29.9 | `22 / 54 / -30` | 2,872.8 |
| **orange** | `raw_cc` | 3,083 | 99.0 | 149/348 | `obs_g=157`, `obs_pre=39` | `(327.9, 21.9, 145.3)` | 63.3 | 31.4 | `22 / 61 / 162` | **6,978.3** |
| 테이블 `Ø74` 구 | `gt_oracle` | 3,017 | 99.0 | 81/234 | `obs_g=95`, `corridor=39` | `(331.8, 12.2, 145.4)` | 54.1 | 25.8 | `44 / 44 / 0` | 4,386.5 |
| GT `[340, 20, 136]` | `gt_noisy` | 3,017 | 99.0 | 81/233 | `obs_g=95`, `corridor=38` | `(335.8, 9.3, 143.0)` | 54.7 | 28.2 | `44 / 20 / -30` | 3,905.9 |
| **watermelon_slice** | `raw_cc` | 3,060 | 99.0 | 94/396 | `sup=190`, `obs_g=45` | `(414.8, -127.5, 118.6)` | **49.0** | **22.5** | `22 / 44 / -160` | 3,917.7 |
| 테이블 `110×52×28` | `gt_oracle` | 3,437 | 99.0 | 50/328 | `corridor=106`, `sup=92` | `(417.4, -126.4, 118.6)` | **49.2** | **22.6** | `22 / 44 / -161` | 2,696.0 |
| GT `[430, -120, 113]` | `gt_noisy` | 3,437 | 99.0 | 55/395 | `corridor=124`, `sup=115` | `(417.3, -126.5, 118.5)` | 49.1 | 22.7 | `22 / 44 / -161` | 3,120.3 |
| **smartphone** | `raw_cc` | 6,822 | 99.0 | 23/377 | `sup=223`, `bad_w=58` | `(352.3, -222.4, 104.6)` | 72.2 | 12.5 | `22 / 37 / 0` | 2,183.7 |
| 테이블 `150×72×9` | `gt_oracle` | 6,696 | 99.0 | **2**/381 | **`corridor=251`**, `sup=32` | `(360.1, -220.6, 110.5)` | 70.0 | 13.3 | `22 / 62 / 0` | 1,637.0 |
| GT `[365, -220, 104]` | `gt_noisy` | 6,696 | 99.0 | 6/381 | **`corridor=244`**, `sup=42` | `(327.1, -224.9, 105.3)` | 69.4 | 22.6 | `22 / 62 / 0` | 1,750.4 |

### 3.3 `cProfile` 연산 병목 분해 (`orange` `gt_oracle`, `234` 후보 평가)

`cProfile` 오버헤드 포함 총 `7.449 s` (비프로파일 실측 `4.386 s`):

| 함수 | 호출 수 | 누적 시간 (`cumtime`) | 비중 | 원인 |
| :--- | ---: | ---: | ---: | :--- |
| `urdf_self_filter.filter_points_base()` | 374 | `2.348 s` | **31.5%** | 통과 가능성이 있는 후보마다 `obs_pts` 전체에 7-링크 볼록껍질 내부 판정 수행 |
| `grasp_selector.evaluate_plane_cross_section()` | 234 | `1.613 s` | **21.7%** | `_local_connected_piece()`(`1.245 s`) 및 `np.quantile()`(`1.044 s`) 반복 호출 |
| `urdf_self_filter.compute_rg2_link_transforms()` | 975 | `1.003 s` | **13.5%** | `from_euler` `5,850`회, `np.eye` `12,675`회 (`_make_tf` `0.655 s`) |
| `cKDTree.query()` | 82 | `0.145 s` | 1.9% | 병목 아님 |

---

## 4. `RefineGrasp` 타임아웃·덮어쓰기 시퀀스 및 개선 설계

```mermaid
sequenceDiagram
    participant EX as task_executor_node
    participant GE as grasp_estimator_node
    participant SEL as select_best_grasp_6dof

    EX->>GE: RefineGrasp(timeout=3.5s)
    GE->>SEL: 전 후보 STL 충돌 검사 (2.3~8.8s)
    Note over EX: 3.5s 경과 -> 타임아웃 포기, 기존 타깃 유지
    SEL-->>GE: 뒤늦은 결과 반환
    Note over GE: [현 결함] client 만료 여부 미검사<br/>/cobot2/primary_target 덮어쓰기 발생!
    Note over GE: [개선안] 1) t_now - t_req > max_age 시 발행 스킵<br/>2) 1차 기하필터 -> Top-N STL 검사로 < 1.0s 단축<br/>3) _backproject_roi_around_mask self-halo 제외
```

---

## 5. 표면 단위 샘플링 대안 비교

| 비교 축 | 현재 방식 (`camera_cone` + TCP 2D 평면 단면) | 표면 패치 단위 샘플링 + 법선/방향별 `width` |
| :--- | :--- | :--- |
| 장점 | 세그 마스크가 깨끗하면 `6/6` 안정 동작, `4-DoF ⊂ 6-DoF` 호환, 단일 시점 가림 반경 보정 내장 | 곡면·비정형 물체에서 2D EDT 구멍/밀도 편향 제거, 3D 표면 법선 직접 활용 |
| 한계 | 2D 투영 평면 기반이라 강한 오목/손잡이 형상 표현 제약 | 단일 시점에는 뒷면 법선이 없어 깊이 추정 필수, `smartphone` 같은 박판은 법선이 모두 `+Z`라 효과 제한 |
| 연산 비용 | 현재 `1.6~4.4 s` (병목: 전 후보 STL 검사) | `패치 × yaw` 증가로 **2단 필터링(Top-N STL)** 선행 필수 |
| 채택 전략 | 현 파이프라인 유지 + 3대 병목 해소 우선 | 별도 실험 전략으로 추가해 동일 스냅샷 기준 A/B 비교 |

---

## 6. 시사점 및 다음 조치

1. **인지·제어 분리 검증 표준화**: 시뮬레이션에서 파지/제어 알고리즘 검증 시 `scripts/eval_gt_vs_cc_ablation.py`와 같이 **단일 시점 역투영 + Gazebo GT(+노이즈)**를 하네스에 격리해 사용한다(`cobot2_perception` 본 코드 무수정).
2. **`remote_seg` self-halo 제외**: `grasp_estimator_node._backproject_roi_around_mask()`에 물리 반경 `3.0~5.5 mm` 마스크 팽창 제외를 적용해 `corridor_blocked` 과다 기각(`smartphone 251/381` 등)을 해소한다.
3. **`RefineGrasp` 안정화 & 고속화**: 클라이언트 만료 후 stale 발행 차단 + `compute_rg2_link_transforms()`/`filter_points_base()` 캐싱·2단 필터링(Top-N STL)으로 `t_est < 1.5 s` 달성.
4. **화각 내 로봇 본체 self-filter 확장**: 손목 그리퍼(`RG2 7-링크`)뿐 아니라 로봇 팔 링크(`link_1..6`)까지 `obs_pts`에서 제외해 `orange` 같은 비-정면 시점 오탐(`obs_g=95~157`)을 차단한다.
5. **비-seg 폴백 모드 지지면 마스킹**: 세그 노드가 없는 환경에서도 박스/선반 위 물체를 다루려면 `3D CC` 전 국부 수평 평면 마스킹을 보조 기능으로 추가한다.
