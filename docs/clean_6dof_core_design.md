# 클린시트 순수 6-DoF 파지 코어 설계 명세 (`grasp_6dof_gpg.py`)

> **목적**: 4-DoF/탁상 전제(`floor_z_m`, `support_z_m`, `body_z_cut`, `3D CC`, `2-Zone self-halo`, `corridor_blocked`, `w_clearance=20`, `heart_2d`, `is_topdown`)를 일절 포함하지 않는 **독립 순수 Python 6-DoF 파지 코어**의 계층 경계·수학 정의·검증 계획을 규정한다.
> **비교 기준선**: 기존 `grasp_selector.py` (4-DoF) 및 `grasp_6dof_selector.py` (`camera_cone`, `I-12`/`I-13`)는 무수정 동결하여 동일 스냅샷(`runs/*/*.npz`) A/B 회귀 기준으로 유지한다.

---

## 1. 계층 1 — 개념 설계 & 아키텍처 경계

### 1.1 의존성 단절 원칙

6-DoF 파지 코어는 **타깃을 어떻게 찾았는지 전혀 모른다.** 세그멘테이션(`remote_seg`), 시뮬레이션 GT(`gt_oracle`), 또는 레거시 클릭 분리(`raw_cc`)는 모두 코어 밖의 **입력 어댑터** 책임이다.

```mermaid
flowchart LR
    subgraph IN["입력 어댑터 (교체 가능)"]
        SEG["remote_seg\n(SAM2 / YOLO-Seg)"]
        GT["Gazebo GT Oracle\n(+ 깊이 노이즈)"]
        LEG["레거시 raw_cc\n(코어 밖 격리)"]
    end

    subgraph CORE["순수 6-DoF 코어 (grasp_6dof_gpg.py)\nrclpy · torch · 4-DoF 모듈 비의존"]
        S1["1. 복셀화 & 3D 법선/주곡률\n(Darboux Frame)"]
        S2["2. 후보 포즈 생성\n(-n 원뿔 × roll × 삽입 깊이)"]
        S3["3. 3D 접촉 & Antipodal\n(마찰 원뿔 힘 폐쇄)"]
        S4["4. RG2 7-링크 URDF STL\n단일 충돌 검사 (scene_cloud)"]
        S5["5. 정규화 점수화 & 정렬\nSE(3) Grasp6DCandidate[]"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    subgraph OUT["실행 계층 (cobot2_control)"]
        EXEC["단일 SE(3) 진입/인출\n(is_topdown 분기 통합 대상)"]
    end

    SEG -->|"target_cloud, scene_cloud"| S1
    GT -->|"target_cloud, scene_cloud"| S1
    LEG -.->|"호환 어댑터만"| S1
    S5 -->|"SE(3) GraspCandidate[]"| EXEC
```

### 1.2 명시적으로 배제한 4-DoF 레거시 가정

| 배제 항목 | 기존 위치 | 배제 이유 | 대체 수단 |
| :--- | :--- | :--- | :--- |
| `floor_z_m` / `support_z_m` / `body_z_cut` | `grasp_geometry.py`, `grasp_6dof_selector.py` | 수평면(`Z=const`) 위에만 물체가 있다는 탁상 가정 (벽면·경사·선반 측면에서 붕괴) | `scene_cloud` 전체와 `RG2 7-링크 STL` 직접 충돌 검사 |
| `above_2d` / `3D CC(14mm)` / `2-Zone self-halo` | `grasp_geometry.py` | 세그멘테이션 없는 클릭 폴백용 인지 휴리스틱 | 입력 어댑터 책임으로 외부 격리 (`target_cloud` / `scene_cloud` 분리) |
| `corridor_blocked` & 죽은 `w_clearance=20` | `grasp_selector.py`, `grasp_6dof_selector.py` | STL 충돌이 없던 4-DoF 시절의 2D 근사 박스 | `RG2 7-링크 STL` 단일 진실 원본 |
| `heart_2d` / `±10 mm` 2D 평면 단면 채점 | `grasp_selector.py` | 2D 투영 실루엣 중심의 휴리스틱 (3D 힘 폐쇄 미검사) | 3D 접촉점 법선 & 마찰 원뿔(Antipodal) 검사 |
| `max_world_approach_z=-0.08` 하드 컷 | `grasp_6dof_selector.py` | 팔은 위에서 아래로만 내려온다는 가정 | `scene_cloud` 충돌 검사 + *(선택)* `ik_checker` + *(선택)* 약한 중력/시선 가점 |
| `is_topdown` 이중 분기 | `planners.py`, `executor.py` | 수직/비수직을 별도 코드 경로로 유지 | 후속 통합 시 단일 `SE(3)` 진입·인출로 단순화 |

---

## 2. 계층 2 — 입출력 계약 & 수학적 명세

### 2.1 공개 인터페이스 계약 (`grasp_6dof_gpg.py`)

```python
select_grasps_gpg_6dof(
    target_cloud: np.ndarray,                 # (N, 3) float64, 대상 물체 3D 가시 표면 점군 [m] (기준 좌표계 무관)
    scene_cloud: Optional[np.ndarray] = None, # (M, 3) float64, 타깃 제외 전체 환경(바닥·박스·벽·이웃 물체) [m]
    *,
    camera_pos: Optional[Sequence[float]] = None, # (3,) 법선 방향 정렬(시점 쪽) 및 선택적 가시성 가점용
    self_filter: Optional[UrdfMeshSelfFilter] = None, # RG2 7-링크 URDF STL 모델
    ik_checker: Optional[Callable[[np.ndarray, Tuple[float, float, float, float]], bool]] = None,
    config: Optional[Gpg6DConfig] = None,
) -> Gpg6DSelection
```

- **좌표계 불변성**: `target_cloud`·`scene_cloud`·`camera_pos`만 동일한 직교 좌표계(`base_link` 등)에 있으면 된다. 코드 내부에 월드 `Z` 높이 임계값이나 테이블 가정은 존재하지 않는다.
- **프레임 규약 (RG2 Tool Frame)**: `R_grasp = [x_orth, y_close, z_appr]`
  - `+z_appr`: 손바닥 → 손가락 끝 접근 방향
  - `+y_close`: 두 손가락 패드가 닫히는 방향(좌/우 대척 접촉 법선 축)
  - `+x_orth = y_close × z_appr`: 오른손 직교축

### 2.2 5단계 파이프라인 수식

#### Stage 1 — 복셀 다운샘플링 & 3D 법선 / Darboux 프레임
- `target_cloud`를 복셀 크기 `voxel_size_m` (기본 `4 mm`)으로 다운샘플링해 균일 표면 점군 `P_surf`를 생성한다.
- 각 점 `p_i ∈ P_surf`의 반경/최근접 `k=20` 이웃(`cKDTree`) 공분산 행렬 `C_i = Σ(q - q̄)(q - q̄)^T / k`의 고유분해로:
  - 최소 고유값 고유벡터 = 표면 법선 `n_i`
  - `camera_pos`가 주어지면 `(camera_pos - p_i) · n_i < 0`일 때 `n_i ← -n_i`로 **외향(카메라 쪽) 부호 정렬**
  - 중간·최대 고유값 고유벡터 = 주곡률 접선 방향 `(t1_i, t2_i)` → **Darboux 프레임 `[n_i, t1_i, t2_i]`**
  - 곡률 지표 `κ_i = λ_min / (λ_min + λ_mid + λ_max)`
- **시드 샘플링**: 가장자리 파편을 피하고 물체 전체를 고르게 덮기 위해 `P_surf`에서 **FPS(Farthest Point Sampling)**로 최대 `num_samples` (기본 `16`)개 시드 점을 선택한다.

#### Stage 2 — 후보 포즈 생성 (단일 시점 가림 보정 포함)
- 각 시드 점 `p_s`와 외향 법선 `n_s`에서:
  - 기본 접근 방향 `z_appr = -n_s` (표면을 수직으로 파고드는 방향)
  - `camera_pos`가 주어지면 시선 벡터 `v_ray = normalize(p_s - camera_pos)`도 후보에 추가하여 **가려진 원통/구 측면에서 시선 중심 정렬 파지**를 확보한다.
  - 손목 회전 `roll ∈ (-60°, -30°, 0°, 30°, 60°, 90°)`(주곡률 접선 `t1_s`를 닫힘축 기준으로 정렬)
- **단일 시점 삽입 깊이 추정**:
  - 접근축 `z_appr` 기준 원통 반경(`r_perp ≤ 22 mm`) 내 `target_cloud` 투영 범위 `[d_entry, d_far]` 계산
  - 관측 깊이 `obs_depth = d_far - d_entry`와 직교 단면 최소 폭 `w_span`의 절반을 고려해 `insert ∈ [min_insert, max_insert]` (기본 `16~38 mm`, 최대 `2`단계 스윕)로 `p_grasp = p_entry + insert * z_appr` 설정

#### Stage 3 — 3D 접촉 패드 & Antipodal(힘 폐쇄) 필터
- 후보 프레임 `R_grasp = [x_orth, y_close, z_appr]` 기준 손가락 패드 작업 체적(TCP 로컬):
  - `|x| ≤ finger_half_length_x` (`12 mm`)
  - `z ∈ [-pad_depth_back, +pad_depth_front]` (`[-36, +12] mm`)
  - `|y| ≤ max_width / 2` (`47 mm`)
- 작업 체적 안의 실제 `target_cloud` 점 집합 `Q_jaw`:
  - `|Q_jaw| < min_jaw_points` (`8`) → `no_jaw_contact` 기각
  - **양단 경계 폭**: `y_lo = percentile(Q_jaw.y, 3)`, `y_hi = percentile(Q_jaw.y, 97)`, `W = y_hi - y_lo`
    - `W < min_width_m` (`5 mm`) 또는 `W > max_width_m` (`94 mm`) → `width_out_of_range` 기각
  - **실제 패드 중앙 재정렬**: `p_grasp ← p_grasp + 0.5*(y_lo + y_hi) * y_close`
  - **양측 접촉점 & Antipodal 마찰 원뿔 검사**:
    - 좌 패드 근방 `Q_L`: `y ∈ [y_lo - 2mm, y_lo + jaw_contact_band]` (`8 mm`)
    - 우 패드 근방 `Q_R`: `y ∈ [y_hi - jaw_contact_band, y_hi + 2mm]`
    - **단일 시점 가림 대응**: 관측 점군이 한쪽만 두껍거나 양측이 모두 보이면:
      - 양측 법선 모두 존재(`|Q_L| ≥ 3, |Q_R| ≥ 3`): 마찰각 `θ_L = arccos(|n̄_L · (+y_close)|)`, `θ_R = arccos(|n̄_R · (-y_close)|)` 검사(`≤ friction_angle_deg`, 기본 `45°` → **완전 Antipodal 힘 폐쇄**)
      - 단일 시점 대칭 물체로 한쪽 패드 법선이 희박한 경우: 반대측에 가시 점이 존재하는지 확인하고 관측된 쪽 법선만 보수 가중(`observed_single_side`)으로 평가(신뢰도 감점 적용, `friction_cone_fail`과 명확히 구분)
  - **손가락 패드 깊이 확인**: `grip_dist = max(0, -percentile(Q_jaw.z, 10))` → `min_grip_dist_m` (`8 mm`) ~ `max_grip_dist_m` (`45 mm`)

#### Stage 4 — RG2 7-링크 URDF STL 단일 충돌 검사 (`scene_cloud`)
- 별도 `support_z_m`이나 `corridor_blocked` 없이, **오직 `scene_cloud` 전체(테이블·박스·벽·옆 물체·경사면 모두 포함)**에 대해:
  1. 로컬 그리퍼 바운딩 박스 사전 컷(`|x|≤0.11, |y|≤0.125, z∈[-(tip_z+pre+0.03), +0.035]`)
  2. `open_width = min(0.095, max(0.025, W + 0.022))` 파지 포즈 7-링크 STL 충돌 (`padding_m = 4 mm`) → `scene_collision_grasp`
  3. `-z_appr * 0.050 m` 사전 접근 포즈 7-링크 STL 충돌 → `scene_collision_pregrasp`
  4. 손바닥/너클 5-링크 대 `target_cloud` 자체 충돌 (`palm_collision_min_pts = 3`) → `palm_object_collision`
  5. *(선택)* `ik_checker(p_grasp, quat)` → `ik_unreachable`

#### Stage 5 — 정규화 점수화 (100점 기준, 4-DoF 항목 0개)

| 점수 항목 | 배점 | 정의 |
| :--- | ---: | :--- |
| **힘 폐쇄 (`antipodal`)** | `35` | 좌/우 법선과 닫힘축 정렬도 `0.5 * (|n̄_L · y| + |n̄_R · y|)` *(단측 가림 보정 시 상한 `0.55`)* |
| **안정 파지 깊이 (`depth`)** | `20` | `18~36 mm` 만점, `8~18 mm` 선형 감점 |
| **질량중심 모멘트암 (`center`)** | `20` | `target_cloud` 3D 중심에서 `y_close`/`x_orth` 직교 이탈 거리(`p_grasp - c_obj`)가 작을수록 고점 |
| **장애물 여유 (`clearance`)** | `15` | 로컬 `scene_cloud` 최소 이격 거리(`cKDTree`, `0 mm → 0`, `≥ 25 mm → 15`) |
| **시선/접근성 (`view_align`)** | `10` | `camera_pos` 존재 시 `max(0, z_appr · v_ray)` *(없으면 기본 `5.0`)* |

---

## 3. 검증 계획 & 전환 기준

1. **단위 테스트 (`tests/test_gpg_6dof_core.py`)**:
   - **좌표계 불변성 (핵심 검증!)**: 동일한 원통/박스 + 지지면 평면을 **수평 탁상 / 90° 벽면 / 45° 경사면**으로 회전시켜 입력했을 때, 월드 `Z` 가정 없이 **회전된 `SE(3)` 파지 결과가 정확히 동일하게 변환**되는지 검증.
   - **Antipodal 필터**: 평행 면 파지 통과, 쐐기/경사 미끄럼 자세(`> 45°`) 기각.
   - **단일 충돌 모델**: `scene_cloud` 바닥/박스/벽/이웃 물체 모두 `RG2 STL` 충돌로 기각.
   - **다회차 결정론 & 빈/소량 입력 경계 처리**.
2. **실측 스냅샷 6종 A/B 비교 (`scripts/benchmark_gpg_vs_cone.py`)**:
   - 동일 스냅샷(`runs/pineapple_3d_gif/snapshot.npz`, `runs/table_objects_snapshot/snapshot.npz`)에서 **`camera_cone` (현행 I-13)** vs **`gpg_6dof` (클린시트)** 비교:
     - `t_est_ms`, `passed / total`, `W`, `d`, `roll`, `antipodal`, `center` 오차, 기각 분포
     - 물체별 개별 2D 오버레이 + 3D 측면 PNG + `420 ms/frame` 360° 회전 GIF (`runs/gpg_vs_cone_ablation/`)
3. **전환 기준**:
   - `6/6` 물체에서 안정적인 `W`, `d`, `roll`, 무충돌 파지 및 `< 1.5 s` 연산 시간 확인 시 ROS 2 노드 옵션(`grasp_algorithm=gpg_6dof`)으로 연결하고, 실물리 Gazebo `PICK/PLACE/PRESS` 검증 후 레거시 정리를 진행한다.
