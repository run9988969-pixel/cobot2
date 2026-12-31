# 4-DoF 공통 평면 코어 기반 6-DoF 단계적 확장 명세 (`I-12`)

> 기준점 커밋 `ee6d401` 대비 `grasp_6dof_selector.py`의 이질적 채점식을 제거하고, 검증된 4-DoF(`grasp_selector.py`)의 단면·평행성·끝단 여유·질량중심 모멘트암 코어를 **접근축(`z_appr`) 직교 TCP 2D 평면 `(u_v, v_v)`**에서 그대로 재사용하도록 정석화한 문서입니다.

---

## 1. 핵심 개념 요약 (`4-DoF ⊂ 6-DoF`)

- **기존 문제**: `grasp_6dof_selector.py`가 방향만 확장한 것이 아니라 `s_center`(질량중심 모멘트암 삭제), `s_side`(5슬라이스 기울기→3밴드 편차), `s_edge`(15 mm 여유 삭제), `s_compact`(상대 최소폭→절대 `18~52 mm`), 앵커 수(`6→1`), `grip_dist`(미점수화)를 전면 교체해 병 형태(`pineapple` 2단 원통)에서 `W=13.4~58.2 mm`, `grip_dist=9.7~28.0 mm`, `GRASP_MISSED`가 발생함.
- **정석 해법**: 공통 평면 함수(`evaluate_plane_cross_section`, `compute_plane_candidate_scores`)는 **월드 XY에 묶이지 않고 임의의 `z_appr` 수직 평면 `(u_v, v_v)`에서 동작**함.
  - `z_appr = (0, 0, -1)`이면 `(u_v, v_v) = (+X, +Y)`로 **월드 XY와 항등**(`4-DoF ⊂ 6-DoF`).
  - 임의의 시선 `z_appr`에서는 TCP 직교 2D 평면으로 투영된 `(u, v)`에 **동일한 4-DoF 100점 코어**를 적용하고, **6-DoF 방향 정렬(`w_upright=8`) + 안정 깊이(`w_depth=6`)** 가점만 소폭 얹음.

---

## 2. UML 다이어그램 (`flowchart LR` · `classDiagram`)

### 2.1 공통 2D 평면 재사용 흐름도

```mermaid
flowchart LR
    PTS["base_link 물체 점군 (N×3, m)"] --> MODE{"알고리즘"}
    MODE -->|"local_antipodal\n(z_appr = -Z)"| XY["월드 XY 평면\n(u_v=+X, v_v=+Y)"]
    MODE -->|"local_antipodal_6dof\n(임의 z_appr)"| PROJ["TCP 직교 평면 투영\n_build_view_plane_basis(z_appr)"]
    XY --> CORE1["grasp_selector.py\n_extract_interior_anchors (ridge 6)"]
    PROJ --> CORE1
    CORE1 --> CORE2["evaluate_plane_cross_section()\n±10mm 스트립·5슬라이스 기울기·끝단 여유"]
    CORE2 --> CORE3["compute_plane_candidate_scores()\ncenter 30 + side 30 + corridor 20 + compact 10 + edge 10"]
    CORE3 -->|"6-DoF 확장"| EXT["+ upright(8) + depth(6)\n+ URDF 7-링크 STL 충돌 필터"]
```

### 2.2 인터페이스 · 설정 구조도

```mermaid
classDiagram
    class AntipodalConfig {
        +float strip_half_m = 0.010
        +float max_tilt_deg = 30.0
        +float edge_margin_m = 0.015
        +int max_interior_anchors = 6
        +float w_center = 30.0
        +float w_side = 30.0
        +float w_corridor = 20.0
        +float w_compact = 10.0
        +float w_edge = 10.0
    }
    class Grasp6DConfig {
        +str sampling_mode = "camera_cone"
        +int max_anchors = 6
        +float max_wall_tilt_deg = 30.0
        +float min_grip_dist_m = 0.008
        +float w_upright = 8.0
        +float w_depth = 6.0
        +bool enable_palm_object_check = True
        +int palm_collision_min_pts = 2
    }
    class PlaneCore {
        +evaluate_plane_cross_section(pts_2d, anchor_2d, u_close, u_orth, cfg)
        +compute_plane_candidate_scores(center_2d, heart_2d, reach_m, u_orth, ...)
    }
    PlaneCore ..> AntipodalConfig : uses
    Grasp6DConfig --> PlaneCore : maps onto TCP plane
```

---

## 3. 모듈별 상세 명세 (2계층)

### 3.1 `cobot2_perception` / `grasp_selector.py` (`src/cobot2_perception/cobot2_perception/grasp_selector.py`)
- **계약**:
  - `evaluate_plane_cross_section(pts_2d, anchor_2d, u_close, u_orth, *, cfg, override_width_m=None)` → `(dict | None, str | None)`: `center_2d`, `local_w`, `eff_w`, `mid_shift`, `wall_tilt_deg`(5슬라이스 `polyfit`), `edge_clear`(±8 mm 코어 양 끝 여유).
  - `compute_plane_candidate_scores(...)` → `Dict[str, float]`: `center`($30$), `side`($30$), `corridor`($20$), `compact`($10$), `edge`($10$), 선택 `click`($8$).
- **핵심 수식**:
  - $s_{\text{center}} = 30 \cdot \operatorname{clip}\!\left(1 - \frac{0.60 |(\mathbf{h}-\mathbf{c})\cdot \mathbf{u}_{\perp}| + 0.40 \|\mathbf{h}-\mathbf{c}\|_2}{\max(R, 0.015)},\,0,\,1\right)$
  - $s_{\text{side}} = 30 \cdot \operatorname{clip}\!\left(1 - \theta_{\text{wall}} / 30^\circ,\,0,\,1\right)$
  - $s_{\text{compact}} = 10 \cdot \operatorname{clip}\!\left(1 - (w - w_{\min}) / \max(w_{\text{span}}, 0.008),\,0,\,1\right)$
  - $s_{\text{edge}} = 10 \cdot \operatorname{clip}\!\left(d_{\text{edge}} / 0.015,\,0,\,1\right)$
- **영향 범위**: `local_antipodal`(4-DoF) 동작은 완전히 동일 유지, `local_antipodal_6dof`(6-DoF)가 동일 수식을 TCP 평면에서 재사용.

### 3.2 `cobot2_perception` / `grasp_6dof_selector.py` & `grasp_geometry.py`
- `_build_view_plane_basis(z_appr)`: `|z_appr.z| > 0.995`일 때 `(u_v=[1,0,0], v_v=[0,1,0])` 반환(`4-DoF ⊂ 6-DoF`).
- `_finalize_selection()`: 전체 통과 후보 확정 후 `min_w_seen`/`w_span` 기준으로 `compute_plane_candidate_scores()` 호출 + `w_upright=8.0` + `w_depth=6.0`(안정 구간 `18~36 mm` 만점, `8~18 mm` 선형 감점).
- `enable_palm_object_check` / `palm_collision_min_pts` 독립 스위치화로 3단계 충돌 Ablation 지원.
- `grasp_geometry.py`: `used_6dof=True` 표시 시 `Z상면`을 `p99`로 산출해 2단 원통에서 `Z상면 < 집기Zg` 역전 표시 해소.

---

## 4. Before / After 검증 결과

| 검증 항목 | Before (`ee6d401` / 영상) | After (`4-DoF ⊂ 6-DoF`) | 출처 |
|---|---:|---:|---|
| `box_40x90` `4-DoF` vs `6-DoF(-Z)` | (별도 채점식) | **`ΔXY=0.0 mm, ΔW=0.0 mm, ΔYaw=0.0°`** | `core4dof_ablation.json` |
| `banana_curved` `4-DoF` vs `6-DoF(-Z)` | (별도 채점식) | **`ΔXY=1.8 mm, ΔW=0.2 mm, ΔYaw=0.0°`** | `core4dof_ablation.json` |
| 오프라인 `pineapple` 5회 클릭(몸통~꼭지) | - | **전건 `Zg=236.6 mm, W=63.9 mm, d=27.5 mm, cam=0.0°`** | `core4dof_ablation.json` |
| 실물리 Gazebo `pineapple` 3회 클릭 폭 `W` | `13.4~44.8 mm` | **`51.8~57.2 mm`** (`body_low`/`body_mid` 편차 `0.2 mm`) | `gz_pineapple_e2e.json` |
| 실물리 Gazebo `pineapple` `grip_dist` | `13.9~28.0 mm` | **`25.5~26.4 mm`** (편차 `0.9 mm`) | `gz_pineapple_e2e.json` |
| 실물리 Gazebo `pineapple` `tilt` | `13.5°~69.4°` | **`70.9°~73.0°`** (편차 `2.1°`) | `gz_pineapple_e2e.json` |
| 실물리 Gazebo `pineapple` `Z상면` vs `Zg` | `255.2 < 269.7 mm` (역전) | **`289.1 >= 243.4 mm`** | `gz_pineapple_e2e.json` |
| 실물리 Gazebo `pineapple` `HANDOVER` | **`GRASP_MISSED` (`9.77 mm`)** | **`SUCCEEDED`** | `gz_pineapple_e2e.json` |
| `pytest` 회귀 (`phase1` + `phase2_6dof` + `phase2b`) | `24 passed` | **`25/25 passed`** (`test_6dof_topdown_matches_4dof_core` 추가) | 본 작업 회귀 |

- **개별 원본 해상도 시각화 (`runs/core4dof_6dof_verify/`)**:
  - [`01_pineapple_stability_before_after.png`](../runs/core4dof_6dof_verify/01_pineapple_stability_before_after.png)
  - [`02_4dof_6dof_topdown_equivalence.png`](../runs/core4dof_6dof_verify/02_4dof_6dof_topdown_equivalence.png)
  - [`gz_pineapple_centered_body_low.png`](../runs/core4dof_6dof_verify/gz_pineapple_centered_body_low.png)
  - [`gz_pineapple_centered_crown_mid.png`](../runs/core4dof_6dof_verify/gz_pineapple_centered_crown_mid.png)
  - [`gz_pineapple_centered_body_mid.png`](../runs/core4dof_6dof_verify/gz_pineapple_centered_body_mid.png)
