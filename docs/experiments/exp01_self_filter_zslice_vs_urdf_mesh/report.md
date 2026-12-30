# Exp 01 — Pre-Grasp Self-Filter: `Z-slice` (Before) vs `URDF STL Mesh + tf2` (After)

## 1. 실험 목적
- 2스텝 근접 재관측(`RefineGrasp.srv`)에서 기존 `base_link` 높이 컷(`Z-slice: init_z_top + 45 mm`)의 두 가지 구조적 한계(**돌출부/높이 과소추정 물체 상단 절단**, **6-DoF 측면 접근 시 손가락 점군 누수**)를 정량·시각 재현하고, `onrobot_rg_description` 실제 충돌 STL 메쉬 + 실시간 `tf2` 7개 링크 Convex-Hull Self-Filter 적용 후 개선 효과를 검증합니다.

## 2. 정량 비교 요약 (Before → After)

| 시나리오 | 물체 보존율 (Obj Preserved) | 손가락 누수율 (Finger Leakage) | 중심 XY 오차 | 상면 Z 오차 | 필터 소요 시간 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 시나리오 A: 수직 접근 (Gazebo 실물리 머그컵) | **100.0%** → **100.0%** | **0.0%** → **0.0%** | 7.01 → 7.01 mm | 2.06 → 2.06 mm | 0.12 → 16.82 ms |
| 시나리오 B: 돌출부 높이 과소추정 (+75 mm 빨대/캡) | **83.97%** → **100.0%** | **0.0%** → **0.0%** | 0.21 → 0.21 mm | -45.45 → -14.11 mm | 0.01 → 4.19 ms |
| 시나리오 C: 6-DoF(6자유도) 수평 측면 접근 | **100.0%** → **100.0%** | **33.29%** → **0.0%** | 29.31 → 0.28 mm | -18.35 → -12.33 mm | 0.00 → 4.27 ms |

## 3. 시각 근거 산출물
- 발표용 좌우 대조 슬라이드: [`comparison_slide.png`](comparison_slide.png)
- Before 상세 대시보드: [`before_scenarios.png`](before_scenarios.png) · [`before_metrics.json`](before_metrics.json)
- After 상세 대시보드: [`after_scenarios.png`](after_scenarios.png) · [`after_metrics.json`](after_metrics.json)
- 실시간 Gazebo MCAP 에피소드 타임라인: [`mcap_dashboard.png`](mcap_dashboard.png) (`8537` msgs, 최대 외력 `19.68 N`)
