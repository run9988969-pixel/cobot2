# 4-DoF 파지·제어 파이프라인 원리 해설 리포트

- **시각화 HTML 버전**: [`report.html`](report.html)
- **기준 커밋**: `feat/robot-tasks @ 6fa564b`
- **데이터 출처**: 실기 MCAP(`bag/baseline_before_6dof/{01..04}`), Gazebo 설정(`src/cobot2_control/config/zones.yaml`)

## 0. 노드 역할 분리
- **`cobot2_hmi`**: 화면 표시·사용자 입력 전용(3D 물체 점군 미수신).
- **`segment_action_server_node` (`SegmentAtPixel.action`)**: 객체 인식·분할 서버. RGB-D 스냅샷과 클릭 픽셀 `(u, v)`로 마스크 및 3D 점군(`target_cloud`) 반환.
- **`cobot2_grasp_estimator`**: 파지점 추정 노드. `target_cloud`를 직접 받아 지지면 추정(`estimate_local_support_z_m`)과 `local_antipodal` 후보 점수화를 수행하고 결과 `GraspTarget` 1개만 발행.
- **`cobot2_task_executor`**: 웨이포인트 계획(`compute_pick_plan`), IK 사전 검사(`/motion/ikin`), `ArmStep`/`GripStep` 실행.

## Step 1. 분할·역투영
- `16UC1` Depth 스냅샷으로 전송량을 50% 절감하고, 핀홀 모델 및 `tf2` Hand-Eye 변환(`T_base_cam`)으로 `base_link` 점군을 생성.
- 시각화: `assets/step1_01_banana_on_box_rgbd.png`, `assets/step1_02_marker_on_floor_rgbd.png`, `assets/step1_01_banana_3d_cloud.png`.

## Step 2. 로컬 지지면 높이 추정 (`estimate_local_support_z_m`)
- 물체 XY AABB 바깥 `15~65 mm` 링(`floor − 10 mm ≤ Z ≤ top − 10 mm`)의 `6 mm` Z 히스토그램 최빈 평면 중앙값 사용(점유율 `≥ 20%`, 상승 `+12 mm` 초과 시 채택).
- `01_banana_on_box`: `support_z = 81.8 mm` (최빈 ±1칸 `40.6%`), `H: 116.0 → 35.6 mm`, `grip_z: 70.5 → 92.0 mm`.
- 바닥 물체(`02_marker`, `03_orange`, `04_hammer`): 모두 `3.6 mm` 유지.
- 시각화: `assets/step2_01_banana_on_box_support_ring.png`, `assets/step2_01_banana_on_box_support_hist.png`, `assets/step2_02_marker_on_floor_support_hist.png`, `assets/step2_04_hammer_next_to_driver_support_hist.png`.

## Step 3. 국소 대향 파지점·Yaw 탐색 (`local_antipodal`)
- 2D `distanceTransform` 내부 앵커(`dt_center`, `click`, `ridge_0..5`) + 조건부 `pca_global`(물체 점군에서 `12 mm` 이내일 때만 후보 편입).
- `±10 mm` 패드 띠 국소 단면 폭, 회랑 간극 탈락 필터, 100점 다기준 점수(균형 30 / 평행 30 / 회랑 20 / 콤팩트 10 / 끝단 10 / 클릭 보너스 +8).
- 시각화: `assets/step3_*_{dt_candidates,scores}.png`.

## Step 4. 5-웨이포인트 안전 계획·실행
- `transit_narrow → pick_up → pick_over → pick_above(pre_open) → pick_descend(grasp) → pick_lift`.
- 시각화: `assets/step4_waypoints_{iso,side,top}.png`, `assets/step4_waypoints_anim.gif`, `assets/step4_real_tcp_traj_*.png`.

## Step 5. 6-DoF · 확률적 DL/RL 확장 설계 (후속 단계)
- 월드 `Z` 기반 높이 변수를 후보 접근축(`u_appr`) 기준 TCP 로컬 깊이·충돌 여유(`grip_dist`)로 일반화.
- Isaac Sim 환경에서 Softmax 확률 샘플링 + 시행착오 보상 기반 학습 모델을 `grasp_selector.py`의 `ai_quality_fn` 훅으로 통합 예정.
