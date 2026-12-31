# Known Issues, Technical Debt & Backlog

2026-12-28 실기 검증 및 코드 점검에서 확인된 **미해결 과제·보류된 기술 부채·차기 마일스톤**을 간략히 정리한 문서입니다.  
*(개선 전 기준선 산출물 및 상세 HTML 리포트는 로컬 `runs/reports/index.html`, 6-DoF 전이·시뮬레이션 이슈 추적은 [6dof_issue_tracker.md](6dof_issue_tracker.md) 참조)*

## 1. 최근 해결 완료 (`2026-12-28` ~ `2026-12-31`)
- **6-DoF `PICK` 대칭화 · HMI `Zg`/별칭 수정 · `robot_guards` 외부화 (`f745d28`, `97b096e`~)**: 비수직 `PRESS` 손목 ZYZ 누적·부팅 TCP 레이스 해소, HMI `ent_zg` echo-back 가드 및 `sampling_mode` 별칭 초기화, 비수직 `PICK`의 `MoveJ` 사전 정렬 + `-approach_axis` pull-out(`fruits` 씬 실물리 `SUCCEEDED`), 임시 IK/자가충돌 가드(`ik_j3_limit_deg`, `ik_other_joint_limit_deg`, `ik_joint_weights`, `ikin_tcp_consistency_tol_mm`, `min_grip_width_mm`, `press_clearance_fallbacks_mm`)를 `zones*.yaml` `robot_guards:`로 외부화하고 `verify_ik_tcp_consistency()` 중복 제거. 상세 발견·검증·만료 조건은 [6dof_issue_tracker.md](6dof_issue_tracker.md) 참조.
- **`Constraints.copy_with()` 필드 누락 수정 · HMI `HANDOVER hybrid` & 레이아웃 교정 (`2026-12-29`)**: `Constraints.copy_with()`의 수동 16개 필드 열거를 `dataclasses.replace()`로 교체해 `enable_closed_loop_refine=False` 및 `transit_gripper_width_mm`·`finger_margin_per_side_mm` 등 5개 필드가 기본값(`True`)으로 되돌아가던 회귀 해소; HMI `HANDOVER` 해제 모드에 `hybrid`(당김·수령 확인 버튼 병행) 추가 및 기본값 전환, `2-Step 근접 재관측` 기본 체크 해제; 주/2차 타깃 소수점 `.1f` 포맷 + `wraplength` 고정 및 우측 탭 자연 높이/수동 패널 여백 조정으로 우측 잘림 및 RG2 버튼 눌림 해소.
- **범용 안전·인식·HMI 개선 이식 (`2026-12-29`)**: `GRIPPER_OCCUPIED` 실물 그리퍼 빈손 교차 검증, 초기 측정 폭 하한 개방 보정, `grasp_estimator_node` 촬영 시각(`depth_stamp`) TF 조회·실패 시 기존 `/cobot2/primary_target` 미덮어쓰기·실시간 손가락 끝/영상 멈춤 경고, HMI·`task_executor_node` `~/.ros/log` 영속 로깅, HMI 바닥 높이 서버 자동 동기화, 끊김 시 FPS `0.0` 표시, 실기 `zones_real.yaml`/`cobot2_real_app.launch.py` 기본 `enable_closed_loop_refine: false` 전환 (`grip_force_n: 15.0 N` 유지).
- **`/cobot2/emergency_stop` 직통 서비스 추가 (`3c9407f`)**: `Trigger` 기반 복구 서비스(`/cobot2/recover_place_down`, `/cobot2/recover_release`)에도 `cancel_event`를 연결해 실행 중인 Action/Service 종류와 무관하게 비상 정지 및 Fail-Hold 유지 가능. 잠재 `recover_release_here()` 오타 및 직통 정지 시 `rcl_action` 상태 전이(`EXECUTING → abort()`) 오류 함께 수정.
- **HMI 반응형 창 크기 및 전체화면 토글 (`a39a5d6`)**: 화면 비율 기반 초기 크기 적용 및 `F11`/`Esc` 토글.
- **외부 카메라(`camera_publisher`) 30 Hz 수정 (`common_ros_ws` `3bfb3e7`)**: udev 심볼릭 링크 `os.path.realpath` 판별 및 `CAP_PROP_BUFFERSIZE=2` 더블 버퍼링으로 `2560×720 MJPG @ 30.00 Hz` 확보.

## 2. 인식 · 파지 알고리즘 보류 과제
| 항목 | 현상 및 원인 | 예정 대응 방향 |
| :--- | :--- | :--- |
| **근접 2-Step(`RefineGrasp`) 깊이 오차 & 예외 폴백** | Pre-grasp(물체 상면 +12 cm)가 D435i 최소 유효 거리(`< 28 cm`)에 근접해 구형 물체에서 `Δyaw = ±75~90°` 및 폭 급감(`65.8 → 48.1 mm`) 발생 (`stage2_20261228_165009`, `164440`, `151423`). | 실기 기본 `false` 유지. 향후 실험 시: ① `REFINE_IMPLAUSIBLE`은 높이 급증(차단/상승 재확인) vs 높이·폭 급감(초기 관측값 폴백 또는 `≥ 30~35 cm` 유효 거리 밖 재관측)으로 분리 검증, ② `TARGET_LOST`는 제자리 재촬영 대신 **RGB 2D 객체 추적·정렬** 또는 유효 거리 밖 재관측 적용 (`docs/closed_loop_orchestrator_plan.md` 참조). |
| **하강 중 연속 추적 (`enable_descent_tracking`)** | 하강 중 `amovel(blend_type=1)` 실시간 XY 보정은 근거리 깊이 `RefineGrasp` 의존 시 동일 깊이 사각지대 한계 존재. | Level 3 폐루프 확장 슬롯으로 분류; 근거리 깊이 대신 **RGB 2D 추적** 연동으로 추후 검증. |
| **구형·고곡률 물체 폭 과소 추정 / `grip_depth` 과다** | 상단 시야에서 적도면이 가려져 폭이 작게 측정되며, 기본 `grip_depth_mm=75 mm`가 사과 높이(`~66 mm`)를 초과해 바닥 직전까지 하강하며 측면/바닥 반력 유발. | 폭 마진 및 물체 높이 기반 깊이 상한 보정, 시뮬레이션/실기 재검증. |
| **`PUSH_SLIDE` 밀기 열림폭 전략** | 물체 크기·형상에 따른 그리퍼 개방폭(비례 vs 고정) 정책 미확정. | 시뮬레이션 테스트 후 파라미터화. |
| **로컬 2-Step OFF 비교 검증** | `stage2_20261228_164440`/`165009`는 모두 `enable_closed_loop_refine=True`로 기록됨. | 필요 시 `2-Step OFF` + Decxin `2560×720` 비교 bag 1회 추가. |
| **6-DoF 경사 파지(`tilt > 0°`) 진입 순서 & 도달 한계** | `GripperDA_v2`(210 mm) + J5-플랜지(124 mm) = `334 mm` 툴 오프셋 상태에서, `pick_over`가 높은 `travel_z`에서 접근 자세로 선회전해 손목 J5가 외곽 반경(`> 779 mm`) 또는 베이스 기둥 사각지대로 밀리며 `DRCF 1206 NOT REACHABLE`(`SHORT_STOP`) 발생. | ① 진입 궤적 개선(상공 수직/안전 자세 접근 후 하강 전·후 저고도 경사 정렬 또는 관절 공간 보간), ② 실행 전 `/motion/ikin` 기반 도달 가능성 사전 검증 및 UI 안내 추가. |

## 3. 제어 노드(`task_executor_node`) 구조적 기술 부채 *(보류 — 기능 구현 우선)*
실제 장애 발생 여부가 미확정인 리팩터링 항목으로, 핵심 기능 구현 이후 필요 시 반영합니다.

| 항목 | 현재 구조 (`코드 좌표`) | 개선 방향 |
| :--- | :--- | :--- |
| **단일 `ReentrantCallbackGroup`** | 모든 Action·Service·Client·Sub·Timer가 단일 `self.cb_group` 공유 (`task_executor_node.py`, `MultiThreadedExecutor(6)`). `_tick_telemetry` 내부 idle 폴백 서비스 지연 시 타이머 재진입 여지 존재. | 역할별 `MutuallyExclusiveCallbackGroup` 4분리 (구독/텔레메트리, 하위 Client 응답, 제어 진입점, 비상정지/확인) + 타이머 내 동기 I/O 제거. |
| **Action 취소 시 이중 `move_stop`** | `_task_cancel_cb`와 `execute_arm_step`이 각각 `arm.stop()`을 호출해 `dsr_controller2`의 `move_stop` 전용 `cb_group_` 및 공유 `Drfl`에 중복 도달 (`executor.py#L424-L425`, `dsr_controller2.cpp#L2387,L2436`). | 취소 처리 경로에서 `move_stop` 1회만 발행하도록 가드 추가. |
| **`enable_closed_loop_refine` 이중 경로** | Dynamic Parameter(`SetParameters`)와 Action Goal 필드(`TaskGoalSpec`) 양쪽에 중복 정의. | 단일 원본(Parameter 또는 Goal)으로 통일. |
| **Future 대기 `time.sleep` 폴링** | `M0609Arm`, `RG2ActionAdapter`, `RefineGrasp`에서 콜백 스레드 내 `while not fut.done(): time.sleep(0.02)` 사용. | `threading.Event` + `add_done_callback` 이벤트 대기로 전환 또는 전용 워커 스레드 분리. |
| **기타 경미 항목** | `_srv_tare_ft` `_busy` 미검사, `TaskEventPublisher`가 `bag_recorder.py`에 동거, HMI `2-Step` 체크박스 토글 시 로컬 로그 미출력. | 관련 모듈 수정 시 함께 정리. |

## 4. 차기 마일스톤
1. **Closed-Loop 오케스트레이터 단계적 통합 ([closed_loop_orchestrator_plan.md](closed_loop_orchestrator_plan.md))**:
   - Stage A: 초기 맵(`/table/objects`) + 음성(`/voice/*`) + 시선(`/gaze/*`) 경계 어댑터 & 경량 FSM 오케스트레이터 통합 검증
   - Stage B: 음성 로컬 `Vosk` 스트리밍 기반 지시어 시선 선점(`Early Latch`)
   - Stage C: `WATCHING_IDLE` 동적 델타 갱신 + 사후 검증 + 필요 시 Behavior Tree(`py_trees`) 전환
2. **네트워크 부하 실측**: `unicast` vs `multicast` 대역폭·지연 비교.
3. **실기 작업대 설정**: `zones_real.yaml` 4모서리 좌표 티칭 및 `user_handover` 좌표 확정.
4. **Real-to-Sim 캘리브레이션**: `common_ros_ws` `real/m0609/cal/` 기반 SysID 데이터 추가 수집 및 Isaac Sim 피팅.
5. **기존 테스트 정리**: `tests/test_wave1_tasks.py`의 `test_robot_tasks` 구식 임포트 정리.
