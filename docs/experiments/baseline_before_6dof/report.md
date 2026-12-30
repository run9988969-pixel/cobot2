# 실기 `Before` 베이스라인 리포트 — 원거리 1샷 수직 파지 및 `SegmentAtPixel.action`

- **작성일**: 2026-12-30
- **기준 커밋**: `feat/robot-tasks` (`75cd5c8`)
- **목적**: `6-DoF` 다중 후보 충돌/IK 필터 및 `Viewpoint-Aligned Active Grasp` 개선 착수 전, 현재 실기 파이프라인의 정량 지표·실패 경계·시각 산출물을 `Before` 기준선으로 고정한다.

---

## 1. 검증 환경 사양

| 항목 | 설정 |
| :--- | :--- |
| **하드웨어** | Doosan **M0609** + OnRobot **RG2** (`GripperDA_v2`, TCP Z=`208.8 mm`, 페이로드 `1.420 kg`, 얇은 고무 골무 장착) + 손목 **RealSense D435i** (`1280×720`) + 외부 **Decxin** 스테레오 카메라 (`2560×720`, `15 Hz`, `MJPG` JPEG) |
| **분산 구성** | 제어·인식·HMI 호스트 ↔ GPU 추론 호스트(`NVIDIA GeForce RTX 4060 Laptop GPU`, `8 GiB`) — 유선 LAN CycloneDDS `unicast` (`AllowMulticast=false`, `ROS_DOMAIN_ID=4`) |
| **인식 백엔드** | `segment_action_server_node` (`backend=sam2`, `sam2.1_b.pt`, `subscribe_latest_topics=false`, `16UC1` 깊이 스냅샷) + `grasp_estimator_node` (`perception_mode=remote_seg`, `remote_seg_fallback_local=false`, `floor_z_m=0.0036`, `grasp_algorithm=local_antipodal`) |
| **제어 설정** | `zones_real.yaml` (`floor_z_mm=29.5`, `min_z_mm=31.0`, `enable_closed_loop_refine=false`, `travel_speed_mm_s=35.0`, `descend_speed_mm_s=15.0`, `grip_force_n=15.0`, `safety_max_force_n=20.0`) |
| **RT 채널** | `dsr_controller2.yaml` 5ch (`50 Hz`) |
| **원본 MCAP** | `bag/baseline_before_6dof/{01..04}` *(로컬 미추적, 합계 약 `3.4 GiB`)* |

---

## 2. 정량 결과 요약 (`Before`)

모든 케이스의 타깃은 `source=segment_action:/cobot2/segment_at_pixel`로 생성되었으며, 로컬 폴백은 `0`회이다.

| 케이스 | 길이 | 실측 폭(`mm`) | 추정 폭(`mm`) | 추정 높이 `H`(`mm`) | `base` 좌표(`mm`) | 수평 반경 `r`(`mm`) | 최대 외력(`N`) | 결과 |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **`01_banana_on_box`** | `51.8 s` | — | `16.6` | **`116.0`** *(박스 미반영)* | `[474.4, 429.5, 119.6]` | **`639.9`** | `5.63` | **실패 (`APPROACH` 중단 → `IDLE`)** |
| **`02_marker_on_floor`** | `69.4 s` | `17.5` | **`17.1 ~ 17.6`** *(오차 `±0.4`)* | `16.3 ~ 16.4` | `[467.2, 110.7, 19.9]` | `480.1` | `13.60` | **완주 (`RELEASE → RETREAT → IDLE`)** |
| **`03_orange_on_floor_handover`** | `72.9 s` | `75.0` | 1차 **`6.0`** *(잎 분리)* / 2차 **`67.1`** *(`-7.9`)* | `55.4` | `[296.1, 62.8, 59.0]` | `302.7` | `17.12` | **완주 (`RELEASE → RETREAT → IDLE`)** |
| **`04_hammer_next_to_driver`** | `77.9 s` | — | 자루 `15.5 ~ 17.2` / 헤드 `26.0 ~ 26.9` | `24.1 ~ 28.2` | 자루 `[466.8, 84.0, 30.8]` / 헤드 `[553.4, 67.6, 29.6]` | `459.2 ~ 557.5` | `20.55` | **완주 (`RELEASE → RETREAT → IDLE`)** |

---

## 3. 케이스별 시각 자료

### 3.1 `01_banana_on_box` — 박스 위 원거리 대상 (`APPROACH` 실패)
![01_banana_on_box overlay](assets/01_banana_on_box_overlay.png)
![01_banana_on_box sync](assets/01_banana_on_box_sync.gif)

- **관찰**: 파지 위치·회전(`Yaw=-79°`)은 바나나 중앙에 정합되었으나, `r=639.9 mm` 원거리 수직 하향 자세(`Ry=180°`)에서 관절/IK 한계로 `APPROACH` 단계에서 정지했다. 또한 바닥 단일 평면(`floor_z_m=0.0036`) 차감으로 인해 수납박스 위 물체 높이가 `H=116.0 mm`로 과대 계산되었다.

### 3.2 `02_marker_on_floor` — 바닥 보드마커 (`±0.4 mm` 기준선)
![02_marker_on_floor overlay](assets/02_marker_on_floor_overlay.png)
![02_marker_on_floor sync](assets/02_marker_on_floor_sync.gif)

- **관찰**: 얇은 원통 물체는 측면 가림이 작아 실측 `17.5 mm` 대비 추정 `17.1~17.6 mm`로 높은 정밀도를 보였다. 배치 완료 후 `executor.py`의 `MAX_WIDTH_MM` 고정 해제 로직으로 그리퍼가 최대 폭으로 개방되었다.
- **부수 결함**: 이미지 내 `DEST place_spot`이 인접 드라이버 손잡이에 스냅되어 있으며, 이는 HMI 좌/우클릭 모두 `EstimateGrasp(role="secondary", mode="click")` 경로로 `SAM 2`를 호출하기 때문이다.

### 3.3 `03_orange_on_floor_handover` — 바닥 오렌지 (잎 분리 및 폭 과소추정)
![03_orange_on_floor_handover overlay](assets/03_orange_on_floor_handover_overlay.png)
![03_orange_on_floor_handover sync](assets/03_orange_on_floor_handover_sync.gif)

- **관찰**: 1차 클릭이 잎 영역에 닿아 `W=6.0 mm`로 세부 부품만 분리되었다. 몸통 2차 클릭에서는 `W=67.1 mm`(실측 `75.0 mm` 대비 `-7.9 mm`, `-10.5%`)로 측정되었으나, 양측 여유(`11 mm × 2`)가 더해져 최소 개방 `89 mm`로 정상 파지·전달되었다.

### 3.4 `04_hammer_next_to_driver` — 인접 공구 (드라이버 맞닿음)
![04_hammer_next_to_driver overlay](assets/04_hammer_next_to_driver_overlay.png)
![04_hammer_next_to_driver sync](assets/04_hammer_next_to_driver_sync.gif)

- **관찰**: 해머 손잡이 끝이 드라이버와 맞닿은 배치에서도 `SAM 2` + `local_antipodal`이 해머 자루(`W=15.5~17.2 mm`)와 헤드(`W=26.0~26.9 mm`)를 안정적으로 분리했고 전체 태스크를 완주했다. *(최대 외력 `20.55 N`은 `safety_max_force_n=20.0 N` 경계에 근접함.)*

---

## 4. 확인된 구조적 한계 요약 (개선 대상)

1. **원거리 수직 고정 IK 한계**: `lookout` 1샷 추정 후 수직 하향(`Ry=180°`) 자세만 시도하여 `r ≈ 640 mm` 이상 대상에서 `SHORT_STOP` 발생.
2. **단일 전역 바닥(`floor_z_m`) 가정**: 수납박스 등 단차 위 물체의 높이 `H`와 집기 높이 `Zg`가 잘못 계산됨.
3. **구형/볼록 물체 폭 과소추정 & 세부 부품 단일 점 분할**: 2.5D 자기 가림 + 마스크 침식으로 오렌지 폭이 `-10.5%` 작게 나오고, 1점 클릭이 잎에 걸리면 `6.0 mm` 소형 마스크 반환.
4. **배치 지점(`secondary`) 클릭 경로 결합**: `camera_panel.py`의 좌클릭(`2차/목표지점`)과 우클릭(`_on_right_click`) 모두 `EstimateGrasp(mode="click")` → `SAM 2`를 호출해 빈 바닥/배치 지점이 주변 물체·배경 중심으로 튐.
5. **해제 시 과도 개방**: `executor.py`의 `release`/`missed_reopen`/`recover_release`가 모두 `MAX_WIDTH_MM`으로 고정되어 인접 물체 간섭 위험 존재.
6. **HMI `원격 Seg` 탭 미연결**: 단발성 `SegmentAtPixel.action`은 상시 `/seg/overlay/compressed`를 발행하지 않아 해당 탭이 비어 있거나 고정됨.

---

## 5. 단계별 후속 개선 계획 (`Before → After` 비교 기준)

동일한 4개 케이스(위치·물체 유지)를 각 단계 완료 후 재측정해 본 리포트와 1:1 비교한다.

| 단계 | 변경 범위 | 목표 지표 |
| :--- | :--- | :--- |
| **Phase 1 (경계 결함 수정 & 국소 지지면)** | HMI `secondary`/`place_spot` 클릭을 `/cobot2/query_point_3d`로 분리 · 클릭 응답 마스크의 `/seg/overlay/compressed` 단발 갱신 · 국소 지지면(`support_z`) 기반 `H` 계산 · `release` 개방 폭 제한(`actual_w + margin`) · `/motion/ikin` 사전 도달성 검사 | `place_spot` 오프셋 `0 px`, 박스 위 바나나 `H` 정상화, 출발 전 불가 판정 |
| **Phase 2 (다중 후보 6-DoF 샘플링)** | `tilt × azimuth × yaw` 다중 후보 생성 + 7-link RG2 URDF 지지면 충돌 필터(`min_z >= support_z + clearance`) + `/motion/ikin` 필터 | 지지면 충돌 `0`건, 원거리 바나나 후보 통과율 향상 |
| **Phase 3 (`Viewpoint-Aligned Active Grasp`)** | `Coarse → Look-at Viewpoint (30~40 cm) → 광축 기준 Fine 재측정 → TOOL Z 직진 접근` + `local_antipodal` 접근 축 수직 평면 투영 일반화 | `01_banana_on_box` 완주, `03_orange` 폭 오차 축소 |
| **Phase 4 (Real-to-Sim 정합 → DL/RL)** | 2026-12-30 수집 5종 Real-to-Sim 데이터·`T_tcp_cam`·4종 RGB-D 스냅샷을 `Isaac Sim`에 반영 후 학습 기반 6-DoF 파지/RL 비교 | 동일 하드 가드 유지 상태에서 성공률 개선 검증 |

---

## 6. 산출물 및 확인 경로

- 개별 원본 해상도 PNG·메트릭 JSON: `runs/baseline_before_6dof_report/<case>/{grasp_overlay_target.png, d435i_rgb_initial.png, ext_cam_stereo_target.png, ext_cam_left_target.png, sync.gif, metrics.json}`
- 리포트 요약 JSON: `runs/baseline_before_6dof_report/summary.json`
- 문서 임베딩 자산: `docs/experiments/baseline_before_6dof/assets/`
