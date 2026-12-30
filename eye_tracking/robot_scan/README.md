# robot_scan: 설정 파일만 남은 폴더

스캔, 보정, 시선 프로그램은 팀 규칙(`AGENTS.md`, `docs/interface_contract.md`)에 맞춰 [`src/cobot2_gaze`](../../src/cobot2_gaze/README.md)로 옮겼습니다. 이 폴더에는 작업대에서 잰 값만 있습니다.

| 파일 | 내용 |
| :--- | :--- |
| `workspace.json` | 테이블과 벽의 범위(로봇 좌표, mm) |
| `webcam_prior.json` | 웹캠 위치를 찾을 때 쓰는 첫 추정값 |
| `live_table_setup.npz` | 빈 테이블 높이 |
| `live_table_clutter.npz` | 테이블에 늘 있는 전선 |

`cobot2_gaze`는 이 파일들을 시선 자료 폴더(`data_dir`)에서 읽고, `cobot2_sim`의 `build_scan_world.py`는 실행할 때 경로로 받습니다.

## 예전 프로그램이 간 곳
| 예전 파일 | 지금 |
| :--- | :--- |
| `scan_sweep.py`, `scan_record.py`(사진) | `cobot2_gaze`의 `scan_node` (이동은 `/cobot2/manual_move`) |
| `auto_map.py`, `fill_photos.py` | `free_space.py`, `gap_run.py` (빈 곳 더 찍기) |
| `photo_mosaic.py`, `webcam_calib.py` | `mosaic.py`, `webcam_pose.py` |
| `calib_ui.py` | `calibration_window` |
| `gaze_live.py`, `gaze_confirm.py`, `robot_look.py`, `gaze_zero.py` | `gaze_node` |
| `gaze_app.py`, `app_link.py` | `gaze_app` (아이트래킹 앱) |
| `scene_map.py` | `scene_picture.py` |
| `live_table.py` | `table_scene_node` |
| `gaze_sam.py` | `cobot2_perception`의 `segment_action_server_node` |
| `gaze_collect.py`, `evaluate.py` | `collect.py`, `accuracy.py`, `daily_report.py` |

아직 옮기지 않은 것: 정밀 지도(`fine_map.py`), 3D 지도와 전체 녹화(`build_map.py`, `view_map.py`, `scan_record.py`의 rosbag), 사람 찾기와 얼굴 가리기(`people.py`, `face_mask.py`). 옛 코드는 깃 기록 `0a2c64a`에 있습니다.
