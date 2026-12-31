# 작업대에서 잰 값

지금 작업대와 웹캠에 맞춘 값입니다. 로봇, 테이블, 벽, 웹캠이 다르면 다시 재야 합니다.
`cobot2_gaze`는 이 폴더가 아니라 **시선 자료 폴더(`data_dir`)** 에서 읽으므로, 새 PC에서는 `.json`과 `.npz`를 그 폴더로 복사해 시작합니다.

| 파일 | 내용 |
| :--- | :--- |
| `workspace.json` | 테이블과 벽의 범위 (로봇 좌표, mm) |
| `webcam_prior.json` | 웹캠 위치를 찾을 때 쓰는 첫 추정값 |
| `live_table_setup.npz` | 빈 테이블 높이, 손목에서 카메라까지의 위치 |
| `live_table_clutter.npz` | 테이블에 늘 있는 전선 |
| `camera_intrinsics.json` | 웹캠 이름과 해상도별 화각 |

`cobot2_sim`의 `build_scan_world.py`도 앞의 세 종류를 실행할 때 경로로 받습니다.
