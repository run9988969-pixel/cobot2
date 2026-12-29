# model

| 파일 | 쓰는 곳 | 하는 일 |
|---|---|---|
| `yoloe-11l-seg-pf.pt` | `picture_point/yolo_shapes.py` | 이전 방식으로 객체 찾기 (`method.py`를 `yolo`로 바꿨을 때만) |
| `clip-vit-b-32.pt` | `picture_point/names.py` | 찾은 객체에 이름 붙이기 |
| `sam2.1_b.pt` | `picture_point/sam2_shapes.py`, `gaze_robot/robot_scan/gaze_sam.py` | 사진의 객체 범위 찾기, 로봇 카메라 사진에서 물건 나누기 (SAM 2) |

`*.pt`는 커서 깃에 올리지 않습니다. 다른 PC로 옮길 때는 이 폴더를 직접 복사합니다.
음성 모델(호출어, 실시간 글자)은 `resource/`에 있습니다.
