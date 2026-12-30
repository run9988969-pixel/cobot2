# model

| 파일 | 쓰는 곳 | 하는 일 |
|---|---|---|
| `yoloe-11l-seg-pf.pt` | `picture_point/yolo_shapes.py` | 이전 방식으로 객체 찾기 (`method.py`를 `yolo`로 바꿨을 때만) |
| `clip-vit-b-32.pt` | `picture_point/names.py` | 찾은 객체에 이름 붙이기 |
| `sam2.1_b.pt` | `picture_point/sam2_shapes.py`, `gaze_robot/robot_scan/gaze_sam.py` | 사진의 객체 범위 찾기, 로봇 카메라 사진에서 물건 나누기 (SAM 2) |

`yoloe-11l-seg-pf.pt`만 깃에 있습니다(Ultralytics, AGPL-3.0). 나머지 둘은 100MB가 넘어 깃에 올릴 수 없으며, `./install.sh --vision`이 공식 배포처에서 받습니다.
음성 모델(호출어, 실시간 글자)은 `resource/`에 있습니다.
