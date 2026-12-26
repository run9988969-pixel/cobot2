# Vendored Package Note

- **Package**: `universal_seg_tools`
- **Source snapshot**: `3317ec1` (2026-12-24)
- **Notes for `cobot2`**:
  - `cv_bridge` 미사용(순수 NumPy ↔ ROS 2 메시지 변환).
  - 손목 카메라(D435i) 적용 시 `config/mask_to_3d_params.yaml`의 `min_depth_m`을 실물 최소 깊이 특성(`~0.28~0.30 m` 근방)에 맞춰 조정하세요.
  - 현재 백엔드는 단일 프레임 `YOLOE` / `FastSAM`이며, 입력 depth는 비압축 `16UC1`/`32FC1` 정렬 depth 토픽 기준입니다.
