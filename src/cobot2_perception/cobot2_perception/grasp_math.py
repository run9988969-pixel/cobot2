"""Pure-Python 6-DoF RGB-D grasp geometry, corridor clearance, and 2-step pre-grasp refinement (Facade).

내부 구현은 역할별 하위 모듈로 분리되어 있으며, 기존 `cobot2_perception.grasp_math` import 경로를
100% 유지하기 위해 모든 공개/호환 심볼을 그대로 재노출합니다:
  - `grasp_types.py`: `GraspEstimate`, `RefineDiagnostics`, `RefineOutcome`, 6-DoF 쿼터니언 및 ROS 메시지 변환
  - `grasp_6dof_selector.py`: TCP 로컬 6-DoF 다중 후보 샘플링 (`camera_cone`/`world_z_cone`/`hybrid`) + 7-링크 STL 충돌 필터
  - `surface_normal.py`: 벽면·경사면 버튼 RANSAC+PCA 표면 법선 추정기 (`PRESS` 타깃 생성)
  - `grasp_geometry.py`: 3D 깊이 단차 분리, 역투영, 드래그 파지, 회랑 간극, 점군/RGB-D 파지 추정
  - `grasp_refine.py`: 2-Step 근접 재관측 (`refine_grasp_from_close_rgbd`, `refine_grasp_from_points_base`)
  - `grasp_overlay.py`: RGB 파지 오버레이 렌더링 (`render_grasp_overlay`)
"""

from __future__ import annotations

from .grasp_6dof_selector import (
    Grasp6DCandidate,
    Grasp6DConfig,
    Grasp6DSelection,
    generate_approach_directions,
    select_best_grasp_6dof,
)
from .grasp_geometry import (
    backproject_pixel_to_base,
    compute_corridor_clearance_m,
    compute_drag_grasp_base,
    compute_minimal_open_width_m,
    depth_image_to_meters,
    estimate_grasp_from_cloud_base,
    estimate_grasp_from_rgbd_click,
    pointcloud2_xyz_to_numpy,
    segment_3d_depth_connected_components,
)
from .grasp_overlay import (
    _project_base_to_px,
    render_grasp_overlay,
)
from .grasp_refine import (
    refine_grasp_from_close_rgbd,
    refine_grasp_from_points_base,
)
from .grasp_types import (
    DEFAULT_APPROACH_DIST_M,
    DEFAULT_MAX_OPEN_M,
    DEFAULT_MIN_OPEN_M,
    GraspEstimate,
    RefineDiagnostics,
    RefineOutcome,
    build_6dof_grasp_quat,
    build_topdown_grasp_quat,
    decompose_6dof_grasp_quat,
    estimate_from_ros_msg,
    estimate_to_ros_msg,
    yaw_deg_from_quat,
)
from .surface_normal import (
    SurfaceNormalConfig,
    SurfaceNormalResult,
    build_approach_quat,
    estimate_press_target_from_rgbd_click,
    fit_plane_normal_ransac,
)
