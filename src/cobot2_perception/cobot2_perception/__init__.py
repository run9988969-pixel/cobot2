"""cobot2_perception: GT-free RGB-D 6-DoF grasp estimation and 2-step closed-loop refinement."""

from .grasp_6dof_selector import (
    Grasp6DCandidate,
    Grasp6DConfig,
    Grasp6DSelection,
    generate_approach_directions,
    select_best_grasp_6dof,
)
from .surface_normal import (
    SurfaceNormalConfig,
    SurfaceNormalResult,
    build_approach_quat,
    estimate_press_target_from_rgbd_click,
    fit_plane_normal_ransac,
)
from .grasp_math import (
    GraspEstimate,
    RefineDiagnostics,
    RefineOutcome,
    backproject_pixel_to_base,
    build_topdown_grasp_quat,
    compute_corridor_clearance_m,
    compute_drag_grasp_base,
    compute_minimal_open_width_m,
    depth_image_to_meters,
    estimate_grasp_from_cloud_base,
    estimate_grasp_from_rgbd_click,
    pointcloud2_xyz_to_numpy,
    refine_grasp_from_close_rgbd,
    refine_grasp_from_points_base,
    render_grasp_overlay,
    yaw_deg_from_quat,
)
from .pca_2d import Pca2DConfig, Pca2DResult, build_topdown_rotation, estimate_grasp_2d_pca, normalize_pi_yaw
from .urdf_self_filter import (
    RG2_LINK_NAMES,
    UrdfMeshSelfFilter,
    compute_rg2_link_transforms,
    sample_points_on_rg2_links,
)

__all__ = [
    "Grasp6DCandidate",
    "Grasp6DConfig",
    "Grasp6DSelection",
    "GraspEstimate",
    "Pca2DConfig",
    "Pca2DResult",
    "RefineOutcome",
    "SurfaceNormalConfig",
    "SurfaceNormalResult",
    "backproject_pixel_to_base",
    "build_approach_quat",
    "build_topdown_grasp_quat",
    "build_topdown_rotation",
    "compute_corridor_clearance_m",
    "compute_drag_grasp_base",
    "compute_minimal_open_width_m",
    "depth_image_to_meters",
    "estimate_grasp_2d_pca",
    "estimate_grasp_from_cloud_base",
    "estimate_grasp_from_rgbd_click",
    "estimate_press_target_from_rgbd_click",
    "fit_plane_normal_ransac",
    "generate_approach_directions",
    "normalize_pi_yaw",
    "pointcloud2_xyz_to_numpy",
    "refine_grasp_from_close_rgbd",
    "render_grasp_overlay",
    "select_best_grasp_6dof",
    "yaw_deg_from_quat",
]
