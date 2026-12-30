"""cobot2_perception: GT-free RGB-D 6-DoF grasp estimation and 2-step closed-loop refinement."""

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
    "GraspEstimate",
    "Pca2DConfig",
    "Pca2DResult",
    "RefineOutcome",
    "backproject_pixel_to_base",
    "build_topdown_grasp_quat",
    "build_topdown_rotation",
    "compute_corridor_clearance_m",
    "compute_drag_grasp_base",
    "compute_minimal_open_width_m",
    "depth_image_to_meters",
    "estimate_grasp_2d_pca",
    "estimate_grasp_from_cloud_base",
    "estimate_grasp_from_rgbd_click",
    "normalize_pi_yaw",
    "pointcloud2_xyz_to_numpy",
    "refine_grasp_from_close_rgbd",
    "render_grasp_overlay",
    "yaw_deg_from_quat",
]
