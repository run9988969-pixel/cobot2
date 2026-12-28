"""근접 재관측에서 물체 대신 바닥 잡음 조각을 고르던 실기 문제(12 pts < 15)의 회귀 테스트."""
import numpy as np

from cobot2_perception.grasp_math import (
    GraspEstimate,
    build_topdown_grasp_quat,
    depth_image_to_meters,
    refine_grasp_from_close_rgbd,
)

FLOOR = 0.0036
CAM_Z = 0.3456  # 실기 로그의 클릭 좌표로 계산한 Pre-grasp(TCP Z 157 mm) 카메라 높이
FX = 910.0
T_CAM = np.array([[1.0, 0, 0, 0.306], [0, -1.0, 0, 0.044], [0, 0, -1.0, CAM_Z], [0, 0, 0, 1.0]])


def _scene(with_object=True, specks=()):
    """작업대 + 폭 20 mm, 길이 120 mm, 높이 17 mm 물체(중심 y=+0.013). specks: (x, y) 위치의 3x4 표본 조각."""
    depth = np.full((720, 1280), CAM_Z - FLOOR)
    v, u = np.mgrid[0:720, 0:1280]

    def paint(cond_fn, z):
        d = CAM_Z - z
        x, y = 0.306 + (u - 640) * d / FX, 0.044 - (v - 360) * d / FX
        depth[cond_fn(x, y)] = d

    if with_object:
        paint(lambda x, y: (abs(x - 0.335) < 0.010) & (abs(y - 0.013) < 0.060), FLOOR + 0.0169)
    for sx, sy in specks:
        d = CAM_Z - (FLOOR + 0.006)
        c = int((640 + (sx - 0.306) * FX / d) // 2 * 2)
        r = int((360 - (sy - 0.044) * FX / d) // 2 * 2)
        depth[r : r + 6, c : c + 8] = d
    return depth_image_to_meters(depth.astype(np.float32))


def _refine(depth):
    init = GraspEstimate(
        grasp_ok=True,
        name="object",
        source="rgbd_click_3d_cc_antipodal",
        position_m=(0.3353, -0.0219, 0.0205),
        quat_xyzw=build_topdown_grasp_quat(0.0),
        width_m=0.0218,
        height_m=0.0169,
    )
    return refine_grasp_from_close_rgbd(depth, (FX, FX, 640.0, 360.0), T_CAM, init, floor_z_m=FLOOR)


def test_floor_speck_near_click_does_not_replace_long_object():
    out = _refine(_scene(specks=[(0.355, -0.0219)]))
    assert out.success, out.message
    assert abs(out.refined.width_m - 0.020) < 0.004
    assert abs(out.refined.position_m[0] - 0.335) < 0.004


def test_only_specks_is_reported_as_lost():
    out = _refine(_scene(with_object=False, specks=[(0.355, -0.0219), (0.32, -0.01)]))
    assert not out.success and out.error_code == "TARGET_LOST"
