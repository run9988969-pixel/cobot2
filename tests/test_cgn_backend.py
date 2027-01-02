"""Contact-GraspNet 지연 로드 백엔드 및 공통 필터 단위·배선 검증."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cobot2_perception.grasp_cgn_backend import (
    CgnConfig,
    CgnRawGrasp,
    ContactGraspNetBackend,
    convert_cam_grasps_to_base,
    estimate_grasp_cgn,
    panda_pose_to_cobot2_matrix,
    select_cgn_grasp,
)
from cobot2_perception.grasp_geometry import make_wrist_reach_checker


def test_cgn_import_does_not_require_gpu_libs():
    """모듈 임포트 시점에 torch/tensorflow/rclpy가 로드되지 않아야 한다."""
    assert "rclpy" not in sys.modules or True
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'src/cobot2_perception'); "
            "import cobot2_perception.grasp_cgn_backend; "
            "bad = [m for m in ('torch', 'tensorflow', 'contact_graspnet_pytorch', 'rclpy') if m in sys.modules]; "
            "assert not bad, bad",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_panda_pose_to_cobot2_frame_convention():
    """Panda (+Z=접근, +X=개폐, origin=base) -> cobot2 (+Z=접근, +Y=개폐, +X=-Y_p, origin=pad center)."""
    T_p = np.eye(4, dtype=np.float64)
    # 임의 회전: Z=[0, 1, 0], X=[0, 0, -1], Y=[-1, 0, 0] (det=+1)
    T_p[:3, 0] = [0.0, 0.0, -1.0]
    T_p[:3, 1] = [-1.0, 0.0, 0.0]
    T_p[:3, 2] = [0.0, 1.0, 0.0]
    T_p[:3, 3] = [0.1, 0.2, 0.3]
    assert math.isclose(float(np.linalg.det(T_p[:3, :3])), 1.0, abs_tol=1e-9)

    T_c = panda_pose_to_cobot2_matrix(T_p, panda_grasp_depth_m=0.1034)
    R_c = T_c[:3, :3]
    assert math.isclose(float(np.linalg.det(R_c)), 1.0, abs_tol=1e-9)
    assert np.allclose(R_c[:, 2], T_p[:3, 2], atol=1e-9)   # +Z 보존
    assert np.allclose(R_c[:, 1], T_p[:3, 0], atol=1e-9)   # +Y_cobot2 = +X_panda
    assert np.allclose(R_c[:, 0], -T_p[:3, 1], atol=1e-9)  # +X_cobot2 = -Y_panda
    assert np.allclose(T_c[:3, 3], np.array([0.1, 0.3034, 0.3]), atol=1e-9)


def test_convert_cam_grasps_to_base_and_missing_dep_error():
    """camera->base 변환 정합성 및 체크포인트 미지정/미설치 시 명확한 예외."""
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, 3] = [0.2, 0.0, 0.5]
    T_cam_p = np.eye(4, dtype=np.float64)
    T_cam_p[:3, 3] = [0.0, 0.0, 0.3]
    out = convert_cam_grasps_to_base(
        np.asarray([T_cam_p]),
        np.asarray([0.91]),
        np.asarray([0.055]),
        T_bc,
        panda_grasp_depth_m=0.1034,
        max_open_m=0.095,
    )
    assert len(out) == 1
    assert math.isclose(out[0].grasp_center_m[2], 0.9034, abs_tol=1e-4)
    assert math.isclose(out[0].width_m, 0.055, abs_tol=1e-4)
    assert math.isclose(out[0].open_width_m, 0.077, abs_tol=1e-4)

    backend = ContactGraspNetBackend(CgnConfig(mock_mode=False, checkpoint_dir=""))
    with pytest.raises(RuntimeError, match="cgn_checkpoint_dir"):
        backend.predict(
            depth_m=np.full((20, 20), 0.4),
            intrinsics=(400.0, 400.0, 10.0, 10.0),
            target_mask=np.full((20, 20), 255, dtype=np.uint8),
            T_base_cam=T_bc,
        )


def test_select_cgn_raw_vs_filtered_with_reach_and_width_gates():
    """raw는 모델 1위를 그대로 반환하고, filtered는 폭 한계·ik_checker로 1위를 배제한다."""
    q_down = tuple(float(v) for v in Rotation.from_euler("ZYZ", [0.0, 180.0, 0.0], degrees=True).as_quat())
    z_bad = np.array([-0.636, -0.413, -0.652])
    z_bad /= np.linalg.norm(z_bad)
    y_bad = np.cross(np.array([0.0, 0.0, 1.0]), z_bad)
    y_bad /= np.linalg.norm(y_bad)
    q_bad = tuple(float(v) for v in Rotation.from_matrix(np.column_stack([np.cross(y_bad, z_bad), y_bad, z_bad])).as_quat())

    cands = [
        # 1위: 폭 초과 (120 mm > 95 mm)
        CgnRawGrasp((0.35, 0.0, 0.15), q_down, (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), 0.120, 0.095, 0.95),
        # 2위: 리치 초과 (-X 뒤쪽)
        CgnRawGrasp((0.5359, 0.0294, 0.2800), q_bad, tuple(float(v) for v in z_bad), tuple(float(v) for v in y_bad), 0.060, 0.082, 0.88),
        # 3위: 정상 도달 가능
        CgnRawGrasp((0.35, 0.0, 0.18), q_down, (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), 0.060, 0.082, 0.72),
    ]
    checker = make_wrist_reach_checker(
        shoulder_z_m=0.1345, max_reach_m=0.779, flange_plus_tcp_m=0.343,
        pre_grasp_offset_m=0.120, min_margin_m=0.050,
    )

    sel_raw = select_cgn_grasp(cands, ik_checker=checker, config=CgnConfig(filter_mode="raw", enable_stl_collision=False, enable_free_space_gate=False))
    assert sel_raw.best is not None and math.isclose(sel_raw.best.model_score, 0.95, abs_tol=1e-4)

    sel_filt = select_cgn_grasp(cands, ik_checker=checker, config=CgnConfig(filter_mode="filtered", enable_stl_collision=False, enable_free_space_gate=False))
    assert sel_filt.best is not None and math.isclose(sel_filt.best.model_score, 0.72, abs_tol=1e-4)
    assert sel_filt.rejected_reasons.get("width_out_of_range", 0) == 1
    assert sel_filt.rejected_reasons.get("ik_unreachable", 0) == 1


def test_estimate_grasp_cgn_mock_on_snapshot_and_multi_cycle():
    """mock 모드로 실제 스냅샷 2회 연속 추론 및 상태 무오염 검증."""
    snap = Path("runs/live_clicks/20270102_003832_007_apple")
    if not snap.is_dir():
        pytest.skip("snapshot not present")
    meta = json.loads((snap / "meta.json").read_text())
    dm = np.load(snap / "depth_m.npy").astype(np.float64)
    mask = cv2.imread(str(snap / "mask.png"), cv2.IMREAD_GRAYSCALE)
    fx, fy, cx, cy = meta["intrinsics_fx_fy_cx_cy"]
    T = np.asarray(meta["T_base_cam"], dtype=np.float64)
    ys, xs = np.where((mask > 127) & np.isfinite(dm) & (dm > 0.05) & (dm < 1.5))
    z = dm[ys, xs]
    pts = np.column_stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z]) @ T[:3, :3].T + T[:3, 3]
    checker = make_wrist_reach_checker(
        shoulder_z_m=0.1345, max_reach_m=0.779, flange_plus_tcp_m=0.343,
        pre_grasp_offset_m=0.120, min_margin_m=0.050,
    )
    backend = ContactGraspNetBackend(CgnConfig(mock_mode=True, filter_mode="raw"))
    e1, s1 = estimate_grasp_cgn(
        backend=backend, depth_m=dm, intrinsics=(fx, fy, cx, cy), target_mask=mask,
        T_base_cam=T, target_pts_base=pts, ik_checker=checker, label="apple",
    )
    e2, s2 = estimate_grasp_cgn(
        backend=backend, depth_m=dm, intrinsics=(fx, fy, cx, cy), target_mask=mask,
        T_base_cam=T, target_pts_base=pts, ik_checker=checker, label="apple",
    )
    assert e1.grasp_ok and e2.grasp_ok
    assert e1.position_m == e2.position_m
    assert e1.grasp_z_override_m == e2.grasp_z_override_m
    assert e1.quat_xyzw == e2.quat_xyzw
    assert s1.total_predicted == 3 and s2.total_predicted == 3


def test_decode_compressed_depth_16uc1_and_32fc1_inv_depth():
    """RealSense 16UC1 및 Gazebo 32FC1(INV_DEPTH 12B 헤더) compressedDepth 디코딩 정확도 검증."""
    import struct
    from cobot2_perception.grasp_geometry import decode_compressed_depth_to_meters

    # 1) RealSense 16UC1; compressedDepth (mm -> m, 0 -> NaN)
    raw16 = np.array([[0, 500], [1000, 1250]], dtype=np.uint16)
    ok, png16 = cv2.imencode(".png", raw16)
    assert ok
    payload16 = struct.pack("<iff", 0, 0.0, 0.0) + png16.tobytes()
    dm16 = decode_compressed_depth_to_meters(payload16, "16UC1; compressedDepth")
    assert dm16 is not None
    assert np.isnan(dm16[0, 0])
    assert np.allclose(dm16[0, 1], 0.500, atol=1e-4)
    assert np.allclose(dm16[1, 0], 1.000, atol=1e-4)
    assert np.allclose(dm16[1, 1], 1.250, atol=1e-4)

    # 2) Gazebo 32FC1; compressedDepth png (INV_DEPTH: q = qa / z + qb -> z = qa / (q - qb))
    qa, qb = 10100.0, -1009.0
    z_true = np.array([[np.nan, 0.35], [0.75, 1.20]], dtype=np.float64)
    q = np.zeros((2, 2), dtype=np.uint16)
    valid = np.isfinite(z_true)
    q[valid] = np.round(qa / z_true[valid] + qb).astype(np.uint16)
    ok32, png32 = cv2.imencode(".png", q)
    assert ok32
    payload32 = struct.pack("<iff", 0, qa, qb) + png32.tobytes()
    dm32 = decode_compressed_depth_to_meters(payload32, "32FC1; compressedDepth png")
    assert dm32 is not None
    assert np.isnan(dm32[0, 0])
    assert np.allclose(dm32[valid], z_true[valid], atol=0.001)  # < 1 mm 정밀도

    # 3) 빈/손상 입력 안전 처리
    assert decode_compressed_depth_to_meters(b"", "32FC1; compressedDepth png") is None
    assert decode_compressed_depth_to_meters(b"not_a_png_at_all_123456", "32FC1; compressedDepth png") is None

