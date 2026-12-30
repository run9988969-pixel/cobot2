"""Unit 1 검증 테스트: 정식 `SegmentAtPixel.action` 계약·백엔드·클라이언트 연동 검증.

검증 범위:
  1. 정적 경계 검사: `segment_backends.py`는 `rclpy` 비의존 순수 Python,
     `grasp_estimator_node.py`의 `mode == "remote_seg"`는 `SegmentAtPixel` ActionClient 경로 사용.
  2. 순수 Python 단위 테스트: `MockSegmentBackend` 정상/지연 취소, `backproject_mask_to_cloud_xyz` SI 정확도.
  3. 라이브 ROS 2 통합 테스트 (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리):
     - Goal 내 RGB-D 스냅샷 1:1 분할 + Feedback 3단계(`ENCODING -> SEGMENTING -> BACKPROJECTING`) + 점군 반환
     - `rgb.data`가 비어 있을 때 서버 최신 동기 캐시 폴백 동작
     - 지연(`mock_delay_s=2.0`) Goal에 대한 `Cancel` 즉시 수락 및 `CANCELED` 종료
     - 연속 `Goal 1(지연/취소) -> Goal 2(정상)` 격리(타깃 교차 오염 없음)
     - `GraspEstimatorNode`의 `/cobot2/estimate_grasp(mode="remote_seg")` 호출 종단 검증 및
       타임아웃 시 기존 `primary_target` 미덮어쓰기 확인
"""

from __future__ import annotations

import ast
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from cobot2_perception.grasp_geometry import pointcloud2_xyz_to_numpy
from cobot2_perception.segment_backends import (
    MockSegmentBackend,
    SegmentRequest,
    backproject_mask_to_cloud_xyz,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = REPO_ROOT / "runs" / "segment_action_unit1_verify_20261230.json"


def _make_synth_rgbd(w: int = 160, h: int = 120, cx: int = 80, cy: int = 60, r: int = 18, z_obj: float = 0.45):
    rgb = np.full((h, w, 3), 40, dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]
    obj_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2
    rgb[obj_mask] = (20, 180, 230)  # BGR
    depth_m = np.full((h, w), 0.55, dtype=np.float32)
    depth_m[obj_mask] = float(z_obj)
    intr = (200.0, 200.0, w / 2.0, h / 2.0)
    return rgb, depth_m, intr, obj_mask


# ---------------------------------------------------------------------------
# 1. 정적 경계 및 계층 분리 검사
# ---------------------------------------------------------------------------
def test_segment_backends_has_no_rclpy_import():
    src = (REPO_ROOT / "src/cobot2_perception/cobot2_perception/segment_backends.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    bad = [m for m in imports if m.startswith("rclpy") or m.startswith("cobot2_msgs")]
    assert not bad, f"순수 백엔드 모듈에 ROS 2 의존성이 혼입되었습니다: {bad}"


def test_grasp_estimator_remote_seg_uses_action_client():
    src = (REPO_ROOT / "src/cobot2_perception/cobot2_perception/grasp_estimator_node.py").read_text(encoding="utf-8")
    assert "SegmentAtPixel" in src
    assert "ActionClient(" in src
    assert 'if mode == "remote_seg"' in src
    assert "self._estimate_via_segment_action(" in src
    assert 'conv.encoding = "16UC1"' in src
    assert "use_latest_frame" not in (
        REPO_ROOT / "src/cobot2_msgs/action/SegmentAtPixel.action"
    ).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. 순수 Python 단위 테스트
# ---------------------------------------------------------------------------
def test_mock_backend_normal_and_cancel():
    rgb, _, _, _ = _make_synth_rgbd(cx=90, cy=50, r=16)
    req = SegmentRequest(rgb_bgr=rgb, u=90, v=50, mode="point_prompt", class_hint="cup")

    be_fast = MockSegmentBackend(delay_s=0.0)
    out = be_fast.segment(req)
    assert out.success and out.error_code == ""
    assert out.label == "cup"
    assert int(np.count_nonzero(out.mask)) > 100

    be_slow = MockSegmentBackend(delay_s=1.5)
    t0 = time.monotonic()
    cancel_flag = threading.Event()
    timer = threading.Timer(0.15, cancel_flag.set)
    timer.start()
    try:
        out_c = be_slow.segment(req, is_canceled=cancel_flag.is_set)
    finally:
        timer.cancel()
    elapsed = time.monotonic() - t0
    assert (not out_c.success) and out_c.error_code == "CANCELED"
    assert elapsed < 0.8, f"취소 응답이 너무 늦습니다: {elapsed:.3f}s"


def test_backproject_mask_si_accuracy():
    _, depth_m, intr, obj_mask = _make_synth_rgbd(cx=80, cy=60, r=18, z_obj=0.45)
    pts = backproject_mask_to_cloud_xyz(obj_mask.astype(np.uint8) * 255, depth_m, intr, erode_px=2)
    assert pts.shape[0] > 100
    assert abs(float(np.median(pts[:, 2])) - 0.45) < 1e-4
    assert abs(float(np.median(pts[:, 0]))) < 0.01
    assert abs(float(np.median(pts[:, 1]))) < 0.01


# ---------------------------------------------------------------------------
# 3. 라이브 ROS 2 통합 테스트 (LOCALHOST 격리)
# ---------------------------------------------------------------------------
def _make_ros_msgs(rgb_bgr: np.ndarray, depth_m: np.ndarray, intr, stamp, frame_id: str = "camera_color_optical_frame"):
    from sensor_msgs.msg import CameraInfo, Image

    h, w, _ = rgb_bgr.shape
    rgb_msg = Image()
    rgb_msg.header.stamp = stamp
    rgb_msg.header.frame_id = frame_id
    rgb_msg.height = h
    rgb_msg.width = w
    rgb_msg.encoding = "bgr8"
    rgb_msg.step = w * 3
    rgb_msg.data = rgb_bgr.tobytes()

    depth_msg = Image()
    depth_msg.header.stamp = stamp
    depth_msg.header.frame_id = frame_id
    depth_msg.height = h
    depth_msg.width = w
    depth_msg.encoding = "32FC1"
    depth_msg.step = w * 4
    depth_msg.data = depth_m.astype(np.float32).tobytes()

    info_msg = CameraInfo()
    info_msg.header.stamp = stamp
    info_msg.header.frame_id = frame_id
    info_msg.width = w
    info_msg.height = h
    fx, fy, cx, cy = intr
    info_msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    return rgb_msg, depth_msg, info_msg


def _wait_fut(fut, timeout_s: float = 5.0):
    evt = threading.Event()
    fut.add_done_callback(lambda _f: evt.set())
    ok = evt.wait(timeout=timeout_s)
    return ok, (fut.result() if ok else None)


def test_live_segment_action_and_grasp_estimator_integration():
    os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    import rclpy
    from cobot2_msgs.action import SegmentAtPixel
    from cobot2_msgs.srv import EstimateGrasp
    from cobot2_perception.grasp_estimator_node import GraspEstimatorNode
    from cobot2_perception.segment_action_server_node import SegmentActionServerNode
    from geometry_msgs.msg import TransformStamped
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import StaticTransformBroadcaster

    rclpy.init()
    report = {"tests": {}, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    server = None
    est_node = None
    client_node = None
    ex = None
    spin_thread = None

    try:
        # 기본값(subscribe_latest_topics=False)에서 카메라 상시 구독이 생성되지 않는지 검증
        default_srv = SegmentActionServerNode(
            parameter_overrides=[Parameter("action_name", Parameter.Type.STRING, "/cobot2/segment_default_check")]
        )
        assert default_srv._subscribe_latest is False
        sub_topics_default = {sub.topic_name for sub in default_srv.subscriptions}
        assert "/camera/color/image_raw" not in sub_topics_default
        assert "/camera/aligned_depth_to_color/image_raw" not in sub_topics_default
        assert "/camera/color/camera_info" not in sub_topics_default
        default_srv.destroy_node()

        # 빈 rgb.data 캐시 폴백 테스트용으로 subscribe_latest_topics=True 명시 활성화
        server = SegmentActionServerNode(
            parameter_overrides=[
                Parameter("backend", Parameter.Type.STRING, "mock"),
                Parameter("subscribe_latest_topics", Parameter.Type.BOOL, True),
            ]
        )

        est_node = GraspEstimatorNode()
        est_node.set_parameters([
            Parameter("perception_mode", Parameter.Type.STRING, "remote_seg"),
            Parameter("remote_seg_timeout_s", Parameter.Type.DOUBLE, 1.0),
            Parameter("remote_seg_fallback_local", Parameter.Type.BOOL, False),
            Parameter("floor_z_m", Parameter.Type.DOUBLE, 0.099),
        ])

        client_node = Node("test_segment_action_client")
        tf_br = StaticTransformBroadcaster(client_node)
        ts = TransformStamped()
        ts.header.stamp = client_node.get_clock().now().to_msg()
        ts.header.frame_id = "base_link"
        ts.child_frame_id = "camera_color_optical_frame"
        ts.transform.translation.x = 0.40
        ts.transform.translation.y = 0.00
        ts.transform.translation.z = 0.55
        # optical frame(+Z 하방)을 base_link 기준 수직 하향으로 회전 (Rx=180 deg)
        ts.transform.rotation.x = 1.0
        ts.transform.rotation.y = 0.0
        ts.transform.rotation.z = 0.0
        ts.transform.rotation.w = 0.0
        tf_br.sendTransform(ts)

        pub_rgb = client_node.create_publisher(Image, "/camera/color/image_raw", 10)
        pub_dep = client_node.create_publisher(Image, "/camera/aligned_depth_to_color/image_raw", 10)
        pub_info = client_node.create_publisher(CameraInfo, "/camera/color/camera_info", 10)
        ac = ActionClient(client_node, SegmentAtPixel, "/cobot2/segment_at_pixel")
        srv_est = client_node.create_client(EstimateGrasp, "/cobot2/estimate_grasp")

        ex = MultiThreadedExecutor(num_threads=6)
        ex.add_node(server)
        ex.add_node(est_node)
        ex.add_node(client_node)
        spin_thread = threading.Thread(target=ex.spin, daemon=True)
        spin_thread.start()

        assert ac.wait_for_server(timeout_sec=5.0)
        assert srv_est.wait_for_service(timeout_sec=5.0)

        rgb, depth_m, intr, _ = _make_synth_rgbd(cx=80, cy=60, r=18, z_obj=0.40)
        now = client_node.get_clock().now().to_msg()
        rgb_msg, dep_msg, info_msg = _make_ros_msgs(rgb, depth_m, intr, now)

        # (A) Goal 내 스냅샷 1:1 분할 + Feedback 3단계 확인
        stages = []
        goal_a = SegmentAtPixel.Goal()
        goal_a.header.stamp = now
        goal_a.header.frame_id = "camera_color_optical_frame"
        goal_a.mode = "point_prompt"
        goal_a.u = 80
        goal_a.v = 60
        goal_a.class_hint = "cup"
        goal_a.rgb = rgb_msg
        goal_a.depth = dep_msg
        goal_a.camera_info = info_msg

        ok, gh_a = _wait_fut(ac.send_goal_async(goal_a, feedback_callback=lambda m: stages.append(m.feedback.stage)))
        assert ok and gh_a.accepted
        ok, res_a = _wait_fut(gh_a.get_result_async())
        assert ok and res_a.result.success
        assert res_a.result.label == "cup"
        pts_a = pointcloud2_xyz_to_numpy(res_a.result.target_cloud)
        assert pts_a.shape[0] > 50
        assert stages == ["ENCODING", "SEGMENTING", "BACKPROJECTING"], f"예상 피드백 단계 불일치: {stages}"
        report["tests"]["snapshot_in_goal"] = {
            "passed": True,
            "stages": stages,
            "cloud_points": int(pts_a.shape[0]),
            "median_z_m": round(float(np.median(pts_a[:, 2])), 4),
        }

        # (B) 빈 rgb.data -> 서버 최신 동기 캐시 폴백 확인
        for _ in range(3):
            pub_rgb.publish(rgb_msg)
            pub_dep.publish(dep_msg)
            pub_info.publish(info_msg)
            time.sleep(0.05)

        goal_b = SegmentAtPixel.Goal()
        goal_b.header.stamp = now
        goal_b.mode = "point_prompt"
        goal_b.u = 80
        goal_b.v = 60
        goal_b.class_hint = "fallback_cup"
        ok, gh_b = _wait_fut(ac.send_goal_async(goal_b))
        assert ok and gh_b.accepted
        ok, res_b = _wait_fut(gh_b.get_result_async())
        assert ok and res_b.result.success
        assert res_b.result.target_cloud.width > 50
        report["tests"]["empty_rgb_cache_fallback"] = {
            "passed": True,
            "cloud_points": int(res_b.result.target_cloud.width),
        }

        # (C) 지연 Goal(2.0s) Cancel -> CANCELED 확인 + 후속 Goal 정상 격리
        server._backend.delay_s = 2.0
        goal_c = SegmentAtPixel.Goal()
        goal_c.mode = "point_prompt"
        goal_c.u = 80
        goal_c.v = 60
        goal_c.rgb = rgb_msg
        goal_c.depth = dep_msg
        goal_c.camera_info = info_msg
        t0 = time.monotonic()
        ok, gh_c = _wait_fut(ac.send_goal_async(goal_c))
        assert ok and gh_c.accepted
        time.sleep(0.15)
        ok_can, can_res = _wait_fut(gh_c.cancel_goal_async())
        assert ok_can and len(can_res.goals_canceling) == 1
        ok_r, res_c = _wait_fut(gh_c.get_result_async(), timeout_s=2.0)
        cancel_elapsed = time.monotonic() - t0
        assert ok_r and (not res_c.result.success) and res_c.result.error_code == "CANCELED"
        assert cancel_elapsed < 1.2, f"Cancel 종료 지연: {cancel_elapsed:.3f}s"

        # 후속 Goal 2 (정상 빠른 응답)
        server._backend.delay_s = 0.0
        goal_d = SegmentAtPixel.Goal()
        goal_d.mode = "point_prompt"
        goal_d.u = 80
        goal_d.v = 60
        goal_d.class_hint = "after_cancel"
        goal_d.rgb = rgb_msg
        goal_d.depth = dep_msg
        goal_d.camera_info = info_msg
        ok, gh_d = _wait_fut(ac.send_goal_async(goal_d))
        assert ok and gh_d.accepted
        ok, res_d = _wait_fut(gh_d.get_result_async())
        assert ok and res_d.result.success and res_d.result.label == "after_cancel"
        report["tests"]["cancel_and_next_goal_isolation"] = {
            "passed": True,
            "cancel_error_code": res_c.result.error_code,
            "cancel_elapsed_s": round(cancel_elapsed, 3),
            "next_goal_label": res_d.result.label,
        }

        # (D-0) 비압축 32FC1 깊이를 스냅샷 전송 시 16UC1(절반 용량)로 변환하는지 확인
        _rgb_snap, dep_snap, _info_snap, _cf, _ds = est_node._build_segment_snapshot_msgs()
        assert dep_snap is not None
        assert dep_snap.encoding == "16UC1"
        assert dep_snap.step == rgb.shape[1] * 2
        assert len(dep_snap.data) == rgb.shape[0] * rgb.shape[1] * 2
        dep_mm = np.frombuffer(dep_snap.data, dtype=np.uint16).reshape(rgb.shape[:2])
        assert int(dep_mm[60, 80]) == 400
        report["tests"]["snapshot_depth_16uc1_conversion"] = {
            "passed": True,
            "encoding": dep_snap.encoding,
            "bytes_16uc1": len(dep_snap.data),
            "bytes_32fc1_equiv": rgb.shape[0] * rgb.shape[1] * 4,
            "center_mm": int(dep_mm[60, 80]),
        }

        # (D) GraspEstimatorNode `/cobot2/estimate_grasp(mode="remote_seg")` 종단 성공 + 타임아웃 미덮어쓰기
        req1 = EstimateGrasp.Request()
        req1.mode = "remote_seg"
        req1.role = "primary"
        req1.label = "cup"
        req1.u = 80
        req1.v = 60
        ok, r1 = _wait_fut(srv_est.call_async(req1), timeout_s=3.0)
        assert ok and r1.success, f"estimate_grasp(remote_seg) 실패: {getattr(r1, 'message', None)}"
        assert "segment_action:" in r1.target.source
        saved_x = float(r1.target.grasp_pose.pose.position.x)
        saved_y = float(r1.target.grasp_pose.pose.position.y)
        assert abs(saved_x - 0.40) < 0.03 and abs(saved_y - 0.00) < 0.03

        # 타임아웃 유발(서버 2.0s vs 클라이언트 timeout 1.0s) -> 기존 primary_target 유지 확인
        server._backend.delay_s = 2.0
        req2 = EstimateGrasp.Request()
        req2.mode = "remote_seg"
        req2.role = "primary"
        req2.label = "should_not_overwrite"
        req2.u = 40
        req2.v = 30
        ok, r2 = _wait_fut(srv_est.call_async(req2), timeout_s=3.0)
        assert ok and (not r2.success)
        server._backend.delay_s = 0.0
        assert est_node.primary_target is not None
        assert est_node.primary_target.name == "cup"
        assert abs(est_node.primary_target.position_m[0] - saved_x) < 1e-6

        report["tests"]["grasp_estimator_remote_seg_e2e"] = {
            "passed": True,
            "source": r1.target.source,
            "position_m": [
                round(float(r1.target.grasp_pose.pose.position.x), 4),
                round(float(r1.target.grasp_pose.pose.position.y), 4),
                round(float(r1.target.grasp_pose.pose.position.z), 4),
            ],
            "timeout_preserved_label": est_node.primary_target.name,
        }

        report["tests"]["default_latest_sub_disabled"] = {
            "passed": True,
            "subscribe_latest_topics_default": False,
        }
        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        ARTIFACT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        if ex is not None:
            ex.shutdown()
        if spin_thread is not None:
            spin_thread.join(timeout=1.0)
        for n in (client_node, est_node, server):
            if n is not None:
                n.destroy_node()
        if rclpy.ok():
            rclpy.try_shutdown()
