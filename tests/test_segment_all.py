"""정식 `SegmentAll.action`(사진 속 물체 후보 전체) 계약 검증. 실제 모델 없이 mock 백엔드로 확인한다."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from cobot2_perception.segment_backends import BaseSegmentBackend, MockSegmentBackend

REPO_ROOT = Path(__file__).resolve().parents[1]


def _wait(future, timeout_s: float = 5.0):
    done = threading.Event()
    future.add_done_callback(lambda _f: done.set())
    assert done.wait(timeout_s), "응답 시간 초과"
    return future.result()


def test_contract_is_documented_and_generated():
    assert '"action/SegmentAll.action"' in (REPO_ROOT / "src/cobot2_msgs/CMakeLists.txt").read_text(encoding="utf-8")
    assert "`SegmentAll.action`" in (REPO_ROOT / "docs/interface_contract.md").read_text(encoding="utf-8")


def test_mock_backend_returns_full_size_binary_masks():
    masks = MockSegmentBackend().segment_all(np.zeros((120, 160, 3), np.uint8))
    assert len(masks) == 2
    for mask in masks:
        assert mask.shape == (120, 160) and mask.dtype == np.uint8 and set(np.unique(mask)) == {0, 255}
    assert not np.logical_and(masks[0] > 0, masks[1] > 0).any()


def test_backend_without_support_says_so():
    with pytest.raises(NotImplementedError):
        BaseSegmentBackend().segment_all(np.zeros((8, 8, 3), np.uint8))


@pytest.fixture
def live():
    os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    import rclpy
    from cobot2_msgs.action import SegmentAll
    from cobot2_perception.segment_action_server_node import SegmentActionServerNode
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node

    rclpy.init()
    server, node = SegmentActionServerNode(), Node("test_segment_all_client")
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(server)
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    client = ActionClient(node, SegmentAll, "/cobot2/segment_all")
    try:
        assert client.wait_for_server(timeout_sec=5.0)
        yield server, client, SegmentAll
    finally:
        executor.shutdown()
        spin.join(timeout=1.0)
        node.destroy_node()
        server.destroy_node()
        rclpy.try_shutdown()


def _goal(action, width: int = 160, height: int = 120):
    goal = action.Goal()
    goal.rgb.header.frame_id = "camera_color_optical_frame"
    goal.rgb.height, goal.rgb.width, goal.rgb.encoding, goal.rgb.step = height, width, "bgr8", 3 * width
    goal.rgb.data = np.full((height, width, 3), 90, np.uint8).tobytes()
    return goal


def test_live_masks_errors_and_cancel(live):
    from action_msgs.msg import GoalStatus

    server, client, action = live
    stages = []
    handle = _wait(client.send_goal_async(_goal(action), feedback_callback=lambda f: stages.append(f.feedback.stage)))
    answer = _wait(handle.get_result_async())
    assert answer.status == GoalStatus.STATUS_SUCCEEDED and answer.result.success and answer.result.error_code == ""
    assert len(answer.result.masks) == 2
    for png in answer.result.masks:
        mask = cv2.imdecode(np.frombuffer(png.data, np.uint8), cv2.IMREAD_UNCHANGED)
        assert mask.shape == (120, 160) and set(np.unique(mask)) == {0, 255}
        assert png.header.frame_id == "camera_color_optical_frame"
    assert stages == ["ENCODING", "SEGMENTING"]

    # 사진이 없으면 다른 사진으로 대신하지 않는다
    answer = _wait(_wait(client.send_goal_async(action.Goal())).get_result_async())
    assert answer.status == GoalStatus.STATUS_ABORTED and answer.result.error_code == "NO_FRAME"

    # 깨진 사진에 서버가 멈추지 않는다
    broken = _goal(action)
    broken.rgb.data = broken.rgb.data[:100]
    answer = _wait(_wait(client.send_goal_async(broken)).get_result_async())
    assert answer.status == GoalStatus.STATUS_ABORTED and answer.result.error_code == "BACKEND_ERROR"

    # 추론 중인 것과 차례를 기다리는 것 모두 바로 취소된다
    server._backend.delay_s = 2.0
    running = _wait(client.send_goal_async(_goal(action)))
    waiting = _wait(client.send_goal_async(_goal(action)))
    time.sleep(0.2)
    t0 = time.monotonic()
    for one in (waiting, running):
        _wait(one.cancel_goal_async())
    for one in (waiting, running):
        answer = _wait(one.get_result_async())
        assert answer.status == GoalStatus.STATUS_CANCELED and answer.result.error_code == "CANCELED"
    assert time.monotonic() - t0 < 1.2

    # 취소한 뒤의 요청은 정상
    server._backend.delay_s = 0.0
    assert _wait(_wait(client.send_goal_async(_goal(action))).get_result_async()).result.success
