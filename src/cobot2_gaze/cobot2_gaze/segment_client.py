"""`/cobot2/segment_all`(SAM 2 서버)에 사진을 보내고 물건 목록을 받는 ROS 부분. 기다리는 동안 화면이 멈추지 않게 따로 돈다."""

from __future__ import annotations

import threading
import time

from cobot2_msgs.action import SegmentAll
import cv2
import numpy as np
from rclpy.action import ActionClient
from sensor_msgs.msg import Image

from .thing_finder import things

FIND_S, WAIT_S = 2.0, 9.0


class SegmentClient:
    def __init__(self, node):
        self.client = ActionClient(node, SegmentAll, "/cobot2/segment_all")
        self.job = None                 # 지금 기다리는 일의 번호. 취소하거나 새로 물으면 이전 답은 버린다
        self.result = None

    def ask(self, photo, eye, way):
        self.job, self.result = object(), None
        threading.Thread(target=self._run, args=(self.job, photo, eye, way), daemon=True).start()

    def cancel(self):
        self.job = None

    def answer(self):
        """아직이면 None, 끝났으면 물건 목록 또는 이유(글)."""
        return self.result

    def _run(self, job, photo, eye, way):
        try:
            masks = self._masks(job, photo.image)
            answer = [] if masks is None else things(masks, photo.image, photo.depth, photo.K, photo.T, eye, way, parts=photo.surface == "wall")
        except RuntimeError as e:
            answer = str(e)
        except Exception as e:  # noqa: BLE001  사용자가 답을 기다리므로 이유를 알려 준다
            answer = f"물건을 나누지 못했습니다: {e}"[:160]
        if self.job is job:
            self.result = answer

    def _wait(self, job, future, end):
        done = threading.Event()
        future.add_done_callback(lambda _f: done.set())
        while not done.wait(0.05):
            if self.job is not job or time.monotonic() > end:
                return None
        return future.result()

    def _masks(self, job, image):
        if not self.client.wait_for_server(timeout_sec=FIND_S):
            raise RuntimeError("SAM 2 서버가 꺼져 있습니다 (segment_action_server_node)")
        end, (h, w) = time.monotonic() + WAIT_S, image.shape[:2]
        goal = SegmentAll.Goal(rgb=Image(height=h, width=w, encoding="bgr8", step=3 * w))
        goal.rgb.data = image.tobytes()
        sent = self.client.send_goal_async(goal)
        handle = self._wait(job, sent, end)
        if handle is None:                                  # 늦게 받아들여져도 서버가 헛일하지 않게 취소
            sent.add_done_callback(lambda f: f.result().accepted and f.result().cancel_goal_async())
        elif not handle.accepted:
            raise RuntimeError("SAM 2 서버가 요청을 받지 않았습니다")
        answer = None if handle is None else self._wait(job, handle.get_result_async(), end)
        if answer is None:
            if handle is not None:
                handle.cancel_goal_async()
            if self.job is not job:
                return None
            raise RuntimeError("SAM 2 서버가 너무 오래 걸립니다. 다른 프로그램이 쓰는 중일 수 있습니다")
        r = answer.result
        if r.error_code == "TARGET_NOT_FOUND":
            return []
        if not r.success:
            raise RuntimeError(r.message or r.error_code)
        return [cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_GRAYSCALE) > 0 for m in r.masks]
