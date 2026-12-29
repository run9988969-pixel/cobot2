#!/usr/bin/env python3
"""Robot camera pictures for the calibration window (calib_ui.py starts and ends this; it only listens to the camera).

Its own process, so that a fault here can not disturb the window or the scan. Writes to stdout: 4 bytes length, JPEG, ...
"""
import os
import struct
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

TOPIC = "/camera/color/image_raw/compressed"
PERIOD = 0.1                                                       # 10 pictures/s are enough to look at


def main():
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                                  # nothing else may write into the picture stream
    parent, last = os.getppid(), [0.0]
    rclpy.init()
    node = rclpy.create_node("calib_cam_view")

    def got(m):
        if time.monotonic() - last[0] < PERIOD:
            return
        last[0] = time.monotonic()
        img = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85]) if img is not None else (False, None)
        if ok:
            out.write(struct.pack(">I", len(jpg)) + jpg.tobytes())
            out.flush()

    node.create_subscription(CompressedImage, TOPIC, got,
                             QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT))
    try:
        while rclpy.ok() and os.getppid() == parent:               # ends with the window, also when that was killed
            rclpy.spin_once(node, timeout_sec=0.5)
    except (KeyboardInterrupt, BrokenPipeError, rclpy.executors.ExternalShutdownException):
        pass
    os._exit(0)                                                    # no flush into a closed pipe


if __name__ == "__main__":
    sys.exit(main())
