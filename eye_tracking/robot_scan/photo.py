"""Still-photo helpers shared by scan_record.py and scan_sweep.py.

A photo set = one raw color, aligned depth and depth frame (lossless PNG) +
camera_info of each + whatever pose information the caller has.
"""
import json
from pathlib import Path

import numpy as np
from rosidl_runtime_py.convert import message_to_ordereddict

STREAMS = {
    "color": ("/camera/color/image_raw", "/camera/color/camera_info"),
    "depth_aligned": ("/camera/aligned_depth_to_color/image_raw", "/camera/aligned_depth_to_color/camera_info"),
    "depth": ("/camera/depth/image_rect_raw", "/camera/depth/camera_info"),
}


def stamp_ns(msg):
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def image_to_array(m):
    """sensor_msgs/Image -> numpy (handles row padding). 16UC1/mono16 -> uint16 HxW, rgb8/bgr8 -> uint8 HxWx3."""
    if m.encoding in ("16UC1", "mono16"):
        return np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.step // 2)[:, : m.width].copy()
    if m.encoding in ("rgb8", "bgr8"):
        return np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, : m.width * 3].reshape(
            m.height, m.width, 3).copy()
    if m.encoding in ("mono8", "8UC1"):
        return np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, : m.width].copy()
    raise ValueError(f"unsupported encoding {m.encoding}")


def save_set(folder, images, infos, extra):
    """images/infos: {stream name: msg}. Writes <name>.png, frames.json and pose.json. Returns missing streams."""
    import cv2
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, m in images.items():
        img = image_to_array(m)
        if m.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(folder / f"{name}.png"), img)
        meta[name] = {"stamp_ns": stamp_ns(m), "encoding": m.encoding, "frame_id": m.header.frame_id,
                      "size": [m.width, m.height]}
    for name, m in infos.items():
        meta.setdefault(name, {})["camera_info"] = message_to_ordereddict(m)
    missing = sorted(set(STREAMS) - set(images))
    meta["missing"] = missing
    (folder / "frames.json").write_text(json.dumps(meta, indent=1, default=list))
    (folder / "pose.json").write_text(json.dumps(extra, indent=1, default=float))
    return missing
