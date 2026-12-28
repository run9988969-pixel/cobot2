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


COMPRESSED = {"color": "/compressed", "depth_aligned": "/compressedDepth", "depth": "/compressedDepth"}


def decompress_array(data, name):
    """CompressedImage bytes -> numpy: colour JPEG -> BGR uint8, depth PNG (12-byte header) -> uint16."""
    import cv2
    raw = np.frombuffer(bytes(data), np.uint8)
    if name != "color":
        raw = raw[12:]
    return cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)


def fill_from_bag(session, verbose=True, max_gap_s=1.0):
    """Cut the photo images out of the recording: for every snaps/*/ folder, the first compressed colour,
    aligned depth and depth frame stamped at or after the photo time (pose.json after_ns), plus camera_info.
    Writes <name>.png and frames.json like save_set, and fixes webcam.json's time difference to the colour frame."""
    import cv2
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, CompressedImage
    session = Path(session)
    todo = []
    for f in sorted((session / "snaps").glob("*/pose.json")):
        meta = json.loads((f.parent / "frames.json").read_text()) if (f.parent / "frames.json").exists() else {}
        if meta.get("missing", list(STREAMS)):
            pose = json.loads(f.read_text())
            todo.append((f.parent, pose["after_ns"], pose.get("frame_stamp_ns") or {}))
    if not todo:
        return
    img_topic = {STREAMS[n][0] + COMPRESSED[n]: n for n in STREAMS}
    info_topic = {STREAMS[n][1]: n for n in STREAMS}
    got = {(str(folder), n): None for folder, _, _ in todo for n in STREAMS}
    infos = {}
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(session / "bag")), rosbag2_py.ConverterOptions("", ""))
    r.set_filter(rosbag2_py.StorageFilter(topics=list(img_topic) + list(info_topic)))
    while r.has_next() and any(v is None for v in got.values()):
        topic, data, _ = r.read_next()
        if topic in info_topic:
            infos.setdefault(info_topic[topic], deserialize_message(data, CameraInfo))
            continue
        n = img_topic[topic]
        m = deserialize_message(data, CompressedImage)
        t = stamp_ns(m)
        for folder, after, exact in todo:
            key = (str(folder), n)
            if got[key] is not None:
                continue
            if n in exact:                              # the frame the recorder saw arrive after the photo time
                if t == exact[n]:
                    got[key] = m
            elif after <= t <= after + int(max_gap_s * 1e9):
                got[key] = m
    done = 0
    for folder, after, _ in todo:
        meta = {}
        for n in STREAMS:
            m = got[(str(folder), n)]
            if m is None:
                continue
            img = decompress_array(m.data, n)
            if img is None:
                continue
            cv2.imwrite(str(folder / f"{n}.png"), img)
            meta[n] = {"stamp_ns": stamp_ns(m), "encoding": "bgr8" if img.ndim == 3 else "16UC1",
                       "frame_id": m.header.frame_id, "size": [img.shape[1], img.shape[0]], "from": "bag compressed"}
            if n in infos:
                meta[n]["camera_info"] = message_to_ordereddict(infos[n])
        meta["missing"] = sorted(set(STREAMS) - set(k for k in meta if k in STREAMS))
        (folder / "frames.json").write_text(json.dumps(meta, indent=1, default=list))
        w = folder / "webcam.json"
        if w.exists() and "color" in meta:
            wj = json.loads(w.read_text())
            wj["minus_color_stamp_ms"] = (wj["arrived_ns"] - meta["color"]["stamp_ns"]) / 1e6
            w.write_text(json.dumps(wj, indent=1))
        done += not meta["missing"]
        if verbose and meta["missing"]:
            print(f"[photo] {folder.name}: missing {meta['missing']}")
    if verbose:
        print(f"[photo] {done}/{len(todo)} photo sets cut from the bag")


if __name__ == "__main__":
    import sys
    fill_from_bag(sys.argv[1])
