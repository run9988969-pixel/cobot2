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


def align_depth(depth, Kd, Kc, T_cd, shape):
    """Raw depth image -> depth aligned to the colour camera (uint16 mm, 0 = none), the way the RealSense driver
    does it: each depth pixel covers the colour pixels between its two projected corners, the nearest one wins.
    T_cd: depth optical -> colour optical (mm). shape: colour (height, width). Lens distortion is 0 on the D435i."""
    H, W = shape
    v, u = np.nonzero(depth)
    z = depth[v, u].astype(np.float64)

    def project(du):
        P = np.vstack([(u + du - Kd[0, 2]) * z / Kd[0, 0], (v + du - Kd[1, 2]) * z / Kd[1, 1], z])
        P = T_cd[:3, :3] @ P + T_cd[:3, 3:4]
        return (np.floor(P[0] / P[2] * Kc[0, 0] + Kc[0, 2] + 0.5).astype(int),
                np.floor(P[1] / P[2] * Kc[1, 1] + Kc[1, 2] + 0.5).astype(int))
    (u0, v0), (u1, v1) = project(-0.5), project(0.5)
    out = np.full(H * W, 65535, np.uint16)
    zi = depth[v, u]
    for dv in range(min(8, int((v1 - v0).max(initial=0)) + 1)):
        for du in range(min(8, int((u1 - u0).max(initial=0)) + 1)):
            x, y = u0 + du, v0 + dv
            ok = (x <= u1) & (y <= v1) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
            np.minimum.at(out, y[ok] * W + x[ok], zi[ok])
    out[out == 65535] = 0
    return out.reshape(H, W)


def extrinsics_matrix(m):
    """realsense2_camera_msgs/Extrinsics -> 4x4 (mm). The rotation is column-major in the message."""
    T = np.eye(4)
    T[:3, :3] = np.array(m.rotation).reshape(3, 3).T
    T[:3, 3] = np.array(m.translation) * 1000.0
    return T


def rebuild_aligned(session, folders, verbose=True):
    """The colour stream sometimes stalls for seconds; the driver then makes no aligned depth although the raw depth
    keeps coming. For these photo folders (colour there, aligned depth missing) align the raw depth frame closest to
    the colour frame. Skipped if the arm moved between the photo time and the colour frame."""
    import cv2
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    jobs = {}
    for folder in folders:
        meta = json.loads((folder / "frames.json").read_text())
        after = json.loads((folder / "pose.json").read_text())["after_ns"]
        jobs[folder] = {"meta": meta, "after": after, "tc": meta["color"]["stamp_ns"], "best": None, "q": []}
    depth_t = STREAMS["depth"][0] + COMPRESSED["depth"]
    ext_t, joint_t = "/camera/extrinsics/depth_to_color", "/dsr01/joint_states"
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(session / "bag")), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in (depth_t, ext_t, joint_t) if t in types]))
    T_cd = None
    while r.has_next():
        topic, data, _ = r.read_next()
        m = deserialize_message(data, get_message(types[topic]))
        if topic == ext_t:
            T_cd = extrinsics_matrix(m)
            continue
        t = stamp_ns(m)
        for j in jobs.values():
            if topic == joint_t:
                if j["after"] <= t <= j["tc"] + 100_000_000:
                    j["q"].append(dict(zip(m.name, m.position)))
            elif abs(t - j["tc"]) <= 100_000_000 and (j["best"] is None or abs(t - j["tc"]) < abs(j["best"][0] - j["tc"])):
                j["best"] = (t, m)
    fixed = []
    for folder, j in jobs.items():
        why = None
        if T_cd is None:
            why = "no depth-to-colour extrinsics in the bag"
        elif j["best"] is None:
            why = "no raw depth within 0.1 s of the colour frame"
        elif not j["q"]:
            why = "no joint values around the photo"
        else:
            q = np.degrees([[s[n] for n in sorted(s)] for s in j["q"]])
            swing = float(np.ptp(q, axis=0).max())
            if swing > 0.1:
                why = f"the arm moved {swing:.1f} deg before the colour frame"
        if why:
            if verbose:
                print(f"[photo] {folder.name}: aligned depth not rebuilt ({why})")
            continue
        meta = j["meta"]
        t, m = j["best"]
        raw = decompress_array(m.data, "depth")
        Kd, Kc = (np.array(meta[n]["camera_info"]["k"]).reshape(3, 3) for n in ("depth", "color"))
        h, w = meta["color"]["size"][1], meta["color"]["size"][0]
        cv2.imwrite(str(folder / "depth.png"), raw)             # keep the raw picture the aligned one comes from
        cv2.imwrite(str(folder / "depth_aligned.png"), align_depth(raw, Kd, Kc, T_cd, (h, w)))
        meta["depth"]["stamp_ns"] = t
        meta["depth_aligned"] = {"stamp_ns": t, "encoding": "16UC1", "frame_id": meta["color"]["frame_id"], "size": [w, h],
                                 "camera_info": meta["color"]["camera_info"], "from": "rebuilt from the raw depth (photo.py)"}
        meta["missing"] = [n for n in meta["missing"] if n != "depth_aligned"]
        (folder / "frames.json").write_text(json.dumps(meta, indent=1, default=list))
        fixed.append(folder)
        if verbose:
            print(f"[photo] {folder.name}: aligned depth rebuilt from the raw depth ({(t - j['tc']) / 1e6:+.0f} ms from the colour frame)")
    return fixed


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
    done, rebuild = 0, []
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
        if meta["missing"] == ["depth_aligned"]:
            rebuild.append(folder)
            continue
        if verbose and meta["missing"]:
            print(f"[photo] {folder.name}: missing {meta['missing']}")
    if rebuild:
        done += len(rebuild_aligned(session, rebuild, verbose))
    if verbose:
        print(f"[photo] {done}/{len(todo)} photo sets cut from the bag")


if __name__ == "__main__":
    import sys
    fill_from_bag(sys.argv[1])
