#!/usr/bin/env python3
"""Offline 3D map from one scan session (scan_sweep.py + scan_record.py output).

Steps
 1. Camera mount (hand-eye) refinement from the still photos: find T_tcp_camera so that the depth of
    photos taken at different poses lands on the same surfaces (point-to-plane, robust). Start value:
    the team's T_gripper2camera.npy (copied into the session). The result is a NEW file; nothing of the
    team is changed.
 2. Robot pose for every video frame: the photos give the controller TCP pose (posx) and the bag gives
    tf base_link -> tool0 at the same moment, so the fixed tool0 -> TCP transform is solved from them.
    Then any time t: T_base_tcp(t) = tf(base_link -> tool0, t) @ T_tool0_tcp.
 3. Video time offset: moving frames are compared with the photo-only map for a range of offsets; the
    offset with the smallest distance is used (camera stamp vs true capture time).
 4. Map: colored TSDF fusion (Open3D) of all video frames (aligned depth + color with the same stamp)
    and the photos, in the robot base frame (mm).

Run (ROS sourced, map venv):
    source /opt/ros/jazzy/setup.bash
    .venv-map/bin/python robot_scan/build_map.py scans/<session>
Options: --voxel 3 (TSDF voxel mm), --every 1 (use every Nth video frame), --no-refine, --offset-ms X

Output: <session>/map/
    mesh.ply, cloud.ply        colored map in robot base coordinates, millimetres
    topdown.png, height.png    top view (color) and height map of the work area (mm)
    T_tcp_camera_refined.npy   refined camera mount (4x4, mm), same convention as T_gripper2camera.npy
    report.json                all numbers: before/after residuals, change of the mount, tool0->TCP,
                               time offset curve, frame counts
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from people import read as read_people


# ------------------------------------------------------------------ basics ---
def pose_matrix(p):
    m = np.eye(4)
    m[:3, :3] = R.from_euler("ZYZ", p[3:6], degrees=True).as_matrix()
    m[:3, 3] = p[:3]
    return m


def params_to_T(x):
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(x[:3]).as_matrix()
    T[:3, 3] = x[3:]
    return T


def T_to_params(T):
    return np.r_[R.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def T_diff(a, b):
    d = np.linalg.inv(a) @ b
    return float(np.linalg.norm(d[:3, 3])), float(np.degrees(np.linalg.norm(R.from_matrix(d[:3, :3]).as_rotvec())))


def average_T(Ts):
    rot = R.from_matrix(np.array([t[:3, :3] for t in Ts])).mean().as_matrix()
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = np.mean([t[:3, 3] for t in Ts], axis=0)
    return T


def depth_to_points(depth, K, step=1, zmin=150, zmax=1500):
    """depth uint16 mm -> Nx3 camera points (mm)."""
    d = depth[::step, ::step].astype(np.float64)
    ys, xs = np.nonzero((d > zmin) & (d < zmax))
    z = d[ys, xs]
    u, v = xs * step, ys * step
    return np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)


def transform(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def cloud_with_normals(P, voxel):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc = pc.voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4, max_nn=30))
    pc.orient_normals_towards_camera_location(np.zeros(3))
    return np.asarray(pc.points), np.asarray(pc.normals)


# ------------------------------------------------------------- load data ---
def load_photos(session):
    photos = []
    for d in sorted((session / "snaps").iterdir()):
        pj = json.loads((d / "pose.json").read_text())
        fj = json.loads((d / "frames.json").read_text())
        marker = pj.get("sweep_marker") or {}
        posx = pj.get("posx_arrived") or marker.get("posx")
        if posx is None or fj.get("missing"):
            continue
        depth = cv2.imread(str(d / "depth_aligned.png"), cv2.IMREAD_UNCHANGED)
        color = cv2.imread(str(d / "color.png"))
        K = np.array(fj["color"]["camera_info"]["k"]).reshape(3, 3)
        raw = cv2.imread(str(d / "depth.png"), cv2.IMREAD_UNCHANGED) if (d / "depth.png").exists() else None
        Kd = np.array(fj["depth"]["camera_info"]["k"]).reshape(3, 3) if "depth" in fj else None
        photos.append(dict(name=d.name, label=pj["label"], posx=posx, A=pose_matrix(posx), depth=depth, color=color,
                           K=K, stamp=fj["depth_aligned"]["stamp_ns"], still=pj.get("still", True),
                           depth_raw=raw, Kd=Kd, body=pj.get("body"), people=read_people(d)))
    return photos


def read_bag(session, want_images=True):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(session / "bag"), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    topics = ["/tf", "/tf_static", "/scan_log/marker"]
    if want_images:
        topics += ["/camera/color/image_raw/compressed", "/camera/aligned_depth_to_color/image_raw/compressedDepth",
                   "/camera/aligned_depth_to_color/camera_info", "/camera/depth/image_rect_raw/compressedDepth",
                   "/camera/depth/camera_info", "/camera/extrinsics/depth_to_color"]
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in types]))
    out = {"tf": [], "tf_static": [], "markers": [], "color": {}, "depth": {}, "depth_raw": {}, "info": None,
           "info_raw": None, "T_color_depth": None}
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic in ("/tf", "/tf_static"):
            out["tf" if topic == "/tf" else "tf_static"].append(deserialize_message(data, get_message(types[topic])))
        elif topic == "/scan_log/marker":
            try:
                out["markers"].append(json.loads(deserialize_message(data, get_message(types[topic])).data))
            except ValueError:
                pass
        elif topic == "/camera/depth/camera_info":
            if out["info_raw"] is None:
                out["info_raw"] = deserialize_message(data, get_message(types[topic]))
        elif topic.endswith("camera_info"):
            if out["info"] is None:
                out["info"] = deserialize_message(data, get_message(types[topic]))
        elif topic == "/camera/extrinsics/depth_to_color":
            if out["T_color_depth"] is None:
                m = deserialize_message(data, get_message(types[topic]))
                T = np.eye(4)
                T[:3, :3] = np.array(m.rotation).reshape(3, 3).T       # column-major in the message
                T[:3, 3] = np.array(m.translation) * 1000.0
                out["T_color_depth"] = T                               # depth optical -> color optical (mm)
        else:
            m = deserialize_message(data, get_message(types[topic]))
            st = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
            key = ("depth_raw" if topic.startswith("/camera/depth/") else
                   "depth" if "depth" in topic else "color")      # note: aligned_depth_to_color/... contains "color"
            out[key].setdefault(st, bytes(m.data))          # duplicates (same stamp) are dropped here
    return out


def decode_depth(buf):
    return cv2.imdecode(np.frombuffer(buf[12:], np.uint8), cv2.IMREAD_UNCHANGED)   # 12-byte compressedDepth header


def color_on_depth(depth, Kd, color, Kc, T_cd, fill=128):
    """Colour for every raw-depth pixel: back-project, move into the colour camera, sample (nearest).
    Pixels the colour camera does not see (the raw depth view is wider) get a neutral grey."""
    h, w = depth.shape
    out = np.full((h, w, 3), fill, np.uint8)
    if color is None:
        return out
    v, u = np.nonzero(depth)
    z = depth[v, u].astype(np.float64)
    P = np.vstack([(u - Kd[0, 2]) * z / Kd[0, 0], (v - Kd[1, 2]) * z / Kd[1, 1], z])
    Q = T_cd[:3, :3] @ P + T_cd[:3, 3:4]
    uc = np.round(Kc[0, 0] * Q[0] / Q[2] + Kc[0, 2]).astype(int)
    vc = np.round(Kc[1, 1] * Q[1] / Q[2] + Kc[1, 2]).astype(int)
    ok = (Q[2] > 0) & (uc >= 0) & (uc < color.shape[1]) & (vc >= 0) & (vc < color.shape[0])
    out[v[ok], u[ok]] = color[vc[ok], uc[ok]]
    return out


def decode_color(buf):
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)


class TfLookup:
    def __init__(self, tf_msgs, static_msgs):
        import tf2_ros
        from rclpy.duration import Duration
        self.buf = tf2_ros.Buffer(cache_time=Duration(seconds=100000))
        for m in static_msgs:
            for t in m.transforms:
                self.buf.set_transform_static(t, "bag")
        for m in tf_msgs:
            for t in m.transforms:
                self.buf.set_transform(t, "bag")

    def T(self, parent, child, t_ns):
        from rclpy.time import Time
        tr = self.buf.lookup_transform(parent, child, Time(nanoseconds=int(t_ns)))
        q, p = tr.transform.rotation, tr.transform.translation
        T = np.eye(4)
        T[:3, :3] = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        T[:3, 3] = np.array([p.x, p.y, p.z]) * 1000.0
        return T


# ---------------------------------------------------------- 1. hand-eye ---
def distinct_poses(photos, tol_mm=1.0, tol_deg=0.2):
    keep = []
    for p in photos:
        if all(T_diff(p["A"], q["A"])[0] > tol_mm or T_diff(p["A"], q["A"])[1] > tol_deg for q in keep):
            keep.append(p)
    return keep


def photo_features(d):
    """SIFT keypoints of the lossless color photo that have a valid depth -> 2D, 3D (camera, mm), descriptors."""
    gray = cv2.cvtColor(d["color"], cv2.COLOR_BGR2GRAY)
    kps, desc = cv2.SIFT_create(nfeatures=4000).detectAndCompute(gray, None)
    if desc is None:
        return np.zeros((0, 2)), np.zeros((0, 3)), None
    uv = np.array([k.pt for k in kps])
    K, depth = d["K"], d["depth"]
    keep, P = [], []
    for n, (u, v) in enumerate(uv):
        x, y = int(round(u)), int(round(v))
        win = depth[max(0, y - 2): y + 3, max(0, x - 2): x + 3].astype(float)
        win = win[win > 0]
        if len(win) < 15 or np.ptp(win) > 8:             # skip holes and depth edges
            continue
        z = float(np.median(win))
        keep.append(n)
        P.append([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
    return uv[keep], np.array(P).reshape(-1, 3), desc[keep]


def feature_pairs(data):
    """Matched keypoints between photos of different poses (ratio test + fundamental-matrix RANSAC)."""
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pairs = []
    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            a, b = data[i], data[j]
            if a["fdesc"] is None or b["fdesc"] is None or len(a["fdesc"]) < 20 or len(b["fdesc"]) < 20:
                continue
            good = [m for m, n in bf.knnMatch(a["fdesc"], b["fdesc"], k=2) if m.distance < 0.75 * n.distance]
            if len(good) < 20:
                continue
            ia = np.array([m.queryIdx for m in good])
            ib = np.array([m.trainIdx for m in good])
            _, mask = cv2.findFundamentalMat(a["fuv"][ia], b["fuv"][ib], cv2.FM_RANSAC, 1.0, 0.999)
            if mask is None:
                continue
            ok = mask.ravel() > 0
            if ok.sum() >= 15:
                pairs.append((i, j, a["fP"][ia[ok]], b["fP"][ib[ok]]))
    return pairs


def feature_residuals(X, data, fpairs):
    res = []
    for i, j, pi, pj in fpairs:
        res.append((transform(data[i]["A"] @ X, pi) - transform(data[j]["A"] @ X, pj)).ravel())
    return np.concatenate(res) if res else np.zeros(0)


def pair_residuals(X, data, pairs):
    res = []
    for i, j, pi, qj, nj in pairs:
        Ci, Cj = data[i]["A"] @ X, data[j]["A"] @ X
        wi, wj = transform(Ci, pi), transform(Cj, qj)
        nw = nj @ Cj[:3, :3].T
        res.append(np.sum((wi - wj) * nw, 1))
    return np.concatenate(res) if res else np.zeros(1)


def match_pairs(X, data, max_dist):
    world = [transform(d["A"] @ X, d["pts"]) for d in data]
    trees = [cKDTree(w) for w in world]
    pairs = []
    for i in range(len(data)):
        for j in range(len(data)):
            if i == j:
                continue
            dist, idx = trees[j].query(world[i], distance_upper_bound=max_dist)
            ok = np.flatnonzero(np.isfinite(dist))
            if len(ok) > 200:
                ok = np.random.default_rng(i * 100 + j).choice(ok, min(len(ok), 1500), replace=False)
                pairs.append((i, j, data[i]["pts"][ok], data[j]["pts"][idx[ok]], data[j]["nrm"][idx[ok]]))
    return pairs


def stats(r):
    a = np.abs(r)
    return {"median_mm": float(np.median(a)), "p75_mm": float(np.percentile(a, 75)), "n": int(len(a))}


def refine_handeye(photos, X0, voxel=4.0, use_features=True):
    """Depth surfaces (point-to-plane) + color keypoints (point-to-point). On a flat table the depth term
    cannot see sliding along the table, which shows up as an unknown offset along the tool axis; matched
    keypoints of the lossless color photos fix that direction."""
    data = distinct_poses(photos)
    for d in data:
        d["pts"], d["nrm"] = cloud_with_normals(depth_to_points(d["depth"], d["K"], step=2), voxel)
        d["fuv"], d["fP"], d["fdesc"] = photo_features(d) if use_features else (np.zeros((0, 2)), np.zeros((0, 3)), None)
    fpairs = feature_pairs(data) if use_features else []
    X = X0.copy()
    before = stats(pair_residuals(X0, data, match_pairs(X0, data, 10.0)))
    f_before = stats(np.linalg.norm(feature_residuals(X0, data, fpairs).reshape(-1, 3), axis=1)) if fpairs else None

    def fun(x, pairs, fp):
        T = params_to_T(x)
        return np.concatenate([pair_residuals(T, data, pairs), feature_residuals(T, data, fp)])

    fp = fpairs
    for it, dist in enumerate((15.0, 10.0, 6.0, 6.0, 4.0)):
        pairs = match_pairs(X, data, dist)
        if fpairs:   # drop keypoint matches that disagree by > 15 mm with the current mount (wrong matches)
            T = X
            fp = [(i, j, pi[ok], pj[ok]) for i, j, pi, pj in fpairs
                  for ok in [np.linalg.norm(transform(data[i]["A"] @ T, pi) - transform(data[j]["A"] @ T, pj), axis=1)
                             < (40.0 if it == 0 else 15.0)] if ok.sum() >= 8]
        sol = least_squares(fun, T_to_params(X), args=(pairs, fp),
                            loss="huber", f_scale=1.5, x_scale=[0.01, 0.01, 0.01, 1, 1, 1])
        X = params_to_T(sol.x)
    pairs = match_pairs(X, data, 10.0)
    after = stats(pair_residuals(X, data, pairs))
    f_after = stats(np.linalg.norm(feature_residuals(X, data, fp).reshape(-1, 3), axis=1)) if fp else None
    # rough uncertainty of the 6 parameters from the last Jacobian
    J = sol.jac
    try:
        cov = np.linalg.inv(J.T @ J) * np.var(sol.fun)
        sd = np.sqrt(np.diag(cov))
        unc = {"rot_deg": np.degrees(sd[:3]).tolist(), "trans_mm": sd[3:].tolist()}
    except np.linalg.LinAlgError:
        unc = None
    per_pose = {}
    for d_i, d in enumerate(data):
        r0 = pair_residuals(X0, data, [p for p in match_pairs(X0, data, 10.0) if p[0] == d_i])
        r1 = pair_residuals(X, data, [p for p in pairs if p[0] == d_i])
        per_pose[d["label"]] = {"before_median_mm": float(np.median(np.abs(r0))), "after_median_mm": float(np.median(np.abs(r1)))}
    return X, {"poses_used": [d["label"] for d in data], "before": before, "after": after,
               "features": {"pairs": len(fp), "matches": int(sum(len(p[2]) for p in fp)),
                            "before_3d_mm": f_before, "after_3d_mm": f_after},
               "change_mm_deg": T_diff(X0, X), "uncertainty_1sd": unc, "per_pose": per_pose}


# ------------------------------------------------------- 2. tool0 -> TCP ---
def solve_tool0_tcp(photos, tf):
    Ys, bad = [], 0
    for p in photos:
        try:
            Ys.append(np.linalg.inv(tf.T("base_link", "tool0", p["stamp"])) @ p["A"])
        except Exception:  # noqa: BLE001
            bad += 1
    Y = average_T(Ys)
    spread = [T_diff(Y, y) for y in Ys]
    return Y, {"n": len(Ys), "lookup_failed": bad, "T_tool0_tcp": Y.tolist(),
               "spread_max_mm": max(s[0] for s in spread), "spread_max_deg": max(s[1] for s in spread)}


# ------------------------------------------------------- 3. time offset ---
def moving_intervals(markers):
    start, out = {}, []
    for e in markers:
        if e.get("source") != "scan_sweep":
            continue
        if e.get("event") == "move_start":
            start[e["k"]] = e["t_ns"]
        elif e.get("event") == "arrived" and e["k"] in start:
            out.append((start[e["k"]], e["t_ns"]))
    return out


def find_offset(frames, ref_pts, ref_nrm, K, Y, X, tf, offsets_ms):
    tree = cKDTree(ref_pts)
    curve = []
    for off in offsets_ms:
        res = []
        for st, depth in frames:
            try:
                C = tf.T("base_link", "tool0", st + off * 1e6) @ Y @ X
            except Exception:  # noqa: BLE001
                continue
            w = transform(C, depth_to_points(depth, K, step=8))
            dist, idx = tree.query(w, distance_upper_bound=20)
            ok = np.isfinite(dist)
            res.append(np.abs(np.sum((w[ok] - ref_pts[idx[ok]]) * ref_nrm[idx[ok]], 1)))
        r = np.concatenate(res) if res else np.array([np.nan])
        curve.append((float(off), float(np.median(r))))
    best = min(curve, key=lambda c: c[1])
    return best[0], curve


# ------------------------------------------------------------- 4. fusion ---
def fuse(items, K, voxel, trunc, max_depth=1.2):
    """items: iterable of (color BGR, depth uint16 mm, camera pose in base, mm), integrated one at a time.
    Uses Open3D's tensor VoxelBlockGrid (the legacy ScalableTSDFVolume returns an empty map in Open3D 0.20)."""
    import open3d.core as o3c
    dev = o3c.Device("CPU:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)), voxel_size=voxel / 1000.0, block_resolution=16, block_count=60000, device=dev)
    Kt = o3c.Tensor(K, o3c.float64)
    n = 0
    for item in items:
        color, depth, C = item[:3]
        Kt = o3c.Tensor(item[3] if len(item) > 3 else K, o3c.float64)
        Cm = C.copy()
        Cm[:3, 3] /= 1000.0                                   # Open3D works in metres
        E = o3c.Tensor(np.linalg.inv(Cm), o3c.float64)          # world -> camera
        dt = o3d.t.geometry.Image(np.ascontiguousarray(depth))
        ct = o3d.t.geometry.Image(np.ascontiguousarray(color[:, :, ::-1]))
        blocks = vbg.compute_unique_block_coordinates(dt, Kt, E, 1000.0, max_depth, trunc_voxel_multiplier=trunc / voxel)
        vbg.integrate(blocks, dt, ct, Kt, E, 1000.0, max_depth, trunc_voxel_multiplier=trunc / voxel)
        n += 1
        if n % 300 == 0:
            print(f"    {n} frames", flush=True)
    return vbg, n


def topdown(cloud_pts, cloud_rgb, px=2.0):
    lo, hi = cloud_pts[:, :2].min(0), cloud_pts[:, :2].max(0)
    W, H = int((hi[0] - lo[0]) / px) + 1, int((hi[1] - lo[1]) / px) + 1
    img = np.zeros((H, W, 3), np.uint8)
    zmap = np.full((H, W), -1e9)
    ix = ((cloud_pts[:, 0] - lo[0]) / px).astype(int)
    iy = ((hi[1] - cloud_pts[:, 1]) / px).astype(int)              # image up = robot +Y
    order = np.argsort(cloud_pts[:, 2])                            # highest point wins
    img[iy[order], ix[order]] = (cloud_rgb[order] * 255).astype(np.uint8)[:, ::-1]
    zmap[iy[order], ix[order]] = cloud_pts[order, 2]
    valid = zmap > -1e8
    # fill the small gaps between voxels so the picture is solid (only pixels with a neighbour are filled)
    k = np.ones((3, 3), np.uint8)
    grown = cv2.dilate(valid.astype(np.uint8), k) > 0
    fill = grown & ~valid
    img[fill] = cv2.dilate(img, k)[fill]
    zmap[fill] = cv2.dilate(np.where(valid, zmap, -1e9).astype(np.float32), k)[fill]
    valid = grown
    z = np.where(valid, zmap, np.nan)
    lo_z, hi_z = np.nanpercentile(z, 2), np.nanpercentile(z, 98)
    hm = np.zeros((H, W), np.uint8)
    hm[valid] = np.clip((zmap[valid] - lo_z) / max(hi_z - lo_z, 1) * 255, 0, 255).astype(np.uint8)
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_TURBO)
    hm[~valid] = 0
    return img, hm, {"x_range_mm": [float(lo[0]), float(hi[0])], "y_range_mm": [float(lo[1]), float(hi[1])],
                     "px_mm": px, "height_color_range_mm": [float(lo_z), float(hi_z)]}


def front(cloud_pts, cloud_rgb, px=2.0):
    """View from the robot toward +X: image right = robot -Y, image up = +Z, the farthest point wins
    (so a wall in front shows its face even where table objects stand before it)."""
    lo, hi = cloud_pts[:, 1:].min(0), cloud_pts[:, 1:].max(0)
    W, H = int((hi[0] - lo[0]) / px) + 1, int((hi[1] - lo[1]) / px) + 1
    img = np.zeros((H, W, 3), np.uint8)
    ix = ((hi[0] - cloud_pts[:, 1]) / px).astype(int)
    iy = ((hi[1] - cloud_pts[:, 2]) / px).astype(int)
    order = np.argsort(cloud_pts[:, 0])                            # farthest along +X drawn last
    img[iy[order], ix[order]] = (cloud_rgb[order] * 255).astype(np.uint8)[:, ::-1]
    k = np.ones((3, 3), np.uint8)
    valid = img.any(2)
    fill = (cv2.dilate(valid.astype(np.uint8), k) > 0) & ~valid
    img[fill] = cv2.dilate(img, k)[fill]
    return img, {"y_range_mm": [float(lo[0]), float(hi[0])], "z_range_mm": [float(lo[1]), float(hi[1])], "px_mm": px}


def overview(pts, rgb, h_axis, v_axis, d_axis, h_flip, nearest_high, px=2.0, grid=100.0, names="XYZ"):
    """Uncropped picture of the whole map along two axes with a labelled mm grid.
    h_flip: image right = decreasing h; the point that wins a pixel has the largest (nearest_high) or smallest
    value along d_axis."""
    lo, hi = pts.min(0), pts.max(0)
    W = int((hi[h_axis] - lo[h_axis]) / px) + 1
    H = int((hi[v_axis] - lo[v_axis]) / px) + 1
    ix = ((hi[h_axis] - pts[:, h_axis]) if h_flip else (pts[:, h_axis] - lo[h_axis])) / px
    iy = (hi[v_axis] - pts[:, v_axis]) / px
    order = np.argsort(pts[:, d_axis] if nearest_high else -pts[:, d_axis])
    img = np.zeros((H, W, 3), np.uint8)
    img[iy[order].astype(int), ix[order].astype(int)] = (rgb[order] * 255).astype(np.uint8)[:, ::-1]
    k = np.ones((3, 3), np.uint8)
    valid = img.any(2)
    fill = (cv2.dilate(valid.astype(np.uint8), k) > 0) & ~valid
    img[fill] = cv2.dilate(img, k)[fill]
    pad_l, pad_b = 70, 40
    canvas = np.full((H + pad_b + 30, W + pad_l + 20, 3), 255, np.uint8)
    canvas[30:30 + H, pad_l:pad_l + W] = img
    font = cv2.FONT_HERSHEY_SIMPLEX
    for g in np.arange(np.ceil(lo[h_axis] / grid) * grid, hi[h_axis] + 1, grid):
        x = int(((hi[h_axis] - g) if h_flip else (g - lo[h_axis])) / px) + pad_l
        major = abs(g) % (grid * 5) < 1e-6
        cv2.line(canvas, (x, 30), (x, 30 + H), (0, 0, 255) if g == 0 else ((90, 90, 90) if major else (170, 170, 170)), 1)
        if major or W / ((hi[h_axis] - lo[h_axis]) / grid) > 40:
            cv2.putText(canvas, f"{g:.0f}", (x - 14, 30 + H + 18), font, 0.4, (0, 0, 0), 1)
    for g in np.arange(np.ceil(lo[v_axis] / grid) * grid, hi[v_axis] + 1, grid):
        y = int((hi[v_axis] - g) / px) + 30
        major = abs(g) % (grid * 5) < 1e-6
        cv2.line(canvas, (pad_l, y), (pad_l + W, y), (0, 0, 255) if g == 0 else ((90, 90, 90) if major else (170, 170, 170)), 1)
        cv2.putText(canvas, f"{g:.0f}", (4, y + 4), font, 0.4, (0, 0, 0), 1)
    right = ("-" if h_flip else "+") + names[h_axis]
    cv2.putText(canvas, f"right = {right}, up = +{names[v_axis]}  (mm, robot base frame, grid {grid:.0f} mm)",
                (pad_l, 20), font, 0.5, (0, 0, 0), 1)
    return canvas, {"h_axis": names[h_axis], "v_axis": names[v_axis], "px_mm": px,
                    "range_mm": {names[i]: [float(lo[i]), float(hi[i])] for i in range(3)}}


def crop_box(text):
    v = [float(x) for x in text.split(",")]
    if len(v) != 6:
        raise argparse.ArgumentTypeError("--box needs x0,x1,y0,y1,z0,z1 (mm)")
    return v


def find_walls(pts, table_z, min_points=3000):
    """Vertical planes standing above the table (RANSAC, up to 3), with position and extent."""
    sel = pts[pts[:, 2] > table_z + 40]
    walls = []
    for _ in range(3):
        if len(sel) < min_points:
            break
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sel))
        plane, idx = pc.segment_plane(distance_threshold=6.0, ransac_n=3, num_iterations=2000)
        n, d = np.array(plane[:3]), plane[3]
        if len(idx) < min_points:
            break
        inl = sel[idx]
        if abs(n[2]) < 0.2:                                         # vertical enough to be a wall
            if n[0] > 0:
                n, d = -n, -d                                       # normal points back toward the robot
            walls.append({"normal": n.round(4).tolist(), "distance_from_base_mm": float(-d),
                          "x_mm_median": float(np.median(inl[:, 0])), "points": int(len(idx)),
                          "flatness_rms_mm": float(np.sqrt(np.mean((inl @ n + d) ** 2))),
                          "y_range_mm": [float(inl[:, 1].min()), float(inl[:, 1].max())],
                          "z_range_mm": [float(inl[:, 2].min()), float(inl[:, 2].max())],
                          # a vertical patch this close to the base is the robot itself or a fixture, not the wall
                          "kind": "wall" if np.hypot(*np.median(inl[:, :2], 0)) > 250 else "robot/fixture"})
        sel = np.delete(sel, idx, axis=0)
    return walls


# ------------------------------------------------------------------ main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--voxel", type=float, default=3.0, help="TSDF voxel size (mm)")
    ap.add_argument("--every", type=int, default=1, help="use every Nth video frame")
    ap.add_argument("--no-refine", action="store_true", help="keep the team's camera mount")
    ap.add_argument("--no-features", action="store_true", help="refine with depth surfaces only")
    ap.add_argument("--out-name", default="map", help="output folder name inside the session")
    ap.add_argument("--offset-ms", type=float, default=None, help="fixed video time offset instead of searching")
    ap.add_argument("--depth", choices=("raw", "aligned"), default="raw",
                    help="depth for the map: raw (wider view 79x63 deg, colour painted where the colour camera sees) "
                         "or aligned (colour camera view only, 56x43 deg)")
    ap.add_argument("--max-depth", type=float, default=3.0, help="ignore depth farther than this (m)")
    ap.add_argument("--min-weight", type=float, default=2.0, help="keep surfaces seen at least this often (TSDF weight)")
    ap.add_argument("--box", type=crop_box, default=None, metavar="x0,x1,y0,y1,z0,z1",
                    help="also save the part inside this box (mm, base frame) as workspace_mesh.ply / workspace_cloud.ply")
    args = ap.parse_args()
    session = Path(args.session)
    out = session / args.out_name
    out.mkdir(exist_ok=True)
    report = {"session": session.name}

    X0 = np.load(session / "calib" / "T_gripper2camera.npy", allow_pickle=False)
    photos = load_photos(session)
    print(f"photos {len(photos)}")

    # 1. hand-eye
    if args.no_refine:
        X, report["handeye"] = X0, {"refined": False}
    else:
        X, he = refine_handeye(photos, X0, use_features=not args.no_features)
        report["handeye"] = dict(refined=True, **he)
        print(f"[1] camera mount: residual median {he['before']['median_mm']:.2f} -> {he['after']['median_mm']:.2f} mm, "
              f"change {he['change_mm_deg'][0]:.1f} mm / {he['change_mm_deg'][1]:.2f} deg")
        f = he["features"]
        if f["before_3d_mm"]:
            print(f"    color keypoints: {f['matches']} matches in {f['pairs']} photo pairs, 3D distance median "
                  f"{f['before_3d_mm']['median_mm']:.2f} -> {f['after_3d_mm']['median_mm']:.2f} mm")
        if he["uncertainty_1sd"]:
            u = he["uncertainty_1sd"]
            print(f"    1-sigma: rotation {np.round(u['rot_deg'], 3).tolist()} deg, translation {np.round(u['trans_mm'], 2).tolist()} mm")
        print(f"    translation X0 {np.round(X0[:3, 3], 1).tolist()} -> {np.round(X[:3, 3], 1).tolist()} mm")
    np.save(out / "T_tcp_camera_refined.npy", X)
    report["T_tcp_camera"] = X.tolist()

    # 2. bag + tool0 -> TCP
    print("reading bag ...")
    bag = read_bag(session)
    tf = TfLookup(bag["tf"], bag["tf_static"])
    Y, yrep = solve_tool0_tcp(photos, tf)
    report["tool0_tcp"] = yrep
    print(f"[2] tool0 -> TCP from {yrep['n']} photos: spread {yrep['spread_max_mm']:.2f} mm / {yrep['spread_max_deg']:.3f} deg")

    K = np.array(bag["info"].k).reshape(3, 3) if bag["info"] else photos[0]["K"]
    stamps = sorted(set(bag["color"]) & set(bag["depth"]))
    report["video_frames"] = {"color": len(bag["color"]), "depth": len(bag["depth"]), "pairs": len(stamps)}

    # photo-only reference map for the offset search
    ref = []
    for p in distinct_poses(photos):
        ref.append(transform(p["A"] @ X, depth_to_points(p["depth"], p["K"], step=2)))
    ref_pts, ref_nrm = cloud_with_normals(np.concatenate(ref), 3.0)
    # normals were oriented to the origin; flip them up (camera looks down)
    ref_nrm[ref_nrm[:, 2] < 0] *= -1

    # 3. time offset
    moving = moving_intervals(bag["markers"])
    mov = [s for s in stamps if any(a + 3e8 < s < b - 3e8 for a, b in moving)]
    sample = [(s, decode_depth(bag["depth"][s])) for s in mov[:: max(1, len(mov) // 120)]]
    if args.offset_ms is not None:
        offset, curve = args.offset_ms, []
    else:
        offset, curve = find_offset(sample, ref_pts, ref_nrm, K, Y, X, tf, np.arange(-300, 201, 20))
        fine = np.arange(offset - 20, offset + 21, 4)
        offset, curve2 = find_offset(sample, ref_pts, ref_nrm, K, Y, X, tf, fine)
        curve += curve2
    zero = find_offset(sample, ref_pts, ref_nrm, K, Y, X, tf, [0.0])[1][0][1] if sample else None
    best = min(c[1] for c in curve) if curve else None
    report["time_offset"] = {"offset_ms": offset, "moving_frames_used": len(sample), "curve": sorted(curve),
                             "median_mm_at_0": zero, "median_mm_at_best": best}
    print(f"[3] video time offset {offset:+.0f} ms (moving-frame residual {zero:.2f} mm at 0 -> {best:.2f} mm)"
          if curve else f"[3] video time offset fixed at {offset:+.0f} ms")

    # 4. fusion
    skipped = [0]

    use_raw = args.depth == "raw" and bag["depth_raw"] and bag["info_raw"] is not None and bag["T_color_depth"] is not None
    if args.depth == "raw" and not use_raw:
        print("    raw depth, its camera_info or the depth->color extrinsics are missing; using aligned depth")
    Kd = np.array(bag["info_raw"].k).reshape(3, 3) if use_raw else None
    T_cd = bag["T_color_depth"] if use_raw else None
    color_stamps = np.array(sorted(bag["color"]))
    raw_stamps = sorted(bag["depth_raw"])

    def nearest_color(s, tol_ns=25e6):
        i = int(np.searchsorted(color_stamps, s))
        best = min((abs(color_stamps[j] - s), color_stamps[j]) for j in (i - 1, i) if 0 <= j < len(color_stamps))
        return decode_color(bag["color"][best[1]]) if best[0] <= tol_ns else None

    def frames():
        if use_raw:
            for s in raw_stamps[:: args.every]:
                try:
                    C = tf.T("base_link", "tool0", s + offset * 1e6) @ Y @ X @ T_cd
                except Exception:  # noqa: BLE001
                    skipped[0] += 1
                    continue
                d = decode_depth(bag["depth_raw"][s])
                yield color_on_depth(d, Kd, nearest_color(s), K, T_cd), d, C, Kd
            for p in photos:
                if p["depth_raw"] is not None:
                    yield (color_on_depth(p["depth_raw"], p["Kd"], p["color"], p["K"], T_cd), p["depth_raw"],
                           p["A"] @ X @ T_cd, p["Kd"])
            return
        for s in stamps[:: args.every]:
            try:
                C = tf.T("base_link", "tool0", s + offset * 1e6) @ Y @ X
            except Exception:  # noqa: BLE001
                skipped[0] += 1
                continue
            yield decode_color(bag["color"][s]), decode_depth(bag["depth"][s]), C
        for p in photos:
            yield p["color"], p["depth"], p["A"] @ X
    n_video = len(raw_stamps[:: args.every]) if use_raw else len(stamps[:: args.every])
    print(f"[4] fusing up to {n_video} video frames + {len(photos)} photos, {'raw' if use_raw else 'aligned'} depth "
          f"up to {args.max_depth:g} m, voxel {args.voxel:g} mm ...")
    vol, n_fused = fuse(frames(), K, args.voxel, args.voxel * 4, max_depth=args.max_depth)
    skipped = skipped[0]
    report["fusion"] = {"depth": "raw" if use_raw else "aligned", "max_depth_m": args.max_depth,
                        "min_weight": args.min_weight,
                        "T_color_depth": T_cd.tolist() if T_cd is not None else None}
    mesh = vol.extract_triangle_mesh(weight_threshold=args.min_weight).to_legacy()
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices) * 1000.0)
    if mesh.has_vertex_colors() and np.asarray(mesh.vertex_colors).max() > 1.0:
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(mesh.vertex_colors) / 255.0)
    mesh.compute_vertex_normals()
    pc = vol.extract_point_cloud(weight_threshold=args.min_weight).to_legacy()
    pts, rgb = np.asarray(pc.points) * 1000.0, np.asarray(pc.colors)
    if len(rgb) and rgb.max() > 1.0:
        rgb = rgb / 255.0
    pc.points = o3d.utility.Vector3dVector(pts)
    pc.colors = o3d.utility.Vector3dVector(rgb)
    o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh)
    o3d.io.write_point_cloud(str(out / "cloud.ply"), pc)
    near = pts[np.linalg.norm(pts[:, :2], axis=1) < 1200]        # far floor seen past the wall must not win
    hist, edges = np.histogram(near[:, 2], bins=np.arange(near[:, 2].min(), near[:, 2].max() + 2, 2.0))
    table_z = float(edges[np.argmax(hist)] + 1.0)               # most common height near the robot = work surface
    # top view: table and objects only (a tall wall would squash the height colours)
    top = (pts[:, 2] > table_z - 30) & (pts[:, 2] < table_z + 250)
    img, hm, td = topdown(pts[top], rgb[top])
    td["table_z_mm"] = table_z
    cv2.imwrite(str(out / "topdown.png"), img)
    cv2.imwrite(str(out / "height.png"), hm)
    up = pts[:, 2] > table_z - 30
    fimg, fv = front(pts[up], rgb[up])
    cv2.imwrite(str(out / "front.png"), fimg)
    walls = find_walls(pts, table_z)
    for w in walls:
        print(f"{w['kind']}: normal {w['normal']}, x ~{w['x_mm_median']:.0f} mm, flatness {w['flatness_rms_mm']:.1f} mm, "
              f"y {w['y_range_mm'][0]:.0f}..{w['y_range_mm'][1]:.0f}, z {w['z_range_mm'][0]:.0f}..{w['z_range_mm'][1]:.0f} mm")
    if not any(w["kind"] == "wall" for w in walls):
        print("wall: none found above the table")
    # uncropped overviews with a mm grid, for choosing the workspace box
    ov = {}
    for name, a in (("overview_top", (0, 1, 2, False, True)),      # from above: right = +X, up = +Y, highest wins
                    ("overview_front", (1, 2, 0, True, True)),     # from the robot toward +X: right = -Y, farthest wins
                    ("overview_side", (0, 2, 1, False, False))):   # from -Y: right = +X, up = +Z, nearest (lowest y) wins
        im, info = overview(pts, rgb, *a)
        cv2.imwrite(str(out / f"{name}.png"), im)
        ov[name] = info
    if args.box is not None:
        x0, x1, y0, y1, z0, z1 = args.box
        bb = o3d.geometry.AxisAlignedBoundingBox(np.array([x0, y0, z0], float), np.array([x1, y1, z1], float))
        o3d.io.write_triangle_mesh(str(out / "workspace_mesh.ply"), mesh.crop(bb))
        o3d.io.write_point_cloud(str(out / "workspace_cloud.ply"), pc.crop(bb))
        print(f"workspace box saved: x {x0:g}..{x1:g}, y {y0:g}..{y1:g}, z {z0:g}..{z1:g} mm")

    # consistency of the fused map with every photo (independent check of the whole chain)
    tree = cKDTree(pts)
    per = {}
    for p in photos:
        w = transform(p["A"] @ X, depth_to_points(p["depth"], p["K"], step=6))
        dist, _ = tree.query(w, distance_upper_bound=20)
        per[p["name"]] = float(np.median(dist[np.isfinite(dist)]))
    report["map"] = {"frames_fused": n_fused, "video_frames_skipped": skipped, "points": len(pts),
                     "triangles": len(mesh.triangles), "voxel_mm": args.voxel, "topdown": td, "front": fv, "walls": walls, "overviews": ov, "box_mm": args.box,
                     "photo_to_map_median_mm": per,
                     "bounds_mm": {"min": pts.min(0).tolist(), "max": pts.max(0).tolist()}}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"map: {len(pts)} points, {len(mesh.triangles)} triangles, area x {td['x_range_mm'][0]:.0f}..{td['x_range_mm'][1]:.0f} "
          f"y {td['y_range_mm'][0]:.0f}..{td['y_range_mm'][1]:.0f} mm; photo-to-map median "
          f"{np.median(list(per.values())):.2f} mm (max {max(per.values()):.2f})")
    print(f"saved {out}")


if __name__ == "__main__":
    sys.exit(main())
