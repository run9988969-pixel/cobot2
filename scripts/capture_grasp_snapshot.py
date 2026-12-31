#!/usr/bin/env python3
"""실행 중인 Gazebo/실기에서 로봇 이동 없이 RGB-D 1장 + CameraInfo + /tf 스냅샷(.npz)을 저장한다.

사용 예:
  source scripts/ros_env.sh local 4
  python3 scripts/capture_grasp_snapshot.py --out runs/pineapple_3d_gif/snapshot.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.parameter import Parameter
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
import tf2_ros


def _tf_to_mat(tf_msg) -> np.ndarray:
    t = tf_msg.transform.translation
    q = tf_msg.transform.rotation
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only RGB-D + CameraInfo + TF snapshot (.npz)")
    ap.add_argument("--out", required=True, help="출력 .npz 경로")
    ap.add_argument("--rgb-topic", default="/camera/color/image_raw")
    ap.add_argument("--depth-topic", default="/camera/aligned_depth_to_color/image_raw")
    ap.add_argument("--info-topic", default="/camera/color/camera_info")
    ap.add_argument("--base-frame", default="base_link")
    ap.add_argument("--floor-z-m", type=float, default=0.099)
    ap.add_argument("--sim-time", action="store_true", help="Gazebo /clock 사용 시 지정")
    ap.add_argument("--timeout-s", type=float, default=8.0)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    overrides = [Parameter("use_sim_time", Parameter.Type.BOOL, True)] if args.sim_time else []
    node = Node("cobot2_snapshot_capturer", parameter_overrides=overrides)
    br = CvBridge()
    tf_buf = tf2_ros.Buffer()
    tf_lis = tf2_ros.TransformListener(tf_buf, node)

    st = {"rgb": None, "depth_m": None, "ci": None, "cam_frame": "", "depth_stamp": None}

    def cb_rgb(msg: Image) -> None:
        if st["rgb"] is None:
            st["rgb"] = br.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def cb_depth(msg: Image) -> None:
        if st["depth_m"] is None:
            raw = br.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            if raw.dtype == np.uint16:
                st["depth_m"] = raw.astype(np.float32) * 0.001
            else:
                st["depth_m"] = raw.astype(np.float32)
            st["cam_frame"] = msg.header.frame_id or "camera_color_optical_frame"
            st["depth_stamp"] = msg.header.stamp

    def cb_info(msg: CameraInfo) -> None:
        if st["ci"] is None:
            st["ci"] = msg

    node.create_subscription(Image, args.rgb_topic, cb_rgb, 5)
    node.create_subscription(Image, args.depth_topic, cb_depth, 5)
    node.create_subscription(CameraInfo, args.info_topic, cb_info, 5)

    t0 = time.monotonic()
    T_base_cam = None
    while time.monotonic() - t0 < args.timeout_s:
        rclpy.spin_once(node, timeout_sec=0.05)
        if st["rgb"] is not None and st["depth_m"] is not None and st["ci"] is not None:
            try:
                tf_msg = tf_buf.lookup_transform(args.base_frame, st["cam_frame"], rclpy.time.Time())
                T_base_cam = _tf_to_mat(tf_msg)
                break
            except Exception:
                pass

    node.destroy_node()
    rclpy.shutdown()

    if T_base_cam is None or st["rgb"] is None or st["depth_m"] is None or st["ci"] is None:
        raise RuntimeError(
            f"스냅샷 캡처 실패: rgb={st['rgb'] is not None}, depth={st['depth_m'] is not None}, "
            f"ci={st['ci'] is not None}, tf={T_base_cam is not None}"
        )

    ci = st["ci"]
    intr = np.array([ci.k[0], ci.k[4], ci.k[2], ci.k[5]], dtype=np.float64)
    np.savez_compressed(
        out_path,
        rgb=st["rgb"],
        depth_m=st["depth_m"],
        intr=intr,
        T_base_cam=T_base_cam,
        cam_frame=np.array([st["cam_frame"]]),
        floor_z_m=np.array([float(args.floor_z_m)], dtype=np.float64),
    )
    rgb_png = out_path.with_name(f"{out_path.stem}_rgb.png")
    cv2.imwrite(str(rgb_png), st["rgb"])
    print(f"SAVED {out_path} ({st['rgb'].shape[1]}x{st['rgb'].shape[0]}, frame={st['cam_frame']})")
    print(f"SAVED {rgb_png}")
    print(f"cam_pos_base={np.round(T_base_cam[:3, 3], 4).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
