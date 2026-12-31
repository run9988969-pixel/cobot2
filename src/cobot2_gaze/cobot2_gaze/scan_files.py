"""스캔 사진 폴더(`scans/<시각>_sweep/snaps/`)를 쓰고 읽는다. 예전 프로그램이 찍은 폴더도 읽는다. 순수 Python.

사진마다 color.png, depth_aligned.png(mm), pose.json(그때 카메라의 위치), frames.json(카메라 정보)이 있고
사람을 찍은 자리에는 webcam.png와 webcam.json이 더 있다. 얼굴 사진이므로 저장소에 올리지 않는다.
`moving/`에는 이동 중에 찍은 사진이 있다(정밀 맵용). 시각마다 .jpg, .png(깊이 mm), .json(카메라 위치, 관절, 도는 속도)이다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .json_files import load_json, save_json


@dataclass
class Snap:
    name: str
    label: str
    color: np.ndarray
    depth: np.ndarray           # mm, 0 = 모름
    K: np.ndarray
    T: np.ndarray               # 카메라 → base_link (mm)
    folder: Path
    joints: Optional[list] = None       # 맵 넓히기와 이동 중 사진에서만 적는다
    body: Optional[tuple] = None        # (점, 두께): 사진에 찍혔을 수 있는 로봇 자신

    def webcam(self):
        """(사진, 웹캠 정보) 또는 None"""
        f = self.folder / "webcam.png"
        return (cv2.imread(str(f)), load_json(self.folder / "webcam.json")) if f.exists() else None


def new_session(scans, kind="sweep") -> Path:
    folder = Path(scans) / (time.strftime("%Y%m%d_%H%M%S") + "_" + kind)
    folder.mkdir(parents=True)
    return folder


def save_snap(session, k, label, photo, webcam=None, joints=None):
    """webcam: (사진, 정보)"""
    d = Path(session) / "snaps" / f"{k:02d}_{label.replace(' ', '_').replace('/', '_')}"
    d.mkdir(parents=True)
    cv2.imwrite(str(d / "color.png"), photo.image)
    cv2.imwrite(str(d / "depth_aligned.png"), np.clip(np.round(photo.depth), 0, 65535).astype(np.uint16))
    h, w = photo.depth.shape
    info = dict(stamp_ns=int(1e9 * photo.t), size=[w, h], camera_info=dict(width=w, height=h, k=np.ravel(photo.K).tolist()))
    save_json(d / "frames.json", dict(color=info, depth_aligned=info, missing=[]))
    pose = dict(k=k, label=label, still=True, T_base_camera=np.asarray(photo.T).tolist())
    if joints is not None:
        pose["joints_deg"] = [float(v) for v in joints]
    save_json(d / "pose.json", pose)
    if webcam is not None:
        cv2.imwrite(str(d / "webcam.png"), webcam[0])
        save_json(d / "webcam.json", webcam[1])
    return d


def save_frame(session, frame, joints=None):
    """frame: 카메라가 보낸 그대로의 (시각 ns, JPEG, 깊이 PNG, K, 카메라의 위치, 도는 속도 도/초). joints: 그때의 관절 (도)"""
    t, jpg, png, K, T, turn = frame
    d = Path(session) / "moving"
    d.mkdir(exist_ok=True)
    (d / f"{t}.jpg").write_bytes(jpg)
    (d / f"{t}.png").write_bytes(png)
    save_json(d / f"{t}.json", dict(k=np.ravel(K).tolist(), T_base_camera=np.asarray(T).tolist(), turn_deg_s=float(turn),
                                     joints_deg=None if joints is None else [float(v) for v in joints]))


def moving_frames(session) -> list:
    return sorted((Path(session) / "moving").glob("*.json"))


def load_frame(file):
    """(Snap, 도는 속도 도/초)"""
    d = load_json(file)
    color, depth = cv2.imread(str(file.with_suffix(".jpg"))), cv2.imread(str(file.with_suffix(".png")), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None:
        raise ValueError(f"이동 중 사진을 읽을 수 없습니다: {file.stem}")
    return Snap(file.stem, "moving", color, depth, np.array(d["k"], float).reshape(3, 3), np.array(d["T_base_camera"]), file.parent, d.get("joints_deg")), d["turn_deg_s"]


def old_pose(p):
    """예전 프로그램이 적은 로봇 좌표(posx: mm, ZYZ 도)를 4x4로"""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYZ", p[3:6], degrees=True).as_matrix()
    T[:3, 3] = p[:3]
    return T


def old_mount(session) -> Optional[np.ndarray]:
    """예전 스캔에 쓴 TCP → 카메라. 지도에서 다듬은 것 중 가장 새것"""
    own = Path(session) / "map" / "T_tcp_camera_refined.npy"
    found = [own] if own.exists() else sorted(Path(session).parent.glob("*/map/T_tcp_camera_refined.npy"))
    return np.load(found[-1]) if found else None


def load_snaps(session):
    out, mount = [], None
    for d in sorted((Path(session) / "snaps").glob("*")):
        if not (d / "pose.json").exists() or not (d / "frames.json").exists():
            continue
        pose, frames = (load_json(d / f) for f in ("pose.json", "frames.json"))
        if frames.get("missing"):
            continue
        if "T_base_camera" in pose:
            T = np.array(pose["T_base_camera"])
        else:
            posx = pose.get("posx_arrived") or (pose.get("sweep_marker") or {}).get("posx")
            mount = old_mount(session) if mount is None else mount
            if posx is None or mount is None:
                continue
            T = old_pose(posx) @ mount
        color, depth = cv2.imread(str(d / "color.png")), cv2.imread(str(d / "depth_aligned.png"), cv2.IMREAD_UNCHANGED)
        if color is None or depth is None:
            continue
        out.append(Snap(d.name, pose["label"], color, depth, np.array(frames["color"]["camera_info"]["k"], float).reshape(3, 3), T, d, pose.get("joints_deg")))
    return out


def turns(T):
    """사진을 왼쪽으로 90도씩 몇 번 돌리면 세상의 위가 사진의 위가 되는지"""
    right, down = T[:3, 0], T[:3, 1]
    return int(np.argmax([-down[2], right[2], down[2], -right[2]]))


def upright(img, T):
    """(바로 세운 사진, 세운 사진의 화소를 원래 화소로 바꾸는 함수)"""
    h, w = img.shape[:2]
    k = turns(T)
    if k == 0:
        return img, lambda p: p
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), lambda p: np.c_[w - 1 - p[:, 1], p[:, 0]]
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180), lambda p: np.c_[w - 1 - p[:, 0], h - 1 - p[:, 1]]
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), lambda p: np.c_[p[:, 1], h - 1 - p[:, 0]]
