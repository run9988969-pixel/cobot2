"""웹캠 사진 → 얼굴 → 시선 방향 (MediaPipe + UniGaze-B). 사진은 메모리에만 있고 저장하지 않는다.

torch, mediapipe, unigaze가 있는 파이썬 환경에서만 쓸 수 있어 필요할 때 불러온다.
UniGaze 가중치는 비상업용 라이선스(MG-NC-RAI-2.0)다.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .gaze_geometry import vec

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


@dataclass
class Look:
    """한 장의 사진에서 본 시선. eye: 눈 사이 위치 (base_link, mm). way_cam: 웹캠 기준 방향."""

    t: float
    eye: np.ndarray
    Rn: np.ndarray
    yaw: float
    pitch: float
    head: np.ndarray

    @property
    def way_cam(self):
        return self.Rn.T @ vec(self.yaw, self.pitch)


class EthNormalizer:
    """Data normalization as in the ETH-XGaze reference code (normalization_example.py):
    virtual camera f=960 at 600 mm from the face centre, 224x224 output, head x-axis
    kept horizontal. Head pose from MediaPipe landmarks + MediaPipe canonical face
    model via solvePnP. Camera intrinsics are APPROXIMATED (HFOV ~70 deg, no
    distortion) because the webcam is not calibrated."""
    FOCAL_NORM, DIST_NORM, ROI = 960.0, 600.0, (224, 224)
    EYE_CORNERS = [33, 133, 362, 263]
    NOSE = [98, 327]            # nostril corners (stand-in for ETH's nose landmarks)

    def __init__(self, landmarker, face_model, hfov_deg):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(landmarker)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1))
        with open(face_model, encoding="utf-8") as f:
            V = np.array([list(map(float, l.split()[1:4])) for l in f if l.startswith("v ")])
        # canonical model: cm, y up, z towards viewer  ->  OpenCV: mm, y down, z away
        self.model3d = V * np.array([10.0, -10.0, -10.0])
        self.hfov = hfov_deg
        self.K = None
        self.rvec = self.tvec = None

    def __call__(self, frame, t_ms):
        """Return (normalized 224x224 BGR face, R_norm) or (None, None)."""
        h, w = frame.shape[:2]
        if self.K is None:
            f = (w / 2) / np.tan(np.radians(self.hfov / 2))
            self.K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
        res = self.lmk.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                      data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), t_ms)
        if not res.face_landmarks:
            return None, None
        lm = res.face_landmarks[0]
        pts2d = np.array([[lm[i].x * w, lm[i].y * h] for i in range(468)], float)
        guess = self.rvec is not None
        ok, rvec, tvec = cv2.solvePnP(self.model3d, pts2d, self.K, None,
                                      rvec=self.rvec.copy() if guess else None,
                                      tvec=self.tvec.copy() if guess else None,
                                      useExtrinsicGuess=guess, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or tvec[2, 0] <= 0:
            self.rvec = self.tvec = None
            return None, None
        self.rvec, self.tvec = rvec, tvec
        hR = cv2.Rodrigues(rvec)[0]
        Fc = hR @ self.model3d.T + tvec                      # landmarks in camera coords (mm)
        center = np.mean([Fc[:, self.EYE_CORNERS].mean(1), Fc[:, self.NOSE].mean(1)], axis=0)
        dist = np.linalg.norm(center)
        forward = center / dist
        down = np.cross(forward, hR[:, 0]); down /= np.linalg.norm(down)
        right = np.cross(down, forward); right /= np.linalg.norm(right)
        R = np.c_[right, down, forward].T
        cam_norm = np.array([[self.FOCAL_NORM, 0, self.ROI[0] / 2],
                             [0, self.FOCAL_NORM, self.ROI[1] / 2], [0, 0, 1]])
        S = np.diag([1.0, 1.0, self.DIST_NORM / dist])
        W = cam_norm @ S @ R @ np.linalg.inv(self.K)
        self.last_dist_cm = dist / 10
        return cv2.warpPerspective(frame, W, self.ROI), R

    def points(self):
        """얼굴 가운데와 두 눈의 가운데 (웹캠 기준, mm)."""
        F = cv2.Rodrigues(self.rvec)[0] @ self.model3d.T + self.tvec
        eyes = F[:, self.EYE_CORNERS].mean(1)
        return np.mean([eyes, F[:, self.NOSE].mean(1)], axis=0), eyes


def find_webcam(name="C270") -> Optional[str]:
    """이름에 name이 들어간 카메라 중 사진이 나오는 것."""
    for d in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            if name.lower() not in Path(d, "name").read_text().lower():
                continue
        except OSError:
            continue
        cap = cv2.VideoCapture("/dev/" + Path(d).name, cv2.CAP_V4L2)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return "/dev/" + Path(d).name
    return None


class WebcamGaze:
    """웹캠을 읽어 시선을 계산한다."""

    def __init__(self, store, maps, webcam="auto"):
        import torch
        import unigaze
        self.torch, self.maps = torch, maps
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.norm = EthNormalizer(store.root / "face_landmarker.task", store.root / "models/face_geometry/canonical_face_model.obj", maps.hfov)
        self.device, self.net = device, unigaze.load("unigaze_b16_joint", device=device)
        self.scale = self._face_scale()
        device_file = find_webcam() if webcam == "auto" else webcam
        if device_file is None:
            raise RuntimeError("웹캠을 찾지 못했거나 다른 프로그램이 쓰고 있습니다")
        self.cap = cv2.VideoCapture(device_file, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, maps.size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, maps.size[1])
        self.t0 = None

    def _face_scale(self):
        """실제 눈까지의 거리 / 모델이 본 거리. 스캔 때 두 카메라가 동시에 찍은 사진으로 구한다 (그 사람에게만 정확)."""
        cal = json.loads((self.maps.session_dir / "webcam_calib" / "webcam_calib.json").read_text())
        if not cal.get("eyes_mm"):
            return 1.0
        T, ratios = self.maps.T_base_webcam, []
        real = np.linalg.norm(np.array(cal["eyes_mm"]) - T[:3, 3])
        for i, f in enumerate(sorted(self.maps.session_dir.glob("snaps/*look_user*/webcam.png"))):
            self.norm.rvec = self.norm.tvec = None
            if self.norm(cv2.imread(str(f)), i + 1)[0] is not None:
                ratios.append(real / np.linalg.norm(self.norm.points()[1]))
        self.norm.rvec = self.norm.tvec = None
        return float(np.median(ratios)) if ratios else 1.0

    def predict(self, face):
        rgb = (face[:, :, ::-1].astype(np.float32) / 255.0 - MEAN) / STD
        x = self.torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            return self.net(x)["pred_gaze"][0].tolist()

    def read(self, now):
        """(웹캠 사진 또는 None, Look 또는 None)"""
        ok, frame = self.cap.read()
        if not ok:
            return None, None
        self.t0 = now if self.t0 is None else self.t0
        face, Rn = self.norm(frame, int((now - self.t0) * 1000) + 100)
        if face is None:
            return frame, None
        pitch, yaw = self.predict(face)
        T = self.maps.T_base_webcam
        eye = T[:3, :3] @ (self.norm.points()[0] * self.scale) + T[:3, 3]
        return frame, Look(now, eye, Rn, yaw, pitch, self.norm.rvec.ravel().copy())

    def close(self):
        self.cap.release()
