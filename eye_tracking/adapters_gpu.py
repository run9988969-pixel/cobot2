"""GPU gaze-model adapters for evaluate.py.

Each adapter follows the original implementation's preprocessing, then returns
features whose first two values are the horizontal / vertical gaze signals.
The common calibration regression in evaluate.py maps them to the screen.
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class L2CSAdapter:
    """L2CS-Net (ResNet-50, Gaze360 weights) with the upstream pipeline:
    RetinaFace box -> crop -> RGB -> 224x224 -> Resize(448) + ImageNet norm
    -> 90-bin softmax expectation (4 deg bins, -180..180) for pitch and yaw.
    Source: third_party/L2CS-Net/l2cs/pipeline.py, l2cs/utils.py.
    Weights: models/l2cs/l2cs_gaze360_resnet50.safetensors (py-feat repack of
    L2CSNet_gaze360.pkl). Gaze360 terms: research use only, no commercial use.
    Features: [yaw, pitch] in radians (no blink rejection: L2CS has no blink signal).
    """
    name = "l2cs"

    def __init__(self):
        import torch
        from face_detection import RetinaFace
        from l2cs.utils import getArch, prep_input_numpy
        from safetensors.torch import load_file
        self.torch, self.prep = torch, prep_input_numpy
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = getArch("ResNet50", 90)
        self.model.load_state_dict(load_file(os.path.join(HERE, "models", "l2cs",
                                                          "l2cs_gaze360_resnet50.safetensors")))
        self.model.to(self.dev).eval()
        # RetinaFace weights re-saved in zip format (models/retinaface) so torch can load them
        # with weights_only=True; the original pickle was audited to hold only tensors.
        rf = os.path.join(HERE, "models", "retinaface", "mobilenet0.25_Final.pth")
        self.detector = (RetinaFace(gpu_id=0, model_path=rf) if self.dev.type == "cuda"
                         else RetinaFace(model_path=rf))
        self.idx = torch.arange(90, dtype=torch.float32, device=self.dev)
        self.last_dist = None

    def features(self, frame, t_ms):
        faces = self.detector(frame)
        faces = [f for f in (faces or []) if f[2] >= 0.5]
        if not faces:
            return None
        box = max(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))[0]
        x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
        x1, y1 = int(box[2]), int(box[3])
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        img = cv2.resize(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB), (224, 224))
        with self.torch.no_grad():
            pitch, yaw = self.model(self.prep(img, self.dev))
            sm = self.torch.nn.functional.softmax
            pitch = (sm(pitch, dim=1) * self.idx).sum(1) * 4 - 180
            yaw = (sm(yaw, dim=1) * self.idx).sum(1) * 4 - 180
        return np.radians([float(yaw[0]), float(pitch[0])])


# ------------------------------------------------- ETH-XGaze normalization ---
class EthNormalizer:
    """Data normalization as in the ETH-XGaze reference code (normalization_example.py):
    virtual camera f=960 at 600 mm from the face centre, 224x224 output, head x-axis
    kept horizontal. Head pose from MediaPipe landmarks + MediaPipe canonical face
    model via solvePnP. Camera intrinsics are APPROXIMATED (HFOV ~70 deg, no
    distortion) because the webcam is not calibrated."""
    FOCAL_NORM, DIST_NORM, ROI = 960.0, 600.0, (224, 224)
    EYE_CORNERS = [33, 133, 362, 263]
    NOSE = [98, 327]            # nostril corners (stand-in for ETH's nose landmarks)

    def __init__(self, hfov_deg=70.0):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        import gaze_screen
        self.mp = mp
        self.lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=gaze_screen.MODEL),
            running_mode=vision.RunningMode.VIDEO, num_faces=1))
        V = np.array([list(map(float, l.split()[1:4])) for l in
                      open(os.path.join(HERE, "models", "face_geometry", "canonical_face_model.obj"))
                      if l.startswith("v ")])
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


def pitchyaw_to_vec(pitch, yaw):
    """ETH-XGaze convention: gaze vector pointing from the eye outwards."""
    return np.array([-np.cos(pitch) * np.sin(yaw), -np.sin(pitch), -np.cos(pitch) * np.cos(yaw)])


def vec_to_yawpitch(g):
    g = g / np.linalg.norm(g)
    return np.arctan2(-g[0], -g[2]), np.arcsin(np.clip(-g[1], -1, 1))


class _EthNormalizedAdapter:
    """Shared path for models trained on ETH-XGaze-normalized faces: normalize ->
    model -> (pitch, yaw) in normalized space -> rotate back to the camera frame.
    Subclasses set ORDER ("py" or "yp": order of the two model outputs) and predict().
    The sign convention of the gaze vector cancels out (R is linear), so one
    encode/decode pair is used for every model."""
    ORDER = "py"
    USES_HFOV = True                       # the normalization needs the camera focal length

    def __init__(self, hfov=70.0):
        import torch
        self.torch = torch
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.norm = EthNormalizer(hfov)
        self.last_dist = None
        self.raw = None                    # last raw model output, for sanity checks

    def features(self, frame, t_ms):
        face, R = self.norm(frame, t_ms)
        if face is None:
            return None
        with self.torch.no_grad():
            a, b = self.predict(face)
        self.raw = (a, b)
        pitch, yaw = (a, b) if self.ORDER == "py" else (b, a)
        yaw_c, pitch_c = vec_to_yawpitch(R.T @ pitchyaw_to_vec(pitch, yaw))
        return np.array([yaw_c, pitch_c])


class GazeTRAdapter(_EthNormalizedAdapter):
    """GazeTR-Hybrid (ResNet-18 + 6-layer transformer), ETH-XGaze weights GazeTR-H-ETH.pt
    (CC BY-NC-SA 4.0). Input as in upstream reader.py: cv2 BGR -> ToTensor (0..1).
    Output order checked on our recordings (see check_output_order in evaluate notes)."""
    name = "gazetr"
    ORDER = "yp"           # trained on trainYP.label; verified on recordings (yaw first)

    def __init__(self, hfov=70.0):
        super().__init__(hfov)
        import sys
        sys.path.insert(0, os.path.join(HERE, "third_party", "GazeTR"))
        import model as gazetr_model
        self.net = gazetr_model.Model()
        torch = self.torch

        def forward(x_in, net=self.net):      # upstream forward, minus its hard-coded .cuda()
            feature = net.base_model(x_in["face"])
            bs = feature.size(0)
            feature = feature.flatten(2).permute(2, 0, 1)
            feature = torch.cat([net.cls_token.repeat((1, bs, 1)), feature], 0)
            pos = net.pos_embedding(torch.arange(0, 50, device=feature.device))
            feature = net.encoder(feature, pos).permute(1, 2, 0)[:, :, 0]
            return net.feed(feature)
        self.net.forward = forward
        self.net.load_state_dict(self.torch.load(os.path.join(HERE, "models", "gazetr", "GazeTR-H-ETH.pt"),
                                                 map_location="cpu", weights_only=True))
        self.net.to(self.dev).eval()

    def predict(self, face):
        x = self.torch.from_numpy(face).permute(2, 0, 1).float().div(255).unsqueeze(0).to(self.dev)
        return self.net({"face": x})[0].tolist()


class UniGazeAdapter(_EthNormalizedAdapter):
    """UniGaze-B (ViT-B/16, MAE pre-training, joint-dataset gaze weights from
    Hugging Face UniGaze/UniGaze-models; MG-NC-RAI-2.0 non-commercial license).
    Input as in upstream predict_gaze_video.py: BGR -> RGB -> ToTensor + ImageNet mean/std.
    Output: (pitch, yaw)."""
    name = "unigaze_b"
    ORDER = "py"
    MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])

    def __init__(self, hfov=70.0):
        super().__init__(hfov)
        import unigaze
        self.net = unigaze.load("unigaze_b16_joint", device=str(self.dev))

    def predict(self, face):
        rgb = face[:, :, ::-1].astype(np.float32) / 255.0
        rgb = (rgb - self.MEAN) / self.STD
        x = self.torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(self.dev)
        return self.net(x)["pred_gaze"][0].tolist()


class PureGazeAdapter(_EthNormalizedAdapter):
    """PureGaze (ResNet-50, trained on ETH-XGaze, CC BY-NC) with ETH-XGaze normalized input.
    Input as in upstream reader_adap.py: cv2 BGR image -> ToTensor (0..1), no mean/std.
    ETH-trained output order is (pitch, yaw) (upstream README); verified on recordings."""
    name = "puregaze"
    ORDER = "py"

    def __init__(self, hfov=70.0):
        super().__init__(hfov)
        import sys
        from safetensors.torch import load_file
        sys.path.insert(0, os.path.join(HERE, "third_party", "PureGaze", "model"))
        import modules
        torch = self.torch

        class Net(torch.nn.Module):          # upstream Model, without ImageNet download
            def __init__(self):
                super().__init__()
                self.feature = modules.resnet50(pretrained=False)
                self.gazeEs = modules.ResGazeEs()
                self.deconv = modules.ResDeconv(modules.BasicBlock)

            def forward(self, x):
                return self.gazeEs(self.feature(x))

        self.net = Net()
        self.net.load_state_dict(load_file(os.path.join(HERE, "models", "puregaze",
                                                        "Res50_PureGaze_ETH.safetensors")))
        self.net.to(self.dev).eval()

    def predict(self, face):
        x = self.torch.from_numpy(face).permute(2, 0, 1).float().div(255).unsqueeze(0).to(self.dev)
        return self.net(x)[0].tolist()
