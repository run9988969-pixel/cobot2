"""Find the user's webcam pose in the robot base frame from scan photos, with no marker.

At a 'look user' photo the wrist RealSense and the webcam see the same face at the same moment
(scan_record.py saves webcam.png next to the RealSense photo). MediaPipe finds the 478 face landmarks
in both images. The RealSense depth gives each landmark's 3D position in the base frame (robot pose x
camera mount), and the webcam gives where the same landmark appears in its image. solvePnP on these
pairs could give the webcam's position and direction, but a face is small and nearly flat: free PnP cannot
tell "camera moved sideways" from "camera turned" (a synthetic test put it 37 cm / 36 deg off). So the
webcam's POSITION is measured directly: the RealSense sees the webcam body too, and its depth gives the 3D
position (starting from robot_scan/webcam_prior.json, or --webcam-pixel / --webcam-at). Only the
DIRECTION is then solved from the face landmarks (synthetic test: 2 deg; position 3 cm off: 3 deg).

    .venv/bin/python robot_scan/webcam_calib.py scans/<session>

Writes <session>/webcam_calib/webcam_calib.json (T_base_webcam, intrinsics, errors) and check.png.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
FACE_MODEL = ROOT / "face_landmarker.task"
SCANS = ROOT / "scans"
EYES = (468, 473)          # iris centres (MediaPipe face mesh with iris)
PRIOR = Path(__file__).resolve().parent / "webcam_prior.json"


def webcam_body(depth, Kc, T, guess=None, pixel=None, radius=45, near=100.0):
    """3D position (base frame) of the webcam body seen in a RealSense photo: the depth cluster around the
    projected guess, or around what is seen AT a given pixel of the original image (then the guess is not used:
    the webcam may be anywhere). Returns (position, pixel, n points) or None."""
    h, w = depth.shape
    clicked = pixel is not None
    if pixel is None:
        q = (guess - T[:3, 3]) @ T[:3, :3]
        if q[2] <= 0:
            return None
        pixel = (Kc[0, 0] * q[0] / q[2] + Kc[0, 2], Kc[1, 1] * q[1] / q[2] + Kc[1, 2])
    u0, v0 = int(round(pixel[0])), int(round(pixel[1]))
    if not (0 <= u0 < w and 0 <= v0 < h):
        return None
    ys, xs = np.mgrid[max(0, v0 - radius):min(h, v0 + radius + 1), max(0, u0 - radius):min(w, u0 + radius + 1)]
    z = depth[ys, xs].astype(float)
    m = z > 0
    P = np.c_[(xs[m] - Kc[0, 2]) * z[m] / Kc[0, 0], (ys[m] - Kc[1, 2]) * z[m] / Kc[1, 1], z[m]] @ T[:3, :3].T + T[:3, 3]
    if clicked:
        at = np.hypot(xs[m] - u0, ys[m] - v0) < 8
        if at.sum() < 10:
            return None
        ref = np.median(P[at], axis=0)
    else:
        ref = guess
    sel = np.linalg.norm(P - ref, axis=1) < near
    if sel.sum() < 30:
        return None
    c = np.median(P[sel], axis=0)
    sel = np.linalg.norm(P - c, axis=1) < 60.0                 # tighten around the body
    return np.median(P[sel], axis=0), (u0, v0), int(sel.sum())


def last_position(session):
    """Webcam position of the newest good calibration of another scan (it may have moved since the prior)."""
    for f in sorted(SCANS.glob("*/webcam_calib/webcam_calib.json"), reverse=True):
        if f.parent.parent.name != session.name:
            return np.array(json.loads(f.read_text())["position_mm"], float)
    return None


def save_where(out, name, color, T, body):
    """where.png: the RealSense photo, upright, with a mark on what was taken for the webcam. The reprojection
    error can NOT show a wrong position (30 cm off still gave under 25 px), so a person has to look at this.
    where.json: what calib_ui.py needs to turn a click on where.png into --webcam-pixel."""
    h, w = color.shape[:2]
    up, back = upright(color, T)
    uh, uw = up.shape[:2]
    up = up.copy()
    corners = back(np.array([[0, 0], [1, 0], [0, 1]], float))      # upright pixel -> original pixel is linear
    if body is not None:
        A = np.c_[corners[1] - corners[0], corners[2] - corners[0]]
        c = np.linalg.solve(A, np.array(body[1], float) - corners[0])
        c = (int(round(c[0])), int(round(c[1])))
        cv2.circle(up, c, 45, (0, 0, 0), 7)
        cv2.circle(up, c, 45, (0, 255, 0), 3)
        cv2.drawMarker(up, c, (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
    cv2.imwrite(str(out / "where.png"), up)
    (out / "where.json").write_text(json.dumps(dict(photo=name, found=body is not None, size=[uw, uh],
                                                    origin=corners[0].tolist(), dx=(corners[1] - corners[0]).tolist(),
                                                    dy=(corners[2] - corners[0]).tolist())))


def pose_matrix(p):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYZ", p[3:], degrees=True).as_matrix()
    T[:3, 3] = p[:3]
    return T


def camera_mount(session):
    own = session / "map" / "T_tcp_camera_refined.npy"
    if own.exists():
        return np.load(own), str(own)
    found = sorted(SCANS.glob("*/map/T_tcp_camera_refined.npy"), key=lambda f: f.stat().st_mtime)
    if not found:
        sys.exit("no refined camera mount found (run build_map.py on a scan first)")
    return np.load(found[-1]), str(found[-1])


def faces_finder():
    """find(bgr, min_height) -> the 478 landmarks (pixels) of the LARGEST face, or None. Faces lower than min_height (share
    of the picture) do not count: other people sit in the background of the RealSense picture."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(FACE_MODEL)), num_faces=4)
    det = vision.FaceLandmarker.create_from_options(opts)

    def tall(f):
        return np.ptp(f[:, 1])

    def once(bgr, low):
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
        h, w = bgr.shape[:2]
        found = [np.array([[p.x * w, p.y * h] for p in f]) for f in res.face_landmarks]
        return max((f for f in found if tall(f) >= low), key=tall, default=None)

    def find(bgr, min_height=0.07):
        """Whole image first; if no face (a small face in a big photo is missed), half-size tiles."""
        h, w = bgr.shape[:2]
        low = min_height * h
        lm = once(bgr, low)
        if lm is not None:
            return lm
        tiles = []
        for y0 in (0, h // 4, h // 2):
            for x0 in (0, w // 4, w // 2):
                lm = once(bgr[y0:y0 + h // 2, x0:x0 + w // 2], low)
                if lm is not None:
                    tiles.append(lm + [x0, y0])
        return max(tiles, key=tall, default=None)
    return find


def upright(img, T):
    """Rotate a RealSense image so world up is image up; return the image and a function mapping
    upright pixel coordinates back to the original image."""
    h, w = img.shape[:2]
    right, down = T[:3, 0], T[:3, 1]
    k = int(np.argmax([-down[2], right[2], down[2], -right[2]]))
    if k == 0:
        return img, lambda p: p
    if k == 1:   # 90 ccw: original (x, y) -> (y, w-1-x)
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), lambda p: np.c_[w - 1 - p[:, 1], p[:, 0]]
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180), lambda p: np.c_[w - 1 - p[:, 0], h - 1 - p[:, 1]]
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), lambda p: np.c_[p[:, 1], h - 1 - p[:, 0]]


def depth_at(depth, pts, win=2):
    out = np.full(len(pts), np.nan)
    h, w = depth.shape
    for i, (x, y) in enumerate(np.round(pts).astype(int)):
        if win <= x < w - win and win <= y < h - win:
            d = depth[y - win:y + win + 1, x - win:x + win + 1].astype(float)
            d = d[d > 0]
            if len(d) >= 5:
                out[i] = np.median(d)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--max-face-spread", type=float, default=150.0,
                    help="landmarks whose depth is further than this from the face median are dropped (mm)")
    ap.add_argument("--reproj", type=float, default=6.0, help="RANSAC reprojection threshold (webcam px)")
    ap.add_argument("--webcam-at", type=lambda v: np.array([float(x) for x in v.split(",")]), default=None,
                    metavar="X,Y,Z", help="webcam position in the base frame (mm); skips the depth measurement")
    ap.add_argument("--webcam-pixel", type=lambda v: [float(x) for x in v.split(",")], default=None, metavar="U,V",
                    help="webcam body pixel in the first usable photo's ORIGINAL (unrotated) colour image, if it moved. "
                         "Its place is then measured there, wherever it is")
    ap.add_argument("--max-dt", type=float, default=300.0,
                    help="skip pairs whose webcam and RealSense frames are further apart than this (ms)")
    ap.add_argument("--free", action="store_true", help="also solve the position from the face (unreliable)")
    args = ap.parse_args()
    session = Path(args.session)
    out = session / "webcam_calib"
    out.mkdir(exist_ok=True)
    X, mount_file = camera_mount(session)
    find = faces_finder()

    obj, img, eyes, used, K, bodies = [], [], [], [], None, []
    # where to look for the webcam: the newest good calibration, then the prior. Only 10 cm around them is
    # searched; a webcam that moved further needs --webcam-pixel (calib_ui.py: click on it)
    guesses = [last_position(session), np.array(json.loads(PRIOR.read_text())["position_mm"], float) if PRIOR.exists() else None]
    guesses = [g for g in guesses if g is not None]
    known = []                                                    # (joints, posx) of photos with a pose
    for d in sorted((session / "snaps").iterdir()):
        pj = json.loads((d / "pose.json").read_text())
        px = pj.get("posx_arrived") or (pj.get("sweep_marker") or {}).get("posx")
        if px is not None and pj.get("joints_deg"):
            known.append((np.array(pj["joints_deg"]), px))
    for d in sorted((session / "snaps").iterdir()):
        if not (d / "webcam.png").exists():
            continue
        pj = json.loads((d / "pose.json").read_text())
        fj = json.loads((d / "frames.json").read_text())
        wj = json.loads((d / "webcam.json").read_text())
        if abs(wj.get("minus_color_stamp_ms", 0.0)) > args.max_dt:
            print(f"{d.name}: webcam and RealSense frames are {wj['minus_color_stamp_ms'] / 1000:+.1f} s apart, skipped")
            continue
        posx = pj.get("posx_arrived") or (pj.get("sweep_marker") or {}).get("posx")
        if posx is None and pj.get("joints_deg") and pj.get("still"):
            # extra photos of an older scan carry no pose: reuse the pose of a photo with the same joints
            same = [px for q, px in known if np.abs(q - np.array(pj["joints_deg"])).max() < 0.05]
            posx = same[0] if same else None
        intr = wj.get("intrinsics")
        if posx is None or not intr:
            print(f"{d.name}: no robot pose or webcam intrinsics, skipped")
            continue
        Kw = np.array([[intr["f_px"], 0, intr["cx"]], [0, intr["f_px"], intr["cy"]], [0, 0, 1.0]])
        if K is not None and not np.allclose(K, Kw):
            print(f"{d.name}: different webcam intrinsics, skipped")
            continue
        K = Kw
        color = cv2.imread(str(d / "color.png"))
        depth = cv2.imread(str(d / "depth_aligned.png"), cv2.IMREAD_UNCHANGED)
        Kc = np.array(fj["color"]["camera_info"]["k"]).reshape(3, 3)
        T = pose_matrix(posx) @ X                                      # RealSense colour camera in base frame
        up, back = upright(color, T)
        lm_rs = find(up)
        lm_wc = find(cv2.imread(str(d / "webcam.png")))
        if lm_rs is None or lm_wc is None:
            print(f"{d.name}: face {'not found by the RealSense' if lm_rs is None else 'not found by the webcam'}")
            continue
        p = back(lm_rs)
        z = depth_at(depth, p)
        ok = np.isfinite(z)
        if ok.sum() < 50:
            print(f"{d.name}: only {ok.sum()} landmarks with depth, skipped")
            continue
        ok &= np.abs(z - np.nanmedian(z)) < args.max_face_spread
        P = np.c_[(p[:, 0] - Kc[0, 2]) * z / Kc[0, 0], (p[:, 1] - Kc[1, 2]) * z / Kc[1, 1], z]
        W = P @ T[:3, :3].T + T[:3, 3]
        obj.append(W[ok]); img.append(lm_wc[ok]); used.append(d.name)
        b = None
        if args.webcam_at is None:
            if args.webcam_pixel and len(used) == 1:
                b = webcam_body(depth, Kc, T, pixel=args.webcam_pixel)
                guesses = [] if b is None else [b[0]]             # the click counts, not the old places
            else:
                for g in guesses:
                    b = webcam_body(depth, Kc, T, g)
                    if b is not None:
                        guesses = [g]                             # the other photos show the same webcam
                        break
            if b is not None:
                bodies.append(b[0])
                print(f"   webcam body seen at pixel {b[1]}: {np.round(b[0]).astype(int).tolist()} mm ({b[2]} depth points)")
        if len(used) == 1:
            save_where(out, d.name, color, T, b)
        eyes.append(W[list(EYES)].mean(0) if ok[list(EYES)].all() else None)
        print(f"{d.name}: {ok.sum()} landmark pairs, face {np.nanmedian(z):.0f} mm from the RealSense, "
              f"webcam frame {wj['minus_color_stamp_ms']:+.0f} ms from the RealSense frame")
    if not obj:
        sys.exit("no photo with a face in both the RealSense and the webcam image")

    O = np.concatenate(obj).astype(np.float64)
    I = np.concatenate(img).astype(np.float64)
    if args.webcam_at is not None:
        C0, how = args.webcam_at, "given (--webcam-at)"
    elif bodies:
        C0, how = np.median(bodies, axis=0), f"RealSense depth of the webcam body ({len(bodies)} photo(s))"
    else:
        C0, how = None, None
        print("webcam body not found in the RealSense photos: give --webcam-pixel or --webcam-at; "
              "falling back to free PnP (unreliable)")
    # free PnP (position and direction from the face only), kept for comparison
    okp, rvec, tvec, inl = cv2.solvePnPRansac(O, I, K, None, reprojectionError=args.reproj, iterationsCount=2000,
                                              flags=cv2.SOLVEPNP_EPNP)
    inl = inl.ravel() if okp else np.arange(len(O))
    if okp:
        rvec, tvec = cv2.solvePnPRefineLM(O[inl], I[inl], K, None, rvec, tvec)
        Rf = cv2.Rodrigues(rvec)[0]
        C_free = (-Rf.T @ tvec).ravel()
    eye_all = [e for e in eyes if e is not None]
    target = np.mean(eye_all, axis=0) if eye_all else O.mean(0)

    def solve_rotation(C):
        def res(r):
            q = (O - C) @ Rotation.from_rotvec(r).as_matrix()
            return ((q[:, :2] / q[:, 2:3]) @ K[:2, :2].T + K[:2, 2] - I).ravel()
        zc = target - C
        zc /= np.linalg.norm(zc)
        xc = np.cross(zc, [0, 0, 1.0])
        xc /= np.linalg.norm(xc)
        r0 = Rotation.from_matrix(np.c_[xc, np.cross(zc, xc), zc]).as_rotvec()
        from scipy.optimize import least_squares
        sol = least_squares(res, r0, loss="huber", f_scale=3.0)
        return Rotation.from_rotvec(sol.x).as_matrix()

    if C0 is not None:
        Rbw = solve_rotation(C0)
        T_bw = np.eye(4)
        T_bw[:3, :3], T_bw[:3, 3] = Rbw, C0
        # sensitivity: the body centre is not the lens; move the position 2 cm each way
        ang = [np.degrees(Rotation.from_matrix(solve_rotation(C0 + dv).T @ Rbw).magnitude())
               for dv in 20.0 * np.vstack([np.eye(3), -np.eye(3)])]
        pos = [0.0]
    else:
        T_bw = np.eye(4)
        T_bw[:3, :3], T_bw[:3, 3] = Rf.T, C_free
        how, ang, pos = "free PnP from the face (unreliable)", [float("nan")], [float("nan")]
    q = (O - T_bw[:3, 3]) @ T_bw[:3, :3]
    proj = (q[:, :2] / q[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
    err = np.linalg.norm(proj - I, axis=1)
    axis = T_bw[:3, 2]
    head = float(np.degrees(np.arctan2(axis[1], axis[0])))
    pitch = float(np.degrees(np.arcsin(axis[2])))

    print(f"\nwebcam in the robot base frame: position {np.round(T_bw[:3, 3]).astype(int).tolist()} mm ({how}), "
          f"looking toward heading {head:+.0f} deg, pitch {pitch:+.0f} deg")
    print(f"landmark pairs {len(O)}, reprojection error median {np.median(err):.1f} px "
          f"(90% {np.percentile(err, 90):.1f} px)")
    if C0 is not None:
        print(f"if the position were 2 cm off, the direction would change by up to {max(ang):.1f} deg")
    if okp:
        print(f"(free PnP for comparison: position {np.round(C_free).astype(int).tolist()} mm, "
              f"{np.linalg.norm(C_free - T_bw[:3, 3]):.0f} mm away; not used)")
    eye = [e for e in eyes if e is not None]
    eye = np.mean(eye, axis=0) if eye else None

    if eye is not None:
        v = eye - T_bw[:3, 3]
        print(f"eyes at {np.round(eye).astype(int).tolist()} mm, {np.linalg.norm(v):.0f} mm from the webcam, "
              f"{np.degrees(np.arccos(v @ axis / np.linalg.norm(v))):.0f} deg off its optical axis")

    # check image: webcam image of the first photo with measured (green) and reprojected (red) landmarks
    first = cv2.imread(str(session / "snaps" / used[0] / "webcam.png"))
    n0 = len(obj[0])
    for (a, b), (c, e) in zip(I[:n0].astype(int), proj[:n0].astype(int)):
        cv2.circle(first, (a, b), 2, (0, 255, 0), -1)
        cv2.circle(first, (c, e), 2, (0, 0, 255), -1)
    cv2.imwrite(str(out / "check.png"), first)
    info = {"session": session.name, "photos": used, "camera_mount": mount_file,
            "T_base_webcam": T_bw.tolist(), "K": K.tolist(), "image_size": json.loads(
                (session / "snaps" / used[0] / "webcam.json").read_text())["size"],
            "position_mm": T_bw[:3, 3].tolist(), "heading_deg": head, "pitch_deg": pitch,
            "position_from": how, "pairs": int(len(O)),
            "reproj_px_median": float(np.median(err)), "reproj_px_p90": float(np.percentile(err, 90)),
            "direction_change_if_position_2cm_off_deg": float(max(ang)),
            "eyes_mm": None if eye is None else eye.tolist(),
            "note": "camera frame: x right, y down, z forward (OpenCV). Distortion not modelled."}
    good = C0 is not None and np.median(err) < 25
    # a bad result must not become the calibration that gaze_live.py picks up as the latest one
    (out / ("webcam_calib.json" if good else "webcam_calib_unreliable.json")).write_text(json.dumps(info, indent=1))
    if good:
        (out / "webcam_calib_unreliable.json").unlink(missing_ok=True)
        print(f"saved {out}")
    else:
        (out / "webcam_calib.json").unlink(missing_ok=True)
        print(f"NOT RELIABLE: no usable webcam calibration from this scan (kept as {out / 'webcam_calib_unreliable.json'})")


if __name__ == "__main__":
    main()
