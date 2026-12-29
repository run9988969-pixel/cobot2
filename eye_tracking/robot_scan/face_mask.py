"""Cover every face in pictures with an opaque low-poly mask built from the MediaPipe face landmarks.

    .venv/bin/python robot_scan/face_mask.py OUT_DIR picture [picture ...] [--cover X,Y,W,H ...]

The mask is drawn only from the landmark positions; no pixel of the face is used. The originals are not changed.
A picture in which no face is found is NOT written. MediaPipe misses side faces and small faces in the background:
ALWAYS look at the result before sharing it, and cover what is left with --cover (pixels, one picture at a time).
"""
import argparse
import sys
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mpt
import numpy as np
from mediapipe.tasks.python import vision

MODEL = Path(__file__).resolve().parent.parent / "face_landmarker.task"
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
EYES = [([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246], 468),
        ([263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466], 473)]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
S = 4                                   # drawn 4x larger, then reduced


def find_faces(img, detector):
    """Landmarks (478x3, pixels) of all faces: the whole picture, then overlapping tiles for small faces."""
    h, w = img.shape[:2]
    boxes = [(0, 0, w, h)]
    for n in (2, 3):
        tw, th = min(w, 2 * w // n), min(h, 2 * h // n)
        for y in np.linspace(0, h - th, n + 1).astype(int):
            for x in np.linspace(0, w - tw, n + 1).astype(int):
                boxes.append((x, y, tw, th))
    side = min(h, w) // 2
    boxes += [(x, y, side, side) for y in range(0, h - side + 1, side // 2) for x in range(0, w - side + 1, side // 2)]
    faces = []
    for x, y, bw, bh in boxes:
        rgb = cv2.cvtColor(img[y:y + bh, x:x + bw], cv2.COLOR_BGR2RGB)
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        for lm in res.face_landmarks:
            P = np.array([[p.x * bw + x, p.y * bh + y, p.z * bw] for p in lm])
            c, size = P[:, :2].mean(0), np.ptp(P[:, 0])
            if all(np.linalg.norm(c - q[:, :2].mean(0)) > 0.5 * max(size, np.ptp(q[:, 0])) for q in faces):
                faces.append(P)
    return faces


def draw_mask(img, P):
    h, w = img.shape[:2]
    up = P[10, :2] - P[152, :2]
    up = up / np.linalg.norm(up)
    c = P[OVAL, :2].mean(0)
    d = P[OVAL, :2] - c
    high = np.clip(d @ up, 0, None)[:, None] * up          # more room upwards: forehead and hairline
    ring = c + 1.28 * d + 0.30 * high
    pts = np.r_[P[:468, :2], ring]
    z = np.r_[P[:468, 2], np.full(len(ring), P[OVAL, 2].mean() + 0.15 * np.ptp(P[:, 0]))]
    lo = np.floor(ring.min(0)).astype(int) - 4
    size = np.ceil(ring.max(0)).astype(int) + 4 - lo
    q = (pts - lo) * S
    lay = np.zeros((size[1] * S, size[0] * S, 3), np.uint8)
    alpha = np.zeros(lay.shape[:2], np.uint8)
    hull = cv2.convexHull(((ring - lo) * S).astype(np.int32))
    cv2.fillConvexPoly(alpha, hull, 255)
    lay[:] = (120, 80, 40)
    sub = cv2.Subdiv2D((0, 0, lay.shape[1], lay.shape[0]))
    index = {}
    for i, p in enumerate(q):
        p = (float(np.clip(p[0], 0, lay.shape[1] - 1)), float(np.clip(p[1], 0, lay.shape[0] - 1)))
        index[sub.insert(p)] = i
    light = np.array([-0.35, -0.55, -0.76])
    tris = []
    for t in sub.getTriangleList():
        ids = []
        for k in range(3):
            _, _, v = sub.locate((float(t[2 * k]), float(t[2 * k + 1])))
            ids.append(index.get(v))
        if None not in ids:
            tris.append(ids)
    for ids in tris:
        a, b, e = (np.r_[q[i], z[i] * S] for i in ids)
        n = np.cross(b - a, e - a)
        n = n / (np.linalg.norm(n) + 1e-9)
        s = abs(n @ light)
        cv2.fillConvexPoly(lay, np.int32([a[:2], b[:2], e[:2]]), tuple(float(v) for v in np.array([215, 165, 95]) * (0.35 + 0.75 * s)), cv2.LINE_AA)
    for ids in tris:
        cv2.polylines(lay, [np.int32([q[i] for i in ids])], True, (240, 215, 170), 1, cv2.LINE_AA)
    cv2.polylines(lay, [np.int32(q[LIPS])], True, (70, 60, 190), S, cv2.LINE_AA)
    for lid, iris in EYES:
        cv2.fillPoly(lay, [np.int32(q[lid])], (250, 250, 250), cv2.LINE_AA)
        cv2.polylines(lay, [np.int32(q[lid])], True, (60, 40, 20), S // 2, cv2.LINE_AA)
        r = max(2, int(0.28 * np.linalg.norm(q[lid[0]] - q[lid[8]]) / 2))
        cv2.circle(lay, tuple(np.int32((P[iris, :2] - lo) * S)), r, (0, 0, 230), -1, cv2.LINE_AA)
    r = max(1, int(np.ptp(P[:, 0]) * S / 170))
    for p in q[:468]:
        cv2.circle(lay, tuple(np.int32(p)), r, (90, 255, 120), -1, cv2.LINE_AA)
    cv2.polylines(lay, [hull], True, (60, 40, 20), S * 2, cv2.LINE_AA)
    lay = cv2.resize(lay, tuple(int(v) for v in size), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, tuple(int(v) for v in size), interpolation=cv2.INTER_AREA) > 0
    x0, y0 = np.maximum(lo, 0)
    x1, y1 = min(w, lo[0] + size[0]), min(h, lo[1] + size[1])
    a = alpha[y0 - lo[1]:y1 - lo[1], x0 - lo[0]:x1 - lo[0]]
    img[y0:y1, x0:x1][a] = lay[y0 - lo[1]:y1 - lo[1], x0 - lo[0]:x1 - lo[0]][a]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("pictures", nargs="+")
    ap.add_argument("--cover", action="append", default=[], metavar="X,Y,W,H", help="also cover this box with a plain oval")
    args = ap.parse_args()
    if args.cover and len(args.pictures) > 1:
        ap.error("--cover works on one picture at a time")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(MODEL)), num_faces=4))
    for f in map(Path, args.pictures):
        img = cv2.imread(str(f))
        faces = find_faces(img, det) if img is not None else []
        if not faces:
            print(f"{f}: no face found, NOT written")
            continue
        for P in faces:
            draw_mask(img, P)
        for box in args.cover:
            x, y, bw, bh = map(int, box.split(","))
            cv2.ellipse(img, (x + bw // 2, y + bh // 2), (bw // 2, bh // 2), 0, 0, 360, (215, 165, 95), -1, cv2.LINE_AA)
            cv2.ellipse(img, (x + bw // 2, y + bh // 2), (bw // 2, bh // 2), 0, 0, 360, (60, 40, 20), 2, cv2.LINE_AA)
        target = out / f"{f.stem}_mask.png"
        if target.resolve() == f.resolve():
            sys.exit("would overwrite the original")
        cv2.imwrite(str(target), img)
        print(f"{f}: {len(faces)} face(s), widths {[int(np.ptp(P[:, 0])) for P in faces]} px -> {target}")


if __name__ == "__main__":
    main()
