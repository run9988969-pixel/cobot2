"""SAM 2가 나눈 조각 중 물건으로 볼 것만 골라 시선에 가까운 순서로 놓는다. 순수 Python이며 이름은 알지 못한다."""

from __future__ import annotations

import cv2
import numpy as np

SMALLEST, BIGGEST = 12.0, 300.0            # longest side of a thing (mm)
CUT_BIG = 100.0                            # cut by the picture's edge and larger than this = table, wall
NEAREST, FARTHEST = 250.0, 1500.0          # distance from the camera (mm): nearer = gripper, further = room
PLAIN = 10.0                               # colour step to the surroundings below this = shadow, paper edge
SAME = 0.7                                 # this much inside a larger thing = part of it
PART_PLAIN = 7.0                           # the same for a button on a panel: often the panel's own colour
TWIN = 0.5                                 # a part at least this large compared to what holds it = the same thing found twice
MOST = 9                                   # things offered (number keys 1-9), as in gaze_test



def step(lab, mask):
    """Colour difference between the inside of the piece and just outside."""
    m, b = mask.astype(np.uint8), np.ones((3, 3), np.uint8)
    inside = cv2.erode(m, b, iterations=2) > 0
    outside = (cv2.dilate(m, b, iterations=9) > 0) & (cv2.dilate(m, b, iterations=2) == 0)
    if not inside.any() or not outside.any():
        return 0.0
    return float(np.linalg.norm(np.median(lab[inside], axis=0) - np.median(lab[outside], axis=0)))


def largest(mask):
    """The largest connected piece of a mask."""
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return mask if n < 3 else label == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())


def things(masks, image, depth, K, T, eye, way, parts=False):
    """[dict(point, pixel, size, off, outline)], nearest to the gaze first. depth: mm, same pixels as the image. T: camera in the
    base frame. eye, way: where the user's eye is and where it looks (base frame).
    parts: also what lies on a larger thing (the buttons of a panel); a panel with two or more of them is then left out itself."""
    out, lab = [], cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = image.shape[:2]
    way = np.asarray(way, float) / np.linalg.norm(way)
    if parts:                                              # stray specks would make a button look larger than it is
        masks = [largest(m) for m in masks if m.any()]
    for mask in sorted(masks, key=lambda m: -int(m.sum())):
        v, u = np.nonzero(mask)
        if len(v) < 150:
            continue
        d = depth[v, u].astype(float)
        ok = (d > NEAREST) & (d < FARTHEST)
        if ok.mean() < 0.4:
            continue
        mid = float(np.median(d[ok]))
        size = max(np.ptp(u) / K[0][0], np.ptp(v) / K[1][1]) * mid
        cut = v.min() < 3 or u.min() < 3 or v.max() > h - 4 or u.max() > w - 4
        if not SMALLEST <= size <= (CUT_BIG if cut else BIGGEST):
            continue
        around = [o for o in out if (mask & o["mask"]).sum() > SAME * len(v)]
        if around and (not parts or any(len(v) > TWIN * o["mask"].sum() for o in around)) or step(lab, mask) < (PART_PLAIN if around else PLAIN):
            continue
        deep = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        c = np.array([u.mean(), v.mean()])
        if deep[int(c[1]), int(c[0])] < 2:                 # bent things: their middle may lie beside them
            c = np.array(np.unravel_index(deep.argmax(), deep.shape))[::-1].astype(float)
        p = (T @ np.array([(c[0] - K[0][2]) / K[0][0] * mid, (c[1] - K[1][2]) / K[1][1] * mid, mid, 1.0]))[:3]
        to = (p - eye) / np.linalg.norm(p - eye)
        rims = [c[:, 0] for c in cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
        edge = max(rims, key=len)
        full = cv2.drawContours(np.zeros((h, w), np.uint8), rims, -1, 1, -1)       # the holes, to colour exactly the piece
        holes = [c[:, 0] for c in cv2.findContours(full & ~mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
        out.append(dict(mask=mask, point=p, pixel=c, size=float(size), off=float(np.degrees(np.arccos(np.clip(to @ way, -1, 1)))), outline=edge, rims=rims, holes=holes,
                        cut=bool(cut), span=[int(np.ptp(u)), int(np.ptp(v))], holds=0))
        for o in around:
            o["holds"] += 1
    out = [o for o in out if o["holds"] < 2]
    for o in out:
        del o["mask"]
    return sorted(out, key=lambda o: o["off"])
