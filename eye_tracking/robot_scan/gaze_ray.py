"""What one depth picture of the wrist camera tells about the gaze and about the box beside the table. Used by robot_look.py (which
plans with it) and gaze_confirm.py (which shows it); numbers in mm, base frame. depth: mm, same pixels as the photo. T: camera pose."""
import cv2
import numpy as np

NEAREST = 250.0                            # nearer than this is our own gripper
BOX = (300.0, 860.0, 395.0, 790.0)         # x0, x1, y0, y1: the space over the box; the wall stands behind x 895
LID = 92.0                                 # height of its lid
SURE = 25                                  # so many pixels make a thing; fewer are errors of the depth camera


def meets(depth, K, T, eye, way):
    """The first place where the gaze meets a surface of the depth picture, or None. Behind a thing the camera sees nothing of the
    gaze: there it is not a hit."""
    if depth is None:
        return None
    P = eye + np.arange(300.0, 2200.0, 4.0)[:, None] * way / np.linalg.norm(way)
    Q = (P - T[:3, 3]) @ T[:3, :3]                        # camera frame
    h, w = depth.shape[:2]
    for p, q in zip(P, Q):
        if q[2] < NEAREST:                                # behind the camera or as near as the gripper
            continue
        u, v = int(K[0, 0] * q[0] / q[2] + K[0, 2]), int(K[1, 1] * q[1] / q[2] + K[1, 2])
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            continue
        near = depth[v - 2:v + 3, u - 2:u + 3]
        near = near[near > NEAREST]
        if len(near) >= 13 and -5 <= q[2] - np.median(near) < 40:
            return p
    return None


def highest(depth, K, T):
    """How high things stand over the box: (measured, height of things without depth such as glass or black ones, share of the space
    up to 480 mm that the picture shows). What hides behind a thing is lower than it, because the camera looks down on it."""
    h, w = depth.shape
    d = depth.astype(np.float32)
    v, u = np.mgrid[0:h, 0:w]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1) @ T[:3, :3].T
    x0, x1, y0, y1 = BOX

    def over(P):
        return (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1)
    # measured things, without the false depth at the edges of things and without single spots
    jump = cv2.morphologyEx(d, cv2.MORPH_GRADIENT, np.ones((5, 5)))
    spots, _ = cv2.filterSpeckles(depth.clip(0, 32000).astype(np.int16), 0, 200, 30)
    P = T[:3, 3] + ray * d[..., None]
    z = np.sort(P[..., 2][over(P) & (d > NEAREST) & (jump < 40) & (spots > 0)])
    top = float(z[-SURE]) if len(z) >= SURE else LID
    # without depth: it stands where the ray of its nearest pixel meets the lid, and is as high as its farthest ray is there
    with np.errstate(all="ignore"):
        lid = T[:3, 3] + ray * ((LID - T[2, 3]) / ray[..., 2])[..., None]
    hole = ((depth == 0) & (ray[..., 2] < 0) & over(lid)).astype(np.uint8)
    hole = cv2.morphologyEx(hole, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, name, st, _ = cv2.connectedComponentsWithStats(hole)
    glass = LID
    for i in range(1, n):
        if st[i][4] < 400:
            continue
        m = name == i
        foot = np.percentile(lid[..., 1][m], 2)
        r = ray[m]
        up = T[2, 3] + r[:, 2] * (foot - T[1, 3]) / r[:, 1]
        glass = max(glass, float(np.percentile(up, 98)))
    G = np.stack(np.meshgrid(np.arange(x0 + 30, x1, 30), np.arange(y0 + 5, y1, 30), np.arange(110, 481, 30.0)), -1).reshape(-1, 3)
    Q = (G - T[:3, 3]) @ T[:3, :3]
    with np.errstate(all="ignore"):
        a, b = K[0, 0] * Q[:, 0] / Q[:, 2] + K[0, 2], K[1, 1] * Q[:, 1] / Q[:, 2] + K[1, 2]
    return top, glass, float(((Q[:, 2] > NEAREST) & (a > 0) & (a < w) & (b > 0) & (b < h)).mean())
