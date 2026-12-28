"""연산용: 깊이로 작업대, 높이, 폭 재기 (ROS 없이 사용 가능)"""
import cv2
import numpy as np
from config import ROTATE


class Measurer:
    """깊이 사진으로 작업대 평면을 찾고 물체의 거리, 높이, 폭 재기 (단위 mm)"""

    STEP = 4                # 점을 4칸마다 하나씩 사용

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.plane = None   # (평면 위의 점, 위쪽 방향)

    @staticmethod
    def to_points(xs, ys, z, k):
        fx, fy, cx, cy = k
        return np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=-1)

    def find_table(self, points):
        """가장 넓은 평면을 작업대로 보기"""
        sample = points[self.rng.choice(len(points), min(3000, len(points)), replace=False)]
        best, tries = None, [self.plane] if self.plane else []
        for _ in range(60):
            a, b, c = sample[self.rng.choice(len(sample), 3, replace=False)]
            normal = np.cross(b - a, c - a)
            length = np.linalg.norm(normal)
            if length > 1:
                tries.append((a, normal / length))
        for origin, normal in tries:
            near = np.abs((sample - origin) @ normal) < 4
            if best is None or near.sum() > best.sum():
                best = near
        if best is None or best.mean() < 0.3:
            return None
        flat = sample[best]
        origin = flat.mean(axis=0)
        up = np.linalg.svd(flat - origin, full_matrices=False)[2][2]
        self.plane = (origin, -up if up[2] > 0 else up)     # 카메라를 향하는 쪽이 위
        return self.plane

    def measure(self, depth, mask, k):
        step = self.STEP
        height, width = depth.shape
        ys, xs = np.mgrid[0:height:step, 0:width:step]
        z = depth[::step, ::step].astype(float)
        good = z > 0
        points = self.to_points(xs[good], ys[good], z[good], k)
        if len(points) < 1000:
            return None
        table = self.find_table(points)
        if table is None:
            return None
        origin, up = table

        # 1. 잡을 곳: 물체에서 두툼하면서 가운데에 가까운 점
        inner = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        my, mx = np.nonzero(mask)
        far = np.hypot(mx - mx.mean(), my - my.mean())
        best = np.argmax(inner[my, mx] - 0.15 * far)
        px, py = int(mx[best]), int(my[best])
        patch = depth[max(0, py - 5):py + 6, max(0, px - 5):px + 6]
        if (patch > 0).sum() < 20:
            return None
        distance = float(np.median(patch[patch > 0]))
        center = self.to_points(np.float64(px), np.float64(py), np.float64(distance), k)

        # 2. 작업대 위의 좌표로 바꾸기 (화면 오른쪽 = 0도, 아래쪽 = 90도)
        right = np.array([1.0, 0, 0]) - up[0] * up
        right /= np.linalg.norm(right)
        down = np.cross(-up, right)
        tall = (points - origin) @ up
        flat = np.stack([(points - center) @ right, (points - center) @ down], axis=-1)
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
        on_object = eroded[::step, ::step][good] > 0
        near = on_object & (np.hypot(flat[:, 0], flat[:, 1]) < 25)
        if near.sum() < 10:
            return None
        top = float(np.percentile(tall[near], 90))

        # 3. 방향마다 잡을 폭과, 손가락이 내려갈 자리의 장애물 높이 보기
        full = mask[::step, ::step][good]
        choice = None
        for angle in (range(-80, 91, 10) if ROTATE else [0]):
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            along = flat[:, 0] * c + flat[:, 1] * s
            side = -flat[:, 0] * s + flat[:, 1] * c
            strip = along[full & (np.abs(side) < 10)]
            if len(strip) < 5:
                continue
            low, high = np.percentile(strip, [1, 99])
            middle, grip = (low + high) / 2, high - low
            gap = np.abs(along - middle)
            finger = (gap > 48) & (gap < 80) & (np.abs(side) < 15)
            block = float(np.percentile(tall[finger], 98)) if finger.sum() > 10 else 0.0
            cost = grip + 3 * max(0.0, block - 8) + 0.1 * abs(angle)
            if choice is None or cost < choice[0]:
                choice = (cost, angle, middle, grip, block, c, s)
        if choice is None:
            return None
        _, angle, middle, grip, block, c, s = choice
        target = center + middle * (c * right + s * down)
        target = target + (top - (target - origin) @ up) * up     # 물체 윗면 높이에 맞추기
        return dict(camera_mm=[round(float(v), 1) for v in target],
                    distance_mm=round(distance, 1), height_mm=round(top, 1),
                    width_mm=round(float(grip), 1), angle_deg=int(angle),
                    side_mm=round(block, 1))
