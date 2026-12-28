"""세 방식(현재, PCA, Cornell)의 후보를 모아 잡는 점 하나를 고르기

1. 하나라도 어기면 탈락: 물체 위인가, 작업대보다 높은가, 그리퍼에 맞는 폭인가, 손가락 자리가 비었나
   (화면 밖으로 잘린 물체도 탈락)
2. 남은 후보에 점수(100점): 무게중심, 나란한 면, Cornell 점수, 가장자리에서 떨어진 정도
3. 새 후보가 지금 고른 점보다 KEEP점 이상 높을 때만 바꾸기
"""
from collections import Counter
import cv2
import numpy as np
import torch
from config import (BASE, CANDIDATES, EDGE, KEEP, MAX_BLOCK, MAX_TILT, MAX_WIDTH, MIN_HEIGHT, MIN_WIDTH,
                    WEIGHTS)
from pca_2d.grasp_2d_pca import Pca2DConfig, estimate_grasp_2d_pca
from grconvnet import GenerativeResnet

SIZE = 224              # Cornell 모델에 넣는 사진 크기
STEP = 4                # 점을 4칸마다 하나씩 사용


def piece(values, gap):
    """0을 포함하는(없으면 0에 가장 가까운) 끊기지 않은 구간의 양 끝"""
    values = np.sort(values)
    parts = np.split(values, np.nonzero(np.diff(values) > gap)[0] + 1)
    part = min(parts, key=lambda p: max(p[0], -p[-1], 0))
    return float(part[0]), float(part[-1])


class GraspSelector:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = GenerativeResnet()
        path = BASE / "grconvnet_cornell.pt"
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval().to(self.device)
        self.reset()

    def reset(self):
        """다른 물체를 고르면 부르기"""
        self.last = None        # 지금 고른 점: 무게중심에서 떨어진 위치(mm)와 각도

    def cornell(self, frame, depth, mask):
        """픽셀마다 점수와 각도 구하기 (물체가 가운데 오도록 네모나게 잘라서)"""
        height, width = mask.shape
        ys, xs = np.nonzero(mask)
        long = max(np.ptp(xs), np.ptp(ys)) + 1
        side = int(np.clip(long * 2, SIZE, min(height, width)))
        x0 = int(np.clip((xs.min() + xs.max()) / 2 - side / 2, 0, width - side))
        y0 = int(np.clip((ys.min() + ys.max()) / 2 - side / 2, 0, height - side))
        cut, size = (slice(y0, y0 + side), slice(x0, x0 + side)), (SIZE, SIZE)
        d = cv2.resize(depth[cut].astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
        hole = d <= 0
        if hole.mean() > 0.5:
            return None
        top = float(d.max())
        d = cv2.inpaint(d / top, hole.astype(np.uint8), 3, cv2.INPAINT_NS) * top / 1000
        d = np.clip(d - d.mean(), -1, 1)[None]
        rgb = cv2.cvtColor(cv2.resize(frame[cut], size, interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        rgb = (rgb - rgb.mean()).transpose(2, 0, 1)
        x = torch.from_numpy(np.concatenate([d, rgb]).astype(np.float32))[None].to(self.device)
        with torch.inference_mode():
            quality, cos, sin, _ = [p.cpu().numpy().squeeze() for p in self.net(x)]
        blur = lambda image: cv2.GaussianBlur(image, (0, 0), 2)
        inside = cv2.resize(mask[cut].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        return dict(quality=blur(quality), angle=-np.degrees(np.arctan2(blur(sin), blur(cos)) / 2),
                    inside=inside, x0=x0, y0=y0, scale=side / SIZE)

    def __call__(self, frame, depth, mask, k, plane, info):
        """고른 결과: best(없으면 None), total(후보 수), passed(통과 수), reasons(탈락 이유)"""
        nothing = dict(best=None, total=0, passed=0, reasons=Counter())
        ai = self.cornell(frame, depth, mask) if plane is not None else None
        if ai is None:
            self.reset()
            return nothing

        # 깊이를 작업대 위의 좌표로 바꾸기 (x 오른쪽, y 아래쪽, tall 높이, 단위 mm)
        origin, up = plane
        right = np.array([1.0, 0, 0]) - up[0] * up
        right /= np.linalg.norm(right)
        axes = np.stack([right, np.cross(-up, right), up])

        def to_table(us, vs, z):
            fx, fy, cx, cy = k
            return (np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], axis=-1) - origin) @ axes.T

        def to_pixel(point):
            x, y, z = origin + np.asarray(point) @ axes
            return x * k[0] / z + k[2], y * k[1] / z + k[3]

        def pixel_to_table(u, v):
            patch = depth[max(0, int(v) - 5):int(v) + 6, max(0, int(u) - 5):int(u) + 6]
            return to_table(u, v, float(np.median(patch[patch > 0])))[:2] if (patch > 0).any() else None

        def on_mask(u, v):
            return 0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and mask[int(v), int(u)]

        vs, us = np.mgrid[0:mask.shape[0]:STEP, 0:mask.shape[1]:STEP]
        z = depth[::STEP, ::STEP].astype(float)
        good = z > 0
        points = to_table(us[good], vs[good], z[good])
        flat, tall = points[:, :2], points[:, 2]
        body = mask[::STEP, ::STEP][good]
        # 물체 테두리는 깊이가 섞이므로 높이를 볼 때는 뺀다
        solid = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8))[::STEP, ::STEP][good] > 0
        if solid.sum() < 30:
            self.reset()
            return nothing

        # 물체에서 먼 점은 빼서 빠르게 하기
        low, high = flat[body].min(axis=0) - 100, flat[body].max(axis=0) + 100
        near = ((flat > low) & (flat < high)).all(axis=1)
        points, flat, tall, body, solid = points[near], flat[near], tall[near], body[near], solid[near]
        # 화면 끝에 닿은 물체는 잘려서 폭과 무게중심을 알 수 없음
        cut_off = mask[:3].any() or mask[-3:].any() or mask[:, :3].any() or mask[:, -3:].any()

        # 무게중심: 높은 곳일수록 무겁다고 보고 평균 내기
        weight = np.clip(tall[solid], 1, None)
        heart = (flat[solid] * weight[:, None]).sum(axis=0) / weight.sum()
        reach = float(np.linalg.norm(flat[solid] - heart, axis=1).max())

        # 후보 모으기: (방식, 위치, 각도)
        found = []
        if info and "camera_mm" in info:
            found.append(("current", ((np.array(info["camera_mm"]) - origin) @ axes.T)[:2],
                          info["angle_deg"]))
        pca = estimate_grasp_2d_pca(points[body] * (0.001, -0.001, 0.001), Pca2DConfig())
        if pca is not None:
            found.append(("PCA", np.array([pca.pos_m[0], -pca.pos_m[1]]) * 1000, -pca.yaw_deg))
        rest = np.where(ai["inside"], ai["quality"], -np.inf)
        for _ in range(CANDIDATES):         # 점수가 높은 곳부터, 서로 떨어진 곳에서 뽑기
            row, col = np.unravel_index(rest.argmax(), rest.shape)
            if rest[row, col] < 0.2:
                break
            place = pixel_to_table(ai["x0"] + (col + 0.5) * ai["scale"],
                                   ai["y0"] + (row + 0.5) * ai["scale"])
            if place is not None:
                found.append(("Cornell", place, float(ai["angle"][row, col])))
            rest[max(0, row - 7):row + 8, max(0, col - 7):col + 8] = -np.inf
        if self.last is not None:
            found.append((self.last[0], heart + self.last[1], self.last[2]))

        def check(name, place, angle):
            """탈락이면 이유(글자), 통과면 점수"""
            near = solid & (np.linalg.norm(flat - place, axis=1) < 15)
            if near.sum() < 5:
                return "outside"
            top = float(np.percentile(tall[near], 90))
            if not on_mask(*to_pixel((*place, top))):
                return "outside"
            if top < MIN_HEIGHT:
                return "too low"
            if cut_off:
                return "cut off"
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            along = (flat - place) @ (c, s)         # 손가락이 닫히는 방향
            side = (flat - place) @ (-s, c)         # 그 옆 방향
            strip = body & (np.abs(side) < 10)
            if strip.sum() < 5:
                return "outside"
            low, high = piece(along[strip], 8)
            width, middle = high - low, (low + high) / 2
            if not MIN_WIDTH < width < MAX_WIDTH:
                return "bad width"
            gap = np.abs(along - middle)
            finger = (gap > 48) & (gap < 80) & (np.abs(side) < 15)
            block = float(np.percentile(tall[finger], 98)) if finger.sum() > 10 else 0.0
            if block > max(MAX_BLOCK, top - 78):
                return "blocked"

            # 점수 (0~1)
            lines = np.linspace(-10, 10, 6)
            rows = [piece(along[r], 8) for a, b in zip(lines[:-1], lines[1:])
                    if (r := body & (side >= a) & (side < b)).sum() >= 2]
            tilt = 90.0
            if len(rows) >= 4:
                tilt = max(abs(np.degrees(np.arctan(np.polyfit(np.arange(len(rows)) * 4, e, 1)[0])))
                           for e in np.array(rows).T)
            back, front = piece(side[body & (gap < 5)], 8) if (body & (gap < 5)).any() else (0, 0)
            center = place + middle * np.array([c, s])
            u, v = to_pixel((*center, top))
            col = int(np.clip((u - ai["x0"]) / ai["scale"], 0, SIZE - 1))
            row = int(np.clip((v - ai["y0"]) / ai["scale"], 0, SIZE - 1))
            parts = dict(center=1 - abs((heart - center) @ (-s, c)) / max(reach, 1),
                         side=1 - tilt / MAX_TILT,
                         ai=float(ai["quality"][row, col]),
                         edge=min(-back, front) / EDGE)
            parts = {n: WEIGHTS[n] * float(np.clip(p, 0, 1)) for n, p in parts.items()}
            half = np.array([c, s]) * width / 2
            ends = to_pixel((*(center - half), top)), to_pixel((*(center + half), top))
            return dict(name=name, angle=float((angle + 90) % 180 - 90), width=width, height=top,
                        parts=parts, score=sum(parts.values()), point=(u, v), place=center,
                        ends=ends, block=block,             # block: 손가락 자리에 있는 것의 높이
                        camera=origin + np.array([*center, top]) @ axes)    # 카메라 기준 위치 (mm)

        results = [check(*f) for f in found]
        kept = results.pop() if self.last is not None else None
        passed = [r for r in results if isinstance(r, dict)]
        best = max(passed, key=lambda r: r["score"], default=None)
        if isinstance(kept, dict) and (best is None or best["score"] < kept["score"] + KEEP):
            best = kept
        self.last = None if best is None else (best["name"], best["place"] - heart, best["angle"])
        return dict(best=best, total=len(results), passed=len(passed), heart=to_pixel((*heart, 0)),
                    reasons=Counter(r for r in results if isinstance(r, str)))
