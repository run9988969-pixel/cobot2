"""잡는 점을 정하는 세 방식을 실시간으로 비교해 보는 프로그램 (보기 전용, 로봇에 아무것도 보내지 않음)

live_object.py와 같은 폴더에 두고 실행: python3 live_grasp.py
"""
import csv
from datetime import datetime
import threading
import time
import cv2
import numpy as np
import rclpy
import torch
from pca_2d.grasp_2d_pca import Pca2DConfig, estimate_grasp_2d_pca
from grconvnet import GenerativeResnet
from camera_node import CameraNode, spin
from config import BASE, MAX_WIDTH
from measurer import Measurer
from recognizer import Finder
from view import put_text

# ===== 여기만 바꾸면 돼요 =====
START_MODE = 4          # 처음 화면 (1: 현재, 2: PCA, 3: GR Cornell, 4: 모두)
MIN_SCORE = 0.2         # GR-ConvNet 점수가 이보다 낮으면 "low score" 표시 (원래 코드의 기준)
GR_ZOOM = 2.0           # GR-ConvNet에 보여줄 범위 (물체 길이의 몇 배)
# ============================

WINDOW = "grasp compare (view only)"
NAMES = {1: "current", 2: "PCA", 3: "GR Cornell"}
COLORS = {1: (0, 0, 230), 2: (230, 90, 0), 3: (200, 0, 170)}    # 빨강, 파랑, 보라


def project(point, k):
    return point[0] * k[0] / point[2] + k[2], point[1] * k[1] / point[2] + k[3]


def table_axes(plane):
    """작업대 위의 오른쪽, 아래쪽, 위쪽 방향 (live_object.py와 같은 기준)"""
    origin, up = plane
    right = np.array([1.0, 0, 0]) - up[0] * up
    right /= np.linalg.norm(right)
    return origin, right, np.cross(-up, right), up


def make_grasp(center, direction, width, angle, k):
    """3D 위치를 화면에 그릴 점과 선으로 바꾸기"""
    half = direction * width / 2
    return dict(point=project(center, k), ends=(project(center - half, k), project(center + half, k)),
                angle=float(angle), width=float(width))


class Current:
    """1. 지금 live_object.py가 쓰는 방식"""

    def __call__(self, frame, depth, mask, k, measurer, info):
        if not info:
            return None
        _, right, down, _ = table_axes(measurer.plane)
        a = np.radians(info["angle_deg"])
        return make_grasp(np.array(info["camera_mm"]), np.cos(a) * right + np.sin(a) * down,
                          info["width_mm"], info["angle_deg"], k)


class Pca:
    """2. pca_2d 방식: 물체 전체의 중심과 가장 짧은 방향"""

    config = Pca2DConfig()          # 작업대를 높이 0으로 두고 계산

    def __call__(self, frame, depth, mask, k, measurer, info):
        if measurer.plane is None:
            return None
        origin, right, down, up = table_axes(measurer.plane)
        step = measurer.STEP
        ys, xs = np.nonzero(mask[::step, ::step])
        ys, xs = ys * step, xs * step
        z = depth[ys, xs].astype(float)
        good = z > 0
        if good.sum() < self.config.min_valid_points:
            return None
        points = measurer.to_points(xs[good], ys[good], z[good], k) - origin
        # 카메라 좌표(mm)를 작업대 좌표(m)로: x 오른쪽, y 화면 위쪽, z 작업대 위쪽
        result = estimate_grasp_2d_pca(
            np.stack([points @ right, -(points @ down), points @ up], axis=1) / 1000, self.config)
        if result is None:
            return None
        x, y = result.pos_m[:2] * 1000
        center = origin + x * right - y * down + result.z_surface_m * 1000 * up
        c, s = np.cos(result.yaw_rad), np.sin(result.yaw_rad)
        return make_grasp(center, c * right - s * down, result.width_minor_m * 1000,
                          -result.yaw_deg, k)


class GrConvNet:
    """3. GR-ConvNet: AI가 픽셀마다 점수를 매기고, 물체 안에서 가장 높은 점을 고름 (Cornell 실제 사진으로 학습)"""

    SIZE = 224

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = GenerativeResnet()
        self.net.load_state_dict(torch.load(BASE / "grconvnet_cornell.pt", map_location="cpu",
                                            weights_only=True))
        self.net.eval().to(self.device)

    def __call__(self, frame, depth, mask, k, measurer, info):
        # 물체가 가운데 오도록 네모나게 자르기
        height, width = mask.shape
        ys, xs = np.nonzero(mask)
        long = max(np.ptp(xs), np.ptp(ys)) + 1
        side = int(np.clip(long * GR_ZOOM, self.SIZE, min(height, width)))
        x0 = int(np.clip((xs.min() + xs.max()) / 2 - side / 2, 0, width - side))
        y0 = int(np.clip((ys.min() + ys.max()) / 2 - side / 2, 0, height - side))
        cut = (slice(y0, y0 + side), slice(x0, x0 + side))
        size = (self.SIZE, self.SIZE)

        # 학습할 때와 같게 다듬기 (깊이는 m, 빈 곳은 주변 값으로 채움)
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
            quality, cos, sin, wide = [p.cpu().numpy().squeeze() for p in self.net(x)]
        blur = lambda image, sigma: cv2.GaussianBlur(image, (0, 0), sigma)
        quality, wide = blur(quality, 2), blur(wide, 1) * 150
        angle = blur(np.arctan2(sin, cos) / 2, 2)

        inside = cv2.resize(mask[cut].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        if not inside.any():
            return None
        row, col = np.unravel_index(np.where(inside, quality, -np.inf).argmax(), quality.shape)
        scale = side / self.SIZE
        u, v = x0 + (col + 0.5) * scale, y0 + (row + 0.5) * scale
        near = depth[max(0, int(v) - 5):int(v) + 6, max(0, int(u) - 5):int(u) + 6]
        if not (near > 0).any():
            return None
        distance = float(np.median(near[near > 0]))
        a, length = -float(angle[row, col]), max(0.0, float(wide[row, col])) * scale
        dx, dy = np.cos(a) * length / 2, np.sin(a) * length / 2
        return dict(point=(u, v), ends=((u - dx, v - dy), (u + dx, v + dy)),
                    angle=float(np.degrees(a)), width=length * distance / k[0],
                    score=float(quality[row, col]))


def draw(view, mask, results, finder):
    view[mask] = (view[mask] * 0.7 + np.array((0, 200, 0)) * 0.3).astype(np.uint8)
    ys, xs = np.nonzero(mask)
    name = "?" if finder.name == "?" else f"{finder.name} {finder.score * 100:.0f}%"
    put_text(view, name, int(xs.min()), min(int(ys.max()) + 32, view.shape[0] - 45), (80, 80, 80))
    for row, (mode, grasp) in enumerate(results.items()):
        title = NAMES[mode]
        if grasp is None:
            text = f"{title}: no result"
        else:
            text = f"{title}: {grasp['angle']:.0f}deg W{grasp['width']:.0f}"
            text += f" score {grasp['score']:.2f}" if "score" in grasp else ""
            text += "  too wide" if grasp["width"] > MAX_WIDTH else ""
            text += "  low score" if grasp.get("score", 1) < MIN_SCORE else ""
            u, v = (int(round(n)) for n in grasp["point"])
            if not (0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and mask[v, u]):
                text += "  OUTSIDE"             # 고른 점이 물체 밖
            a, b = (tuple(int(round(n)) for n in end) for end in grasp["ends"])
            cv2.line(view, a, b, (255, 255, 255), 6)
            cv2.line(view, a, b, COLORS[mode], 3)
            cv2.circle(view, (u, v), 8, (255, 255, 255), -1)
            cv2.circle(view, (u, v), 6, COLORS[mode], -1)
        put_text(view, text, 10, 30 + 34 * row, COLORS[mode])


def save(view, raw, results, finder):
    """화면, 원본(컬러+깊이+모양), 표를 results/grasp에 저장"""
    folder = BASE / "results" / "grasp"
    folder.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.stem[6:]) for p in folder.glob("grasp_*.jpg") if p.stem[6:].isdigit()]
    name = f"grasp_{max(numbers, default=0) + 1:03d}"
    cv2.imwrite(str(folder / f"{name}.jpg"), view)
    if raw is not None:
        frame, depth, mask, k = raw
        np.savez_compressed(folder / f"{name}.npz", color=frame, depth=depth, mask=mask, k=k)
        table = folder / "grasp.csv"
        is_new = not table.exists()
        with open(table, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(["시각", "사진", "물체", "방식", "화면X", "화면Y", "각도", "폭mm"])
            for mode, grasp in results.items():
                values = [""] * 4 if grasp is None else [
                    round(grasp["point"][0]), round(grasp["point"][1]),
                    round(grasp["angle"]), round(grasp["width"], 1)]
                writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), f"{name}.jpg",
                                 finder.name, NAMES[mode], *values])
    print(f"저장: {folder / name}.jpg")


def main():
    print("모델을 불러오는 중입니다...")
    finder, measurer = Finder(), Measurer()
    methods = {1: Current(), 2: Pca(), 3: GrConvNet()}
    rclpy.init()
    node = CameraNode()
    threading.Thread(target=spin, args=(node,), daemon=True).start()
    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks[:] = [(x, y)]

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print("왼쪽 클릭: 물체 고르기 / 1: 현재(빨강)  2: PCA(파랑)  3: GR Cornell(보라)  4: 모두")
    print("r: 고르기 취소 / s: 저장 / q 또는 Esc: 끝내기")

    view = np.zeros((360, 640, 3), np.uint8)
    put_text(view, "waiting for camera...", 20, 60, (80, 80, 80))
    mode, shown, last_number, raw, results = START_MODE, None, 0, None, {}
    try:
        while True:
            number, data = node.latest()
            clicked = bool(clicks) and shown is not None
            if node.k is not None and (clicked or (data is not None and number != last_number)):
                start = time.time()
                if clicked:
                    x, y = clicks.pop()
                    data = shown                # 클릭할 때 보고 있던 화면을 사용
                else:
                    last_number, shown = number, data
                frame, depth, _ = data
                view, mask, raw, results = frame.copy(), None, None, {}
                if clicked and 0 <= y < frame.shape[0] and 0 <= x < frame.shape[1]:
                    mask = finder.select(frame, x, y)
                    print(f"고른 물체: {finder.name}" if mask is not None
                          else f"({x}, {y}): 물체를 찾지 못했습니다.")
                elif finder.name is not None:
                    mask = finder.track(frame)

                if mask is not None:
                    info = measurer.measure(depth, mask, node.k)
                    for m in ([mode] if mode in methods else methods):
                        results[m] = methods[m](frame, depth, mask, node.k, measurer, info)
                    raw = (frame, depth, mask, node.k)
                    draw(view, mask, results, finder)
                elif finder.name is not None:
                    put_text(view, f"{finder.name}: not visible", 10, 40, (0, 0, 200))
                put_text(view, f"{1 / max(time.time() - start, 1e-3):.0f} fps  [1][2][3][4=all] r s q",
                         10, view.shape[0] - 10, (80, 80, 80))

            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(5) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                mode = key - ord("0")
            if key == ord("r"):
                finder.clear()
                print("고른 것을 취소했습니다.")
            if key == ord("s"):
                save(view, raw, results, finder)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
