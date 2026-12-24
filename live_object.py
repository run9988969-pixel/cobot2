import csv
import json
from datetime import datetime
from pathlib import Path
import threading
import time
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from ultralytics import YOLOE, YOLOWorld
from ultralytics.models.sam import SAM2DynamicInteractivePredictor

# ===== 여기만 바꾸면 돼요 =====
COLOR_TOPIC = "/camera/color/image_raw"
DEPTH_TOPIC = "/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/color/camera_info"
RESULT_TOPIC = "/selected_object"      # 결과를 내보낼 토픽
TARGETS = ["pineapple", "kiwi", "watermelon", "hammer", "screwdriver", "wrench", "apple", "banana", "orange", "cup",
           "bottle", "cell phone", "computer mouse", "keyboard", "monitor",
           "book", "scissors", "box"]     # 먼저 찾을 이름 (영어)
WORLD_CONF = 0.15       # YOLO-World 확신 기준 (15%)
ALL_CONF = 0.25         # YOLOE 확신 기준 (25%)
SAM_SIZE = 1024         # 느리면 640 (빨라지지만 작은 물체에 약함)
ROTATE = True           # True: 잡기 좋은 방향 찾기 / False: 그리퍼를 돌리지 않음
# ============================

BASE = Path(__file__).resolve().parent
WINDOW = "robot camera + depth"
COLOR = (0, 200, 0)


class CameraNode(Node):
    """같은 순간의 컬러와 깊이 사진을 보관하고, 결과를 토픽으로 보내기"""

    def __init__(self):
        super().__init__("live_object")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.data = None            # (컬러, 깊이, 찍은 시각)
        self.k = None               # 카메라 내부 값 (fx, fy, cx, cy)
        self.number = 0
        self.create_subscription(CameraInfo, INFO_TOPIC, self.on_info, qos_profile_sensor_data)
        color = Subscriber(self, Image, COLOR_TOPIC, qos_profile=qos_profile_sensor_data)
        depth = Subscriber(self, Image, DEPTH_TOPIC, qos_profile=qos_profile_sensor_data)
        self.sync = ApproximateTimeSynchronizer([color, depth], 10, 0.02)
        self.sync.registerCallback(self.on_images)
        self.publisher = self.create_publisher(String, RESULT_TOPIC, 10)

    def on_info(self, msg):
        self.k = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_images(self, color_msg, depth_msg):
        color = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8")
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        stamp = color_msg.header.stamp.sec + color_msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.data = (color, depth, stamp)
            self.number += 1

    def latest(self):
        with self.lock:
            return self.number, self.data

    def publish(self, info):
        self.publisher.publish(String(data=json.dumps(info, ensure_ascii=False)))


def spin(node):
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass


def read_boxes(result):
    return [(result.names[int(b.cls[0])], float(b.conf[0]), b.xyxy[0].tolist())
            for b in result.boxes]


class Finder:
    """이름은 YOLO-World(+YOLOE), 모양과 따라가기는 SAM 2"""

    def __init__(self):
        self.world = YOLOWorld(str(BASE / "yolov8s-worldv2.pt"))
        self.world.set_classes(TARGETS)
        self.every = YOLOE(str(BASE / "yoloe-11l-seg-pf.pt"))
        self.sam = SAM2DynamicInteractivePredictor(
            overrides=dict(model=str(BASE / "sam2.1_b.pt"), task="segment", mode="predict",
                           imgsz=SAM_SIZE, conf=0.01, quantize=16, save=False, verbose=False),
            max_obj_num=1)
        self.clear()

    def clear(self):
        self.name, self.score = None, 0.0
        self.sam.memory_bank = []
        self.sam.obj_idx_set = set()

    def _mask(self, frame, **prompt):
        result = self.sam(source=frame, **prompt)[0]
        if result.masks is None or len(result.masks.data) == 0:
            return None
        mask = result.masks.data[0].cpu().numpy().astype(np.uint8)
        height, width = frame.shape[:2]
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0
        return mask if mask.any() else None

    def select(self, frame, x, y):
        """클릭한 물체의 이름을 찾고 SAM 2가 기억하게 하기"""
        def area(item):
            return (item[2][2] - item[2][0]) * (item[2][3] - item[2][1])

        mine = read_boxes(self.world.predict(frame, conf=WORLD_CONF, agnostic_nms=True,
                                             verbose=False)[0])
        others = read_boxes(self.every.predict(frame, conf=ALL_CONF, agnostic_nms=True,
                                               verbose=False)[0])
        # TARGETS에 적은 이름을 먼저, 그 안에서는 작은 것부터
        objects = sorted(mine, key=area) + sorted(others, key=area)
        inside = [o for o in objects if o[2][0] <= x <= o[2][2] and o[2][1] <= y <= o[2][3]]

        for name, score, box in inside[:4]:
            self.clear()
            mask = self._mask(frame, bboxes=[box], obj_ids=[0], update_memory=True)
            if mask is not None and mask[y, x]:     # 클릭한 점이 정말 그 물체 위인지 확인
                self.name, self.score = name, score
                return mask
        self.clear()                                # 맞는 이름이 없으면 모양만 기억
        mask = self._mask(frame, points=[[x, y]], labels=[1], obj_ids=[0], update_memory=True)
        if mask is None:
            self.clear()
        else:
            self.name = "?"
        return mask

    def track(self, frame):
        """기억한 물체를 새 화면에서 다시 찾기"""
        return self._mask(frame)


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


def put_text(view, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    x, y = max(0, min(x, view.shape[1] - tw - 6)), max(y, th + 10)
    cv2.rectangle(view, (x, y - th - 10), (x + tw + 6, y), color, -1)
    cv2.putText(view, text, (x + 3, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def draw(view, mask, finder, info, k):
    ys, xs = np.nonzero(mask)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    view[mask] = (view[mask] * 0.6 + np.array(COLOR) * 0.4).astype(np.uint8)
    cv2.rectangle(view, (x1, y1), (x2, y2), COLOR, 2)
    text = "?" if finder.name == "?" else f"{finder.name} {finder.score * 100:.0f}%"
    put_text(view, text, x1, y1, COLOR)
    if "camera_mm" not in info:
        put_text(view, "no depth", x1, y2 + 30, (0, 0, 200))
        return
    put_text(view, f"{info['distance_mm']:.0f}mm away  H{info['height_mm']:.0f} "
                   f"W{info['width_mm']:.0f}", x1, y2 + 30, COLOR)
    x, y, z = info["camera_mm"]                 # 잡을 곳과 손가락이 오는 방향 그리기
    u, v = int(x * k[0] / z + k[2]), int(y * k[1] / z + k[3])
    half = info["width_mm"] / 2 * k[0] / z
    angle = np.radians(info["angle_deg"])
    du, dv = int(half * np.cos(angle)), int(half * np.sin(angle))
    cv2.line(view, (u - du, v - dv), (u + du, v + dv), (0, 0, 255), 3)
    cv2.circle(view, (u, v), 6, (0, 0, 255), -1)


def make_info(finder, mask, measurer, depth, stamp, k):
    """토픽으로 보낼 내용 만들기"""
    info = dict(name=finder.name, confidence=round(finder.score, 3), stamp=stamp,
                visible=mask is not None)
    if mask is not None:
        ys, xs = np.nonzero(mask)
        info["box"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        info.update(measurer.measure(depth, mask, k) or {})
    return info


def save(view, info):
    """화면은 사진으로, 측정값은 objects.csv에 한 줄씩 저장"""
    folder = BASE / "results"
    folder.mkdir(exist_ok=True)
    numbers = [int(p.stem.split("_")[-1]) for p in folder.glob("result_object_*.jpg")
               if p.stem.split("_")[-1].isdigit()]
    path = folder / f"result_object_{max(numbers, default=0) + 1:03d}.jpg"
    cv2.imwrite(str(path), view)
    print(f"사진 저장: {path}")
    if not info or "camera_mm" not in info:
        print("측정값이 없어 표에는 적지 않았습니다.")
        return
    table = folder / "objects.csv"
    is_new = not table.exists()
    with open(table, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["시각", "사진", "이름", "확신", "거리mm", "높이mm", "폭mm", "각도",
                             "카메라X", "카메라Y", "카메라Z"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), path.name, info["name"],
                         info["confidence"], info["distance_mm"], info["height_mm"],
                         info["width_mm"], info["angle_deg"], *info["camera_mm"]])
    print(f"표에 추가: {table}")


def main():
    print("모델을 불러오는 중입니다...")
    finder, measurer = Finder(), Measurer()
    rclpy.init()
    node = CameraNode()
    threading.Thread(target=spin, args=(node,), daemon=True).start()

    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks[:] = [(x, y)]

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print("왼쪽 클릭: 물체 고르기 / r: 고르기 취소 / s: 저장 / q 또는 Esc: 끝내기")

    view = np.zeros((360, 640, 3), np.uint8)
    put_text(view, "waiting for camera...", 20, 60, (80, 80, 80))
    shown, last_number, fps, info = None, 0, 0.0, None
    try:
        while True:
            number, data = node.latest()
            clicked = bool(clicks) and shown is not None
            if node.k is not None and (clicked or (data is not None and number != last_number)):
                start = time.time()
                if clicked:
                    x, y = clicks.pop()
                    data = shown                    # 클릭할 때 보고 있던 화면을 사용
                else:
                    last_number, shown = number, data
                frame, depth, stamp = data
                view, mask = frame.copy(), None
                if clicked and 0 <= y < frame.shape[0] and 0 <= x < frame.shape[1]:
                    mask = finder.select(frame, x, y)
                elif finder.name is not None:
                    mask = finder.track(frame)

                if finder.name is None:
                    info = None
                    if clicked:
                        print(f"({x}, {y}): 물체를 찾지 못했습니다.")
                else:
                    info = make_info(finder, mask, measurer, depth, stamp, node.k)
                    node.publish(info)
                    if mask is None:
                        put_text(view, f"{finder.name}: not visible", 10, 40, (0, 0, 200))
                    else:
                        draw(view, mask, finder, info, node.k)
                    if clicked:
                        print(f"고른 물체: {json.dumps(info, ensure_ascii=False)}")
                    else:
                        fps = 0.9 * fps + 0.1 / max(time.time() - start, 1e-3)
                        put_text(view, f"{fps:.0f} fps", 10, view.shape[0] - 10, (80, 80, 80))

            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(5) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                finder.clear()
                info = None
                print("고른 것을 취소했습니다.")
            if key == ord("s"):
                save(view, info)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
