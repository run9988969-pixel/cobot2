from pathlib import Path
import threading
import time
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from ultralytics import YOLOE, YOLOWorld
from ultralytics.models.sam import SAM2DynamicInteractivePredictor

# ===== 여기만 바꾸면 돼요 =====
TOPIC = "/camera/color/image_raw"
TARGETS = ["hammer", "screwdriver", "wrench", "apple", "banana", "orange", "cup",
           "bottle", "cell phone", "computer mouse", "keyboard", "monitor",
           "book", "scissors", "box"]     # 먼저 찾을 이름 (영어)
WORLD_CONF = 0.15       # YOLO-World 확신 기준 (15%)
ALL_CONF = 0.25         # YOLOE 확신 기준 (25%)
SAM_SIZE = 1024         # 느리면 640 (빨라지지만 작은 물체에 약함)
# ============================

BASE = Path(__file__).resolve().parent
WINDOW = "robot camera"
COLOR = (0, 200, 0)


class CameraNode(Node):
    """로봇 카메라의 가장 최근 사진 한 장을 보관"""

    def __init__(self):
        super().__init__("live_click")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.frame = None
        self.number = 0
        self.create_subscription(Image, TOPIC, self.on_image, qos_profile_sensor_data)

    def on_image(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        with self.lock:
            self.frame = frame
            self.number += 1

    def latest(self):
        with self.lock:
            return self.number, self.frame


def spin(node):
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass


def overlap(a, b):
    """두 상자가 겹치는 정도 (0 ~ 1)"""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    both = w * h
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    return both / total if total > 0 else 0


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
        objects = read_boxes(self.world.predict(frame, conf=WORLD_CONF, agnostic_nms=True,
                                                verbose=False)[0])
        for item in read_boxes(self.every.predict(frame, conf=ALL_CONF, agnostic_nms=True,
                                                  verbose=False)[0]):
            if all(overlap(item[2], o[2]) < 0.6 for o in objects):
                objects.append(item)
        inside = [o for o in objects if o[2][0] <= x <= o[2][2] and o[2][1] <= y <= o[2][3]]
        inside.sort(key=lambda o: (o[2][2] - o[2][0]) * (o[2][3] - o[2][1]))   # 작은 것부터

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


def put_text(view, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    x, y = max(0, min(x, view.shape[1] - tw - 6)), max(y, th + 10)
    cv2.rectangle(view, (x, y - th - 10), (x + tw + 6, y), color, -1)
    cv2.putText(view, text, (x + 3, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def draw(view, mask, finder):
    ys, xs = np.nonzero(mask)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    view[mask] = (view[mask] * 0.6 + np.array(COLOR) * 0.4).astype(np.uint8)
    cv2.rectangle(view, (x1, y1), (x2, y2), COLOR, 2)
    text = "?" if finder.name == "?" else f"{finder.name} {finder.score * 100:.0f}%"
    put_text(view, text, x1, y1, COLOR)
    return x1, y1, x2, y2


def save(view):
    folder = BASE / "results"
    folder.mkdir(exist_ok=True)
    numbers = [int(p.stem.split("_")[-1]) for p in folder.glob("result_live_*.jpg")
               if p.stem.split("_")[-1].isdigit()]
    path = folder / f"result_live_{max(numbers, default=0) + 1:03d}.jpg"
    cv2.imwrite(str(path), view)
    print(f"저장했습니다: {path}")


def main():
    print("모델을 불러오는 중입니다...")
    finder = Finder()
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
    shown, last_number, fps = None, 0, 0.0
    try:
        while True:
            number, frame = node.latest()
            if clicks and shown is not None:
                x, y = clicks.pop()
                frame, mask = shown, None           # 클릭할 때 보고 있던 화면을 사용
                if 0 <= y < frame.shape[0] and 0 <= x < frame.shape[1]:
                    mask = finder.select(frame, x, y)
                view = frame.copy()
                if mask is None:
                    print(f"({x}, {y}): 물체를 찾지 못했습니다.")
                else:
                    box = draw(view, mask, finder)
                    print(f"고른 물체: {finder.name} ({finder.score * 100:.0f}%)  상자 {box}")
            elif frame is not None and number != last_number:
                start = time.time()
                last_number, shown = number, frame
                view = frame.copy()
                if finder.name is not None:
                    mask = finder.track(frame)
                    if mask is None:
                        put_text(view, f"{finder.name}: not visible", 10, 40, (0, 0, 200))
                    else:
                        draw(view, mask, finder)
                    fps = 0.9 * fps + 0.1 / max(time.time() - start, 1e-3)
                    put_text(view, f"{fps:.0f} fps", 10, view.shape[0] - 10, (80, 80, 80))

            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(5) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                finder.clear()
                print("고른 것을 취소했습니다.")
            if key == ord("s"):
                save(view)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()