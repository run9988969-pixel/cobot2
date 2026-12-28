"""연산용: 클릭한 물체의 이름과 모양을 찾고 따라가기 (ROS 없이 사용 가능)"""
import cv2
import numpy as np
from ultralytics import YOLOE, YOLOWorld
from ultralytics.models.sam import SAM2DynamicInteractivePredictor
from config import ALL_CONF, BASE, SAM_SIZE, TARGETS, WORLD_CONF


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
