"""이전 방식: YOLOE로 물체 모양 찾기. method.py 에서 "yolo" 를 고르면 쓴다."""
import cv2
import numpy as np
from ultralytics import YOLOE

from picture_point.paths import MODEL_DIR
from picture_point.shape import HAND, MAX_AREA, MIN_AREA, main_part

LOOKS = ((1280, 0.10), (640, 0.15))     # (보는 크기, 확신 기준). 크게 보면 작은 물체를, 작게 보면 큰 물체를 잘 찾음


class YoloShapes:
    def __init__(self):
        self.model = YOLOE(str(MODEL_DIR / "yoloe-11l-seg-pf.pt"))

    def __call__(self, clean):
        """(확신, 모양, YOLOE가 붙인 이름) 목록. 겹치는 것은 확신이 높은 하나만 남김"""
        found = []
        for size, conf in LOOKS:
            result = self.model.predict(clean, conf=conf, imgsz=size, agnostic_nms=True, retina_masks=True,
                                        device="cpu", verbose=False)[0]
            if result.masks is None:
                continue
            for box, mask in zip(result.boxes, result.masks.data):
                shape = main_part((mask.cpu().numpy() > 0).astype(np.uint8))
                x, y = box.xywhn[0].tolist()[:2]
                hand = HAND[0] < x * 1280 < HAND[2] and HAND[1] < y * 720 < HAND[3]
                if not hand and MIN_AREA < shape.mean() < MAX_AREA:
                    found.append((float(box.conf[0]), shape, result.names[int(box.cls[0])]))
        # 원판의 나사 구멍처럼 작은 물체 안의 더 작은 조각은 빼고 물체 전체를 남김
        found = [item for item in found if not any(
            other[1].sum() > 3 * item[1].sum() and max(cv2.boundingRect(other[1])[2:]) < 100
            and (item[1] & other[1]).sum() > 0.8 * item[1].sum() for other in found)]
        kept = []
        for item in sorted(found, key=lambda item: -item[0]):
            if all((item[1] & other[1]).sum() < 0.5 * min(item[1].sum(), other[1].sum()) for other in kept):
                kept.append(item)
        return kept
