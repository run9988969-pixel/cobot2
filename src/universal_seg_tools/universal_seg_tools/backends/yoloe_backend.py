"""YOLOE backend (prompt-free open-world segmentation or text-prompted segmentation)."""

from typing import List, Optional, Sequence

import numpy as np

from universal_seg_tools.backends.base import (
    BaseSegBackend,
    SegInstance,
    parse_class_list,
    resolve_model_path,
)
from universal_seg_tools.backends.ultralytics_utils import extract_ultralytics_instances


class YOLOEBackend(BaseSegBackend):
    """YOLOE instance segmentation backend supporting prompt-free (-pf) and text-prompt modes."""

    name = 'yoloe'
    DEFAULT_PROMPT_FREE_MODEL = 'yoloe-11s-seg-pf.pt'
    DEFAULT_TEXT_PROMPT_MODEL = 'yoloe-11s-seg.pt'

    def __init__(
        self,
        model_path: str = '',
        cache_dir: Optional[str] = None,
        device: str = 'cpu',
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 640,
        retina_masks: bool = True,
        min_area_px: int = 100,
        max_instances: int = 100,
        classes: Optional[Sequence[str] | str] = None,
    ):
        from ultralytics import YOLOE  # Lazy import so Layer 1 core stays importable without torch.

        self.classes = parse_class_list(classes)
        default_model = self.DEFAULT_TEXT_PROMPT_MODEL if self.classes else self.DEFAULT_PROMPT_FREE_MODEL
        self.model_path = resolve_model_path(model_path, default_model, cache_dir=cache_dir)
        self.device = str(device)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.retina_masks = bool(retina_masks)
        self.min_area_px = int(min_area_px)
        self.max_instances = int(max_instances)

        self.model = YOLOE(self.model_path)
        if self.classes:
            self.model.set_classes(self.classes)

    def predict(self, image_bgr: np.ndarray) -> List[SegInstance]:
        if image_bgr is None or image_bgr.ndim != 3:
            raise ValueError(f'Expected BGR image (H, W, 3), got {None if image_bgr is None else image_bgr.shape}')

        results = self.model.predict(
            source=image_bgr,
            device=self.device,
            retina_masks=self.retina_masks,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            max_det=max(1, self.max_instances),
            verbose=False,
        )
        if not results:
            return []

        return extract_ultralytics_instances(
            results[0],
            image_shape=image_bgr.shape[:2],
            min_area_px=self.min_area_px,
            max_instances=self.max_instances,
            class_agnostic=False,
        )
