"""FastSAM backend (class-agnostic 'segment everything' or optional text prompt)."""

from typing import List, Optional, Sequence

import numpy as np

from universal_seg_tools.backends.base import (
    BaseSegBackend,
    SegInstance,
    parse_class_list,
    resolve_model_path,
)
from universal_seg_tools.backends.ultralytics_utils import extract_ultralytics_instances


class FastSAMBackend(BaseSegBackend):
    """Lightweight CNN-based FastSAM segmentation backend via Ultralytics."""

    name = 'fastsam'
    DEFAULT_MODEL = 'FastSAM-s.pt'

    def __init__(
        self,
        model_path: str = '',
        cache_dir: Optional[str] = None,
        device: str = 'cpu',
        conf: float = 0.4,
        iou: float = 0.9,
        imgsz: int = 640,
        retina_masks: bool = True,
        min_area_px: int = 100,
        max_instances: int = 100,
        classes: Optional[Sequence[str] | str] = None,
    ):
        from ultralytics import FastSAM  # Lazy import so Layer 1 core stays importable without torch.

        self.model_path = resolve_model_path(model_path, self.DEFAULT_MODEL, cache_dir=cache_dir)
        self.device = str(device)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.retina_masks = bool(retina_masks)
        self.min_area_px = int(min_area_px)
        self.max_instances = int(max_instances)
        self.texts = parse_class_list(classes)
        self.model = FastSAM(self.model_path)

    def predict(self, image_bgr: np.ndarray) -> List[SegInstance]:
        if image_bgr is None or image_bgr.ndim != 3:
            raise ValueError(f'Expected BGR image (H, W, 3), got {None if image_bgr is None else image_bgr.shape}')

        kwargs = {
            'device': self.device,
            'retina_masks': self.retina_masks,
            'imgsz': self.imgsz,
            'conf': self.conf,
            'iou': self.iou,
            'verbose': False,
        }
        if self.texts:
            kwargs['texts'] = self.texts

        results = self.model.predict(source=image_bgr, **kwargs)
        if not results:
            return []

        return extract_ultralytics_instances(
            results[0],
            image_shape=image_bgr.shape[:2],
            min_area_px=self.min_area_px,
            max_instances=self.max_instances,
            class_agnostic=True,
        )
