"""Shared extraction helper for Ultralytics segmentation Results objects."""

from typing import List, Tuple

import cv2
import numpy as np

from universal_seg_tools.backends.base import (
    SegInstance,
    bbox_from_mask,
    filter_and_assign_ids,
)


def extract_ultralytics_instances(
    result,
    image_shape: Tuple[int, int],
    min_area_px: int = 100,
    max_instances: int = 100,
    class_agnostic: bool = False,
) -> List[SegInstance]:
    """Convert a single Ultralytics Results object into filtered, ID-assigned SegInstance items."""
    h, w = int(image_shape[0]), int(image_shape[1])
    masks_obj = getattr(result, 'masks', None)
    if masks_obj is None or masks_obj.data is None or len(masks_obj.data) == 0:
        return []

    raw_masks = masks_obj.data.detach().cpu().numpy()
    boxes_obj = getattr(result, 'boxes', None)
    xyxy = boxes_obj.xyxy.detach().cpu().numpy() if boxes_obj is not None and boxes_obj.xyxy is not None else None
    confs = boxes_obj.conf.detach().cpu().numpy() if boxes_obj is not None and boxes_obj.conf is not None else None
    clss = boxes_obj.cls.detach().cpu().numpy() if boxes_obj is not None and boxes_obj.cls is not None else None
    names = getattr(result, 'names', None) or {}

    instances: List[SegInstance] = []
    for idx in range(raw_masks.shape[0]):
        mask_arr = raw_masks[idx]
        if mask_arr.shape != (h, w):
            mask_arr = cv2.resize(mask_arr.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bool = mask_arr > 0.5

        if xyxy is not None and idx < len(xyxy):
            box = tuple(float(v) for v in xyxy[idx][:4])
        else:
            box = bbox_from_mask(mask_bool)

        score = float(confs[idx]) if confs is not None and idx < len(confs) else 1.0

        if class_agnostic or clss is None or idx >= len(clss):
            class_id = -1
            label = 'object'
        else:
            class_id = int(clss[idx])
            if isinstance(names, dict):
                label = str(names.get(class_id, f'class_{class_id}'))
            elif 0 <= class_id < len(names):
                label = str(names[class_id])
            else:
                label = f'class_{class_id}'

        instances.append(
            SegInstance(
                instance_id=0,
                mask=mask_bool,
                bbox_xyxy=box,
                score=score,
                class_id=class_id,
                label=label,
            )
        )

    return filter_and_assign_ids(
        instances,
        image_shape=(h, w),
        min_area_px=min_area_px,
        max_instances=max_instances,
    )
