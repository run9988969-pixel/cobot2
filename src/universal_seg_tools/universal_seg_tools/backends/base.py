"""ROS-agnostic base types and helpers for segmentation backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_MODEL_CACHE_DIR = os.path.join('~', '.cache', 'universal_seg_tools', 'models')
MAX_UINT16_ID = 65535


@dataclass
class SegInstance:
    """Single segmented instance returned by a backend.

    instance_id is 1-indexed so it maps directly to uint16 label_map pixels (0 = background).
    """

    instance_id: int
    mask: np.ndarray  # bool array of shape (H, W)
    bbox_xyxy: Tuple[float, float, float, float]
    score: float
    class_id: int = -1
    label: str = 'object'


class BaseSegBackend(ABC):
    """Abstract interface implemented by all segmentation backends."""

    name: str = 'base'

    @abstractmethod
    def predict(self, image_bgr: np.ndarray) -> List[SegInstance]:
        """Run instance segmentation on a BGR uint8 image (H, W, 3)."""


def resolve_model_path(model_path: str, default_name: str, cache_dir: Optional[str] = None) -> str:
    """Resolve a model path, caching bare filenames under cache_dir to keep repos clean."""
    raw = (model_path or '').strip() or default_name
    expanded = os.path.expanduser(raw)
    if os.path.isabs(expanded) or os.sep in raw:
        return expanded
    # If the user already placed the file in the current directory, reuse it.
    if os.path.isfile(expanded):
        return os.path.abspath(expanded)
    target_dir = os.path.expanduser((cache_dir or '').strip() or DEFAULT_MODEL_CACHE_DIR)
    os.makedirs(target_dir, exist_ok=True)
    return os.path.join(target_dir, expanded)


def parse_class_list(raw_classes: Optional[Sequence[str] | str]) -> List[str]:
    """Normalize a comma-separated string or sequence of class names into a clean list."""
    if raw_classes is None:
        return []
    if isinstance(raw_classes, str):
        items = raw_classes.split(',')
    else:
        items = [str(c) for c in raw_classes]
    return [item.strip() for item in items if item.strip()]


def bbox_from_mask(mask: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute tight (x1, y1, x2, y2) bounding box in pixel coordinates from a bool mask."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def filter_and_assign_ids(
    instances: Sequence[SegInstance],
    image_shape: Tuple[int, int],
    min_area_px: int = 100,
    max_instances: int = 100,
) -> List[SegInstance]:
    """Filter tiny/empty masks, sort by (score desc, area desc), cap count, and assign 1..N IDs."""
    h, w = int(image_shape[0]), int(image_shape[1])
    min_area = max(0, int(min_area_px))
    limit = min(MAX_UINT16_ID, max(0, int(max_instances)))

    candidates: List[Tuple[float, int, SegInstance]] = []
    for inst in instances:
        mask = np.asarray(inst.mask, dtype=bool)
        if mask.shape != (h, w):
            raise ValueError(f'Instance mask shape {mask.shape} does not match image {(h, w)}')
        area = int(mask.sum())
        if area == 0 or area < min_area:
            continue
        x1, y1, x2, y2 = inst.bbox_xyxy
        if x2 <= x1 or y2 <= y1:
            x1, y1, x2, y2 = bbox_from_mask(mask)
        candidates.append((
            float(inst.score),
            area,
            SegInstance(
                instance_id=0,
                mask=mask,
                bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                score=float(inst.score),
                class_id=int(inst.class_id),
                label=str(inst.label) if inst.label else 'object',
            ),
        ))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if limit > 0:
        candidates = candidates[:limit]
    else:
        candidates = []

    assigned: List[SegInstance] = []
    for idx, (_, _, inst) in enumerate(candidates, start=1):
        inst.instance_id = idx
        assigned.append(inst)
    return assigned
