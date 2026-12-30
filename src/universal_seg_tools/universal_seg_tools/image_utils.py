"""Pure Python/NumPy/OpenCV helpers for segmentation outputs (zero ROS dependencies)."""

import os
from typing import Sequence, Tuple

import cv2
import numpy as np

from universal_seg_tools.backends.base import SegInstance


def load_image_bgr(path: str) -> np.ndarray:
    """Load an image from disk as a BGR uint8 NumPy array."""
    resolved = os.path.expanduser((path or '').strip())
    if not resolved or not os.path.isfile(resolved):
        raise FileNotFoundError(f'Image file not found: {path}')
    img = cv2.imread(resolved, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'Failed to decode image file: {resolved}')
    return img


def instance_color(instance_id: int) -> Tuple[int, int, int]:
    """Return a deterministic, visually distinct BGR color for a 1-indexed instance ID."""
    if instance_id <= 0:
        return (0, 0, 0)
    # Golden-angle hue spacing avoids adjacent IDs sharing similar hues.
    hue = int((instance_id * 137.508) % 180)
    hsv = np.uint8([[[hue, 210, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def build_label_map(instances: Sequence[SegInstance], image_shape: Tuple[int, int]) -> np.ndarray:
    """Build a uint16 label_map (H, W) where 0=background and pixel value=instance_id.

    Iterates in reverse order so earlier (higher-score) instances stay on top when masks overlap.
    """
    h, w = int(image_shape[0]), int(image_shape[1])
    label_map = np.zeros((h, w), dtype=np.uint16)
    for inst in reversed(instances):
        mask = np.asarray(inst.mask, dtype=bool)
        if mask.shape != (h, w):
            raise ValueError(f'Mask shape {mask.shape} does not match image {(h, w)}')
        label_map[mask] = np.uint16(inst.instance_id)
    return label_map


def resize_preview_width(image: np.ndarray, target_width: int) -> np.ndarray:
    """Resize a preview image to target_width keeping aspect ratio (no-op if <= 0 or already equal)."""
    h, w = image.shape[:2]
    target_width = int(target_width)
    if target_width <= 0 or w == target_width:
        return image
    target_h = max(1, int(round(h * target_width / w)))
    interp = cv2.INTER_AREA if target_width < w else cv2.INTER_LINEAR
    return cv2.resize(image, (target_width, target_h), interpolation=interp)


def render_overlay(
    image_bgr: np.ndarray,
    instances: Sequence[SegInstance],
    alpha: float = 0.45,
    draw_boxes: bool = True,
    draw_labels: bool = True,
) -> np.ndarray:
    """Render translucent masks, contours, boxes, and labels onto a copy of image_bgr."""
    canvas = image_bgr.copy()
    if not instances:
        return canvas

    blend = float(max(0.0, min(1.0, alpha)))
    mask_layer = canvas.copy()
    for inst in reversed(instances):
        color = instance_color(inst.instance_id)
        mask = np.asarray(inst.mask, dtype=bool)
        mask_layer[mask] = color

    cv2.addWeighted(mask_layer, blend, canvas, 1.0 - blend, 0.0, dst=canvas)

    for inst in instances:
        color = instance_color(inst.instance_id)
        mask_u8 = inst.mask.astype(np.uint8)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 2)

        x1, y1, x2, y2 = (int(round(v)) for v in inst.bbox_xyxy)
        if draw_boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        if draw_labels:
            caption = f'#{inst.instance_id} {inst.label} {inst.score:.2f}'
            (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx = max(0, min(x1, canvas.shape[1] - tw - 4))
            ty = max(th + baseline + 2, y1 - 4)
            cv2.rectangle(canvas, (tx, ty - th - baseline - 2), (tx + tw + 4, ty + 2), color, -1)
            cv2.putText(
                canvas,
                caption,
                (tx + 2, ty - baseline),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

    return canvas
