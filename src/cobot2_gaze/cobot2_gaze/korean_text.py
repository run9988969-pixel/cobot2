"""Korean text on OpenCV pictures. cv2.putText only knows ASCII; each piece of text is drawn once with PIL and kept,
so it costs almost nothing in a live window."""
from functools import lru_cache
from pathlib import Path

import numpy as np

FONTS = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf")


@lru_cache(maxsize=400)
def _mask(text, size, edge):
    """(letters, letters + outline) as 0..1 arrays, or None without PIL or a Korean font."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(next(f for f in FONTS if Path(f).exists()), size)
    except (ImportError, StopIteration):
        return None
    w, h = int(font.getlength(text)) + 2 * edge + 2, int(size * 1.45) + 2 * edge
    out = []
    for e in (0, edge):
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).text((edge, 0), text, font=font, fill=255, stroke_width=e)
        out.append(np.asarray(im, np.float32)[:, :, None] / 255)
    return out


def put(img, x, y, text, size=20, color=(30, 30, 30), edge=None):
    """Draw text with its top left corner at (x, y), BGR. edge = outline colour, readable on a photo. Returns the width."""
    m = _mask(text, size, 2 if edge is not None else 0)
    if m is None:
        return 0
    h, w = m[0].shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x0 < x1 and y0 < y1:
        part = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
        roi = img[y0:y1, x0:x1].astype(np.float32)
        if edge is not None:
            roi += (np.array(edge, np.float32) - roi) * m[1][part]
        roi += (np.array(color, np.float32) - roi) * m[0][part]
        img[y0:y1, x0:x1] = roi.astype(np.uint8)
    return w


def legend(img, x, y, items, size=17):
    """[(BGR, text)]: coloured squares with their meaning in one row."""
    for col, text in items:
        img[y + 4:y + 4 + size, x:x + size] = col
        x += size + 7
        x += put(img, x, y, text, size, (60, 60, 60)) + 18
