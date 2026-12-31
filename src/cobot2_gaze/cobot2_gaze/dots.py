"""스캔 사진에서 시험용 표시를 찾는다: 테이블 위 흰 종이의 색 점, 흰 벽의 색 스티커. 순수 Python, mm.

정확도 검사와 학습 자료 모으기에만 쓴다. 사진은 화소 하나가 1 mm가 되게 맞춘 뒤 본다.
"""

from __future__ import annotations

import cv2
import numpy as np

LEAST = 4                       # 이보다 적으면 정확도를 말할 수 없다


def _color(hue):
    return "빨간색" if hue < 9 or hue > 165 else "노란색" if hue < 35 else "초록색" if hue < 85 else "파란색" if hue < 130 else "보라색"


def _spots(picture, box, close, open_):
    """(1 mm 사진, HSV, 진한 색 조각들)"""
    img = cv2.resize(picture, (int(round(box[1] - box[0])), int(round(box[3] - box[2]))))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 50)).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8)), cv2.MORPH_OPEN, np.ones((open_, open_), np.uint8))
    return img, hsv, m, *cv2.connectedComponentsWithStats(m)


def _rows(found, height, gap):
    """높이가 비슷한 것끼리 한 줄로. found는 앞줄부터 정렬되어 있다."""
    rows = []
    for f in found:
        if not rows or abs(height(rows[-1][-1]) - height(f)) > gap:
            rows.append([])
        rows[-1].append(f)
    return rows


def find_dots(table_img, box):
    """테이블 위의 점(지름 약 8 mm)을 앞줄부터, 왼쪽부터. box: x0, x1, y0, y1. [dict(pos (x, y), color, row, words)]"""
    if table_img is None:
        return []
    img, hsv, _, n, label, stats, middle = _spots(table_img, box, 5, 3)
    found, r = [], 18
    for i in range(1, n):
        _, _, w, h, a = stats[i]
        u, v = np.round(middle[i]).astype(int)
        if not (20 < a < 350 and max(w, h) < 24 and min(w, h) > 0.55 * max(w, h)) or min(u, v) < r or u + r > img.shape[1] or v + r > img.shape[0]:
            continue
        ring = cv2.dilate((label[v - r:v + r, u - r:u + r] == i).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
        around = hsv[v - r:v + r, u - r:u + r][ring]            # 둘레가 모두 흰 종이여야 한다: 물건의 일부가 아니다
        if ((around[:, 1] > 60) | (around[:, 2] < 90)).mean() > 0.05:
            continue
        found.append(dict(pos=(float(box[0] + middle[i][0]), float(box[3] - middle[i][1])), color=_color(np.median(hsv[:, :, 0][label == i]))))
    rows = _rows(sorted(found, key=lambda d: d["pos"][1]), lambda d: d["pos"][1], 50)
    for j, row in enumerate(rows):
        row.sort(key=lambda d: d["pos"][0])
        name = "맨 앞줄 (나와 가장 가까운 줄)" if j == 0 else "맨 뒷줄" if j == len(rows) - 1 else f"앞에서 {j + 1}번째 줄"
        for i, d in enumerate(row):
            side = "" if len(row) == 1 else ",  왼쪽 끝" if i == 0 else ",  오른쪽 끝" if i == len(row) - 1 else f",  왼쪽에서 {i + 1}번째"
            d.update(row=j, words=f"{name}{side},  {d['color']} 점")
    return [d for row in rows for d in row]


def table_points(table_img, box, table_box):
    """(테이블 위의 점들, "") 또는 ([], 사람이 할 일)"""
    dots = [d for d in find_dots(table_img, box) if table_box[2] <= d["pos"][1] <= table_box[3]]
    p = np.array([d["pos"] for d in dots]).reshape(-1, 2)
    if len(dots) >= LEAST and np.ptp(p[:, 0]) >= 300 and np.ptp(p[:, 1]) >= 250:
        return dots, ""
    what = "테이블 사진에 볼 점이 없습니다" if not dots else f"점이 {len(dots)}개뿐입니다" if len(dots) < LEAST else "점들이 한쪽에 몰려 있습니다"
    return [], f"{what}. 흰 종이에 색 점 9개를 넓게 찍고 테이블을 다시 스캔하세요"


def find_stickers(wall_img, box, wall_x):
    """벽의 스티커를 윗줄부터, 왼쪽(+Y)부터. box: y0, y1, z0, z1. [dict(pos, color, words, patch)]"""
    if wall_img is None or wall_x is None:
        return []
    img, hsv, m, n, label, stats, middle = _spots(wall_img, box, 7, 5)
    found, r = [], 40
    for i in range(1, n):
        _, _, w, h, a = stats[i]
        u, v = np.round(middle[i]).astype(int)
        if not (150 < a < 1500 and max(w, h) < 45 and min(w, h) > 0.6 * max(w, h)) or min(u, v) < r or u + r > img.shape[1] or v + r > img.shape[0]:
            continue
        around = img[v - r:v + r, u - r:u + r][m[v - r:v + r, u - r:u + r] == 0]
        if (around.max(1) < 100).mean() > 0.1:                  # 흰 벽에 혼자 붙어 있어야 한다
            continue
        found.append(dict(pos=(float(wall_x), float(box[1] - middle[i][0]), float(box[3] - middle[i][1])),
                          color=_color(np.median(hsv[:, :, 0][label == i])), patch=img[v - 17:v + 17, u - 17:u + 17].copy()))
    rows = _rows(sorted(found, key=lambda s: -s["pos"][2]), lambda s: s["pos"][2], 90)
    for j, row in enumerate(rows):
        row.sort(key=lambda s: -s["pos"][1])
        name = "" if len(rows) == 1 else "맨 윗줄 " if j == 0 else "맨 아랫줄 " if j == len(rows) - 1 else f"위에서 {j + 1}번째 줄 "
        for i, s in enumerate(row):
            side = "" if len(row) == 1 else "왼쪽 끝" if i == 0 else "오른쪽 끝 (내 쪽)" if i == len(row) - 1 else "가운데" if len(row) == 3 else f"왼쪽에서 {i + 1}번째"
            s["words"] = f"벽 {name}{side}, {s['color']}"
    return [s for row in rows for s in row]
