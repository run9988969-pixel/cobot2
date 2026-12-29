"""객체 목록을 사진 위에 그리기: 전체 객체 한 장, gaze에서 가장 가까운 객체 한 장

두 장 모두 같은 목록으로 그리므로 가장 가까운 객체는 언제나 전체 객체 가운데 하나다.
화면(picture_panel.py)이 부르고, 직접 실행하면 result/ 에 _all.jpg, _near.jpg 로도 저장한다.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QPoint, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QFontMetricsF, QGuiApplication, QImage, QImageReader, QPainter, QPen, QPolygon

from picture_point.gaze_nearest import nearest
from picture_point.move_point import in_reading_order, middle
from picture_point.paths import PICTURE_DIR, all_pictures, result_path

COLORS = ["#3cb4ff", "#5adc5a", "#ffc83c", "#e678e6", "#ff8c50", "#50dcdc"]
NEAR_COLOR = "#ff3cff"
TALLEST = 720           # 이보다 높은 사진은 줄여서 그려야 이름표를 읽을 수 있음


def _font(size):
    font = QFont("Noto Sans CJK KR")
    font.setPixelSize(size)
    font.setBold(True)
    return font


def _outline(painter, item, color):
    for width, line_color in ((6, "#000000"), (3, color)):
        painter.setPen(QPen(QColor(line_color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(Qt.NoBrush)
        for line in item["outlines"]:
            painter.drawPolygon(QPolygon([QPoint(x, y) for x, y in line]))


def _label(painter, item, text, color, used, spot=None):
    """이름표. 다른 이름표나 사진 밖과 겹치지 않는 자리를 골라 쓴다."""
    points = np.concatenate([np.array(line) for line in item["outlines"]])
    (x1, y1), (x2, y2) = points.min(axis=0), points.max(axis=0)
    cx, cy = spot or middle(item)
    size = QFontMetricsF(painter.font())
    w, h = size.horizontalAdvance(text) + 12, size.height() + 2
    screen = QRectF(painter.viewport())
    away = [(cx + 14, cy + step * h) for step in (-0.5, -1.7, 0.7, -2.9, 1.9)]
    away += [(cx - w - 14, cy + step * h) for step in (-0.5, -1.7, 0.7, -2.9, 1.9)]
    spots = [(cx - w / 2, y1 - h - 5), (cx - w / 2, y2 + 5), (x2 + 6, cy - h / 2), (x1 - w - 6, cy - h / 2)]
    spots = away + spots if max(x2 - x1, y2 - y1) > 200 else spots + away       # 긴 물체는 가운데 옆에
    boxes = [QRectF(min(max(x, 0), screen.width() - w), min(max(y, 0), screen.height() - h), w, h) for x, y in spots]

    def hidden(box):
        return sum(cut.width() * cut.height() for cut in (box & other for other in used) if cut.isValid())

    box = min(boxes, key=hidden)            # 겹침이 같으면 앞에 있는 자리
    used.append(box)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(16, 19, 28, 215))
    painter.drawRoundedRect(box, 5, 5)
    painter.setPen(QColor(color))
    painter.drawText(box, Qt.AlignCenter, text)


def _start(picture):
    image = QImage(str(picture)).convertToFormat(QImage.Format_RGB32)
    if image.height() > TALLEST:
        image = image.scaledToHeight(TALLEST, Qt.SmoothTransformation)
    painter = QPainter(image)
    painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
    return image, painter


def _marks(result):
    """gaze 표시 자리는 이름표로 가리지 않는다."""
    gaze = result["gaze"]
    return [QRectF(gaze[0] - 26, gaze[1] - 35, 102, 62)] if gaze else []


def draw_all(picture, result):
    image, painter = _start(picture)
    painter.setFont(_font(20))
    used = _marks(result)
    for item in result["objects"]:          # 다른 객체를 이름표로 가리지 않게
        x, y = middle(item)
        used.append(QRectF(x - 16, y - 16, 32, 32))
    for number, item in enumerate(result["objects"]):
        _outline(painter, item, COLORS[number % len(COLORS)])
    for number, item in enumerate(result["objects"]):
        _label(painter, item, f"{number + 1} {item['name']}", COLORS[number % len(COLORS)], used)
    painter.end()
    return image


def load_result(picture):
    """계산해 둔 결과. 객체는 화면에 붙일 번호 순서로 들어 있다."""
    result = json.loads(result_path(picture).read_text())
    scale = TALLEST / max(QImageReader(str(picture)).size().height(), TALLEST)        # 줄여서 그릴 사진이면 위치도 함께 줄임
    if scale < 1:
        for item in result["objects"]:
            item["outlines"] = [[[round(v * scale) for v in point] for point in line] for line in item["outlines"]]
        result["gaze"] = result["gaze"] and [round(v * scale) for v in result["gaze"]]
    return dict(result, objects=in_reading_order(result["objects"]))


def first_point(result):
    """처음 가리킬 (객체 순서, 점): gaze에서 가장 가까운 객체. 없으면 None"""
    index = nearest(result["objects"], result["gaze"])
    return None if index is None else (index, middle(result["objects"][index], result["gaze"]))


def draw_near(picture, result, pointed=None):
    """pointed: 가리킬 (객체 순서, 점). 없으면 gaze에서 가장 가까운 객체"""
    image, painter = _start(picture)
    pointed = pointed or first_point(result)
    if pointed:
        index, spot = pointed
        item = result["objects"][index]
        _outline(painter, item, NEAR_COLOR)
        painter.setPen(QPen(Qt.white, 3))
        painter.setBrush(QColor(NEAR_COLOR))
        painter.drawEllipse(QPoint(*spot), 7, 7)
        painter.setFont(_font(26))
        _label(painter, item, f"{index + 1} {item['name']}", NEAR_COLOR, _marks(result), spot)
    painter.end()
    return image


def summary(result):
    """두 사진의 설명 글: (전체 객체, 가장 가까운 객체)"""
    objects = result["objects"]
    index = nearest(objects, result["gaze"])
    if not objects:
        near = "찾은 객체가 없습니다"
    elif index is None:
        near = "이 사진에는 gaze 표시가 없습니다"
    else:
        near = f"{index + 1} {objects[index]['name']}"
    return f"{len(objects)}개" if objects else "찾은 객체가 없습니다", near


def main():
    """새로 계산한 결과를 사진 파일로도 저장한다."""
    app = QGuiApplication(sys.argv[:1])     # 글자를 그리려면 필요
    for picture in all_pictures(PICTURE_DIR):
        source = result_path(picture)
        saved = source.with_name(f"{picture.stem}_all.jpg"), source.with_name(f"{picture.stem}_near.jpg")
        newest = max([Path(__file__).stat().st_mtime] + [source.stat().st_mtime if source.exists() else 0])
        if source.exists() and not all(p.exists() and p.stat().st_mtime >= newest for p in saved):
            result = load_result(picture)
            for path, image in zip(saved, (draw_all(picture, result), draw_near(picture, result))):
                image.save(str(path), quality=92)
    del app


if __name__ == "__main__":
    main()
