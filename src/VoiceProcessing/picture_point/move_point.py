"""가리키는 객체를 위, 아래, 왼쪽, 오른쪽으로 옮기기"""
import cv2
import numpy as np

DIRECTIONS = {"위": (0, -1), "아래": (0, 1), "왼쪽": (-1, 0), "오른쪽": (1, 0)}
LONG = 200              # 전선처럼 이보다 긴 물체는 가운데 대신 가까운 쪽을 가리킴
ROW_GAP = 70            # 위아래로 이보다 벌어지면 다른 줄로 봄 (픽셀)
MIN_STEP = 10           # 그 방향으로 이만큼은 떨어져 있어야 옮김 (픽셀)


def middle(item, near=None):
    """객체 안쪽 가운데 점. near를 주면 전선처럼 긴 물체에서는 near에 가까운 쪽의 점"""
    lines = [np.array(line, np.int32) for line in item["outlines"]]
    x, y, w, h = cv2.boundingRect(np.concatenate(lines))
    shape = np.zeros((h + 2, w + 2), np.uint8)
    cv2.fillPoly(shape, [line - (x - 1, y - 1) for line in lines], 1)
    depth = cv2.distanceTransform(shape, cv2.DIST_L2, 5)
    if near and max(w, h) > LONG:
        rows, cols = np.ogrid[:h + 2, :w + 2]
        away = np.hypot(cols + x - 1 - near[0], rows + y - 1 - near[1])
        depth[away > away[shape > 0].min() + 60] = 0
    _, _, _, spot = cv2.minMaxLoc(depth)
    return spot[0] + x - 1, spot[1] + y - 1


def in_reading_order(objects):
    """위에서 아래로, 같은 줄에서는 왼쪽부터. 이 순서가 화면의 번호가 된다."""
    placed = sorted(((*middle(item), index) for index, item in enumerate(objects)), key=lambda place: (place[1], place[0]))
    rows = []
    for place in placed:
        if not rows or place[1] - rows[-1][-1][1] > ROW_GAP:
            rows.append([])
        rows[-1].append(place)
    return [objects[index] for row in rows for _, _, index in sorted(row)]


def next_object(objects, current, point, direction):
    """point에서 그 방향으로 가장 가까운 객체의 (순서, 점). 없으면 None

    current: 지금 가리키는 객체의 순서 (없으면 None). 똑바로 그 방향에 있는 객체를 비스듬한 것보다 먼저 고른다.
    """
    right, down = DIRECTIONS[direction]
    found = []
    for index, item in enumerate(objects):
        if index == current:
            continue
        x, y = middle(item, point)
        dx, dy = x - point[0], y - point[1]
        ahead, aside = dx * right + dy * down, abs(dx * down) + abs(dy * right)
        if ahead >= MIN_STEP and aside <= 2 * ahead:
            found.append((ahead + 2 * aside, index, (x, y)))
    return min(found)[1:] if found else None
