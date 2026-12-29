"""gaze 표시를 찾고, 전체 객체 목록에서 gaze에 가장 가까운 객체 고르기"""
import cv2
import numpy as np

GAZE_COLOR = (1, 220, 253)          # 표시 색 (BGR)
REAL_COLOR = (81, 220, 79)
MARK_SCORE = 0.3                    # 십자 표시로 볼 기준


def find_mark(image, color):
    """색이 같은 십자 표시의 가운데와, 표시(글자 포함)가 덮은 곳. 없으면 None"""
    same = (np.abs(image.astype(int) - color).max(axis=2) < 60).astype(np.uint8)
    # 표시에는 검은 테두리가 있으므로, 검은색 옆에 있는 것만 십자로 보기 (바나나 등 제외)
    dark = cv2.dilate((image.max(axis=2) < 70).astype(np.uint8), np.ones((9, 9), np.uint8))
    arm = np.zeros((49, 49), np.float32)
    arm[23:26] = arm[:, 23:26] = 1
    around = cv2.dilate(arm, np.ones((13, 13))) - cv2.dilate(arm, np.ones((7, 7)))
    around[14:35, 14:35] = 0        # 가운데 둥근 점은 빼고, 십자 옆은 다른 색이어야 함
    score = cv2.filter2D((same & dark).astype(np.float32), -1, arm / arm.sum() - around / around.sum(),
                         borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(score.argmax(), score.shape)
    if score[y, x] < MARK_SCORE:
        return None
    cover = np.zeros_like(same)
    area = slice(max(0, y - 40), y + 35), slice(max(0, x - 35), x + 90)
    cover[area] = cv2.dilate(same[area], np.ones((9, 9), np.uint8))     # 검은 테두리까지
    return (int(x), int(y)), cover


def erase_marks(image):
    """(gaze, real 표시를 지운 사진, gaze 위치). gaze 표시가 없으면 위치는 None"""
    gaze, real = find_mark(image, GAZE_COLOR), find_mark(image, REAL_COLOR)
    covers = [mark[1] for mark in (gaze, real) if mark]
    clean = cv2.inpaint(image, np.maximum.reduce(covers), 5, cv2.INPAINT_TELEA) if covers else image
    return clean, gaze and gaze[0]


def hidden_sticker(image):
    """real 표시에 거의 다 가려진 스티커의 (모양, 색상). 십자 옆으로 삐져나온 색으로 찾는다. 없으면 None"""
    mark = find_mark(image, REAL_COLOR)
    if mark is None:
        return None
    (x, y), _ = mark
    rows, cols = np.ogrid[:image.shape[0], :image.shape[1]]
    across, down = abs(cols - x), abs(rows - y)
    around = (across <= 26) & (down <= 16)
    cross = (across <= 5) | (down <= 5) | (across ** 2 + down ** 2 <= 100)
    word = (cols > x + 9) & (rows < y - 7)
    seen = around & ~cross & ~word
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    vivid = hsv[..., 1].astype(int)
    if np.percentile(vivid[seen], 75) > 30:                 # 고른 흰 판 위에서만
        return None
    left_over = seen & (vivid > np.median(vivid[seen]) + 15)
    if left_over.sum() < 8:
        return None
    ys, xs = np.nonzero(left_over)
    points = np.append(np.stack([xs, ys], axis=1), [[x, y]], axis=0).astype(np.int32)
    shape = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(shape, cv2.convexHull(points), 1)
    return shape, float(np.median(hsv[..., 0][left_over]))


def nearest(objects, gaze):
    """gaze에서 가장 가까운 객체의 순서 (0부터). 객체나 gaze가 없으면 None

    객체의 테두리까지 거리를 잰다. gaze가 여러 객체 안에 있으면 작은 것을 고른다.
    """
    if not objects or gaze is None:
        return None

    def distance(item):
        lines = [np.array(line, np.int32) for line in item["outlines"]]
        away = min(-cv2.pointPolygonTest(line, (float(gaze[0]), float(gaze[1])), True) for line in lines)
        return max(0.0, away), sum(cv2.contourArea(line) for line in lines)

    return min(range(len(objects)), key=lambda index: distance(objects[index]))
