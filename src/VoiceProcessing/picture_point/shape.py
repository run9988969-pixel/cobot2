"""물체로 볼 크기와 모양 다듬기 (SAM 2와 YOLOE가 함께 사용)"""
import cv2
import numpy as np

MIN_AREA, MAX_AREA = 0.0001, 0.05       # 사진의 이 비율보다 작거나 크면 뺌 (큰 것은 벽이나 책상)
HAND = (700, 640, 1010, 720)            # 로봇 손이 늘 보이는 자리 (1280x720 기준). 가운데가 여기 있으면 뺌


def is_hand(shape):
    """로봇 카메라 사진(16:9)에서 로봇 손인지"""
    height, width = shape.shape
    x, y, w, h = cv2.boundingRect(shape)
    x, y = (x + w / 2) / width * 1280, (y + h / 2) / height * 720
    return abs(width / height - 16 / 9) < 0.02 and HAND[0] < x < HAND[2] and HAND[1] < y < HAND[3]


def main_part(shape):
    """떨어져 나온 작은 조각 지우기"""
    count, label, stats, _ = cv2.connectedComponentsWithStats(shape)
    if count > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        shape = np.isin(label, 1 + np.nonzero(areas > 0.2 * areas.max())[0]).astype(np.uint8)
    return shape
