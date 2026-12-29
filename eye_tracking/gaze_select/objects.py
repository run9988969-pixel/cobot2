"""SAM 2가 나눈 조각들에서 물건만 골라, 시선과 가까운 순서로 번호 붙이기 (이름은 쓰지 않음)"""
import cv2
import numpy as np

from calib import between

SMALLEST, BIGGEST = 12.0, 300.0     # 물건으로 볼 크기 (가장 긴 쪽, mm)
NEAREST, FARTHEST = 250.0, 1500.0   # 카메라에서 이 거리 밖은 그리퍼나 뒤쪽 배경 (mm)
PLAIN = 10.0                        # 바로 바깥과 색 차이가 이보다 작으면 나뭇결, 그림자로 보기
SAME = 0.7                          # 두 조각이 이만큼 겹치면 같은 물건으로 보기
EDGE_BIG = 100.0                    # 화면 끝에서 잘린 조각은 이보다 크면 책상, 벽 같은 배경 (mm)
MOST = 9                            # 화면에 보여 줄 물건의 최대 수 (숫자 키 1~9)
COLORS = [(80, 220, 80), (255, 160, 60), (90, 120, 255), (230, 90, 230), (60, 220, 230),
          (200, 200, 90), (120, 200, 255), (180, 130, 255), (160, 230, 160)]


def load_masks(path):
    with np.load(path) as saved:
        count, high, wide = saved["size"]
        return np.unpackbits(saved["bits"], axis=2, count=wide).astype(bool).reshape(count, high, wide)


def contrast(lab, mask):
    """조각 안쪽과 바로 바깥의 색 차이"""
    mask, brush = mask.astype(np.uint8), np.ones((3, 3), np.uint8)
    inside = cv2.erode(mask, brush, iterations=2) > 0
    outside = (cv2.dilate(mask, brush, iterations=9) > 0) & (cv2.dilate(mask, brush, iterations=2) == 0)
    if not inside.any() or not outside.any():
        return 0.0
    return float(np.linalg.norm(np.median(lab[inside], axis=0) - np.median(lab[outside], axis=0)))


def find_objects(masks, scene, eye, way, most=MOST):
    """물건 목록을 시선과 가까운 순서로. 물건마다 mask, pixel(가운데 화면 위치), spot(가운데의 로봇 기준 위치), off(시선과의 각도),
    cut(화면 끝에서 잘렸는지)"""
    found, lab = [], cv2.cvtColor(scene.image, cv2.COLOR_BGR2LAB).astype(np.float32)
    for mask in sorted(masks, key=lambda m: -int(m.sum())):
        rows, columns = np.nonzero(mask)
        if len(rows) < 150:
            continue
        far = scene.depth[rows, columns]
        good = (far > NEAREST) & (far < FARTHEST)
        if good.mean() < 0.4:                           # 그리퍼, 먼 배경, 깊이를 못 재는 것
            continue
        middle = float(np.median(far[good]))
        size = max(np.ptp(columns) / scene.k[0], np.ptp(rows) / scene.k[1]) * middle
        cut = rows.min() < 3 or columns.min() < 3 or rows.max() > mask.shape[0] - 4 or columns.max() > mask.shape[1] - 4
        if not SMALLEST <= size <= (EDGE_BIG if cut else BIGGEST):
            continue
        if any((mask & o["mask"]).sum() > SAME * len(rows) for o in found):     # 큰 조각 안의 작은 조각 (꼭지, 무늬)
            continue
        if contrast(lab, mask) < PLAIN:
            continue
        inside = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        center = np.array([columns.mean(), rows.mean()])
        if inside[int(center[1]), int(center[0])] < 2:  # 휘어진 물건은 가운데가 물건 밖일 수 있음
            center = np.array(np.unravel_index(inside.argmax(), inside.shape))[::-1].astype(float)
        spot = scene.to_robot(center[0], center[1], middle)
        found.append(dict(mask=mask, pixel=(int(center[0]), int(center[1])), spot=spot, size=float(size), cut=bool(cut),
                          off=between(spot - eye, way)))
    return sorted(found, key=lambda o: o["off"])[:most]


def neighbour(objects, now, key):
    """지금 물건에서 화살표 쪽으로 가장 가까운 물건의 번호. 그쪽에 없으면 그대로"""
    step = np.array({"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[key])
    best, least = now, np.inf
    for i, other in enumerate(objects):
        gap = np.subtract(other["pixel"], objects[now]["pixel"]).astype(float)
        ahead, side = gap @ step, abs(gap @ step[::-1])
        if i != now and ahead > 5 and ahead >= side * 0.5 and ahead + 2 * side < least:
            best, least = i, ahead + 2 * side
    return best


def draw(image, objects, now):
    """물건마다 색과 번호를 칠하고, 지금 고른 물건에 노란 테두리와 점 찍기"""
    shot = image.copy()
    for i, item in enumerate(objects):
        shot[item["mask"]] = (shot[item["mask"]] * 0.6 + np.array(COLORS[i % len(COLORS)]) * 0.4).astype(np.uint8)
    for i, item in enumerate(objects):
        x, y = item["pixel"]
        if i == now:
            edge = cv2.findContours(item["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            cv2.drawContours(shot, edge, -1, (0, 0, 0), 9, cv2.LINE_AA)
            cv2.drawContours(shot, edge, -1, (0, 220, 255), 5, cv2.LINE_AA)
            cv2.circle(shot, (x, y), 9, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(shot, (x, y), 7, (0, 220, 255), -1, cv2.LINE_AA)
        top = int(np.nonzero(item["mask"].any(axis=1))[0][0])
        place = (x - 9, top - 10 if top > 40 else int(np.nonzero(item["mask"].any(axis=1))[0][-1]) + 34)
        cv2.putText(shot, str(i + 1), place, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.putText(shot, str(i + 1), place, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return shot
