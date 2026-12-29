"""SAM 2로 사진을 조각낸 뒤 물체로 볼 만한 조각만 고르기. 이름은 names.py 가 붙인다."""
import cv2
import numpy as np

from picture_point.paths import MODEL_DIR
from picture_point.shape import MIN_AREA, is_hand, main_part

BATCH = 16              # 한 번에 계산할 점의 수. 작을수록 그래픽 메모리를 적게 씀
SURE, STABLE = 0.7, 0.85        # 조각을 남길 기준. 기본값(0.88, 0.95)은 작은 스티커를 많이 놓친다
BIG_AREA = 0.12         # 이보다 큰 것은 벽, 책상, 패널
CONTRAST = 10.0         # 바로 바깥과 색 차이가 이보다 작으면 나뭇결, 그림자 (작고 또렷한 동그라미는 남김)
SHARP = 6.5             # 테두리가 이보다 흐리면 흐리게 가려진 배경
SMALL_SHARP = 5.0       # 색이 뚜렷한 작은 것(스티커)은 조금 더 흐려도 됨
GRID = 32               # 사진을 가로, 세로 이만큼 나눈 자리마다 조각을 찾음
MOST_SEEDS = 96         # 그 사이에 낀 작은 물체의 자리를 이만큼까지 더 봄


class Sam2Shapes:
    def __init__(self):
        import torch
        from ultralytics.models.sam import SAM2Predictor
        self.torch = torch
        self.make = lambda device: SAM2Predictor(overrides=dict(
            model=str(MODEL_DIR / "sam2.1_b.pt"), task="segment", mode="predict", imgsz=1024, conf=0.25,
            device=device, save=False, verbose=False))
        self.model = self.make("cuda:0" if torch.cuda.is_available() else "cpu")

    def pieces(self, image):
        """사진의 모든 조각 [장, 높이, 너비]"""
        steps = (np.arange(GRID) + 0.5) / GRID
        points = np.vstack([np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2), seeds(image)])
        options = dict(points_batch_size=BATCH, conf_thres=SURE, stability_score_thresh=STABLE, point_grids=[points])
        try:
            found = self.model(source=image, **options)[0].masks
        except self.torch.cuda.OutOfMemoryError:        # gaze_select 가 그래픽 메모리를 쓰는 중이면 느려도 CPU로
            print("그래픽 메모리가 모자라 CPU로 계산합니다", flush=True)
            self.model = None
            self.torch.cuda.empty_cache()
            self.model = self.make("cpu")
            found = self.model(source=image, **options)[0].masks
        return np.zeros((0, *image.shape[:2]), bool) if found is None else found.data.cpu().numpy() > 0

    def __call__(self, image):
        """물체로 볼 만한 (확신, 모양, 이름) 목록. 큰 것부터"""
        return choose(image, self.pieces(image))


def seeds(image):
    """둘레와 색이 다른 작은 곳들의 위치 (0~1). 격자점 사이에 낀 스티커를 놓치지 않기 위해서"""
    height, width = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    small = cv2.resize(lab, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    around = cv2.resize(cv2.medianBlur(small, 41), (width, height))
    apart = np.linalg.norm(lab.astype(np.float32) - around, axis=2)
    count, label, stats, centers = cv2.connectedComponentsWithStats((apart > 14).astype(np.uint8))
    found = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if not 60 < area < 2500 or max(w, h) > 90:
            continue
        ys, xs = np.nonzero(label[y:y + h, x:x + w] == index)
        middle = np.argmin((xs + x - centers[index][0]) ** 2 + (ys + y - centers[index][1]) ** 2)
        found.append((float(apart[label == index].mean()), (xs[middle] + x) / width, (ys[middle] + y) / height))
    return np.array(sorted(found, reverse=True)[:MOST_SEEDS]).reshape(-1, 3)[:, 1:]


def edge(lab, shape):
    """(안쪽과 바로 바깥의 색 차이, 테두리의 또렷함)"""
    brush = np.ones((3, 3), np.uint8)
    inside = cv2.erode(shape, brush, iterations=2) > 0
    if inside.sum() < 20:
        inside = shape > 0
    outside = (cv2.dilate(shape, brush, iterations=8) > 0) & (cv2.dilate(shape, brush, iterations=2) == 0)
    if not outside.any():
        return 0.0, 0.0
    apart = float(np.linalg.norm(np.median(lab[inside], axis=0) - np.median(lab[outside], axis=0)))
    # 테두리 2픽셀 안팎에서 색이 얼마나 급히 바뀌는지
    line = (cv2.dilate(shape, brush) > 0) & (cv2.erode(shape, brush) == 0)
    steep = np.sqrt(sum(cv2.Sobel(lab[..., i], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., i], cv2.CV_32F, 0, 1) ** 2
                        for i in range(3)))
    sharp = float(np.median(steep[line])) / 4
    # 그림 파일은 색이 한 픽셀 만에 바뀌어 0이 나올 수 있다. 안팎의 색이 크게 다르면 또렷한 것
    return apart, 99.0 if sharp < 1 and apart > 30 else sharp


def stands_out(shape, apart):
    """이름을 몰라도 객체로 볼 만큼 또렷하고 뭉친 덩어리인지"""
    height, width = shape.shape
    x, y, w, h = cv2.boundingRect(shape)
    line = max(cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    solid = cv2.contourArea(line) / max(1, cv2.contourArea(cv2.convexHull(line)))
    inside = x > 3 and y > 3 and x + w < width - 3 and y + h < height - 3
    return apart > 45 and solid > 0.9 and min(w, h) > 40 and max(w, h) < 2 * min(w, h) and inside


def is_round(shape):
    line = max(cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    return cv2.contourArea(line) > 0.8 * np.pi * cv2.minEnclosingCircle(line)[1] ** 2


def choose(image, pieces):
    """(확신, 모양, 이름) 목록. SAM 2는 이름을 모르고, 확신은 이름을 몰라도 남길 것만 1"""
    lab, kept = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32), []
    for piece in sorted(pieces, key=lambda p: -int(p.sum())):
        shape = main_part(piece.astype(np.uint8))
        if not MIN_AREA < shape.mean() < BIG_AREA or is_hand(shape):
            continue
        apart, sharp = edge(lab, shape)
        small = max(cv2.boundingRect(shape)[2:]) < 75
        clear = sharp >= SHARP or (small and apart > 45 and sharp >= SMALL_SHARP)
        if clear and (apart >= CONTRAST or (small and sharp >= 2 * SHARP and is_round(shape))):
            kept.append((float(stands_out(shape, apart)), shape, ""))
    return kept
