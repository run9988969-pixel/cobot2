"""객체 이름 붙이기. 오려 낸 객체 사진을 아래 이름표의 설명과 비교해 가장 비슷한 것을 고른다 (CLIP)

새 물건은 NAMES 에 "이름": ["영어 설명"] 을 한 줄 추가하면 된다.
"""
import clip
import cv2
import numpy as np
import torch
from PIL import Image
from picture_point.method import FINDER
from picture_point.paths import MODEL_DIR
from picture_point.shape import MAX_AREA

UNKNOWN = "이름 모름"
SURE = 0.35             # 이보다 확신이 낮으면 이름을 붙이지 않음
NAMES = {
    "사과": ["a red apple"],
    "바나나": ["a yellow banana", "part of a yellow banana"],
    "키위": ["a brown kiwi fruit", "a fuzzy olive brown oval kiwi standing on a blue ring"],
    "오렌지": ["an orange fruit", "a tangerine"],
    "자": ["a transparent plastic ruler", "a metal ruler"],
    "금속 원판": ["a round metal disc with a hole in the center", "a metal washer on a wooden board",
              "half of a gray metal disc at the edge of the picture",
              "a gray round metal plate with a screw hole on wood", "a gray metal disc next to a black cable"],
    "전선": ["a black electric cable", "a black wire on a wooden board", "a white cable on a wooden board",
           "a black cable tie box on a cable"],
    "파란 테이프": ["a piece of blue tape", "a blue ring under a kiwi"],
    "상자 잠금쇠": ["a beige plastic clip of a storage box", "a beige plastic latch"],
    "버튼": ["a round elevator button", "a square elevator button", "an elevator push button with a symbol on it",
           "a white round button with a colored ring and a black symbol", "a round button with a number on it"],
    "층 표시기": ["a black elevator display with a red number", "a black floor indicator screen"],
    "마우스": ["a purple computer mouse", "a computer mouse", "a lavender mouse cut off at the edge of the picture"],
}
# 객체가 아닌 것. 여기에 가장 가까우면 목록에서 뺀다
NOT_OBJECTS = [
    "a white robot arm", "a robot gripper", "a hole in a smooth silver robot base",
    "a dark bolt hole in a shiny gray metal casting", "a silver metal robot base plate",
    "the edge of a plastic storage box", "a plastic drawer under a white board",
    "a blurry background", "a blank wall", "a shadow", "a reflection of light", "an empty wooden board",
    "a black screen", "letters printed on a transparent lid"]
COLORS = {"빨간": "red", "파란": "blue", "주황": "orange gold", "초록": "green"}
SHAPES = {"별": "star", "하트": "heart", "동그라미": "round circle"}
STICKERS = {f"{color} {shape} 스티커": [f"a {c} {s} shaped glitter sticker", f"a {c} {s} sticker on a white wall"]
            for color, c in COLORS.items() for shape, s in SHAPES.items()}
# 비스듬히 찍혀 모양을 알 수 없는 스티커는 색만
FLAT_STICKERS = {f"{color} 스티커": [f"a flat {c} glitter sticker lying on a white table, seen from the side",
                                  f"a thin {c} shiny scrap on white paper"] for color, c in COLORS.items()}
PHRASES = ["a photo of {}.", "a close-up photo of {}.", "a cropped low resolution photo of {}."]


class Namer:
    def __init__(self):
        self.model, self.prepare = clip.load(str(MODEL_DIR / "clip-vit-b-32.pt"), device="cpu")
        # 엘리베이터 이름은 YOLOE 방식에 없던 것이라, 그 방식에서는 예전 결과가 그대로 나오게 뺀다
        names = {n: w for n, w in NAMES.items() if FINDER == "sam2" or n not in ("버튼", "층 표시기")}
        self.general = self.describe({**names, **STICKERS, **FLAT_STICKERS, None: NOT_OBJECTS})
        self.stickers = self.describe(STICKERS)
        self.flat_stickers = self.describe(FLAT_STICKERS)

    def describe(self, names):
        """이름마다 설명 여러 개를 숫자로 바꿔 두기"""
        table = {}
        for name, words in names.items():
            with torch.inference_mode():
                code = self.model.encode_text(clip.tokenize([p.format(w) for w in words for p in PHRASES]))
            code = code / code.norm(dim=-1, keepdim=True)
            code = code.view(len(words), len(PHRASES), -1).mean(dim=1)
            table[name] = (code / code.norm(dim=-1, keepdim=True)).numpy()
        return table

    def look(self, image, shape, box):
        """객체를 여유 있게 오려 낸 것과 배경을 지운 것, 두 장으로 보기"""
        x, y, w, h = box
        half = max(w, h) / 2 * 1.25 + 6
        rows = slice(max(0, int(y + h / 2 - half)), int(y + h / 2 + half))
        cols = slice(max(0, int(x + w / 2 - half)), int(x + w / 2 + half))
        cut = image[rows, cols]
        body = cv2.dilate(shape[rows, cols], np.ones((5, 5), np.uint8))[..., None]
        pictures = [Image.fromarray(c[:, :, ::-1]) for c in (cut, np.where(body > 0, cut, np.uint8(200)))]
        with torch.inference_mode():
            code = self.model.encode_image(torch.stack([self.prepare(p) for p in pictures]))
        return (code / code.norm(dim=-1, keepdim=True)).mean(dim=0).numpy()

    @staticmethod
    def best(code, table):
        score = np.array([(words @ code).max() for words in table.values()])
        chance = np.exp(100 * (score - score.max()))
        return list(table)[int(score.argmax())], float(chance.max() / chance.sum())

    def sticker(self, code, shape, box, color, cut_off, covered):
        """스티커의 색과 모양. 모양은 테두리로 재고, 색은 CLIP 으로 고른다."""
        def pick(table):
            return self.best(code, {n: words for n, words in table.items() if n.startswith(color)})[0]

        if cut_off or box[2] > 1.4 * box[3]:                # 잘렸거나 비스듬하면 모양을 알 수 없음
            return pick(self.flat_stickers)
        line = max(cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        line = cv2.approxPolyDP(line, 1, True)
        area, (_, radius) = cv2.contourArea(line), cv2.minEnclosingCircle(line)
        solid = area / cv2.contourArea(cv2.convexHull(line))                   # 움푹 들어간 데가 많으면 작음
        if solid < 0.95:
            kind = "별"
        elif covered:                                       # 표시에 가려져 테두리를 믿을 수 없음
            return pick(self.stickers)
        elif area > (0.81 if FINDER == "sam2" else 0.77) * np.pi * radius ** 2:
            kind = "동그라미"
        elif solid < 0.973:                                 # 테두리만으로는 애매함
            return pick({n: words for n, words in self.stickers.items() if "동그라미" not in n})
        else:
            kind = "하트"
        return pick({n: words for n, words in self.stickers.items() if f" {kind} " in n})

    def __call__(self, image, shape, marks, yolo_name, yolo_score):
        """객체 이름. 객체가 아니면 None. marks: gaze, real 표시를 지운 자리"""
        name = self.name(image, shape, marks, yolo_name, yolo_score)
        if yolo_name or name in (None, UNKNOWN):
            return name if yolo_name or shape.mean() < MAX_AREA else None
        _, vivid, bright = np.median(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[shape > 0], axis=0)
        return name if self.fits(name, shape, cv2.boundingRect(shape), vivid, bright) else None

    def name(self, image, shape, marks, yolo_name, yolo_score):
        x, y, w, h = box = cv2.boundingRect(shape)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        seen = (shape > 0) & ~marks                         # 표시에 가려지지 않은 곳의 색만 믿음
        covered = seen.sum() < 0.7 * shape.sum()
        hue, vivid, bright = np.median(hsv[seen if seen.sum() > 30 else shape > 0], axis=0)
        left_right = x < 3 or x + w > image.shape[1] - 3
        cut_off = left_right or y < 3 or y + h > image.shape[0] - 3
        if left_right and w < 15:                           # 사진 끝에 걸린 가는 띠
            return None
        lines, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        length = sum(cv2.arcLength(line, True) for line in lines) / 2
        thin = shape.sum() / length < 18
        if max(w, h) > 120 and thin and vivid < 110:         # 가늘고 긴 것. 노란색이면 상자 테두리
            sides = sorted(cv2.minAreaRect(np.concatenate(lines))[1])
            seam = sides[0] < 45 and sides[1] > 200          # 곧게 뻗은 것은 벽의 틈
            return None if seam or (12 < hue < 32 and vivid > 70) else "전선"

        code = self.look(image, shape, box)
        name, chance = self.best(code, self.general)
        if max(w, h) < 75 and bright > 50 and self.on_plain(image, shape) and name != "금속 원판" and (
                vivid > 70 or covered or (name or "").endswith("스티커") or name == "상자 잠금쇠"):
            color = ("파란",) if 80 <= hue <= 130 else ("초록",) if 35 <= hue < 80 else ("주황",) if 11 < hue < 35 else ("빨간",)
            return self.sticker(code, shape, box, color, cut_off, covered)
        if name in ("사과", "바나나", "오렌지", "키위") and 12 < hue < 32:       # 노란색에서 갈색
            if h > w and bright < 165:
                return "키위"
            if name in ("바나나", "키위"):
                name = "바나나" if vivid > 130 else "상자 잠금쇠"
        if name == "자":                                    # 길쭉하지 않으면 빛이 비친 자리
            sides = cv2.minAreaRect(np.concatenate(lines))[1]
            name = name if max(sides) > 6 * min(sides) else None
        if 95 < hue < 115 and vivid > 140 and bright > 60 and name != "마우스":
            return "파란 테이프"
        if name == "금속 원판" and max(w, h) > 110:           # 크면 나뭇결
            name = None
        if name == "상자 잠금쇠" and (w > 250 or vivid < 40):  # 길면 상자 테두리, 색이 없으면 빛이 비친 자리
            name = None
        if name == "전선" and not thin:                     # 전선에 달린 어댑터 같은 덩어리
            return UNKNOWN if yolo_score >= 0.3 else None
        if name == "전선" and max(w, h) < 120 and yolo_score < 0.12:            # 벽 틈의 그림자
            return None
        if max(w, h) > 150 and vivid < 60 and bright > 90 and "마우스" in (name, "마우스" if yolo_name == "mouse" else ""):
            return None                                     # 큰 은색 덩어리는 로봇 받침
        if yolo_name == "mouse" and yolo_score >= 0.5:
            return "마우스"
        if name is None:
            return None
        if name.endswith("동그라미 스티커") and not yolo_name and min(w, h) > 100:
            return "버튼"                                   # 스티커보다 훨씬 큰 색 동그라미는 버튼 그림
        if chance < SURE or name.endswith("스티커"):
            return UNKNOWN if yolo_score >= 0.3 else None
        return name

    @staticmethod
    def fits(name, shape, box, vivid, bright):
        """SAM 2는 배경 조각도 주므로, 붙인 이름과 크기, 모양, 색이 맞는지 한 번 더 본다."""
        w, h = box[2:]
        line = max(cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        around = cv2.minAreaRect(line)
        long, short = max(around[1]), max(1, min(around[1]))
        full = shape.sum() / (long * short)                 # 네모에 얼마나 꽉 차는지
        if name == "층 표시기":
            return bright < 60 and shape.mean() > 0.005 and full > 0.8 and long < 3 * short
        if shape.mean() > MAX_AREA and name != "버튼":
            return False
        if name in ("사과", "바나나", "오렌지", "키위", "자") and short < (12 if name == "자" else 30):
            return False
        if name == "버튼":
            return min(w, h) > 40 and long < 1.6 * short and cv2.contourArea(line) > 0.7 * long * short and bright > 50
        if name == "전선":                                   # 곧은 것은 벽이나 상자의 틈
            return full < 0.6
        if name == "금속 원판":
            return min(w, h) >= 20
        if name == "상자 잠금쇠":
            return bright > 110 and min(w, h) >= 20
        return name != "오렌지" or vivid > 120

    @staticmethod
    def on_plain(image, shape):
        """둘레가 벽이나 흰 판처럼 고른지. 스티커는 고른 판에 붙어 있다."""
        inner, outer = (cv2.dilate(shape, np.ones((size, size), np.uint8)) for size in (11, 31))
        ring = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[(outer > 0) & (inner == 0)]
        return ring.std() < 12
