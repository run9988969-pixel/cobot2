"""사진의 객체를 모두 찾아 이름, 범위, gaze 위치를 JSON 으로 저장하기

PyTorch가 필요해서 eye-tracking 의 파이썬(SAM 2)이나 도커 컨테이너(YOLOE) 안에서 실행한다. 직접 부르지 말고 run.sh 를 쓴다.
"""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from picture_point.gaze_nearest import erase_marks, hidden_sticker
from picture_point.method import FINDER
from picture_point.names import UNKNOWN, Namer
from picture_point.paths import PICTURE_TYPES
from picture_point.shape import main_part

LONGEST = 1280          # 이보다 큰 사진은 줄여서 찾고, 찾은 범위는 원래 크기로 되돌림
INSIDE = 0.8            # 이만큼 다른 물체 안에 있으면 따로 세지 않음


def filled(shape):
    """고리 모양이면 안쪽까지 채운 모양. 길고 가는 전선이 둘러싼 곳은 채우지 않는다."""
    lines, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    full = cv2.drawContours(np.zeros_like(shape), lines, -1, 1, -1)
    return full if full.sum() < 4 * shape.sum() and full.mean() < 0.05 else shape


def without(shape, part):
    """shape 에서 part 를 떼어 내고 남은 모양"""
    rest = shape & (cv2.dilate(part, np.ones((3, 3), np.uint8)) == 0).astype(np.uint8)
    return main_part(cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))


def two_in_one(shape, named):
    """이름이 서로 다른 물체 둘 이상을 한 덩어리로 잡은 조각인지 (사과와 그 뒤의 바나나)"""
    parts = [(name, part) for name, _, part in named if name != UNKNOWN
             and 0.08 * shape.sum() < part.sum() < 0.92 * shape.sum() and (part & shape).sum() > 0.9 * part.sum()]
    return any(a != b and not (one & two).any() for i, (a, one) in enumerate(parts) for b, two in parts[:i])


class ObjectFinder:
    def __init__(self):
        if FINDER == "yolo":
            from picture_point.yolo_shapes import YoloShapes
            self.shapes = YoloShapes()
        else:
            from picture_point.sam2_shapes import Sam2Shapes
            self.shapes = Sam2Shapes()
        self.namer = Namer()

    def __call__(self, image):
        """사진 한 장의 {gaze, objects}. 위치는 원래 사진 크기 기준"""
        scale = max(image.shape[:2]) / LONGEST
        if scale <= 1 or FINDER == "yolo":
            return self.find(image)
        result = self.find(cv2.resize(image, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA))
        for item in result["objects"]:
            item["outlines"] = [[[round(v * scale) for v in point] for point in line] for line in item["outlines"]]
        result["gaze"] = result["gaze"] and [round(v * scale) for v in result["gaze"]]
        return result

    def separate(self, named, clean, marks):
        """SAM 2는 같은 곳을 크게도 작게도 잡으므로, 물체마다 조각 하나만 남기고 붙은 물체는 떼어 낸다."""
        named = list(named)                                     # 큰 것부터 들어 있음
        for index, (name, score, shape) in enumerate(named):    # 사과에 바나나가 붙은 조각이면 바나나를 떼어 냄
            for other, _, part in named[index + 1:]:
                if other in (name, UNKNOWN) or not 0.08 * shape.sum() < part.sum() < 0.6 * shape.sum() \
                        or (part & shape).sum() < 0.8 * part.sum():
                    continue
                rest = without(shape, part)
                if rest.sum() > 0.3 * shape.sum() and self.namer(clean, rest, marks, "", 0) == name:
                    named[index], shape = (name, score, rest), rest
        kept, taken = [], []
        for item in named:
            shape = item[2]
            # 이미 고른 물체 안에 있는 조각은 그 물체의 일부 (구멍, 글자, 무늬)
            if any((shape & other).sum() > INSIDE * shape.sum() for other in taken) or two_in_one(shape, named):
                continue
            taken.append(filled(shape))
            kept.append(item)
        return kept

    def find(self, image):
        clean, gaze = erase_marks(image)
        marks = np.abs(image.astype(int) - clean).sum(axis=2) > 0       # gaze, real 표시가 있던 자리
        objects = []
        named = [(self.namer(clean, shape, marks, yolo_name, score), score, shape)
                 for score, shape, yolo_name in self.shapes(clean)]
        named = [item for item in named if item[0]]
        if FINDER == "sam2":
            named = self.separate(named, clean, marks)
        for name, score, shape in named:
            lines, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            lines = [cv2.approxPolyDP(line, 1, True)[:, 0].tolist() for line in lines if cv2.contourArea(line) > 20]
            if lines:
                objects.append(dict(name=name, score=round(score, 2), outlines=lines,
                                    covered=bool(marks[shape > 0].mean() > 0.3)))
        hidden = hidden_sticker(image)                      # real 표시에 거의 다 가려져 못 찾은 스티커
        if hidden:
            shape, hue = hidden
            color = "파란" if 80 <= hue <= 130 else "초록" if 35 <= hue < 80 else "주황" if 11 < hue < 35 else "빨간"
            line = max(cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            near = cv2.dilate(shape, np.ones((25, 25), np.uint8))
            if not any(near[y, x] for item in objects for found in item["outlines"] for x, y in found):
                objects.append(dict(name=f"{color} 스티커", score=0.0, outlines=[line[:, 0].tolist()], covered=False))
        # 표시에 많이 가려져 스티커로 보인 것도, 나머지가 원판인 사진이면 원판
        names = [item["name"] for item in objects]
        if names.count("금속 원판") >= 3:
            for item in objects:
                if item["name"] == "버튼":
                    item["name"] = "금속 원판"
        if names.count("금속 원판") >= 3 and sum(name.endswith("스티커") for name in names) == 1:
            for item in objects:
                if item["name"].endswith("스티커") and item["covered"]:
                    item["name"] = "금속 원판"
        for item in objects:
            del item["covered"]
        # 왼쪽부터 저장. 화면의 번호 순서는 move_point.py 가 정함
        objects.sort(key=lambda item: min(point[0] for line in item["outlines"] for point in line))
        return dict(gaze=gaze, objects=objects)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="사진 폴더")
    parser.add_argument("output", type=Path, help="결과 폴더")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    find = ObjectFinder()
    for file in sorted(f for f in args.source.rglob("*") if f.suffix.lower() in PICTURE_TYPES):
        name, start = file.relative_to(args.source), time.time()
        image = cv2.imread(str(file))
        if image is None:
            print(f"{name}: 사진을 열 수 없음", flush=True)
            continue
        result = find(image)
        out = (args.output / name).with_suffix(".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False))
        words = ", ".join(item["name"] for item in result["objects"]) or "없음"
        print(f"{name}: 객체 {len(result['objects'])}개 ({words}){'' if result['gaze'] else ', gaze 표시 없음'}, {time.time() - start:.0f}초", flush=True)


if __name__ == "__main__":
    main()
