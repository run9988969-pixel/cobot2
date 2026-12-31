"""물건 나누기 담당 (SAM 2). follow_surface.py가 자동으로 켜므로 직접 실행하지 않음

한 줄에 하나씩 요청(JSON)을 받고 답(JSON)을 돌려준다.
  {"image": 사진 경로, "out": 저장할 경로}  → 사진 속의 모든 조각(마스크)을 out(npz)에 저장. 물건 이름은 모름
"""
import json
import os
import sys
import time

answers = os.fdopen(os.dup(1), "w")     # 답을 보낼 통로. 다른 글자가 섞이지 않게 따로 둠
os.dup2(2, 1)

import cv2                                              # noqa: E402
import numpy as np                                      # noqa: E402
from ultralytics.models.sam import SAM2Predictor        # noqa: E402

from gaze_config import SAM2_MODEL as MODEL              # noqa: E402

BATCH = 16              # 한 번에 계산할 점의 수. 작을수록 그래픽 메모리를 적게 씀 (속도는 거의 같음)


def main():
    if not MODEL.exists():              # 없으면 ultralytics가 마음대로 내려받으므로 미리 막기
        print(json.dumps(dict(error=f"SAM 2 파일이 없어 꺼졌습니다: {MODEL}")), file=answers, flush=True)
        return
    sam = SAM2Predictor(overrides=dict(model=str(MODEL), task="segment", mode="predict", imgsz=1024, conf=0.25,
                                       save=False, verbose=False))
    sam(source=np.full((720, 1280, 3), 90, np.uint8), points_batch_size=BATCH)    # 첫 번째는 느리므로 미리 한 번 돌려 두기
    print(json.dumps(dict(ready=True)), file=answers, flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            start = time.time()
            found = sam(source=cv2.imread(request["image"]), points_batch_size=BATCH)[0].masks
            masks = found.data.cpu().numpy().astype(bool) if found is not None else np.zeros((0, 720, 1280), bool)
            np.savez_compressed(request["out"], bits=np.packbits(masks, axis=2), size=masks.shape)
            answer = dict(count=len(masks), seconds=round(time.time() - start, 2))
        except Exception as reason:     # 여기서 죽으면 로봇 쪽이 기다리게 되므로 이유를 돌려줌
            answer = dict(error=f"물건 나누기 오류: {reason!r}")
        print(json.dumps(answer), file=answers, flush=True)


if __name__ == "__main__":
    main()
