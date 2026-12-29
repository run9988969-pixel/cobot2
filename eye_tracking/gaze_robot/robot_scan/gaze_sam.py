"""Things in the robot camera's photo, separated by SAM 2, nearest to the gaze first. SAM 2 knows shapes, no names.
gaze_confirm.py starts this file as its own process (the GPU model lives in .venv-map, the gaze model in .venv); not run by hand.
What counts as a thing (size, colour step at the border, cut at the picture's edge) follows gaze_test/objects.py."""
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PYTHON = HERE.parent / ".venv-map" / "bin" / "python"
MODEL = Path(os.environ.get("SAM2_MODEL") or Path.home() / "yolo_world_test" / "sam2.1_b.pt")
SMALLEST, BIGGEST = 12.0, 300.0            # longest side of a thing (mm)
CUT_BIG = 100.0                            # cut by the picture's edge and larger than this = table, wall
NEAREST, FARTHEST = 250.0, 1500.0          # distance from the camera (mm): nearer = gripper, further = room
PLAIN = 10.0                               # colour step to the surroundings below this = shadow, paper edge
SAME = 0.7                                 # this much inside a larger thing = part of it
MOST = 9                                   # things offered (number keys 1-9), as in gaze_test


def step(lab, mask):
    """Colour difference between the inside of the piece and just outside."""
    m, b = mask.astype(np.uint8), np.ones((3, 3), np.uint8)
    inside = cv2.erode(m, b, iterations=2) > 0
    outside = (cv2.dilate(m, b, iterations=9) > 0) & (cv2.dilate(m, b, iterations=2) == 0)
    if not inside.any() or not outside.any():
        return 0.0
    return float(np.linalg.norm(np.median(lab[inside], axis=0) - np.median(lab[outside], axis=0)))


def things(masks, image, depth, K, T, eye, way):
    """[dict(point, pixel, size, off, outline)], nearest to the gaze first. depth: mm, same pixels as the image. T: camera in the
    base frame. eye, way: where the user's eye is and where it looks (base frame)."""
    out, lab = [], cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = image.shape[:2]
    way = np.asarray(way, float) / np.linalg.norm(way)
    for mask in sorted(masks, key=lambda m: -int(m.sum())):
        v, u = np.nonzero(mask)
        if len(v) < 150:
            continue
        d = depth[v, u].astype(float)
        ok = (d > NEAREST) & (d < FARTHEST)
        if ok.mean() < 0.4:
            continue
        mid = float(np.median(d[ok]))
        size = max(np.ptp(u) / K[0][0], np.ptp(v) / K[1][1]) * mid
        cut = v.min() < 3 or u.min() < 3 or v.max() > h - 4 or u.max() > w - 4
        if not SMALLEST <= size <= (CUT_BIG if cut else BIGGEST):
            continue
        if any((mask & o["mask"]).sum() > SAME * len(v) for o in out) or step(lab, mask) < PLAIN:
            continue
        deep = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        c = np.array([u.mean(), v.mean()])
        if deep[int(c[1]), int(c[0])] < 2:                 # bent things: their middle may lie beside them
            c = np.array(np.unravel_index(deep.argmax(), deep.shape))[::-1].astype(float)
        p = (T @ np.array([(c[0] - K[0][2]) / K[0][0] * mid, (c[1] - K[1][2]) / K[1][1] * mid, mid, 1.0]))[:3]
        to = (p - eye) / np.linalg.norm(p - eye)
        rims = [c[:, 0] for c in cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
        edge = max(rims, key=len)
        full = cv2.drawContours(np.zeros((h, w), np.uint8), rims, -1, 1, -1)       # the holes, to colour exactly the piece
        holes = [c[:, 0] for c in cv2.findContours(full & ~mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
        out.append(dict(mask=mask, point=p, pixel=c, size=float(size), off=float(np.degrees(np.arccos(np.clip(to @ way, -1, 1)))), outline=edge, rims=rims, holes=holes,
                        cut=bool(cut), span=[int(np.ptp(u)), int(np.ptp(v))]))
    for o in out:
        del o["mask"]
    return sorted(out, key=lambda o: o["off"])


class Sam:
    """The process with the model. ask() returns at once; answer() is None until the result is there, then a list (or a text = why not)."""
    LIMIT = 12.0                           # seconds to wait for one photo

    def __init__(self):
        self.ready, self.error, self.q, self.t0 = False, None, queue.Queue(), None
        try:
            log = open(HERE.parent / "results" / "gaze_sam.log", "w")
            self.p = subprocess.Popen([str(PYTHON), str(Path(__file__).resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                      text=True, start_new_session=True)      # Ctrl+C in the terminal is for the main program
        except OSError as e:
            self.p, self.error = None, f"SAM 2를 켜지 못했습니다 ({e.strerror})"
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            d = json.loads(line)
            if d.get("ready"):
                self.ready = True
            elif d.get("fatal"):
                self.error = d["fatal"]
            else:
                self.q.put(d)
        self.error = self.error or "SAM 2 프로그램이 끝났습니다 (results/gaze_sam.log)"

    def ask(self, **job):
        while not self.q.empty():
            self.q.get()
        self.t0 = time.time()
        if self.error is None:
            try:
                self.p.stdin.write(json.dumps(dict(job, id=self.t0)) + "\n")
                self.p.stdin.flush()
            except OSError:
                self.error = self.error or "SAM 2 프로그램이 끝났습니다"

    def answer(self):
        while not self.q.empty():
            d = self.q.get()
            if d.get("id") == self.t0:                    # not a late one of the photo before
                return d.get("error") or d["things"]
        if self.error:
            return self.error
        return "물건 나누기가 너무 오래 걸립니다" if time.time() - self.t0 > self.LIMIT else None

    def close(self):
        if self.p:
            try:
                self.p.stdin.close()
                self.p.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()


def main():
    say = os.fdopen(os.dup(1), "w")                       # the answers; whatever a library prints goes to the log
    os.dup2(2, 1)

    def tell(**d):
        print(json.dumps(d, default=lambda a: a.tolist() if isinstance(a, (np.ndarray, np.generic)) else float(a)), file=say, flush=True)
    if not MODEL.exists():                                # ultralytics would download one on its own
        return tell(fatal=f"SAM 2 모델 파일이 없습니다: {MODEL}")
    try:
        from ultralytics.models.sam import SAM2Predictor
        sam = SAM2Predictor(overrides=dict(model=str(MODEL), task="segment", mode="predict", imgsz=1024, conf=0.25, save=False, verbose=False))
        sam(source=np.full((720, 1280, 3), 90, np.uint8), points_batch_size=16)      # the first run is slow
    except Exception as e:  # noqa: BLE001
        return tell(fatal=f"SAM 2를 켜지 못했습니다: {e!r}"[:200])
    tell(ready=True)
    for line in sys.stdin:
        d = json.loads(line)
        try:
            t = time.time()
            image, depth = cv2.imread(d["picture"]), cv2.imread(d["depth"], cv2.IMREAD_UNCHANGED)
            if image is None or depth is None or depth.shape != image.shape[:2]:
                raise ValueError("no depth picture that fits the photo")
            m = sam(source=image, points_batch_size=16)[0].masks
            masks = m.data.cpu().numpy().astype(bool) if m is not None else []
            found = things(masks, image, depth, np.array(d["K"]).reshape(3, 3), np.array(d["T"]), np.array(d["eye"]), np.array(d["way"]))
            tell(id=d["id"], things=found, pieces=len(masks), seconds=round(time.time() - t, 2))
        except Exception as e:  # noqa: BLE001  the user waits for an answer: say why there is none
            tell(id=d["id"], error=f"물건을 나누지 못했습니다: {e}"[:160])


if __name__ == "__main__":
    main()
