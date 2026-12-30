"""Where people are in a photo of the robot camera. They walk through almost every picture: they must not stay in the map as obstacles
and not in the picture of the workspace. Only "a person is here", never who; nothing is saved but black and white masks.
The model (YOLO11s-seg, class person) needs .venv-map; programs with another Python start this file as their own process (Helper).
It finds whole people well, a single hand or a leg at the edge of the picture not always.

    .venv-map/bin/python robot_scan/people.py PHOTO...        # writes people.png beside each photo
"""
import os
import select
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PYTHON = HERE.parent / ".venv-map" / "bin" / "python"
MODEL = Path(os.environ.get("PEOPLE_MODEL") or HERE.parent / "models" / "yolo11s-seg.pt")
SURE, WIDER = 0.2, 25                    # a low bar: too much is better than half a person; so many pixels wider, the edge is never exact


def read(folder):
    """The mask saved beside a photo, or None."""
    f = Path(folder) / "people.png"
    m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) if f.is_file() else None
    return None if m is None else m > 0


class Finder:
    """In .venv-map. Raises when the model or the package is missing."""

    def __init__(self):
        if not MODEL.is_file():                                   # ultralytics would load it from the internet
            raise FileNotFoundError(f"no {MODEL}")
        from ultralytics import YOLO
        self.model = YOLO(str(MODEL))
        self(np.zeros((720, 1280, 3), np.uint8))                  # the first one is slow

    def __call__(self, image):
        r = self.model.predict(image, classes=[0], conf=SURE, imgsz=960, retina_masks=True, verbose=False)[0]
        out = np.zeros(image.shape[:2], np.uint8)
        if r.masks is not None:
            out[(r.masks.data.cpu().numpy() > 0.5).any(0)] = 1
        return cv2.dilate(out, np.ones((2 * WIDER + 1,) * 2, np.uint8)) > 0


class Helper:
    """The same from another Python. None as the answer: could not look."""

    def __init__(self):
        self.p = None
        if not PYTHON.exists() or not MODEL.is_file():
            return
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        self.p = subprocess.Popen([str(PYTHON), "-u", str(HERE / "people.py"), "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
        if self.answer(60) != "ready":
            self.close()

    def answer(self, seconds):
        try:
            while select.select([self.p.stdout], [], [], seconds)[0]:
                line = self.p.stdout.readline().decode()
                if not line:
                    return None
                if line.startswith("@"):                          # other lines come from the packages
                    return line[1:].strip()
        except OSError:
            pass
        return None

    def __call__(self, photo, mask):
        """photo: file, mask: file to write"""
        if self.p is None:
            return None
        try:
            self.p.stdin.write(f"{photo}\t{mask}\n".encode())
            self.p.stdin.flush()
        except OSError:
            return self.close()
        if self.answer(5) != "done":
            return self.close()                                   # a late answer must not be taken for the next photo
        m = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        return None if m is None else m > 0

    def close(self):
        if self.p is not None:
            self.p.kill()
            self.p.wait()
            self.p = None


def main():
    if sys.argv[1:] != ["--serve"]:
        find = Finder()
        for f in map(Path, sys.argv[1:]):
            m = find(cv2.imread(str(f)))
            cv2.imwrite(str(f.with_name("people.png")), m.astype(np.uint8) * 255)
            print(f"{f}: {m.mean():.1%} people")
        return
    find = Finder()
    print("@ready", flush=True)
    for line in sys.stdin:
        photo, mask = line.rstrip("\n").split("\t")
        image = cv2.imread(photo)
        if image is not None:
            cv2.imwrite(mask, find(image).astype(np.uint8) * 255)
        print("@done" if image is not None else "@bad", flush=True)


if __name__ == "__main__":
    main()
