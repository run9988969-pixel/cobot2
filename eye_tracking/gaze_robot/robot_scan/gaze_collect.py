#!/usr/bin/env python3
"""Collect training data for the gaze model: the user looks at the table dots and the wall stickers, one after the other, in
several rounds (other places to stand, other head turns). For every look the face cut-outs that the gaze model sees are kept
together with the right answer. The robot is not used.

    .venv/bin/python robot_scan/gaze_collect.py            # goes on with the next round
    .venv/bin/python robot_scan/gaze_collect.py --status   # what is there

FACE PICTURES: they stay in data/gaze_train/ on this PC (data/ is in .gitignore). Delete that folder to remove them.
One file per look: faces (PNG, 224x224), eye (base frame, mm), Rn, yaw, pitch (model output), head, target, want (the right
yaw / pitch in the frame of the cut-out). A round without round.json was broken off; its looks are still good.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import gaze_live as gl  # noqa: E402
import gaze_objects as go  # noqa: E402
import person  # noqa: E402
from ktext import put  # noqa: E402

DATA = HERE.parent / "data" / "gaze_train"
ROUNDS = [("평소 자리", "편하게 서서 보세요"), ("평소 자리", "고개를 조금 왼쪽으로 돌린 채, 눈으로 보세요"), ("한 걸음 뒤", "편하게 보세요"),
          ("평소 자리", "턱을 조금 숙인 채 보세요"), ("왼쪽으로 반 걸음", "편하게 보세요"), ("평소 자리", "고개를 조금 오른쪽으로 돌린 채, 눈으로 보세요"),
          ("오른쪽으로 반 걸음", "편하게 보세요"), ("평소 자리", "편하게 서서 보세요 (시험용)")]
WIN = "gaze collect"


def finished():
    return sorted(DATA.glob("*/round.json"))


class Collect(go.PointCalib):
    """Same handling as the calibration, but the order is mixed and every finished look is written to disk at once."""

    def __init__(self, T_bw, table_z, stickers, dots, folder, model):
        super().__init__(T_bw, table_z, stickers, dots)
        rng = np.random.default_rng()                     # table first, then wall; mixed, so that the eyes can not run ahead
        self.todo = [int(k) for k in rng.permutation(self.holes)] + [int(k) + self.holes for k in rng.permutation(len(self.stickers))]
        self.folder, self.model, self.faces, self.heads, self.last = folder, model, [], [], None

    def press(self, now):
        if self.t_key is None:
            self.faces, self.heads = [], []
        super().press(now)

    def add_face(self, o, Rn, yaw, pitch, face, head):
        self.add(o, Rn, yaw, pitch)
        self.faces.append(cv2.imencode(".png", face)[1])
        self.heads.append(np.asarray(head, float).ravel())

    def step(self, now):
        if self.t_key is None or now - self.t_key < self.WAIT + self.COLLECT:
            return
        k, self.t_key = self.k, None
        a = np.array(self.now_log, float)
        if len(a) < self.MIN_SAMPLES:
            self.problem = "얼굴이 웹캠에 잘 안 보였습니다. 다시 해 주세요."
            return
        mid = np.median(a[:, 13:15], 0)
        if np.degrees(np.sqrt(((a[:, 13:15] - mid) ** 2).sum(1).mean())) > self.MAX_JITTER:
            self.problem = "눈이 움직였습니다. 같은 곳을 다시 봐 주세요."
            return
        want = []
        for r in a:
            v = self.targets[k] - r[1:4]
            want.append(go.yawpitch(r[4:13].reshape(3, 3) @ self.T_bw[:3, :3].T @ (v / np.linalg.norm(v))))
        want = np.array(want)
        # only noted, not refused: leaving out whatever the present model gets wrong would hide its worst cases
        off = float(np.degrees(np.linalg.norm(np.median(want, 0) - mid - go.correction(self.model, *mid, eye=np.median(a[:, 1:4], 0)))))
        self.last = self.folder / f"look_{len(self.logs):02d}_{'wall' if k >= self.holes else 'table'}{k:02d}.npz"
        np.savez(self.last, faces=np.concatenate(self.faces), sizes=[len(f) for f in self.faces], eye=a[:, 1:4], Rn=a[:, 4:13], yaw=a[:, 13],
                 pitch=a[:, 14], head=np.array(self.heads), target=self.targets[k], want=want, k=k, off_deg=off, t=time.time())
        self.logs[self.todo.pop(0)] = self.now_log
        self.problem = ""
        go.beep("next" if self.todo else "end")

    def back(self):
        if self.t_key is None and self.last is not None and self.last.exists():      # one step back only
            self.last.unlink()
            k = list(self.logs)[-1]
            del self.logs[k]
            self.todo.insert(0, k)
            self.last, self.problem = None, ""


def faces(f):
    """The pictures of one look file."""
    d = np.load(f)
    cut = np.cumsum(d["sizes"])[:-1]
    return [cv2.imdecode(b, cv2.IMREAD_COLOR) for b in np.split(d["faces"], cut)]


def status():
    done = finished()
    n = len(list(DATA.glob("*/look_*.npz")))
    mb = sum(f.stat().st_size for f in DATA.glob("*/*")) / 1e6
    print(f"{len(done)} rounds finished of {len(ROUNDS)}, {n} looks, {mb:.0f} MB in {DATA}")
    for f in done:
        d = json.loads(f.read_text())
        print(f"  {f.parent.name}: {d['place']} / {d['how']}, {d['looks']} looks, off {d['off_deg_median']:.1f} deg (median, calibration in use)")


def draw_intro(n, face):
    img = np.full((960, 1290, 3), 255, np.uint8)
    if n >= len(ROUNDS):
        put(img, 60, 60, f"{len(ROUNDS)}바퀴를 모두 했습니다. 고맙습니다!", 46, (60, 130, 30))
        put(img, 60, 150, "Esc = 닫기        스페이스 = 한 바퀴 더 (평소 자리, 편하게)", 28, (70, 70, 70))
        return img
    place, how = ROUNDS[n]
    put(img, 60, 50, f"{n + 1}번째 바퀴   (모두 {len(ROUNDS)}바퀴)", 36, (120, 120, 120))
    put(img, 60, 130, place, 74, (0, 0, 215))
    put(img, 60, 250, how, 44, (30, 30, 30))
    for i, t in enumerate(("1.  화면에 표시된 점이나 스티커를 찾습니다", "2.  화면 말고 실제 그 자리를 보면서 스페이스를 한 번 누릅니다",
                           "3.  '띵' 소리가 날 때까지 계속 봅니다 (약 1.5초)", "4.  다음 자리가 나옵니다. 한 바퀴에 약 2분입니다")):
        put(img, 60, 380 + 56 * i, t, 30, (60, 60, 60))
    put(img, 60, 640, "준비되면 스페이스       Esc = 그만하기 (끝낸 바퀴는 저장됨)", 34, (150, 90, 30))
    put(img, 60, 720, "얼굴이 잘 보입니다" if face else "얼굴이 안 보입니다. 웹캠에 보이게 서 주세요", 30, (60, 130, 30) if face else (0, 0, 215))
    put(img, 60, 880, "얼굴 사진은 이 PC의 gaze_robot/data/gaze_train 에만 저장됩니다", 22, (130, 130, 130))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    if ap.parse_args().status:
        status()
        return
    session = gl.latest_session()
    cal = json.loads((session / "webcam_calib" / "webcam_calib.json").read_text())
    pics, wall_pics = gl.picture_session(None, "table"), gl.picture_session(None, "wall")
    mos = json.loads((pics / "mosaic" / "mosaic.json").read_text())
    wall = json.loads((wall_pics / "mosaic" / "mosaic.json").read_text())["wall"]
    ws = json.loads((HERE / "workspace.json").read_text())
    table_z, box = mos.get("table_z_mm", 0.0), (*mos["table"]["x_mm"], *mos["table"]["y_mm"])
    stickers = go.find_stickers(cv2.imread(str(wall_pics / "mosaic" / "wall_raw.png")), (*wall["y_mm"], *wall["z_mm"]), ws.get("wall_x_mm", wall["x_mm"]))
    dots, problem = go.table_points(cv2.imread(str(pics / "mosaic" / "table_raw.png")), box)
    if problem:
        raise SystemExit(f"STOP: {problem}")
    T_bw, K = np.array(cal["T_base_webcam"]), np.array(cal["K"])
    W, H = cal.get("image_size") or [1280, 720]
    hfov = math.degrees(2 * math.atan(W / 2 / K[0, 0]))
    from adapters_gpu import UniGazeAdapter
    print("loading UniGaze-B ...")
    gaze = UniGazeAdapter(hfov=hfov)
    scale = gl.scale_from_session(gaze, session, T_bw) or 1.0
    bias = go.latest_bias(person.key())
    dev = gl.find_webcam()
    if dev is None:
        raise SystemExit("webcam not found, or another program is using it")
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1290, 960)
    cv2.setWindowTitle(WIN, "학습 자료 모으기")
    clicks = []
    cv2.setMouseCallback(WIN, lambda e, *_: clicks.append(1) if e == cv2.EVENT_LBUTTONDOWN else None)
    print(f"session {session.name}, {len(stickers)} stickers")
    c, shown, t0, seen, wait = None, None, time.time(), 0.0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            now = time.time()
            face, Rn = gaze.norm(frame, int((now - t0) * 1000) + 100)
            seen = now if face is not None else seen
            here = now - seen < 0.5
            if c and face is not None and c.taking(now):
                with gaze.torch.no_grad():
                    pitch, yaw = gaze.predict(face)
                eye = T_bw[:3, :3] @ (gl.face_center(gaze.norm)[0] * scale) + T_bw[:3, 3]
                c.add_face(eye, Rn, yaw, pitch, face, gaze.norm.rvec)
            if c:
                c.step(now)
                if not c.todo:
                    off = [float(np.load(f)["off_deg"]) for f in c.folder.glob("look_*.npz")]
                    n = min(len(finished()), len(ROUNDS) - 1)
                    (c.folder / "round.json").write_text(json.dumps(dict(
                        user=person.key(), place=ROUNDS[n][0], how=ROUNDS[n][1], looks=len(c.logs), off_deg_median=float(np.median(off)), session=session.name,
                        T_base_webcam=T_bw.tolist(), face_scale=scale, hfov=hfov, calibration=bias[2].name if bias else None), ensure_ascii=False, indent=1))
                    print(f"round finished: {c.folder.name}, {len(c.logs)} looks", flush=True)
                    c, shown, wait = None, None, now + 1.0         # a key pressed once too often must not start the next round
            state = (c.k, c.t_key is not None, here, c.problem, len(c.logs)) if c else (len(finished()), here)
            if state != shown:
                shown = state
                cv2.imshow(WIN, go.draw_point(c, None, box, 1.0, here, c.t_key is not None) if c else draw_intro(len(finished()), here))
            k = cv2.waitKeyEx(1)
            press = k in (32, 13, 10) or bool(clicks)
            clicks.clear()
            if k == 27:
                break
            if press and c:
                c.press(now)
            elif press and here and now > wait:
                folder = DATA / time.strftime("%Y%m%d_%H%M%S")
                folder.mkdir(parents=True)
                c = Collect(T_bw, table_z, stickers, dots, folder, bias[3] if bias and "turn" not in (bias[3] or {}) else None)
            elif c and k in (8, ord("b"), ord("B")):
                c.back()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        for d in DATA.glob("*"):                          # broken off before the first look
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
    status()


if __name__ == "__main__":
    main()
