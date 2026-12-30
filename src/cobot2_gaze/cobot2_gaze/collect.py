"""시선 모델을 다시 학습할 자료를 모은다. 로봇은 쓰지 않는다.

테이블의 점과 벽의 스티커를 차례로 보고, 볼 때마다 얼굴 사진(224x224)과 정답 방향을 함께 남긴다.
얼굴 사진은 이 PC의 <시선 자료 폴더>/data/gaze_train 에만 저장한다. 지우려면 그 폴더를 지운다. 저장소에 올리지 않는다.
    <시선 모델이 있는 python> -m cobot2_gaze.collect --data-dir <시선 자료 폴더>            다음 바퀴를 한다
    <시선 모델이 있는 python> -m cobot2_gaze.collect --data-dir <시선 자료 폴더> --status   모은 것을 본다
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .accuracy import yaw_pitch
from .beep import beep
from .calibration import apply, Zero
from .data_store import DataStore
from .dot_pictures import draw_look_here
from .dots import find_stickers, table_points
from .gaze_geometry import angle, vec
from .korean_text import put

ROUNDS = [("평소 자리", "편하게 서서 보세요"), ("평소 자리", "고개를 조금 왼쪽으로 돌린 채, 눈으로 보세요"), ("한 걸음 뒤", "편하게 보세요"),
          ("평소 자리", "턱을 조금 숙인 채 보세요"), ("왼쪽으로 반 걸음", "편하게 보세요"), ("평소 자리", "고개를 조금 오른쪽으로 돌린 채, 눈으로 보세요"),
          ("오른쪽으로 반 걸음", "편하게 보세요"), ("평소 자리", "편하게 서서 보세요 (시험용)")]
WAIT_S, COLLECT_S = 0.35, 1.2   # 키를 누른 뒤 눈이 멈추는 시간, 기록하는 시간
ENOUGH, SHAKY_DEG = 10, 1.8     # 사진이 이보다 적거나 눈이 이보다 흔들리면 다시
WIN = "gaze collect"


class Round:
    """한 바퀴: 테이블의 점, 그다음 벽의 스티커. 눈이 앞서가지 않게 순서를 섞는다. 볼 때마다 파일 하나를 바로 저장한다."""

    def __init__(self, dots, stickers, table_z, T_bw, way, folder, seed=None):
        """way(Rn, yaw, pitch) → 지금 보정으로 본 로봇 기준 방향 (얼마나 틀리는지 적어 두기만 한다)"""
        self.targets = [np.array([*d["pos"], table_z], float) for d in dots] + [np.array(s["pos"], float) for s in stickers]
        rng, n = np.random.default_rng(seed), len(dots)
        self.todo = [int(k) for k in rng.permutation(n)] + [n + int(k) for k in rng.permutation(len(stickers))]
        self.wall, self.T_bw, self.way, self.folder = n, T_bw, way, Path(folder)
        self.done, self.last, self.t0, self.looks, self.faces, self.problem = [], None, None, [], [], ""

    @property
    def busy(self):
        return self.t0 is not None

    def press(self, now):
        if self.todo and not self.busy:
            self.t0, self.looks, self.faces, self.problem = now, [], [], ""

    def add(self, look, face, now):
        if self.busy and now - self.t0 >= WAIT_S:
            self.looks.append(look)
            self.faces.append(cv2.imencode(".png", face)[1])

    def step(self, now):
        if not self.busy or now - self.t0 < WAIT_S + COLLECT_S:
            return
        self.t0 = None
        if len(self.looks) < ENOUGH:
            self.problem = "얼굴이 웹캠에 잘 안 보였습니다. 다시 해 주세요."
            return
        seen = np.array([(x.yaw, x.pitch) for x in self.looks])
        middle = np.median(seen, 0)
        if np.degrees(np.sqrt(((seen - middle) ** 2).sum(1).mean())) > SHAKY_DEG:
            self.problem = "눈이 움직였습니다. 같은 곳을 다시 봐 주세요."
            return
        k = self.todo[0]
        want = np.array([yaw_pitch(x.Rn @ self.T_bw[:3, :3].T @ (self.targets[k] - x.eye)) for x in self.looks])
        typical = self.looks[int(np.argmin(np.linalg.norm(seen - middle, axis=1)))]
        off = angle(self.way(typical.Rn, *middle), self.targets[k] - typical.eye)       # 적어 두기만 한다: 틀린 것을 빼면 어려운 경우가 사라진다
        f = self.folder / f"look_{len(self.done):02d}_{'wall' if k >= self.wall else 'table'}{k:02d}.npz"
        np.savez(f, faces=np.concatenate(self.faces), sizes=[len(x) for x in self.faces], eye=[x.eye for x in self.looks],
                 Rn=[np.ravel(x.Rn) for x in self.looks], yaw=seen[:, 0], pitch=seen[:, 1], head=[x.head for x in self.looks],
                 target=self.targets[k], want=want, k=k, off_deg=off, t=time.time())
        self.done.append(self.todo.pop(0))
        self.last, self.problem = f, ""
        beep("done" if self.todo else "end")

    def back(self):
        """바로 전 것을 지우고 다시 한다 (한 번만 뒤로 갈 수 있다)."""
        if not self.busy and self.last is not None:
            self.last.unlink(missing_ok=True)
            self.todo.insert(0, self.done.pop())
            self.last, self.problem = None, ""

    def finish(self, **info):
        """round.json이 있는 바퀴만 끝난 것이다."""
        off = [float(np.load(f)["off_deg"]) for f in self.folder.glob("look_*.npz")]
        (self.folder / "round.json").write_text(json.dumps(dict(info, looks=len(self.done), off_deg_median=float(np.median(off))), ensure_ascii=False, indent=1))


def faces(f):
    """파일 하나에 든 얼굴 사진들"""
    d = np.load(f)
    return [cv2.imdecode(b, cv2.IMREAD_COLOR) for b in np.split(d["faces"], np.cumsum(d["sizes"])[:-1])]


def finished(data):
    return sorted(data.glob("*/round.json"))


def status(data) -> str:
    done, looks = finished(data), len(list(data.glob("*/look_*.npz")))
    size = sum(f.stat().st_size for f in data.glob("*/*")) / 1e6
    out = [f"{len(ROUNDS)}바퀴 중 {len(done)}바퀴 끝, {looks}곳, {size:.0f}MB: {data}"]
    for f in done:
        d = json.loads(f.read_text())
        out.append(f"  {f.parent.name}: {d['place']} / {d['how']}, {d['looks']}곳, 지금 보정의 오차 보통 {d['off_deg_median']:.1f}도")
    return "\n".join(out)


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
    put(img, 60, 880, "얼굴 사진은 이 PC의 시선 자료 폴더(data/gaze_train)에만 저장됩니다", 22, (130, 130, 130))
    return img


def run(store, tracker, maps):
    """창. tracker: WebcamGaze (read, face, scale)"""
    dots, problem = table_points(maps.table_img, maps.picture_box, maps.table_box)
    if problem:
        raise SystemExit(problem)
    stickers, data, user = find_stickers(maps.wall_img, maps.wall_box, maps.wall_x), store.training, store.user()
    f = store.latest_calibration(user)
    zero = Zero.load(store, f, maps.hfov) if f else None

    def way(Rn, yaw, pitch):
        cam = Rn.T @ vec(yaw, pitch)
        return apply(zero.model, cam) if zero else maps.T_base_webcam[:3, :3] @ cam
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1290, 960)
    cv2.setWindowTitle(WIN, "학습 자료 모으기")
    clicks = []
    cv2.setMouseCallback(WIN, lambda e, *_: clicks.append(1) if e == cv2.EVENT_LBUTTONDOWN else None)
    c, shown, seen, wait = None, None, 0.0, 0.0
    try:
        while True:
            now = time.time()
            frame, look = tracker.read(now)
            if frame is None:
                time.sleep(0.01)
            seen = now if look is not None else seen
            here = now - seen < 0.5
            if c is not None:
                if look is not None:
                    c.add(look, tracker.face, now)
                c.step(now)
                if not c.todo:
                    place, how = ROUNDS[min(len(finished(data)), len(ROUNDS) - 1)]
                    c.finish(user=user, place=place, how=how, session=maps.session, T_base_webcam=maps.T_base_webcam.tolist(), face_scale=tracker.scale,
                             hfov=maps.hfov, calibration=f.name if f else None)
                    c, shown, wait = None, None, now + 1.0             # 한 번 더 눌린 키가 다음 바퀴를 시작하지 않게
            state = (len(finished(data)), here) if c is None else (c.todo[0], c.busy, here, c.problem, len(c.done))
            if state != shown:
                shown = state
                cv2.imshow(WIN, draw_intro(state[0], here) if c is None else
                           draw_look_here(c.todo[0], c.done, dots, stickers, maps.picture_box, busy=c.busy, face=here, problem=c.problem))
            key = cv2.waitKeyEx(1)
            press = key != -1 and key & 0xFF in (32, 13, 10) or bool(clicks)
            clicks.clear()
            if key & 0xFF == 27 and key != -1:
                return
            if press and c is not None:
                c.press(now)
            elif press and here and now > wait:
                folder = data / time.strftime("%Y%m%d_%H%M%S")
                folder.mkdir(parents=True)
                c = Round(dots, stickers, maps.table_z, maps.T_base_webcam, way, folder)
            elif c is not None and key != -1 and key & 0xFF in (8, ord("b"), ord("B")):
                c.back()
    finally:
        cv2.destroyAllWindows()
        for d in data.glob("*"):                        # 한 곳도 보지 않고 그만둔 바퀴
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--webcam", default="auto")
    args = ap.parse_args()
    try:
        store = DataStore(args.data_dir)
        if not args.status:
            from .gaze_model import WebcamGaze
            maps = store.maps()
            if table_points(maps.table_img, maps.picture_box, maps.table_box)[1]:
                raise RuntimeError(table_points(maps.table_img, maps.picture_box, maps.table_box)[1])
            tracker = WebcamGaze(store, maps, args.webcam)
            try:
                run(store, tracker, maps)
            finally:
                tracker.close()
    except (FileNotFoundError, RuntimeError) as e:
        raise SystemExit(str(e)) from e
    except KeyboardInterrupt:
        pass
    print(status(store.training))


if __name__ == "__main__":
    main()
