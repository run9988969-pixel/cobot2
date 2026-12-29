"""Gaze zero with the robot's own camera: the user looks into the lens at four places. Nothing is needed on the table, because
the robot always knows where its lens is. The method is the one of gaze_test (calib.py, follow_surface.py), 2026-12-29:

 1. lens looks (webcam gaze direction, true direction eye -> lens) give the rotation from webcam to robot directions
 2. people look at a lens 1..3 deg differently than at real things: this SHIFT per person is known from earlier and added
 3. places confirmed later ("맞나요?" -> yes) are added as further looks, so it gets better while it is used

Its 45 looks of 2026-12-29, predicted from the four lens looks and the shift of the day before: median 1.9 deg, 90 % 4.3 deg;
with confirmed places added 1.9 / 3.5; on the table side alone 0.8 deg (13 looks).
Only numbers are kept. The robot is moved by robot_look.py (checks, stop), started by gaze_live.py.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

import gaze_objects as go
import person
from ktext import put

SHIFTS = Path(__file__).resolve().parent.parent / "results" / "gaze_shift.json"      # per person: not in the repository
POSES = [("left_bottom", "왼쪽 아래"), ("right_bottom", "오른쪽 아래"), ("right_high", "오른쪽 위"), ("left_high", "왼쪽 위")]
LOOKS = SHIFTS.with_name("gaze_zero_looks.jsonl")          # every lens look, also of a calibration that failed (numbers only, per person)
SOFT = 100.0             # how carefully the stretch is used (larger = weaker)
ENOUGH = 8               # real places needed before a stretch is tried
LENS = 0.1               # weight of a lens look while the shift is unknown (a real place: 1)
LENS_ODD = 3.0           # one lens look this far off the others: looked somewhere else (deg)
WORST = 3.0              # mean error of a usable calibration (deg)
LEARN_MAX = 6.0          # a confirmed place further off than this is not used: probably looked elsewhere (deg)
SHIFT_LEAST = 6          # confirmed places needed to work out the shift of a new person
KEEP = 40                # newest confirmed places that are used


# ----------------------------------------------------------------- method ---
def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def to_angles(v):
    """Robot-frame direction -> sideways, up (deg)."""
    return np.degrees([np.arctan2(v[0], v[1]), np.arctan2(v[2], np.hypot(v[0], v[1]))])


def to_way(a):
    s, u = np.radians(a)
    return np.array([np.sin(s) * np.cos(u), np.cos(s) * np.cos(u), np.sin(u)])


def solve(ways, truth, weights, stretch):
    """Rotation, and with stretch a little scaling sideways and up."""
    ways, truth, weights = np.asarray(ways), np.asarray(truth), np.asarray(weights, float)
    u, _, vt = np.linalg.svd((truth * weights[:, None]).T @ ways)
    turn = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    seen = np.array([to_angles(turn @ w) for w in ways])
    middle, more = np.average(seen, axis=0, weights=weights), np.zeros((3, 2))
    if stretch:
        A = np.c_[np.ones(len(seen)), seen - middle]
        left, heavy = np.array([to_angles(t) for t in truth]) - seen, (A * weights[:, None]).T
        more = np.linalg.solve(heavy @ A + np.diag([1e-6, SOFT, SOFT]), heavy @ left)
    return dict(turn=turn.tolist(), middle=middle.tolist(), more=more.tolist())


def apply(model, way):
    """Webcam-frame gaze direction -> robot-frame direction."""
    a = to_angles(np.array(model["turn"]) @ np.asarray(way))
    return to_way(a + np.r_[1, a - model["middle"]] @ np.array(model["more"]))


def left_out(ways, truth, weights, stretch):
    """Error (deg) of every look, predicted from the others."""
    return [go.angle(apply(solve(np.delete(ways, i, 0), np.delete(truth, i, 0), np.delete(weights, i), stretch), ways[i]), truth[i])
            for i in range(len(ways))]


def fit(ways, truth, lens, shift=None):
    """(model, error of every look)"""
    ways, truth, lens = np.asarray(ways), np.asarray(truth), np.asarray(lens, bool)
    if shift is not None:
        truth = np.array([to_way(to_angles(t) + shift) if at else t for t, at in zip(truth, lens)])
        w = np.ones(len(lens))
        return solve(ways, truth, w, False), left_out(ways, truth, w, False)
    w = np.where(lens, LENS, 1.0)
    stretch, errors = False, left_out(ways, truth, w, False)
    if (~lens).sum() >= ENOUGH:
        other = left_out(ways, truth, w, True)
        if np.average(other, weights=w) < np.average(errors, weights=w):
            stretch, errors = True, other
    return solve(ways, truth, w, stretch), errors


def measure_shift(ways, truth, lens):
    """How far looks at real places are off when only the lens looks are used (sideways, up; deg)."""
    ways, truth, lens = np.asarray(ways), np.asarray(truth), np.asarray(lens, bool)
    m = solve(ways[lens], truth[lens], np.ones(lens.sum()), False)
    return np.mean([to_angles(t) - to_angles(apply(m, w)) for w, t in zip(ways[~lens], truth[~lens])], axis=0)


# ------------------------------------------------------------------ state ---
def shifts():
    return json.loads(SHIFTS.read_text()) if SHIFTS.exists() else {}


class Zero:
    """The calibration in use, and what it learns from confirmed places."""

    def __init__(self, user, session, hfov):
        self.user, self.session, self.hfov = user, session, hfov
        old = next((v for k, v in sorted(shifts().items(), reverse=True) if person.fits(k, user)), None)       # with the same glasses first
        self.shift = old["shift"] if old and abs(old["hfov"] - hfov) < 1.0 else None      # another field of view: other angles
        self.names, self.ways, self.truth, self.lens = [], [], [], []
        self.model, self.errors, self.file = None, [], None

    @classmethod
    def load(cls, f, hfov):
        d = json.loads(Path(f).read_text())
        z = cls(d["user"], d["session"], hfov)
        z.names, z.ways, z.truth, z.lens, z.file = d["names"], d["ways"], d["truth"], d["lens"], Path(f)
        z.shift = d["shift"]
        z.refit()
        return z

    def add(self, name, way, truth, lens):
        self.names.append(name)
        self.ways.append(unit(way).tolist())
        self.truth.append(unit(truth).tolist())
        self.lens.append(bool(lens))

    def refit(self):
        self.model, self.errors = fit(self.ways, self.truth, self.lens, self.shift)

    def odd(self):
        """Number of the lens look that does not fit the others, or None."""
        i = [k for k, at in enumerate(self.lens) if at]
        e = left_out(np.array(self.ways)[i], np.array(self.truth)[i], np.ones(len(i)), False)
        return i[int(np.argmax(e))] if max(e) > LENS_ODD else None

    def learn(self, sample, point):
        """A confirmed place: sample = the logged look (gaze_live.py). Returns its error before learning (deg) and whether it is used."""
        way = np.array(sample["Rn"]).reshape(3, 3).T @ go.vec(sample["yaw"], sample["pitch"])
        true = np.asarray(point, float) - np.array(sample["eye"])
        off = go.angle(apply(self.model, way), true)
        if off > LEARN_MAX:
            return off, False
        self.add("confirmed", way, true, False)
        real = [i for i, at in enumerate(self.lens) if not at]
        if len(real) > KEEP:
            for x in (self.names, self.ways, self.truth, self.lens):
                del x[real[0]]
        if self.shift is None and len(real) >= SHIFT_LEAST:                                # a new person: known from now on
            self.shift = np.round(measure_shift(self.ways, self.truth, self.lens), 2).tolist()
            SHIFTS.parent.mkdir(exist_ok=True)
            SHIFTS.write_text(json.dumps({**shifts(), self.user: dict(shift=self.shift, hfov=round(self.hfov, 2), looks=len(real),
                                                                    time=time.strftime("%Y-%m-%d %H:%M"))}, indent=1) + "\n")
        self.refit()
        self.save()
        return off, True

    def save(self):
        if self.file is None:
            go.RESULTS.mkdir(parents=True, exist_ok=True)
            self.file = go.RESULTS / (time.strftime("%Y%m%d_%H%M%S") + ".json")
        d = dict(kind="lens", user=self.user, session=self.session, shift=self.shift, names=self.names, ways=self.ways, truth=self.truth, lens=self.lens,
                 result=dict(model=self.model, bias_yaw_deg=0.0, bias_pitch_deg=0.0, deg_mean=float(np.mean(self.errors)),
                             deg_max=float(np.max(self.errors)), errors=np.round(self.errors, 2).tolist()))
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(self.file)


# ----------------------------------------------------------------- window ---
class LensLooks:
    """The robot shows its lens at four places, the user looks into it. step() once per frame; over = finished, answer = Zero or None."""
    WIN = "gaze zero"
    WAIT, COLLECT, MIN, JITTER = 0.5, 2.0, 12, 1.8        # s after the key, s of samples, samples needed, deg

    def __init__(self, robot, zero, in_words):
        self.robot, self.zero, self.words = robot, zero, in_words
        self.todo, self.looks, self.redone = [n for n, _ in POSES], {}, 0
        self.phase, self.note, self.t0, self.log, self.heads = "start", "", time.time(), [], []
        self.over, self.answer, self.shown, self.each = False, None, None, ""
        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN, 1200, 700)
        cv2.setWindowTitle(self.WIN, "시선 보정: 로봇 카메라 렌즈 보기")

    def _to(self, phase, note=""):
        self.phase, self.note, self.t0 = phase, note, time.time()

    def _go(self):
        self._to("go")
        self.robot.send(cmd="lens", name=self.todo[0])

    def _leave(self, note=""):
        """Bring the robot back to where it started, then end."""
        if self.robot.away:
            self._to("back", note)
            self.robot.send(cmd="back")
        else:
            self.over = True

    def taking(self, now):
        return self.phase == "record" and now - self.t0 >= self.WAIT

    def _note(self, **d):
        """Kept on disk: without it nobody can tell afterwards why a calibration did not fit."""
        try:
            with LOOKS.open("a") as f:
                f.write(json.dumps(dict(t=round(time.time(), 1), user=self.zero.user, session=self.zero.session, **d),
                                   default=lambda a: np.round(a, 5).tolist()) + "\n")
        except OSError as e:
            print(f"(look not logged: {e})", flush=True)

    def add(self, eye, Rn, yaw, pitch):
        self.heads.append(np.asarray(Rn, float))
        self.log.append((np.asarray(Rn).T @ go.vec(yaw, pitch), np.asarray(eye, float)))

    def step(self, now, key, face):
        r, old = self.robot, now - self.t0 > 0.7           # not the key that ended the phase before
        space, esc = key in (32, 13, 10) and old, key in (27, ord("q"), ord("Q")) and old
        if self.phase in ("go", "back"):
            if key != -1 and (r.state == "moving" or r.state == "planning" and key == 27):
                r.stop()
            elif self.phase == "go" and r.state == "arrived":
                go.beep("row")
                self._to("look")
            elif self.phase == "back" and r.state == "back":
                self.over = True
            elif r.state == "off":
                self.answer = None if self.phase == "go" else self.answer
                self._to("end", "로봇 프로그램이 끝났습니다")
            elif r.state == "failed":
                self._to("stopped" if self.phase == "go" else "far", self.words(r.d.get("why", "")))
        elif self.phase == "start":
            if r.state in ("off", "failed"):
                self._to("end", self.words(r.d.get("why", "로봇 프로그램이 끝났습니다")))
            elif esc:
                self.over = True
            elif space and r.state in ("ready", "back", "arrived"):
                self._go()
        elif self.phase == "stopped":                     # moves on only when told so
            if space and now - self.t0 > 1.5:
                self._go()
            elif esc:
                self._to("far", "보정을 그만둡니다")
        elif self.phase == "far":                         # stands somewhere on the way
            if space and now - self.t0 > 1.5:
                self._leave()
            elif esc:
                self.over = True
        elif self.phase == "look":
            if space and face:
                self.log, self.heads = [], []
                self._to("record")
            elif esc:
                self._leave()
        elif self.phase == "record":
            if now - self.t0 > self.WAIT + self.COLLECT:
                self._record(r)
        elif self.phase == "next":
            if space:
                self._go()
            elif key in (ord("b"), ord("B")) and old:
                self._to("look")                          # the arm still stands there: look once more
                self.todo.insert(0, self.last)
            elif esc:
                self._leave()
        elif self.phase == "bad":
            if space:
                self.todo, self.looks, self.redone = [n for n, _ in POSES], {}, 0
                self._go()
            elif esc:
                self._leave()
        elif self.phase == "end":
            self.over = key != -1 and old
        if self.over:
            cv2.destroyWindow(self.WIN)
            return
        state = (self.phase, self.note, r.state, face, tuple(self.todo))
        if state != self.shown:
            self.shown = state
            cv2.imshow(self.WIN, self.draw(face))

    def _record(self, r):
        if len(self.log) < self.MIN:
            return self._to("look", "얼굴이 웹캠에 잘 안 보였습니다. 다시 봐 주세요")
        W = np.array([w for w, _ in self.log])
        way = unit(np.median(W, axis=0))
        if np.degrees(np.sqrt(np.mean([np.radians(go.angle(w, way)) ** 2 for w in W]))) > self.JITTER:
            return self._to("look", "눈이 움직였습니다. 렌즈를 다시 봐 주세요")
        eye = np.median([e for _, e in self.log], axis=0)
        self._note(place=self.todo[0], way=way, eye=eye, lens=r.d["lens"], samples=len(W), head=np.median(self.heads, axis=0),
                   shake=float(np.median([go.angle(w, way) for w in W])))
        self.last = self.todo.pop(0)
        self.looks[self.last] = (way, np.array(r.d["lens"]) - eye)
        go.beep("next" if self.todo else "end")
        if self.todo:
            return self._to("next")
        z = self.zero
        z.names, z.ways, z.truth, z.lens = [], [], [], []
        for n, (w, t) in self.looks.items():
            z.add(n, w, t, True)
        z.refit()
        i = z.odd()
        each = left_out(np.array(z.ways), np.array(z.truth), np.ones(len(z.ways)), False)
        self._note(result=dict(zip(z.names, np.round(each, 2).tolist())), used=dict(zip(z.names, np.round(z.errors, 2).tolist())), shift=z.shift)
        names = dict(POSES)
        self.each = "자리별 오차:  " + ",  ".join(f"{names[n]} {e:.1f}도" for n, e in zip(z.names, each))
        print("lens looks, error of each from the others (deg):", dict(zip(z.names, np.round(each, 1).tolist())), flush=True)
        if i is not None and self.redone < 2:             # one look somewhere else: only that place again
            self.redone += 1
            self.todo = [z.names[i]]
            return self._to("next", "이곳만 다른 곳들과 맞지 않습니다. 한 번 더 봐 주세요")
        if np.mean(z.errors) > WORST:
            return self._to("bad", f"오차가 평균 {np.mean(z.errors):.1f}도로 큽니다")
        z.save()
        self.answer = z
        self._leave(f"보정했습니다 (오차 평균 {np.mean(z.errors):.1f}도)")

    def draw(self, face):
        img = np.full((700, 1200, 3), 255, np.uint8)
        blue, orange, red, green = (150, 90, 30), (0, 90, 200), (0, 0, 190), (40, 130, 40)
        name = dict(POSES).get(self.todo[0] if self.todo else "", "")
        moving = "아무 키나 누르면 바로 멈춥니다. 비상정지를 손에 들고 계세요"
        a, b, col = {
            "start": (("스페이스 = 시작 (로봇이 움직입니다)", "비상정지를 손에 들고, 웹캠 앞 평소 자리에 서세요     Esc = 취소", blue) if self.robot.state != "starting"
                      else ("로봇을 준비하는 중입니다", "잠깐 기다리세요     Esc = 취소", blue)),
            "go": ("로봇이 움직입니다!" if self.robot.state == "moving" else "안전한 길을 계산하는 중입니다" if self.robot.state == "planning" else "도착했습니다. 잠깐만요",
                   moving if self.robot.state == "moving" else "키를 누르지 말고 기다리세요     Esc = 취소", orange),
            "back": ("로봇이 원래 자리로 돌아갑니다", moving, orange),
            "look": ("화면 말고, 로봇 카메라 렌즈를 보면서 스페이스", "소리가 날 때까지 2초쯤 계속 봅니다     Esc = 그만하기", blue),
            "record": ("기록 중! 렌즈를 계속 보세요", "", red),
            "next": (f"스페이스 = 다음 자리로 ({name}).  로봇이 움직입니다", "B = 방금 것 다시 보기     Esc = 그만하기", blue),
            "bad": ("보정하지 못했습니다", "스페이스 = 처음부터 다시 (로봇이 움직입니다)     Esc = 그만하기", red),
            "stopped": ("로봇을 멈췄습니다", "스페이스 = 이어서 하기 (로봇이 움직입니다)     Esc = 그만하기", red),
            "far": ("로봇이 원래 자리가 아닙니다", "스페이스 = 원래 자리로 (로봇이 움직입니다)     Esc = 그대로 두기", red),
            "end": ("시선 보정을 할 수 없습니다" if self.answer is None else "보정은 저장했습니다", "아무 키나 누르세요", red)}[self.phase]
        img[:120] = col
        put(img, 24, 14, a, 38, (255, 255, 255))
        put(img, 24, 74, b, 23, (255, 255, 255))
        if self.note:
            put(img, 24, 140, self.note, 26, green if self.answer else red)
        # what to do, as a list: no circles here, they look like something to look at
        grey, dark = (165, 165, 165), (50, 50, 50)
        at = {"start": 0, "next": 0, "go": 0, "look": 1, "record": 2}.get(self.phase, -1)
        done = sum(n in self.looks and n not in self.todo for n, _ in POSES)
        if at >= 0:
            put(img, 40, 190, f"네 번 중 {min(done + 1, 4)}번째", 34, dark)
            for k, t in enumerate(("스페이스를 누르면 로봇이 카메라를 옮기고 멈춥니다", "화면 말고 로봇 손목의 카메라 렌즈를 보면서 스페이스", "소리가 날 때까지 2초쯤 렌즈를 계속 봅니다")):
                y = 262 + 62 * k
                if k == at:
                    cv2.rectangle(img, (28, y - 10), (790, y + 44), (225, 240, 255), -1)
                put(img, 44, y, f"{k + 1}. {t}", 27, orange if k == at else grey)
            # an eye that looks at the camera on the robot's hand
            cv2.rectangle(img, (850, 200), (1150, 270), (90, 90, 90), -1)
            for x, r in ((880, 13), (950, 9), (1050, 13), (1108, 15)):
                cv2.circle(img, (x, 235), r, (30, 30, 30), -1, cv2.LINE_AA)
            cv2.circle(img, (1108, 235), 24, orange, 4, cv2.LINE_AA)
            put(img, 850, 160, "맨 끝 렌즈 (둘이 붙은 쪽)", 24, dark)      # the colour lens of the D435i: T_tcp_camera is its place
            cv2.ellipse(img, (1000, 440), (62, 32), 0, 0, 360, dark, 4, cv2.LINE_AA)
            cv2.circle(img, (1004, 434), 17, dark, -1, cv2.LINE_AA)
            cv2.arrowedLine(img, (1014, 398), (1096, 266), orange, 4, cv2.LINE_AA, tipLength=0.14)
            put(img, 950, 482, "내 눈 (고개는 편하게)", 22, dark)
        put(img, 40, 530, "진행", 22, grey)
        for k, (n, w) in enumerate(POSES):
            ok, x = n in self.looks and n not in self.todo, 110 + 190 * k
            cv2.rectangle(img, (x, 524), (x + 176, 564), green if ok else orange if self.todo and n == self.todo[0] else (215, 215, 215), -1 if ok else 3)
            put(img, x + 12, 531, w + (" 끝" if ok else ""), 21, (255, 255, 255) if ok else dark)
        put(img, 40, 578, "로봇 카메라가 멈추는 자리입니다. 화면에서 볼 곳이 아닙니다", 20, grey)
        if self.each:
            put(img, 40, 616, self.each, 21, dark)
        if not face:
            put(img, 24, 650, "얼굴이 안 보입니다. 웹캠 앞에 서 주세요", 26, red)
        return img
