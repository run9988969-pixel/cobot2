"""Space in gaze_live.py: which place is the user looking at? The places near the gaze (objects) are
numbered on a picture, the user confirms one. With --robot the wrist camera goes there first and the picture is its photo;
without it the picture is a cut-out of the scan. A confirmed place is published on /gaze/confirmed and logged in
results/gaze_confirmed.jsonl (numbers only) together with the uncorrected gaze, so it can serve as calibration data later."""
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import gaze_objects as go
import gaze_sam
import moves
from ktext import put

HERE = Path(__file__).resolve().parent
SIDE = {"아래": "table", "옆 벽": "wall", "앞 서랍": "drawer"}      # moves.VIEWS -> name of the surface in the logs and topics
ARROWS = {65361: "left", 65362: "up", 65363: "right", 65364: "down"}
CUT_TRIES = 2                               # shifts to get a thing cut by the picture's edge whole
LOG = HERE.parent / "results" / "gaze_confirmed.jsonl"
NEAR = {"table": 90.0, "wall": 300.0, "drawer": 0.0}      # a place further than this from the gaze point is not offered (mm); the wall is less exact
SIZE = 900                                  # picture height on the screen (px)
THINGS = [(80, 220, 80), (255, 160, 60), (90, 120, 255), (230, 90, 230), (60, 220, 230),
          (200, 200, 90), (120, 200, 255), (180, 130, 255), (160, 230, 160)]      # things on the photo, as in gaze_test/objects.py
YELLOW, ORANGE = (0, 220, 255), (90, 200, 255)      # the thing chosen; the text (BGR)
COLORS = [(0, 0, 235), (0, 150, 0), (200, 90, 0), (170, 0, 170), (0, 120, 200)]
WHY = [("moved from outside", "다른 곳(조그 창, HMI, 펜던트)에서 로봇을 움직여서 멈췄습니다"), ("short of the target", "이동 중에 멈췄습니다(조그 창이나 펜던트의 정지)"),
       ("differ by", "펜던트의 TCP 길이가 달라졌습니다"), ("robot_description", "로봇 모델 정보를 받지 못했습니다. 브링업을 확인하세요"), ("way there", "가는 길에 로봇 팔이 웹캠, 벽, 테이블이나 사람 쪽에 너무 가까워집니다"),
       ("near the way", "가는 길 가까이에 물건이 보입니다"), ("unknown pose", "로봇이 모르는 자세에 있습니다. 조그 창이나 펜던트로 준비자세에 보낸 뒤 다시 하세요"),
       ("too low on the way", "가는 길에 그리퍼가 너무 낮아집니다"),
       ("STOP COMMAND FAILED", "정지 명령 실패! 비상정지를 누르세요!"), ("stopped by hand", "멈췄습니다"), ("force changed", "무언가에 닿아 멈췄습니다"),
       ("no camera picture", "카메라 영상이 없습니다"), ("another robot program", "로봇을 직접 움직이는 다른 프로그램이 켜져 있습니다"),
       ("task executor is busy", "HMI(작업 실행기)가 로봇을 쓰는 중입니다. 그 작업이 끝난 뒤 다시 하세요"),
       ("holds an object", "그리퍼가 물건을 잡고 있습니다. 물건을 내려놓은 뒤 다시 하세요"),
       ("ended the move", "작업 실행기가 이동을 끝냈습니다(HMI 정지 또는 오류)"),
       ("did not confirm the stop", "정지를 확인하지 못했습니다. 비상정지를 누르세요!"),
       ("cobot2_msgs is missing", "팀 메시지(cobot2_msgs)를 찾지 못했습니다. ~/co_op_2_ws/cobot2를 빌드하세요"),
       ("two task executors", "작업 실행기가 두 개 켜져 있습니다. 하나만 남기세요"),
       ("task executor", "작업 실행기가 응답하지 않습니다. HMI 쪽을 다시 켜거나 모두 끄세요"),
       ("not in autonomous", "펜던트를 자동(Auto) 모드로 바꾸세요"), ("not standby", "로봇이 대기 상태가 아닙니다. 펜던트를 확인하세요"),
       ("active TCP", "펜던트의 TCP를 GripperDA_v2로 바꾸세요"), ("service missing", "로봇 브링업이 꺼져 있습니다"), ("did not answer", "로봇이 응답하지 않습니다")]


def in_words(why):
    return next((k for w, k in WHY if w in why), why)


class RobotLook:
    """robot_look.py as a child process. state: starting, ready, planning, moving, arrived, failed, back, home, off
    away: it does not stand in the waiting pose"""

    def __init__(self):
        cmd = ("source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash && "
               # the team's messages, to share the robot with their task executor (HMI)
               "{ [ ! -f ~/co_op_2_ws/cobot2/install/setup.bash ] || source ~/co_op_2_ws/cobot2/install/setup.bash; } && "
               f"exec /usr/bin/python3 {HERE / 'robot_look.py'}")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
        # own group: Ctrl+C in the terminal ends gaze_live, whose closing pipe then stops the robot in an orderly way
        self.p = subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, start_new_session=True)
        self.state, self.d, self.t, self.away = "starting", {}, time.time(), False      # away: stands somewhere else than at its start
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            text = str({k: v for k, v in d.items() if k not in ("K", "T_base_camera")})
            print("robot:", text, flush=True)
            with LOG.with_name("robot_look_log.txt").open("a") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + text + "\n")
            self.away = d.get("away", self.away)
            self.d, self.t, self.state = d, time.time(), d["state"]
        self.state = "off"

    def busy(self):
        return self.state in ("starting", "planning", "moving", "settling")

    def send(self, **c):
        try:
            self.state, self.t = "planning", time.time()
            with LOG.with_name("robot_look_log.txt").open("a") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + f"asked: {c}\n")
            self.p.stdin.write(json.dumps(c, default=float) + "\n")
            self.p.stdin.flush()
        except OSError:
            self.state = "off"

    def stop(self):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGINT)

    def close(self):
        try:
            self.p.stdin.close()                          # robot_look.py stops the robot and ends
            self.p.wait(timeout=8)
        except (OSError, subprocess.TimeoutExpired):
            print("robot_look.py did not end: if the robot still moves, PRESS THE EMERGENCY STOP")


def places(o, g, surface, point, objs, stickers, table_z):
    """Known places near the gaze, nearest first: [dict(kind, name, point)]. The gaze point itself comes last."""
    out = []
    for x in objs if surface == "table" else []:
        c = np.array([x["x"], x["y"], table_z + x["height"] / 2])
        out.append((max(0.0, np.linalg.norm(c[:2] - point[:2]) - max(x["size"]) / 2), go.angle(g, c - o) - 2.0,
                    dict(kind="object", name=f"물체 {x['id']}번", point=c, id=x["id"])))
    if surface == "wall":
        for s in stickers:
            c = np.array(s["pos"], float)
            out.append((np.linalg.norm(c - point), go.angle(g, c - o), dict(kind="sticker", name=s["words"], point=c)))
    out = [q for d, _, q in sorted(out, key=lambda x: x[1]) if d < NEAR[surface]][:4]
    return out + [dict(kind="point", name="시선이 닿은 곳", point=np.asarray(point, float))]


class MapView:
    """Cut-out of the scan picture around the place."""

    def __init__(self, img, surface, center, box, mm=560.0):
        # box: table x0, y1 / wall y1, z1 of the picture's top left corner; 1 px = 1 mm
        self.surface, self.box, self.z0 = surface, box, center
        self.k = SIZE / mm
        a, b = self._mm(center)
        self.u0, self.v0 = a - mm * 2 / 3, b - mm / 2
        M = np.array([[self.k, 0, -self.u0 * self.k], [0, self.k, -self.v0 * self.k]])
        self.img = cv2.warpAffine(img, M, (SIZE * 4 // 3, SIZE), borderValue=(40, 40, 40))

    def _mm(self, p):
        return (p[0] - self.box[0], self.box[1] - p[1]) if self.surface == "table" else (self.box[0] - p[1], self.box[1] - p[2])

    def px(self, p):
        a, b = self._mm(p)
        return (a - self.u0) * self.k, (b - self.v0) * self.k

    def place(self, u, v):
        a, b = u / self.k + self.u0, v / self.k + self.v0
        return np.array([self.box[0] + a, self.box[1] - b, self.z0[2]] if self.surface == "table" else [self.z0[0], self.box[0] - a, self.box[1] - b])


def k_arrow(key):
    return ARROWS.get(key & 0xFFFF) if key != -1 else None


class PhotoView:
    """The wrist camera's photo, turned upright."""

    def __init__(self, d, surface):
        img = cv2.imread(d["picture"])
        self.depth = cv2.imread(d["depth"], cv2.IMREAD_UNCHANGED).astype(float)       # mm
        self.K, T = np.array(d["K"]).reshape(3, 3), np.array(d["T_base_camera"])
        up = np.array([0, 1.0, 0]) if surface == "table" else np.array([0, 0, 1.0])      # as on the maps: +Z / +Y is up
        side = T[:3, :3].T @ up
        turn = int(np.argmax([-side[1], side[0], side[1], -side[0]]))                    # quarter turns to the left
        self.T, self.turn = T, turn
        self.H, self.W = img.shape[:2]
        self.img = np.ascontiguousarray(np.rot90(img, turn))
        self.k = 1.0 if turn % 2 == 0 else SIZE / self.img.shape[0]      # the photo as it is, as in gaze_test
        self.img = cv2.resize(self.img, None, fx=self.k, fy=self.k)
        self.pad = max(0, (SIZE * 4 // 3 - self.img.shape[1]) // 2)      # a portrait photo: room for the text above it
        self.img = cv2.copyMakeBorder(self.img, 0, 0, self.pad, self.pad, cv2.BORDER_CONSTANT, value=(40, 40, 40))

    def seen(self, u, v):
        """A pixel of the photo -> pixel of the upright picture on the screen."""
        a, b = {0: (u, v), 1: (v, self.W - 1 - u), 2: (self.W - 1 - u, self.H - 1 - v), 3: (self.H - 1 - v, u)}[self.turn]
        return a * self.k + self.pad, b * self.k

    def way(self, to):
        """An arrow on the upright picture -> the same direction in the camera's own picture."""
        names = ["up", "right", "down", "left"]
        return names[(names.index(to) + self.turn) % 4]

    def raw(self, p):
        q = self.T[:3, :3].T @ (np.asarray(p, float) - self.T[:3, 3])
        q = self.K @ q
        return q[0] / q[2], q[1] / q[2]

    def px(self, p):
        return self.seen(*self.raw(p))

    def place(self, a, b):
        """The place under a click, by its measured depth (as spot_at() of gaze_test); None = no depth there."""
        a, b = (a - self.pad) / self.k, b / self.k
        u, v = {0: (a, b), 1: (self.W - 1 - b, a), 2: (self.W - 1 - a, self.H - 1 - b), 3: (b, self.H - 1 - a)}[self.turn]
        if not (0 <= u < self.W and 0 <= v < self.H):
            return None
        x, y = int(u), int(v)
        patch = self.depth[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        good = patch[patch > moves.OWN_HAND]
        if len(good) <= 10:
            return None
        far = float(np.median(good))
        return self.T[:3, :3] @ np.array([(u - self.K[0, 2]) / self.K[0, 0] * far, (v - self.K[1, 2]) / self.K[1, 1] * far, far]) + self.T[:3, 3]


class Confirm:
    """One question, from the space key to the answer. While the robot moves (quiet) there is no window of its own: the live view
    shows banner() and hands every key to step(). The window opens with the robot's new photo, or at once without a robot."""
    WIN = "confirm place"

    def __init__(self, surface, found, sample, picture, robot, gaze=None, home=None, sam=None):
        """picture(place) -> MapView. robot: RobotLook or None. gaze: (eye, direction) in the base frame, for the robot.
        home: no question, only bring the robot to the waiting pose ("back") or the home pose ("home").
        sam: gaze_sam.Sam, finds the things in the robot's photo."""
        self.sam = sam
        self.surface, self.found, self.sample, self.robot, self.gaze = surface, found, sample, robot, gaze
        self.sel, self.note, self.answer, self.over = 0, "", None, False
        self.view, self.shown, self.t0 = None, None, time.time()
        self.clicks, self.open, self.refused = [], False, ""       # refused: why the robot did not go; then nothing is asked
        self.phase, self.last, self.tries, self.whole = "ask", None, 0, None        # last: command to repeat; whole: the cut thing
        self.shifting = False                             # a small shift from the picture shown
        self.hit = None                                   # where the gaze meets the photo's depth
        if home:
            self._send("back", cmd=home)
        elif robot is not None:
            if robot.state in ("ready", "back", "failed", "arrived"):
                self._send("go", cmd="look", eye=list(map(float, gaze[0])), way=list(map(float, gaze[1])))
            else:
                self.over, self.refused = True, "로봇이 아직 준비되지 않았습니다. 잠시 뒤에 다시 누르세요"
        else:
            self.view = picture(found[0])

    def _send(self, phase, **c):
        self.phase, self.last, self.t0 = phase, c, time.time()
        self.robot.d = {}
        self.robot.send(**c)

    @property
    def quiet(self):
        return self.phase in ("go", "back", "stopped", "near", "end")

    def banner(self):
        """(text, BGR background) for the top line of the live view while quiet."""
        orange, red = (0, 90, 200), (0, 0, 190)
        if self.phase == "stopped":
            return "로봇을 멈췄습니다" + ("" if self.note == "멈췄습니다" else f": {self.note}") + ".   스페이스 = 대기 자세로 (로봇이 움직입니다)   Esc = 그대로 두기", red
        if self.phase == "near":
            return "가는 길 가까이에 물건이 보입니다.   길이 비었으면 스페이스 = 이동 (로봇이 움직입니다)   Esc = 그만두기", red
        if self.phase == "end":
            return f"{self.note}.   로봇 상태를 확인한 뒤 아무 키나 누르세요", red
        if self.robot.state == "failed":                  # the next step() says why
            return "로봇을 멈추는 중입니다", red
        side = self.robot.d.get("view")
        where = ("카메라를 조금 옮깁니다" if self.shifting else f"'{side}' 쪽을 보러 갑니다" if side else "보러 갑니다") if self.phase == "go" else \
            "준비자세로 갑니다" if self.last["cmd"] == "home" else "대기 자세로 돌아갑니다"
        return {"moving": f"로봇이 {where}!   아무 키나 누르면 바로 멈춥니다. 비상정지를 손에 드세요",
                "settling": "로봇이 도착했습니다. 키를 누르지 말고 잠깐 기다리세요"}.get(
                    self.robot.state, f"곧 로봇이 {where}. 비상정지를 손에 드세요   Esc = 취소"), orange

    def _show(self):
        if not self.open:
            self.open = True
            cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.WIN, 1280, 810)
            cv2.setWindowTitle(self.WIN, "여기가 맞나요?")
            cv2.setMouseCallback(self.WIN, lambda e, x, y, *_: self.clicks.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
        cv2.imshow(self.WIN, self.draw())

    def step(self, objs, key):
        """Call once per frame; self.over = done, self.answer = the confirmed place or None."""
        r = self.robot
        if self.phase in ("go", "back"):
            # before it moves only Esc cancels: a second, impatient space used to cancel the trip unnoticed (2026-12-28)
            held = self.shifting and k_arrow(key)         # an arrow key held down repeats itself: not a stop
            if key != -1 and not held and (r.state == "moving" or r.state == "planning" and key == 27):
                r.stop()
            elif self.phase == "go" and r.state == "arrived":
                self._arrived(r.d, objs)
            elif r.state in ("failed", "off"):
                why = in_words(r.d.get("why", "로봇 프로그램이 끝났습니다")) if r.state == "failed" else "로봇 프로그램이 끝났습니다"
                if r.state == "failed" and r.d.get("stopped"):
                    self.phase, self.t0, self.note = "stopped", time.time(), why
                elif r.state == "failed" and r.d.get("blocked"):
                    self.phase, self.t0 = "near", time.time()
                elif self.phase == "go":
                    self.over, self.refused = True, f"로봇이 가지 않았습니다: {why}"
                else:
                    self.phase, self.note = "end", f"{why}.  로봇이 돌아오지 못했습니다"
            elif self.phase == "back" and r.state in ("back", "home"):
                self.over = True
        elif self.phase == "sam":                         # the robot stands still, the photo is being separated into things
            a = self.sam.answer()
            if key == 27:
                self._leave()
            elif a is not None:
                self.phase, self.t0 = "ask", time.time()
                if isinstance(a, str):
                    self.note, self.whole = a, None
                else:
                    self._things(a)
        elif self.phase == "near":                        # a person looks whether the way is free
            if key == 32 and time.time() - self.t0 > 1.0:
                self._send("back" if self.last["cmd"] in ("back", "home") else "go", **dict(self.last, force=True))
            elif key == 27:
                self.over = True
        elif self.phase == "stopped":                     # it moves again only when told so, and not by the key that stopped it
            if key == 32 and time.time() - self.t0 > 1.5:
                self._send("back", cmd="back")
            elif key == 27 and time.time() - self.t0 > 0.7:
                self.over = True
        elif self.phase == "end":
            self.over = key != -1
        elif self.phase == "cut":                         # the thing chosen is cut by the picture's edge
            q = self.found[self.sel]
            if key == 32 and time.time() - self.t0 > 0.7:
                self.whole, self.tries = q, self.tries + 1
                self.shifting = True
                self._send("go", cmd="whole", spot=q["point"].tolist(), pixel=list(map(float, q["pixel"])), span=q["span"])
            elif key in (ord("s"), ord("S")):
                self.answer = q
                self._leave()
            elif key in (27, ord("n"), ord("N")):
                self.phase, self.t0 = "ask", time.time()
        else:
            if self.clicks:
                x, y = self.clicks[-1]
                y -= 90                                   # the text bar above the picture
                if 0 <= y < self.view.img.shape[0]:
                    p = self.view.place(x, y)
                    if p is None:
                        self.note = "깊이를 잴 수 없는 곳입니다. 바로 옆을 클릭하세요"
                    else:
                        q = dict(kind="point", name="클릭한 곳", point=p, measured=isinstance(self.view, PhotoView))
                        if isinstance(self.view, PhotoView):      # the things keep their numbers
                            self.found = [x for x in self.found if x["kind"] == "thing"] + [q]
                        else:
                            self.found[-1] = q
                        self.sel, self.note = len(self.found) - 1, ""
            q = self.found[self.sel]
            if ord("1") <= key < ord("1") + len(self.found):
                self.sel = key - ord("1")
            elif k_arrow(key) and isinstance(self.view, PhotoView):
                self.shifting = True
                self._send("go", cmd="jog", to=self.view.way(k_arrow(key)))
            elif key in (13, 10, 32, ord("y"), ord("Y")) and time.time() - self.t0 > 0.7:      # not the key that opened the question
                if q["point"] is None:
                    self.note = "고른 물건이 없습니다. 물건을 클릭하거나 방향키로 카메라를 옮기세요"
                elif q.get("cut") and self.tries < CUT_TRIES:
                    self.phase, self.t0 = "cut", time.time()
                else:
                    self.answer = q
                    self._leave()
            elif key in (27, ord("n"), ord("N"), ord("q")):
                self._leave()
        self.clicks.clear()
        if self.over or self.quiet:
            if self.open:
                self.open, self.shown = False, None
                cv2.destroyWindow(self.WIN)
        else:
            state = (self.phase, self.sel, self.note, r.state if r else "", str(self.found[-1]["point"]), id(self.view))
            if state != self.shown:
                self.shown = state
                self._show()

    def _arrived(self, d, objs):
        """The robot stands and has taken its photo: ask about that one."""
        self.phase, self.t0, self.note = "ask", time.time(), d.get("note") or ""
        self.surface, self.shifting = SIDE[d["view"]], False
        self.view, self.sel = PhotoView(d, self.surface), 0
        spot = d.get("gaze_spot")
        eye, way = map(np.asarray, self.gaze)
        self.hit = None if spot is None else np.array(spot, float)
        self.found = [dict(kind="none", name="물건 없음", point=None)]      # only things found by SAM 2 are offered, or a click
        if self.note and self.whole is not None:           # it could not go further: the old photo and thing are still right
            self.found, self.sel, self.tries, self.whole = [self.whole], 0, CUT_TRIES, None
        elif self.sam is not None:
            self.phase = "sam"
            self.sam.ask(picture=d["picture"], depth=d["depth"], K=d["K"], T=d["T_base_camera"], eye=eye.tolist(), way=way.tolist())

    table_z = 3.0                                         # set by gaze_live.py

    def _things(self, a):
        """The things SAM 2 found, nearest to the gaze first, numbered as in gaze_test."""
        def made(x):
            return dict(kind="thing", name=f"물건 {x['size'] / 10:.0f}cm" + (" (잘림)" if x["cut"] else ""), point=np.array(x["point"]), outline=x["outline"], rims=x["rims"], holes=x["holes"],
                        measured=True, moved=None, cut=x["cut"], pixel=x["pixel"], span=x["span"])
        if self.whole is not None:                         # photographed again: the same thing covers the place seen before
            at, self.whole = self.view.raw(self.whole["point"]), None
            same = [x for x in a if cv2.pointPolygonTest(np.array(x["outline"], np.int32), at, False) >= 0]
            if same:
                self.found = [made(min(same, key=lambda x: x["size"]))]
                self.sel, self.note = 0, "다시 찍었습니다. 이 물건이 맞나요?"
                return
            self.note = "다시 찍은 사진에서 같은 물건을 찾지 못했습니다. 물건을 클릭하세요"
        new = [made(x) for x in a[:gaze_sam.MOST]]
        self.found, self.sel = new or self.found, 0
        if not new and not self.note:
            self.note = "이 화면에서 물건을 찾지 못했습니다. 물건을 클릭하거나 방향키로 카메라를 옮기세요"

    def _leave(self):
        if self.robot is not None and self.robot.state in ("arrived", "failed"):
            self.shifting = False
            self._send("back", cmd="back")
        else:
            self.over = True

    def _photo(self):
        """The robot's photo as gaze_test shows it: every thing coloured with its number above, the chosen one with a yellow edge."""
        img = self.view.img.copy()
        def line(c):
            return np.array([self.view.seen(*p) for p in c], np.int32)
        for i, x in enumerate(self.found):
            if x["kind"] == "thing":
                m = cv2.drawContours(np.zeros(img.shape[:2], np.uint8), [line(c) for c in x["rims"]], -1, 1, -1)
                cv2.drawContours(m, [line(c) for c in x["holes"]], -1, 0, -1)
                x["m"] = m > 0
                img[x["m"]] = (img[x["m"]] * 0.6 + np.array(THINGS[i % len(THINGS)]) * 0.4).astype(np.uint8)
        for i, x in enumerate(self.found):
            if x["kind"] != "thing":
                continue
            u, v = map(int, self.view.seen(*x["pixel"]))
            if i == self.sel:
                edge = [line(c) for c in x["rims"]]
                cv2.drawContours(img, edge, -1, (0, 0, 0), 9, cv2.LINE_AA)
                cv2.drawContours(img, edge, -1, YELLOW, 5, cv2.LINE_AA)
                cv2.circle(img, (u, v), 9, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (u, v), 7, YELLOW, -1, cv2.LINE_AA)
            rows = np.nonzero(x.pop("m").any(axis=1))[0]
            at = (u - 9, int(rows[0]) - 10 if rows[0] > 40 else int(rows[-1]) + 34)
            cv2.putText(img, str(i + 1), at, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 7, cv2.LINE_AA)
            cv2.putText(img, str(i + 1), at, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        q = self.found[self.sel]
        marks = [(q["point"], (80, 220, 80), "real")] if q["kind"] == "point" else []
        if self.phase == "ask" and self.hit is not None and all(x["kind"] != "thing" for x in self.found):
            marks.insert(0, (self.hit, YELLOW, "gaze"))    # nothing found: show the gaze itself, to click beside it
        for p, color, name in marks:
            u, v = map(int, np.clip(self.view.px(p), -9999, 9999))
            cv2.drawMarker(img, (u, v), (0, 0, 0), cv2.MARKER_CROSS, 46, 6, cv2.LINE_AA)
            cv2.drawMarker(img, (u, v), color, cv2.MARKER_CROSS, 44, 2, cv2.LINE_AA)
            cv2.circle(img, (u, v), 7, color, -1, cv2.LINE_AA)
            cv2.putText(img, name, (u + 14, v - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, name, (u + 14, v - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        if self.phase == "sam":
            text = "물건을 나누는 중" + (" (약 3초)" if self.sam.ready else "  (SAM 2를 켜는 중)"), "이제 눈을 움직여도 됩니다     Esc = 취소"
        elif self.phase == "cut":
            text = "물건이 화면 끝에서 잘렸어요. 카메라를 옮겨 다시 찍을까요?", "스페이스 = 이동 (로봇이 움직임)   S = 그대로 두기 (위치를 보내지 않음)   Esc = 다시 고르기"
        else:
            first = self.note or ("클릭한 곳, 이거 맞나요?   Y 또는 스페이스 = 맞음" if q["kind"] == "point" else
                                  f"{self.sel + 1}번, 이거 맞나요?   Y 또는 스페이스 = 맞음" if q["kind"] == "thing" else "실제로 본 물건을 클릭하세요")
            if self.note and q["kind"] == "thing":
                first += f"   ({self.sel + 1}번, Y = 맞음)"
            text = first, "숫자 = 그 번호   클릭 = 직접 고르기   방향키 = 카메라 옮기기 (로봇 움직임)   N = 없음"
        head = np.full((90, img.shape[1], 3), 20, np.uint8)
        for i, x in enumerate(text):
            put(head, 12, 5 + 40 * i, x, 26, ORANGE)
        return np.vstack([head, img])

    def draw(self):
        if isinstance(self.view, PhotoView):
            return self._photo()
        img = self.view.img.copy()
        q = self.found[self.sel]
        for i, x in enumerate(self.found):
            if x["point"] is None:
                continue
            u, v = map(int, np.clip(self.view.px(x["point"]), -9999, 9999))
            on = i == self.sel
            cv2.circle(img, (u, v), 44 if on else 24, (255, 255, 255), 9 if on else 5, cv2.LINE_AA)
            cv2.circle(img, (u, v), 44 if on else 24, COLORS[i], 5 if on else 2, cv2.LINE_AA)
            put(img, u + (50 if on else 28), v - 16, str(i + 1), 32 if on else 24, (255, 255, 255), edge=COLORS[i])
        head = np.full((90, img.shape[1], 3), (150, 90, 30), np.uint8)
        put(head, 16, 8, f"{self.sel + 1}번  {q['name']}  맞나요?", 29, (255, 255, 255))
        put(head, 16, 52, "스페이스 = 맞음   숫자 = 다른 것   사진 클릭 = 직접 지정   Esc = 취소", 20, (255, 255, 255))
        rows = [f"{i + 1}번  {x['name']}" for i, x in enumerate(self.found)]
        foot = np.full((70, img.shape[1], 3), 255, np.uint8)
        put(foot, 16, 6, "     ".join(rows), 19, (50, 50, 50))
        put(foot, 16, 37, self.note or "스캔 사진", 22 if self.note else 18, (0, 0, 200) if self.note else (110, 110, 110))
        return np.vstack([head, img, foot])


def save(answer, surface, sample, session, user):
    d = dict(t=round(time.time(), 2), user=user, session=session, surface=surface, kind=answer["kind"], name=answer["name"],
             point=np.round(answer["point"], 1).tolist(), measured=bool(answer.get("measured")), cut=bool(answer.get("cut")), **sample)
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return d
