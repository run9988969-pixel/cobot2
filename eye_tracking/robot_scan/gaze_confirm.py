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
import gaze_ray
import gaze_sam
from ktext import put

HERE = Path(__file__).resolve().parent
LOG = HERE.parent / "results" / "gaze_confirmed.jsonl"
NEAR = {"table": 90.0, "wall": 300.0}      # a place further than this from the gaze point is not offered (mm); the wall is less exact
SIZE = 900                                  # picture height on the screen (px)
COLORS = [(0, 0, 235), (0, 150, 0), (200, 90, 0), (170, 0, 170), (0, 120, 200)]
WHY = [("STOP COMMAND FAILED", "정지 명령 실패! 비상정지를 누르세요!"), ("alarm: collision", "로봇이 충돌을 감지해 멈췄습니다. 주변을 확인하세요"), ("alarm: connection", "로봇과 연결이 끊겼습니다. 움직이고 있으면 비상정지를 누르세요"),
       ("alarm: position out of reach", "팔이 닿지 않는 위치라 멈췄습니다"), ("robot alarm", "로봇 경보가 떠서 멈췄습니다. 펜던트를 확인하세요"),
       ("moved from outside", "다른 곳(조그 창, HMI, 펜던트)에서 로봇을 움직여서 멈췄습니다"), ("short of the target", "이동 중에 멈췄습니다(조그 창이나 펜던트의 정지)"),
       ("differ by", "펜던트의 TCP 길이가 달라졌습니다"), ("robot_description", "로봇 모델 정보를 받지 못했습니다. 브링업을 확인하세요"), ("way there", "가는 길이 안전하지 않습니다"), ("way back", "돌아오는 길이 안전하지 않습니다"), ("no safe view: tip too close to the wall", "벽에 너무 가까워 로봇이 안전하게 볼 수 있는 자세가 없습니다"), ("no safe view: out of reach", "팔이 닿지 않는 곳입니다"),
       ("no safe view", "로봇이 안전하게 볼 수 있는 자세가 없습니다"),
       ("stopped by hand", "멈췄습니다"), ("force changed", "무언가에 닿아 멈췄습니다"),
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


TELL = None                                  # app_link.py puts a function here: gaze_live.py then tells gaze_app.py what to draw


def in_words(why):
    return next((k for w, k in WHY if w in why), why)


class RobotLook:
    """robot_look.py as a child process. state: starting, ready, planning, moving, arrived, failed, back, off"""

    def __init__(self):
        cmd = ("source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash && "
               # the team's messages, to share the robot with their task executor (HMI)
               "{ [ ! -f ~/co_op_2_ws/cobot2/install/setup.bash ] || source ~/co_op_2_ws/cobot2/install/setup.bash; } && "
               f"exec /usr/bin/python3 {HERE / 'robot_look.py'}")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
        # own group: Ctrl+C in the terminal ends gaze_live, whose closing pipe then stops the robot in an orderly way
        self.p = subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, start_new_session=True)
        self.state, self.d, self.t, self.away = "starting", {}, time.time(), False      # away: went to look and is not at the home pose yet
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
            self.away = d.get("away", {"back": False, "arrived": True}.get(d["state"], self.away))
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


class PhotoView:
    """The wrist camera's photo, turned upright."""

    def __init__(self, d, surface, plane):
        img = cv2.imread(d["picture"])
        self.K, T = np.array(d["K"]).reshape(3, 3), np.array(d["T_base_camera"])
        self.surface, self.plane, self.photo = surface, plane, img
        up = np.array([0, 0, 1.0]) if surface == "wall" else np.array([0, 1.0, 0])      # as on the maps: +Z / +Y is up
        side = T[:3, :3].T @ up
        turn = int(np.argmax([-side[1], side[0], side[1], -side[0]]))                    # quarter turns to the left
        self.T, self.turn = T, turn
        self.H, self.W = img.shape[:2]
        self.img = np.ascontiguousarray(np.rot90(img, turn))
        self.k = SIZE / self.img.shape[0]
        self.img = cv2.resize(self.img, None, fx=self.k, fy=self.k)
        self.pad = max(0, (SIZE * 4 // 3 - self.img.shape[1]) // 2)      # a portrait photo: room for the text above it
        self.img = cv2.copyMakeBorder(self.img, 0, 0, self.pad, self.pad, cv2.BORDER_CONSTANT, value=(40, 40, 40))

    def seen(self, u, v):
        """A pixel of the photo -> pixel of the upright picture on the screen."""
        a, b = {0: (u, v), 1: (v, self.W - 1 - u), 2: (self.W - 1 - u, self.H - 1 - v), 3: (self.H - 1 - v, u)}[self.turn]
        return a * self.k + self.pad, b * self.k

    def raw(self, p):
        q = self.T[:3, :3].T @ (np.asarray(p, float) - self.T[:3, 3])
        q = self.K @ q
        return q[0] / q[2], q[1] / q[2]

    def px(self, p):
        return self.seen(*self.raw(p))

    def from_raw(self, u, v):
        r = self.T[:3, :3] @ np.array([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], 1.0])
        i = 0 if self.surface == "wall" else 2
        o = self.T[:3, 3]
        return o + (self.plane - o[i]) / r[i] * r

    def place(self, a, b):
        a, b = (a - self.pad) / self.k, b / self.k
        u, v = {0: (a, b), 1: (self.W - 1 - b, a), 2: (self.W - 1 - a, self.H - 1 - b), 3: (b, self.H - 1 - a)}[self.turn]
        return self.from_raw(u, v)

    def measure(self, p, reach=45.0):
        """Where the coloured sticker near p really is, seen by this photo; None = not found."""
        hsv = cv2.cvtColor(self.photo, cv2.COLOR_BGR2HSV)
        m = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 50)).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)))
        best = None
        for i in range(1, n):
            if st[i][4] < 300 or max(st[i][2:4]) > 150 or min(st[i][2:4]) < 0.5 * max(st[i][2:4]):
                continue
            q = self.from_raw(*cen[i])
            d = np.linalg.norm(q - p)
            if d < reach and (best is None or d < best[0]):
                best = d, q
        return None if best is None else best[1]


class Confirm:
    """One question, from the space key to the answer. While the robot moves (quiet) there is no window of its own: the live view
    shows banner() and hands every key to step(). The window opens with the robot's new photo, or at once without a robot."""
    WIN = "confirm place"

    def __init__(self, surface, found, sample, picture, robot, clear_z, plane, home=False, sam=None, to=None):
        """picture(place) -> MapView. robot: RobotLook or None. plane: wall x or table z.
        home: no question, only bring the robot to its home pose. sam: gaze_sam.Sam, finds the things in the robot's photo.
        to: what the robot is told to look at when that is not the surface of the picture ("box": drawn on the table's picture)."""
        self.sam, self.to = sam, to
        self.surface, self.found, self.sample, self.robot, self.plane = surface, found, sample, robot, plane
        self.sel, self.clear, self.note, self.answer, self.over = 0, clear_z, "", None, False
        self.view, self.shown, self.t0 = picture(found[0]), None, time.time()
        self.gaze = None                                  # where the gaze hit, only shown (SAM 2 found things to choose from)
        self.clicks, self.open, self.refused = [], False, ""       # refused: why the robot did not go; then nothing is asked
        self.phase = "ask"
        if home:
            self._send("back", cmd="back", clear_z=clear_z)
        elif robot is not None:
            if robot.state in ("ready", "back", "failed", "arrived"):
                eye = np.array(sample["eye"], float)      # the box: the robot itself finds out what the gaze meets there
                more = dict(eye=eye.tolist(), way=(np.array(sample["gaze_point"], float) - eye).tolist()) if to == "box" else {}
                self._send("go", cmd="look", surface=to or surface, point=list(map(float, found[0]["point"])), clear_z=clear_z, **more)
            else:
                self.over, self.refused = True, "로봇이 아직 준비되지 않았습니다. 잠시 뒤에 다시 누르세요"

    def _send(self, phase, **c):
        self.phase, self.t0, self.trip = phase, time.time(), (phase, c)
        self.robot.send(**c)

    @property
    def quiet(self):
        return self.phase in ("go", "back", "stopped", "near", "end")

    def banner(self):
        """(text, BGR background) for the top line of the live view while quiet."""
        orange, red = (0, 90, 200), (0, 0, 190)
        if self.phase == "stopped":
            return "로봇을 멈췄습니다" + ("" if self.note == "멈췄습니다" else f": {self.note}") + ".   스페이스 = 홈 위치로 (로봇이 움직입니다)   Esc = 그대로 두기", red
        if self.phase == "near":
            return (("가는 길" if self.trip[0] == "go" else "홈으로 가는 길") + f" 가까이에 높이 {self.high / 10:.0f}cm인 것이 보였습니다. 치웠거나 없나요?   스페이스 = 없음, 로봇이 움직입니다   Esc = "
                    + ("취소" if self.trip[0] == "go" else "그대로 두기")), orange
        if self.phase == "end":
            return f"{self.note}.   로봇 상태를 확인한 뒤 아무 키나 누르세요", red
        if self.robot.state == "failed":                  # the next step() says why
            return "로봇을 멈추는 중입니다", red
        if self.robot.state == "planning" and self.robot.d.get("step"):
            return "박스 위에 무엇이 얼마나 높은지 재고 있습니다. 곧 로봇이 더 움직입니다   Esc = 멈추기", orange
        where = "보러 갑니다" if self.phase == "go" else "홈 위치로 갑니다"
        return {"moving": f"로봇이 {where}!   아무 키나 누르면 바로 멈춥니다. 비상정지를 손에 드세요",
                "settling": "로봇이 도착했습니다. 키를 누르지 말고 잠깐 기다리세요"}.get(
                    self.robot.state, f"곧 로봇이 {where}. 비상정지를 손에 드세요   Esc = 취소"), orange

    def _show(self):
        if not self.open:
            self.open = True
            cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.WIN, 1200, 990)
            cv2.setWindowTitle(self.WIN, "여기가 맞나요?")
            cv2.setMouseCallback(self.WIN, lambda e, x, y, *_: self.clicks.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
        cv2.imshow(self.WIN, self.draw())

    def step(self, objs, key):
        """Call once per frame; self.over = done, self.answer = the confirmed place or None."""
        r = self.robot
        if self.phase in ("go", "back"):
            # before it moves only Esc cancels: a second, impatient space used to cancel the trip unnoticed (2026-12-28)
            if key != -1 and (r.state == "moving" or r.state == "planning" and key == 27):
                r.stop()
            elif self.phase == "go" and r.state == "arrived":
                self.phase, self.t0 = "ask", time.time()
                self.view = PhotoView(r.d, self.surface, self.plane)
                for q in self.found:
                    self._measure(q, objs)
                if self.to == "box" and r.d.get("depth"):
                    self._meet(r.d)
                if self.sam is not None:
                    if r.d.get("depth"):
                        eye = np.array(self.sample["eye"], float)
                        self.phase = "sam"
                        if r.d.get("far"):
                            self.note = "가까이 갈 수 없어 멀리서 찍은 사진입니다" if r.d["far"] != "the gaze meets nothing" else self.note
                        self.sam.ask(picture=r.d["picture"], depth=r.d["depth"], K=r.d["K"], T=r.d["T_base_camera"], eye=eye.tolist(),
                                     way=(np.array(self.sample["gaze_point"], float) - eye).tolist())
                    else:
                        self.note = "깊이 사진이 없어 물건을 나누지 못했습니다"
            elif r.state in ("failed", "off"):
                why = in_words(r.d.get("why", "로봇 프로그램이 끝났습니다")) if r.state == "failed" else "로봇 프로그램이 끝났습니다"
                if r.state == "failed" and r.d.get("near"):
                    self.phase, self.t0, self.high = "near", time.time(), r.d["at"][2]
                elif r.state == "failed" and r.d.get("stopped"):
                    self.phase, self.t0, self.note = "stopped", time.time(), why
                elif self.phase == "go":
                    self.over, self.refused = True, f"로봇이 가지 않았습니다: {why}"
                else:
                    self.phase, self.note = "end", f"{why}.  로봇이 홈 위치로 가지 못했습니다"
            elif self.phase == "back" and r.state == "back":
                self.over = True
        elif self.phase == "sam":                         # the robot stands still, the photo is being separated into things
            a = self.sam.answer()
            if key == 27:
                self._leave()
            elif a is not None:
                self.phase, self.t0 = "ask", time.time()
                if isinstance(a, str):
                    self.note = a
                else:
                    self._things(a)
        elif self.phase == "stopped":                     # it moves again only when told so, and not by the key that stopped it
            if key == 32 and time.time() - self.t0 > 1.5:
                self._send("back", cmd="back", clear_z=self.clear)
                r.d = {}
            elif key == 27 and time.time() - self.t0 > 0.7:
                self.over = True
        elif self.phase == "near":                        # the person looks at the way and decides
            waited = time.time() - self.t0
            if key == 27 and waited > 0.7 or waited > 30:
                self.over = True
            elif key == 32 and waited > 0.7:
                self._send(self.trip[0], **{**self.trip[1], "force": True})
                r.d = {}
        elif self.phase == "end":
            self.over = key != -1
        else:
            if self.clicks:
                x, y = self.clicks[-1]
                y -= 90                                   # the text bar above the picture
                if 0 <= y < self.view.img.shape[0]:
                    if self.found[-1]["kind"] != "thing":
                        self.found.pop()                  # the clicked place takes the gaze point's or the last click's number
                    self.found.append(dict(kind="point", name="클릭한 곳", point=self.view.place(x, y)))
                    self.sel = len(self.found) - 1
            if ord("1") <= key < ord("1") + len(self.found):
                self.sel = key - ord("1")
            elif key in (13, 10, 32) and time.time() - self.t0 > 0.7:      # not the key that opened the question
                self.answer = self.found[self.sel]
                self._leave()
            elif key in (27, ord("n"), ord("N"), ord("q")):
                self._leave()
        self.clicks.clear()
        if self.over or self.quiet:
            if self.open:
                self.open, self.shown = False, None
                cv2.destroyWindow(self.WIN)
        else:
            state = (self.phase, self.sel, self.note, r.state if r else "", tuple(np.round(self.found[-1]["point"])))
            if state != self.shown:
                self.shown = state
                self._show()

    def _things(self, a):
        """The things SAM 2 found, nearest to the gaze first, are the only choices then; the place the gaze hit becomes a small cross.
        Mixed with the gaze point and the live table's objects, one orange had two or three marks (2026-12-29)."""
        near = [x for x in a if x["off"] <= gaze_sam.MOST_OFF][:gaze_sam.MOST]
        new = [dict(kind="thing", name=f"물건 {x['size'] / 10:.0f}cm", point=np.array(x["point"]), outline=x["outline"], measured=True, moved=None) for x in near]
        if new:
            self.found, self.gaze = new, self.found[-1]["point"]
        self.sel = 0
        if not new:
            self.note = self.note or "시선 근처에서 물건을 찾지 못했습니다. 물건을 클릭하거나 시선이 닿은 곳을 쓰세요"

    def _meet(self, d):
        """Put the gaze point where the gaze first meets something in the robot's depth picture."""
        eye = np.array(self.sample["eye"], float)
        way = np.array(self.sample["gaze_point"], float) - eye
        p = gaze_ray.meets(cv2.imread(d["depth"], cv2.IMREAD_UNCHANGED), np.array(d["K"]).reshape(3, 3), np.array(d["T_base_camera"]), eye, way)
        if p is not None:
            if p[1] > 820 or p[2] < 30:
                p = None                                  # past the box: the room
        if p is not None:
            self.found[-1].update(point=p, name="시선이 닿은 곳", measured=True)
            print(f"the gaze meets something at {p.round().tolist()}", flush=True)
        else:
            self.note = "시선 방향에서 닿는 것을 찾지 못했습니다. 물건을 클릭하세요"

    def _measure(self, q, objs):
        if q["kind"] == "sticker":
            p = self.view.measure(q["point"])
            if p is not None:
                q["moved"], q["point"], q["measured"] = float(np.linalg.norm(p - q["point"])), p, True
        elif q["kind"] == "object":
            x = next((x for x in objs if x["id"] == q["id"] and not x["stale"]), None)
            if x:
                q["point"] = np.array([x["x"], x["y"], q["point"][2]])

    def _leave(self):
        if self.robot is not None and self.robot.state in ("arrived", "failed"):
            self._send("back", cmd="back", clear_z=self.clear)
            self.robot.d = {}
        else:
            self.over = True

    def draw(self):
        img = self.view.img.copy()
        q = self.found[self.sel]
        for i, x in enumerate(self.found):
            if x.get("outline") is not None and isinstance(self.view, PhotoView):
                line = np.array([self.view.seen(*c) for c in x["outline"]], np.int32)
                cv2.polylines(img, [line], True, (255, 255, 255), 9 if i == self.sel else 5, cv2.LINE_AA)
                cv2.polylines(img, [line], True, COLORS[i], 5 if i == self.sel else 2, cv2.LINE_AA)
        for i, x in enumerate(self.found):
            u, v = map(int, np.clip(self.view.px(x["point"]), -9999, 9999))
            on = i == self.sel
            if x.get("outline") is not None and isinstance(self.view, PhotoView):      # its outline is the mark; the number stands beside it
                line = np.array([self.view.seen(*c) for c in x["outline"]])
                put(img, int(min(line[:, 0].max() + 10, img.shape[1] - 50)), int(max(line[:, 1].min() - 10, 4)), str(i + 1), 36 if on else 26,
                    (255, 255, 255), edge=COLORS[i])
                continue
            cv2.circle(img, (u, v), 44 if on else 24, (255, 255, 255), 9 if on else 5, cv2.LINE_AA)
            cv2.circle(img, (u, v), 44 if on else 24, COLORS[i], 5 if on else 2, cv2.LINE_AA)
            put(img, u + (50 if on else 28), v - 16, str(i + 1), 32 if on else 24, (255, 255, 255), edge=COLORS[i])
        if self.gaze is not None:
            u, v = map(int, np.clip(self.view.px(self.gaze), -9999, 9999))
            cv2.drawMarker(img, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 26, 6, cv2.LINE_AA)
            cv2.drawMarker(img, (u, v), (60, 60, 60), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
        head = np.full((90, img.shape[1], 3), (150, 90, 30), np.uint8)
        if self.phase == "sam":
            put(head, 16, 8, "사진에서 물건을 찾는 중입니다" + ("" if self.sam.ready else "  (SAM 2를 켜는 중)"), 27, (255, 255, 255))
            put(head, 16, 50, "잠깐만 기다리세요     Esc = 취소", 21, (255, 255, 255))
        else:
            put(head, 16, 8, f"{self.sel + 1}번  {q['name']}  맞나요?", 29, (255, 255, 255))
            put(head, 16, 52, "스페이스 = 맞음     숫자 = 다른 것     사진 클릭 = 직접 지정     Esc = 취소", 21, (255, 255, 255))
        rows = [f"{i + 1}번  {x['name']}" for i, x in enumerate(self.found)]
        foot = np.full((70, img.shape[1], 3), 255, np.uint8)
        put(foot, 16, 6, "     ".join(rows + (["+  내 시선이 닿은 곳"] if self.gaze is not None else [])), 19, (50, 50, 50))
        src = "로봇 카메라 사진" if isinstance(self.view, PhotoView) else "스캔 사진"
        put(foot, 16, 37, self.note or f"{src}" + (f"     카메라로 잰 위치 (지도와 {q['moved'] / 10:.1f}cm 차이)" if q.get("moved") is not None else ""), 22 if self.note else 18,
            (0, 0, 200) if self.note else (110, 110, 110))
        return np.vstack([head, img, foot])


def save(answer, surface, sample, session, user):
    d = dict(t=round(time.time(), 2), user=user, session=session, surface=surface, kind=answer["kind"], name=answer["name"],
             point=np.round(answer["point"], 1).tolist(), measured=bool(answer.get("measured")), **sample)
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return d
