"""바라본 곳으로 로봇을 움직여 사진을 찍고, 바라본 물건을 찾아 키보드로 확인받기

벽, 서랍, 바닥 중 어느 쪽을 봤는지는 카메라로 본 표면과 시선의 각도로 고른다.
본 표면은 surfaces.npz에 계속 모으므로 쓸수록 넓게 안다 (direction.py).

실행:  python3 follow_surface.py --user P01                 (렌즈 4곳 보정부터)
       python3 follow_surface.py --user P02 --learn-shift   (처음 쓰는 사람: 치우침을 재서 shift.json에 저장)
       python3 follow_surface.py --user P01 --skip-calib    (마지막 보정을 다시 사용. 웹캠과 자리가 그대로일 때만)
       --click SAM 2 없이, 본 곳을 직접 클릭해 오차 재기
       --all-poses 렌즈를 9곳에서 보기,  --spots 정해진 4곳(spots.json)도 보고 시작하기
잘린 물건:  Y로 확인한 물건이 화면 끝에서 잘려 있으면, Space로 확인받고 카메라를 조금 옮겨 다시 찍은 뒤 위치를 내보낸다
순서:  렌즈 4곳 보정 → 기다리는 자세(위로 올라간 자세) → 바라보기 → 그 방향으로 이동 → SAM 2로 물건 나누기 → "이거 맞나요?" → 기다리는 자세
       Y = 맞음,  화살표 = 옆 물건으로 옮기기,  숫자 = 그 번호로 옮기기,  C = 직접 클릭,  N = 찾을 수 없음
       Y로 확인한 물건(또는 클릭한 곳)은 그다음 번부터 보정에 함께 쓴다 (--no-learn 이면 쓰지 않음)
       로봇이 움직이는 동안 Space 말고 다른 키(예: Enter)를 누르면 정지하고, Space로 이어서 갑니다.
토픽:  Y로 확인하거나 클릭한 물건의 로봇 기준 위치를 /gazed_object 로 내보낸다 (형식은 target_topic.py)
결과:  follow/<시각>_<이름>/  shot_01.png(고른 화면), raw_01.png, object_01.png(고른 물건 모양), errors.csv, log.jsonl
"""
import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
from dsr_msgs2.srv import GetCurrentPosx, Ikin
from PIL import Image as Picture, ImageDraw, ImageFont
from rclpy.signals import SignalHandlerOptions
from scipy.spatial import cKDTree

import calib as fitting
import direction
import objects as things
import target_topic
from arm import HAND_EYE, path_points, pose_matrix, tool
from calib import between, unit
from gaze_config import GAZE_PYTHON as PYTHON, PREFIX, TCP_NAME, WEB_HFOV, WEBCAM
from record_lens import BASE, FONT, Camera, beep, spin
from record_poses import (CORNERS, GREEN, HOME, ORANGE, POSES, RAISED, RED, Robot, Stop, Webcam, run, wait_cameras)

HERE = Path(__file__).resolve().parent

# (이름, 카메라가 보는 방향의 기본 자세 J1~J6). 각도는 그대로 두고 X, Y, Z만 옮긴다
VIEWS = [
    ("아래", [-0.012, 14.787, 68.440, 0.104, 96.801, 0.004]),
    ("옆 벽", [4.203, -12.930, 127.694, 6.026, -15.327, 80.419]),
    ("앞 서랍", [-13.122, 35.101, 77.188, 65.986, 93.894, -25.283]),
]
WAIT = RAISED           # 기다리는 자세 (위로 올라간 자세)
BOX = 150.0             # 기본 자세에서 X, Y, Z로 움직여도 되는 거리 (mm)
JOG, JOG_BOX = 40.0, 200.0      # 방향키 한 번에 옮길 거리, 방향키로 기본 자세에서 벗어나도 되는 거리 (mm)
ARROWS = {65361: "left", 65362: "up", 65363: "right", 65364: "down"}     # 방향키 번호
JOG_WAY = {"left": (-1, 0, 0), "right": (1, 0, 0), "up": (0, -1, 0), "down": (0, 1, 0)}     # 화면 기준 방향
DISTANCE = 450.0        # 본 곳에서 카메라까지 맞출 거리 (mm)
GAP = 100.0             # 카메라에 보이는 물체와 그리퍼 사이의 최소 간격 (mm)
LOWEST = 150.0          # 그리퍼가 이 높이보다 내려가지 않기 (로봇 기준 mm)
MOST_TURN = 60.0        # 위치를 맞출 때 한 관절이 돌아도 되는 최대 각도
JOG_TURN = 130.0        # 방향키로 여러 번 옮겼을 때 기본 자세에서 한 관절이 돌아도 되는 최대 각도
OWN_HAND = 250.0        # 카메라에서 이보다 가까운 것은 그리퍼로 보고 무시 (mm)
AROUND = "around.npz"  # 지난번 실행에서 카메라로 본 주변 물건들. 처음 갈 때 길을 검사하는 데 씀
LIFTS = [(-15, 0), (-15, -15), (-20, -20), (-30, -15), (-15, -30), (0, -30)]    # 바로 갈 때 중간에 J2, J3을 더 드는 각도
PATH_GAP = 60.0         # 자세 사이를 오갈 때 물건과 그리퍼 사이의 최소 간격 (mm)
NEAR_END = 150.0        # 출발, 도착 자리에서 이 거리 안이면 물건과의 간격을 그 자리만큼만 요구 (mm)
LEARN_MAX = 6.0         # 오차가 이보다 크면 딴 곳을 봤을 수 있어 보정에 쓰지 않음 (도)
SPOT_MAX = 12.0         # 시작할 때 본 곳이 이보다 다르면 딴 곳을 본 것으로 보기 (도)
SPOT_ODD = 4.0          # 시작할 때 본 곳이 나머지와 이보다 어긋나면 다시 보게 하기 (도)
SHIFTS = "shift.json"   # 사람마다 렌즈를 볼 때와 실제 장소를 볼 때의 차이 (치우침)
SHIFT_LEAST = 6         # 치우침을 저장하려면 클릭해 알려 준 곳이 이만큼 있어야 함
CUT_ROOM = 60            # 잘린 물건을 다시 찍을 때 화면 끝에서 띄울 거리 (픽셀)
HAND_ROOM = 110          # 화면 아래쪽은 그리퍼가 보여서 더 띄우기 (픽셀)
CUT_TRIES = 2            # 다시 찍어도 잘려 있으면 이만큼까지 옮겨 보기
BAR = 92                # 안내 글을 쓰는 칸의 높이


class Worker:
    """계산을 맡은 프로그램(시선, 물건 나누기)을 켜고 묻고 답 받기"""

    def __init__(self, log, python=PYTHON, script="gaze_worker.py"):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        self.log, self.script = open(log, "w"), script
        self.program = subprocess.Popen([str(python), str(HERE / script)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.log, text=True, env=env,
                                        cwd=str(BASE))
        self.answers = queue.Queue()
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.program.stdout:
            self.answers.put(json.loads(line))
        self.answers.put(dict(error=f"{self.script} 프로그램이 꺼졌습니다. 결과 폴더의 .log 파일을 확인하세요."))

    def send(self, **request):
        self.program.stdin.write(json.dumps(request) + "\n")
        self.program.stdin.flush()

    def close(self):
        self.program.stdin.close()
        try:
            self.program.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.program.kill()
        self.log.close()


class Window:
    def __init__(self, camera, webcam):
        self.camera, self.webcam, self.click, self.k = camera, webcam, None, camera.k
        self.font = ImageFont.truetype(FONT, 28)
        cv2.namedWindow("follow_surface", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("follow_surface", self.on_mouse)

    def on_mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and y >= BAR:
            self.click = (x, y - BAR)

    def show(self, lines, color=ORANGE, image=None):
        """화면을 한 번 그리고 누른 키를 돌려주기 (안 눌렀으면 None)"""
        if image is None:
            image = self.camera.latest()[0].copy()
            small = cv2.resize(self.webcam.latest()[0], (320, 180))
            image[-180:, -320:] = cv2.flip(small, 1)
        bar = Picture.new("RGB", (image.shape[1], BAR), (20, 20, 20))
        for i, line in enumerate(lines[:2]):
            ImageDraw.Draw(bar).text((12, 6 + 40 * i), line, font=self.font, fill=color)
        cv2.imshow("follow_surface", np.vstack([cv2.cvtColor(np.array(bar), cv2.COLOR_RGB2BGR), image]))
        key = cv2.waitKeyEx(15)
        if key < 0:
            return None
        return ARROWS.get(key & 0xFFFF) or chr(key & 0xFF)

    def ask(self, lines, keys, image=None, color=ORANGE):
        while True:
            key = self.show(lines, color, image)
            if key and key in keys:
                return key

    def wait(self, worker, lines):
        """계산을 맡은 프로그램의 답을 기다리는 동안 화면 유지"""
        end = time.time() + 180
        while time.time() < end:
            self.show(lines)
            try:
                answer = worker.answers.get_nowait()
            except queue.Empty:
                continue
            if answer.get("error"):
                raise Stop(answer["error"]) if "꺼졌" in answer["error"] else Redo(answer["error"])
            return answer
        raise Stop("계산이 너무 오래 걸립니다.")


class Redo(Exception):
    """이번 한 번만 다시 하면 되는 경우"""


def move(window, robot, goal, title, most=300.0, floor=LOWEST):
    """길을 검사하고 movej로 이동. 도착할 때까지 화면을 보여 주고, Space가 아닌 키를 누르면 정지"""
    lowest = path_points(robot.joints(), goal)[:, :, 2].min()
    if lowest < floor:
        raise Stop(f"{title}: 가는 길에 그리퍼가 너무 낮아집니다 ({lowest:.0f} mm).")
    robot.start(goal, most)
    while not robot.arrived():
        key = window.show([f"로봇 이동 중!  {title}", "Enter = 정지  (Space와 방향키는 무시)"], RED)
        if key and key != " " and key not in JOG_WAY:       # Space와 방향키는 길게 누르면 반복 입력되므로 무시
            print(f"{title}: 정지 키를 눌러 멈췄습니다 (키 번호 {ord(key)}).")
            robot.pause()
            if window.ask([f"정지함  ({title})", "Space = 이어서 가기   Q = 끝"], " q") == "q":
                raise Stop("사용자가 정지했습니다.")
            robot.start(goal, 360.0)            # 가던 길을 그대로 이어서 감
    robot.known = True          # 이 프로그램이 직접 옮긴 자세
    beep("message")
    print(f"{title}: 도착")


def check_known(robot):
    known = [HOME, RAISED] + [p[2] for p in POSES] + [v[1] for v in VIEWS]
    here = robot.joints()
    if not robot.known and min(np.abs(here - np.array(p)).max() for p in known) > MOST_TURN + 5:
        raise Stop("로봇이 모르는 자세에 있습니다. 준비자세로 보낸 뒤 다시 켜세요.")


def is_clear(way, tree):
    """지나갈 점들(way)이 보이는 물건들과 충분히 떨어져 있는지"""
    if way[:, :, 2].min() < LOWEST:
        return False
    gaps = tree.query(way.reshape(-1, 3))[0].reshape(way.shape[:2]).min(axis=1)
    need = np.full(len(way), PATH_GAP)
    for end in (0, -1):                 # 출발, 도착 자리는 원래 물건과 가까울 수 있음. 그 근처에서만 봐줌
        close = np.linalg.norm(way - way[end], axis=2).max(axis=1) < NEAR_END
        need[close] = np.minimum(need[close], gaps[end] - 5)
    return bool((gaps >= need).all())


def find_way(here, goal, cloud):
    """들를 자세들. []이면 한 번에 가도 됨, None이면 안전한 길을 못 찾음"""
    here, goal, tree = np.array(here), np.array(goal), cKDTree(cloud)
    if is_clear(path_points(here, goal), tree):
        return []
    for lift in LIFTS:
        middle = (here + goal) / 2 + [0, *lift, 0, 0, 0]
        if is_clear(np.concatenate([path_points(here, middle), path_points(middle, goal)]), tree):
            return [middle]
    return None


def travel(window, robot, goal, title, clouds):
    """자세 사이를 한 번에 이동. 길 가까이에 물건이 보이면 살짝 들어서 가고, 그래도 안 되면 사람에게 묻는다
    clouds: 카메라로 본 표면들 {자세 이름: 점들}"""
    if robot.near(goal, 1.0):
        return
    check_known(robot)
    known = all(len(clouds.get(name, ())) for name, _ in VIEWS)        # 세 방향을 다 본 적이 있는지
    stops = find_way(robot.joints(), goal, np.concatenate([c[::3] for c in clouds.values()])) if known else []
    if stops is None:
        print(f"{title}: 가는 길 가까이에 물건이 보입니다.")
        if window.ask([f"{title}: 가는 길 가까이에 물건이 보입니다",
                       "길이 비었으면 Space = 이동 (Enter로 정지)   Q = 끝"], " q", color=RED) == "q":
            raise Stop("가는 길에 물건이 있어 멈췄습니다.")
        stops = []
    for stop in stops:
        move(window, robot, stop, "살짝 들기")
    move(window, robot, goal, title)


def load_around():
    path = HERE / AROUND
    if not path.exists():
        return {}
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}


def save_around(clouds):
    np.savez_compressed(HERE / AROUND, **{name: clouds[name] for name, _ in VIEWS if len(clouds.get(name, ()))})


def go_home(window, robot, clouds):
    if not robot.near(HOME):
        travel(window, robot, HOME, "준비자세", clouds)


class Scene:
    """로봇이 멈춘 자리에서 본 화면과, 그 안의 점들의 로봇 기준 위치"""

    def __init__(self, window, robot, k):
        robot_pose = robot.call(GetCurrentPosx, ref=0).task_pos_info[0].data
        self.place, self.branch = list(robot_pose[:6]), int(robot_pose[6])
        start, frames = time.time() + 0.4, []
        end = time.time() + 5
        while len(frames) < 5:                  # 멈춘 뒤에 찍힌 깊이 5장의 중간값
            window.show(["화면을 찍는 중", ""], ORANGE)
            image, depth, stamp = window.camera.latest()
            if stamp > start and (not frames or stamp > frames[-1][2]):
                frames.append((image, depth, stamp))
            if time.time() > end:
                raise Stop("로봇 카메라 영상이 오지 않습니다.")
        self.image, self.k = frames[-1][0], k
        stack = np.stack([f[1] for f in frames]).astype(np.float32)
        stack[stack == 0] = np.nan
        with np.errstate(all="ignore"):
            self.depth = np.nan_to_num(np.nanmedian(stack, axis=0)) if np.isfinite(stack).any() else stack[0] * 0
        self.camera = pose_matrix(self.place) @ HAND_EYE
        rows, columns = np.mgrid[0:self.depth.shape[0]:4, 0:self.depth.shape[1]:4]
        far = self.depth[::4, ::4]
        jump = cv2.morphologyEx(self.depth.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((9, 9)))[::4, ::4]
        good = (far > OWN_HAND) & (far < 1500)
        self.cloud = self.to_robot(columns[good], rows[good], far[good])
        self.solid = self.cloud[jump[good] < 40]        # 이동할 길을 검사할 때 쓸 점들. 물건 가장자리의 가짜 깊이는 뺌

    def to_robot(self, x, y, far):
        spots = np.array([(x - self.k[2]) / self.k[0] * far, (y - self.k[3]) / self.k[1] * far, far])
        return (self.camera[:3, :3] @ spots).T + self.camera[:3, 3]

    def pixel(self, spot):
        """로봇 기준 위치가 화면의 어디인지. 화면 밖이면 None"""
        x, y, z = self.camera[:3, :3].T @ (spot - self.camera[:3, 3])
        if z <= 0:
            return None
        u, v = x / z * self.k[0] + self.k[2], y / z * self.k[1] + self.k[3]
        inside = 0 <= u < self.image.shape[1] and 0 <= v < self.image.shape[0]
        return (int(u), int(v)) if inside else None

    def spot_at(self, x, y):
        """화면에서 클릭한 곳의 로봇 기준 위치. 깊이가 없으면 None"""
        patch = self.depth[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        good = patch[patch > OWN_HAND]
        return self.to_robot(x, y, float(np.median(good))) if len(good) > 10 else None

    def hit(self, eye, way):
        """눈에서 시선 방향으로 가다가 처음 만나는 표면"""
        if not len(self.cloud):
            return None
        ahead = (self.cloud - eye) @ way
        side = np.linalg.norm(self.cloud - eye - ahead[:, None] * way, axis=1)
        close = np.flatnonzero((side < 10) & (ahead > 200))
        close = close[np.argsort(ahead[close])]
        # 거리가 30 mm 넘게 벌어지면 다른 물체로 보고, 눈에서 가장 가까운 것을 고른다
        for group in np.split(close, np.flatnonzero(np.diff(ahead[close]) > 30) + 1):
            if len(group) < 8:
                continue
            spots = self.cloud[group]
            middle = spots.mean(axis=0)
            flat = np.linalg.svd(spots - middle, full_matrices=False)[2][2]     # 그 자리 표면의 방향
            slope = way @ flat
            far = (middle - eye) @ flat / slope if abs(slope) > 0.03 else np.median(ahead[group])
            low, high = ahead[group[0]], ahead[group[-1]]
            return eye + way * float(np.clip(far, low, high))
        return None

    def guess(self, eye, way):
        """본 곳이 화면 밖일 때: 보이는 가장 넓은 면을 늘려서 만나는 곳 어림하기"""
        if len(self.cloud) < 500:
            return None
        random = np.random.default_rng(0)
        some = self.cloud[random.choice(len(self.cloud), min(3000, len(self.cloud)), replace=False)]
        best, count = None, 0
        for _ in range(150):
            a, b, c = some[random.choice(len(some), 3, replace=False)]
            flat = np.cross(b - a, c - a)
            if np.linalg.norm(flat) < 100:
                continue
            flat = unit(flat)
            on = int((np.abs((some - a) @ flat) < 8).sum())
            if on > count:
                best, count = (a, flat), on
        if best is None or abs(way @ best[1]) < 0.1:
            return None
        far = (best[0] - eye) @ best[1] / (way @ best[1])
        spot = eye + way * far
        return spot if far > 200 and np.linalg.norm(spot - np.median(self.cloud, axis=0)) < 600 else None


def safe_joints(robot, scene, base, shift, box, turn=MOST_TURN):
    """카메라 각도는 그대로 두고 shift(mm)만큼 옮길 관절 각도. 안전하지 않으면 (None, 이유)"""
    here, now = robot.joints(), pose_matrix(scene.place)
    if np.abs(now[:3, 3] + shift - tool(base)[:3, 3]).max() > box + 10:
        return None, "움직일 수 있는 범위의 끝입니다"
    goal = [float(v) for v in np.r_[scene.place[:3] + shift, scene.place[3:]]]
    try:
        joints = np.array(robot.call(Ikin, pos=goal, sol_space=scene.branch, ref=0).conv_posj)
    except Stop:
        return None, "팔이 닿지 않는 곳입니다"
    joints = here + (joints - here + 180) % 360 - 180
    made = tool(joints)
    if np.linalg.norm(made[:3, 3] - now[:3, 3] - shift) > 20 or np.abs(made[:3, :3] - now[:3, :3]).max() > 0.05:
        return None, "관절 각도 계산이 맞지 않습니다"
    if np.abs(joints - np.array(base)).max() > turn or np.abs(joints - here).max() > MOST_TURN:
        return None, "관절이 너무 많이 돌아야 합니다"
    way = path_points(here, joints)
    if way[:, :, 2].min() < LOWEST:
        return None, "그리퍼가 너무 낮아집니다"
    middle = way[:, :3].mean(1)
    if np.abs(middle - middle[0]).max() > np.abs(shift).max() + 80:
        return None, "가는 길이 크게 휘어집니다"
    cloud = scene.cloud[::7]
    if len(cloud):
        gaps = [np.linalg.norm(cloud[:, None] - points, axis=2).min() for points in way]
        if min(gaps) < GAP and min(gaps) < gaps[0] - 2:       # 이미 가까우면 멀어지는 쪽만 허용
            return None, "물건과 너무 가까워집니다"
    return joints, ""


def plan_shift(robot, scene, base, spot):
    """본 곳이 화면 가운데에 오게 옮길 관절 각도. 안전한 만큼만 옮긴다"""
    want = np.clip(spot - DISTANCE * scene.camera[:3, 2] - scene.camera[:3, 3], -BOX, BOX)
    for part in (1.0, 0.75, 0.5, 0.25):
        joints, _ = safe_joints(robot, scene, base, want * part, BOX)
        if joints is not None:
            return joints, want * part
    return None


def measure_gaze(window, worker, folder, number, calib):
    """2초 동안 웹캠을 찍어 로봇 기준 눈 위치와 시선 방향 구하기"""
    start, last, files = time.time() + 0.5, 0.0, []
    while time.time() < start + 2.0:
        window.show(["그대로 계속 바라보세요", "소리가 나면 눈을 떼도 됩니다"], RED)
        image, stamp = window.webcam.latest()
        if stamp > start and stamp - last >= 0.09:
            last = stamp
            files.append(str(folder / "webcam" / f"{number:0>2}_{len(files):02d}.jpg"))
            cv2.imwrite(files[-1], image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    beep("complete")
    worker.send(gaze=files)
    seen = window.wait(worker, ["시선을 계산하는 중", ""])
    turn = np.array(calib["model"]["turn"])
    eye = np.array(calib["eye"]) + turn @ (np.array(seen["eye"]) - np.array(calib["web_eye"]))
    return eye, fitting.apply(calib["model"], seen["way"]), seen


def mark(image, spot, color, name):
    cv2.drawMarker(image, spot, (0, 0, 0), cv2.MARKER_CROSS, 46, 6, cv2.LINE_AA)
    cv2.drawMarker(image, spot, color, cv2.MARKER_CROSS, 44, 2, cv2.LINE_AA)
    cv2.circle(image, spot, 7, color, -1, cv2.LINE_AA)
    cv2.putText(image, name, (spot[0] + 14, spot[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, name, (spot[0] + 14, spot[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


def ask_truth(window, robot, scene, base, spot, eye, way):
    """실제로 본 곳을 클릭받기. 방향키로 카메라를 옮겨 가며 찾을 수 있음
    돌려주는 값: 실제로 본 곳(모르면 None), 시선이 닿은 곳, 마지막 화면, 점을 찍은 사진"""
    window.click, real, note = None, None, ""
    while True:
        shot = scene.image.copy()
        dot = scene.pixel(spot) if spot is not None else None
        if dot:
            mark(shot, dot, (0, 220, 255), "gaze")
        lines = [note or "실제로 본 곳을 클릭하세요", "방향키 = 카메라 옮기기   N = 찾을 수 없음"]
        if window.click:
            real = scene.spot_at(*window.click)
            mark(shot, window.click, (80, 220, 80), "real")
            if real is None:
                lines[0] = "깊이를 잴 수 없는 곳입니다. 바로 옆을 클릭하세요"
            else:
                far = f"오차 {np.linalg.norm(real - spot) / 10:.1f} cm, " if spot is not None else "오차 "
                lines[0] = f"{far}{between(real - eye, way):.1f}도   맞으면 Space, 아니면 다시 클릭"
        key = window.show(lines, ORANGE, shot)
        if key == "n":
            return None, spot, scene, shot
        if key == " " and window.click and real is not None:
            return real, spot, scene, shot
        if key in JOG_WAY:
            shift = scene.camera[:3, :3] @ np.array(JOG_WAY[key], float) * JOG
            joints, note = safe_joints(robot, scene, base, shift, JOG_BOX, JOG_TURN)
            if joints is None:
                window.click = None
                continue
            move(window, robot, joints, "카메라 옮기기", MOST_TURN + 5)
            scene, real, window.click = Scene(window, robot, window.k), None, None
            if spot is None:
                spot = scene.hit(eye, way)          # 처음 화면에서 못 찾았으면 새 화면에서 다시 찾기


def split(window, sam, folder, number, scene, eye, way, most=things.MOST):
    """raw_NN.png를 SAM 2로 나눠 물건 목록 구하기"""
    masks = folder / f"masks_{number:02d}.npz"
    sam.send(image=str(folder / f"raw_{number:02d}.png"), out=str(masks))
    window.wait(sam, ["물건을 나누는 중 (약 3초)", "이제 눈을 움직여도 됩니다"])
    return things.find_objects(things.load_masks(masks), scene, eye, way, most)


def ask_object(window, sam, folder, number, scene, eye, way):
    """SAM 2로 물건을 나누고, 시선과 가장 가까운 물건이 맞는지 묻기
    돌려주는 값: (고른 물건, 화면, 처음 고른 것이 맞았는지, 옮긴 횟수), 직접 클릭하려면 "click", 없으면 None"""
    try:
        found = split(window, sam, folder, number, scene, eye, way)
    except Redo as reason:
        print(f"{reason}  → 직접 클릭하세요.")
        return "click"
    if not found:
        print("이 화면에서 물건을 찾지 못했습니다. 직접 클릭하세요.")
        return "click"
    print("  물건:", "  ".join(f"{i + 1}번 {o['off']:.1f}도" for i, o in enumerate(found)), " (시선과의 각도)")
    beep("message")
    now, moves, note = 0, 0, ""
    while True:
        shot = things.draw(scene.image, found, now)
        key = window.ask([f"{note}{now + 1}번, 이거 맞나요?   Y = 맞음",
                          "아니면 화살표 = 옆 물건   숫자 = 그 번호   C = 직접 클릭   N = 없음"],
                         ["y", "c", "n", *JOG_WAY, *"123456789"[:len(found)]], shot)
        if key == "y":
            return found[now], shot, now == 0, moves
        if key in "cn":
            return "click" if key == "c" else None
        to = things.neighbour(found, now, key) if key in JOG_WAY else int(key) - 1
        note = "그쪽에는 물건이 없어요.  " if to == now and key in JOG_WAY else ""
        moves += to != now
        now = to


def plan_whole(robot, scene, base, item):
    """잘린 물건이 화면 안에 다 들어오게 옮길 관절 각도. 물건 쪽으로 다가가지 않고 화면과 나란히만 옮긴다"""
    rows, columns = np.nonzero(item["mask"])
    half = max(np.ptp(rows), np.ptp(columns))           # 안 보이는 부분도 보이는 만큼 있다고 보고 넉넉히
    high, wide = item["mask"].shape
    room = min(half + CUT_ROOM, wide / 2), min(half + CUT_ROOM, high / 2), min(half + HAND_ROOM, high / 2)
    now = np.array(item["pixel"], float)
    goal = np.array([np.clip(now[0], room[0], wide - room[0]), np.clip(now[1], room[1], high - room[2])])
    far = scene.camera[:3, 2] @ (item["spot"] - scene.camera[:3, 3])
    want = scene.camera[:3, :3] @ np.array([*((now - goal) / scene.k[:2] * far), 0.0])
    note = "옮길 필요가 없습니다"
    for part in (1.0, 0.75, 0.5):
        if np.linalg.norm(want * part) < 5:
            break
        joints, note = safe_joints(robot, scene, base, want * part, JOG_BOX, JOG_TURN)
        if joints is not None:
            return joints, want * part, ""
    return None, None, note


def same_object(found, scene, item):
    """다시 찍은 화면에서 같은 물건 찾기: 전에 본 자리를 덮고 있는 조각. 없으면 None"""
    place = scene.pixel(item["spot"])
    if place is None:
        return None
    over = [o for o in found if o["mask"][place[1], place[0]]]
    return min(over, key=lambda o: o["mask"].sum()) if over else None


def see_whole(window, robot, sam, folder, number, scene, base, item, eye, way):
    """확인한 물건이 화면 끝에서 잘렸으면 카메라를 옮겨 다시 찍기
    돌려주는 값: (물건, 화면, 점을 찍은 사진). 직접 클릭하려면 물건 자리에 "click", 없다고 하면 None"""
    shot = things.draw(scene.image, [item], 0)
    cv2.imwrite(str(folder / f"cut_{number:02d}.png"), shot)
    for _ in range(CUT_TRIES):
        joints, shift, note = plan_whole(robot, scene, base, item)
        if joints is None:
            print(f"  잘린 물건을 다시 찍을 수 없습니다: {note}")
            break
        key = window.ask([f"물건이 화면 끝에서 잘렸어요. 카메라를 {np.linalg.norm(shift):.0f} mm 옮겨 다시 찍을까요?",
                          "Space = 이동   S = 그대로 두기 (위치를 토픽으로 보내지 않음)"], " s", shot)
        if key == "s":
            break
        move(window, robot, joints, "다시 찍기", MOST_TURN + 5)
        scene = Scene(window, robot, window.k)
        cv2.imwrite(str(folder / f"raw_{number:02d}.png"), scene.image)
        try:
            found = split(window, sam, folder, number, scene, eye, way, 99)
        except Redo as reason:
            print(f"{reason}  → 직접 클릭하세요.")
            return "click", scene, scene.image
        new = same_object(found, scene, item)
        if new is None:
            print("  다시 찍은 화면에서 같은 물건을 찾지 못했습니다. 직접 클릭하세요.")
            return "click", scene, scene.image
        shot = things.draw(scene.image, [new], 0)
        if new["cut"]:
            item = new
            continue
        beep("message")
        key = window.ask(["다시 찍었습니다. 이 물건이 맞나요?   Y = 맞음", "C = 직접 클릭   N = 없음"], "ycn", shot)
        return {"y": new, "c": "click", "n": None}[key], scene, shot
    return item, scene, shot


def is_lens(calib):
    poses = {p[0] for p in POSES}
    return [name in poses for name in calib["names"]]


def refit(calib):
    calib["model"], errors = fitting.fit(np.array(calib["ways"]), np.array(calib["truth"]), is_lens(calib),
                                         calib.get("shift"))
    calib["errors"] = dict(zip(calib["names"], np.round(errors, 2).tolist()))


def look_at(window, worker, folder, calib, spot, title, again=0):
    """정해진 곳 하나를 바라보게 해 (웹캠 시선, 정답 방향)을 돌려주기. 건너뛰면 None"""
    guide = np.full((720, 1280, 3), 40, np.uint8)
    guide[20:700, 130:1150] = cv2.resize(cv2.imread(str(HERE / spot["picture"])), (1020, 680))
    while True:
        if window.ask([f"{title}  {spot['name']}: 빨간 원 안을 보면서 Space",
                       "소리가 날 때까지 계속 보기   N = 안 보여서 건너뛰기"], " n", guide) == "n":
            return None
        try:
            eye, way, seen = measure_gaze(window, worker, folder, f"{title.split()[-1].split('/')[0]}{'r' * again}_spot", calib)
        except Redo as reason:
            print(f"다시: {reason}")
            continue
        truth = unit(np.array(spot["place"]) - eye)
        off = between(truth, way)
        print(f"  {spot['name']}: 보정 전 오차 {off:.1f}도")
        if off <= SPOT_MAX:
            return seen["way"], truth.tolist()
        print(f"  {SPOT_MAX:.0f}도가 넘어 쓰지 않습니다. 딴 곳을 봤거나 물건이 옮겨졌을 수 있습니다.")
        if window.ask([f"{off:.0f}도나 다릅니다. 딴 곳을 봤거나 위치가 바뀐 것 같아요",
                       "Space = 다시 보기   N = 건너뛰기"], " n", guide) == "n":
            return None


def odd_spot(calib, done):
    """다른 곳들과 가장 어긋나는 곳. (번호, 몇 도 다른지), 모두 비슷하면 None
    렌즈로만 보정했을 때 남는 치우침은 어디를 보든 비슷하므로, 혼자 크게 다르면 딴 곳을 본 것"""
    if len(done) < 4:
        return None
    left = {}
    for i, (way, truth) in done.items():
        goal = fitting.to_angles(truth)
        left[i] = (goal - fitting.to_angles(fitting.apply(calib["model"], way))) * [np.cos(np.radians(goal[1])), 1]
    middle = np.median(list(left.values()), axis=0)
    off = {i: float(np.linalg.norm(v - middle)) for i, v in left.items()}
    worst = max(off, key=off.get)
    return (worst, off[worst]) if off[worst] > SPOT_ODD else None


def look_at_spots(window, worker, folder, calib):
    """미리 위치를 재 둔 곳(spots.json)을 차례로 바라보게 해 보정에 넣기. 로봇은 움직이지 않는다"""
    spots, done, tried = json.loads((HERE / "spots.json").read_text()), {}, {}
    for i, spot in enumerate(spots):
        found = look_at(window, worker, folder, calib, spot, f"보정 {i + 1}/{len(spots)}")
        if found:
            done[i] = found
    while odd := odd_spot(calib, done):
        i, off = odd
        print(f"  {spots[i]['name']}: 다른 곳들과 {off:.1f}도 어긋납니다.")
        del done[i]
        tried[i] = tried.get(i, 0) + 1
        if tried[i] > 2:                                # 두 번 다시 봐도 안 맞으면 빼고 진행
            print("  다시 봐도 맞지 않아 이곳은 빼고 보정합니다.")
            continue
        found = look_at(window, worker, folder, calib, spots[i], f"다시 보기 {i + 1}/{len(spots)}", tried[i])
        if found:
            done[i] = found
    for i, (way, truth) in done.items():
        calib["ways"].append(way)
        calib["truth"].append(truth)
        calib["names"].append(f"spot_{spots[i]['name']}")
    refit(calib)
    print(f"실제 장소 {len(done)}곳을 보정에 넣었습니다.",
          {a: b for a, b in calib["errors"].items() if a.startswith("spot_")})


def one_round(window, robot, worker, sam, folder, number, calib, k, learn, clouds, surfaces, sender):
    key = window.ask([f"{number}번째: 보고 싶은 곳을 보면서 Space", "Q = 준비자세로 가서 끝내기"], " q")
    if key == "q":
        return None
    sender.clear("새로 바라보는 중")                               # 앞에서 고른 물건을 다른 프로그램이 다시 쓰지 않게
    clouds["기다리는 자리"] = Scene(window, robot, k).solid         # 기다리던 자리에서 보이는 물건들
    eye, way, seen = measure_gaze(window, worker, folder, number, calib)

    # 어느 방향인지: 카메라로 본 표면 중 시선이 가장 가까이 지나가는 쪽 (direction.py)
    names = [name for name, _ in VIEWS]
    centers = {name: (tool(p) @ HAND_EYE @ [0, 0, DISTANCE, 1])[:3] for name, p in VIEWS}
    chosen, apart, by_surface, by_center = direction.choose(eye, way, centers, surfaces)
    pick = names.index(chosen)
    choices = ", ".join(f"{i + 1} {name}({apart[name]:.0f}도)" for i, name in enumerate(names))
    print(f"{number}번째 시선: {chosen}   [{choices}]  {'표면' if by_surface else '기준점'}으로 고름, "
          f"흔들림 {seen['shake']:.1f}도" + (f"  (전 방식이면 {by_center})" if by_center != chosen else ""))
    key = window.ask([f"'{VIEWS[pick][0]}' 쪽을 봤나요?  Space = 로봇 이동   R = 다시 보기",
                      f"다른 쪽이면 숫자: {choices}"], " r123")
    if key == "r":
        raise Redo("다시 봅니다.")
    guessed = pick
    if key in "123":
        pick = int(key) - 1
    name, base = VIEWS[pick]
    travel(window, robot, base, name, clouds)

    scene, shift = Scene(window, robot, k), np.zeros(3)
    clouds[name] = scene.solid
    direction.add(surfaces, name, scene)
    spot = scene.hit(eye, way)
    aim = spot if spot is not None else scene.guess(eye, way)
    plan = plan_shift(robot, scene, base, aim) if aim is not None else None
    if plan is not None and np.linalg.norm(plan[1]) > 15:
        joints, shift = plan
        preview = scene.image.copy()
        if spot is not None and scene.pixel(spot):
            mark(preview, scene.pixel(spot), (0, 220, 255), "gaze")
        key = window.ask([f"본 곳을 가운데로 맞추려고 X {shift[0]:+.0f}, Y {shift[1]:+.0f}, Z {shift[2]:+.0f} mm 옮깁니다",
                          "Space = 이동   S = 옮기지 않고 여기서 점 찍기"], " s", preview)
        if key == " ":
            move(window, robot, joints, "위치 맞추기", MOST_TURN + 5)
            scene = Scene(window, robot, k)
            spot = scene.hit(eye, way)
        else:
            shift = np.zeros(3)

    if spot is None or scene.pixel(spot) is None:
        spot = None
        print("시선이 이 화면 안의 표면과 만나지 않았습니다.")
    raw = str(folder / f"raw_{number:02d}.png")
    cv2.imwrite(raw, scene.image)
    picked = ask_object(window, sam, folder, number, scene, eye, way) if sam else "click"
    cut_spot = None
    if isinstance(picked, tuple) and picked[0]["cut"]:      # 보이는 부분의 가운데는 물건의 가운데가 아니므로 다시 찍기
        cut_spot = picked[0]["spot"].tolist()
        whole, scene, shot = see_whole(window, robot, sam, folder, number, scene, base, picked[0], eye, way)
        picked = (whole, shot, *picked[2:]) if isinstance(whole, dict) else whole
    if picked == "click":
        real, spot, scene, shot = ask_truth(window, robot, scene, base, spot, eye, way)
        cv2.imwrite(raw, scene.image)               # 카메라를 옮겼으면 옮긴 화면으로 바꾸기
    elif picked:
        real, shot = picked[0]["spot"], picked[1]
        cv2.imwrite(str(folder / f"object_{number:02d}.png"), picked[0]["mask"].astype(np.uint8) * 255)
    else:
        real, shot = None, scene.image
    clouds["지금"] = scene.solid
    direction.add(surfaces, name, scene)
    cv2.imwrite(str(folder / f"depth_{number:02d}.png"), scene.depth.astype(np.uint16))
    cv2.imwrite(str(folder / f"shot_{number:02d}.png"), shot)

    if real is None:
        sender.clear("화면에 없음")
    else:
        extra = dict(how="yes", depth=scene.depth, mask=picked[0]["mask"]) \
            if isinstance(picked, tuple) else dict(how="click")
        still_cut = isinstance(picked, tuple) and picked[0]["cut"]
        message = target_topic.cut_off() if still_cut else \
            target_topic.make_message(name, number, folder.name, real, scene.camera, **extra)
        sender.send(message)
        if not message["selected"]:
            print(f"  위치를 토픽으로 내보내지 않았습니다: {message['reason']}")

    row = dict(number=number, view=name, guessed_view=VIEWS[guessed][0], center_view=by_center,
               dot=int(spot is not None), shake_deg=seen["shake"])
    if isinstance(picked, tuple):
        row.update(first_right=int(picked[2]), moves=picked[3])
    if real is not None:
        row["error_deg"] = between(real - eye, way)
        row["calib_points"] = len(calib["ways"])
        if learn and row["error_deg"] <= LEARN_MAX:         # 오차를 잰 다음에 넣으므로 이번 오차에는 영향 없음
            calib["ways"].append(seen["way"])
            calib["truth"].append(unit(real - eye).tolist())
            calib["names"].append(f"{'yes' if isinstance(picked, tuple) else 'click'}_{number}")
            refit(calib)
        elif learn:
            print(f"  오차가 {LEARN_MAX:.0f}도를 넘어 이번 점은 보정에 쓰지 않습니다.")
        if spot is not None:
            gap = scene.camera[:3, :3].T @ (spot - real) / 10          # 화면 기준: 오른쪽 +, 아래 +
            row.update(error_cm=float(np.linalg.norm(spot - real)) / 10, right_cm=gap[0], down_cm=gap[1])
    log = dict(row, eye=eye.tolist(), way=way.tolist(), place=scene.place, shift=shift.tolist(),
               gaze_spot=None if spot is None else spot.tolist(), real_spot=None if real is None else real.tolist(),
               object=dict(pixel=picked[0]["pixel"], size_mm=picked[0]["size"], cut=picked[0]["cut"])
               if isinstance(picked, tuple) else None, cut_spot=cut_spot)
    with open(folder / "log.jsonl", "a") as f:
        f.write(json.dumps(log, ensure_ascii=False, default=float) + "\n")
    print("  저장:", "  ".join(f"{a} {b:.1f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()))
    return row


def save_errors(folder, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for r in rows for key in r))
    with open(folder / "errors.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows([{a: round(b, 2) if isinstance(b, float) else b for a, b in r.items()} for r in rows])


def load_shifts():
    path = HERE / SHIFTS
    return json.loads(path.read_text()) if path.exists() else {}


def load_shift(user):
    """저장해 둔 이 사람의 치우침 (좌우, 위아래 도). 없거나 화각이 다를 때 잰 것이면 None"""
    saved = load_shifts().get(user)
    if saved is None:
        print(f"{user}의 치우침이 저장되어 있지 않습니다. 그대로 진행하지만 처음 오차가 큽니다 (--learn-shift 로 저장).")
    elif abs(saved["hfov"] - WEB_HFOV) > 0.01:
        print(f"{user}의 치우침은 웹캠 화각 {saved['hfov']}도에서 잰 값이라 쓰지 않습니다. --learn-shift 로 다시 재세요.")
    else:
        print(f"{user}의 치우침을 뺍니다: 좌우 {saved['shift'][0]:+.1f}도, 위아래 {saved['shift'][1]:+.1f}도")
        return saved["shift"]
    return None


def save_shift(user, calib):
    """이번에 확인한 물건과 클릭한 곳들로 치우침을 구해 저장하기"""
    count = sum(name.startswith(("click_", "yes_")) for name in calib["names"])
    if count < SHIFT_LEAST:
        print(f"치우침을 저장하지 않았습니다. 확인한 곳이 {count}곳인데 {SHIFT_LEAST}곳 이상 필요합니다.")
        return
    shift = [round(float(s), 2) for s in fitting.measure_shift(calib["ways"], calib["truth"], is_lens(calib))]
    shifts = load_shifts()
    before = shifts.get(user, {}).get("shift")
    shifts[user] = dict(shift=shift, hfov=WEB_HFOV, clicks=count, time=time.strftime("%Y-%m-%d %H:%M"))
    (HERE / SHIFTS).write_text(json.dumps(shifts, ensure_ascii=False, indent=1) + "\n")
    print(f"{user}의 치우침을 저장했습니다: 좌우 {shift[0]:+.1f}도, 위아래 {shift[1]:+.1f}도"
          + (f"  (전에는 {before[0]:+.1f}, {before[1]:+.1f})" if before else ""))


def record(window, robot, camera, webcam, folder, rows, poses):
    """렌즈를 바라보는 모습을 자세마다 녹화하고 목록 저장하기"""
    run(camera, webcam, robot, SimpleNamespace(lap=False), folder, rows, poses)
    cv2.destroyWindow("record_poses")
    seen, most = {r["step"] for r in rows}, 2 if len(poses) > 4 else 0
    if sum(p[0] not in seen for p in poses) > most:
        raise Stop(f"{len(poses)}곳을 다 녹화하지 않아 보정할 수 없습니다.")
    with open(folder / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ask_worker(window, worker, folder):
    worker.send(calib=str(folder))
    try:
        return window.wait(worker, ["보정값을 계산하는 중 (약 30초)", "로봇은 움직이지 않습니다"])
    except Redo as reason:
        raise Stop(str(reason))


def get_calibration(window, robot, worker, args, camera, webcam):
    rows, poses = [], POSES if args.all_poses else CORNERS
    if args.skip_calib:
        found = sorted((BASE / "recordings").glob("*_poses/frames.csv"))
        if not found:
            raise Stop("전에 한 보정이 없습니다. --skip-calib 를 빼고 실행하세요.")
        folder = found[-1].parent
    else:
        folder = BASE / "recordings" / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.user}_poses"
        for name in ("color", "depth", "webcam"):
            (folder / name).mkdir(parents=True)
        meta = dict(user=args.user, note="follow_surface", k=camera.k, size=camera.latest()[0].shape[1::-1],
                    tcp=TCP_NAME, webcam_size=webcam.latest()[0].shape[1::-1],
                    time=time.strftime("%Y-%m-%d %H:%M:%S"))
        (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        record(window, robot, camera, webcam, folder, rows, poses)
    print(f"보정에 쓰는 녹화: {folder.name}")
    calib = ask_worker(window, worker, folder)
    for _ in range(2):                      # 얼굴이 안 보였거나 딴 곳을 본 자세만 두 번까지 다시 하기
        again, odd = list(calib["missing"]), fitting.odd_lens(calib["ways"], calib["truth"])
        if odd is not None:
            again.append(calib["names"][odd])
        if not again or not rows:           # rows가 비었으면 전에 한 녹화를 다시 쓰는 중
            break
        redo = [p for p in POSES if p[0] in again]
        names = ", ".join(p[1] for p in redo)
        print(f"다시 봐야 하는 자세: {names} (얼굴이 안 보였거나 렌즈가 아닌 곳을 본 것 같습니다)")
        if window.ask([f"{names}: 렌즈를 다시 봐 주세요", "Space = 다시 녹화   N = 이대로 진행"], " n") == "n":
            break
        record(window, robot, camera, webcam, folder, rows, redo)
        calib = ask_worker(window, worker, folder)
    calib["shift"] = None if args.learn_shift else load_shift(args.user)
    refit(calib)
    mean = float(np.mean(list(calib["errors"].values())))
    print(f"보정 {len(calib['ways'])}곳, 오차 평균 {mean:.1f}도  {calib['errors']}")
    if mean > 3:
        raise Stop(f"보정 오차가 {mean:.1f}도로 큽니다. 다시 녹화하세요.")
    return calib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="P01", help="실명 대신 쓸 이름 (예: P01)")
    parser.add_argument("--skip-calib", action="store_true", help="마지막 녹화를 보정에 다시 쓰기")
    parser.add_argument("--click", action="store_true", help="SAM 2 없이, 본 곳을 직접 클릭해 오차 재기")
    parser.add_argument("--all-poses", action="store_true", help="렌즈를 4곳이 아니라 9곳에서 보기")
    parser.add_argument("--spots", action="store_true", help="시작할 때 정해진 곳(spots.json)도 보기")
    parser.add_argument("--learn-shift", action="store_true", help="확인한 물건과 클릭한 곳으로 이 사람의 치우침을 구해 저장하기")
    parser.add_argument("--no-learn", action="store_true", help="확인한 물건과 클릭한 곳을 보정에 쓰지 않기")
    parser.add_argument("--speed", type=float, default=10.0, help="관절 속도 (도/초, 5~30)")
    args = parser.parse_args()
    if args.learn_shift and args.no_learn:
        parser.error("--learn-shift 와 --no-learn 은 함께 쓸 수 없습니다.")
    if args.spots and not (HERE / "spots.json").exists():
        parser.error("--spots 에는 spots.json이 필요합니다 (README 참고).")

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    camera = Camera()
    thread = threading.Thread(target=spin, args=(camera,), daemon=True)
    thread.start()
    robot = Robot(camera)
    robot.services[Ikin] = camera.create_client(Ikin, PREFIX + "motion/ikin")
    robot.known = False
    robot.speed = float(np.clip(args.speed, 5, 30))
    folder = BASE / "follow" / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.user}"
    webcam = worker = sam = calib = sender = None
    rows = []
    try:
        webcam = Webcam(WEBCAM)
        wait_cameras(camera, webcam)
        robot.check_ready()
        sender = target_topic.Sender(camera)
        (folder / "webcam").mkdir(parents=True)
        worker = Worker(folder / "gaze_worker.log")
        sam = None if args.click else Worker(folder / "sam_worker.log", sys.executable, "sam_worker.py")
        window = Window(camera, webcam)
        window.wait(worker, ["시선 모델을 불러오는 중 (약 20초)", ""])
        if sam:
            window.wait(sam, ["SAM 2를 불러오는 중", ""])
        calib = get_calibration(window, robot, worker, args, camera, webcam)
        (folder / "calib.json").write_text(json.dumps(calib, indent=1))
        clouds, surfaces, looked = load_around(), direction.load(), not args.spots
        while True:
            travel(window, robot, WAIT, "기다리는 자세", clouds)
            if not looked:
                look_at_spots(window, worker, folder, calib)
                (folder / "calib.json").write_text(json.dumps(calib, indent=1))
                looked = True
            try:
                row = one_round(window, robot, worker, sam, folder, len(rows) + 1, calib, camera.k, not args.no_learn,
                                clouds, surfaces, sender)
            except Redo as reason:
                print(f"다시: {reason}")
                continue
            if row is None:
                go_home(window, robot, clouds)
                break
            rows.append(row)
            save_errors(folder, rows)
            save_around(clouds)
            direction.save(surfaces)
            (folder / "calib.json").write_text(json.dumps(calib, indent=1))
            window.ask(["저장했습니다", "Space = 다음 (기다리는 자세로 이동)"], " ", color=GREEN)
    except Stop as reason:
        print(f"\n멈춤: {reason}")
    except KeyboardInterrupt:
        print("\n멈춤: 사용자가 중단했습니다.")
    finally:
        robot.halt()
        if sender and rclpy.ok():
            sender.clear("프로그램이 끝남")
        cv2.destroyAllWindows()
        for program in (worker, sam):
            if program:
                program.close()
        if webcam:
            webcam.close()
        rclpy.try_shutdown()
        thread.join(timeout=3)
    if args.learn_shift and calib:
        save_shift(args.user, calib)
    done = [r for r in rows if "error_cm" in r]
    if rows:
        print(f"\n{len(rows)}번 시험, 저장: {folder}")
    asked = [r["first_right"] for r in rows if "first_right" in r]
    if asked:
        print(f"처음 고른 물건이 맞은 횟수: {len(asked)}번 중 {sum(asked)}번")
    if done:
        print(f"평균 오차 {np.mean([r['error_cm'] for r in done]):.1f} cm, "
              f"{np.mean([r['error_deg'] for r in done]):.1f}도 "
              f"(화면 기준 평균 치우침: 오른쪽 {np.mean([r['right_cm'] for r in done]):+.1f}, "
              f"아래 {np.mean([r['down_cm'] for r in done]):+.1f} cm)")


if __name__ == "__main__":
    main()
