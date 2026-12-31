"""스캔 한 번의 순서: 검사 → 카운트다운 → 자세마다 사진 → 사람 사진 → 돌아오기 → 계산. ROS를 직접 쓰지 않는다.

mover: ArmMover (joints, check_free, move), camera: WristCamera (photo, glance). 이동은 mover가 작업 실행기에 부탁한다.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from . import arm_model as arm
from .arm_mover import Stopped
from .face_frame import look
from .look_plan import near, Refused
from .mosaic import make_mosaic
from .robot_look import go
from .scan_files import load_snaps, new_session, save_frame, save_snap, upright
from .scan_plan import USER
from .scene_picture import make_scene
from .table_learning import learn_cables
from .webcam_pose import find_webcam_pose, NoWebcam
from .wrist_camera import in_words, NoPicture

COUNTDOWN_S, RETURN_S = 5, 3
PHOTO_WAIT_S = 10.0             # 팔이 멈춘 뒤 이 안에 쓸 만한 사진이 와야 한다
MOVED_DEG = 0.5                 # 이동 사이에 관절이 이만큼 달라졌으면 다른 곳에서 움직인 것이다
LEAD_S, FACE_S, HOLD_S, GAP_S = 3.0, 30.0, 1.5, 0.7
FACE_OK, USER_PHOTOS = 4, 3     # 얼굴이 연속 네 번 맞으면 세 장을 찍는다
ADJUST_S = 3.0


class Failed(RuntimeError):
    """로봇과 상관없는 계산이 실패했다."""


class NoPhoto(Stopped):
    """팔은 괜찮지만 카메라 영상이 끊겼다. 스스로 시작 자세로 돌아간다."""


class ScanRun:
    def __init__(self, plan, mover, camera, store, tell, stop, beep, show=lambda picture: None):
        """tell(stage, **feedback), stop() → 멈출 이유나 "", show(두 카메라를 나란히 놓은 사진)"""
        self.plan, self.mover, self.camera, self.store = plan, mover, camera, store
        self.tell, self.stop, self.beep, self.show = tell, stop, beep, show
        self.at = None                  # 마지막으로 보낸 자세
        self.session, self.face_failed = None, False

    # ------------------------------------------------------------ 이동 ---
    def wait(self, seconds):
        end = time.monotonic() + seconds
        while True:
            if self.stop():
                raise Stopped(self.stop())
            left = end - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(0.05, left))

    def countdown(self, seconds, word):
        for left in range(seconds, 0, -1):
            self.tell("COUNTDOWN", seconds=left, word=word)
            self.wait(1.0)

    def move(self, joints):
        now = self.mover.joints()
        if self.at is not None and not near(now, self.at, MOVED_DEG):
            raise Stopped("다른 곳(조그 창, HMI, 펜던트)에서 로봇을 움직였습니다. 주변을 확인하고 처음부터 다시 하세요")
        self.plan.check_way(now, joints)
        self.mover.move(joints, self.plan.speed, self.stop)
        self.at = joints

    def away(self):
        """시작 자세가 아닌 곳에 있는지. 알 수 없으면 True"""
        try:
            return not self.plan.at_home(self.mover.joints())
        except Refused:
            return True

    def check(self, parts):
        """움직이지 않고 모두 확인한다. 자세 목록을 돌려준다."""
        self.mover.check_free()
        try:
            self.camera.glance()
        except NoPicture as e:
            raise Refused(in_words(str(e))) from e
        fixed = self.store.workspace()
        if ("table" in parts or "wall" in parts) and not {"table_box_mm", "wall_box_mm"} <= set(fixed):
            raise Refused("작업 공간 설정(workspace.json)이 없습니다")
        return self.plan.check(self.mover.joints(), parts)

    def home(self):
        self.mover.check_free()
        now = self.mover.joints()
        self.plan.home_legs(now)
        if not self.plan.at_home(now):
            self.countdown(RETURN_S, "home")
            self.tell("HOMING")
            self.go_home()

    def go_home(self):
        """다른 자세에서 시작 자세로. 시선 보정 자세에서는 LookPlan이 고른 길로 간다."""
        legs = self.plan.home_legs(self.mover.joints())
        for q in legs[:-1]:
            if self.stop():
                raise Stopped(self.stop())
            go(self.mover, self.plan.look, q, self.stop)
        if len(legs) > 1:
            go(self.mover, self.plan.look, legs[-1], self.stop)
            self.at = self.plan.home
        else:
            self.move(self.plan.home)

    # ------------------------------------------------------------ 촬영 ---
    def photo(self):
        end = time.monotonic() + PHOTO_WAIT_S
        while True:
            try:
                return self.camera.photo()
            except NoPicture as e:
                if time.monotonic() > end:
                    raise NoPhoto(in_words(str(e))) from e
            self.wait(0.1)

    def scan(self, parts, webcam=None, find=None):
        """webcam: WebcamFrames, find: 얼굴 찾기 (parts에 webcam이 있을 때). 끝나면 시작 자세에 있다."""
        rows = self.check(parts)
        away = not self.plan.at_home(self.mover.joints())
        self.countdown(COUNTDOWN_S, "home" if away else "scan")
        if away:
            self.tell("HOMING")
            self.go_home()
            self.tell("HOMED")
            self.countdown(RETURN_S, "scan")
        self.at = self.plan.home
        self.session = new_session(self.store.root / "scans")
        try:
            self._rows(rows, webcam, find)
        except NoPhoto:
            self.countdown(RETURN_S, "back")
            self.move(self.plan.home)
            raise
        self.tell("RETURNING", step=len(rows), total=len(rows))
        self.move(self.plan.home)
        return self.session

    def _rows(self, rows, webcam, find):
        k, total, film = 0, len(rows), True
        for step, (label, joints) in enumerate(rows, 1):
            self.tell("MOVING", step=step, total=total, word=label)
            film = film and label != USER               # 사람 앞으로 갈 때부터는 남기지 않는다
            self.filmed_move(joints) if film else self.move(joints)
            if label == USER:
                k = self.user(k, step, total, webcam, find)
                continue
            self.tell("PHOTO", step=step, total=total, word=label)
            save_snap(self.session, k, label, self.photo())
            k += 1

    def filmed_move(self, joints):
        """이동하면서 정밀 맵에 쓸 사진을 남긴다. 보기 위한 것이라 남기지 못해도 스캔은 계속한다."""
        self.camera.film, here = [], self.mover.joints()
        try:
            self.move(joints)
        except BaseException:
            self.camera.film = None
            raise
        self.keep_film(here, joints)

    def keep_film(self, a, b, each=1):
        """a에서 b로 가는 동안 모은 사진을 each장마다 하나씩 저장한다. 관절 이동이라 카메라의 위치로 그때의 관절을 안다."""
        try:
            Q = arm.between(a, b, 100)
            ways = np.array([(arm.tool0(q) @ self.camera.mount)[:3].ravel() * ([1, 1, 1, 0.01] * 3) for q in Q])
            for n, frame in enumerate(self.camera.filmed()):
                if n % each:
                    continue
                k = np.linalg.norm(ways - np.asarray(frame[4])[:3].ravel() * ([1, 1, 1, 0.01] * 3), axis=1).argmin()
                save_frame(self.session, frame, Q[k])
        except (OSError, NoPicture):
            pass

    def user(self, k, step, total, webcam, find):
        """사람이 웹캠을 보는 사진 세 장. 얼굴이 두 카메라에 함께 들어올 때까지 기다린다."""
        self.beep("ready")
        self.tell("READY", step=step, total=total)
        self.wait(LEAD_S)
        if not self.face(step, total, webcam, find):
            self.face_failed = True
            (self.session / "face").mkdir()
            (self.session / "face" / "failed.txt").write_text("the face was not in both cameras")
            return k
        self.beep("look")
        self.tell("HOLD", step=step, total=total)
        self.wait(HOLD_S)
        for n in range(USER_PHOTOS):
            if n:
                self.wait(GAP_S)
            photo = self.photo()
            save_snap(self.session, k, USER + (f" {n + 1}" if n else ""), photo, webcam.at(photo.t))
            k += 1
        self.beep("end")
        return k

    def face(self, step, total, webcam, find):
        end, good, warned = time.monotonic() + FACE_S, 0, time.monotonic()
        while time.monotonic() < end:
            self.wait(0.05)
            word = "none"
            try:
                image, T = self.camera.glance()
                frame = webcam.newest()
                if frame is None:
                    raise NoPicture("webcam stopped")
                word, picture = look(upright(image, T)[0], frame, find)
                self.show(picture)
            except NoPicture:
                word = "no-image"
            self.tell("FACE", step=step, total=total, word=word)
            good = good + 1 if word == "ok" else 0
            if good >= FACE_OK:
                return True
            if word != "ok" and time.monotonic() - warned > ADJUST_S:
                self.beep("adjust")
                warned = time.monotonic()
        return False

    # ------------------------------------------------------------ 계산 ---
    def compute(self, parts, find, log):
        """돌아온 뒤의 계산. 사진은 남아 있으므로 실패해도 다시 할 수 있다."""
        snaps = load_snaps(self.session)
        if "table" in parts or "wall" in parts:
            self.tell("COMPUTING", message="테이블과 벽 사진을 만드는 중")
            info = make_mosaic(self.session, snaps, self.store.workspace())
            try:
                make_scene(self.session, snaps, info)
            except (ValueError, KeyError, cv2.error) as e:      # 앱의 배경일 뿐이라 없어도 된다
                log(f"앱의 배경 그림은 만들지 못했습니다: {e}")
        if self.stop():
            raise Failed("촬영은 끝났지만 계산을 중단했습니다")
        if "webcam" in parts and not self.face_failed:
            self.tell("COMPUTING", message="웹캠 위치를 계산하는 중")
            return self.webcam(self.session, snaps, find, None, log)
        return ""

    def webcam(self, session, snaps, find, pixel, log):
        """웹캠 위치를 구한다. 구하지 못한 이유나 "" (사진 확인 창에서 이어서 고칠 수 있어 오류로 끝내지 않는다)"""
        try:
            find_webcam_pose(session, snaps, find, self.store.webcam_places(), pixel, log)
            return ""
        except NoWebcam as e:
            log(str(e))
            return str(e)

    def webcam_again(self, name, pixel, find, log):
        folder = self.store.scan(name)
        self.tell("COMPUTING", message="웹캠 위치를 다시 계산하는 중")
        return self.webcam(folder, load_snaps(folder), find, pixel, log)

    def cables(self, name):
        self.tell("COMPUTING", message="전선 위치를 기억하는 중")
        try:
            return learn_cables(self.store, name)
        except (ValueError, cv2.error) as e:
            raise Failed(f"전선 위치를 갱신하지 못했습니다: {e}") from e
