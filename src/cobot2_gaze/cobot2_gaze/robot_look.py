"""로봇 카메라를 본 쪽으로 보내고 사진을 찍는 일. 계획(look_plan), 이동(arm_mover), 사진(wrist_camera)을 차례로 잇는다.

화면이 멈추지 않게 따로 돈다. 화면은 send()로 시키고 status를 읽으며, 언제든 stop()으로 멈춘다.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from . import arm_model as arm
from .arm_mover import Stopped
from .look_plan import Blocked, LINE_SPEED, near, Refused, Straight, to_middle, to_side, to_whole
from .wrist_camera import in_words, NoPicture

WAITING = "기다리는 자리"
PHOTO_S = 6.0
FROZEN_S = 1.0                  # 화면이 이만큼 멈춰 있으면 로봇을 세운다
TOUCHED_DEG = 0.5               # 계획한 자리에서 이만큼 달라졌으면 다른 사람이 움직인 것
MODEL_MM, MODEL_DEG = 5.0, 1.0  # 관절 각도로 계산한 손목과 TF의 손목이 이보다 다르면 움직이지 않는다


def go(mover, plan, q, stop):
    """LookPlan이 고른 한 구간을 간다. 직선 구간이면 MoveL, 아니면 MoveJ"""
    if isinstance(q, Straight):
        mover.slide(q.move, q, LINE_SPEED, stop)
    else:
        plan.check_arm(mover.joints(), q)               # 직선 이동 뒤에는 계산한 자리와 조금 다르므로 한 번 더 본다
        mover.move(q, plan.look["speed_deg_s"], stop)


class RobotLook:
    """status["state"]: ready, planning, moving, settling, arrived, back, home, failed"""

    def __init__(self, plan, mover, camera, store, log=print):
        self.plan, self.mover, self.camera, self.store, self.log = plan, mover, camera, store, log
        self.status = dict(state="ready")
        self.view, self.photo, self.moved = None, None, False      # view: 지금 서 있는 쪽, moved: 이번 일에서 움직였는지
        self.left = None                                # 본 자리에 서 있기로 한 관절 각도. 그 뒤 다른 노드가 옮겼는지 안다
        self._stop, self._thread, self._beat = threading.Event(), None, 0.0

    @property
    def state(self):
        return self.status["state"]

    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    @property
    def away(self):
        """기다리는 자세가 아닌지. 모르면 True"""
        try:
            return not near(self.mover.joints(), self.plan.wait)
        except Refused:
            return True

    def ready(self):
        """작업 실행기와 카메라의 첫 소식이 왔는지"""
        return self.mover.last is not None and self.camera.color is not None

    def send(self, cmd, **more):
        if self.busy() and self.state in ("arrived", "back", "home", "failed"):
            self._thread.join(timeout=1.0)              # 결과를 알리고 곧 끝난다
        if self.busy():
            return False
        self._stop.clear()
        self.beat()
        self.status = dict(state="planning", cmd=cmd)
        self._thread = threading.Thread(target=self._run, args=(cmd, more), daemon=True)
        self._thread.start()
        return True

    def leave(self):
        """본 자리에 그대로 두고 끝낸다. 이제 작업 실행기의 다른 일(집기)이 로봇을 옮길 수 있다."""
        self.left = self.mover.joints()

    def stop(self):
        self._stop.set()

    def beat(self):
        """화면이 살아 있다고 알린다. 끊기면 정지 키도 듣지 않으므로 로봇을 세운다."""
        self._beat = time.monotonic()

    def _why(self):
        """멈춰야 할 이유, 없으면 빈 글"""
        if self._stop.is_set():
            return "멈췄습니다"
        return "화면이 멈춰서 로봇을 세웠습니다" if time.monotonic() - self._beat > FROZEN_S else ""

    def close(self):
        """프로그램을 끝낼 때: 움직이고 있으면 멈추고 기다린다. 멈춘 것을 확인하면 True"""
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=7.0)
        return not self.busy()

    def _say(self, state, **d):
        self.status = dict(state=state, cmd=self.status["cmd"], **d)

    def _run(self, cmd, more):
        self.moved, start = False, time.monotonic()
        try:
            getattr(self, "_do_" + cmd)(**more)
        except (Refused, NoPicture) as e:
            self._fail(in_words(str(e)), blocked=isinstance(e, Blocked), stopped=isinstance(e, Stopped) and self.moved,
                       camera=isinstance(e, NoPicture))
        except Exception as e:  # noqa: BLE001  화면이 기다리므로 이유를 알려야 한다
            self._fail(f"로봇을 보내다가 오류가 났습니다: {e}"[:160])
        d = self.status
        self.store.log_robot(cmd=cmd, state=d["state"], moved=self.moved, seconds=round(time.monotonic() - start, 1), by_hand=self._stop.is_set(), why=d.get("why", ""))

    def _fail(self, why, blocked=False, stopped=False, camera=False):
        self.log(f"로봇: {self.status['cmd']} 하지 못함: {why}")
        self._say("failed", why=why, blocked=blocked, stopped=stopped or self.moved, camera=camera)

    # ------------------------------------------------------------ 동작 ---
    def _here(self):
        """지금 관절 각도. 로봇 모델과 실제가 맞는지도 확인한다."""
        self.mover.check_free()
        end = time.monotonic() + 0.6                    # 두 값이 오는 때가 조금 다르다
        while True:
            q, real = self.mover.joints(), self.camera.tool0()
            made = arm.tool0(q)
            gap = np.linalg.norm(made[:3, 3] - real[:3, 3])
            turn = np.degrees(np.arccos(np.clip((np.trace(made[:3, :3].T @ real[:3, :3]) - 1) / 2, -1, 1)))
            if gap <= MODEL_MM and turn <= MODEL_DEG:
                return q
            if time.monotonic() < end:
                time.sleep(0.05)
                continue
            raise Refused(f"관절 각도와 로봇 위치(TF)가 맞지 않습니다 ({gap:.0f} mm, {turn:.1f}도). 로봇이 움직이는 중이면 멈춘 뒤 다시 하세요")

    def _go(self, legs, start, view=None):
        at = start
        for q in legs:
            if np.abs(np.subtract(self.mover.joints(), at)).max() > (TOUCHED_DEG if at is start else TOUCHED_DEG + 1):
                raise Refused("다른 곳(HMI, 펜던트)에서 로봇을 움직였습니다")
            line = isinstance(q, Straight)
            self.log(f"로봇: {'직선으로 ' if line else ''}이동 {np.round(q, 1).tolist()} ({view or self.status['cmd']})")
            if self._why():
                raise Stopped(self._why())
            self.moved = True
            self._say("moving", view=view)
            go(self.mover, self.plan, q, self._why)
            at = self.mover.joints() if line else q
        self._say("settling", view=view)

    def _take(self):
        """멈춰 선 자리의 사진. 도착한 뒤에 찍힌 것만 쓴다."""
        end, why = time.monotonic() + PHOTO_S, ""
        time.sleep(0.4)
        while time.monotonic() < end:
            if self._why():
                raise Stopped(self._why())
            try:
                return self.camera.photo()
            except NoPicture as e:
                why = e
                time.sleep(0.1)
        raise why

    def _travel(self, goal, force, view=None):
        here = self._here()
        if self.left is not None and not near(here, self.left, 1.0):
            self.view = self.photo = None               # 그새 집기가 로봇을 옮겼다: 아는 자세인지부터 다시 본다
        self.left = None
        self._go(self.plan.legs(here, goal, force, shifted=self.view is not None), here, view)

    def _arrived(self, photo, **d):
        self.photo = photo
        self.plan.remember(self.view, photo)
        self.store.save_seen("around", {n: self.plan.clouds[n] for n in self.plan.views if len(self.plan.clouds.get(n, ()))})
        self.store.save_seen("surfaces", self.plan.surfaces)
        self._say("arrived", view=self.view, photo=photo, **d)

    def _do_look(self, eye, way, force=False):
        eye, way = np.asarray(eye, float), np.asarray(way, float)
        if near(self._here(), self.plan.wait):
            self.plan.remember(WAITING, self._take())               # 기다리는 자세에서 보이는 것도 길 검사에 쓴다
        view = self.plan.choose(eye, way)
        self._say("planning", view=view)
        self._travel(self.plan.views[view], force, view)
        self.view, photo = view, self._take()
        self.plan.remember(view, photo)
        spot = photo.hit(eye, way)
        spot = photo.guess(eye, way) if spot is None else spot
        if spot is not None:
            want = to_middle(photo, spot)
            if np.linalg.norm(want) > 15:
                here = self._here()
                try:
                    goal = self.plan.shift(photo, here, view, want, (1.0, 0.75, 0.5, 0.25))
                except Refused as e:
                    self.log(f"로봇: 가운데로 맞추지 못함: {e}")      # 이 자리의 사진으로 묻는다
                else:
                    self._go([goal], here, view)
                    photo = self._take()
        self._arrived(photo, shifted=True)

    def _nudge(self, want, parts):
        if self.photo is None or self.view is None:
            raise Refused("먼저 본 곳으로 가야 합니다")
        here = self._here()
        try:
            goal = self.plan.shift(self.photo, here, self.view, want, parts, jog=True)
        except Refused as e:
            return self._say("arrived", view=self.view, photo=self.photo, shifted=False, note=str(e))
        self._go([goal], here, self.view)
        self._arrived(self._take(), shifted=True)

    def _do_jog(self, to):
        self._nudge(to_side(self.photo, to), (1.0,))

    def _do_whole(self, thing):
        want = to_whole(self.photo, thing)
        self._nudge(want, [p for p in (1.0, 0.75, 0.5) if np.linalg.norm(want * p) >= 5])

    def _do_lens(self, name):
        here = self._here()
        self._go(self.plan.lens_legs(here, name), here)
        self.view = None
        self._here()
        self._say("arrived", name=name, lens=(self.camera.tool0() @ self.camera.mount)[:3, 3])

    def _do_back(self, force=False):
        self._travel(self.plan.wait, force)
        self.view = self.photo = None
        self._say("back")

    def _do_home(self, force=False):
        self._travel(self.plan.home, force)
        self.view = self.photo = None
        self._say("home")
