"""빈 곳 촬영의 순서: 스캔으로 지도 만들기 → (자세 고르기 → 길 검사 → 이동 → 사진 → 지도 갱신) 되풀이 → 시작 자세. ROS를 직접 쓰지 않는다.

이동은 관절 이동뿐이고 mover가 작업 실행기에 부탁한다. 가는 동안 카메라로 길을 살펴, 비어 있던 곳에 무언가 나타나면 멈춰서 찍고
길을 다시 고른다. 카메라가 보지 않는 쪽(팔꿈치, 팔 뒤)에서 오는 사람과 물건은 알 수 없다.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from . import arm_model as arm
from .arm_mover import Stopped
from .free_space import Body, FreeSpace, GapPlanner, NEAR, to_base, way
from .json_files import save_json
from .look_plan import near, Refused
from .mosaic import gripper_mask, make_mosaic
from .scan_files import load_snaps, new_session, save_snap
from .scan_plan import USER
from .scan_run import COUNTDOWN_S, MOVED_DEG, RETURN_S, ScanRun
from .scene_picture import make_scene
from .wrist_camera import in_words, NoPicture

WATCH_S = 0.15                  # 가는 동안 이 간격으로 길을 살핀다
WATCH_FAR = 1000.0
NEW_POINTS, NEW_TIMES = 12, 2   # 이만큼의 점이 연달아 두 번 보여야 새 물건으로 본다
MOST_STOPS = 10                 # 새로 나타난 것 때문에 이만큼 멈췄으면 돌아간다
CROWDED, CROWDED_S = 5, 3.0     # 돌아갈 길이 막혔을 때 다시 찍어 볼 횟수와 간격
SAME_MM, SAME_DEG = 10.0, 2.0   # 스캔 사진의 카메라 자리와 설정 파일의 자세가 이보다 다르면 쓰지 않는다


class GapRun(ScanRun):
    def __init__(self, *args, seed=None):
        super().__init__(*args)
        self.room, self.seed = self.plan.scan.get("gaps"), seed
        self.ahead, self.something, self.looked, self.seen = None, False, 0.0, 0
        self.planner, self.known = None, None           # known: 채우고 싶은 곳 중 아는 비율 (처음, 지금)

    # ------------------------------------------------------------ 준비 ---
    def _scan(self):
        """바탕으로 쓸 스캔. 방금 한 테이블 스캔이어야 한다."""
        if not self.room:
            raise Refused("설정(scan.yaml)에 빈 곳 촬영(gaps)이 없습니다")
        for folder in self.store.scans():
            files = list(folder.glob("snaps/*/pose.json"))
            if len(files) >= 5:
                minutes = (time.time() - max(f.stat().st_mtime for f in files)) / 60
                if minutes > self.room["fresh_minutes"]:
                    raise Refused(f"마지막 스캔이 {minutes:.0f}분 전 것입니다. 그사이 물건이 옮겨졌을 수 있으니 테이블을 다시 스캔한 뒤 하세요")
                return folder
        raise Refused("먼저 테이블을 스캔하세요")

    def prepare(self):
        """움직이지 않고 지도와 계획을 만든다."""
        self.mover.check_free()
        now = self.mover.joints()
        if not self.plan.at_home(now):
            raise Refused("시작 자세에서만 할 수 있습니다. '시작 자세로 복귀'를 먼저 하세요")
        if self.plan.webcam is None:
            raise Refused("웹캠 위치를 먼저 보정하세요. 모르면 팔이 웹캠을 피할 수 없습니다")
        self.base = self._scan()
        snaps = [s for s in load_snaps(self.base) if not s.label.startswith(USER)]      # 사람을 찍은 사진은 쓰지 않는다
        poses, mount = self.plan.scan["poses"], self.camera.mount
        body, space = Body(mount), FreeSpace(self.room, self.plan.webcam)
        self.hidden, at = gripper_mask(snaps), self.plan.home
        for s in snaps:
            q = poses.get(s.label)
            if q is None or not self._same(arm.tool0(q) @ mount, s.T):
                raise Refused("스캔이 지금 설정의 자세와 다릅니다. 테이블을 다시 스캔하세요")
            space.carve(body, way(at, q, 4.0))
            at = q
        for s in snaps:
            space.add(s.depth, s.K, s.T, self.hidden, body.own(poses[s.label]))
        self.body, self.space = body, space
        self.planner = GapPlanner(space, body, self.room, self.plan.webcam, snaps[0].K, self.hidden.shape[::-1], self.plan.home, self.plan.speed, self.seed)
        self.known = [space.known()] * 2

    @staticmethod
    def _same(A, B):
        turn = np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))
        return np.linalg.norm(A[:3, 3] - B[:3, 3]) < SAME_MM and turn < SAME_DEG

    def check(self):
        """움직이지 않고 첫 자세까지 고른다. 갈 곳이 없으면 Refused"""
        self.prepare()
        first = self.planner.next()
        if first is None:
            raise Refused("안전하게 새로 찍을 수 있는 곳이 없습니다")
        return first

    # ------------------------------------------------------------ 이동 ---
    def _why(self):
        """이동하는 동안 되풀이해 불린다: 사람이 멈췄는지, 길에 새로 나타난 것이 있는지"""
        why = self.stop()
        if why or self.ahead is None or time.monotonic() - self.looked < WATCH_S:
            return why
        self.looked = time.monotonic()
        try:
            depth, K, T = self.camera.depth_now()
        except NoPicture as e:
            return f"가는 동안 카메라로 길을 볼 수 없어 멈췄습니다: {in_words(str(e))}"
        if depth.shape != self.hidden.shape:
            return "카메라 화면 크기가 스캔 때와 다릅니다"
        d = np.where(self.hidden, 0, depth)[::8, ::8]
        P = to_base(d, *np.nonzero((d > NEAR) & (d < WATCH_FAR)), K, T, 8)
        P = P[self.space.at(self.ahead, P, False)]
        if len(P):
            S, R = self.body.own(self.mover.joints())
            P = P[(np.linalg.norm(P[:, None] - S[None], axis=2) - R).min(1) > 40]
        self.seen = self.seen + 1 if len(P) > NEW_POINTS else 0
        self.something = self.seen >= NEW_TIMES
        return "길에 새로 나타난 것이 있어 멈췄습니다" if self.something else ""

    def _go(self, q, again=False):
        """검사하고 한 번 이동한다. 길에 새것이 나타나 멈췄으면 False"""
        now = self.mover.joints()
        if self.at is not None and not near(now, self.at, MOVED_DEG):
            raise Stopped("다른 곳(조그 창, HMI, 펜던트)에서 로봇을 움직였습니다. 주변을 확인하고 처음부터 다시 하세요")
        why = self.planner.blocked(now, q, again)
        if why:
            raise Stopped(f"길이 비어 있지 않습니다: {why}")
        self.plan.check_way(now, q)                     # 스캔과 같은 검사를 한 번 더
        self.ahead, self.something, self.seen = self.planner.watched(now, q), False, 0
        try:
            self.mover.move([float(v) for v in q], self.plan.speed, self._why)
        except Stopped:
            if not self.something or self.stop():
                raise
            self.at = None                              # 길 중간에 멈춰 있다
            return False
        finally:
            self.ahead = None
        self.at = [float(v) for v in q]
        return True

    def _shoot(self):
        """멈춘 자리에서 찍어 지도에 넣는다."""
        photo, q = self.photo(), self.mover.joints()
        if photo.depth.shape != self.hidden.shape:
            raise Stopped("카메라 화면 크기가 스캔 때와 다릅니다")
        new = self.space.add(photo.depth, photo.K, photo.T, self.hidden, self.body.own(q))
        self.planner.tried(q)
        self.known[1] = self.space.known()
        self.at = q
        return photo, new

    def _surprised(self):
        """가다가 새것을 봤다: 그 자리를 지나온 자세로 적고 찍는다."""
        self.planner.add(self.planner.here, self.mover.joints())
        self._shoot()

    # ------------------------------------------------------------ 순서 ---
    def run(self):
        """끝나면 시작 자세에 있다. (찍은 폴더, 사람에게 보여 줄 말)"""
        self.prepare()
        self.tell("COMPUTING", message="다음에 찍을 자리를 고르는 중")
        step, room = self.planner.next(), self.room
        if step is None:
            raise Refused("안전하게 새로 찍을 수 있는 곳이 없습니다")
        self.countdown(COUNTDOWN_S, "scan")
        self.at = self.plan.home
        self.session = new_session(self.store.root / "scans", "gaps")
        save_json(self.session / "base.json", dict(scan=self.base.name))
        end, count, stops = time.monotonic() + 60 * room["minutes"], 0, 0
        while step is not None:
            hops, parent, q, _ = step
            self.tell("MOVING", step=count + 1, total=room["photos"], word="gap")
            if self._along(hops) and self._go(q):
                self.planner.add(parent, q)
                self.tell("PHOTO", step=count + 1, total=room["photos"], word="gap")
                save_snap(self.session, count, f"gap {count + 1}", self._shoot()[0], joints=self.at)
                count += 1
            else:
                stops += 1
                self._surprised()
            if self.stop():
                raise Stopped(self.stop())
            if count >= room["photos"] or stops >= MOST_STOPS or time.monotonic() > end:
                break
            step = self.planner.next()
        self.tell("RETURNING", step=count, total=room["photos"])
        self._return()
        return self.session, f"{count}장을 더 찍었습니다. 아는 곳 {self.known[0]:.0%} → {self.known[1]:.0%}"

    def _along(self, hops):
        for k in hops:
            if not self._go(self.planner.nodes[k], again=True):
                return False
            self.planner.here = k
        return True

    def _return(self):
        """지금 지도에서 비어 있는 길로 돌아간다. 막혀 있으면(대개 사람) 잠시 뒤 다시 찍어 보고, 그래도 막히면 그 자리에 선다."""
        tries = 0
        while True:
            now = self.mover.joints()
            if self.plan.at_home(now):
                return
            stops = self.planner.home(np.array(now))
            if stops is None:
                tries += 1
                if tries > CROWDED:
                    raise Stopped("돌아갈 길이 비어 있지 않습니다. 주변을 확인하고 펜던트로 옮기세요")
                self.countdown(int(max(CROWDED_S, RETURN_S)), "back")
                self._shoot()
                continue
            for q in stops:
                if not self._go(q, again=True):
                    tries += 1
                    if tries > CROWDED:
                        raise Stopped("돌아가는 길에 계속 무언가 나타납니다. 주변을 확인하고 펜던트로 옮기세요")
                    self._surprised()
                    break

    def picture(self):
        """스캔과 새 사진을 합친 테이블·벽 그림. 시선 계산이 쓰는 원래 스캔은 바꾸지 않고 새 폴더에 만든다."""
        self.tell("COMPUTING", message="새 사진을 더해 테이블과 벽 사진을 만드는 중")
        snaps = [s for s in load_snaps(self.base) if not s.label.startswith(USER)] + load_snaps(self.session)
        for s in snaps:
            s.body = None if s.joints is None else self.body.own(s.joints)
        try:
            make_scene(self.session, snaps, make_mosaic(self.session, snaps, self.store.workspace()))
        except (ValueError, KeyError, cv2.error) as e:
            return f"새 그림은 만들지 못했습니다: {e}"
        return ""
