"""찍으며 맵 넓히기(빈 곳 촬영)의 순서: 처음 지도 만들기 → (자세 고르기 → 길 검사 → 이동 → 사진 → 지도 갱신) 되풀이 → 시작 자세. ROS를 직접 쓰지 않는다.

이동은 관절 이동뿐이고 mover가 작업 실행기에 부탁한다. 가는 동안 카메라로 길을 살펴, 비어 있던 곳에 무언가 나타나면 멈춰서 찍고
길을 다시 고른다. 처음 지도는 방금 한 스캔으로 만든다. 없거나 오래됐으면 시작 자세의 팔 둘레만 비었다고 보고(사람이 확인한다)
거기서 찍은 사진부터 붙여 간다. 더 찍을 곳이 거의 없을 때까지 스스로 이어 하고, 멈췄다가 다시 시켜도 앞서 넓힌 맵에서 이어 간다. 카메라가 보지 않는 쪽(팔꿈치, 팔 뒤)에서 오는 사람과 물건은 알 수 없다.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from . import arm_model as arm
from .arm_mover import Stopped
from .free_space import Body, FreeSpace, GapPlanner, NEAR, SMALL_STRIDES, STRIDES, to_base, way
from .json_files import read_json, save_json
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
ENOUGH, ENOUGH_OF = 0.01, 12    # 사진 12장을 더 찍는 동안 아는 곳이 1%도 늘지 않으면 마친다
FILM_EACH = 4                   # 이동 중 사진은 넷 중 하나만 남긴다 (약 1초에 한 장)
CROWDED, CROWDED_S = 5, 3.0     # 돌아갈 길이 막혔을 때 다시 찍어 볼 횟수와 간격
SAME_MM, SAME_DEG = 10.0, 2.0   # 스캔 사진의 카메라 자리와 설정 파일의 자세가 이보다 다르면 쓰지 않는다


class GapRun(ScanRun):
    def __init__(self, *args, seed=None):
        super().__init__(*args)
        self.room, self.seed = self.plan.scan.get("gaps"), seed
        self.ahead, self.something, self.looked, self.seen = None, False, 0.0, 0
        self.grown = None                               # 이어 갈 맵 폴더 (앞서 넓힌 것)
        self.planner, self.known = None, None           # known: 채우고 싶은 곳 중 아는 비율 (처음, 지금)

    # ------------------------------------------------------------ 준비 ---
    def _scan(self):
        """(이어 갈 폴더 또는 None, 가장 새로운 폴더 또는 None). 테이블 스캔과 앞서 넓힌 맵 가운데 마지막 사진이 가장 새로운 것"""
        if not self.room:
            raise Refused("설정(scan.yaml)에 빈 곳 촬영(gaps)이 없습니다")
        found = []
        for folder in [*self.store.scans(), *(self.store.root / "scans").glob("*_gaps")]:
            files = list(folder.glob("snaps/*/pose.json"))
            if len(files) >= 5:
                found.append((max(f.stat().st_mtime for f in files), folder))
        t, last = max(found, default=(0, None))
        return last if (time.time() - t) / 60 <= self.room["fresh_minutes"] else None, last

    def prepare(self):
        """움직이지 않고 지도와 계획을 만든다."""
        self.mover.check_free()
        now = self.mover.joints()
        if self.plan.webcam is None:
            raise Refused("웹캠 위치를 먼저 보정하세요. 모르면 팔이 웹캠을 피할 수 없습니다")
        if not self.plan.at_home(now):
            raise Refused("시작 자세에서만 할 수 있습니다")
        self.base, last = self._scan()
        self.grown = self.base if self.base is not None and self.base.name.endswith("_gaps") else None
        if self.grown:                                  # 그 맵의 바탕이 된 스캔. 시작 자세에서 넓힌 것이면 None
            scan = (read_json(self.grown / "base.json") or {}).get("scan")
            self.base = self.store.scan(scan) if scan else None
            last = self.base or self.grown
        snaps = [] if last is None else [s for s in load_snaps(last) if not s.label.startswith(USER)]      # 사람을 찍은 사진은 쓰지 않는다
        self.body, self.space = Body(self.camera.mount), FreeSpace(self.room, self.plan.webcam)
        self.hidden = gripper_mask(snaps) if snaps else None                # 그리퍼는 카메라와 함께 움직여 오래된 스캔에서도 자리가 같다
        first = self._from_home() if self.base is None else self._from_scan(snaps)
        for s in load_snaps(self.grown) if self.grown else []:
            self.space.carve(self.body, [s.joints])
            self.space.add(s.depth, s.K, s.T, self.hidden, self.body.own(s.joints))
        self.planner = GapPlanner(self.space, self.body, self.room, self.plan.webcam, first.K, self.hidden.shape[::-1], self.plan.home, self.plan.speed,
                                  self.seed, SMALL_STRIDES if self.base is None else STRIDES)
        if self.base is None:
            self.planner.tried(self.plan.home)
        self.known = [self.space.known()] * 2

    def _from_home(self):
        """스캔 없이: 팔 둘레와, 시작 자세에서 지금 보이는 곳만 안다."""
        photo, now = self.photo(), self.mover.joints()
        if self.hidden is None or self.hidden.shape != photo.depth.shape:
            self.hidden = np.zeros(photo.depth.shape, bool)
        self.space.carve(self.body, [now], self.room["clear_start"])
        self.space.add(photo.depth, photo.K, photo.T, self.hidden, self.body.own(now))
        self.first = photo, now
        return photo

    def _from_scan(self, snaps):
        """방금 한 스캔: 팔이 지나온 곳과 사진에서 본 곳을 안다."""
        poses, mount, body, space, at = self.plan.scan["poses"], self.camera.mount, self.body, self.space, self.plan.home
        for s in snaps:
            q = poses.get(s.label)
            if q is None or not self._same(arm.tool0(q) @ mount, s.T):
                raise Refused("스캔이 지금 설정의 자세와 다릅니다. 테이블을 다시 스캔하세요")
            space.carve(body, way(at, q, 4.0))
            at = q
        for s in snaps:
            space.add(s.depth, s.K, s.T, self.hidden, body.own(poses[s.label]))
        return snaps[0]

    @staticmethod
    def _same(A, B):
        turn = np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))
        return np.linalg.norm(A[:3, 3] - B[:3, 3]) < SAME_MM and turn < SAME_DEG

    def check(self):
        """움직이지 않고 첫 자세까지 고른다. 갈 곳이 없으면 Refused. 다른 자세면 시작 자세로 갈 수 있는지만 보고 None"""
        if self.away():
            if self.plan.webcam is None:
                raise Refused("웹캠 위치를 먼저 보정하세요. 모르면 팔이 웹캠을 피할 수 없습니다")
            self.mover.check_free()
            self.plan.check_home(self.mover.joints())
            return None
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
        self.camera.film = None if again else []        # 정밀 맵용. 지나온 길은 다시 찍지 않는다
        try:
            self.mover.move([float(v) for v in q], self.plan.speed, self._why)
        except Stopped:
            self.camera.film = None                     # 사람이 들어와 멈췄을 수 있다
            if not self.something or self.stop():
                raise
            self.at = None                              # 길 중간에 멈춰 있다
            return False
        finally:
            self.ahead = None
        self.keep_film(now, q, FILM_EACH)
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
        moved = self.away()
        if moved:
            self.check()
            self.countdown(COUNTDOWN_S, "home")
            self.tell("HOMING")
            self.move(self.plan.home)
            self.tell("HOMED")
        self.tell("COMPUTING", message="다음에 찍을 자리를 고르는 중")
        self.prepare()
        step, room = self.planner.next(), self.room
        if step is None:
            raise Refused("안전하게 새로 찍을 수 있는 곳이 없습니다")
        self.countdown(RETURN_S if moved else COUNTDOWN_S, "scan")
        self.at = self.plan.home
        self.session = self.grown or new_session(self.store.root / "scans", "gaps")
        end, count, stops, most = time.monotonic() + 60 * room["minutes"], 0, 0, room["photos"]
        before, grew, why = len(list(self.session.glob("snaps/*"))) if self.grown else 1, [self.known[1]], "더 찍을 곳이 없어 마쳤습니다"
        if self.grown:
            pass
        elif self.base:
            save_json(self.session / "base.json", dict(scan=self.base.name))
        else:
            save_snap(self.session, 0, "home", self.first[0], joints=self.first[1])
        while step is not None:
            hops, parent, q, _ = step
            self.tell("MOVING", step=count + 1, total=most, word="gap", message=f"아는 곳 {self.known[1]:.0%}")
            if self._along(hops) and self._go(q):
                self.planner.add(parent, q)
                self.tell("PHOTO", step=count + 1, total=most, word="gap")
                save_snap(self.session, before + count, f"gap {before + count}", self._shoot()[0], joints=self.at)
                count += 1
                grew.append(self.known[1])
            else:
                stops += 1
                self._surprised()
            if self.stop():
                raise Stopped(self.stop())
            if count >= most or time.monotonic() > end:
                why = "정해 둔 시간이나 장수가 다 되어 마쳤습니다. 다시 누르면 이어서 합니다"
                break
            if stops >= MOST_STOPS:
                why = "길에 새로 나타나는 것이 많아 마쳤습니다. 주변을 정리한 뒤 다시 누르면 이어서 합니다"
                break
            if len(grew) > ENOUGH_OF and grew[-1] - grew[-1 - ENOUGH_OF] < ENOUGH:
                why = "더 찍을 곳이 거의 없어 마쳤습니다"
                break
            step = self.planner.next()
        self.tell("RETURNING", step=count, total=most)
        self._return()
        return self.session, f"{count}장을 더 찍었습니다. 아는 곳 {self.known[0]:.0%} → {self.known[1]:.0%}. {why}"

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
        snaps = [s for s in load_snaps(self.base) if not s.label.startswith(USER)] if self.base else []
        snaps += load_snaps(self.session)
        for s in snaps:
            s.body = None if s.joints is None else self.body.own(s.joints)
        try:
            make_scene(self.session, snaps, make_mosaic(self.session, snaps, self.store.workspace()))
        except (ValueError, KeyError, cv2.error) as e:
            return f"새 그림은 만들지 못했습니다: {e}"
        return ""
