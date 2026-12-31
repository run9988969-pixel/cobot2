"""웹캠으로 보는 곳을 계산하고, 확정한 물건을 `/cobot2/gaze_selection`으로 보내는 노드.

스페이스를 누르면 손목 카메라 사진을 `/cobot2/segment_all`로 나눠 번호를 붙여 묻는다.
move_robot이 꺼져 있으면(기본) 로봇이 지금 보는 사진을 쓴다. 켜면 로봇이 본 쪽으로 가서 찍고 돌아오며, 이동은 작업 실행기에 부탁한다.
창은 띄우지 않는다. 화면과 키는 앱(`gaze_app`)이 맡고, 앱이 이 노드를 켠다.
시선 모델이 있는 파이썬으로 실행한다: `<python> -m cobot2_gaze.gaze_node --ros-args -p data_dir:=<시선 자료 폴더>`
"""

from __future__ import annotations

from collections import deque
import os
import signal
import threading
import time

from ament_index_python.packages import get_package_share_directory
from cobot2_msgs.msg import GazeRequest, SceneState
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from .arm_mover import ArmMover
from .beep import beep
from .calibration import apply, Zero
from .data_store import DataStore
from .dot_pictures import draw_note
from .gaze_geometry import angle, Beside, Dwell, hit, pick, to_objects, vec
from .lens_looks import LensLooks
from .live_view import advice, BLUE, BROWN, GREEN, ORANGE, webcam_picture
from .look_flow import LookFlow
from .look_plan import load_look, LookPlan
from .place_question import PlaceQuestion
from .question import Question
from .robot_look import RobotLook
from .screen import AppScreen
from .segment_client import SegmentClient
from .selection import Selection
from .table_scene_node import SCENE
from .tuning import DotTest, Tuning
from .voice_link import VoiceLink
from .wrist_camera import in_words, NoPicture, WristCamera

STEADY_S, STEADY_N = 0.7, 8         # 스페이스를 누르면 바로 전 이만큼의 시선을 쓴다
FEED_S = 3.0
READY_S = 10.0                      # 작업 실행기와 카메라를 이만큼 기다린다. 없으면 보정이 이유를 알려 준다
WAIT_S = 3.0                        # start:=wait로 켜면 이만큼 알린 뒤 대기 자세로 간다. 그 사이 키나 "멈춰"로 그만둔다
AGAIN_S = 30.0                      # "로키"라고 다시 부른 뒤 로봇이 이보다 늦게 돌아오면 그곳을 보러 가지 않는다
SPOKEN = {getattr(GazeRequest, n): n for n in ("YES", "NUMBER", "DIRECTION", "CANCEL", "KEEP")}
LEVELS = {BLUE: "info", GREEN: "good", BROWN: "warn", ORANGE: "warn"}      # 안내 글의 색 → GazeView.level. 나머지는 빨강이다


class GazeNode(Node):
    def __init__(self, tracker=None, screen=None, **kwargs):
        """tracker: read(now) → (웹캠 사진, Look). 없으면 웹캠과 시선 모델을 켠다. screen: AppScreen 대신 쓸 것 (시험용)"""
        super().__init__("gaze_node", **kwargs)
        self.store = DataStore(self.declare_parameter("data_dir", "").value)
        self.user = self.declare_parameter("user", "").value or self.store.user()
        self.learning = self.declare_parameter("learn", True).value
        webcam = self.declare_parameter("webcam", "auto").value

        def number(name, value):
            return float(self.declare_parameter(name, value).value)
        self.smooth_s, self.pick_deg = number("smooth_s", 0.3), number("pick_deg", 5.0)
        self.tuning, self.seconds = Tuning(number("yaw_offset_deg", 0.0), number("pitch_offset_deg", 0.0)), number("seconds", 0.0)
        self.first = self.declare_parameter("start", "").value          # calibrate: 시선 보정만, test: 정확도 검사만 하고 끝내기, wait: 대기 자세로 가서 시작하기
        if self.first not in ("", "calibrate", "test", "wait"):
            raise RuntimeError(f"start는 calibrate, test, wait입니다: {self.first}")
        self.leaving_at = None                          # wait: 대기 자세로 떠날 때
        self.maps = m = self.store.maps(self.declare_parameter("session", "").value)
        self.zero = None
        f = self.store.latest_calibration(self.user)
        if f is not None:
            self.zero = Zero.load(self.store, f, m.hfov)
        elif not self.tuning.used and (bias := self.store.tested_bias(self.user)):
            self.tuning.yaw, self.tuning.pitch = bias
        if tracker is None:
            from .gaze_model import WebcamGaze
            tracker = WebcamGaze(self.store, m, webcam)
        if scale := number("face_scale", 0.0):          # 실제 눈까지의 거리 / 모델이 본 거리. 0이면 스캔 사진으로 구한 값
            tracker.scale = scale
        self.tracker, self.frame = tracker, None
        self.beside = None if m.height is None else Beside(m.height, m.picture_box, m.px_mm, m.table_box, m.table_z)
        self.camera = WristCamera(self, self.store.table_setup()["T_tool0_camera"])
        self.segment, self.selection = SegmentClient(self), Selection(self, self.camera)
        self.scene, self.scene_t = None, 0.0
        self.create_subscription(SceneState, SCENE, self._on_scene, 10)
        self.dwell = Dwell()
        self.looks, self.spots = deque(), deque()       # (Look, 로봇 기준 방향), (시각, 종류, 위치)
        self.question, self.hint, self.sure = None, (0.0, ""), None
        self.robot = self.flow = self.lens = None
        self.test = DotTest(m, self.store, beep)
        if self.declare_parameter("move_robot", False).value:
            look = self.declare_parameter("look_config", "").value or os.path.join(get_package_share_directory("cobot2_gaze"), "config", "look.yaml")
            plan = LookPlan(load_look(look), self.camera.mount, m.T_base_webcam[:3, 3], self.store.seen("around"), self.store.seen("surfaces"))
            self.robot = RobotLook(plan, ArmMover(self), self.camera, self.store, self.get_logger().info)
        self.screen = screen or AppScreen(self, self.robot, lambda: self.question is None and self.lens is None and self.flow is None and self.first != "test")
        self.voice = None
        if self.declare_parameter("voice", False).value:
            self.voice = VoiceLink(self, self.robot.stop if self.robot is not None else lambda: None)
        self.get_logger().info(f"GazeNode ready | 사람 {self.user} | 시선 보정 {'있음' if self.zero else '없음'} | 스캔 {m.session} | 자료 {self.store.root}")

    # -------------------------------------------------------- 받는 것 ---
    def _on_scene(self, msg):
        self.scene, self.scene_t = msg, time.time()

    def objects(self, now):
        """(물체들, 문제, 테이블이 보이는 비율)"""
        if self.scene is None or now - self.scene_t > FEED_S:
            return [], "table_scene_node가 꺼져 있습니다", 0.0
        return to_objects(self.scene), in_words(self.scene.problem) if self.scene.problem else "", self.scene.seen_ratio

    # ------------------------------------------------------------ 시선 ---
    def way(self, look):
        """로봇 기준 시선 방향"""
        return self.direction(look.Rn, look.yaw, look.pitch)

    def direction(self, Rn, yaw, pitch):
        cam = Rn.T @ vec(*self.tuning.shift(yaw, pitch))
        if self.zero is not None:
            return apply(self.zero.model, cam)
        g = self.maps.T_base_webcam[:3, :3] @ cam
        return g / np.linalg.norm(g)

    def read(self, now):
        """웹캠 한 장의 Look. 얼굴이 없으면 None"""
        self.frame, look = self.tracker.read(now)
        return look

    def where(self, eye, way):
        m = self.maps
        h = hit(eye, way, m.table_z, m.table_box, m.wall_x, m.wall_box, self.beside)
        return None if h is None else (h[1], h[2])

    @staticmethod
    def middle(looks):
        eye = np.median([x.eye for x, _ in looks], axis=0)
        way = np.median([g for _, g in looks], axis=0)
        return eye, way / np.linalg.norm(way)

    # ------------------------------------------------------------ 질문 ---
    def steady(self, now, looks, how="스페이스를 누르세요"):
        """(눈, 방향, 보정에 쓸 기록). 얼굴이 잘 안 보였으면 None"""
        if len(looks) < STEADY_N:
            self.hint = now, "얼굴이 잘 안 보입니다. 한곳을 보면서 " + how
            return None
        yaw, pitch = np.median([(x.yaw, x.pitch) for x, _ in looks], axis=0)
        mid = min((x for x, _ in looks), key=lambda x: np.hypot(x.yaw - yaw, x.pitch - pitch))
        return *self.middle(looks), dict(eye=mid.eye.round(1).tolist(), Rn=np.round(mid.Rn, 5).ravel().tolist(), yaw=float(yaw), pitch=float(pitch),
                                         n=len(looks), head=np.round(mid.head, 4).tolist())

    def ask(self, now):
        """스페이스: 본 곳을 손목 카메라 사진에서 찾는다. 로봇을 쓰면 먼저 그쪽으로 간다."""
        if self.robot is not None and self.robot.away:
            self.go("back", now)                        # 먼저 기다리는 자세로
            return
        look = self.steady(now, list(self.looks))
        if look is not None:
            self.look_at(look, now)

    def look_at(self, look, now, stay=False):
        """본 곳을 사진에서 찾기 시작한다. 시작하지 못하면 이유가 hint에 있고 False. stay: 테이블 물건을 확정하면 돌아오지 않는다"""
        eye, way, sample = look
        if self.robot is not None:
            self.flow = LookFlow(self.robot, lambda photo, before, whole: self.asked(photo, eye, way, sample, before, whole), now)
            self.flow.stay = stay
            self.flow.send("go", now, cmd="look", eye=eye, way=way)
            return True
        try:
            photo = self.camera.photo()
        except NoPicture as e:
            self.hint = now, in_words(str(e))
            return False
        if not photo.sees(eye, way):
            self.hint = now, "보신 곳이 로봇 카메라 화면 밖입니다. 로봇이 그쪽을 보게 한 뒤 다시 하세요"
            return False
        self.question = Question(photo, eye, way, sample, now)
        self.segment.ask(photo, eye, way)
        return True

    def asked(self, photo, eye, way, sample, before, whole):
        """로봇이 찍어 온 사진으로 묻는다. before: 카메라를 옮기기 전의 질문"""
        self.segment.ask(photo, eye, way)
        return Question(photo, eye, way, sample, time.time(), movable=True, whole=whole, tries=before.tries if before else 0)

    def go(self, cmd, now):
        """back: 기다리는 자세로, home: 준비자세로"""
        self.flow = LookFlow(self.robot, None, now)
        self.flow.send("back", now, cmd=cmd)

    def start_waiting(self, key, now, began):
        """start:=wait: 로봇과 카메라의 소식이 오면 잠시 알린 뒤 대기 자세로 간다. 이 키를 여기서 썼으면 True"""
        stops = self.voice.stops if self.voice is not None else 0
        if self.leaving_at is None:
            if self.flow is not None:                       # 그새 사람이 다른 일을 시켰다
                self.first = ""
            elif self.robot is None or now - began > READY_S:
                self.first, self.hint = "", (now, "로봇이나 카메라의 소식이 없어 대기 자세로 가지 않았습니다" if self.robot is not None else "")
            elif self.robot.ready():
                if self.robot.away:
                    self.leaving_at, self.stops_then = now + WAIT_S, stops
                    self.hint = now, "곧 로봇이 대기 자세로 갑니다. 비상정지를 손에 드세요. 막으려면 스페이스나 Esc를 누르세요"
                else:
                    self.first = ""
            return False
        if key == -1 and stops == self.stops_then and self.flow is None and now < self.leaving_at:
            return False
        go = key == -1 and stops == self.stops_then and self.flow is None
        self.first, self.leaving_at = "", None
        if go:
            self.go("back", now)
        elif self.flow is None:
            self.hint = now, "대기 자세로 가지 않았습니다"
        return key != -1

    # ------------------------------------------------------------ 음성 ---
    def hear(self, now, leaving=False):
        """말로 한 요청 하나를 처리하고 상태를 알린다. 키보드와 같은 길로 가며, 길이 위험할 때와 보정 중에는 듣지 않는다."""
        v = self.voice
        if v is None:
            return
        stops, m = v.stops, v.take()
        if self.flow is not None and self.flow.phase in ("stopped", "end"):
            v.forget()
        if m is not None and self.lens is None and not leaving:
            if m.action == GazeRequest.LOOK:
                self.hear_look(m, now)
            elif m.action == GazeRequest.HOME:
                self.hear_home(now)
            elif m.action == GazeRequest.LOOK_PLACE:
                self.hear_place(m, now)
            elif m.action in SPOKEN and self.question is not None:
                self.question.hear(SPOKEN[m.action], now, m.number, m.direction)
            if v.stops != stops:                        # 처리하는 사이에 멈추라고 했다
                v.stop()
        if self.lens is not None:
            v.report("other")
        elif self.question is not None:
            v.report(**self.question.state())
        elif self.flow is not None:
            v.report(self.flow.stage)
        else:
            v.report("moving" if self.leaving_at is not None else "start" if self.first == "wait" or self.robot is not None and self.robot.busy() else "idle", note=self.hint[1] if now - self.hint[0] < 4 else "")

    def hear_look(self, m, now):
        """로키: 말하기 시작한 때 보던 곳을 확인한다. 로봇이 다른 자세에 있으면 먼저 기다리는 자세로 돌아간다."""
        v, look = self.voice, self.steady(now, self.voice.looks_at(m.heard), "'로키'라고 말하세요")
        asking = self.question is not None and self.question.phase == "ask"
        if look is None or not asking and (self.flow is not None or self.question is not None or self.robot is not None and self.robot.busy()):
            v.finished("refused")
        elif self.robot is None:
            self.question = None
            if not self.look_at(look, now):
                v.finished("refused")
        elif asking:
            v.want = now, look
            self.flow.go_back(now)
        elif self.robot.away:
            v.want = now, look
            self.go("back", now)
        else:
            self.look_at(look, now, stay=True)          # 말로 시켰으면 이어서 집을 수 있게 그 자리에서 기다린다

    def hear_place(self, m, now):
        """들고 있는 물건을 내려놓을 곳 묻기: 말하기 시작한 때 보던 테이블 위의 점. 로봇은 움직이지 않는다."""
        v, look = self.voice, self.steady(now, self.voice.looks_at(m.heard), "'로키'라고 말하세요")
        asking = isinstance(self.question, PlaceQuestion)
        if look is None or self.flow is not None or self.question is not None and not asking or self.robot is not None and self.robot.busy():
            v.finished("refused")
            return
        try:
            photo = self.camera.photo()
        except NoPicture as e:
            self.hint = now, in_words(str(e))
            v.finished("no_camera")
            return
        self.question = PlaceQuestion(photo, *look, now, self.maps.table_z, self.maps.table_box)

    def hear_home(self, now):
        v = self.voice
        if self.robot is None:
            v.finished("refused")
        elif self.flow is not None:
            if self.flow.go_back(now):
                v.want, v.homing = None, True
        elif self.robot.busy():
            v.finished("refused")
        else:
            v.homing = True
            self.go("back", now)

    def tell_voice(self, f, now):
        """로봇 순서가 끝난 것을 알린다. 이어서 볼 곳이 있으면 보러 간다."""
        v = self.voice
        (want, v.want), (homing, v.homing) = (v.want, None), (v.homing, False)
        good = self.robot.state == "back" and not f.refused
        if want is not None and f.answered is None and good and now - want[0] < AGAIN_S:
            self.look_at(want[1], now, stay=True)
        elif homing:
            v.finished("home" if good else "refused")
        elif f.answered is not None and f.sent:
            v.finished("confirmed")
        elif f.refused and self.robot.status.get("camera"):
            v.finished("no_camera")
        elif f.refused or want is not None or not f.sent:
            v.finished("refused")
        elif f.question is not None:
            v.finished("cancelled")

    def step_flow(self, key, now, held=False):
        """로봇이 움직이는 동안의 키와 순서"""
        f = self.flow
        self.robot.beat()
        f.step(key, now, held)
        self.question = f.question if f.asking else None
        if not f.over:
            return
        self.flow = None
        self.looks.clear()
        if f.refused:
            self.hint = now + 6, f.refused
        if f.answered is not None:
            self.confirmed(f.answered, now, f.sent)
            if self.robot.left is not None:
                self.hint = now, "로봇이 이 자리에서 다음 말을 기다립니다. 돌려보내려면 '대기 자세로'라고 말하세요"
        if self.voice is not None:
            self.tell_voice(f, now)

    def calibrate(self, now):
        if self.robot is None:
            self.hint = now, "시선 보정은 로봇이 움직여야 합니다. 로봇 움직임을 고르고 다시 켜세요"
        else:
            self.lens = LensLooks(self.robot, Zero(self.store, self.user, self.maps.session, self.maps.hfov), beep,
                                  lambda **d: self.store.log_lens(user=self.user, session=self.maps.session, **d), now)

    def step_lens(self, key, now):
        """렌즈 보기 한 장면"""
        self.robot.beat()
        look = self.read(now)
        if look is not None:
            self.lens.add(look, now)
        self.lens.step(now, key, look is not None)
        if not self.lens.over:
            return look is not None
        if self.lens.answer is not None:
            self.zero = self.lens.answer
            self.tuning.yaw = self.tuning.pitch = 0.0
            self.sure, self.hint = None, (now, f"시선 보정을 새로 했습니다 (오차 평균 {np.mean(self.zero.errors):.1f}도)")
        self.lens = None
        self.looks.clear()
        return False

    # ------------------------------------------------------- 정확도 검사 ---
    def end_test(self):
        """검사를 끝내고 결과 그림을 돌려준다."""
        picture, _, text = self.test.finish(self.direction, self.user, self.zero is not None)
        self.get_logger().info(text)
        return draw_note("정확도를 재지 못했습니다", text.split("\n")) if picture is None else picture

    def step_question(self, key, clicks, now):
        q = self.question
        if q.phase == "finding":
            a = self.segment.answer()
            if a is not None:
                q.result(a, now)
        for x, y in clicks:
            q.click(x, y)
        q.key(key, now)
        if q.over or q.request:
            self.segment.cancel()
        if self.flow is not None:                       # 로봇을 쓰면 다음 순서는 step_flow가 정한다
            self.step_flow(-1, now)
            return
        if not q.over:
            return
        self.question = None
        self.looks.clear()
        if q.answer is not None:
            self.confirmed(q, now)
        if self.voice is not None:
            self.voice.finished("cancelled" if q.answer is None else "confirmed")

    def confirmed(self, q, now, tell=True):
        """확정한 물건을 알리고 보정에 더한다. tell=False: 로봇이 멈춘 상태라 다른 노드에 알리지 않는다."""
        point = np.round(q.answer["point"], 1).tolist()
        if q.answer["kind"] == "place":                 # 사람이 옮긴 점일 수 있어 시선 보정에는 쓰지 않는다
            self.selection.place_at(point)
            self.sure = now, q.surface, point, q.answer["name"]
            return
        if tell:
            self.selection.confirm(point, q.answer["name"])
            self.sure = now, q.surface, point, q.answer["name"]
        else:
            self.hint = now + 6, "로봇이 멈춰서 확정한 물건을 보내지 않았습니다. 다시 골라 주세요"
        s = q.sample
        off = angle(self.direction(np.array(s["Rn"]).reshape(3, 3), s["yaw"], s["pitch"]), np.array(point) - s["eye"])
        self.store.log_confirmed(user=self.user, session=self.maps.session, surface=q.surface, kind=q.answer["kind"], name=q.answer["name"],
                                 point=point, measured=True, cut=False, off_deg=round(off, 2), calibration=self.zero.file.name if self.zero else None,
                                 first=None if q.whole is not None else q.answer is q.found[0], offered=q.answer["kind"] == "thing", **s)
        if self.zero is not None and self.learning:
            off, used = self.zero.learn(q.sample, point)
            self.get_logger().info(f"확정: {q.answer['name']}, 시선 오차 {off:.1f}도, 보정에 {'더함' if used else '쓰지 않음(너무 멂)'}")

    # ------------------------------------------------------------ 화면 ---
    def watch(self, now):
        """웹캠 한 장의 (Look, 로봇 기준 방향). 음성을 쓰면 말하기 시작한 때의 시선을 찾을 수 있게 기억한다."""
        look = self.read(now)
        way = None if look is None else self.way(look)
        if look is not None and self.voice is not None:
            self.voice.seen(look, way)
        if self.frame is not None:
            self.screen.webcam(lambda: webcam_picture(self.frame, self.maps, look and look.eye, way))
        return look, way

    def step(self, now):
        """웹캠 한 장을 처리하고 실시간 화면을 앱에 보낸다."""
        look, way = self.watch(now)
        while self.looks and now - self.looks[0][0].t > STEADY_S:
            self.looks.popleft()
        while self.spots and now - self.spots[0][0] > self.smooth_s:
            self.spots.popleft()
        spot = None
        if look is not None:
            self.looks.append((look, way))
            spot = self.where(look.eye, way)
            if spot:
                self.spots.append((now, *spot))
        objs, problem, seen = self.objects(now)
        found, recent = None, [x for x in self.looks if now - x[0].t <= max(self.smooth_s, 1e-3)]
        if look is not None:
            found, _, _ = pick(*self.middle(recent), objs, self.pick_deg, self.maps.table_z)
        held = self.dwell.add(now, found["id"] if found else None)
        target = next((o for o in objs if o["id"] == held), None) if held is not None else None
        self.tell(now, look, way, spot, objs, problem, seen, target)

    def tell(self, now, look, way, spot, objs, problem, seen, target):
        """실시간 화면을 숫자로 보낸다. 앱이 그린다."""
        shown = None
        if self.spots:
            kinds = [k for _, k, _ in self.spots]
            kind = max(set(kinds), key=kinds.count)
            shown = kind, np.median([p for _, k, p in self.spots if k == kind], axis=0)
        text = advice(look is not None, spot, target, objs, problem, self.maps.old_webcam, self.zero is not None or self.tuning.used, seen)
        if self.sure and now - self.sure[0] < 5:
            text = f"확정했습니다: {self.sure[3]}", GREEN
        if now - self.hint[0] < 4:
            text = self.hint[1], ORANGE
        if self.flow is not None:
            text = self.flow.banner()
        self.screen.tell(eye=None if look is None else look.eye, way=way, spot=shown, target=target and target["id"], text=(text[0], LEVELS.get(text[1], "bad")),
                         sure=self.sure and self.sure[2], asking=self.flow is not None and self.flow.phase in ("near", "stopped", "end"))


def run_test(node):
    """정확도 검사 한 번: 볼 점을 보여 주고, 결과를 닫을 때까지 기다린다."""
    screen, shown = node.screen, None
    if node.test.start(time.time()):
        while rclpy.ok() and not node.test.run.over:
            now, r = time.time(), node.test.run
            r.step(now)
            look = node.read(now)
            if look is not None:
                r.add(look)
            if (r.k, r.taking) != shown:
                shown = r.k, r.taking
                screen.show("test", node.test.draw())
            if screen.key(1)[0] == 27:
                return
        picture = node.end_test()
    else:
        picture = draw_note("정확도 검사를 할 수 없습니다", [node.test.problem])
    screen.show("result", picture)
    while rclpy.ok() and screen.key(100)[0] not in (13, 27, 32):
        pass


def run_screen(node):
    """화면과 키보드"""
    ask, lens, clicks, screen = "question", "lens", [], node.screen
    shown, leaving, calibrating, start, first = None, False, False, time.time(), node.first
    alone = first == "calibrate"                        # 캘리브레이션 창이 보정만 시켰다
    if first == "test":
        run_test(node)
        return
    while rclpy.ok():
        now = time.time()
        if node.seconds and now - start > node.seconds:
            return
        if alone and first and (node.robot is None or node.robot.ready() or now - start > READY_S):
            first = ""
            node.calibrate(now)
            if node.lens is None:
                node.get_logger().error(node.hint[1])
                return
        node.hear(now, leaving)
        if node.lens is not None:
            if not calibrating:
                calibrating, face = True, False
            screen.show(lens, node.lens.draw(face))
            face = node.step_lens(screen.key(1)[0], now)
            if node.lens is None:
                calibrating = False
                if alone:
                    return
            continue
        if node.question is None:
            if shown is not None:
                screen.close(ask)
                shown = None
            node.step(now)
            key, arrow = screen.key(1)
            if node.first == "wait" and node.start_waiting(key, now, start):
                continue
            if node.flow is not None:                   # 로봇이 움직이는 동안 모든 키는 로봇의 것이다
                flow = node.flow
                node.step_flow(key, now, held=arrow is not None)
                if leaving and flow.over:
                    if node.robot.state == "home":
                        return
                    leaving = False
            elif key in (ord("q"), ord("Q")) and node.robot is not None:
                leaving = True
                node.go("home", now)
            elif key in (27, ord("q"), ord("Q")):
                return
            elif key == 32:
                node.ask(now)
            elif key in (ord("c"), ord("C")):
                node.calibrate(now)
            continue
        if node.voice is not None:
            node.watch(now)                             # 묻는 동안에도 다른 곳을 보고 "로키"라고 부를 수 있다
        q = node.question
        state = q.phase, q.sel, q.note, len(q.found), id(q), str(q.found[-1]["point"]) if q.found else ""
        if state != shown:
            if shown is None:
                screen.open(ask, lambda x, y: clicks.append((x, y)))
            shown = state
            screen.show(ask, q.draw())
        key, arrow = screen.key(20)
        if arrow:
            q.move(arrow)
        node.step_question(-1 if arrow else key, clicks, now)
        clicks.clear()


def main(args=None):
    # Ctrl+C나 종료 신호를 받아도 ROS 연결을 먼저 끊지 않는다. 끊기면 움직이는 로봇을 멈출 수 없다.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.default_int_handler)
    node, spinner, executor = None, None, SingleThreadedExecutor()
    try:
        node = GazeNode()
        executor.add_node(node)

        def spin():
            try:
                executor.spin()
            except ExternalShutdownException:
                pass
        spinner = threading.Thread(target=spin, daemon=True)
        spinner.start()
        run_screen(node)
    except KeyboardInterrupt:
        pass
    except (FileNotFoundError, RuntimeError) as e:
        raise SystemExit(str(e)) from e
    finally:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):        # 멈추는 중에 다시 눌러도 끊기지 않게
            signal.signal(s, signal.SIG_IGN)
        if node is not None and node.robot is not None and not node.robot.close():
            print("로봇이 멈춘 것을 확인하지 못했습니다. 아직 움직이면 비상정지를 누르세요!", flush=True)
        executor.shutdown()
        if spinner is not None:
            spinner.join(timeout=2.0)
        if node is not None:
            node.tracker.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
