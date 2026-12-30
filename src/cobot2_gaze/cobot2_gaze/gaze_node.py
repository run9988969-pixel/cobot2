"""웹캠으로 보는 곳을 계산하고, 확정한 물건을 `/cobot2/gaze_selection`으로 보내는 노드.

로봇을 움직이지 않는다. 스페이스를 누르면 손목 카메라가 지금 보는 사진을 `/cobot2/segment_all`로 나눠 번호를 붙여 묻는다.
시선 모델이 있는 파이썬으로 실행한다: `<python> -m cobot2_gaze.gaze_node --ros-args -p data_dir:=<시선 자료 폴더>`
"""

from __future__ import annotations

from collections import deque
import math
import threading
import time

from cobot2_msgs.msg import SceneState
import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from .calibration import apply, Zero
from .data_store import DataStore
from .gaze_geometry import Beside, Dwell, hit, LastLook, pick
from .live_view import advice, GREEN, LiveView, NAMES, ORANGE
from .question import Question
from .segment_client import SegmentClient
from .selection import Selection
from .table_scene_node import SCENE, VIEW
from .wrist_camera import NoPicture, WristCamera

SMOOTH_S, TRAIL_S = 0.3, 1.5
STEADY_S, STEADY_N = 0.7, 8         # 스페이스를 누르면 바로 전 이만큼의 시선을 쓴다
PICK_DEG = 5.0
FEED_S = 3.0
WHY = [("no camera", "로봇 카메라가 꺼져 있습니다"), ("camera", "로봇 카메라 영상이 멈췄습니다"),
       ("robot pose", "로봇 위치를 받지 못하고 있습니다. 브링업을 확인하세요"), ("arm is moving", "로봇이 움직이는 중입니다. 멈춘 뒤 다시 하세요")]


def in_words(why):
    return next((k for w, k in WHY if w in why), why)


def to_objects(msg):
    """SceneState(SI) → 화면과 계산에 쓰는 mm, 도"""
    return [dict(id=o.id, x=1000 * o.position_m.x, y=1000 * o.position_m.y, height=1000 * o.height_m, size=(1000 * o.length_m, 1000 * o.width_m),
                 angle=math.degrees(o.yaw_rad), stale=o.stale, at_edge=o.at_edge) for o in msg.objects]


class GazeNode(Node):
    def __init__(self, tracker=None, **kwargs):
        """tracker: read(now) → (웹캠 사진, Look). 없으면 웹캠과 시선 모델을 켠다."""
        super().__init__("gaze_node", **kwargs)
        self.store = DataStore(self.declare_parameter("data_dir", "").value)
        self.user = self.declare_parameter("user", "").value or self.store.user()
        self.learning = self.declare_parameter("learn", True).value
        webcam = self.declare_parameter("webcam", "auto").value
        self.maps = m = self.store.maps()
        self.zero = None
        f = self.store.latest_calibration(self.user)
        if f is not None:
            self.zero = Zero.load(self.store, f, m.hfov)
        if tracker is None:
            from .gaze_model import WebcamGaze
            tracker = WebcamGaze(self.store, m, webcam)
        self.tracker = tracker
        self.beside = None if m.height is None else Beside(m.height, m.picture_box, m.px_mm, m.table_box, m.table_z)
        self.camera = WristCamera(self, self.store.table_setup()["T_tool0_camera"])
        self.segment, self.selection = SegmentClient(self), Selection(self, self.camera)
        self.scene, self.scene_t, self.picture, self.picture_t = None, 0.0, None, 0.0
        self.create_subscription(SceneState, SCENE, self._on_scene, 10)
        self.create_subscription(CompressedImage, VIEW, self._on_view, 1)
        self.view, self.dwell, self.was = LiveView(m), Dwell(), LastLook()
        self.looks, self.spots = deque(), deque()       # (Look, 로봇 기준 방향), (시각, 종류, 위치)
        self.question, self.hint, self.sure, self.count = None, (0.0, ""), None, deque(maxlen=30)
        self.get_logger().info(f"GazeNode ready | 사람 {self.user} | 시선 보정 {'있음' if self.zero else '없음'} | 스캔 {m.session} | 자료 {self.store.root}")

    # -------------------------------------------------------- 받는 것 ---
    def _on_scene(self, msg):
        self.scene, self.scene_t = msg, time.time()

    def _on_view(self, msg):
        self.picture, self.picture_t = msg, time.time()

    def objects(self, now):
        """(물체들, 문제, 테이블이 보이는 비율)"""
        if self.scene is None or now - self.scene_t > FEED_S:
            return [], "table_scene_node가 꺼져 있습니다", 0.0
        return to_objects(self.scene), in_words(self.scene.problem) if self.scene.problem else "", self.scene.seen_ratio

    # ------------------------------------------------------------ 시선 ---
    def way(self, look):
        """로봇 기준 시선 방향"""
        if self.zero is not None:
            return apply(self.zero.model, look.way_cam)
        g = self.maps.T_base_webcam[:3, :3] @ look.way_cam
        return g / np.linalg.norm(g)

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
    def ask(self, now):
        """스페이스: 지금 본 곳을 손목 카메라 사진에서 찾는다."""
        looks = list(self.looks)
        if len(looks) < STEADY_N:
            self.hint = now, "얼굴이 잘 안 보입니다. 한곳을 보면서 스페이스를 누르세요"
            return
        eye, way = self.middle(looks)
        try:
            photo = self.camera.photo()
        except NoPicture as e:
            self.hint = now, in_words(str(e))
            return
        if not photo.sees(eye, way):
            self.hint = now, "보신 곳이 로봇 카메라 화면 밖입니다. 로봇이 그쪽을 보게 한 뒤 다시 하세요"
            return
        yaw, pitch = np.median([(x.yaw, x.pitch) for x, _ in looks], axis=0)
        mid = min((x for x, _ in looks), key=lambda x: np.hypot(x.yaw - yaw, x.pitch - pitch))
        sample = dict(eye=mid.eye.round(1).tolist(), Rn=np.round(mid.Rn, 5).ravel().tolist(), yaw=float(yaw), pitch=float(pitch),
                      n=len(looks), head=np.round(mid.head, 4).tolist())
        self.question = Question(photo, eye, way, sample, now)
        self.segment.ask(photo, eye, way)

    def step_question(self, key, clicks, now):
        q = self.question
        if q.phase == "finding":
            a = self.segment.answer()
            if a is not None:
                q.result(a, now)
        for x, y in clicks:
            q.click(x, y)
        q.key(key, now)
        if not q.over:
            return
        self.segment.cancel()
        self.question = None
        self.looks.clear()
        if q.answer is None:
            return
        point = np.round(q.answer["point"], 1).tolist()
        self.selection.confirm(point, q.answer["name"])
        self.store.log_confirmed(user=self.user, session=self.maps.session, surface=q.surface, kind=q.answer["kind"], name=q.answer["name"],
                                 point=point, measured=True, cut=False, **q.sample)
        self.sure = now, q.surface, point, q.answer["name"]
        if self.zero is not None and self.learning:
            off, used = self.zero.learn(q.sample, point)
            self.get_logger().info(f"확정: {q.answer['name']}, 시선 오차 {off:.1f}도, 보정에 {'더함' if used else '쓰지 않음(너무 멂)'}")

    # ------------------------------------------------------------ 화면 ---
    def step(self, now):
        """웹캠 한 장을 처리하고 실시간 화면을 돌려준다."""
        frame, look = self.tracker.read(now)
        while self.looks and now - self.looks[0][0].t > STEADY_S:
            self.looks.popleft()
        while self.spots and now - self.spots[0][0] > TRAIL_S:
            self.spots.popleft()
        self.count.append(now)
        spot = None
        if look is not None:
            self.looks.append((look, self.way(look)))
            spot = self.where(look.eye, self.looks[-1][1])
            if spot:
                self.spots.append((now, *spot))
        objs, problem, seen = self.objects(now)
        found, recent = None, [x for x in self.looks if now - x[0].t <= SMOOTH_S]
        if look is not None:
            found, _, _ = pick(*self.middle(recent), objs, PICK_DEG, self.maps.table_z)
        held = self.dwell.add(now, found["id"] if found else None)
        target = next((o for o in objs if o["id"] == held), None) if held is not None else None
        self.was.add(now, spot[0] if spot else None, spot[1] if spot else None, target)
        return self.render(now, frame, look, spot, objs, problem, seen, target)

    def render(self, now, frame, look, spot, objs, problem, seen, target):
        picture, self.picture = self.picture, None
        if picture is not None:
            self.view.show_table(cv2.imdecode(np.frombuffer(bytes(picture.data), np.uint8), cv2.IMREAD_UNCHANGED))
        elif self.view.live and now - self.picture_t > FEED_S:
            self.view.show_table(None)
        near = [(k, p) for t, k, p in self.spots if now - t <= SMOOTH_S]
        shown = None
        if near:
            kinds = [k for k, _ in near]
            kind = max(set(kinds), key=kinds.count)
            shown = kind, np.median([p for k, p in near if k == kind], axis=0)
        wall, obj = self.was.get(now)
        text = advice(look is not None, spot, target, objs, problem, self.maps.old_webcam, self.zero is not None, seen)
        if self.sure and now - self.sure[0] < 5:
            text = f"확정했습니다: {self.sure[3]}", GREEN
        if now - self.hint[0] < 4:
            text = self.hint[1], ORANGE
        fps = (len(self.count) - 1) / max(1e-3, now - self.count[0]) if len(self.count) > 1 else 0.0
        info = f"초당 {fps:.0f}장    " + ("얼굴 없음" if look is None else "테이블과 벽 밖" if spot is None else
                                       f"{NAMES[spot[0]]} x {spot[1][0]:.0f} y {spot[1][1]:.0f} z {spot[1][2]:.0f}mm")
        return self.view.draw(text=text, trail=[(k, p) for _, k, p in self.spots], spot=shown, objects=objs, target=target,
                              was=(wall and (now - wall[0], wall[1]), obj and (now - obj[0], (obj[1]["x"], obj[1]["y"]))),
                              sure=self.sure and self.sure[1:3], webcam=None if frame is None else cv2.resize(frame, (320, 180)), info=info)


def run_window(node):
    """창과 키보드. 로봇에 보내는 명령은 없다."""
    live, ask, clicks = "gaze", "question", []
    cv2.namedWindow(live, cv2.WINDOW_NORMAL)
    cv2.setWindowTitle(live, "보고 있는 곳")
    shown = None
    while rclpy.ok():
        now = time.time()
        if node.question is None:
            if shown is not None:
                cv2.destroyWindow(ask)
                shown = None
            cv2.imshow(live, node.step(now))
            key = cv2.waitKey(1)
            if key in (27, ord("q"), ord("Q")):
                return
            if key == 32:
                node.ask(now)
            continue
        q = node.question
        state = q.phase, q.sel, q.note, len(q.found), id(q), str(q.found[-1]["point"]) if q.found else ""
        if state != shown:
            if shown is None:
                cv2.namedWindow(ask, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(ask, 1280, 810)
                cv2.setWindowTitle(ask, "여기가 맞나요?")
                cv2.setMouseCallback(ask, lambda e, x, y, *_: clicks.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
            shown = state
            cv2.imshow(ask, q.draw())
        key = cv2.waitKey(20)
        node.step_question(key, clicks, now)
        clicks.clear()


def main(args=None):
    rclpy.init(args=args)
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
        run_window(node)
    except KeyboardInterrupt:
        pass
    except (FileNotFoundError, RuntimeError) as e:
        raise SystemExit(str(e)) from e
    finally:
        cv2.destroyAllWindows()
        executor.shutdown()
        if spinner is not None:
            spinner.join(timeout=2.0)
        if node is not None:
            node.tracker.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
