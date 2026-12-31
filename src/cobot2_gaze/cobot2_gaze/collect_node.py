"""학습 자료 모으기: 웹캠과 시선 모델을 켜고, 볼 곳을 앱(`gaze_app`)에 보여 준다. 로봇은 쓰지 않는다.

앱이 이 노드를 켠다. 앱이 사라지면 끝난다. 얼굴 사진은 이 PC에만 저장하고 앱에도 보내지 않는다.
시선 모델이 있는 파이썬으로 실행한다: `<python> -m cobot2_gaze.collect_node --ros-args -p data_dir:=<시선 자료 폴더>`
"""

from __future__ import annotations

import signal
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from .calibration import apply, Zero
from .collect import draw_intro, finished, Round, ROUNDS, status
from .data_store import DataStore
from .dot_pictures import draw_look_here
from .dots import find_stickers, table_points
from .gaze_geometry import vec
from .screen import AppScreen

SPACE, ESC, BACK = (32, 13, 10), (27,), (8, ord("b"), ord("B"))
PICTURE = "collect"


class CollectNode(Node):
    def __init__(self, tracker=None, screen=None, **kwargs):
        """tracker, screen: GazeNode와 같다. tracker에는 face(마지막 얼굴 사진)와 scale도 있어야 한다."""
        super().__init__("gaze_collect", **kwargs)
        self.store = DataStore(self.declare_parameter("data_dir", "").value)
        webcam = self.declare_parameter("webcam", "auto").value
        self.maps = m = self.store.maps()
        self.dots, problem = table_points(m.table_img, m.picture_box, m.table_box)
        if problem:
            raise RuntimeError(problem)
        self.stickers = find_stickers(m.wall_img, m.wall_box, m.wall_x) if m.wall_img is not None else []
        self.user = self.store.user()
        self.file = self.store.latest_calibration(self.user)
        self.zero = Zero.load(self.store, self.file, m.hfov) if self.file else None
        if tracker is None:
            from .gaze_model import WebcamGaze
            tracker = WebcamGaze(self.store, m, webcam)
        self.tracker, self.screen = tracker, screen or AppScreen(self)

    def way(self, Rn, yaw, pitch):
        cam = Rn.T @ vec(yaw, pitch)
        return apply(self.zero.model, cam) if self.zero else self.maps.T_base_webcam[:3, :3] @ cam

    def new_round(self):
        folder = self.store.training / time.strftime("%Y%m%d_%H%M%S")
        folder.mkdir(parents=True)
        return Round(self.dots, self.stickers, self.maps.table_z, self.maps.T_base_webcam, self.way, folder)

    def end_round(self, c):
        place, how = ROUNDS[min(len(finished(self.store.training)), len(ROUNDS) - 1)]
        c.finish(user=self.user, place=place, how=how, session=self.maps.session, T_base_webcam=self.maps.T_base_webcam.tolist(), face_scale=self.tracker.scale,
                 hfov=self.maps.hfov, calibration=self.file.name if self.file else None)

    def draw(self, c, here):
        if c is None:
            return draw_intro(len(finished(self.store.training)), here)
        return draw_look_here(c.todo[0], c.done, self.dots, self.stickers, self.maps.picture_box, busy=c.busy, face=here, problem=c.problem)

    def clean(self):
        """한 곳도 보지 않고 그만둔 바퀴를 지운다."""
        for d in self.store.training.glob("*"):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()


def run_screen(node):
    clicks, c, shown, seen, wait = [], None, None, 0.0, 0.0
    node.screen.open(PICTURE, lambda x, y: clicks.append(1))
    while rclpy.ok():
        now = time.time()
        frame, look = node.tracker.read(now)
        if frame is None:
            time.sleep(0.01)
        seen = now if look is not None else seen
        here = now - seen < 0.5
        if c is not None:
            if look is not None:
                c.add(look, node.tracker.face, now)
            c.step(now)
            if not c.todo:
                node.end_round(c)
                c, shown, wait = None, None, now + 1.0             # 한 번 더 눌린 키가 다음 바퀴를 시작하지 않게
        state = (here,) if c is None else (c.todo[0], c.busy, here, c.problem, len(c.done))
        if state != shown:
            shown = state
            node.screen.show(PICTURE, node.draw(c, here))
        key = node.screen.key(1)[0]
        press = key in SPACE or bool(clicks)
        clicks.clear()
        if key in ESC:
            return
        if press and c is not None:
            c.press(now)
        elif press and here and now > wait:
            c = node.new_round()
        elif c is not None and key in BACK:
            c.back()


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.default_int_handler)
    node, spinner, executor = None, None, SingleThreadedExecutor()

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass
    try:
        node = CollectNode()
        executor.add_node(node)
        spinner = threading.Thread(target=spin, daemon=True)
        spinner.start()
        run_screen(node)
    except KeyboardInterrupt:
        pass
    except (FileNotFoundError, RuntimeError) as e:
        raise SystemExit(str(e)) from e
    finally:
        executor.shutdown()
        if spinner is not None:
            spinner.join(timeout=2.0)
        if node is not None:
            node.clean()
            print(status(node.store.training), flush=True)
            node.tracker.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
