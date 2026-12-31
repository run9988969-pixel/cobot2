"""테이블·벽을 촬영하고 웹캠 위치를 구하는 노드 (`/cobot2/run_scan`). 화면이 없고, 이동은 작업 실행기에 부탁한다.

요청을 받아야만 움직인다. 부른 쪽이 취소하거나 사라지면 로봇을 세운다. 얼굴을 찾으려면 mediapipe가 있는 파이썬이 필요하다:
`<python> -m cobot2_gaze.scan_node --ros-args -p data_dir:=<시선 자료 폴더>`
"""

from __future__ import annotations

import os
import signal
import threading
import time

from ament_index_python.packages import get_package_share_directory
from cobot2_msgs.action import RunScan
import cv2
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage

from .arm_mover import ArmMover, Stopped
from .beep import beep
from .data_store import DataStore
from .gap_run import GapRun
from .json_files import read_json
from .look_plan import load_look, LookPlan, Refused
from .scan_plan import load_scan, ScanPlan
from .scan_run import Failed, ScanRun
from .wrist_camera import WristCamera

ACTION, FACE_VIEW = "/cobot2/run_scan", "/cobot2/scan_view/compressed"
ALONE_S = 2.0                   # 부른 쪽이 이만큼 안 보이면 로봇을 세운다


class ScanNode(Node):
    def __init__(self, webcam=None, finder=None, sound=beep, **kwargs):
        """webcam() → WebcamFrames, finder() → 얼굴 찾기. 없으면 진짜를 켠다."""
        super().__init__("scan_node", **kwargs)
        self.store = DataStore(self.declare_parameter("data_dir", "").value)
        self.device = self.declare_parameter("webcam", "auto").value
        self.config = self.declare_parameter("scan_config", "").value or os.path.join(get_package_share_directory("cobot2_gaze"), "config", "scan.yaml")
        load_scan(self.config)
        self.look = load_look(self.declare_parameter("look_config", "").value or os.path.join(get_package_share_directory("cobot2_gaze"), "config", "look.yaml"))
        self.open_webcam, self.make_finder, self.sound, self.find = webcam or self._webcam, finder or self._finder, sound, None
        self.camera, self.mover = WristCamera(self, self.store.table_setup()["T_tool0_camera"]), ArmMover(self)
        self.pub = self.create_publisher(CompressedImage, FACE_VIEW, 1)
        self.lock, self.running, self.closing = threading.Lock(), False, False
        self.server = ActionServer(self, RunScan, ACTION, self.run, goal_callback=self._accept, cancel_callback=lambda _: CancelResponse.ACCEPT,
                                   callback_group=ReentrantCallbackGroup())
        self.get_logger().info(f"ScanNode ready | {ACTION} | 자료 {self.store.root}")

    def _webcam(self):
        from .gaze_model import find_webcam
        from .webcam_frames import webcam_problem, WebcamFrames
        device = find_webcam() if self.device == "auto" else self.device
        if device is None:
            raise RuntimeError(webcam_problem() or "웹캠을 찾지 못했습니다")
        return WebcamFrames(device, read_json(self.store.setting("camera_intrinsics.json")) or {})

    def _finder(self):
        from .webcam_pose import faces_finder
        try:
            return faces_finder(self.store.root / "face_landmarker.task")
        except ImportError as e:
            raise RuntimeError("이 파이썬에는 mediapipe가 없습니다. 시선 모델이 있는 파이썬으로 켜세요") from e

    def finder(self):
        self.find = self.find or self.make_finder()
        return self.find

    def _accept(self, _):
        with self.lock:
            if self.running or self.closing:
                return GoalResponse.REJECT
            self.running = True
            return GoalResponse.ACCEPT

    def _show(self, picture):
        msg = CompressedImage(format="jpeg")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        self.pub.publish(msg)

    def run(self, handle):
        try:
            return self._run(handle)
        finally:
            with self.lock:
                self.running = False

    def _run(self, handle):
        g, done, last = handle.request, RunScan.Result(), [time.monotonic()]
        log = self.get_logger().info

        def tell(stage, **more):
            handle.publish_feedback(RunScan.Feedback(stage=stage, **more))

        def stop():
            if self.closing:
                return "프로그램을 끝냅니다"
            if handle.is_cancel_requested:
                return "정지했습니다"
            if self.count_subscribers(ACTION + "/_action/feedback"):
                last[0] = time.monotonic()
            return "캘리브레이션 창이 사라져 멈췄습니다" if time.monotonic() - last[0] > ALONE_S else ""

        webcam = None
        places = self.store.webcam_places()
        make = GapRun if g.job in (g.CHECK_GAPS, g.GAPS) else ScanRun
        look = LookPlan(self.look, self.camera.mount, places[0], self.store.seen("around")) if places else None
        scan = make(ScanPlan(load_scan(self.config), places[0] if places else None, look), self.mover, self.camera, self.store, tell, stop, self.sound, self._show)
        try:
            parts = list(g.parts)
            if g.job in (g.CHECK, g.SCAN):
                tell("CHECK")
                if "webcam" in parts:                   # 웹캠과 얼굴 찾기가 안 되면 움직이기 전에 알아야 한다
                    self.finder()
                    webcam = self.open_webcam()
                scan.check(parts)
                if g.job == g.SCAN:
                    done.session = scan.scan(parts, webcam, self.find).name
                    done.message = scan.compute(parts, self.find, log)
            elif g.job == g.HOME:
                scan.home()
            elif g.job == g.CHECK_GAPS:
                tell("CHECK")
                first = scan.check()
                done.message = "먼저 시작 자세로 간 뒤에 찍습니다" if first is None else f"지금 아는 곳 {scan.known[0]:.0%}. 더 찍을 곳이 있습니다" + (". 앞서 넓힌 맵에서 이어 합니다" if scan.grown else "" if scan.base else ". 방금 한 스캔이 없어 시작 자세부터 조금씩 넓혀 갑니다")
            elif g.job == g.GAPS:
                tell("CHECK")
                session, done.message = scan.run()
                done.session = session.name
                done.message = f"{done.message} {scan.picture()}".strip()
            elif g.job == g.WEBCAM:
                done.session, done.message = g.session, scan.webcam_again(g.session, tuple(int(v) for v in g.webcam_pixel), self.finder(), log)
            elif g.job == g.CABLES:
                done.session, done.message = g.session, scan.cables(g.session)
            else:
                raise Refused(f"모르는 일입니다: {g.job}")
            done.success = True
        except Stopped as e:
            done.error_code, done.message = "CANCELED" if handle.is_cancel_requested else "STOPPED", str(e)
        except Refused as e:                            # 도중에 거절되면 움직이다 멈춘 것과 같다
            done.error_code, done.message = "STOPPED" if scan.at is not None else "REFUSED", str(e)
        except (Failed, FileNotFoundError, ValueError) as e:
            done.error_code, done.message = "FAILED", str(e)
        except RuntimeError as e:
            done.error_code, done.message = "STOPPED" if scan.at is not None else "REFUSED", str(e)
        finally:
            if webcam is not None:
                webcam.close()
        if scan.session is not None:
            done.session = scan.session.name
        done.face_failed = scan.face_failed
        done.away = g.job in (g.SCAN, g.HOME, g.GAPS) and not done.success and scan.away()
        log(f"스캔 끝 | 일 {g.job} {list(g.parts)} | {done.error_code or '성공'} {done.message}")
        if done.success:
            handle.succeed()
        elif handle.is_cancel_requested:
            handle.canceled()
        else:
            handle.abort()
        return done

    def close(self, seconds=8.0):
        """움직이고 있으면 세운다. 멈춘 것을 확인하면 True"""
        with self.lock:
            self.closing = True
        end = time.monotonic() + seconds
        while self.running and time.monotonic() < end:
            time.sleep(0.02)
        return not self.running


def main(args=None):
    # 종료 신호를 받아도 ROS 연결을 먼저 끊지 않는다. 끊기면 움직이는 로봇을 멈출 수 없다.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.default_int_handler)
    node, spinner, executor = None, None, MultiThreadedExecutor(num_threads=4)
    try:
        node = ScanNode()
        executor.add_node(node)

        def spin():
            try:
                executor.spin()
            except ExternalShutdownException:
                pass
        spinner = threading.Thread(target=spin, daemon=True)
        spinner.start()
        while spinner.is_alive():
            spinner.join(timeout=0.5)
    except KeyboardInterrupt:
        pass
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    finally:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, signal.SIG_IGN)
        if node is not None and not node.close():
            print("로봇이 멈춘 것을 확인하지 못했습니다. 아직 움직이면 비상정지를 누르세요!", flush=True)
        executor.shutdown()
        if spinner is not None:
            spinner.join(timeout=2.0)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
