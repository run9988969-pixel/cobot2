"""로봇이 저장된 자세 9곳을 돌고, 자세마다 렌즈를 바라보는 모습을 녹화하기

실행:  python3 record_poses.py --lap          (이동만 확인. 처음에는 자리를 비우고 이것부터)
       python3 record_poses.py --user P01     (녹화)
키:    Space = 다음 자세로 이동 / 녹화 시작,  R = 방금 자세 다시 녹화,  Q = 끝내기
       로봇이 움직이는 동안 Space 말고 다른 키(예: Enter)를 누르면 정지하고, Space로 이어서 갑니다.
결과:  recordings/<시각>_<이름>_poses/  color, depth, webcam 사진, frames.csv, meta.json
"""
import argparse
import csv
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from dsr_msgs2.srv import (CheckMotion, GetCurrentPosj, GetCurrentPosx, GetCurrentTcp, GetRobotMode,
                           GetRobotState, MoveJoint, MoveStop)
from rclpy.signals import SignalHandlerOptions

from gaze_config import PREFIX, TCP_NAME, WEBCAM
from record_lens import BASE, Camera, beep, screen, spin

SPEED = 10.0                    # 관절 속도, 가속도 (도/초). 처음에는 올리지 않기
MAX_START = 45.0                # 첫 자세까지 한 관절이 이보다 많이 돌아야 하면 시작하지 않음 (도)
WAIT, RECORD, SAVE_FPS = 0.5, 2.0, 10       # 버튼을 누른 뒤 기다리는 시간, 녹화 시간, 1초에 저장할 사진 수

# (이름, 안내, 관절 각도 J1~J6)
POSES = [
    ("left_bottom", "좌하단", [31.257, 28.642, 94.525, -72.961, 116.221, -142.841]),
    ("center_bottom", "아래 중앙", [27.115, 37.012, 80.408, -78.035, 114.222, -150.027]),
    ("right_bottom", "우하단", [24.017, 46.129, 63.977, -82.552, 112.688, -158.396]),
    ("right_top", "우상단", [21.933, 54.001, 27.875, -94.391, 111.336, -188.858]),
    ("center_top", "중앙 상단", [24.602, 39.300, 54.420, -89.594, 114.341, -176.122]),
    ("left_top", "좌상단", [30.201, 23.222, 79.823, -84.008, 119.315, -165.373]),
    # 아래 3곳은 손으로 맞춘 것이 아니라 계산한 자세. 벽 위쪽을 볼 때의 오차를 줄이려고 더 높은 곳을 추가함
    ("left_high", "좌 맨 위", [24.747, 16.577, 68.277, -93.694, 114.156, -185.861]),
    ("center_high", "중앙 맨 위", [19.641, 31.017, 47.272, -95.352, 108.594, -192.454]),
    ("right_high", "우 맨 위", [13.717, 45.529, 25.603, -95.600, 102.212, -199.267]),
]
CORNERS = [p for name in ("left_bottom", "right_bottom", "right_high", "left_high") for p in POSES if p[0] == name]
# 준비자세에서 시작하면 바로 돌지 않고, 먼저 위로 올라간 뒤 첫 자세로 가기 (낮게 지나가지 않게)
HOME = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
RAISED = [0.0, -5.0, 60.0, 0.0, 125.0, 0.0]
ORANGE, RED, GREEN = (255, 200, 90), (255, 90, 70), (120, 220, 120)


class Stop(Exception):
    """안전하지 않아 멈출 때"""


class Robot:
    def __init__(self, node):
        self.node, self.moving, self.target = node, False, None
        self.speed = SPEED
        names = {GetCurrentPosj: "aux_control/get_current_posj", GetCurrentPosx: "aux_control/get_current_posx",
                 GetCurrentTcp: "tcp/get_current_tcp", GetRobotMode: "system/get_robot_mode",
                 GetRobotState: "system/get_robot_state", CheckMotion: "motion/check_motion",
                 MoveJoint: "motion/move_joint", MoveStop: "motion/move_stop"}
        self.services = {kind: node.create_client(kind, PREFIX + name) for kind, name in names.items()}

    def call(self, kind, timeout=2.0, **values):
        client, end = self.services[kind], time.time() + timeout
        request = kind.Request(**values)
        while not client.service_is_ready():
            if time.time() > end:
                raise Stop(f"로봇 서비스가 없습니다: {client.srv_name} (roboton 확인)")
            time.sleep(0.02)
        future = client.call_async(request)
        while not future.done():
            if time.time() > end:
                raise Stop(f"로봇이 대답하지 않습니다: {client.srv_name}")
            time.sleep(0.002)
        result = future.result()
        if result is None or not result.success:
            raise Stop(f"로봇이 거절했습니다: {client.srv_name}")
        return result

    def joints(self):
        return np.array(self.call(GetCurrentPosj).pos)

    def position(self):
        return list(self.call(GetCurrentPosx, ref=0).task_pos_info[0].data[:6])

    def check_ready(self):
        self.call(GetCurrentPosj, timeout=8.0)
        servers = self.node.count_services(PREFIX + "motion/move_joint")
        if servers != 1:
            raise Stop(f"같은 이름의 로봇이 {servers}대 보입니다. 다른 조의 로봇이 움직일 수 있습니다.")
        tcp = self.call(GetCurrentTcp).info
        if tcp != TCP_NAME:
            raise Stop(f"TCP가 '{tcp}'입니다. '{TCP_NAME}'이어야 합니다.")
        if self.call(GetRobotMode).robot_mode != 1:
            raise Stop("로봇이 자동 모드가 아닙니다.")
        state = self.call(GetRobotState).robot_state
        if state != 1:
            raise Stop(f"로봇이 대기 상태가 아닙니다 (상태 {state}).")

    def near(self, pose, gap=3.0):
        return np.abs(self.joints() - np.array(pose)).max() < gap

    def start(self, target, most=MAX_START):
        """이동 명령만 보내고 바로 돌아오기. 도착은 arrived()로 확인. most = 한 관절이 돌아도 되는 최대 각도"""
        self.check_ready()
        here = self.joints()
        self.target = np.array(target)
        far = np.abs(self.target - here).max()
        if far > most and not self.near(RAISED) and not self.near(POSES[-1][2]):
            raise Stop(f"다음 자세까지 한 관절이 {far:.0f}도 돌아야 합니다. "
                       "준비자세로 보내거나 직접교시로 좌하단 근처에 옮긴 뒤 다시 켜세요.")
        self.begin = self.quiet = time.time()
        self.limit = self.begin + far / self.speed * 2 + 10
        self.last, self.moving = here, True
        self.call(MoveJoint, pos=self.target.tolist(), vel=self.speed, acc=self.speed, time=0.0, radius=0.0,
                  mode=0, blend_type=0, sync_type=1)

    def arrived(self):
        """이동 중이면 False, 목표에 멈췄으면 True, 이상하면 Stop"""
        state = self.call(GetRobotState).robot_state
        if state not in (1, 2):
            raise Stop(f"로봇이 멈췄습니다 (상태 {state}). 펜던트를 확인하세요.")
        here, now = self.joints(), time.time()
        if self.call(CheckMotion).status != 0 or np.abs(here - self.last).max() > 0.05:
            self.quiet, self.last = now, here
        elif now - self.quiet > 0.7 and now - self.begin > 1.2:
            left = np.abs(here - self.target).max()
            if left > 0.5:
                raise Stop(f"목표까지 {left:.1f}도 남기고 멈췄습니다.")
            self.moving = False
            return True
        if now > self.limit:
            raise Stop("이동 시간이 너무 오래 걸립니다.")
        return False

    def pause(self):
        """사람이 정지 키를 눌렀을 때. 정지를 확인하지 못하면 프로그램을 끝냄"""
        self.halt()
        if self.moving:
            raise Stop("정지를 확인하지 못했습니다.")
        time.sleep(0.5)

    def halt(self):
        """이동 명령을 보낸 뒤였다면 정지 명령 보내기"""
        if not self.moving:
            return
        try:
            self.call(MoveStop, stop_mode=2)
            self.moving = False
            print("로봇에 정지 명령을 보냈습니다.")
        except Stop as reason:
            print(f"정지 명령 실패: {reason} → 비상정지 버튼을 누르세요!")


class Webcam:
    def __init__(self, name):
        found = [p.parent.name for p in sorted(Path("/sys/class/video4linux").glob("video*/name"))
                 if name in p.read_text()]
        if not found:
            raise Stop(f"웹캠({name})을 찾지 못했습니다. USB를 확인하세요.")
        self.video = cv2.VideoCapture(f"/dev/{found[0]}", cv2.CAP_V4L2)
        self.video.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.data, self.on = None, True
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        while self.on:
            good, image = self.video.read()
            if good:
                self.data = (image, time.time())
            else:
                time.sleep(0.05)

    def latest(self):
        return self.data

    def close(self):
        self.on = False
        self.thread.join(timeout=3)
        self.video.release()


def wait_cameras(camera, webcam):
    end = time.time() + 10
    while time.time() < end and (camera.latest() is None or camera.k is None or webcam.latest() is None):
        time.sleep(0.1)
    if camera.latest() is None or camera.k is None:
        raise Stop("로봇 카메라 영상이 오지 않습니다. realsense를 확인하세요.")
    if webcam.latest() is None:
        raise Stop("웹캠 영상이 오지 않습니다. 다른 프로그램이 쓰고 있는지 확인하세요.")
    count = camera.count_publishers("/camera/color/image_raw")
    if count != 1:
        raise Stop(f"로봇 카메라가 {count}대 보입니다. 다른 컴퓨터의 영상이 섞일 수 있습니다.")


def with_webcam(image, webcam_image):
    """오른쪽 아래에 웹캠 화면을 작게 넣기 (screen()이 뒤집으므로 왼쪽에 붙임)"""
    view = image.copy()
    height, width = view.shape[0] // 4, view.shape[1] // 4
    view[-height:, :width] = cv2.resize(webcam_image, (width, height))
    return view


def run(camera, webcam, robot, args, out, rows, poses=POSES):
    step, state, since, last = 0, "go", 0.0, 0.0
    place = None
    paused = False                      # 가던 길에서 정지했는지
    raising = robot.near(HOME)          # 준비자세에서 시작하면 위로 올라가는 단계를 하나 더 거침
    cv2.namedWindow("record_poses", cv2.WINDOW_NORMAL)
    while True:
        image, depth, stamp = camera.latest()
        web, web_stamp = webcam.latest()
        now = time.time()
        fresh = now - stamp < 1.0 and now - web_stamp < 1.0
        name, title = poses[min(step, len(poses) - 1)][:2]
        head = f"{min(step + 1, len(poses))}/{len(poses)}  {title}"
        if raising:
            head = "출발 준비: 위로 올라가기"

        if state == "move" and robot.arrived() and raising:
            beep("message")
            print("위로 올라가기: 도착")
            raising, state = False, "go"
        elif state == "move" and not robot.moving:
            beep("message")
            print(f"{title}: 도착")
            state = "look"
            if args.lap:
                step += 1
                state = "done" if step == len(poses) else "go"
        elif state == "record" and not fresh:
            print(f"{title}: 카메라 영상이 끊겨 다시 녹화해야 합니다.")
            state = "look"
        elif state == "record" and now - since > WAIT + RECORD:
            if np.abs(robot.joints() - robot.last).max() > 0.1:
                raise Stop("녹화 중에 로봇이 움직였습니다.")
            beep("complete")
            print(f"{title}: 사진 {sum(r['step'] == name for r in rows)}장")
            step += 1
            state = "done" if step == len(poses) else "go"
        elif state == "record" and now - since > WAIT and stamp - last >= 1 / SAVE_FPS - 0.01:
            last = stamp
            file = f"{step + 1}_{name}_{sum(r['step'] == name for r in rows):03d}"
            cv2.imwrite(str(out / "color" / f"{file}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / "webcam" / f"{file}.jpg"), web, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / "depth" / f"{file}.png"), depth, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            rows.append(dict(file=file, step=name, lens=1, stamp=f"{stamp:.4f}", web_stamp=f"{web_stamp:.4f}",
                             **{key: round(value, 3) for key, value in zip("xyzabc", place)}))

        lines, color = {
            "go": ([head, "Space = 이 자세로 이동   R = 앞 자세 다시   Q = 끝"], ORANGE),
            "move": ([head, "로봇 이동 중!  Enter = 정지  (Space는 무시)"], RED),
            "look": ([head, "렌즈를 보고 Space   (소리가 날 때까지 계속 보기)"], ORANGE),
            "record": ([head, "녹화 중, 렌즈를 계속 보세요"], RED),
            "done": (["끝! Q를 누르세요"], GREEN),
        }[state]
        if not fresh:
            lines = lines + ["카메라 영상이 멈췄습니다"]
        if paused:
            lines = [head, "정지함.  Space = 이어서 가기   Q = 끝"]
        cv2.imshow("record_poses", screen(with_webcam(image, web), lines, color))
        key = cv2.waitKey(10) & 0xFF

        if state == "move":
            if key not in (255, ord(" ")):      # Space는 길게 누르면 반복 입력되므로 정지로 보지 않음
                print(f"{title}: 정지 키를 눌러 멈췄습니다 (키 번호 {key}).")
                robot.pause()
                state, paused = "go", True
        elif key == ord("q"):
            return
        elif key == ord(" ") and state == "go":
            goal = RAISED if raising else poses[step][2]
            robot.start(goal, 360.0 if paused else MAX_START)       # 이어서 갈 때는 가던 길 그대로임
            state, paused = "move", False
        elif key == ord(" ") and state == "look" and fresh:
            place, robot.last = robot.position(), robot.joints()
            rows[:] = [r for r in rows if r["step"] != name]
            state, since, last = "record", now, 0.0
        elif key == ord("r") and state in ("go", "done") and step > 0 and not args.lap and not paused:
            step, state = step - 1, "look"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="P01", help="실명 대신 쓸 이름 (예: P01)")
    parser.add_argument("--note", default="", help="메모 (예: 안경 있음)")
    parser.add_argument("--lap", action="store_true", help="녹화하지 않고 모든 자세를 이동만 해 보기")
    args = parser.parse_args()

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)      # Ctrl+C 때 정지 명령을 보내기 위해
    camera = Camera()
    thread = threading.Thread(target=spin, args=(camera,), daemon=True)
    thread.start()
    robot, webcam, rows, out = Robot(camera), None, [], None
    try:
        webcam = Webcam(WEBCAM)
        wait_cameras(camera, webcam)
        robot.check_ready()
        if not args.lap:
            out = BASE / "recordings" / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.user}_poses"
            for folder in ("color", "depth", "webcam"):
                (out / folder).mkdir(parents=True)
            size = camera.latest()[0].shape[1::-1]
            meta = dict(user=args.user, note=args.note, k=camera.k, size=size, tcp=TCP_NAME,
                        webcam_size=webcam.latest()[0].shape[1::-1], time=time.strftime("%Y-%m-%d %H:%M:%S"))
            (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
            print(f"로봇 카메라 {size[0]}x{size[1]}, 저장 위치 {out}")
        run(camera, webcam, robot, args, out, rows)
    except Stop as reason:
        print(f"\n멈춤: {reason}")
    except KeyboardInterrupt:
        print("\n멈춤: 사용자가 중단했습니다.")
    finally:
        robot.halt()
        cv2.destroyAllWindows()
        if webcam:
            webcam.close()
        rclpy.try_shutdown()
        thread.join(timeout=3)
    if rows:
        with open(out / "frames.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"사진 {len(rows)}장 저장: {out}")


if __name__ == "__main__":
    main()
