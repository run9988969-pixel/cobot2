import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from std_msgs.msg import String
from dsr_msgs2.srv import (CheckMotion, GetCurrentPosx, GetCurrentTcp, GetRobotMode, GetRobotState,
                           GetToolForce, MoveLine, MoveStop)
from robot_control.onrobot import RG

# ===== 꼭 채워야 하는 값 =====
FLOOR_Z = 99            # 강의 샘플 캘리브레이션으로 계산한 작업대 높이 (mm)
# ===== 필요하면 바꾸는 값 =====
TCP_NAME = "GripperDA_v2"
CALIBRATION = Path.home() / "cobot2_ws/src/cobot2/robot_control/resource/T_gripper2camera.npy"
SPEED, SLOW = 30, 10    # 이동 속도, 내려갈 때 속도 (mm/s)
GRIP_DEPTH = 75         # 물체 윗면에서 손가락이 내려가는 깊이 (mm)
FLOOR_GAP = 8           # 작업대에서 최소한 띄울 높이 (mm)
ASK = False             # True로 바꾸면 단계마다 y를 물어봄
CLEARANCE = 80          # 물체 위에서 멈추는 높이 (mm)
LIFT = 100              # 들어 올리는 높이 (mm)
GRIP_FORCE = 100        # 잡는 힘 (100 = 10 N)
MAX_WIDTH = 95          # 잡을 수 있는 최대 폭 (mm)
MAX_PUSH = 15           # 내려가다 이만큼 힘이 변하면 멈춤 (N)
AREA_X, AREA_Y = (200, 650), (-350, 350)     # 로봇이 가도 되는 범위 (mm)
# ============================

PREFIX = "/dsr01/dsr_controller2/"


class Stop(Exception):
    """안전하지 않아 멈출 때"""


class Robot:
    def __init__(self):
        self.node = rclpy.create_node("pick_lift")
        self.info, self.arrived = None, 0.0
        self.moving = False         # 이동 명령을 보낸 뒤 도착을 확인하기 전까지 True
        self.node.create_subscription(String, "/selected_object", self.on_object, 10)
        names = {GetCurrentPosx: "aux_control/get_current_posx",
                 GetToolForce: "aux_control/get_tool_force",
                 GetCurrentTcp: "tcp/get_current_tcp",
                 GetRobotMode: "system/get_robot_mode",
                 GetRobotState: "system/get_robot_state",
                 CheckMotion: "motion/check_motion",
                 MoveLine: "motion/move_line", MoveStop: "motion/move_stop"}
        self.services = {t: self.node.create_client(t, PREFIX + n) for t, n in names.items()}

    def on_object(self, msg):
        self.info, self.arrived = json.loads(msg.data), time.time()

    def call(self, kind, timeout=3.0, **values):
        client = self.services[kind]
        if not client.wait_for_service(timeout_sec=timeout):
            raise Stop(f"로봇 서비스가 없습니다: {client.srv_name} (roboton 확인)")
        request = kind.Request()
        for key, value in values.items():
            setattr(request, key, value)
        future = client.call_async(request)
        end = time.time() + timeout
        while not future.done():
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if time.time() > end:
                raise Stop(f"로봇이 대답하지 않습니다: {client.srv_name}")
        result = future.result()
        if result is None or not result.success:
            raise Stop(f"로봇이 거절했습니다: {client.srv_name}")
        return result

    def position(self):
        return list(self.call(GetCurrentPosx, ref=0).task_pos_info[0].data[:6])

    def push(self):
        return np.array(self.call(GetToolForce, ref=0).tool_force[:3])

    def stop(self):
        self.call(MoveStop, stop_mode=2)
        self.moving = False

    def check_ready(self):
        others = {"robot_control_node", "pick_and_place"} & set(self.node.get_node_names())
        if others:
            raise Stop(f"다른 로봇 프로그램이 켜져 있습니다: {', '.join(others)}")
        tcp = self.call(GetCurrentTcp).info
        if tcp != TCP_NAME:
            raise Stop(f"TCP가 '{tcp}'입니다. '{TCP_NAME}'이어야 합니다.")
        if self.call(GetRobotMode).robot_mode != 1:
            raise Stop("로봇이 자동 모드가 아닙니다.")
        state = self.call(GetRobotState).robot_state
        if state != 1:
            raise Stop(f"로봇이 대기 상태가 아닙니다 (상태 {state}).")

    def move(self, target, speed, watch_push=False):
        """목표까지 가면서 상태와 힘을 계속 확인하기"""
        start = self.position()
        base_push = self.push() if watch_push else None
        far = math.dist(start[:3], target[:3])
        limit = time.time() + far / speed * 2 + 15
        self.moving = True
        self.call(MoveLine, pos=[float(v) for v in target], vel=[float(speed), 20.0],
                  acc=[float(speed), 20.0], time=0.0, radius=0.0, ref=0, mode=0,
                  blend_type=0, sync_type=1)
        begin = quiet = time.time()
        last = start
        while True:
            state = self.call(GetRobotState).robot_state
            if state not in (1, 2):
                raise Stop(f"로봇이 멈췄습니다 (상태 {state}). 펜던트를 확인하세요.")
            if watch_push:
                change = float(np.linalg.norm(self.push() - base_push))
                if change > MAX_PUSH:
                    raise Stop(f"무언가에 닿은 것 같습니다 (힘 변화 {change:.0f} N).")
            # 상태 번호는 이동 중에도 1(대기)일 수 있어, 실제 위치가 변하는지로 판단
            here = self.position()
            busy = self.call(CheckMotion).status != 0
            if busy or max(pose_gap(here, last)) > 0.2:
                quiet, last = time.time(), here
            elif time.time() - quiet > 0.7 and time.time() - begin > 1.2:
                left, twist = pose_gap(here, target)
                if left < 2 and twist < 2:
                    self.moving = False
                    return
                raise Stop(f"목표까지 {left:.0f} mm, {twist:.0f}도 남기고 멈췄습니다.")
            if time.time() > limit:
                raise Stop("이동 시간이 너무 오래 걸립니다.")

    def read_object(self):
        """고른 물체를 여러 번 재서 흔들리지 않는지 확인하기"""
        samples, last, end = [], None, time.time() + 5
        while len(samples) < 8 and time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if self.info is None or self.info["stamp"] == last:
                continue
            last = self.info["stamp"]
            if abs(time.time() - last) < 1.0 and self.info["visible"] and "camera_mm" in self.info:
                samples.append(self.info)
        if len(samples) < 8:
            raise Stop("고른 물체의 최신 값이 오지 않습니다. live_object.py에서 물체를 클릭하세요.")
        places = np.array([s["camera_mm"] for s in samples])
        if np.ptp(places, axis=0).max() > 8 or len({s["name"] for s in samples}) > 1:
            raise Stop("물체 위치가 흔들립니다. 물체와 로봇이 멈춘 뒤 다시 하세요.")
        middle = dict(samples[-1])
        middle["camera_mm"] = np.median(places, axis=0)
        for key in ("height_mm", "width_mm", "side_mm"):
            middle[key] = float(np.median([s[key] for s in samples]))
        return middle


def pose_matrix(pose):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("ZYZ", pose[3:], degrees=True).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def pose_gap(a, b):
    """두 자세의 차이 (거리 mm, 각도)"""
    turn = pose_matrix(a)[:3, :3].T @ pose_matrix(b)[:3, :3]
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(turn) - 1) / 2))))
    return math.dist(a[:3], b[:3]), angle


def make_plan(robot):
    """움직이기 전에 모든 위치를 계산하고 안전한지 검사하기"""
    before = robot.position()
    item = robot.read_object()
    now = robot.position()
    if math.dist(before[:3], now[:3]) > 1:
        raise Stop("로봇이 움직이는 중입니다. 멈춘 뒤 다시 하세요.")
    tool = pose_matrix(now)
    if tool[2, 2] > -math.cos(math.radians(3)):
        raise Stop("그리퍼가 똑바로 아래를 향하지 않습니다. 준비자세로 바꾸세요.")

    spot = (tool @ np.load(CALIBRATION) @ np.append(item["camera_mm"], 1))[:3]
    table_z = spot[2] - item["height_mm"]
    longer = FLOOR_Z - table_z
    if not -15 < longer < 70:
        raise Stop(f"FLOOR_Z가 카메라로 본 작업대 높이({table_z:.0f})와 너무 다릅니다. 다시 재세요.")

    height, width = item["height_mm"], item["width_mm"]
    tip = max(height - GRIP_DEPTH, FLOOR_GAP)           # 작업대에서 손가락 끝까지의 높이
    if height < FLOOR_GAP + 7:
        raise Stop(f"물체가 너무 낮습니다 ({height:.0f} mm).")
    if not 5 < width < MAX_WIDTH:
        raise Stop(f"잡을 수 없는 폭입니다 ({width:.0f} mm).")
    if item["side_mm"] > tip - 3 and item["side_mm"] > 5:
        raise Stop(f"손가락이 내려갈 자리에 다른 물체가 있습니다 (높이 {item['side_mm']:.0f} mm).")
    if not (AREA_X[0] < spot[0] < AREA_X[1] and AREA_Y[0] < spot[1] < AREA_Y[1]):
        raise Stop(f"정한 범위 밖입니다: X {spot[0]:.0f}, Y {spot[1]:.0f}")

    turn = [now[3], now[4], now[5] + item["angle_deg"]]
    x, y = float(spot[0]), float(spot[1])
    grip_z = FLOOR_Z + tip
    above_z = FLOOR_Z + height + CLEARANCE
    travel_z = max(now[2], above_z)
    print(f"\n물체: {item['name']}  높이 {height:.0f}  폭 {width:.0f}  돌리는 각도 {item['angle_deg']}도")
    print(f"잡을 위치: X {x:.0f}, Y {y:.0f}, Z {grip_z:.0f}  (작업대에서 손가락 끝까지 {tip:.0f} mm)")
    print(f"손가락이 등록된 TCP보다 {longer:.0f} mm 긴 것으로 계산됨")
    return dict(up=[now[0], now[1], travel_z] + now[3:], over=[x, y, travel_z] + turn,
                above=[x, y, above_z] + turn, grip=[x, y, grip_z] + turn,
                lift=[x, y, max(grip_z + LIFT, above_z)] + turn)


def ask(text):
    if not ASK:
        print(text)
        return
    if input(f"{text}  계속하려면 y: ").strip().lower() != "y":
        raise Stop("사용자가 취소했습니다.")


def wait_gripper(gripper):
    time.sleep(0.5)
    end = time.time() + 8
    while gripper.get_status()[0]:
        if time.time() > end:
            raise Stop("그리퍼가 끝나지 않습니다.")
        time.sleep(0.2)


def holding(gripper):
    return bool(gripper.get_status()[1]) and gripper.get_width() > 3


def pick(robot):
    if FLOOR_Z is None:
        raise Stop("FLOOR_Z가 비어 있습니다. 먼저 --floor 로 재세요.")
    robot.check_ready()
    gripper = RG("rg2", "192.168.1.1", "502")
    if not gripper.connected:
        raise Stop("그리퍼에 연결할 수 없습니다.")
    plan = make_plan(robot)

    ask("\n[1/4] 비상정지 버튼을 잡으세요. 그리퍼를 열고 물체 위로 갑니다.")
    gripper.open_gripper()
    wait_gripper(gripper)
    robot.move(plan["up"], SPEED)
    robot.move(plan["over"], SPEED)
    robot.move(plan["above"], SPEED)
    ask("[2/4] 손가락 사이에 물체가 오나요? 천천히 내려갑니다.")
    robot.move(plan["grip"], SLOW, watch_push=True)
    ask("[3/4] 그리퍼를 닫습니다.")
    gripper.close_gripper(GRIP_FORCE)
    wait_gripper(gripper)
    if not holding(gripper):
        gripper.open_gripper()
        wait_gripper(gripper)
        robot.move(plan["above"], SLOW)
        raise Stop("잡지 못했습니다. 그리퍼를 열고 올라왔습니다.")
    ask("[4/4] 들어 올립니다.")
    robot.move(plan["lift"], SPEED)
    print("집어 올렸습니다!" if holding(gripper) else "올라오다 놓친 것 같습니다.")

    ask("\n제자리에 내려놓을까요?")
    robot.move(plan["grip"], SLOW, watch_push=True)
    gripper.open_gripper()
    wait_gripper(gripper)
    robot.move(plan["above"], SPEED)
    print("내려놓았습니다.")


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    robot = Robot()
    try:
        if "--floor" in sys.argv:       # 읽기만 하고 움직이지 않음
            print(f"FLOOR_Z = {robot.position()[2]:.1f}")
        elif "--check" in sys.argv:     # 계산만 하고 움직이지 않음
            if FLOOR_Z is None:
                raise Stop("FLOOR_Z가 비어 있습니다. 먼저 --floor 로 재세요.")
            make_plan(robot)
            print("계산만 했습니다. 로봇은 움직이지 않았습니다.")
        else:
            pick(robot)
    except (Stop, ConnectionError) as reason:
        print(f"\n멈춤: {reason}")
        halt(robot)
    except (KeyboardInterrupt, EOFError):
        print("\n멈춤: 사용자가 중단했습니다.")
        halt(robot)
    finally:
        robot.node.destroy_node()
        rclpy.try_shutdown()


def halt(robot):
    """이동 명령을 보낸 뒤였다면 무조건 정지 명령 보내기"""
    if not robot.moving:
        return
    try:
        robot.stop()
        print("로봇에 정지 명령을 보냈습니다.")
    except Stop as reason:
        print(f"정지 명령 실패: {reason} → 비상정지 버튼을 누르세요!")


if __name__ == "__main__":
    main()
