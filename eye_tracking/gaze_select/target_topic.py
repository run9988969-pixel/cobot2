"""확인한 물건의 위치를 토픽(/gazed_object)으로 내보내기. 로봇은 움직이지 않는다

형식: std_msgs/String 안에 JSON
  고른 물건이 있을 때  {"selected": true, "id": "...", "stamp": 확인한 시각(초), "view": "앞 서랍", "how": "yes",
                       "base_mm": [x, y, z], "camera_distance_mm": 494, "depth_filled": 0.98}
  없을 때             {"selected": false, "stamp": ..., "reason": "..."}
base_mm은 로봇 바닥 기준 위치(mm)로, 카메라에 보인 면의 가운데다. 물건 속 중심이나 집는 점이 아니다.
마지막 값을 보관하므로 나중에 켠 프로그램도 받는다 (받는 쪽 QoS: transient_local). 새로 바라보기 시작하면 selected가 false로 바뀐다.
"""
import json
import time

import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

TOPIC = "/gazed_object"     # /selected_object는 pick_lift.py가 바로 받는 토픽이라 쓰지 않음
NEAREST, FARTHEST = 250.0, 1000.0   # 깊이를 믿고 위치를 내보낼 카메라 거리 (mm)
FILLED = 0.6                # 물건 안에서 깊이가 재진 비율이 이보다 작으면 내보내지 않음


def make_message(view, number, folder, spot, camera, how, depth=None, mask=None):
    """보낼 내용. 깊이를 믿을 수 없으면 위치를 빼고 이유를 넣기"""
    far = float(np.linalg.norm(np.asarray(spot, float) - np.asarray(camera)[:3, 3]))
    if not NEAREST <= far <= FARTHEST:                 # 깊이를 못 재면 far가 숫자가 아니어서 여기로 옴
        return empty(f"카메라에서 {far:.0f} mm라 깊이를 믿기 어려움 ({NEAREST:.0f}~{FARTHEST:.0f} mm만 보냄)")
    message = dict(selected=True, id=f"{folder}_{number:02d}", stamp=time.time(), view=view, how=how,
                   base_mm=[round(float(v), 1) for v in spot], camera_distance_mm=round(far))
    if mask is not None:
        inside = depth[mask]
        message["depth_filled"] = round(float(((inside > NEAREST) & (inside < FARTHEST)).mean()), 2)
        if message["depth_filled"] < FILLED:
            return empty(f"물건의 {message['depth_filled'] * 100:.0f}%만 깊이가 재짐")
    return message


def cut_off():
    return empty("화면 끝에서 잘려 가운데를 알 수 없음")


def empty(reason):
    return dict(selected=False, stamp=time.time(), reason=reason)


class Sender:
    def __init__(self, node):
        keep = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = node.create_publisher(String, TOPIC, keep)
        self.clear("아직 고르지 않음")

    def send(self, message):
        self.publisher.publish(String(data=json.dumps(message, ensure_ascii=False)))
        if message["selected"]:
            x, y, z = message["base_mm"]
            print(f"  토픽 {TOPIC}: X {x:.0f}, Y {y:.0f}, Z {z:.0f} mm  (카메라에서 {message['camera_distance_mm']} mm)")

    def clear(self, reason):
        self.send(empty(reason))
