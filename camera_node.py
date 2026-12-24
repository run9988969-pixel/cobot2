"""노드용: 카메라 토픽을 받고 결과 토픽을 보내기 (ROS는 여기에서만 사용)"""
import json
import threading
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from config import COLOR_TOPIC, DEPTH_TOPIC, INFO_TOPIC, RESULT_TOPIC


class CameraNode(Node):
    """같은 순간의 컬러와 깊이 사진을 보관하고, 결과를 토픽으로 보내기"""

    def __init__(self):
        super().__init__("live_object")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.data = None            # (컬러, 깊이, 찍은 시각)
        self.k = None               # 카메라 내부 값 (fx, fy, cx, cy)
        self.number = 0
        self.create_subscription(CameraInfo, INFO_TOPIC, self.on_info, qos_profile_sensor_data)
        color = Subscriber(self, Image, COLOR_TOPIC, qos_profile=qos_profile_sensor_data)
        depth = Subscriber(self, Image, DEPTH_TOPIC, qos_profile=qos_profile_sensor_data)
        self.sync = ApproximateTimeSynchronizer([color, depth], 10, 0.02)
        self.sync.registerCallback(self.on_images)
        self.publisher = self.create_publisher(String, RESULT_TOPIC, 10)

    def on_info(self, msg):
        self.k = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_images(self, color_msg, depth_msg):
        color = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8")
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        stamp = color_msg.header.stamp.sec + color_msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.data = (color, depth, stamp)
            self.number += 1

    def latest(self):
        with self.lock:
            return self.number, self.data

    def publish(self, info):
        self.publisher.publish(String(data=json.dumps(info, ensure_ascii=False)))


def spin(node):
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass
