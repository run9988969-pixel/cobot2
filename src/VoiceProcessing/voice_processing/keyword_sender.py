"""통신 모듈. 명령 번호, 지시어 알림, 뽑은 키워드를 ROS2 토픽으로 보낸다."""
import json
import logging
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from voice_command_msgs.msg import VoiceCommand, VoiceThis

from voice_processing.settings import (
    COMMAND_TOPIC, COMMANDS, KEYWORD_TOPIC, TEXT_INPUT_TOPIC, THIS_TOPIC)

log = logging.getLogger("voice.ros")


class KeywordSender:
    def __init__(self, on_text):
        """on_text: /voice/text_input 으로 받은 문장을 넘겨줄 함수"""
        # Ctrl+C 는 main 이 처리한다.
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("voice_keyword_node")
        self.command_publisher = self.node.create_publisher(VoiceCommand, COMMAND_TOPIC, 10)
        self.this_publisher = self.node.create_publisher(VoiceThis, THIS_TOPIC, 10)
        self.publisher = self.node.create_publisher(String, KEYWORD_TOPIC, 10)
        self.node.create_subscription(
            String, TEXT_INPUT_TOPIC, lambda msg: on_text(msg.data), 10)
        self.thread = threading.Thread(target=self._spin, name="ros", daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            rclpy.spin(self.node)
        except ExternalShutdownException:
            pass

    def receivers(self):
        """지금 (명령, 키워드, 지시어) 토픽을 받고 있는 노드 수"""
        return (self.command_publisher.get_subscription_count(),
                self.publisher.get_subscription_count(),
                self.this_publisher.get_subscription_count())

    def send_command(self, sentence_id, name, text):
        """명령을 보내고 받는 노드 수를 돌려준다."""
        receivers = self.receivers()[0]
        message = VoiceCommand(
            stamp=self.node.get_clock().now().to_msg(), id=sentence_id,
            command=COMMANDS[name]["number"], name=name, text=text)
        self.command_publisher.publish(message)
        log.info("보냄 %s (받는 노드 %d개): %d %s",
                 COMMAND_TOPIC, receivers, message.command, name)
        return receivers

    def send_this(self, sentence_id, word, text):
        """지시어를 들었다고 true 를 보내고 받는 노드 수를 돌려준다."""
        receivers = self.receivers()[2]
        self.this_publisher.publish(VoiceThis(
            stamp=self.node.get_clock().now().to_msg(), id=sentence_id,
            data=True, word=word, text=text))
        log.info("보냄 %s (받는 노드 %d개): true %s", THIS_TOPIC, receivers, word)
        return receivers

    def send(self, text, objects, destinations):
        """키워드를 보내고 받는 노드 수를 돌려준다."""
        message = json.dumps(
            {"objects": objects, "destinations": destinations, "text": text,
             "stamp": time.time()}, ensure_ascii=False)
        receivers = self.receivers()[1]
        self.publisher.publish(String(data=message))
        log.info("보냄 %s (받는 노드 %d개): %s", KEYWORD_TOPIC, receivers, message)
        return receivers

    def close(self):
        rclpy.try_shutdown()
        self.thread.join(timeout=2)
