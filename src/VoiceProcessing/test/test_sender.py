"""실제 ROS2 통신으로 보낸 명령이 그대로 도착하는지 확인한다. 로봇과 다른 도메인을 쓴다."""
import time

import rclpy
from voice_command_msgs.msg import VoiceCommand, VoiceThis

from voice_processing.settings import COMMAND_TOPIC, COMMANDS, THIS_TOPIC


def test_messages_arrive(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "97")
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    from voice_processing.keyword_sender import KeywordSender

    sender = KeywordSender(on_text=lambda text: None)
    context = rclpy.Context()
    rclpy.init(context=context)
    node = rclpy.create_node("test_receiver", context=context)
    executor = rclpy.executors.SingleThreadedExecutor(context=context)
    executor.add_node(node)
    got, this = [], []
    node.create_subscription(VoiceCommand, COMMAND_TOPIC, got.append, 10)
    node.create_subscription(VoiceThis, THIS_TOPIC, this.append, 10)
    try:
        deadline = time.monotonic() + 10
        while not (sender.receivers()[0] and sender.receivers()[2]) and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        settled = time.monotonic() + 1      # 받는 쪽도 연결을 마칠 시간 (Fast DDS 는 보내는 쪽보다 조금 늦다)
        while time.monotonic() < settled:
            executor.spin_once(timeout_sec=0.05)
        for number, name in enumerate(COMMANDS, 1):
            assert sender.send_command(number, name, f"해머를 {name}") == 1
        assert sender.send_this(4, "이거", "이거 옮겨줘") == 1
        while len(got) + len(this) < 4 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
    finally:
        sender.close()
        rclpy.shutdown(context=context)
    assert [(m.id, m.command, m.name, m.text) for m in got] == [
        (1, VoiceCommand.MOVE, "옮겨줘", "해머를 옮겨줘"),
        (2, VoiceCommand.PRESS, "눌러줘", "해머를 눌러줘"),
        (3, VoiceCommand.BRING, "가져와줘", "해머를 가져와줘")]
    assert all(m.stamp.sec > 0 for m in got)
    assert [(m.id, m.data, m.word, m.text) for m in this] == [(4, True, "이거", "이거 옮겨줘")]
    assert this[0].stamp.sec > 0
