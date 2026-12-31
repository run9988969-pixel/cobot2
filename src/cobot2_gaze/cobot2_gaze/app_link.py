"""앱과 ROS를 잇는 부분: 캘리브레이션 창의 일(ScanLink)에 시선 화면의 소식 받기와 키 보내기를 더한다. 로봇에 직접 명령하지 않는다."""

from __future__ import annotations

from cobot2_msgs.msg import GazeInput, GazeStatus, GazeView, SceneState, VoiceSentence, VoiceStatus
from PyQt5 import QtCore
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_srvs.srv import SetBool, Trigger

from .scan_link import ScanLink
from .screen import INPUT, PICTURE, VIEW, WEBCAM
from .table_scene_node import SCENE, VIEW as TABLE

VOICE, SENTENCE, LISTEN = "/cobot2/voice_status", "/cobot2/voice_sentence", "/cobot2/voice_listen"
STATUS = "/cobot2/gaze_status"
HALT = "/cobot2/emergency_stop"


class AppLink(ScanLink):
    view, scene, voice, sentence, status = (QtCore.pyqtSignal(object) for _ in range(5))
    voice_said, webcam = QtCore.pyqtSignal(str), QtCore.pyqtSignal(bytes)
    table, picture = QtCore.pyqtSignal(bytes), QtCore.pyqtSignal(str, bytes)      # picture: (이름, JPEG)

    def __init__(self, **kwargs):
        super().__init__("gaze_app", **kwargs)
        n = self.node
        self.webcam_sub = None
        self.inputs = n.create_publisher(GazeInput, INPUT, 20)
        n.create_subscription(GazeView, VIEW, lambda m: self.view.emit(m), 1)
        n.create_subscription(CompressedImage, PICTURE, lambda m: self.picture.emit(m.header.frame_id, bytes(m.data)), 2)
        n.create_subscription(SceneState, SCENE, lambda m: self.scene.emit(m), 1)
        n.create_subscription(CompressedImage, TABLE, lambda m: self.table.emit(bytes(m.data)), 1)
        n.create_subscription(VoiceStatus, VOICE, lambda m: self.voice.emit(m), 1)
        n.create_subscription(GazeStatus, STATUS, lambda m: self.status.emit(m), 10)
        self.stage = n.create_publisher(GazeStatus, STATUS, 10)
        n.create_subscription(VoiceSentence, SENTENCE, lambda m: self.sentence.emit(m), 30)
        self.voice_dir = n.declare_parameter("voice_dir", "").value
        self.listener, self.halter = n.create_client(SetBool, LISTEN), n.create_client(Trigger, HALT)

    def watch_webcam(self, on):
        """웹캠 그림(얼굴)은 보여 줄 때만 받는다. 받는 곳이 없으면 시선 노드도 보내지 않는다."""
        if on and self.webcam_sub is None:
            self.webcam_sub = self.node.create_subscription(CompressedImage, WEBCAM, lambda m: self.webcam.emit(bytes(m.data)), qos_profile_sensor_data)
        elif not on and self.webcam_sub is not None:
            sub, self.webcam_sub = self.webcam_sub, None
            self.node.destroy_subscription(sub)

    def tell(self, kind, **more):
        m = GazeInput(kind=kind, **more)
        m.header.stamp = self.node.get_clock().now().to_msg()
        self.inputs.publish(m)

    def tell_setup(self):
        """먼저 설정할 것이 있는지 묻는 중이라고 음성 노드에 알린다. 시선 노드가 꺼져 있을 때만 부른다."""
        m = GazeStatus(stage="setup")
        m.header.stamp = self.node.get_clock().now().to_msg()
        self.stage.publish(m)

    def listen(self, on):
        """음성 노드에 말하기(True)나 멈추기(False)를 부탁한다."""
        self._ask(self.listener, SetBool.Request(data=on), "음성", "음성 노드가 꺼져 있습니다", quiet=True)

    def halt(self):
        """작업 실행기에 로봇 정지를 부탁한다. 시선으로 움직이든 물건을 집는 중이든 멈춘다."""
        self._ask(self.halter, Trigger.Request(), "로봇 정지", "작업 실행기가 꺼져 있습니다. 비상정지 버튼을 누르세요!")

    def _ask(self, client, request, name, off, quiet=False):
        """quiet: 잘 되었으면 말하지 않는다."""
        if not client.service_is_ready():
            self.voice_said.emit(f"{name}: {off}")
            return

        def done(future):
            try:
                r = future.result()
                if not (quiet and r.success):
                    self.voice_said.emit(f"{name}: {r.message or ('요청함' if r.success else '받지 않았습니다')}")
            except Exception as e:                          # 부탁하는 사이에 꺼졌다
                self.voice_said.emit(f"{name}: 대답이 없습니다 ({type(e).__name__})")
        client.call_async(request).add_done_callback(done)
