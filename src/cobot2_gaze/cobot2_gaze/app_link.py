"""앱과 ROS를 잇는 부분: 캘리브레이션 창의 일(ScanLink)에 시선 화면의 소식 받기와 키 보내기를 더한다. 로봇에 직접 명령하지 않는다."""

from __future__ import annotations

from cobot2_msgs.msg import GazeInput, GazeView, SceneState, VoiceStatus
from PyQt5 import QtCore
from sensor_msgs.msg import CompressedImage

from .scan_link import ScanLink
from .screen import INPUT, PICTURE, VIEW
from .table_scene_node import SCENE, VIEW as TABLE

VOICE = "/cobot2/voice_status"


class AppLink(ScanLink):
    view, scene, voice = QtCore.pyqtSignal(object), QtCore.pyqtSignal(object), QtCore.pyqtSignal(str)
    table, picture = QtCore.pyqtSignal(bytes), QtCore.pyqtSignal(str, bytes)      # picture: (이름, JPEG)

    def __init__(self, **kwargs):
        super().__init__("gaze_app", **kwargs)
        n = self.node
        self.inputs = n.create_publisher(GazeInput, INPUT, 20)
        n.create_subscription(GazeView, VIEW, lambda m: self.view.emit(m), 1)
        n.create_subscription(CompressedImage, PICTURE, lambda m: self.picture.emit(m.header.frame_id, bytes(m.data)), 2)
        n.create_subscription(SceneState, SCENE, lambda m: self.scene.emit(m), 1)
        n.create_subscription(CompressedImage, TABLE, lambda m: self.table.emit(bytes(m.data)), 1)
        n.create_subscription(VoiceStatus, VOICE, lambda m: self.voice.emit(m.state), 1)

    def tell(self, kind, **more):
        m = GazeInput(kind=kind, **more)
        m.header.stamp = self.node.get_clock().now().to_msg()
        self.inputs.publish(m)
