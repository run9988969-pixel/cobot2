"""앱 오른쪽의 두 카메라: 사용자 웹캠(시선 화살표)과 로봇팔 카메라. 받은 그림을 보여 줄 뿐이다."""

from __future__ import annotations

import time

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

from .scene_view import Picture

OLD_S = 2.0                     # 이보다 오래된 사진을 지금 것처럼 보이지 않는다
STYLE = """
QFrame#cameras { background: #0b0f17; border-left: 1px solid #3a4458; }
QFrame#cameras QLabel { color: #a9b4c8; font-size: 16px; background: transparent; }
QFrame#cameras QLabel#name { color: #f0f4fa; font-size: 18px; font-weight: 700; }
QFrame#cameras QLabel#view { background: #1c222e; border-radius: 10px; }
"""


class CameraViews(QtWidgets.QFrame):
    def __init__(self, reasons):
        """reasons: 이름 → 사진이 없을 때의 글을 돌려주는 함수"""
        super().__init__(objectName="cameras")
        self.setStyleSheet(STYLE)
        self.reasons, self.views, self.last = reasons, {}, {}
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(8)
        for name, title in (("webcam", "사용자 웹캠  ·  빨간 화살표가 보는 방향"), ("robot", "로봇팔 카메라")):
            view = self.views[name] = Picture()
            view.setObjectName("view")
            view.setWordWrap(True)
            self.last[name] = None
            lay.addWidget(QtWidgets.QLabel(title, objectName="name"))
            lay.addWidget(view)
            lay.addSpacing(10)
        lay.addStretch(1)
        self.set_width(420)
        self.timer = QtCore.QTimer(self, interval=500, timeout=self.check)
        self.timer.start()
        self.check()

    def set_width(self, wide):
        self.setFixedWidth(wide)
        for v in self.views.values():
            v.setFixedHeight((wide - 28) * 9 // 16)

    def put(self, name, data):
        self.last[name] = time.monotonic()
        self.views[name].put(data)

    def check(self):
        for name, view in self.views.items():
            if self.last[name] is None or time.monotonic() - self.last[name] > OLD_S:
                view.pic = QtGui.QPixmap()
                view.setText(self.reasons[name]())
                view.setAlignment(Qt.AlignCenter)
