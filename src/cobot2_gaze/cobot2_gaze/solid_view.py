"""3D 맵(solid_map.py)을 마우스로 돌려 보는 화면. 보여 주기만 하고 로봇에는 아무것도 시키지 않는다.

그래픽카드로 그린다. PyQt5에 없는 그리기 함수 몇 개만 시스템의 OpenGL에서 바로 부른다.
"""

from __future__ import annotations

import ctypes
from ctypes.util import find_library

import numpy as np
from PyQt5 import QtGui, QtWidgets
from PyQt5.QtCore import Qt

FLOAT, BYTE, TRIANGLES, DEPTH_TEST, CLEAR = 0x1406, 0x1401, 0x0004, 0x0B71, 0x4100
START = dict(yaw=-80.0, pitch=43.0, far=1950.0, at=(400.0, 250.0, 60.0))      # 사람 뒤에서 내려다보는 자리
VERTEX = """attribute vec3 at; attribute vec4 paint; uniform mat4 view; varying vec3 c;
void main() { gl_Position = view * vec4(at, 1.0); c = paint.rgb; }"""
PIXEL = """varying vec3 c; void main() { gl_FragColor = vec4(c, 1.0); }"""


def read_solid(file):
    """(삼각형 꼭짓점마다 xyz float32와 RGBA uint8인 배열, 설명)"""
    with np.load(file) as d:
        corners = d["faces"].ravel()
        v = np.zeros(len(corners), [("at", np.float32, 3), ("paint", np.uint8, 4)])
        v["at"], v["paint"][:, :3], v["paint"][:, 3] = d["points"][corners], d["colours"][corners], 255
        return v, f"멈춰서 찍은 사진 {int(d['photos'])}장, 이동 중 사진 {int(d['films'])}장"


class SolidView(QtWidgets.QOpenGLWidget):
    def __init__(self):
        super().__init__()
        f = QtGui.QSurfaceFormat()
        f.setDepthBufferSize(24)
        f.setSamples(4)
        self.setFormat(f)
        self.gl, self.data, self.count, self.new, self.last = None, None, 0, False, None
        self.setMinimumSize(320, 200)
        self.reset()

    def reset(self):
        self.yaw, self.pitch, self.far, self.at = START["yaw"], START["pitch"], START["far"], np.array(START["at"])
        self.update()

    def load(self, vertices):
        self.data, self.count, self.new = vertices.tobytes(), len(vertices), True
        self.update()

    # ------------------------------------------------------------ 그리기 ---
    def eye(self):
        """(보는 쪽을 향한 방향, 화면의 오른쪽, 화면의 위)"""
        a, b = np.radians(self.yaw), np.radians(self.pitch)
        back = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
        right = np.array([-np.sin(a), np.cos(a), 0.0])
        return back, right, np.cross(back, right)

    def matrix(self):
        m = QtGui.QMatrix4x4()
        m.perspective(35.0, self.width() / max(1, self.height()), max(20.0, self.far / 50), self.far + 6000)
        back, _, up = self.eye()
        m.lookAt(*(QtGui.QVector3D(*map(float, p)) for p in (self.at + back * self.far, self.at, up)))
        return m

    def initializeGL(self):  # noqa: N802  Qt가 부르는 이름
        self.gl = ctypes.CDLL(find_library("GL") or "libGL.so.1")
        self.gl.glClearColor.argtypes = [ctypes.c_float] * 4
        S = QtGui.QOpenGLShader
        self.paint = QtGui.QOpenGLShaderProgram(self)
        for kind, text in ((S.Vertex, VERTEX), (S.Fragment, PIXEL)):
            self.paint.addShaderFromSourceCode(kind, text)
        self.paint.link()
        self.box = QtGui.QOpenGLBuffer(QtGui.QOpenGLBuffer.VertexBuffer)
        self.box.create()
        self.new = self.data is not None

    def paintGL(self):  # noqa: N802  Qt가 부르는 이름
        self.gl.glClearColor(0.075, 0.09, 0.125, 1.0)
        self.gl.glClear(CLEAR)
        if not self.count:
            return
        self.gl.glEnable(DEPTH_TEST)
        self.paint.bind()
        self.box.bind()
        if self.new:
            self.box.allocate(self.data, len(self.data))
            self.new = False
        for name, kind, start, n in (("at", FLOAT, 0, 3), ("paint", BYTE, 12, 4)):
            self.paint.enableAttributeArray(name)
            self.paint.setAttributeBuffer(name, kind, start, n, 16)
        self.paint.setUniformValue("view", self.matrix())
        self.gl.glDrawArrays(TRIANGLES, 0, self.count)
        self.box.release()
        self.paint.release()

    # ------------------------------------------------------------ 마우스 ---
    def mousePressEvent(self, e):  # noqa: N802  Qt가 부르는 이름
        self.last = e.pos()

    def mouseMoveEvent(self, e):  # noqa: N802  Qt가 부르는 이름
        d, self.last = e.pos() - (self.last or e.pos()), e.pos()
        if e.buttons() & Qt.LeftButton and not e.modifiers() & Qt.ShiftModifier:
            self.yaw, self.pitch = (self.yaw - d.x() * 0.3) % 360, float(np.clip(self.pitch + d.y() * 0.3, -20, 89))
        elif e.buttons():
            _, right, up = self.eye()
            self.at = np.clip(self.at + (up * d.y() - right * d.x()) * self.far * 0.63 / max(1, self.height()), -1500, 2500)
        self.update()

    def wheelEvent(self, e):  # noqa: N802  Qt가 부르는 이름
        self.far = float(np.clip(self.far * 0.999 ** e.angleDelta().y(), 250, 6000))
        self.update()

    def mouseDoubleClickEvent(self, e):  # noqa: N802  Qt가 부르는 이름
        self.reset()
