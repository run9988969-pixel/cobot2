"""3D 맵 검증: 모양과 색이 제자리에 있는지, 앱에서 만들고 여는지. 로봇과 그래픽카드는 쓰지 않는다."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt5.QtWidgets")

from cobot2_gaze import gaze_app, solid_map  # noqa: E402
from cobot2_gaze.solid_view import read_solid, SolidView  # noqa: E402
from test_gaze_app import app, flat_scan, qt, QtWidgets  # noqa: E402, F401
from test_gaze_robot import robot  # noqa: E402, F401


def test_shape_is_where_it_was_measured():
    """위에서 찍은 테이블과 높이 100 mm 상자. 한 번 비친 것은 그 뒤가 여러 번 보이면 사라진다."""
    K, T = np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]]), np.diag([1.0, -1, -1, 1])
    T[:3, 3] = 400, 100, 700
    v, u = np.mgrid[0:720, 0:1280]
    room = np.full((720, 1280), 700, np.float32)
    room[(abs(u - 640) < 100) & (abs(v - 360) < 100)] = 600
    passing = room.copy()
    passing[300:420, 1000:1100] = 500
    s, space = SimpleNamespace(K=K, T=T), solid_map.Volume()
    space.cover([solid_map.cloud(z, s, 4)[0] for z in (room, passing)])
    for z in (passing, *[room] * 6):
        space.add(z, K, T, 1.0)
    P, faces = space.mesh()
    box = np.linalg.norm(P[:, :2] - (400, 100), axis=1) < 60
    table = np.linalg.norm(P[:, :2] - (150, 100), axis=1) < 60
    assert np.abs(P[box][:, 2] - 100).max() < 1 and np.abs(P[table][:, 2]).max() < 1
    assert not ((P[:, 0] > 640) & (P[:, 2] > 150)).any() and faces.max() < len(P)


def test_solid_map_from_a_scan(tmp_path):
    flat_scan(tmp_path)
    told = []
    n, m = solid_map.make_solid(tmp_path, told.append)
    shape, words = read_solid(tmp_path / "mosaic/solid.npz")
    assert len(shape) == 3 * m and n > 1000 and "사진 5장" in words and "24장" in words
    assert np.abs(shape["at"][:, 2]).max() < 2 and np.abs(shape["paint"][:, :3].astype(int) - (90, 160, 40)).max() < 25       # BGR로 찍어 RGB로 보여 준다
    assert told == sorted(told) and told[-1] == 100
    with pytest.raises(ValueError, match="너무 적어"):
        solid_map.make_solid(tmp_path / "none")


def test_mouse_turns_the_view(qt):  # noqa: F811
    w = SolidView()
    w.resize(800, 500)
    middle = w.matrix().map(gaze_app.QtGui.QVector3D(*map(float, w.at)))
    assert abs(middle.x()) < 1e-3 and abs(middle.y()) < 1e-3               # 보는 점이 화면 가운데
    far = w.far
    w.wheelEvent(SimpleNamespace(angleDelta=lambda: SimpleNamespace(y=lambda: 120)))
    assert w.far < far
    w.reset()
    assert w.far == far


def test_app_makes_and_opens_it(app, monkeypatch):  # noqa: F811
    w, _, wait, world, *_ = app
    shown = []

    class Fake(QtWidgets.QWidget):
        def load(self, shape):
            shown.append(len(shape))

        def reset(self):
            pass
    monkeypatch.setattr(gaze_app, "SolidView", Fake)
    s = world["folder"] / "scans/20990101_000000_sweep"
    s.mkdir()
    flat_scan(s)
    w.new_picture()
    monkeypatch.setattr(w, "gaze_on", lambda: False)
    w.show_solid()
    assert w.maker and "3D 맵" in w.scene.job[0] and not w.scene.job[3]
    wait(lambda: w.maker is None, 90)
    assert w.pages.currentWidget() is w.solid_page and len(shown) == 1 and not w.want_fine, w.heard
    w.show_scene()
    w.show_solid()                                       # 그대로면 다시 읽지 않는다
    assert w.pages.currentWidget() is w.solid_page and len(shown) == 1 and not world["moves"]
    w.show_scene()
    (s / "mosaic/solid.npz").write_bytes(b"broken")
    w.show_solid()
    assert w.pages.currentWidget() is w.scene and "읽지 못했습니다" in w.scene.said
