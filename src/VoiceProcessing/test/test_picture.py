"""사진 순서와 넘기기"""
import json
from datetime import datetime

import cv2
import numpy as np
import pytest
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication

from picture_point import draw, method, paths, picture_panel, sam2_shapes
from picture_point.draw import summary
from picture_point.gaze_nearest import nearest
from picture_point.move_point import in_reading_order, middle, next_object

NOW = datetime(2027, 1, 2, 9, 0)


def make(root, *names):
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()


def names(root):
    return [f"{p.parent.name}/{p.name}" for p in paths.all_pictures(root, NOW)]


def test_pictures_are_in_taken_order(tmp_path):
    make(tmp_path, "12-28_1746/10_floor.jpg", "12-28_1746/9_wall.jpg", "12-28_1703/17_floor.jpg")
    assert names(tmp_path) == ["12-28_1703/17_floor.jpg", "12-28_1746/9_wall.jpg", "12-28_1746/10_floor.jpg"]


def test_new_year_folder_is_newer(tmp_path):
    make(tmp_path, "12-28_1746/17_floor.jpg", "01-02_0830/01_drawer.jpg")
    assert names(tmp_path)[-1] == "01-02_0830/01_drawer.jpg"


def test_empty_folder_and_other_files_are_skipped(tmp_path):
    make(tmp_path, "12-28_1703/02_drawer.jpg", "12-28_1746/note.txt")
    (tmp_path / "12-29_0900").mkdir()
    assert names(tmp_path) == ["12-28_1703/02_drawer.jpg"]
    assert names(tmp_path / "없음") == []


def test_result_keeps_date_folder():
    path = paths.result_path(paths.PICTURE_DIR / "12-28_1746" / "17_floor.jpg")
    assert str(path.relative_to(paths.RESULT_DIR)) == "12-28_1746/17_floor.json"


def square(x, y, size, name="물건"):
    return dict(name=name, score=0.9,
                outlines=[[[x, y], [x + size, y], [x + size, y + size], [x, y + size]]])


def test_nearest_is_always_from_the_list():
    objects = [square(0, 0, 10), square(100, 0, 10)]
    assert nearest(objects, (80, 5)) == 1
    assert nearest(objects[:1], (500, 500)) == 0      # 멀어도 목록에 하나뿐이면 그것
    assert nearest([], (80, 5)) is None
    assert nearest(objects, None) is None


def test_nearest_measures_from_edge_and_prefers_small_inside():
    big, small = square(0, 0, 200), square(90, 90, 20)
    assert nearest([big, small], (100, 100)) == 1
    assert nearest([big, square(290, 90, 20)], (220, 100)) == 0


def test_summary_says_when_there_is_nothing():
    assert summary(dict(gaze=[1, 1], objects=[])) == ("찾은 객체가 없습니다", "찾은 객체가 없습니다")
    assert summary(dict(gaze=None, objects=[square(0, 0, 9)]))[1] == "이 사진에는 gaze 표시가 없습니다"
    assert summary(dict(gaze=[1, 1], objects=[square(0, 0, 9, "사과")])) == ("1개", "1 사과")


@pytest.fixture
def panel(tmp_path, monkeypatch):
    """계산은 하지 않고, 어떤 사진을 여는지만 보는 화면"""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    make(tmp_path, "12-28_1746/1.jpg", "12-28_1746/2.jpg", "12-28_1746/3.jpg")
    monkeypatch.setattr(picture_panel, "all_pictures", lambda: paths.all_pictures(tmp_path, NOW))
    monkeypatch.setattr(picture_panel.PicturePanel, "start", lambda self, picture: None)
    panel = picture_panel.PicturePanel()
    panel.timer.stop()
    panel.check()
    panel.root, panel.app = tmp_path, app
    return panel


def test_starts_at_latest_and_moves_around(panel):
    assert panel.picture.name == "3.jpg"
    panel.next_button.click()
    assert panel.picture.name == "1.jpg"
    panel.before_button.click()
    panel.before_button.click()
    assert panel.picture.name == "2.jpg"
    panel.latest_button.click()
    assert panel.picture.name == "3.jpg" and not panel.latest_button.isEnabled()


def test_new_picture_changes_only_the_latest_view(panel):
    make(panel.root, "12-28_1746/4.jpg")
    panel.check()
    assert panel.picture.name == "4.jpg"
    panel.before_button.click()
    make(panel.root, "12-28_1746/5.jpg")
    panel.check()
    assert panel.picture.name == "3.jpg" and panel.latest_button.isEnabled()


def test_point_on_long_object_is_near_gaze():
    cable = dict(name="전선", score=0.9, outlines=[[[0, 0], [600, 0], [600, 10], [0, 10]]])
    x, y = middle(cable, (580, 40))
    assert x > 480 and 0 <= y <= 10


GRID = [square(x, y, 40, f"{x},{y}") for y in (0, 200, 400) for x in (0, 200, 400)]


@pytest.mark.parametrize("direction, index", [("위", 1), ("아래", 7), ("왼쪽", 3), ("오른쪽", 5)])
def test_moves_to_the_neighbour(direction, index):
    assert next_object(GRID, 4, middle(GRID[4]), direction)[0] == index


def test_no_object_in_that_direction():
    assert next_object(GRID, 2, middle(GRID[2]), "오른쪽") is None
    assert next_object(GRID, 2, middle(GRID[2]), "위") is None
    assert next_object([], None, (5, 5), "위") is None


def test_straight_one_comes_before_a_closer_slanted_one():
    here, slanted, straight = square(0, 200, 40), square(120, 100, 40), square(200, 200, 40)
    assert next_object([here, slanted, straight], 0, middle(here), "오른쪽")[0] == 2


def test_voice_moves_point_and_new_picture_starts_again(panel, monkeypatch):
    drawn = []
    monkeypatch.setattr(picture_panel, "draw_near", lambda p, r, spot=None: drawn.append(spot) or QImage(500, 500, QImage.Format_RGB32))
    monkeypatch.setattr(picture_panel, "draw_all", lambda p, r: QImage(500, 500, QImage.Format_RGB32))
    monkeypatch.setattr(picture_panel, "has_result", lambda p: True)
    source = panel.root / "result.json"
    source.write_text(json.dumps(dict(gaze=[20, 20], objects=GRID)))
    monkeypatch.setattr(draw, "result_path", lambda p: source)
    panel.move_point("오른쪽")                 # 아직 결과가 없으면 아무 일도 없음
    assert panel.pointed is None
    panel.before_button.click()
    before = panel.picture
    assert panel.pointed[0] == 0
    for direction, index in (("오른쪽", 1), ("오른쪽", 2), ("오른쪽", 2), ("아래", 5), ("왼쪽", 4)):
        panel.move_point(direction)
        assert panel.pointed[0] == index and panel.picture == before
    assert [spot and spot[0] for spot in drawn] == [None, 1, 2, 2, 5, 4]
    assert "5 200,200" in panel.captions[1].text()
    panel.move_point("왼쪽")
    panel.move_point("왼쪽")
    assert "왼쪽에 다른 객체가 없습니다" in panel.captions[1].text() and panel.pointed[0] == 3
    panel.next_button.click()
    assert panel.pointed[0] == 0


def test_without_gaze_starts_from_the_middle_of_the_picture():
    assert next_object(GRID, None, (300, 210), "오른쪽")[0] == 5


def test_stops_at_the_last_object(panel, monkeypatch):
    monkeypatch.setattr(picture_panel, "draw_near", lambda p, r, spot=None: QImage(500, 500, QImage.Format_RGB32))
    panel.result, panel.pointed = dict(gaze=None, objects=GRID), (0, middle(GRID[0]))
    panel.move_point("오른쪽", 2)
    assert panel.pointed[0] == 2 and panel.captions[1].text().endswith("오른쪽으로 2번 이동")
    panel.move_point("왼쪽")
    panel.move_point("오른쪽", 5)
    assert panel.pointed[0] == 2
    assert panel.captions[1].text().endswith("오른쪽으로 1번 이동  ·  오른쪽에 더 이상 객체가 없습니다")
    panel.move_point("오른쪽", 3)
    assert panel.pointed[0] == 2 and panel.captions[1].text().endswith("오른쪽에 다른 객체가 없습니다")


def test_numbers_go_left_to_right_then_down():
    mixed = [square(400, 230, 40, "바"), square(200, 0, 40, "나"), square(0, 260, 40, "라"),
             square(0, 30, 40, "가"), square(400, 10, 40, "다"), square(200, 200, 40, "마")]
    assert "".join(item["name"] for item in in_reading_order(mixed)) == "가나다라마바"
    assert in_reading_order([]) == []


def test_select_number_moves_point(panel, monkeypatch):
    monkeypatch.setattr(picture_panel, "draw_near", lambda p, r, spot=None: QImage(500, 500, QImage.Format_RGB32))
    panel.select_number(3)                      # 아직 결과가 없으면 아무 일도 없음
    panel.result, panel.pointed = dict(gaze=None, objects=GRID), None
    panel.select_number(3)
    assert panel.pointed[0] == 2 and panel.captions[1].text().endswith("3 400,0  ·  3번 선택")
    panel.move_point("아래")
    assert panel.pointed[0] == 5
    panel.select_number(10)
    assert panel.pointed[0] == 5 and panel.captions[1].text().endswith("10번 객체가 없습니다 (1~9번)")


def scene():
    """밝은 책상 위의 빨간 네모와, 그 안의 어두운 구멍"""
    image = np.full((720, 1280, 3), 200, np.uint8)
    image[300:380, 300:380] = (30, 30, 200)
    image[330:350, 330:350] = (20, 20, 20)
    return image


def piece(top, bottom, left, right):
    mask = np.zeros((720, 1280), bool)
    mask[top:bottom, left:right] = True
    return mask


def test_sam2_keeps_things_and_drops_background():
    red, table, plain = piece(300, 380, 300, 380), piece(0, 720, 0, 900), piece(500, 560, 100, 160)
    kept = sam2_shapes.choose(scene(), [table, plain, red])
    assert [int(shape.sum()) for _, shape, _ in kept] == [int(red.sum())]
    assert kept[0][0] == 1.0                    # 이름을 몰라도 남길 만큼 또렷함


def test_sam2_drops_blurred_background_and_robot_hand():
    image = scene()
    image[640:710, 780:860] = (30, 200, 200)
    assert sam2_shapes.choose(image, [piece(640, 710, 780, 860)]) == []
    blurred = cv2.GaussianBlur(scene(), (0, 0), 25)
    assert sam2_shapes.choose(blurred, [piece(290, 390, 290, 390)]) == []


def test_seeds_point_at_small_things():
    image = np.full((720, 1280, 3), 200, np.uint8)
    cv2.circle(image, (640, 200), 9, (200, 60, 20), -1)
    (x, y), = sam2_shapes.seeds(image)
    assert abs(x * 1280 - 640) < 4 and abs(y * 720 - 200) < 4


def test_method_change_makes_new_results():
    assert method.FINDER in ("sam2", "yolo") and "method.py" in paths.CALCULATION
    assert all((paths.SOURCE / name).exists() for name in paths.CALCULATION)


def test_large_picture_and_its_marks_shrink_together(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])      # 글자를 그리려면 필요
    picture = tmp_path / "large.png"
    cv2.imwrite(str(picture), np.zeros((2400, 3200, 3), np.uint8))
    result = tmp_path / "large.json"
    result.write_text(json.dumps(dict(gaze=[3000, 2000], objects=[
        dict(name="버튼", score=1, outlines=[[[1000, 1000], [1200, 1000], [1200, 1200]]])])))
    monkeypatch.setattr(draw, "result_path", lambda _: result)
    loaded = draw.load_result(picture)
    assert loaded["gaze"] == [900, 600] and loaded["objects"][0]["outlines"][0][0] == [300, 300]
    assert draw.draw_all(picture, loaded).width() == 960
    del app
