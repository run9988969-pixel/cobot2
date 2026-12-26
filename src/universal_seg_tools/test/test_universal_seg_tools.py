"""Unit tests for universal_seg_tools (runs cleanly without torch/GPU)."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from builtin_interfaces.msg import Time

from universal_seg_tools.backends import (
    BaseSegBackend,
    SegInstance,
    create_backend,
    filter_and_assign_ids,
    register_backend,
    resolve_model_path,
)
from universal_seg_tools.backends.base import parse_class_list
from universal_seg_tools.backends.ultralytics_utils import extract_ultralytics_instances
from universal_seg_tools.image_utils import (
    build_label_map,
    instance_color,
    render_overlay,
    resize_preview_width,
)
from universal_seg_tools.ros_utils import (
    array_to_image_msg,
    compressed_image_msg_to_bgr,
    image_msg_to_bgr,
    instances_to_detections_msg,
)


def _make_inst(mask, score, label='object', class_id=-1, bbox=(0.0, 0.0, 0.0, 0.0), instance_id=0):
    return SegInstance(
        instance_id=instance_id,
        mask=np.asarray(mask, dtype=bool),
        bbox_xyxy=bbox,
        score=score,
        class_id=class_id,
        label=label,
    )


def test_filter_and_assign_ids_ordering_and_area_filter():
    shape = (20, 20)
    m_small = np.zeros(shape, dtype=bool)
    m_small[0:2, 0:2] = True  # area 4 (filtered)
    m_mid = np.zeros(shape, dtype=bool)
    m_mid[2:10, 2:10] = True  # area 64, score 0.6
    m_top = np.zeros(shape, dtype=bool)
    m_top[10:15, 10:15] = True  # area 25, score 0.9

    result = filter_and_assign_ids(
        [_make_inst(m_small, 0.99), _make_inst(m_mid, 0.6, 'box'), _make_inst(m_top, 0.9, 'cup', 1)],
        image_shape=shape,
        min_area_px=10,
        max_instances=10,
    )
    assert len(result) == 2
    assert result[0].instance_id == 1
    assert result[0].label == 'cup'
    assert result[0].bbox_xyxy == (10.0, 10.0, 15.0, 15.0)
    assert result[1].instance_id == 2
    assert result[1].label == 'box'


def test_filter_and_assign_ids_rejects_bad_shape():
    bad = np.ones((5, 5), dtype=bool)
    with pytest.raises(ValueError):
        filter_and_assign_ids([_make_inst(bad, 0.5)], image_shape=(10, 10))


def test_parse_class_list():
    assert parse_class_list('') == []
    assert parse_class_list(' cup , bottle , ,person ') == ['cup', 'bottle', 'person']
    assert parse_class_list(['dog', ' ', 'cat']) == ['dog', 'cat']


def test_resolve_model_path_uses_cache_dir_for_bare_name(tmp_path):
    resolved = resolve_model_path('', 'FastSAM-s.pt', cache_dir=str(tmp_path))
    assert resolved == os.path.join(str(tmp_path), 'FastSAM-s.pt')
    abs_path = '/opt/models/custom.pt'
    assert resolve_model_path(abs_path, 'FastSAM-s.pt', cache_dir=str(tmp_path)) == abs_path


def test_build_label_map_prefers_higher_id_priority():
    shape = (10, 10)
    m1 = np.zeros(shape, dtype=bool)
    m1[2:6, 2:6] = True
    m2 = np.zeros(shape, dtype=bool)
    m2[4:8, 4:8] = True

    insts = [_make_inst(m1, 0.9, instance_id=1), _make_inst(m2, 0.5, instance_id=2)]
    label_map = build_label_map(insts, shape)
    assert label_map.dtype == np.uint16
    assert label_map[0, 0] == 0
    # Overlap region (4:6, 4:6) must keep higher-score instance #1.
    assert np.all(label_map[4:6, 4:6] == 1)
    assert np.all(label_map[6:8, 6:8] == 2)


def test_render_overlay_and_resize():
    img = np.full((60, 80, 3), 120, dtype=np.uint8)
    mask = np.zeros((60, 80), dtype=bool)
    mask[10:40, 20:50] = True
    inst = _make_inst(mask, 0.85, label='mug', bbox=(20.0, 10.0, 50.0, 40.0), instance_id=1)

    overlay = render_overlay(img, [inst], alpha=0.5)
    assert overlay.shape == img.shape
    assert overlay.dtype == np.uint8
    assert not np.array_equal(overlay, img)
    assert instance_color(0) == (0, 0, 0)
    assert instance_color(1) != instance_color(2)

    resized = resize_preview_width(overlay, 160)
    assert resized.shape == (120, 160, 3)


def test_ros_image_roundtrip_and_detections():
    stamp = Time(sec=12, nanosec=345)
    bgr = np.zeros((12, 16, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255  # blue channel in BGR
    msg = array_to_image_msg(bgr, stamp, 'cam_frame')
    assert msg.encoding == 'bgr8'
    decoded = image_msg_to_bgr(msg)
    assert np.array_equal(decoded, bgr)

    # RGB8 should swap channels back to BGR.
    rgb_msg = array_to_image_msg(bgr, stamp, 'cam_frame', encoding='rgb8')
    rgb_decoded = image_msg_to_bgr(rgb_msg)
    assert rgb_decoded[0, 0, 2] == 255
    assert rgb_decoded[0, 0, 0] == 0

    # 16UC1 label_map roundtrip.
    labels = np.array([[0, 1], [2, 65535]], dtype=np.uint16)
    lbl_msg = array_to_image_msg(labels, stamp, 'cam_frame')
    assert lbl_msg.encoding == '16UC1'
    assert np.array_equal(np.frombuffer(lbl_msg.data, dtype=np.uint16).reshape(labels.shape), labels)

    mask = np.ones((12, 16), dtype=bool)
    dets = instances_to_detections_msg(
        [_make_inst(mask, 0.75, label='bottle', bbox=(2.0, 4.0, 10.0, 12.0), instance_id=3)],
        stamp,
        'cam_frame',
    )
    assert dets.header.frame_id == 'cam_frame'
    assert len(dets.detections) == 1
    det = dets.detections[0]
    assert det.id == '3'
    assert det.bbox.center.position.x == pytest.approx(6.0)
    assert det.bbox.center.position.y == pytest.approx(8.0)
    assert det.bbox.size_x == pytest.approx(8.0)
    assert det.bbox.size_y == pytest.approx(8.0)
    assert det.results[0].hypothesis.class_id == 'bottle'
    assert det.results[0].hypothesis.score == pytest.approx(0.75)


def test_compressed_image_roundtrip():
    import cv2
    from sensor_msgs.msg import CompressedImage

    bgr = np.zeros((24, 32, 3), dtype=np.uint8)
    bgr[4:20, 8:24] = (30, 180, 220)
    ok, buf = cv2.imencode('.jpg', bgr)
    assert ok
    msg = CompressedImage()
    msg.format = 'jpeg'
    msg.data = buf.tobytes()

    decoded = compressed_image_msg_to_bgr(msg)
    assert decoded.shape == bgr.shape
    assert decoded.dtype == np.uint8

    empty = CompressedImage()
    with pytest.raises(ValueError):
        compressed_image_msg_to_bgr(empty)


def test_custom_backend_registration_and_unknown_error():
    class DummyBackend(BaseSegBackend):
        name = 'dummy'

        def predict(self, image_bgr):
            return []

    register_backend('_test_dummy', lambda **_: DummyBackend())
    backend = create_backend('_test_dummy')
    assert backend.predict(np.zeros((4, 4, 3), dtype=np.uint8)) == []

    with pytest.raises(ValueError):
        create_backend('nonexistent_backend_xyz')


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr

    def __len__(self):
        return len(self._arr)


def test_extract_ultralytics_instances_resizes_and_maps_labels():
    # Mask is 10x10 while target image is 20x20 to verify INTER_NEAREST resize path.
    m0 = np.zeros((10, 10), dtype=np.float32)
    m0[2:8, 2:8] = 1.0
    m1 = np.zeros((10, 10), dtype=np.float32)
    m1[0:5, 0:5] = 1.0
    fake_result = SimpleNamespace(
        masks=SimpleNamespace(data=_FakeTensor(np.stack([m0, m1], axis=0))),
        boxes=SimpleNamespace(
            xyxy=_FakeTensor([[4, 4, 16, 16], [0, 0, 10, 10]]),
            conf=_FakeTensor([0.4, 0.9]),
            cls=_FakeTensor([2, 0]),
        ),
        names={0: 'cup', 2: 'laptop'},
    )

    insts = extract_ultralytics_instances(fake_result, image_shape=(20, 20), min_area_px=10, class_agnostic=False)
    assert len(insts) == 2
    assert insts[0].instance_id == 1
    assert insts[0].label == 'cup'
    assert insts[0].mask.shape == (20, 20)
    assert insts[1].instance_id == 2
    assert insts[1].label == 'laptop'

    agnostic = extract_ultralytics_instances(fake_result, image_shape=(20, 20), min_area_px=10, class_agnostic=True)
    assert all(i.label == 'object' and i.class_id == -1 for i in agnostic)
