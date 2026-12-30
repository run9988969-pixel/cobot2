"""Layer 2 helper: direct NumPy <-> ROS 2 message conversions (zero cv_bridge).

Avoiding cv_bridge prevents Boost.Python / NumPy ABI crashes when ML nodes run
inside an isolated Python .venv alongside system ROS 2 Jazzy packages.
"""

from typing import List, Optional, Sequence

import cv2
import numpy as np
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)

from universal_seg_tools.backends.base import SegInstance
from universal_seg_tools.geometry import CameraIntrinsics, DetectionMeta, Object3D


def image_msg_to_bgr(msg: Image) -> np.ndarray:
    """Decode sensor_msgs/Image directly into a contiguous BGR uint8 NumPy array."""
    enc = msg.encoding.lower()
    if enc in ('bgr8', 'rgb8'):
        row = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.step))
        arr = row[:, : msg.width * 3].reshape((msg.height, msg.width, 3))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else arr.copy()
    if enc in ('bgra8', 'rgba8'):
        row = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.step))
        arr = row[:, : msg.width * 4].reshape((msg.height, msg.width, 4))
        code = cv2.COLOR_RGBA2BGR if enc == 'rgba8' else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(arr, code)
    if enc == 'mono8':
        row = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.step))
        gray = row[:, : msg.width]
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    raise ValueError(f'Unsupported image encoding: "{msg.encoding}"')


def compressed_image_msg_to_bgr(msg: CompressedImage) -> np.ndarray:
    """Decode sensor_msgs/CompressedImage (JPEG/PNG) directly into BGR uint8 NumPy array."""
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size == 0:
        raise ValueError('Received empty CompressedImage payload.')
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'Failed to decode CompressedImage (format="{msg.format}").')
    return img


def array_to_image_msg(
    array: np.ndarray,
    stamp,
    frame_id: str,
    encoding: Optional[str] = None,
) -> Image:
    """Encode a NumPy array directly into sensor_msgs/Image (bgr8, mono8, or 16UC1)."""
    contiguous = np.ascontiguousarray(array)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = int(contiguous.shape[0])
    msg.width = int(contiguous.shape[1])

    if encoding is None:
        if contiguous.ndim == 2:
            if contiguous.dtype == np.uint8:
                encoding = 'mono8'
            elif contiguous.dtype == np.uint16:
                encoding = '16UC1'
            else:
                raise ValueError(f'Unsupported 2D image dtype: {contiguous.dtype}')
        else:
            encoding = 'bgr8'

    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(contiguous.strides[0])
    msg.data = contiguous.tobytes()
    return msg


def instances_to_detections_msg(
    instances: Sequence[SegInstance],
    stamp,
    frame_id: str,
) -> Detection2DArray:
    """Build vision_msgs/Detection2DArray whose det.id matches pixel values in seg/label_map."""
    out = Detection2DArray()
    out.header.stamp = stamp
    out.header.frame_id = frame_id

    for inst in instances:
        x1, y1, x2, y2 = inst.bbox_xyxy
        det = Detection2D()
        det.header.stamp = stamp
        det.header.frame_id = frame_id
        det.id = str(inst.instance_id)
        det.bbox.center.position.x = float((x1 + x2) * 0.5)
        det.bbox.center.position.y = float((y1 + y2) * 0.5)
        det.bbox.center.theta = 0.0
        det.bbox.size_x = float(max(0.0, x2 - x1))
        det.bbox.size_y = float(max(0.0, y2 - y1))

        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = str(inst.label)
        hyp.hypothesis.score = float(inst.score)
        det.results.append(hyp)

        out.detections.append(det)

    return out


def label_map_msg_to_array(msg: Image) -> np.ndarray:
    """Decode a 16UC1 seg/label_map Image into a contiguous uint16 (H, W) array."""
    if msg.encoding != '16UC1':
        raise ValueError(f'Expected 16UC1 label_map encoding, got "{msg.encoding}"')
    dt = np.dtype('>u2' if msg.is_bigendian else '<u2')
    row_bytes = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.step))
    return row_bytes[:, : msg.width * 2].view(dt).reshape((msg.height, msg.width)).astype(np.uint16, copy=True)


def depth_msg_to_meters(msg: Image) -> np.ndarray:
    """Decode aligned depth Image (16UC1 mm or 32FC1 m) into float32 meters (invalid=NaN)."""
    enc = msg.encoding
    if enc == '16UC1':
        dt = np.dtype('>u2' if msg.is_bigendian else '<u2')
        row_bytes = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.step))
        raw_mm = row_bytes[:, : msg.width * 2].view(dt).reshape((msg.height, msg.width))
        depth_m = raw_mm.astype(np.float32) * np.float32(0.001)
        # In 16UC1 depth maps (RealSense / OpenNI), 0 encodes missing depth.
        depth_m[raw_mm == 0] = np.nan
        return depth_m
    if enc == '32FC1':
        dt = np.dtype('>f4' if msg.is_bigendian else '<f4')
        row_bytes = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.step))
        depth_m = row_bytes[:, : msg.width * 4].view(dt).reshape((msg.height, msg.width)).astype(np.float32, copy=True)
        depth_m[depth_m <= 0.0] = np.nan
        return depth_m
    raise ValueError(f'Unsupported depth encoding: "{msg.encoding}" (expected "16UC1" or "32FC1")')


def camera_info_to_intrinsics(msg: CameraInfo) -> CameraIntrinsics:
    """Extract a ROS-agnostic CameraIntrinsics dataclass from sensor_msgs/CameraInfo."""
    k = msg.k
    return CameraIntrinsics(
        fx=float(k[0]),
        fy=float(k[4]),
        cx=float(k[2]),
        cy=float(k[5]),
        width=int(msg.width),
        height=int(msg.height),
    )


def detections_msg_to_meta(msg: Detection2DArray) -> List[DetectionMeta]:
    """Convert vision_msgs/Detection2DArray into ROS-agnostic DetectionMeta items."""
    items: List[DetectionMeta] = []
    for det in msg.detections:
        try:
            inst_id = int(det.id)
        except (TypeError, ValueError):
            continue
        if det.results:
            label = str(det.results[0].hypothesis.class_id) or 'object'
            score = float(det.results[0].hypothesis.score)
        else:
            label = 'object'
            score = 0.0
        items.append(
            DetectionMeta(
                instance_id=inst_id,
                label=label,
                score=score,
                center_xy=(float(det.bbox.center.position.x), float(det.bbox.center.position.y)),
                size_xy=(float(det.bbox.size_x), float(det.bbox.size_y)),
            )
        )
    return items


def points_to_pointcloud2(points_xyz: np.ndarray, stamp, frame_id: str) -> PointCloud2:
    """Pack an (N, 3) float32 array into a dense XYZ sensor_msgs/PointCloud2 message."""
    pts = np.ascontiguousarray(np.asarray(points_xyz, dtype=np.float32).reshape((-1, 3)))
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg


def objects3d_to_detections3d_msg(
    objects: Sequence[Object3D],
    stamp,
    frame_id: str,
) -> Detection3DArray:
    """Convert Object3D list into vision_msgs/Detection3DArray in the camera optical frame."""
    out = Detection3DArray()
    out.header.stamp = stamp
    out.header.frame_id = frame_id

    for obj in objects:
        det = Detection3D()
        det.header.stamp = stamp
        det.header.frame_id = frame_id
        det.id = str(obj.instance_id)

        det.bbox.center.position.x = float(obj.center_xyz[0])
        det.bbox.center.position.y = float(obj.center_xyz[1])
        det.bbox.center.position.z = float(obj.center_xyz[2])
        det.bbox.center.orientation.w = 1.0  # Axis-aligned optical-frame box.
        det.bbox.size.x = float(obj.size_xyz[0])
        det.bbox.size.y = float(obj.size_xyz[1])
        det.bbox.size.z = float(obj.size_xyz[2])

        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = str(obj.label)
        hyp.hypothesis.score = float(obj.score)
        det.results.append(hyp)

        out.detections.append(det)

    return out
