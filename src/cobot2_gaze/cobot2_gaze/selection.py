"""확정한 곳을 `/cobot2/gaze_selection`(GazeSelection, SI 단위)으로 알리는 ROS 부분. 알리기만 하고 로봇을 움직이지 않는다."""

from __future__ import annotations

from cobot2_msgs.msg import GazeSelection

from .gaze_geometry import to_pixel
from .wrist_camera import NoPicture, stamp_ns

TOPIC = "/cobot2/gaze_selection"
KEEP_S = 60.0


class Selection:
    """확정한 순간 한 번(gaze_confirmed), 그 뒤 KEEP_S 동안 손목 카메라 화면의 어디인지 초당 5번(gaze_pixel) 보낸다.

    팔이 움직이면 화소가 바뀌므로 계속 보낸다. in_view는 화면 안이라는 뜻이지 앞이 가려지지 않았다는 뜻은 아니다.
    """

    def __init__(self, node, camera):
        self.node, self.camera, self.place = node, camera, None
        self.pub = node.create_publisher(GazeSelection, TOPIC, 10)
        node.create_timer(0.2, self.tick)

    def _message(self, source, point, label):
        m = GazeSelection(confirmed=True, label=label, source=source)
        m.header.stamp, m.header.frame_id = self.node.get_clock().now().to_msg(), "base_link"
        m.point_m.x, m.point_m.y, m.point_m.z = (float(v) / 1000 for v in point)
        return m

    def place_at(self, point):
        """들고 있는 물건을 내려놓을 점 (base_link 기준 mm). 한 번만 알리고, 앞서 고른 물건은 그만 알린다."""
        self.place = None
        m = self._message("gaze_confirmed", point, "place")
        m.role = "destination"
        self.pub.publish(m)

    def confirm(self, point, label):
        """point: base_link 기준 mm"""
        self.place = place = self.node.get_clock().now().nanoseconds, tuple(point), label
        self.pub.publish(self._seen("gaze_confirmed", place))                 # 화소도 함께: 받는 쪽은 첫 알림만 보고 폭과 방향을 잰다

    def tick(self):
        place = self.place
        if place is None or self.node.get_clock().now().nanoseconds - place[0] > KEEP_S * 1e9:
            return
        self.pub.publish(self._seen("gaze_pixel", place))

    def _seen(self, source, place):
        m = self._message(source, *place[1:])
        try:
            K, info = self.camera.intrinsics(), self.camera.info
            T, m.arm_moving = self.camera.pose(stamp_ns(info))
            u, v, m.in_view = to_pixel(place[1], K, T, (info.width, info.height))
            m.image_width, m.image_height = info.width, info.height
            m.has_pixel = u is not None
            if m.has_pixel:
                m.u, m.v = (int(max(-2**31, min(2**31 - 1, round(x)))) for x in (u, v))
        except NoPicture as e:
            m.problem = str(e)
        return m
