#!/usr/bin/env python3
"""`rosbag2_py` 기반 Raw MCAP 에피소드 녹화기(`BagRecorder`) · 재생기(`BagReplayer`) · CSV 변환기.

`ros2 bag` CLI 프로세스를 외부 호출하지 않고, 파이썬 프로세스 안에서 `rosbag2_py`
(`SequentialWriter` / `SequentialReader`, 스토리지 `mcap`)를 직접 제어합니다.

특징:
  - 프로필 기반 선택 녹화:
      * `profile="debug"`: `/rt_topic/*`, `/onrobot/status`, `/onrobot_joint_states`,
        `/cobot2/episode_context`, `/cobot2/primitive_cmd`, `/cobot2/task_event` (이미지 제외 경량)
      * `profile="train"`: `debug` + 손목 RGB/Aligned Depth/CameraInfo + `/seg/detections`
  - 손실 없는 내부 맥락 기록:
      * `record_episode_context()` / `record_primitive_cmd()` / `record_task_event()`는
        ROS 토픽 발행과 동시에 MCAP에 동기 기록하여 종료 직전 이벤트 누락을 막습니다.
  - 선택 토픽 재발행(`BagReplayer.replay`):
      * 녹화된 MCAP에서 원하는 토픽만 골라 배속·리매핑 재발행(RViz/Mock 디버깅용).
  - 오프라인 변환기 1차(`export_mcap_to_csv`):
      * MCAP에서 로봇 상태·그리퍼 상태·태스크 이벤트를 시계열 CSV로 추출합니다.

사용 예:
  python3 bag_recorder.py --self-test
  python3 bag_recorder.py inspect results/bags/ep_001
  python3 bag_recorder.py export-csv results/bags/ep_001 results/ep_001.csv
  python3 bag_recorder.py replay results/bags/ep_001 --topics /rt_topic/actual_tcp_position /cobot2/task_event --speed 2.0
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union


PROFILE_DEBUG = "debug"
PROFILE_TRAIN = "train"

INTERNAL_TOPICS: Dict[str, str] = {
    "/cobot2/episode_context": "std_msgs/msg/String",
    "/cobot2/primitive_cmd": "std_msgs/msg/String",
    "/cobot2/task_event": "std_msgs/msg/String",
}

DEBUG_SENSOR_TOPICS: Dict[str, str] = {
    "/rt_topic/actual_tcp_position": "std_msgs/msg/Float64MultiArray",
    "/rt_topic/actual_tcp_velocity": "std_msgs/msg/Float64MultiArray",
    "/rt_topic/actual_joint_position": "std_msgs/msg/Float64MultiArray",
    "/rt_topic/external_tcp_force": "std_msgs/msg/Float64MultiArray",
    "/rt_topic/robot_state": "std_msgs/msg/Float64MultiArray",
    "/onrobot/status": "onrobot_rg_msgs/msg/OnRobotRGInput",
    "/onrobot_joint_states": "sensor_msgs/msg/JointState",
    "/cobot2/telemetry": "cobot2_msgs/msg/ArmTelemetry",
    "/cobot2/primary_target": "cobot2_msgs/msg/GraspTarget",
}

TRAIN_EXTRA_TOPICS: Dict[str, str] = {
    "/camera/color/image_raw": "sensor_msgs/msg/Image",
    "/camera/aligned_depth_to_color/image_raw": "sensor_msgs/msg/Image",
    "/camera/color/camera_info": "sensor_msgs/msg/CameraInfo",
    "/seg/detections_3d": "vision_msgs/msg/Detection3DArray",
}

SENSOR_QOS_TOPICS = {
    "/onrobot_joint_states",
    "/camera/color/image_raw",
    "/camera/aligned_depth_to_color/image_raw",
    "/camera/color/camera_info",
}


def is_sensor_qos_topic(topic_name: str) -> bool:
    """Return True if a topic should be subscribed with `qos_profile_sensor_data`."""
    return topic_name in SENSOR_QOS_TOPICS or topic_name.endswith(("/compressed", "/compressedDepth"))


class TaskEventPublisher:
    """Persistent ROS 2 publisher for `/cobot2/episode_context`, `primitive_cmd`, `task_event`.

    Allows external recorders (`ros2 bag record -s mcap`, `record_cal_bag.py`) to capture
    task phase & command boundaries without coupling recording or camera config to `TaskExecutorNode`.
    """

    def __init__(self, node) -> None:
        from std_msgs.msg import String

        self._String = String
        self._pubs = {topic: node.create_publisher(String, topic, 20) for topic in INTERNAL_TOPICS}

    def publish_json(self, topic_name: str, payload: Dict[str, Any]) -> None:
        pub = self._pubs.get(topic_name)
        if pub is None:
            return
        msg = self._String()
        msg.data = json.dumps(payload, ensure_ascii=False, default=str)
        try:
            pub.publish(msg)
        except Exception:
            pass

    def record_episode_context(self, context: Dict[str, Any]) -> None:
        self.publish_json("/cobot2/episode_context", context)

    def record_primitive_cmd(self, cmd: Dict[str, Any]) -> None:
        self.publish_json("/cobot2/primitive_cmd", cmd)

    def record_task_event(self, event: Dict[str, Any]) -> None:
        self.publish_json("/cobot2/task_event", event)


class _TeeEpisodeRecorder:
    """Forwards `EpisodeRecorderProtocol` calls to both persistent event publisher and in-process `BagRecorder`."""

    def __init__(self, event_pub: TaskEventPublisher, bag_recorder: "BagRecorder") -> None:
        self._event_pub = event_pub
        self._bag_recorder = bag_recorder

    def record_episode_context(self, context: Dict[str, Any]) -> None:
        self._event_pub.record_episode_context(context)
        self._bag_recorder.record_episode_context(context)

    def record_primitive_cmd(self, cmd: Dict[str, Any]) -> None:
        self._event_pub.record_primitive_cmd(cmd)
        self._bag_recorder.record_primitive_cmd(cmd)

    def record_task_event(self, event: Dict[str, Any]) -> None:
        self._event_pub.record_task_event(event)
        self._bag_recorder.record_task_event(event)

    def close(self) -> None:
        self._bag_recorder.close()


def get_profile_topics(
    profile: str = PROFILE_DEBUG,
    extra_topics: Optional[Dict[str, str]] = None,
    include_topics: Optional[Iterable[str]] = None,
    exclude_topics: Optional[Iterable[str]] = None,
) -> Dict[str, str]:
    """프로필(`debug`/`train`)에 따른 녹화 대상 `{topic_name: msg_type}` 딕셔너리 생성."""
    p = profile.strip().lower()
    if p == PROFILE_DEBUG:
        topics = {**DEBUG_SENSOR_TOPICS, **INTERNAL_TOPICS}
    elif p == PROFILE_TRAIN:
        topics = {**DEBUG_SENSOR_TOPICS, **TRAIN_EXTRA_TOPICS, **INTERNAL_TOPICS}
    else:
        raise ValueError(f"Unknown profile={profile!r}. Use 'debug' or 'train'.")

    if extra_topics:
        topics.update(extra_topics)

    if include_topics is not None:
        allow = set(include_topics) | set(INTERNAL_TOPICS)
        topics = {k: v for k, v in topics.items() if k in allow}
    if exclude_topics is not None:
        deny = set(exclude_topics)
        topics = {k: v for k, v in topics.items() if k not in deny}
    return topics


def default_bag_root() -> Path:
    """Resolve workspace-root `bag/` directory independently of CWD."""
    env_bag = os.environ.get("COBOT2_BAG_DIR", "").strip()
    if env_bag:
        return Path(env_bag).expanduser()
    ws_root = os.environ.get("COBOT2_WS_ROOT", "").strip()
    if ws_root:
        return Path(ws_root).expanduser() / "bag"
    try:
        from ament_index_python.packages import get_package_prefix

        prefix = Path(get_package_prefix("cobot2_control")).resolve()
        # Standard colcon layout: <ws>/install/cobot2_control -> <ws>/bag
        if prefix.parent.name == "install":
            return prefix.parents[1] / "bag"
    except Exception:
        pass
    # Pure source checkout fallback: <ws>/src/cobot2_control/cobot2_control/bag_recorder.py -> <ws>/bag
    return Path(__file__).resolve().parents[3] / "bag"


def make_episode_dir(base_dir: Optional[Union[str, Path]], task_id: str) -> Path:
    """겹치지 않는 에피소드 MCAP 저장 경로를 생성합니다 (`SequentialWriter`는 새 디렉터리 필요)."""
    base = Path(base_dir).expanduser() if base_dir else default_bag_root()
    base.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(task_id))[:48] or "ep"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cand = base / f"{stamp}_{safe_id}"
    idx = 1
    while cand.exists():
        cand = base / f"{stamp}_{safe_id}_{idx}"
        idx += 1
    return cand


def _resolve_msg_type(type_str: str):
    from rosidl_runtime_py.utilities import get_message

    return get_message(type_str)


class BagRecorder:
    """`rosbag2_py.SequentialWriter`(MCAP) 기반 프로세스 내장 에피소드 녹화기."""

    def __init__(
        self,
        node,
        output_dir: Union[str, Path],
        *,
        profile: str = PROFILE_DEBUG,
        extra_topics: Optional[Dict[str, str]] = None,
        include_topics: Optional[Iterable[str]] = None,
        exclude_topics: Optional[Iterable[str]] = None,
        storage_id: str = "mcap",
        publish_internal: bool = True,
        callback_group=None,
    ):
        import rosbag2_py
        from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from rclpy.serialization import serialize_message
        from std_msgs.msg import String

        self._rosbag2_py = rosbag2_py
        self._serialize = serialize_message
        self._String = String
        self.node = node
        self.output_dir = Path(output_dir)
        self.profile = profile.strip().lower()
        self.storage_id = storage_id
        self._publish_internal = bool(publish_internal)

        if self.output_dir.exists():
            raise FileExistsError(
                f"MCAP 출력 디렉터리가 이미 존재합니다: {self.output_dir} (새 경로를 지정하세요)"
            )
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._closed = False
        self._started_mono = time.monotonic()
        self._counts: Dict[str, int] = {}
        self.skipped_topics: Dict[str, str] = {}
        self.registered_topics: Dict[str, str] = {}

        self._writer = rosbag2_py.SequentialWriter()
        storage_opts = rosbag2_py.StorageOptions(uri=str(self.output_dir), storage_id=self.storage_id)
        conv_opts = rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        )
        self._writer.open(storage_opts, conv_opts)

        topics_map = get_profile_topics(
            self.profile,
            extra_topics=extra_topics,
            include_topics=include_topics,
            exclude_topics=exclude_topics,
        )

        self._subs = []
        self._internal_pubs: Dict[str, Any] = {}
        reliable_qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        sub_kwargs = {"callback_group": callback_group} if callback_group is not None else {}

        for topic_id, (topic_name, type_str) in enumerate(topics_map.items()):
            try:
                msg_cls = _resolve_msg_type(type_str)
            except Exception as exc:
                self.skipped_topics[topic_name] = f"{type_str}: {exc}"
                continue

            meta = rosbag2_py.TopicMetadata(
                id=topic_id,
                name=topic_name,
                type=type_str,
                serialization_format="cdr",
            )
            self._writer.create_topic(meta)
            self.registered_topics[topic_name] = type_str
            self._counts[topic_name] = 0

            if topic_name in INTERNAL_TOPICS:
                if self._publish_internal:
                    self._internal_pubs[topic_name] = node.create_publisher(msg_cls, topic_name, 20)
            else:
                qos = qos_profile_sensor_data if is_sensor_qos_topic(topic_name) else reliable_qos
                sub = node.create_subscription(
                    msg_cls,
                    topic_name,
                    lambda msg, t=topic_name: self._on_topic_msg(t, msg),
                    qos,
                    **sub_kwargs,
                )
                self._subs.append(sub)

    def _now_ns(self) -> int:
        try:
            ns = int(self.node.get_clock().now().nanoseconds)
            if ns > 0:
                return ns
        except Exception:
            pass
        return time.time_ns()

    def _write_message(self, topic_name: str, msg, timestamp_ns: Optional[int] = None) -> None:
        ts = self._now_ns() if timestamp_ns is None else int(timestamp_ns)
        raw = self._serialize(msg)
        with self._lock:
            if self._closed or self._writer is None:
                return
            self._writer.write(topic_name, raw, ts)
            self._counts[topic_name] = self._counts.get(topic_name, 0) + 1

    def _on_topic_msg(self, topic_name: str, msg) -> None:
        self._write_message(topic_name, msg)

    def _record_json(self, topic_name: str, payload: Dict[str, Any]) -> None:
        if topic_name not in self.registered_topics:
            return
        msg = self._String()
        msg.data = json.dumps(payload, ensure_ascii=False, default=str)
        pub = self._internal_pubs.get(topic_name)
        if pub is not None:
            try:
                pub.publish(msg)
            except Exception:
                pass
        self._write_message(topic_name, msg)

    # ----- EpisodeRecorderProtocol 구현 -----

    def record_episode_context(self, context: Dict[str, Any]) -> None:
        self._record_json("/cobot2/episode_context", context)

    def record_primitive_cmd(self, cmd: Dict[str, Any]) -> None:
        self._record_json("/cobot2/primitive_cmd", cmd)

    def record_task_event(self, event: Dict[str, Any]) -> None:
        self._record_json("/cobot2/task_event", event)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            counts = dict(self._counts)
            closed = self._closed
        return {
            "output_dir": str(self.output_dir),
            "profile": self.profile,
            "storage_id": self.storage_id,
            "closed": closed,
            "elapsed_s": round(time.monotonic() - self._started_mono, 3),
            "total_messages": sum(counts.values()),
            "counts": counts,
            "skipped_topics": dict(self.skipped_topics),
        }

    def close(self) -> Dict[str, Any]:
        with self._lock:
            if self._closed:
                return self.get_stats()
            self._closed = True
            for sub in self._subs:
                try:
                    self.node.destroy_subscription(sub)
                except Exception:
                    pass
            self._subs.clear()
            for pub in self._internal_pubs.values():
                try:
                    self.node.destroy_publisher(pub)
                except Exception:
                    pass
            self._internal_pubs.clear()
            if self._writer is not None:
                if hasattr(self._writer, "close"):
                    self._writer.close()
                self._writer = None
        return self.get_stats()

    def __enter__(self) -> "BagRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 재생 · 검사 · CSV 오프라인 어댑터 (`BagReplayer`)
# ---------------------------------------------------------------------------

class BagReplayer:
    """MCAP 녹화본을 검사·역직렬화·선택 토픽 재발행하는 어댑터."""

    @staticmethod
    def _open_reader(bag_dir: Union[str, Path], storage_id: str = "mcap"):
        import rosbag2_py

        path = Path(bag_dir)
        if not path.exists():
            raise FileNotFoundError(f"MCAP 경로를 찾을 수 없습니다: {path}")
        reader = rosbag2_py.SequentialReader()
        storage_opts = rosbag2_py.StorageOptions(uri=str(path), storage_id=storage_id)
        conv_opts = rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        )
        reader.open(storage_opts, conv_opts)
        return reader

    @classmethod
    def read_messages(
        cls,
        bag_dir: Union[str, Path],
        *,
        topics: Optional[Sequence[str]] = None,
        storage_id: str = "mcap",
    ) -> Iterator[Tuple[str, Any, int]]:
        """MCAP에서 지정 토픽을 역직렬화하여 `(topic, msg, timestamp_ns)` 순회."""
        import rosbag2_py
        from rclpy.serialization import deserialize_message

        reader = cls._open_reader(bag_dir, storage_id=storage_id)
        type_map = {t.name: t.type for t in reader.get_all_topics_and_types()}
        if topics is not None:
            reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))

        cls_cache: Dict[str, Any] = {}
        try:
            while reader.has_next():
                topic, data, ts_ns = reader.read_next()
                type_str = type_map.get(topic)
                if not type_str:
                    continue
                if type_str not in cls_cache:
                    cls_cache[type_str] = _resolve_msg_type(type_str)
                msg = deserialize_message(data, cls_cache[type_str])
                yield topic, msg, int(ts_ns)
        finally:
            if hasattr(reader, "close"):
                reader.close()

    @classmethod
    def inspect(cls, bag_dir: Union[str, Path], *, storage_id: str = "mcap") -> Dict[str, Any]:
        """MCAP 에피소드 메타데이터·토픽별 개수·맥락·이벤트 요약을 반환합니다."""
        reader = cls._open_reader(bag_dir, storage_id=storage_id)
        topics_meta = {t.name: t.type for t in reader.get_all_topics_and_types()}
        if hasattr(reader, "close"):
            reader.close()

        counts: Dict[str, int] = {name: 0 for name in topics_meta}
        first_ns: Optional[int] = None
        last_ns: Optional[int] = None
        contexts: List[dict] = []
        primitives: List[dict] = []
        events: List[dict] = []

        for topic, msg, ts_ns in cls.read_messages(bag_dir, storage_id=storage_id):
            counts[topic] = counts.get(topic, 0) + 1
            if first_ns is None or ts_ns < first_ns:
                first_ns = ts_ns
            if last_ns is None or ts_ns > last_ns:
                last_ns = ts_ns
            if topic == "/cobot2/episode_context":
                contexts.append(json.loads(msg.data))
            elif topic == "/cobot2/primitive_cmd":
                primitives.append(json.loads(msg.data))
            elif topic == "/cobot2/task_event":
                events.append(json.loads(msg.data))

        duration_s = (
            (last_ns - first_ns) / 1e9 if (first_ns is not None and last_ns is not None) else 0.0
        )
        return {
            "bag_dir": str(bag_dir),
            "topics": topics_meta,
            "counts": counts,
            "total_messages": sum(counts.values()),
            "duration_s": round(duration_s, 4),
            "episode_contexts": contexts,
            "primitive_cmds": primitives,
            "task_events": events,
        }

    @classmethod
    def replay(
        cls,
        node,
        bag_dir: Union[str, Path],
        *,
        topics: Optional[Sequence[str]] = None,
        speed: float = 1.0,
        remap: Optional[Dict[str, str]] = None,
        cancel_event: Optional[threading.Event] = None,
        storage_id: str = "mcap",
    ) -> Dict[str, int]:
        """MCAP에서 지정 토픽만 골라 ROS 2 토픽으로 재발행합니다 (RViz/디버깅용)."""
        if speed <= 0.0:
            raise ValueError(f"speed must be positive, got {speed}")

        reader = cls._open_reader(bag_dir, storage_id=storage_id)
        type_map = {t.name: t.type for t in reader.get_all_topics_and_types()}
        if hasattr(reader, "close"):
            reader.close()

        selected = set(topics) if topics is not None else set(type_map.keys())
        remap_map = dict(remap or {})
        pubs: Dict[str, Any] = {}
        replayed: Dict[str, int] = {}

        for src_topic in selected:
            type_str = type_map.get(src_topic)
            if not type_str:
                continue
            dst_topic = remap_map.get(src_topic, src_topic)
            msg_cls = _resolve_msg_type(type_str)
            pubs[src_topic] = node.create_publisher(msg_cls, dst_topic, 20)
            replayed[dst_topic] = 0

        # 구독자 디스커버리 짧은 대기
        time.sleep(0.1)

        prev_ts: Optional[int] = None
        try:
            for src_topic, msg, ts_ns in cls.read_messages(
                bag_dir, topics=list(pubs.keys()), storage_id=storage_id
            ):
                if cancel_event is not None and cancel_event.is_set():
                    break
                if prev_ts is not None and ts_ns > prev_ts:
                    wait_s = (ts_ns - prev_ts) / 1e9 / float(speed)
                    if wait_s > 0.0:
                        time.sleep(min(wait_s, 2.0))
                prev_ts = ts_ns
                pub = pubs.get(src_topic)
                if pub is not None:
                    pub.publish(msg)
                    dst = remap_map.get(src_topic, src_topic)
                    replayed[dst] = replayed.get(dst, 0) + 1
        finally:
            for pub in pubs.values():
                try:
                    node.destroy_publisher(pub)
                except Exception:
                    pass
        return replayed


def export_mcap_to_csv(
    bag_dir: Union[str, Path],
    csv_path: Union[str, Path],
    *,
    storage_id: str = "mcap",
) -> int:
    """오프라인 변환기 1차(`mcap_to_csv`): MCAP → 시계열 진단/리포트 CSV."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "t_rel_s",
        "timestamp_ns",
        "topic",
        "x_mm",
        "y_mm",
        "z_mm",
        "fx_n",
        "fy_n",
        "fz_n",
        "robot_state",
        "grip_width_mm",
        "grip_busy",
        "grip_detected",
        "phase",
        "event_or_step",
        "detail_json",
    )

    first_ns: Optional[int] = None
    last_xyz = ["", "", ""]
    last_f = ["", "", ""]
    last_state = ""
    last_gw = ""
    last_busy = ""
    last_grip = ""
    rows_written = 0

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for topic, msg, ts_ns in BagReplayer.read_messages(bag_dir, storage_id=storage_id):
            if first_ns is None:
                first_ns = ts_ns
            t_rel = f"{(ts_ns - first_ns) / 1e9:.4f}"
            phase = ""
            ev_name = ""
            detail = ""

            if topic == "/rt_topic/actual_tcp_position" and len(msg.data) >= 3:
                last_xyz = [f"{float(msg.data[i]):.3f}" for i in range(3)]
            elif topic == "/rt_topic/external_tcp_force" and len(msg.data) >= 3:
                last_f = [f"{float(msg.data[i]):.3f}" for i in range(3)]
            elif topic == "/rt_topic/robot_state" and len(msg.data) >= 1:
                last_state = str(int(round(float(msg.data[0]))))
            elif topic == "/onrobot/status":
                last_gw = f"{int(msg.gwdf) / 10.0:.1f}"
                gsta = int(msg.gsta)
                last_busy = str(int(bool(gsta & 1)))
                last_grip = str(int(bool(gsta & 2)))
            elif topic == "/cobot2/task_event":
                data = json.loads(msg.data)
                phase = str(data.get("phase", ""))
                ev_name = str(data.get("event", ""))
                detail = msg.data
            elif topic == "/cobot2/primitive_cmd":
                data = json.loads(msg.data)
                ev_name = f"{data.get('step_type', '')}:{data.get('label', '')}"
                detail = msg.data
            elif topic == "/cobot2/episode_context":
                ev_name = "episode_context"
                detail = msg.data
            else:
                continue

            writer.writerow(
                [
                    t_rel,
                    ts_ns,
                    topic,
                    *last_xyz,
                    *last_f,
                    last_state,
                    last_gw,
                    last_busy,
                    last_grip,
                    phase,
                    ev_name,
                    detail,
                ]
            )
            rows_written += 1

    return rows_written


# ---------------------------------------------------------------------------
# 헤드리스 자가 검증 (`python3 bag_recorder.py --self-test`)
# ---------------------------------------------------------------------------

def _configure_local_dds() -> None:
    local_xml = Path(__file__).resolve().parent / "config" / "cyclonedds" / "cyclonedds.xml"
    if local_xml.is_file():
        os.environ["CYCLONEDDS_URI"] = f"file://{local_xml}"
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"


def _self_test() -> None:
    _configure_local_dds()
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from std_msgs.msg import Float64MultiArray, String

    rclpy.init()
    pub_node = rclpy.create_node("bag_self_test_pub")
    rec_node = rclpy.create_node("bag_self_test_rec")
    sub_node = rclpy.create_node("bag_self_test_sub")
    ex = MultiThreadedExecutor(num_threads=4)
    for n in (pub_node, rec_node, sub_node):
        ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    with tempfile.TemporaryDirectory() as tmpdir:
        bag_dir = Path(tmpdir) / "ep_self_test"
        csv_path = Path(tmpdir) / "ep_self_test.csv"
        try:
            pos_pub = pub_node.create_publisher(Float64MultiArray, "/rt_topic/actual_tcp_position", 10)
            force_pub = pub_node.create_publisher(Float64MultiArray, "/rt_topic/external_tcp_force", 10)

            with BagRecorder(rec_node, bag_dir, profile=PROFILE_DEBUG) as rec:
                rec.record_episode_context({"task_id": "bag-st-1", "raw_utterance": "컵 가져다 줘"})
                rec.record_primitive_cmd({"step_type": "ArmStep", "label": "handover_transport"})
                time.sleep(0.15)
                for i in range(6):
                    m = Float64MultiArray()
                    m.data = [400.0 + i * 5.0, 0.0, 300.0, 0.0, 180.0, 0.0]
                    pos_pub.publish(m)
                    fm = Float64MultiArray()
                    fm.data = [0.0, 0.0, float(i)]
                    force_pub.publish(fm)
                    time.sleep(0.03)
                rec.record_task_event({"phase": "RETREAT", "event": "task_succeeded", "holding_object": False})
                time.sleep(0.1)

            info = BagReplayer.inspect(bag_dir)
            assert len(info["episode_contexts"]) == 1, info
            assert info["episode_contexts"][0]["raw_utterance"] == "컵 가져다 줘"
            assert len(info["primitive_cmds"]) == 1
            assert len(info["task_events"]) == 1
            assert info["counts"]["/rt_topic/actual_tcp_position"] >= 3, info["counts"]

            rows = export_mcap_to_csv(bag_dir, csv_path)
            assert rows >= 5 and csv_path.is_file()

            # 선택 토픽 재발행 + 리매핑 수신 왕복 검증
            received: List[str] = []
            sub_node.create_subscription(
                String, "/replay/task_event", lambda m: received.append(m.data), 10
            )
            replayed = BagReplayer.replay(
                pub_node,
                bag_dir,
                topics=["/cobot2/task_event"],
                remap={"/cobot2/task_event": "/replay/task_event"},
                speed=10.0,
            )
            time.sleep(0.15)
            assert replayed.get("/replay/task_event", 0) == 1, replayed
            assert len(received) == 1 and "task_succeeded" in received[0], received

            print(
                f"bag_recorder.py --self-test OK "
                f"(mcap msgs={info['total_messages']}, csv_rows={rows}, replay=OK)"
            )
        finally:
            ex.shutdown()
            for n in (pub_node, rec_node, sub_node):
                n.destroy_node()
            rclpy.try_shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="cobot2 Raw MCAP 녹화/검사/재생/CSV 도구")
    parser.add_argument("--self-test", action="store_true", help="헤드리스 MCAP 녹화·재생 왕복 검증")
    sub = parser.add_subparsers(dest="cmd")

    p_ins = sub.add_parser("inspect", help="MCAP 에피소드 요약 출력")
    p_ins.add_argument("bag_dir", help="MCAP 디렉터리 경로")

    p_csv = sub.add_parser("export-csv", help="MCAP을 진단용 CSV로 변환")
    p_csv.add_argument("bag_dir", help="MCAP 디렉터리 경로")
    p_csv.add_argument("csv_path", help="출력 CSV 파일 경로")

    p_rep = sub.add_parser("replay", help="선택 토픽을 ROS 2로 재발행")
    p_rep.add_argument("bag_dir", help="MCAP 디렉터리 경로")
    p_rep.add_argument("--topics", nargs="*", default=None, help="재발행할 토픽 목록 (생략 시 전체)")
    p_rep.add_argument("--speed", type=float, default=1.0, help="재생 배속 (기본 1.0)")

    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return

    if args.cmd == "inspect":
        info = BagReplayer.inspect(args.bag_dir)
        print(json.dumps(info, ensure_ascii=False, indent=2))
    elif args.cmd == "export-csv":
        n = export_mcap_to_csv(args.bag_dir, args.csv_path)
        print(f"CSV 변환 완료: {args.csv_path} ({n} rows)")
    elif args.cmd == "replay":
        import rclpy

        rclpy.init()
        node = rclpy.create_node("cobot2_bag_replayer")
        try:
            counts = BagReplayer.replay(node, args.bag_dir, topics=args.topics, speed=args.speed)
            print("재생 완료:", json.dumps(counts, ensure_ascii=False))
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
