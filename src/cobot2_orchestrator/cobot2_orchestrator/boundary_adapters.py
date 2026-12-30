"""Quarantined boundary adapters translating legacy JSON string topics to canonical SI dataclasses.

Invariant:
  - External JSON parsing (`json.loads`) for `/table/objects`, `/gaze/confirmed`,
    `/gaze/confirmed_pixel`, and `/voice/keyword` is strictly isolated in this module.
  - All physical units are normalized from legacy mm/deg payloads to REP-103 SI (m/rad).
  - Contains zero ROS 2 (`rclpy`) imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, List, Optional, Tuple

from .voice_parser import (
    KIND_END,
    KIND_KEYWORD,
    KIND_OBJECT,
    ParsedVoiceEvent,
)


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _parse_point_mm_to_m(raw_pt: Any) -> Optional[Tuple[float, float, float]]:
    if not isinstance(raw_pt, (list, tuple)) or len(raw_pt) < 3:
        return None
    try:
        x, y, z = float(raw_pt[0]), float(raw_pt[1]), float(raw_pt[2])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    return (x * 1e-3, y * 1e-3, z * 1e-3)


@dataclass(frozen=True)
class SceneObjectData:
    """Normalized scene object (REP-103 SI: base_link meters, radians)."""

    obj_id: str
    label: str
    position_m: Tuple[float, float, float]
    width_m: float
    length_m: float
    height_m: float
    yaw_rad: float = 0.0
    age_s: float = 0.0
    stale: bool = False
    near_cable: bool = False
    at_edge: bool = False


@dataclass(frozen=True)
class SceneStateData:
    """Normalized workspace scene snapshot."""

    stamp_s: float
    arm_moving: bool
    seen_ratio: float
    source: str
    problem: str
    objects: Tuple[SceneObjectData, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GazeSelectionData:
    """Normalized gaze target/confirmation (REP-103 SI: base_link meters)."""

    stamp_s: float
    confirmed: bool
    object_id: str
    label: str
    source: str
    point_m: Optional[Tuple[float, float, float]]
    has_pixel: bool = False
    u: int = 0
    v: int = 0
    image_width: int = 0
    image_height: int = 0
    in_view: bool = False
    arm_moving: bool = False
    problem: str = ""


def parse_table_objects_json(raw: str, *, now_s: float) -> Tuple[Optional[SceneStateData], str]:
    """Parse `/table/objects` JSON (`live_table.py`) into SI `SceneStateData`.

    Expected legacy schema:
      {t_ns, arm_moving, seen, problem,
       objects: [{id, x, y, height, size:[long, short], angle, age_s, stale, near_cable, at_edge}]}
      where x, y, height, size are in mm and angle is in degrees.
    """
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return None, f"invalid_json:{exc}"
    if not isinstance(payload, dict):
        return None, "payload_not_dict"

    raw_objs = payload.get("objects", [])
    if not isinstance(raw_objs, list):
        return None, "objects_not_list"

    parsed_objs: List[SceneObjectData] = []
    for item in raw_objs:
        if not isinstance(item, dict):
            continue
        x_mm = item.get("x")
        y_mm = item.get("y")
        h_mm = item.get("height", 0.0)
        if x_mm is None or y_mm is None:
            continue
        x_f, y_f, h_f = _finite_float(x_mm, math.nan), _finite_float(y_mm, math.nan), _finite_float(h_mm, 0.0)
        if not (math.isfinite(x_f) and math.isfinite(y_f)):
            continue
        raw_size = item.get("size") or [0.0, 0.0]
        if isinstance(raw_size, (list, tuple)) and len(raw_size) >= 2:
            s0 = max(0.0, _finite_float(raw_size[0], 0.0))
            s1 = max(0.0, _finite_float(raw_size[1], 0.0))
            long_mm, short_mm = max(s0, s1), min(s0, s1)
        else:
            long_mm = short_mm = 0.0
        parsed_objs.append(
            SceneObjectData(
                obj_id=str(item.get("id", "")),
                label=str(item.get("label", item.get("name", ""))),
                position_m=(x_f * 1e-3, y_f * 1e-3, max(0.0, h_f) * 1e-3),
                width_m=short_mm * 1e-3,
                length_m=long_mm * 1e-3,
                height_m=max(0.0, h_f) * 1e-3,
                yaw_rad=math.radians(_finite_float(item.get("angle", 0.0), 0.0)),
                age_s=max(0.0, _finite_float(item.get("age_s", 0.0), 0.0)),
                stale=bool(item.get("stale", False)),
                near_cable=bool(item.get("near_cable", False)),
                at_edge=bool(item.get("at_edge", False)),
            )
        )

    t_ns = payload.get("t_ns")
    stamp_s = _finite_float(t_ns, 0.0) * 1e-9 if t_ns else float(now_s)
    problem = str(payload.get("problem") or "")
    return (
        SceneStateData(
            stamp_s=stamp_s if stamp_s > 0.0 else float(now_s),
            arm_moving=bool(payload.get("arm_moving", False)),
            seen_ratio=max(0.0, min(1.0, _finite_float(payload.get("seen", 0.0), 0.0))),
            source="live_table",
            problem=problem,
            objects=tuple(parsed_objs),
        ),
        "",
    )


def parse_gaze_confirmed_json(raw: str, *, now_s: float) -> Tuple[Optional[GazeSelectionData], str]:
    """Parse `/gaze/confirmed` or `/gazed_object` JSON into SI `GazeSelectionData`."""
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return None, f"invalid_json:{exc}"
    if not isinstance(payload, dict):
        return None, "payload_not_dict"

    if "selected" in payload and not payload.get("selected"):
        return None, "unselected"

    pt_m = _parse_point_mm_to_m(payload.get("point"))
    if pt_m is None:
        pt_m = _parse_point_mm_to_m(payload.get("base_mm"))
    if pt_m is None:
        return None, "missing_point"

    raw_t = payload.get("t", payload.get("stamp"))
    stamp_s = _finite_float(raw_t, float(now_s)) if raw_t is not None else float(now_s)
    if stamp_s <= 0.0:
        stamp_s = float(now_s)

    return (
        GazeSelectionData(
            stamp_s=stamp_s,
            confirmed=True,
            object_id=str(payload.get("id", payload.get("object_id", ""))),
            label=str(payload.get("name", payload.get("label", ""))),
            source="gaze_confirmed",
            point_m=pt_m,
            has_pixel=False,
            in_view=False,
            arm_moving=bool(payload.get("arm_moving", False)),
            problem=str(payload.get("problem") or ""),
        ),
        "",
    )


def parse_gaze_confirmed_pixel_json(raw: str, *, now_s: float) -> Tuple[Optional[GazeSelectionData], str]:
    """Parse `/gaze/confirmed_pixel` JSON (`PointPixel`) into SI `GazeSelectionData`."""
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return None, f"invalid_json:{exc}"
    if not isinstance(payload, dict):
        return None, "payload_not_dict"

    pt_m = _parse_point_mm_to_m(payload.get("point"))
    u_raw = payload.get("u")
    v_raw = payload.get("v")
    has_px = u_raw is not None and v_raw is not None
    u_i = int(round(_finite_float(u_raw, 0.0))) if has_px else 0
    v_i = int(round(_finite_float(v_raw, 0.0))) if has_px else 0

    if pt_m is None and not has_px:
        return None, "missing_point_and_pixel"

    raw_t = payload.get("t", payload.get("confirmed_t"))
    stamp_s = _finite_float(raw_t, float(now_s)) if raw_t is not None else float(now_s)
    if stamp_s <= 0.0:
        stamp_s = float(now_s)

    return (
        GazeSelectionData(
            stamp_s=stamp_s,
            confirmed=True,
            object_id=str(payload.get("id", payload.get("object_id", ""))),
            label=str(payload.get("name", payload.get("label", ""))),
            source="gaze_pixel",
            point_m=pt_m,
            has_pixel=has_px,
            u=u_i,
            v=v_i,
            image_width=int(max(0, _finite_float(payload.get("width", 0), 0.0))),
            image_height=int(max(0, _finite_float(payload.get("height", 0), 0.0))),
            in_view=bool(payload.get("in_view", False)),
            arm_moving=bool(payload.get("arm_moving", False)),
            problem=str(payload.get("problem") or ""),
        ),
        "",
    )


def parse_legacy_voice_keyword_json(
    raw: str,
    *,
    utterance_id: int,
    emit_end: bool = True,
) -> Tuple[List[ParsedVoiceEvent], str]:
    """Translate legacy `/voice/keyword` JSON (`{objects, destinations, text}`) into typed events."""
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return [], f"invalid_json:{exc}"
    if not isinstance(payload, dict):
        return [], "payload_not_dict"

    text = str(payload.get("text") or "").strip()
    objs = payload.get("objects") or []
    dsts = payload.get("destinations") or []
    if not isinstance(objs, list):
        objs = []
    if not isinstance(dsts, list):
        dsts = []

    events: List[ParsedVoiceEvent] = []
    for obj in objs:
        tok = str(obj).strip()
        if not tok:
            continue
        events.append(
            ParsedVoiceEvent(
                utterance_id=int(utterance_id),
                seq=len(events),
                kind=KIND_OBJECT,
                is_deictic=False,
                role="target",
                canonical=tok,
                raw_text=tok,
                source="legacy_voice",
            )
        )
    for dst in dsts:
        tok = str(dst).strip()
        if not tok:
            continue
        events.append(
            ParsedVoiceEvent(
                utterance_id=int(utterance_id),
                seq=len(events),
                kind=KIND_KEYWORD,
                is_deictic=False,
                role="destination",
                canonical=tok,
                raw_text=tok,
                source="legacy_voice",
            )
        )
    if emit_end and (events or text):
        events.append(
            ParsedVoiceEvent(
                utterance_id=int(utterance_id),
                seq=len(events),
                kind=KIND_END,
                is_deictic=False,
                role="session",
                canonical="END",
                raw_text=text,
                source="legacy_voice",
            )
        )
    return events, ""
