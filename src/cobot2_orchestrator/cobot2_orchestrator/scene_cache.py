"""Pure-Python workspace scene & gaze cache (REP-103 SI units, zero ROS 2 imports)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

from .boundary_adapters import GazeSelectionData, SceneObjectData, SceneStateData


@dataclass(frozen=True)
class ResolvedTarget:
    """Resolved target specification produced from gaze selection and/or scene cache."""

    origin: str                         # "gaze_pixel" | "gaze_point" | "scene_label"
    object_id: str
    label: str
    point_m: Optional[Tuple[float, float, float]]
    has_pixel: bool = False
    u: int = 0
    v: int = 0
    image_width: int = 0
    image_height: int = 0
    in_view: bool = False


class SceneCache:
    """Holds latest normalized scene snapshot and gaze selection with freshness guards."""

    def __init__(self, *, max_gaze_age_s: float = 30.0, max_scene_age_s: float = 15.0) -> None:
        self.max_gaze_age_s = float(max_gaze_age_s)
        self.max_scene_age_s = float(max_scene_age_s)
        self._scene: Optional[SceneStateData] = None
        self._scene_rx_s: float = 0.0
        self._gaze: Optional[GazeSelectionData] = None
        self._gaze_rx_s: float = 0.0
        self._latched_gaze: Optional[GazeSelectionData] = None
        self._place: Optional[Tuple[float, float, float]] = None
        self._place_rx_s: float = 0.0

    def reset(self) -> None:
        """Clear cached observations (used between independent test cycles or operator reset)."""
        self._scene = None
        self._scene_rx_s = 0.0
        self._gaze = None
        self._gaze_rx_s = 0.0
        self._latched_gaze = None
        self._place = None

    def update_place(self, point_m: Tuple[float, float, float], *, rx_time_s: float) -> None:
        """확정한 내려놓을 곳. 집을 물건과 섞이지 않게 따로 둔다."""
        self._place, self._place_rx_s = point_m, float(rx_time_s)

    def take_place(self, *, now_s: float) -> Optional[Tuple[float, float, float]]:
        """확정한 내려놓을 곳을 한 번만 꺼낸다. 없거나 오래됐으면 None"""
        place, self._place = self._place, None
        return place if (float(now_s) - self._place_rx_s) <= self.max_gaze_age_s else None

    def update_scene(self, scene: SceneStateData, *, rx_time_s: float) -> None:
        self._scene = scene
        self._scene_rx_s = float(rx_time_s)

    def update_gaze(self, gaze: GazeSelectionData, *, rx_time_s: float) -> None:
        # Preserve pixel metadata when a point-only confirmation arrives only if newer,
        # otherwise replace wholesale so stale pixels from an earlier target never leak.
        self._gaze = gaze
        self._gaze_rx_s = float(rx_time_s)

    def latch_current_gaze(self, *, now_s: float) -> bool:
        """Stage B hook: freeze the current fresh gaze snapshot when a deictic token arrives."""
        fresh = self.fresh_gaze(now_s=now_s)
        if fresh is None:
            return False
        self._latched_gaze = fresh
        return True

    def clear_latch(self) -> None:
        self._latched_gaze = None

    @property
    def scene_object_count(self) -> int:
        return len(self._scene.objects) if self._scene is not None else 0

    def has_fresh_gaze(self, *, now_s: float) -> bool:
        return self.fresh_gaze(now_s=now_s) is not None

    def fresh_scene(self, *, now_s: float) -> Optional[SceneStateData]:
        if self._scene is None:
            return None
        if (float(now_s) - self._scene_rx_s) > self.max_scene_age_s:
            return None
        return self._scene

    def fresh_gaze(self, *, now_s: float) -> Optional[GazeSelectionData]:
        if self._gaze is None:
            return None
        if (float(now_s) - self._gaze_rx_s) > self.max_gaze_age_s:
            return None
        return self._gaze

    def _nearest_scene_object(
        self, point_m: Tuple[float, float, float], *, now_s: float, max_dist_m: float = 0.08
    ) -> Optional[SceneObjectData]:
        scene = self.fresh_scene(now_s=now_s)
        if scene is None:
            return None
        best: Optional[SceneObjectData] = None
        best_d = max_dist_m
        for obj in scene.objects:
            if obj.at_edge:
                continue
            dx = obj.position_m[0] - point_m[0]
            dy = obj.position_m[1] - point_m[1]
            d = math.hypot(dx, dy)
            if d < best_d:
                best_d = d
                best = obj
        return best

    def resolve_deictic(self, *, now_s: float) -> Tuple[Optional[ResolvedTarget], str]:
        """Resolve '이거/그거/저거' against latched or latest fresh gaze selection."""
        gaze = self._latched_gaze or self.fresh_gaze(now_s=now_s)
        self._latched_gaze = None
        if gaze is None:
            return None, "NO_FRESH_GAZE"
        if gaze.problem:
            return None, f"GAZE_PROBLEM:{gaze.problem}"
        if gaze.arm_moving:
            return None, "GAZE_ARM_MOVING"

        obj_id = gaze.object_id
        label = gaze.label
        if gaze.point_m is not None and not obj_id:
            near = self._nearest_scene_object(gaze.point_m, now_s=now_s)
            if near is not None:
                obj_id = near.obj_id
                if not label:
                    label = near.label

        if gaze.has_pixel and gaze.in_view:
            return (
                ResolvedTarget(
                    origin="gaze_pixel",
                    object_id=obj_id,
                    label=label or "object",
                    point_m=gaze.point_m,
                    has_pixel=True,
                    u=gaze.u,
                    v=gaze.v,
                    image_width=gaze.image_width,
                    image_height=gaze.image_height,
                    in_view=True,
                ),
                "",
            )
        if gaze.point_m is not None:
            return (
                ResolvedTarget(
                    origin="gaze_point",
                    object_id=obj_id,
                    label=label or "object",
                    point_m=gaze.point_m,
                ),
                "",
            )
        return None, "GAZE_OUT_OF_VIEW"

    def resolve_by_label(self, label: str, *, now_s: float) -> Tuple[Optional[ResolvedTarget], str]:
        """Resolve an explicit object keyword against the fresh scene cache."""
        scene = self.fresh_scene(now_s=now_s)
        if scene is None:
            return None, "NO_FRESH_SCENE"
        want = label.strip().lower()
        for obj in scene.objects:
            if obj.at_edge or obj.stale:
                continue
            if obj.label.strip().lower() == want or obj.obj_id.strip().lower() == want:
                return (
                    ResolvedTarget(
                        origin="scene_label",
                        object_id=obj.obj_id,
                        label=obj.label or want,
                        point_m=obj.position_m,
                    ),
                    "",
                )
        return None, f"OBJECT_NOT_IN_SCENE:{want}"
