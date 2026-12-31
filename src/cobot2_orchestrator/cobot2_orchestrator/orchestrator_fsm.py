"""Pure-Python Stage A lightweight FSM for closed-loop task orchestration.

Design constraints:
  - Zero ROS 2 (`rclpy`) and zero `json` imports.
  - Pure decision/state logic stays decoupled so Stage C can swap the FSM runner
    for a Behavior Tree (`py_trees`) without rewriting target resolution or safety rules.
  - Exposes bounded internal `trace` entries for dual-mode observability and testing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple

from .scene_cache import ResolvedTarget, SceneCache
from .voice_parser import (
    KIND_COMMAND,
    KIND_CONTROL,
    KIND_END,
    KIND_KEYWORD,
    KIND_OBJECT,
    ParsedVoiceEvent,
)


class OrchestratorPhase(str, Enum):
    WATCHING_IDLE = "WATCHING_IDLE"
    PRE_CHECK = "PRE_CHECK"
    EXECUTING = "EXECUTING"
    RETRY = "RETRY"
    NEED_OPERATOR = "NEED_OPERATOR"


GAZE_POINT = "gaze_point"           # 목적지: 확정한 내려놓을 곳 (GazeSelection role="destination")


@dataclass(frozen=True)
class TraceEntry:
    time_s: float
    from_state: str
    to_state: str
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class UtteranceBundle:
    """Ordered events collected for a single finalized utterance."""

    utterance_id: int
    events: Tuple[ParsedVoiceEvent, ...]
    has_deictic: bool
    commands: Tuple[str, ...]
    object_labels: Tuple[str, ...]
    destinations: Tuple[str, ...]
    controls: Tuple[str, ...]


@dataclass(frozen=True)
class MissionPlan:
    """Concrete manipulation plan handed to the ROS adapter layer."""

    task_id: str
    utterance_id: int
    action: str                         # PLACE_AT | HANDOVER | PRESS | RETURN_LOOKOUT | PICK_HOLD | PLACE_HELD
    target: Optional[ResolvedTarget]
    destination_zone: str
    release_mode: str
    enable_closed_loop_refine: bool
    follow_up_lookout: bool
    destination_point_m: Optional[Tuple[float, float, float]] = None


class UtteranceAccumulator:
    """Accumulates ordered `VoiceEvent` items per `utterance_id` until `KIND_END`."""

    def __init__(self, *, max_pending_utterances: int = 8) -> None:
        self._pending: Dict[int, List[ParsedVoiceEvent]] = {}
        self._order: Deque[int] = deque()
        self._max_pending = int(max_pending_utterances)

    def reset(self) -> None:
        self._pending.clear()
        self._order.clear()

    def push(self, event: ParsedVoiceEvent) -> Optional[UtteranceBundle]:
        uid = int(event.utterance_id)
        if uid not in self._pending:
            while len(self._order) >= self._max_pending:
                old = self._order.popleft()
                self._pending.pop(old, None)
            self._pending[uid] = []
            self._order.append(uid)

        bucket = self._pending[uid]
        bucket.append(event)
        if event.kind != KIND_END:
            return None

        ordered = tuple(sorted(bucket, key=lambda e: e.seq))
        self._pending.pop(uid, None)
        try:
            self._order.remove(uid)
        except ValueError:
            pass

        commands = tuple(e.canonical for e in ordered if e.kind == KIND_COMMAND)
        has_deictic = any(e.kind == KIND_OBJECT and e.is_deictic for e in ordered)
        obj_labels = tuple(e.canonical for e in ordered if e.kind == KIND_OBJECT and not e.is_deictic)
        destinations = tuple(e.canonical for e in ordered if e.kind == KIND_KEYWORD and e.role == "destination")
        controls = tuple(e.canonical for e in ordered if e.kind == KIND_CONTROL)
        return UtteranceBundle(
            utterance_id=uid,
            events=ordered,
            has_deictic=has_deictic,
            commands=commands,
            object_labels=obj_labels,
            destinations=destinations,
            controls=controls,
        )


@dataclass
class TaskOutcomeDecision:
    next_state: OrchestratorPhase
    should_retry: bool
    reason: str
    message: str


class OrchestratorFSM:
    """Stage A closed-loop orchestrator state machine."""

    def __init__(
        self,
        *,
        max_grasp_missed_retries: int = 1,
        enable_closed_loop_refine: bool = False,
        auto_return_lookout: bool = True,
        default_destination_zone: str = "place_default",
        default_release_mode: str = "hybrid",
    ) -> None:
        self.max_grasp_missed_retries = max(0, int(max_grasp_missed_retries))
        self.enable_closed_loop_refine = bool(enable_closed_loop_refine)
        self.auto_return_lookout = bool(auto_return_lookout)
        self.default_destination_zone = str(default_destination_zone)
        self.default_release_mode = str(default_release_mode)

        self.state: OrchestratorPhase = OrchestratorPhase.WATCHING_IDLE
        self.active_task_id: str = ""
        self.active_utterance_id: int = 0
        self.last_action: str = ""
        self.last_error_code: str = ""
        self.message: str = "READY"
        self.retry_count: int = 0
        self._task_seq: int = 0
        self.held_on_purpose: bool = False      # PICK_HOLD가 잘 끝나 들고 있는지. 다른 이유로 들고 있으면(Fail-Hold) 사람이 확인해야 한다
        self.trace: Deque[TraceEntry] = deque(maxlen=100)

    def _transition(self, target: OrchestratorPhase, reason: str, *, now_s: float, detail: str = "") -> None:
        prev = self.state
        self.state = target
        self.trace.append(
            TraceEntry(
                time_s=float(now_s),
                from_state=prev.value,
                to_state=target.value,
                reason=reason,
                detail=detail,
            )
        )

    def reset_to_idle(self, *, now_s: float, reason: str = "operator_reset") -> None:
        self.active_task_id = ""
        self.active_utterance_id = 0
        self.last_error_code = ""
        self.retry_count = 0
        self.message = "IDLE"
        self._transition(OrchestratorPhase.WATCHING_IDLE, reason, now_s=now_s)

    def plan_from_utterance(
        self,
        bundle: UtteranceBundle,
        scene_cache: SceneCache,
        *,
        executor_busy: bool,
        holding_object: bool,
        now_s: float,
    ) -> Tuple[Optional[MissionPlan], str]:
        """Validate safety/state preconditions and build a `MissionPlan`."""
        if bundle.controls and not bundle.commands:
            self.message = "VOICE_SESSION_STOP_IGNORED"
            return None, "CONTROL_ONLY"

        if self.state != OrchestratorPhase.WATCHING_IDLE:
            return None, f"NOT_IDLE:{self.state.value}"

        if not bundle.commands:
            return None, "NO_COMMAND"

        action = bundle.commands[0]
        if executor_busy:
            self.last_error_code = "EXECUTOR_BUSY"
            self.message = "task_executor busy"
            return None, "EXECUTOR_BUSY"

        self._transition(OrchestratorPhase.PRE_CHECK, "utterance_received", now_s=now_s, detail=action)
        self.active_utterance_id = int(bundle.utterance_id)

        target, place = None, None
        self.held_on_purpose = self.held_on_purpose and holding_object
        if action == "RETURN_LOOKOUT":
            pass
        elif self.held_on_purpose or action == "PLACE_HELD" and not holding_object:
            err = ""
            if action != "PLACE_HELD":
                err = "HOLDING_OBJECT"
            elif not holding_object:
                err = "NOT_HOLDING"
            elif not bundle.destinations:
                err = "NO_DESTINATION"
            elif bundle.destinations[0] == GAZE_POINT:
                place = scene_cache.take_place(now_s=now_s)
                err = "" if place is not None else "NO_FRESH_PLACE"
            if err:
                self.last_error_code = err
                self.message = f"받지 않음: {err}"
                self._transition(OrchestratorPhase.WATCHING_IDLE, "held_command_rejected", now_s=now_s, detail=err)
                return None, err
        else:
            if holding_object:
                self.last_error_code = "HOLDING_OBJECT"
                self.message = "이미 물체를 파지 중입니다 (Fail-Hold 확인 필요)."
                self._transition(OrchestratorPhase.NEED_OPERATOR, "holding_object_block", now_s=now_s, detail=action)
                return None, "HOLDING_OBJECT"

            target, err = self._resolve_target(bundle, scene_cache, now_s=now_s)
            if target is None:
                self.last_error_code = err
                self.message = f"타깃 확정 실패: {err}"
                self._transition(OrchestratorPhase.WATCHING_IDLE, "target_resolve_failed", now_s=now_s, detail=err)
                return None, err

        self._task_seq += 1
        task_id = f"orch_{bundle.utterance_id}_{self._task_seq}"
        dest_zone = bundle.destinations[0] if bundle.destinations else self.default_destination_zone
        self.active_task_id = task_id
        self.last_action = action
        self.last_error_code = ""
        self.retry_count = 0
        self.message = f"PLAN:{action}"
        return (
            MissionPlan(
                task_id=task_id,
                utterance_id=bundle.utterance_id,
                action=action,
                target=target,
                destination_zone=dest_zone,
                release_mode=self.default_release_mode,
                enable_closed_loop_refine=self.enable_closed_loop_refine,
                follow_up_lookout=(self.auto_return_lookout and action != "RETURN_LOOKOUT"),
                destination_point_m=place,
            ),
            "",
        )

    def _resolve_target(
        self, bundle: UtteranceBundle, scene_cache: SceneCache, *, now_s: float
    ) -> Tuple[Optional[ResolvedTarget], str]:
        # Prefer deictic gaze selection when the user explicitly said "이거/그거/저거".
        if bundle.has_deictic:
            return scene_cache.resolve_deictic(now_s=now_s)
        if bundle.object_labels:
            return scene_cache.resolve_by_label(bundle.object_labels[0], now_s=now_s)
        # Fallback: if a command ("가져와"/"옮겨") arrived without object label, require fresh gaze.
        return scene_cache.resolve_deictic(now_s=now_s)

    def mark_executing(self, task_id: str, *, now_s: float, detail: str = "") -> None:
        self.active_task_id = task_id
        self._transition(OrchestratorPhase.EXECUTING, "execute_task_sent", now_s=now_s, detail=detail)

    def mark_precheck_failed(self, error_code: str, message: str, *, now_s: float) -> None:
        self.last_error_code = error_code
        self.message = message
        self.active_task_id = ""
        self._transition(OrchestratorPhase.WATCHING_IDLE, "estimate_grasp_failed", now_s=now_s, detail=error_code)

    def handle_task_outcome(
        self,
        *,
        status: str,
        error_code: str,
        holding_object: bool,
        message: str,
        now_s: float,
    ) -> TaskOutcomeDecision:
        """Apply Stage A retry & Fail-Hold safety transitions after `ExecuteTask` finishes."""
        norm_status = str(status or "").upper()
        norm_err = str(error_code or "").upper()
        succeeded = norm_status == "SUCCEEDED" and not norm_err
        self.held_on_purpose = holding_object and (self.held_on_purpose or succeeded and self.last_action == "PICK_HOLD")

        if norm_err == "PLACE_REJECTED" and self.held_on_purpose:
            # 움직이기 전에 거절됐고 물체를 그대로 들고 있다: 다른 곳을 고르면 된다
            self.last_error_code, self.active_task_id, self.message = norm_err, "", message
            self._transition(OrchestratorPhase.WATCHING_IDLE, "place_rejected", now_s=now_s, detail=message)
            return TaskOutcomeDecision(OrchestratorPhase.WATCHING_IDLE, False, "place_rejected", message)

        if succeeded:
            self.last_error_code = ""
            self.retry_count = 0
            self.active_task_id = ""
            self.message = "SUCCEEDED"
            self._transition(OrchestratorPhase.WATCHING_IDLE, "task_succeeded", now_s=now_s)
            return TaskOutcomeDecision(
                next_state=OrchestratorPhase.WATCHING_IDLE,
                should_retry=False,
                reason="task_succeeded",
                message=message or "완료",
            )

        # Safety invariant: retry ONLY on empty-hand GRASP_MISSED within retry budget.
        can_retry = (
            norm_err == "GRASP_MISSED"
            and (not holding_object)
            and self.retry_count < self.max_grasp_missed_retries
        )
        if can_retry:
            self.retry_count += 1
            self.last_error_code = norm_err
            self.message = f"RETRY({self.retry_count}/{self.max_grasp_missed_retries}): {norm_err}"
            self._transition(OrchestratorPhase.RETRY, "grasp_missed_retry", now_s=now_s, detail=self.message)
            return TaskOutcomeDecision(
                next_state=OrchestratorPhase.RETRY,
                should_retry=True,
                reason="grasp_missed_retry",
                message=self.message,
            )

        # Fail-Hold / safety stop / exhausted retries require explicit operator confirmation.
        self.last_error_code = norm_err or norm_status or "UNKNOWN_FAILURE"
        self.message = f"NEED_OPERATOR: {self.last_error_code} | {message}"
        self._transition(
            OrchestratorPhase.NEED_OPERATOR,
            "fail_hold_or_unrecoverable",
            now_s=now_s,
            detail=f"{self.last_error_code},holding={holding_object}",
        )
        return TaskOutcomeDecision(
            next_state=OrchestratorPhase.NEED_OPERATOR,
            should_retry=False,
            reason=self.last_error_code,
            message=self.message,
        )
