"""Pure-Python Korean utterance parser for the headless voice gateway node.

Produces ordered typed events (object/deictic -> command -> keyword -> end)
so both Stage A sentence parsing and Stage B streaming token emission share
the exact same output contract. Contains zero ROS 2 (`rclpy`) imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

KIND_OBJECT = 1
KIND_COMMAND = 2
KIND_KEYWORD = 3
KIND_END = 4
KIND_CONTROL = 5

_ASK = (
    r"(?:줘(?:요|라|봐|봐요)?|주(?:세요|십시오|시오|라|시겠어요|실래요)|줄래(?:요)?"
    r"|줄\s*수\s*있(?:어|나|니|을까|나요)(?:요)?)"
)
_AFTER_SPOKEN = rf"(?:\s*{_ASK}|라|요|봐|봐요)?"
_AFTER_STEM = r"(?:세요|십시오|시오|시죠|자|라|너라|렴)"
_END = r"(?!\w)(?!\s*(?:말고|말아|마(?!\w)))"
_NEG_PREFIX = re.compile(r"(?:^|[^\w])(?:안|못)\s*$")


def _any_phrase(words: Sequence[str]) -> str:
    return "(?:" + "|".join(r"\s*".join(re.escape(w.replace(" ", "")) for w in words)) + ")"


def _any_spaced(words: Sequence[str]) -> str:
    parts = [r"\s*".join(re.escape(ch) for ch in w.replace(" ", "")) for w in words]
    return "(?:" + "|".join(parts) + ")"


# Canonical intent mapping aligned with cobot2_control TaskGoalSpec.action.
DEFAULT_COMMAND_SPECS: Dict[str, dict] = {
    "PLACE_AT": {
        "spoken": ("옮겨", "옴겨", "놓아", "놔", "둬", "두"),
        "stem": ("옮기", "놓으"),
        "with_ask": ("옮겨다", "놓아다"),
    },
    "PRESS": {
        "spoken": ("눌러", "누르"),
        "stem": ("누르",),
        "with_ask": (),
    },
    "HANDOVER": {
        "spoken": ("가져와", "가지고 와", "줘", "건네"),
        "stem": ("가져오", "가지고 오", "건네"),
        "with_ask": ("가져다", "갖다"),
    },
    "PICK_HOLD": {
        "spoken": ("집어", "잡아"),
        "stem": ("집으", "잡으"),
        "with_ask": (),
    },
    "PLACE_HELD": {
        "spoken": ("내려놔", "내려놓아", "내려둬", "내려"),
        "stem": ("내려놓으", "내리"),
        "with_ask": (),
    },
    "RETURN_LOOKOUT": {
        "spoken": ("복귀", "돌아가", "관찰자세", "홈으로"),
        "stem": ("돌아가",),
        "with_ask": (),
    },
}

_THIS_WORD = r"[이그저]\s?(?:거|것)|[이그저](?:걸|건|게)"
_THIS_AFTER = r"(?:들|만|도|를|을|는|은|이|가|로|랑|하고|부터|까지|에|의|요|야|좀|다|지)*"
_THIS_RE = re.compile(rf"(?<!\w)({_THIS_WORD}){_THIS_AFTER}")
_STOP_RE = re.compile(r"(?<!\w)(?:스톱|스탑|stop)(?!\w)", re.IGNORECASE)

# Offline rule-based alias dictionaries (extensible via config/LLM without changing event schema).
DEFAULT_OBJECT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "apple": ("사과", "apple"),
    "orange": ("오렌지", "귤", "orange"),
    "banana": ("바나나", "banana"),
    "cup": ("컵", "머그컵", "머그", "cup", "mug"),
    "bottle": ("물병", "병", "음료수", "bottle"),
    "hammer": ("해머", "망치", "hammer"),
    "screwdriver": ("드라이버", "스크류드라이버", "screwdriver"),
    "wrench": ("렌치", "스패너", "wrench"),
    "button": ("버튼", "스위치", "호출버튼", "button", "switch"),
    "remote": ("리모컨", "리모콘", "remote"),
    "phone": ("폰", "휴대폰", "스마트폰", "phone"),
}

DEFAULT_DESTINATION_ALIASES: Dict[str, Tuple[str, ...]] = {
    "place_default": ("저기", "기본", "배치구역", "정해진 자리", "자리", "place_default"),
    "gaze_point": ("본 곳", "본 자리"),
    "origin": ("제자리", "원래 자리"),
    "pos1": ("1번", "pos1", "첫번째"),
    "pos2": ("2번", "pos2", "두번째"),
    "pos3": ("3번", "pos3", "세번째"),
    "tray": ("트레이", "쟁반", "정리함", "tray"),
}


@dataclass(frozen=True)
class ParsedVoiceEvent:
    """Pure-Python equivalent of `cobot2_msgs/VoiceEvent` (without Header)."""

    utterance_id: int
    seq: int
    kind: int
    is_deictic: bool
    role: str
    canonical: str
    raw_text: str
    source: str = "cli_service"

    def short_label(self) -> str:
        kind_names = {
            KIND_OBJECT: "object",
            KIND_COMMAND: "command",
            KIND_KEYWORD: "keyword",
            KIND_END: "end",
            KIND_CONTROL: "control",
        }
        prefix = kind_names.get(self.kind, str(self.kind))
        tag = f"{prefix}(this)" if self.is_deictic else prefix
        return f"{tag}:{self.canonical}"


def _build_command_patterns(specs: Mapping[str, dict]) -> Dict[str, re.Pattern[str]]:
    patterns: Dict[str, re.Pattern[str]] = {}
    for canonical, spec in specs.items():
        branches: List[str] = []
        spoken = spec.get("spoken") or ()
        stem = spec.get("stem") or ()
        with_ask = spec.get("with_ask") or ()
        if spoken:
            branches.append(_any_spaced(spoken) + _AFTER_SPOKEN)
        if stem:
            branches.append(_any_spaced(stem) + _AFTER_STEM)
        if with_ask:
            branches.append(_any_spaced(with_ask) + rf"\s*{_ASK}")
        if branches:
            patterns[canonical] = re.compile(f"(?:{'|'.join(branches)}){_END}")
    return patterns


_DEFAULT_CMD_PATTERNS = _build_command_patterns(DEFAULT_COMMAND_SPECS)


def _find_alias_matches(
    text: str,
    aliases: Mapping[str, Sequence[str]],
    *,
    role: str,
    kind: int,
    occupied_spans: List[Tuple[int, int]],
) -> List[Tuple[int, int, int, bool, str, str, str]]:
    """Find non-overlapping alias matches ordered by surface position."""
    hits: List[Tuple[int, int, int, bool, str, str, str]] = []
    # Match longer surface strings first to avoid sub-word shadows (e.g. "머그컵" before "컵").
    candidates: List[Tuple[str, str]] = []
    for canonical, words in aliases.items():
        for w in words:
            candidates.append((w, canonical))
    candidates.sort(key=lambda item: len(item[0]), reverse=True)

    lowered = text.lower()
    for word, canonical in candidates:
        pattern = re.compile(
            rf"(?<!\w){re.escape(word.lower())}(?=(?:을|를|이|가|은|는|에|로|으로|에서|좀|도|만)?(?!\w))"
            r"(?!\s*(?:을|를|이|가|은|는)?\s*(?:말고|말아|아니라))"
        )
        for m in pattern.finditer(lowered):
            s, e = m.start(), m.end()
            if any(not (e <= os_ or s >= oe) for os_, oe in occupied_spans):
                continue
            occupied_spans.append((s, e))
            hits.append((s, e, kind, False, role, canonical, text[s:e]))
    return hits


def parse_utterance(
    text: str,
    *,
    utterance_id: int,
    source: str = "cli_service",
    object_aliases: Optional[Mapping[str, Sequence[str]]] = None,
    destination_aliases: Optional[Mapping[str, Sequence[str]]] = None,
    emit_end: bool = True,
) -> List[ParsedVoiceEvent]:
    """Parse a Korean utterance into surface-ordered typed voice events.

    Invariant:
      - Negated commands ("안 옮겨", "옮겨 말고") are suppressed rather than emitted.
      - Session control ("스톱") emits KIND_CONTROL ("STOP_LISTEN"), never a robot E-Stop.
      - Events are strictly ordered by text position (`seq = 0, 1, ...`), ending with KIND_END.
    """
    raw = str(text or "").strip()
    if not raw:
        return []

    obj_map = object_aliases if object_aliases is not None else DEFAULT_OBJECT_ALIASES
    dst_map = destination_aliases if destination_aliases is not None else DEFAULT_DESTINATION_ALIASES

    # Raw tuples: (start, end, kind, is_deictic, role, canonical, surface_text)
    found: List[Tuple[int, int, int, bool, str, str, str]] = []
    occupied: List[Tuple[int, int]] = []

    # 1) Control word ("스톱" — stops listening session only)
    for m in _STOP_RE.finditer(raw):
        found.append((m.start(), m.end(), KIND_CONTROL, False, "session", "STOP_LISTEN", m.group(0)))
        occupied.append((m.start(), m.end()))

    # 2) Commands (ordered longest-first at each position to prevent "가져다 줘" -> "줘" duplicates)
    cmd_candidates: List[Tuple[int, int, str, str]] = []
    for canonical, pattern in _DEFAULT_CMD_PATTERNS.items():
        for m in pattern.finditer(raw):
            if _NEG_PREFIX.search(raw[: m.start()]):
                continue
            cmd_candidates.append((m.start(), m.end(), canonical, m.group(0)))
    cmd_candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
    for s, e, canonical, surface in cmd_candidates:
        if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
            continue
        occupied.append((s, e))
        found.append((s, e, KIND_COMMAND, False, "action", canonical, surface.strip()))

    # 3) Deictic references ("이거/그거/저거")
    for m in _THIS_RE.finditer(raw):
        s, e = m.start(), m.end()
        if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
            continue
        rest = raw[e:]
        if rest and re.match(r"\w", rest) and not any(cs == e for cs, _, _, _ in cmd_candidates):
            continue
        # Only mark the core deictic pronoun as occupied so trailing "이거 해머..." isn't swallowed.
        core = re.sub(r"\s+", "", m.group(1))
        occupied.append((s, m.end(1)))
        found.append((s, m.end(1), KIND_OBJECT, True, "target", "THIS", core))

    # 4) Explicit object & destination aliases (offline rule layer)
    found.extend(_find_alias_matches(raw, obj_map, role="target", kind=KIND_OBJECT, occupied_spans=occupied))
    found.extend(_find_alias_matches(raw, dst_map, role="destination", kind=KIND_KEYWORD, occupied_spans=occupied))

    # 들고 있는 것을 "저기에" 내려놓으라는 말은 기본 구역이 아니라 바라본 곳이다
    if any(item[5] == "PLACE_HELD" for item in found):
        found = [(*item[:5], "gaze_point", item[6]) if item[4] == "destination" and item[6] == "저기" else item for item in found]

    # Sort strictly by appearance order in the utterance.
    found.sort(key=lambda item: (item[0], item[1]))

    events: List[ParsedVoiceEvent] = []
    for seq, (_s, _e, kind, is_deictic, role, canonical, surface) in enumerate(found):
        events.append(
            ParsedVoiceEvent(
                utterance_id=int(utterance_id),
                seq=seq,
                kind=kind,
                is_deictic=is_deictic,
                role=role,
                canonical=canonical,
                raw_text=surface,
                source=source,
            )
        )

    if emit_end:
        events.append(
            ParsedVoiceEvent(
                utterance_id=int(utterance_id),
                seq=len(events),
                kind=KIND_END,
                is_deictic=False,
                role="session",
                canonical="END",
                raw_text=raw,
                source=source,
            )
        )
    return events
