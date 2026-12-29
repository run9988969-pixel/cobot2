"""지시어 모듈. 문장에서 "이거", "그것", "저거" 같은 말을 찾는다."""
import re

from voice_processing.robot_command import starts_with_command

_WORD = r"[이그저]\s?(?:거|것)|[이그저](?:걸|건|게)"
_AFTER = (r"(?:들|만|도|를|을|는|은|이|가|로|랑|하고|부터|까지|에|의|요|야|좀|말고|다|지)*"
          r"(?:\s*좀(?!\w))?")
_THIS = re.compile(rf"(?<!\w)({_WORD})(?:{_WORD})*{_AFTER}")  # 앞이 글자면 다른 말이다 (책이거든)


def this_spans(text):
    found = []
    for match in _THIS.finditer(text):
        rest = text[match.end():]
        # "이거옮겨줘" 처럼 명령이 붙은 것은 되고, "이거나", "저 거리" 는 안 된다.
        if not re.match(r"\w", rest) or starts_with_command(rest):
            found.append(match)
    return found


def find_this(text):
    """처음 나온 지시어. 없으면 빈 문자열"""
    found = this_spans(text)
    return re.sub(r"\s", "", found[0][1]) if found else ""


def remove_this(text):
    """지시어를 뺀 문장"""
    for match in reversed(this_spans(text)):
        text = text[:match.start()] + " " + text[match.end():]
    return text
