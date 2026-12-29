"""로봇 명령 모듈. 문장에서 "옮겨줘", "옮겨", "옮겨주세요" 같은 명령을 찾아 번호로 바꾼다."""
import re

from voice_processing.settings import COMMANDS

_ASK = (r"(?:줘(?:요|라|봐|봐요)?|주(?:세요|십시오|시오|라|시겠어요|실래요)|줄래(?:요)?"
        r"|줄\s*수\s*있(?:어|나|니|을까|나요)(?:요)?)")
_AFTER_SPOKEN = rf"(?:\s*{_ASK}|라|요|봐|봐요)?"            # 옮겨, 옮겨줘, 옮겨라
_AFTER_STEM = r"(?:세요|십시오|시오|시죠|자|라|너라|렴)"     # 옮기세요, 가져오너라
_END = r"(?!\w)(?!\s*(?:말고|말아|마(?!\w)))"               # "옮겨 말고" 는 명령이 아니다
_NOT = re.compile(r"(?:^|[^\w])(?:안|못)\s*$")              # "안 옮겨" 도 명령이 아니다


def _any(words):
    """띄어쓰기가 달라도 찾는다. 가져와 = 가져 와"""
    return "(?:" + "|".join(r"\s*".join(word.replace(" ", "")) for word in words) + ")"


def _pattern(command):
    choices = [_any(command["spoken"]) + _AFTER_SPOKEN, _any(command["stem"]) + _AFTER_STEM]
    if command.get("with_ask"):
        choices.append(_any(command["with_ask"]) + rf"\s*{_ASK}")
    return re.compile(f"(?:{'|'.join(choices)}){_END}")


_PATTERNS = {name: _pattern(command) for name, command in COMMANDS.items()}


def command_spans(text):
    """[(시작, 끝, 명령 이름), ...]"""
    found = [(match.start(), match.end(), name) for name, pattern in _PATTERNS.items()
             for match in pattern.finditer(text) if not _NOT.search(text[:match.start()])]
    return sorted(found)


def find_commands(text):
    """말한 순서대로 [(명령 이름, 번호), ...]"""
    return [(name, COMMANDS[name]["number"]) for _, _, name in command_spans(text)]


def starts_with_command(text):
    return any(start == 0 for start, _, _ in command_spans(text))


def is_only_commands(text):
    """명령 말고 다른 말이 없는 문장인지"""
    for start, end, _ in reversed(command_spans(text)):
        text = text[:start] + " " + text[end:]
    return not re.search(r"[^\W_]", text)
