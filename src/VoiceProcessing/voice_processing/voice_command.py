"""명령어 모듈. 문장에서 "스타트", "스톱" 같은 조작용 말을 골라낸다."""
import re

from voice_processing.settings import START_WORDS, STOP_WORDS


def _pattern(words):
    return re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, words))})+(?!\w)", re.IGNORECASE)


_START, _STOP = _pattern(START_WORDS), _pattern(STOP_WORDS)


def split_command(text):
    """(조작용 말을 뺀 문장, 멈추라고 했는지)를 돌려준다. 멈추라는 말 뒤는 버린다."""
    stop = _STOP.search(text)
    if stop:
        text = text[:stop.start()]
    text = _START.sub(" ", text)
    # 조작용 말만 있었다면 문장 부호도 남기지 않는다.
    text = " ".join(text.split()).strip(" ,")
    return (text if re.search(r"\w", text) else ""), bool(stop)
