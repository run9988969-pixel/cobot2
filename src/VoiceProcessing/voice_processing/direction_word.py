"""이동 모듈. 문장에서 "오른쪽", "밑으로 두 번", "3번 선택" 같은 말을 찾는다."""
import re

from voice_processing.robot_command import command_spans
from voice_processing.settings import DIRECTIONS, HEARD_AS
from voice_processing.this_word import this_spans

SELECT = "선택"
LIVE_NOISE_LETTERS = 3      # 실시간 글자에서 방향 말고 이만큼까지는 잡음으로 본다
_COUNTS = {"한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10,
           "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9, "십": 10}
_COUNT = rf"(?<!\d)(?:[1-9]\d?|{'|'.join(_COUNTS)})\s?(?:번째|번|칸)"        # 두 번, 두번, 2번, 두 칸, 두 번째
_NAME = "|".join(sorted((word for words in DIRECTIONS.values() for word in words), key=len, reverse=True))
_POLITE = r"(?:\s?(?:줘|줘요|주세요|줄래|봐)|라|요)?"
_GO = (rf"(?:이동(?:해{_POLITE}|하자|하세요|시켜{_POLITE})?|움직여{_POLITE}|올라가{_POLITE}|내려가{_POLITE}"
       rf"|가(?:\s?(?:줘|주세요)|세요|자|라|봐|요)?)")
_MORE = (rf"(?:{_GO}|해{_POLITE}|가리켜{_POLITE}|선택(?:해{_POLITE})?|보여\s?(?:줘|주세요)|좀|더|다시|조금"
         rf"|(?:거|것|걸|꺼|객체|물체|물건|스티커)(?:으로|로|을|를)?)")
# 방향 말 뒤에 다른 말이 이어지면 지시가 아니다 ("왼쪽에 있는 해머", "위로가 필요해", "오른쪽 말고")
_DIRECTION = re.compile(
    rf"(?<!\w)(?:{_COUNT}\s*)?({_NAME})(?:\s?(?:쪽|편))?(?:\s?방향)?"
    rf"(?:(?:으로|로){_GO}|에\s?있는(?=\s?(?:거|것|걸|꺼|객체|물체|물건|스티커))|으로|로|에|의|이요|요|도|만)?"
    rf"(?:\s+{_MORE}|[\s,.]*{_COUNT}(?:만|씩|이요|요)?(?!\w))*(?=\s*(?:$|[^\w\s]|(?:{_NAME})))")
_DIRECTION_OF = {word: name for name, words in DIRECTIONS.items() for word in words}


# "3번 선택", "삼번 선택해줘", "3번 객체 선택", "3번으로 이동". 횟수("오른쪽 3번")와 달리 뒤에 꼭 선택이 붙는다.
_DIGITS = {"일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "륙": 6, "칠": 7, "팔": 8, "구": 9}
_ONE = "[" + "".join(_DIGITS) + "]"
_SELECT = re.compile(
    rf"(?<!\w)([1-9]\d?|{_ONE}?십\s?{_ONE}?|{_ONE})\s?[번본]"
    rf"(?:\s?(?:객체|물체|물건|거|것)?\s?(?:을|를|으로|로)?\s?선[택텍](?:해{_POLITE}|하자|하세요|하고|해서)?"
    rf"|(?:\s?(?:객체|물체|물건|거|것))?(?:으로|로)\s?{_GO})(?!\w)")
_HEARD_AS = {word: name for name, words in HEARD_AS.items() for word in words}
_MISHEARD = re.compile(rf"(?<!\w)(?:{'|'.join(_HEARD_AS)})(?!\w)")


def _number(word):
    """삼 -> 3, 십이 -> 12, 이십 -> 20"""
    word = word.replace(" ", "")
    if word.isdigit():
        return int(word)
    tens, ten, ones = word.rpartition("십")
    return (_DIGITS.get(tens, 1) * 10 if ten else 0) + _DIGITS.get(ones, 0)


def _hide(text, spans):
    for start, end in spans:
        text = text[:start] + "#" * (end - start) + text[end:]
    return text


def _matches(text):
    """[(시작, 끝, 방향이나 SELECT, 횟수나 번호), ...]. 말한 순서대로"""
    selected = list(_SELECT.finditer(text))
    found = [(*match.span(), SELECT, _number(match[1])) for match in selected]
    # 명령과 지시어는 방향 뒤에 이어져도 된다 ("오른쪽 거 가져와"). 글자 수가 같은 기호로 가려 둔다.
    text = _hide(text, [match.span() for match in selected])
    text = _hide(text, [span[:2] for span in command_spans(text)] + [match.span() for match in this_spans(text)])
    for match in _DIRECTION.finditer(text):
        counts = re.findall(_COUNT, match[0])
        word = re.sub(r"\s?(?:번째|번|칸)$", "", counts[-1]) if counts else "한"
        found.append((*match.span(), _DIRECTION_OF[match[1]], int(word) if word.isdigit() else _COUNTS[word]))
    return sorted(found)


def _correct(text):
    """자주 잘못 듣는 말 고치기. 삐트로 -> 밑으로"""
    return _MISHEARD.sub(lambda match: _HEARD_AS[match[0]], text)


def find_moves(text):
    """말한 순서대로 [(방향, 횟수) 또는 (SELECT, 객체 번호), ...]. 이어진 같은 방향은 하나로 묶는다."""
    found = []
    for _, _, name, number in _matches(_correct(text)):
        if found and name != SELECT and found[-1][0] == name:
            number += found.pop()[1]
        found.append((name, number))
    return found


def move_text(name, number):
    if name == SELECT:
        return f"{number}번 선택"
    return name if number == 1 else f"{name} {number}번"


def find_live_moves(text):
    """실시간 글자(Vosk)에서 찾은 이동. 다른 말이 섞이면 빈 목록

    Vosk 는 "오른쪽 으로" 처럼 띄어 쓰고 앞에 잡음을 짧은 글자로 붙이기도 한다.
    """
    text = re.sub(r"\s+(쪽|편|으로|로|에)(?!\w)", r"\1", text)
    if len(re.sub(r"\W", "", remove_moves(text))) > LIVE_NOISE_LETTERS:
        return []
    return find_moves(text)


def remove_moves(text):
    """방향과 번호 선택을 뺀 문장"""
    text = _correct(text)
    for start, end, _, _ in reversed(_matches(text)):
        text = text[:start] + " " + text[end:]
    return text
