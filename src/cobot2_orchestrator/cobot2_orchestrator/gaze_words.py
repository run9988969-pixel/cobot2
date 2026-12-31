"""시선 대화에서 쓰는 말: "로키", "맞아", "아니 왼쪽", "3번". ROS와 마이크를 모르는 순수 Python이다.

물건에 시키는 명령은 `voice_parser`가 찾은 것에서 고른다. 여기에 명령 목록을 따로 두지 않는다.
"""

from __future__ import annotations

import re

from .voice_parser import KIND_COMMAND, KIND_CONTROL, KIND_OBJECT, parse_utterance

_ROKEY = r"(?:로|록|노)\s?키"
_HELLO = re.compile(rf"(?:헬로|핼로|할로|hello)[\s,]*(?:{_ROKEY}|rokey|rocky)", re.IGNORECASE)
_LOOK = re.compile(rf"^\W*(?:{_ROKEY}|rokey|rocky)(?:야)?(?!\w)[\s,.!?]*", re.IGNORECASE)
# Whisper가 "로키" 한마디를 이렇게 받아쓰기도 한다. 다른 말이 섞이지 않았을 때만 부른 것으로 본다
_LOOK_ALONE = re.compile(r"^\W*(?:아\W+)?(?:로킹|로킴|로킨|록킹|로기|로켓(?:이야)?)\W*$")
_NO = re.compile(r"(?<!\w)(?:아니(?:야|요|에요|예요|오|라)?(?!\w)|안\s?맞|틀[려렸]|다른\s?(?:거|것|걸))|맞지\s?않")
_YES = re.compile(r"(?<!\w)맞(?:아(?:요)?|습니다|어(?:요)?|다|네(?:요)?)(?!\w)")
_SHORT_YES = re.compile(r"^\W*(?:네|예|응|그래)\W*$")
_CANCEL = re.compile(r"(?<!\w)(?:취소(?:해(?:\s?줘)?)?|그만(?:해)?)(?!\w)")
_HOME = re.compile(r"^\W*(?:로봇(?:아|은|을)?\W+)?(?:이제\s+)?(?:다시\s+)?(?:(?:대기\s?자세|대기\s?위치|제자리|원위치)(?:로|에)?"
                   r"\W*(?:(?:돌아\s?가|돌아\s?와|이동\s?해|복귀\s?해?|가)(?:\s?(?:줘|주세요|라|있어))?(?:요)?)?"
                   r"|돌아\s?가(?:\s?(?:줘|주세요))?)\W*$")
_MAP = re.compile(r"환경|(?<!\w)맵|지도")
_EYES = re.compile(r"초[점첨]|촛점|시선|(?<!\w)눈")
_SKIP = re.compile(r"(?<!\w)안\s?(?:해|할|하)|괜찮|됐어|필요\s?없")
_SURE = re.compile(r"^\W*(?:네|예|응|그래|정말(?:로)?|진짜(?:로)?)(?!\w)")
_PICK = re.compile(r"(?<!\w)(?:집(?:기|을게|을래|는\s?(?:거|것|걸)|자)|들어\s?(?:줘|올려))")
_PRESS = re.compile(r"(?<!\w)누(?:르기|를게|를래|르는\s?(?:거|것|걸)|르자)")
_ORIGIN = re.compile(r"제\s?자리|(?:원래|아까|있던|집었던|처음)\s?(?:있던\s?)?(?:자리|곳|데|대로)|원위치")
_FIXED = re.compile(r"(?:정해진|정한|기본|지정된?)\s?(?:자리|곳|위치|데)")
_HERE = re.compile(r"(?<!\w)(?:여기|저기|거기|요기|이쪽|저쪽|그쪽|(?:이|저|그)\s?(?:곳|자리))(?:다가|다|에다가|에다|에|로|으로)?(?!\w)")
_ELSEWHERE = re.compile(r"다른\s?(?:곳|데|자리|쪽)")
_PUT = re.compile(r"내려|내리|놓|놔|둬|두자|옮겨|옮기")
_STOP = re.compile(r"(?<!\w)(?:멈춰(?:\s?줘)?|멈추세요|정지|스톱|스탑|stop)(?!\w)", re.IGNORECASE)
_WAYS = {"left": r"왼\s?쪽|왼편|좌측", "right": r"오른\s?쪽|오른편|우측",
         "up": r"위\s?쪽|위(?:로|에)?|윗쪽|상단", "down": r"아래\s?쪽|아래(?:로|에)?|밑(?:으로|에|쪽)?|하단"}
_WAY = {name: re.compile(rf"(?<!\w)(?:{words})(?:으로|에|이요|이야|요)?(?!\w)") for name, words in _WAYS.items()}
_DIGITS = {"일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9}
_NUMBER = re.compile(rf"(?<!\w)([1-9]|[{''.join(_DIGITS)}])\s?번(?:이요|이야|요|째)?(?!\w)")
_ONLY_NUMBER = re.compile(r"^\W*([1-9])\W*$")
_NEVER = re.compile(r"(?<!\w)(?:안|못)(?=\s|[옮눌누가건놓놔둬집치])|지\s?(?:마|말)")
_BARE_ASK = re.compile(r"줘|주|줄")

# 이 컴퓨터 안에서 바로 알아들을 말. Vosk 모델은 "로키"를 몰라서 "로 키"로 적는다.
QUICK = (["로 키", "헬로 로 키", "맞아", "맞습니다", "그래 맞아", "네", "응", "아니", "아니야", "취소", "멈춰", "정지", "스톱",
          "왼쪽", "오른쪽", "위", "위쪽", "아래", "아래쪽"] + [f"{n} 번" for n in _DIGITS])
QUICK += ["대기 자세", "대기 자세로", "대기 자세로 돌아가"]
QUICK += [f"아니 {word}" for word in ("왼쪽", "오른쪽", "위쪽", "아래쪽")] + [f"아니 {n} 번" for n in _DIGITS]

_SAME = {"yes": "맞마", "look": "로록노롤키기", "cancel": "취소치"}


def sure(quick, free):
    """바로 들은 짧은 말을 믿어도 되는지.

    짧은 말만 아는 쪽(quick)은 다른 말도 억지로 아는 말로 바꿔 듣는다. 그래서 정해 둔 말 하나와 똑같고,
    모든 말을 아는 쪽(free)도 짧게 들었을 때만 믿는다. 로봇이 움직이는 말은 비슷한 글자까지 들렸어야 한다.
    """
    if quick not in QUICK:
        return False
    letters = re.sub(r"\W", "", free)
    if len(letters) > len(quick.replace(" ", "")) + 2:
        return False
    if is_home(quick):                                          # 로봇이 바로 움직이므로 더 엄하게
        return len(set(letters) & set("대기자세")) >= 2
    kind = "look" if split_look(quick)[0] else find_answer(quick)[0]
    return kind not in _SAME or any(letter in _SAME[kind] for letter in letters)


def is_hello(text):
    return bool(_HELLO.search(text))


def split_look(text):
    """(로키라고 불렀는지, 나머지 말). "로키, 이거 옮겨줘" → (True, "이거 옮겨줘")"""
    if is_hello(text):
        return False, text
    if _LOOK_ALONE.match(text):
        return True, ""
    match = _LOOK.match(text)
    return (True, text[match.end():].strip()) if match else (False, text)


def is_home(text):
    """대기 자세로 돌아가라는 말인지. 다른 말이 섞이면 아니다 ("대기 자세가 뭐야")"""
    return bool(_HOME.search(text))


def is_stop(text):
    return bool(_STOP.search(text))


def sure_stop(quick, free):
    """바로 들은 말이 정말 멈추라는 말인지. "only": 그 말만 들림 (이어서 들리는지 더 볼 것), "both": 모든 말을 아는 쪽도 비슷하게 들음"""
    if not is_stop(quick):
        return ""
    if re.search(r"멈|춰|넘|정지|스톱|스탑|스토", free):
        return "both"
    return "only" if not _STOP.sub(" ", quick).strip() else ""


def _events(text):
    return parse_utterance(text, utterance_id=0, emit_end=False)


def points(text):
    """ "이거", "저거" 같은 말이 있는지"""
    return any(e.kind == KIND_OBJECT and e.is_deictic for e in _events(text))


def commands(text):
    """물건에 시키는 명령들 (PLACE_AT, HANDOVER, PRESS, PICK_HOLD). 내려놓기는 들고 있을 때만 쓰는 말이라 put_answer가 맡는다.

    `voice_parser`는 "멈춰줘", "다시 말해줘", "이거 안 옮겨줘"의 "줘"를 건네 달라는 말로, "두 번째"의 "두"를 놓으라는 말로 본다.
    로봇이 움직이는 말이므로 "줘"만 있는 말은 "이거"와 함께 말했을 때만 받고, 하지 말라는 말은 받지 않는다.
    """
    if _NEVER.search(text) or is_stop(text):
        return []
    this, found = points(text), []
    for e in _events(text):
        if e.kind != KIND_COMMAND or e.canonical in ("RETURN_LOOKOUT", "PLACE_HELD") or e.raw_text == "두":
            continue
        if this or not _BARE_ASK.match(e.raw_text):
            found.append(e.canonical)
    return found


def really(text):
    """보내기 전에 한 번 더 물을 명령인지: press(눌러줘), pick(집어줘), 아니면 빈 문자열"""
    if commands(text):
        for e in _events(text):
            if e.canonical == "PRESS":
                return "press"
            if e.canonical == "PICK_HOLD":
                return "pick"
    return ""


def what_answer(text):
    """ "집을까요, 누를까요?"의 답을 시킬 말로 바꾸기: "집기요" → "이거 집어줘". 이미 명령이거나 모르면 빈 문자열"""
    if commands(text) or _NEVER.search(text) or _NO.search(text):
        return ""
    pick, press = _PICK.search(text), _PRESS.search(text)
    return "" if bool(pick) == bool(press) else "이거 집어줘" if pick else "이거 눌러줘"


PUT = {"here": "본 곳에 내려놔", "fixed": "정해진 자리에 내려놔", "origin": "원래 자리에 내려놔"}        # 로봇 작업에 넘기는 말


def put_answer(text):
    """들고 있는 물건을 어떻게 할지의 답. here: 말하면서 본 곳, other: 다른 곳(보라고 한다), fixed: 정해진 자리, origin: 집었던 자리, cancel, 모르면 빈 문자열"""
    if _NEVER.search(text) or is_stop(text):
        return ""
    if _CANCEL.search(text):
        return "cancel"
    found = [name for name, words in (("origin", _ORIGIN), ("fixed", _FIXED), ("other", _ELSEWHERE), ("here", _HERE)) if words.search(text)]
    if len(found) > 1:                                           # "여기 말고 다른 곳에"
        return "other" if found == ["other", "here"] else ""
    return found[0] if found else "other" if _PUT.search(text) else ""


def really_answer(text, kind, short_yes=False):
    """ "정말로 눌러줍니까?"의 답: yes, no. 모르거나 다른 명령이면 빈 문자열. short_yes: "응", "네" 한마디도 믿을지"""
    if kind in ("fixed", "origin") and put_answer(text) not in ("", "cancel"):         # "응, 원래 자리에 내려놔"는 답이고, 다른 곳을 말하면 바꾼 것이다
        return "yes" if put_answer(text) in (kind, "other" if not _ELSEWHERE.search(text) else kind) and not _NO.search(text) and (_SURE.match(text) or _YES.search(text)) else ""
    if commands(text):                                           # "응, 눌러줘"는 답이고, "아니 옮겨줘"는 새 명령이다
        return "yes" if really(text) == kind and not _NO.search(text) and (_SURE.match(text) or _YES.search(text)) else ""
    if _NO.search(text) or _CANCEL.search(text) or _NEVER.search(text) or _SKIP.search(text) or is_stop(text):
        return "no"
    return "yes" if _YES.search(text) or short_yes and _SHORT_YES.match(text) else ""


def point_answer(text, short_yes=False):
    """ "여기에 내려놓을까요?"의 답. ("yes", None), ("way", "left"), ("no", None), ("cancel", None), 모르거나 다른 곳을 말하면 (None, None)"""
    if _NEVER.search(text) or is_stop(text):
        return "no", None
    if _CANCEL.search(text):
        return "cancel", None
    ways = [name for name, words in _WAY.items() if words.search(text)]
    if ways:                                                     # "조금 왼쪽으로 옮겨줘"
        return ("way", ways[0]) if len(ways) == 1 and not _YES.search(text) else (None, None)
    where, no = put_answer(text), bool(_NO.search(text))
    if where in ("origin", "fixed") or _ELSEWHERE.search(text) or no and where:
        return None, None
    if no:
        return "no", None
    put = where == "other" or where == "here" and _SURE.match(text)          # "내려놔", "응, 여기에 내려놔"
    return ("yes", None) if put or _YES.search(text) or short_yes and _SHORT_YES.match(text) else (None, None)


def split_end(text):
    """(듣기를 끝내라는 말 "스톱" 앞의 문장, 그 말이 있었는지)"""
    for e in _events(text):
        if e.kind == KIND_CONTROL:
            return text[:text.index(e.raw_text)].strip(" ,."), True
    return text, False


def to_team(text):
    """시선 대화와 상관없이 로봇 작업으로 넘길 말인지. "복귀"는 물건 없이 하는 명령이다."""
    if commands(text):
        return True
    return not (_NEVER.search(text) or is_stop(text)) and any(e.canonical == "RETURN_LOOKOUT" for e in _events(text))


def find_answer(text, short_yes=False):
    """물음에 한 답. ("yes", None), ("yes", 2)는 "2번 맞아". ("number", 3), ("way", "left"), ("cancel", None), ("no", None), 모르면 (None, None)

    서로 다른 답이 섞여 있으면 정하지 않고 다시 묻게 한다. short_yes: "네", "응"도 맞다는 말로 볼지
    """
    if _CANCEL.search(text):
        return "cancel", None
    placing = bool(commands(text))                               # "3번으로 옮겨줘"의 번호는 놓을 곳이다
    numbers = [] if placing else [int(n) if n.isdigit() else _DIGITS[n] for n in _NUMBER.findall(text)]
    only = _ONLY_NUMBER.match(text)
    choices = [("number", n) for n in dict.fromkeys(numbers + ([int(only[1])] if only else []))]
    choices += [("way", name) for name, words in _WAY.items() if words.search(text) and not placing]
    no = bool(_NO.search(text))
    yes = bool(_YES.search(_NO.sub(" ", text))) or short_yes and bool(_SHORT_YES.match(text))
    if len(choices) > 1 or yes and (no or choices and choices[0][0] == "way"):
        return None, None
    if yes and choices:                                          # "2번 맞아"
        return "yes", choices[0][1]
    if choices:
        return choices[0]
    return ("yes", None) if yes else ("no", None) if no else (None, None)


def setup_answer(text):
    """ "환경 설정 또는 초점 설정을 진행하시겠습니까?"의 답: map, eyes, no. 모르거나 섞여 있으면 빈 문자열"""
    found = [name for name, good in (("map", _MAP.search(text)), ("eyes", _EYES.search(text)),
                                     ("no", _NO.search(text) or _CANCEL.search(text) or _SKIP.search(text))) if good]
    return found[0] if len(found) == 1 else ""


def team_command(text):
    """시선으로 고른 물건에 시킬 말. 명령이 없으면 빈 문자열

    확인한 물건에 하는 말이므로 이름을 말했어도 "이거"를 붙여 시선으로 고른 것을 쓰게 한다.
    """
    if not commands(text):
        return ""
    this = points(text)
    text = _YES.sub(" ", split_look(text)[1])
    text = " ".join(text.split()).strip(" ,.")
    return text if this else f"이거 {text}"
