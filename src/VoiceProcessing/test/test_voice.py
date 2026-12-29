import numpy as np
import pytest

from voice_processing.direction_word import SELECT, find_live_moves, find_moves, remove_moves
from voice_processing.keyword_extraction import parse_answer
from voice_processing.live_text import clean, heard_start
from voice_processing.pipeline import Pipeline, Recorder
from voice_processing.robot_command import find_commands, is_only_commands
from voice_processing.settings import FRAME, FRAME_SECONDS, SAMPLE_RATE
from voice_processing.this_word import find_this, remove_this
from voice_processing.voice_command import split_command

FRAME_DATA = np.zeros(FRAME, dtype=np.int16)


def find_directions(text, find=find_moves):
    """방향만 횟수만큼 펼쳐서"""
    return [name for name, count in find(text) if name != SELECT for _ in range(count)]


def find_live_directions(text):
    return find_directions(text, find_live_moves)


def run(recorder, speaking, seconds):
    return any(recorder.add(FRAME_DATA, speaking) for _ in range(round(seconds / FRAME_SECONDS)))


def test_order_is_kept():
    assert parse_answer("hammer screwdriver / pos2 pos1") == (
        ["hammer", "screwdriver"], ["pos2", "pos1"])


def test_brackets_and_unknown_words_are_removed():
    assert parse_answer("출력: [Hammer, drill / pos1]") == (["hammer"], ["pos1"])


def test_wrong_format_is_an_error():
    with pytest.raises(ValueError):
        parse_answer("모르겠습니다")


def test_sentence_ends_after_silence():
    recorder = Recorder()
    assert not run(recorder, False, 20.0)  # 오래 조용해도 쌓이지 않는다
    assert not run(recorder, True, 2.0)
    assert not run(recorder, False, 0.8)
    assert run(recorder, False, 0.5)
    assert 2.0 < len(recorder.take()) / SAMPLE_RATE < 2.9   # 앞 0.5초와 뒤 0.25초만 남긴다


def test_short_noise_is_dropped():
    recorder = Recorder()
    assert not run(recorder, True, 0.32)
    assert not run(recorder, False, 3.0)
    assert not recorder.has_sentence()


@pytest.mark.parametrize("text, expected", [
    ("스톱", ("", True)),
    ("스탑!", ("", True)),
    ("Stop.", ("", True)),
    ("해머를 pos1에 둬. 스톱", ("해머를 pos1에 둬.", True)),
    ("스타트, 렌치 가져와", ("렌치 가져와", False)),
    ("스톱워치를 가져와", ("스톱워치를 가져와", False)),
    ("해머 가져와", ("해머 가져와", False)),
])
def test_command_words(text, expected):
    assert split_command(text) == expected


@pytest.mark.parametrize("number, texts", [
    (1, ["옮겨", "옮겨줘", "옮겨 줘.", "옮겨주세요!", "옮겨줘요", "옮겨라", "옮겨줄래?", "옮기세요",
         "옮겨줄 수 있어?", "옮겨 주십시오", "옮겨봐"]),
    (2, ["눌러", "눌러줘", "눌러 주세요", "누르세요", "눌러라", "눌러줘봐", "눌러줄래요"]),
    (3, ["가져와", "가져와줘", "가져 와 줘", "가져와주세요", "가져오세요", "가져다줘", "갖다 주세요",
         "가지고 와", "가져와요"]),
])
def test_similar_words_are_the_same_command(number, texts):
    for text in texts:
        assert [found for _, found in find_commands(text)] == [number], text
        assert is_only_commands(text), text


def test_commands_inside_sentences():
    def found(text):
        return [number for _, number in find_commands(text)]
    assert found("해머를 pos1으로 옮겨줘") == [1]
    assert not is_only_commands("해머를 pos1으로 옮겨줘")
    assert found("가져와줘, 눌러") == [3, 2]


@pytest.mark.parametrize("text", [
    "옮겨주지 마", "옮기지 마세요", "안 옮겨", "안 눌러줘", "옮겨 말고", "눌러도 돼?", "옮겨졌어",
    "가져와서 봤어", "눌러붙었다", "가져다 놨어", "안녕하세요", "내가 수정한거 있는데 그거 기세올려?"])
def test_other_words_are_not_commands(text):
    assert find_commands(text) == []


@pytest.mark.parametrize("text, word, only", [
    ("이거", "이거", True), ("이것.", "이것", True), ("그거!", "그거", True), ("그것", "그것", True),
    ("저거?", "저거", True), ("저것", "저것", True), ("이거 옮겨줘", "이거", True),
    ("이거옮겨줘", "이거", True), ("이거를 옮겨줘", "이거", True), ("저것도 눌러줘", "저것", True),
    ("그거 좀 가져와줘", "그거", True), ("그걸 가져와", "그걸", True), ("이 거 옮겨 줘", "이거", True), ("이 것들 옮겨줘", "이것", True),
    ("이거, 저거 옮겨줘", "이거", True), ("이거 pos1으로 옮겨줘", "이거", False),
    ("스패너 말고 저거", "저거", False), ("이게 뭐야", "이게", False),
    ("이거이거 옮겨줘", "이거", True)])
def test_this_words(text, word, only):
    assert find_this(text) == word
    assert is_only_commands(remove_this(text)) is only


@pytest.mark.parametrize("text", [
    "옮겨줘", "해머를 옮겨줘", "책이거든", "밤이거나 낮", "이거나 먹어", "저 거리로 가", "그 게임 해",
    "저 건물", "아이거", "그것참", "저게임", "시청해 주셔서 감사합니다.", ""])
def test_other_words_are_not_this(text):
    assert find_this(text) == ""


def test_start_word_in_live_text():
    assert heard_start("스타트") and heard_start("자 스 타트") and heard_start("start")
    assert not heard_start("스타트업 회사") and not heard_start("") and not heard_start("시작")
    assert clean("제 [4] 의 [10]") == "제 의"


def test_detector_still_hears_after_long_room_noise():
    """소음을 1분 들은 뒤에도 VAD 가 둔해지지 않게 되돌리는지"""
    from voice_processing.speech_detector import SpeechDetector
    detector, resets = SpeechDetector(), []
    detector.vad.predict = lambda frame, frame_size: 0.9 if np.std(frame) > 3000 else 0.6
    detector.vad.reset_states = lambda: resets.append(1)
    rng = np.random.default_rng(0)

    def hear(size, seconds):
        return [detector.is_speech(rng.normal(0, size, FRAME).astype(np.int16))
                for _ in range(round(seconds / FRAME_SECONDS))]
    assert not any(hear(1500, 60))      # 주변 사람 소리는 확률이 높아도 작으면 뺀다
    assert len(resets) >= 55
    assert all(hear(6000, 12)[1:])      # 가까이에서 오래 말해도 끊기지 않는다
    assert not hear(1500, 1)[-1]


@pytest.mark.parametrize("name, texts", [
    ("위", ["위", "위.", "위로", "위쪽", "위쪽으로", "윗쪽으로", "상단", "상단으로", "위로 이동", "위로 이동해줘",
          "위로 가", "위로 올라가", "위에 거", "한 칸 위로"]),
    ("아래", ["아래", "아래로", "아래쪽으로!", "아랫쪽", "밑으로", "밑", "하단으로", "하단", "아래로 내려가 줘", "아래로 움직여줘"]),
    ("오른쪽", ["오른쪽", "오른쪽으로", "오른 쪽으로", "오른편", "우측으로", "오른쪽으로 이동해 주세요", "오른쪽으로가",
            "오른쪽에 있는 거", "오른쪽 객체로", "오른쪽 방향으로 좀 더"]),
    ("왼쪽", ["왼쪽", "왼쪽으로", "왼편으로", "좌측", "좌측으로 이동", "왼쪽이요", "왼쪽으로 한 번 더"]),
])
def test_direction_words(name, texts):
    for text in texts:
        assert find_directions(text) == [name], text


def test_directions_in_order_and_with_commands():
    assert find_directions("오른쪽 위로") == ["오른쪽", "위"]
    assert find_directions("오른쪽, 오른쪽, 아래") == ["오른쪽", "오른쪽", "아래"]
    assert find_directions("왼쪽으로 두 번") == ["왼쪽"] * 2
    assert find_directions("오른쪽 말고 왼쪽") == ["왼쪽"]
    assert find_directions("오른쪽 거 가져와줘") == ["오른쪽"]
    assert find_directions("오른쪽 이거 옮겨줘") == ["오른쪽"]
    assert [n for _, n in find_commands("오른쪽 거 가져와줘")] == [3]
    for text in ("오른쪽으로 이동해줘", "위, 아래", "오른쪽 거 가져와줘", "이거 위로 옮겨줘"):
        assert is_only_commands(remove_this(remove_moves(text))), text
    assert not is_only_commands(remove_moves("오른쪽, 해머를 pos1에 둬"))


@pytest.mark.parametrize("text", [
    "왼쪽에 있는 해머를 옮겨줘", "위험해", "위치가 어디야", "너를 위해", "위로가 필요해", "위로해줘", "위가 아파",
    "오른쪽으로 가지 마", "해머를 상자 위에 둬", "가위", "왼손으로 해", "아래 사진 보여줘", "오른쪽에 앉은 사람",
    "주위", "바위", "밑줄", "옮겨줘", "이거", ""])
def test_other_words_are_not_directions(text):
    assert find_directions(text) == []


@pytest.mark.parametrize("text, expected", [
    ("오른쪽", ["오른쪽"]), ("오른 쪽 으로", ["오른쪽"]), ("여야 에 오른", ["오른쪽"]), ("왼쪽 으로", ["왼쪽"]),
    ("위 로", ["위"]), ("밑 에", ["아래"]), ("청년실업 상황아래서", []), ("그러나 양이 네모 는 아래", []),
    ("남은", []), ("", [])])
def test_directions_in_live_text(text, expected):
    assert find_live_directions(text) == expected


@pytest.fixture
def heard(monkeypatch, tmp_path):
    """Whisper 대신 정해 둔 문장을 돌려주는 처리 과정. (방향, 명령)을 모은다."""
    monkeypatch.setenv("VOICE_LOG_DIR", str(tmp_path))

    def run(whisper, live):
        moved, sent = [], []
        nothing = lambda *_: None
        pipeline = Pipeline(nothing, nothing, nothing, nothing, nothing, sent.append, nothing, lambda name, count: moved.extend([name] * count),
                            lambda number: moved.append(number), nothing)
        pipeline.sender = type("Sender", (), {"send_command": lambda *_: 0, "send_this": lambda *_: 0})()
        tools = {"stt": type("STT", (), {"speech2text": lambda *_: whisper})(),
                 "keyword": type("LLM", (), {"extract_keyword": lambda *_: ([], [])})()}
        pipeline._work(tools, 1, "mic", None, 1, live)
        return moved, sent
    return run


def test_live_text_helps_only_when_whisper_misses(heard):
    assert heard("시청해 주셔서 감사합니다.", "오른쪽") == (["오른쪽"], [])
    assert heard("오른쪽", "오른쪽 으로") == (["오른쪽"], [])          # 한 번만 옮긴다
    assert heard("왼쪽으로", "오른쪽") == (["왼쪽"], [])
    assert heard("가져와줘", "오른쪽") == ([], ["가져와줘"])
    assert heard("스톱", "위로") == ([], [])
    assert heard("고맙습니다", "고맙 습니다") == ([], [])
    assert heard("3번 선택", "") == ([3], [])
    assert heard("삐트로", "여유롭") == (["아래"], [])


def test_direction_works_before_listening_starts(heard):
    moved, nothing = [], lambda *_: None
    pipeline = Pipeline(nothing, nothing, nothing, nothing, nothing, nothing, nothing, lambda *move: moved.append(move), nothing, nothing)
    pipeline._heard_live("오른 쪽 두 번")
    pipeline._move_by_live_text("대기 중")
    pipeline._move_by_live_text("대기 중")
    assert moved == [("오른쪽", 2)]


def test_one_syllable_word_is_a_sentence():
    recorder = Recorder()
    assert not run(recorder, True, 0.4)     # "위": 0.1초와 말이 끝난 뒤의 여유 0.3초
    assert run(recorder, False, 1.3)


@pytest.mark.parametrize("name", ["위로", "아래로", "왼쪽", "오른쪽으로"])
@pytest.mark.parametrize("words, count", [
    ("한 번", 1), ("두번", 2), ("두 번", 2), ("2번", 2), ("2 번", 2), ("세번", 3), ("세 번", 3), ("3번", 3),
    ("네 칸", 4), ("다섯 번", 5), ("여섯번", 6), ("열 번", 10), ("12번", 12), ("두 번째", 2), ("삼 번", 3)])
def test_moves_as_many_times_as_spoken(name, words, count):
    way = find_directions(name)
    for text in (f"{name} {words}", f"{name} {words}.", f"{name}, {words}", f"{name} {words} 이동해줘", f"{words} {name}",
                 f"{name} {words}만"):
        assert find_directions(text) == way * count, text
        assert find_live_directions(text) == way * count, text
        assert find_commands(text) == [], text              # "2번" 은 로봇 명령 번호가 아니다
        assert is_only_commands(remove_moves(text)), text


def test_counts_belong_to_their_direction():
    assert find_moves("오른쪽 두 번 위로 세 번") == [("오른쪽", 2), ("위", 3)]
    assert find_moves("위로 왼쪽 2번") == [("위", 1), ("왼쪽", 2)]
    assert find_moves("오른쪽 두 번, 아래") == [("오른쪽", 2), ("아래", 1)]
    assert find_moves("오른쪽 두 번 눌러줘") == [("오른쪽", 2)]
    assert [n for _, n in find_commands("오른쪽 3번 눌러줘")] == [2]
    for text in ("2번", "두 번", "세 번 말했어", "오른쪽 0번", "오른쪽 두 번 말고"):
        assert find_directions(text) == [], text


@pytest.mark.parametrize("number, texts", [
    (1, ["일번 선택", "1번 선택", "1번선택", "일 번 선택해줘", "1번을 선택해 주세요.", "일본 선택"]),
    (2, ["이번 선택", "2번 선택"]),
    (3, ["삼번 선택", "3번 선택!", "삼 번 선택", "3번 객체 선택", "3번으로 이동", "3번 객체로 이동해줘", "3번 선텍"]),
    (10, ["십번 선택", "10번 선택"]), (12, ["십이번 선택", "12번 선택", "십 이번 선택"]), (20, ["이십번 선택"]),
    (21, ["이십일 번 선택"])])
def test_select_by_number(number, texts):
    for text in texts:
        assert find_moves(text) == [(SELECT, number)], text
        assert find_live_moves(text) == [(SELECT, number)], text
        assert find_commands(text) == [] and find_this(text) == "", text
        assert is_only_commands(remove_moves(text)), text


def test_number_count_and_command_do_not_mix():
    assert find_moves("오른쪽 3번") == [("오른쪽", 3)]
    assert find_moves("오른쪽으로 3번 이동") == [("오른쪽", 3)]
    assert find_moves("3번 선택, 오른쪽 두 번") == [(SELECT, 3), ("오른쪽", 2)]
    assert find_moves("3번 선택하고 눌러줘") == find_moves("3번 선택해서 가져와") == [(SELECT, 3)]
    assert find_moves("3번 선택 눌러줘") == [(SELECT, 3)] and [n for _, n in find_commands("3번 선택 눌러줘")] == [2]
    for text in ("3번", "3번 이동", "선택", "3층 선택", "0번 선택", "이번 선택지는 뭐야", "물체 선택해서", "103번 선택"):
        assert find_moves(text) == [], text


def test_words_often_misheard():
    assert find_moves("삐트로") == [("아래", 1)] and find_moves("미트로 두 번") == [("아래", 2)]
    assert find_moves("비트로만") == [] and find_moves("미트볼") == []


def test_opencv_qt_setting_does_not_block_the_window(monkeypatch):
    """pip 의 OpenCV 가 바꾼 Qt 위치만 지우고, 사용자가 정한 위치는 그대로 둔다."""
    from voice_processing import main
    monkeypatch.setenv("QT_QPA_PLATFORM_PLUGIN_PATH", "/home/a/site-packages/cv2/qt/plugins")
    monkeypatch.setenv("QT_QPA_FONTDIR", "/home/a/fonts")
    main.use_own_qt()
    assert "QT_QPA_PLATFORM_PLUGIN_PATH" not in main.os.environ
    assert main.os.environ["QT_QPA_FONTDIR"] == "/home/a/fonts"
