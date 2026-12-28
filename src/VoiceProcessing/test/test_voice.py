import numpy as np
import pytest

from voice_processing.keyword_extraction import parse_answer
from voice_processing.live_text import clean, heard_start
from voice_processing.pipeline import Recorder
from voice_processing.robot_command import find_commands, is_only_commands
from voice_processing.settings import FRAME, FRAME_SECONDS, SAMPLE_RATE
from voice_processing.this_word import find_this, remove_this
from voice_processing.voice_command import split_command

FRAME_DATA = np.zeros(FRAME, dtype=np.int16)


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
    assert 3.2 < len(recorder.take()) / SAMPLE_RATE < 4.0


def test_short_noise_is_dropped():
    recorder = Recorder()
    assert not run(recorder, True, 0.4)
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
