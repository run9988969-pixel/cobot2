"""지금 상태에서 할 수 있는 말. 화면 안내일 뿐이고, 알아듣는 일은 `cobot2_orchestrator`의 시선 대화가 한다. 순수 Python이다.

여기 적은 말이 정말 통하는지는 tests/test_gaze_app.py가 시선 대화에 넣어 확인한다.
"""

from __future__ import annotations

WORDS = ("옮겨줘", "정해진 자리에 놓기"), ("가져다줘", "사람에게 건네주기"), ("집어줘", "집어서 건네주기 (다시 물음)"), ("눌러줘", "누르기 (다시 물음)")
REALLY = dict(press=("정말로 눌러줍니까?", "누르기"), pick=("정말로 집어서 건네줍니까?", "집어서 건네주기"))
NO_STOP = "물건을 집는 중에는 말로 못 멈춥니다. '로봇 정지'나 비상정지를 누르세요"
NOT_E_STOP = "비상정지를 대신하지 않습니다. 급하면 비상정지를 누르세요"
DEAF = {"": "음성이 꺼져 있습니다", "off": "마이크를 쓰지 않고 있습니다", "starting": "음성을 준비하는 중입니다", "mic_error": "마이크를 열지 못했습니다"}


def guide(stage, voice="waiting", robot=True, count=0, chosen=False, busy=False, question=""):
    """(제목, [(말, 하는 일)], 덧붙이는 말)

    stage: GazeStatus.stage, 시선 노드가 꺼져 있으면 "off". voice: VoiceStatus.state. robot: 로봇 움직임을 쓰는지.
    count: 찾은 물건 수. chosen: 방금 고르고 아직 명령을 말하지 않았는지. busy: 앱이 다른 일을 하는 중인지
    question: 보내기 전에 한 번 더 묻는 중인 명령 (VoiceStatus.question)
    """
    if voice in DEAF:
        return DEAF[voice], [], "화면의 버튼과 키보드는 그대로 쓸 수 있습니다"
    home = [("대기 자세로", "로봇 돌려보내기")] if robot else []
    if question in REALLY:
        title, what = REALLY[question]
        return title, [("응", what), ("아니요", "하지 않기")], "'응'이라고 하면 로봇이 움직입니다. " + NO_STOP
    if stage == "off":
        return ("다른 일을 하는 중입니다", [], "끝나면 말로 할 수 있습니다") if busy else \
            ("시선 화면이 꺼져 있습니다", [("헬로 로키", "시작하기 (먼저 설정할지 물어봄)")], "비상정지를 먼저 손에 드세요")
    if stage == "setup":
        skip = "대기 자세로 가서 시작하기" if robot else "바로 시작하기"
        return "먼저 설정할 것이 있나요?", [("환경 설정", "맵 다시 만들기"), ("초점 설정", "눈 보정 다시 하기"), ("아니요", skip)], \
            "'아니요'라고 하면 로봇이 움직입니다. 비상정지를 손에 드세요" if robot else ""
    if stage == "idle" and chosen:
        return "골랐습니다. 무엇을 할까요?", [*WORDS, ("로키", "다른 물건 보기")], NO_STOP
    if stage == "idle":
        look = "보는 물건 확인하기" + (" (로봇이 움직임)" if robot else "")
        return "물건을 보면서 말하세요", [("로키", look), *((f"로키, 이거 {w}", f"확인한 뒤 {what}") for w, what in WORDS), *home], NO_STOP
    if stage == "moving":
        return "로봇이 움직이는 중입니다", [("멈춰", "로봇 멈추기")], NOT_E_STOP
    if stage == "masking":
        return "물건을 찾는 중입니다", [("취소", "그만두기"), *home], ""
    if stage == "ask" and not count:
        return "물건을 찾지 못했습니다", [("로키", "다시 보기"), ("취소", "그만두기"), *home], ""
    if stage == "ask":
        other = [("2번", "그 번호로 바꾸기"), ("왼쪽 · 오른쪽 · 위쪽 · 아래쪽", "옆 물건으로 바꾸기")] if count > 1 else []
        return "이 물체가 맞나요?", [("맞아", "이 물건으로 정하기"), *other, ("로키", "다시 보기"), ("취소", "그만두기"), *home], ""
    if stage == "cut":
        return "물건이 화면 끝에서 잘렸습니다", [("맞아", "카메라를 옮겨 다시 찍기"), ("아니", "다시 찍지 않기"), ("취소", "그만두기")], ""
    if stage == "stopped":
        return "로봇이 멈췄습니다", [("대기 자세로", "로봇 돌려보내기")], "주변을 먼저 확인하세요"
    if stage == "keyboard":
        return "말로 답할 수 없습니다", [], "화면을 보고 키보드로 답하세요"
    return ("준비하는 중입니다" if stage == "start" else "지금은 말로 할 수 없습니다"), [], "화면의 안내를 따라 주세요"
