"""실시간 시선 화면의 안내 글. 그림은 앱(`scene_view`)이 그린다. 순수 Python이다."""

from __future__ import annotations

RED, BLUE, GREEN, BROWN, ORANGE = (60, 40, 200), (150, 90, 30), (70, 120, 30), (20, 100, 170), (0, 90, 200)


def advice(face, h, target, objs, problem, old_webcam, calibrated, seen):
    """지금 알아야 할 것 한 줄과 색(BGR). 색은 GazeView.level로 바뀐다."""
    if not face:
        return "얼굴이 안 보입니다. 웹캠 앞에 서서 얼굴을 웹캠 쪽으로 두세요", RED
    if old_webcam:
        return "예전 웹캠 위치를 쓰고 있습니다. 웹캠을 옮겼다면 웹캠 위치를 다시 보정하세요", RED
    if not calibrated:
        return "이 사람의 시선 보정이 없어 위치가 많이 어긋납니다", BROWN
    if target:
        return f"{target['id']}번 물체를 보고 있습니다", GREEN
    if h is None:
        return "테이블과 벽이 아닌 곳을 보고 있습니다", BLUE
    if h[0] != "table":
        return "벽을 보고 있습니다" if h[0] == "wall" else "벽 왼쪽 박스를 보고 있습니다", BLUE
    if problem:
        return f"테이블을 보고 있습니다. 물체 위치를 받지 못하고 있습니다 ({problem})", BROWN
    if seen < 0.05:
        return "로봇 카메라가 테이블을 보고 있지 않아 물체가 표시되지 않습니다", BROWN
    return "테이블을 보고 있습니다. " + ("물체를 1초쯤 바라보면 골라집니다" if objs else "찾은 물체가 없습니다"), BLUE
