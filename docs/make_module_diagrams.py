"""클릭해서 집기 프로그램의 구조도와 흐름도 그리기 (module_architecture, module_flow)"""
import cairo
import gi
gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg

INK, SUB, LINE = "#1d2b3a", "#3d4b59", "#44525f"
KIND = {"node": ("#e4effb", "#2a6fb8"), "calc": ("#e3f6ec", "#16915c"), "view": ("#f1eafb", "#7a4fc0"),
        "run": ("#fff4d6", "#c98a17"), "set": ("#eceff2", "#5d6b78"), "dev": ("#ffffff", "#7d8b99"),
        "stop": ("#fde7e7", "#d13438")}
o = []


def text(x, y, t, size=19, bold=False, anchor="middle", color=INK):
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" '
             f'text-anchor="{anchor}" fill="{color}">{t}</text>')


def box(x, y, w, h, kind, title, *lines):
    fill, edge = KIND[kind]
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{edge}" stroke-width="3"/>')
    top = y + h / 2 - len(lines) * 13 + 8
    text(x + w / 2, top, title, 23, True)
    for i, line in enumerate(lines):
        text(x + w / 2, top + 29 + i * 26, line, 18, color=SUB)


def frame(x, y, w, h, title, color="#6b7a88", fill="none", left=22):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="{fill}" stroke="{color}" '
             f'stroke-width="2.5" stroke-dasharray="10 7"/>')
    text(x + left, y + 34, title, 21, True, "start", color)


def arrow(d, both=False):
    o.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="3" stroke-linejoin="round" marker-end="url(#a)"'
             + (' marker-start="url(#a)"' if both else "") + "/>")


def diamond(x, y, *lines):
    o.append(f'<path d="M{x} {y} L{x + 170} {y + 52} L{x} {y + 104} L{x - 170} {y + 52}Z" fill="#fff" '
             f'stroke="{LINE}" stroke-width="2.5"/>')
    for i, line in enumerate(lines):
        text(x, y + 59 + (i - (len(lines) - 1) / 2) * 24, line, 18)


def finish(name, title, w, h):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
           f'font-family="Noto Sans CJK KR, NanumGothic, sans-serif"><defs><marker id="a" viewBox="0 0 10 10" '
           f'refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
           f'<path d="M0 0L10 5L0 10z" fill="{LINE}"/></marker></defs><rect width="{w}" height="{h}" fill="#fff"/>'
           f'<text x="60" y="56" font-size="32" font-weight="700" fill="{INK}">{title}</text>{"".join(o)}</svg>')
    with open(name + ".svg", "w", encoding="utf-8") as f:
        f.write(svg)
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    area = Rsvg.Rectangle()
    area.x = area.y = 0
    area.width, area.height = w, h
    Rsvg.Handle.new_from_file(name + ".svg").render_document(cairo.Context(surface), area)
    surface.write_to_png(name + ".png")
    o.clear()


# ===== 1. 시스템 구조도 =====
box(100, 90, 270, 80, "dev", "모니터, 마우스", "화면 보기, 클릭")
box(790, 90, 300, 80, "dev", "RealSense 카메라", "컬러 + 깊이")
box(1370, 90, 310, 80, "dev", "M0609 + RG2", "로봇 팔 + 그리퍼")
frame(60, 220, 1070, 690, "프로그램 1: 고르고 계산하기", left=195)
frame(1330, 220, 390, 690, "프로그램 2: 집기")
box(100, 285, 270, 110, "view", "view.py", "그리기, 저장")
box(445, 285, 270, 110, "run", "live_object.py", "전체 순서 연결")
box(790, 285, 300, 110, "node", "camera_node.py", "토픽 받기, 보내기")
frame(100, 500, 990, 380, "연산용 (ROS 없이도 시험 가능)", "#16915c", "#f6fcf9")
box(130, 565, 270, 110, "calc", "recognizer.py", "이름과 모양 찾기", "YOLO + SAM 2")
box(460, 565, 270, 110, "calc", "measurer.py", "작업대, 높이, 폭", "기존 방식의 점(빨강)")
box(790, 565, 270, 110, "calc", "grasp_select.py", "탈락, 채점", "최종 점(노랑)")
box(560, 760, 240, 85, "calc", "grasp_2d_pca.py", "PCA 후보")
box(830, 760, 230, 85, "calc", "grconvnet.py", "Cornell 모델")
box(1370, 285, 310, 160, "run", "pick_lift.py", "로봇 좌표로 변환", "안전 검사", "이동과 집기")
box(1370, 565, 310, 110, "node", "onrobot.py", "그리퍼 통신", "(수업 robot_control 패키지)")
arrow("M940 170 V279")
arrow("M235 285 V176")
arrow("M370 130 H580 V279")
text(475, 118, "클릭", 17)
arrow("M445 340 H376")
arrow("M784 340 H721", True)
text(752, 322, "사진", 17); text(752, 372, "결과", 17)
arrow("M580 401 V494", True)
text(596, 440, "사진을 넘기고", 17, anchor="start"); text(596, 464, "최종 점을 돌려받음", 17, anchor="start")
arrow("M400 620 H454"); text(427, 606, "모양", 17)
arrow("M730 620 H784"); text(757, 606, "높이", 17)
arrow("M700 760 V728 H870 V681"); arrow("M960 760 V681")
arrow("M1090 340 H1364")
text(1230, 322, "/selected_object", 18, True); text(1230, 370, "최종 점 또는 이유", 17)
arrow("M1525 279 V176", True); arrow("M1525 445 V559", True)
box(60, 945, 1660, 80, "set", "config.py", "토픽 이름, 높이·폭 기준, 배점, 로봇 속도와 작업대 높이: 두 프로그램이 같은 값을 사용")
for x, kind, label in ((60, "node", "노드·통신용"), (240, "calc", "연산용"), (375, "view", "화면용"), (510, "run", "실행용"),
                       (645, "set", "설정용"), (780, "dev", "장치")):
    fill, edge = KIND[kind]
    o.append(f'<rect x="{x}" y="1055" width="24" height="24" rx="5" fill="{fill}" stroke="{edge}" stroke-width="3"/>')
    text(x + 34, 1074, label, 18, anchor="start")
finish("module_architecture", "클릭해서 집기: 시스템 구조도", 1780, 1105)

# ===== 2. 동작 흐름도 =====
frame(50, 85, 890, 1150, "프로그램 1: live_object.py (매 화면 반복)")
frame(990, 85, 740, 1150, "프로그램 2: pick_lift.py (실행할 때 한 번)")
A, B = 480, 1270
box(A - 170, 140, 340, 80, "node", "사진 받기", "컬러 + 깊이 (camera_node)")
diamond(A, 255, "새로 클릭했나?")
box(90, 395, 340, 100, "calc", "이름과 모양 찾기", "YOLO + SAM 2 (recognizer)")
box(530, 395, 340, 100, "calc", "고른 물체 따라가기", "SAM 2 (recognizer)")
box(A - 170, 540, 340, 80, "calc", "높이, 폭 재기", "작업대 기준 (measurer)")
box(A - 170, 655, 340, 100, "calc", "후보 → 탈락 → 채점", "세 방식의 후보 (grasp_select)")
diamond(A, 790, "통과한 후보가", "있나?")
box(90, 935, 340, 100, "node", "최종 점(노랑) 보내기", "위치, 높이, 폭, 각도")
box(530, 935, 340, 100, "stop", "이유만 보내기", "위치는 보내지 않음")
box(A - 170, 1090, 340, 80, "view", "화면에 그리기", "(view)")
arrow(f"M{A} 220 V249"); arrow(f"M{A - 170} 307 H260 V389"); arrow(f"M{A + 170} 307 H700 V389")
text(285, 296, "예", 18, True); text(675, 296, "아니요", 18, True)
arrow(f"M260 495 V518 H{A - 60} V534"); arrow(f"M700 495 V518 H{A + 60} V534")
arrow(f"M{A} 620 V649"); arrow(f"M{A} 755 V784")
arrow(f"M{A - 170} 842 H260 V929"); arrow(f"M{A + 170} 842 H700 V929")
text(285, 831, "예", 18, True); text(675, 831, "아니요", 18, True)
arrow(f"M260 1035 V1062 H{A - 60} V1084"); arrow(f"M700 1035 V1062 H{A + 60} V1084")
arrow(f"M{A + 170} 1130 H905 V180 H{A + 176}")
text(A, 1212, "고른 물체가 없으면 사진만 보여 주고 다음 사진을 기다림", 17, color=SUB)

box(B - 170, 140, 340, 80, "node", "최종 점 8번 받기", "/selected_object")
diamond(B, 255, "노란 점이 있고", "흔들리지 않나?")
box(B - 170, 395, 340, 80, "run", "로봇 좌표로 변환", "카메라 기준 → 로봇 기준")
diamond(B, 510, "높이, 폭, 장애물,", "범위가 안전한가?")
box(B - 170, 650, 340, 80, "run", "물체 위로 이동", "그리퍼를 열고 각도 맞추기")
box(B - 170, 765, 340, 100, "run", "천천히 내려가기", "작업대에서 8 mm 위까지만", "힘이 15 N 넘게 변하면 멈춤")
diamond(B, 900, "닫은 뒤", "잡혔나?")
box(B - 170, 1040, 340, 100, "run", "들어 올리기", "그다음 제자리에 내려놓기")
for y, lines in ((267, ("멈춤", "로봇은 움직이지 않음")), (522, ("멈춤", "로봇은 움직이지 않음")),
                 (912, ("그리퍼 열고", "위로 올라와 멈춤"))):
    box(1495, y, 215, 80, "stop", *lines)
    arrow(f"M{B + 170} {y + 40} H1489")
    text(1465, y + 28, "아니요", 16, True)
for a, b in ((220, 255), (359, 395), (475, 510), (614, 650), (730, 765), (865, 900), (1004, 1040)):
    arrow(f"M{B} {a} V{b - 6}")
for y in (382, 637, 1027):
    text(B + 16, y, "예", 18, True, "start")
finish("module_flow", "클릭해서 집기: 동작 흐름도", 1780, 1265)
