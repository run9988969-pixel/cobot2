"""점과 스티커를 어디서 봐야 하는지 알려 주는 그림과 검사 결과 그림. 순수 Python. 사람이 보는 방향으로 그린다."""

from __future__ import annotations

import cv2
import numpy as np

from .korean_text import put

MARGIN, TOP = 160, 110
BLUE, GREEN, ORANGE, RED, GREY = (200, 60, 0), (50, 150, 30), (0, 130, 255), (0, 0, 225), (90, 90, 90)
WHITE = (255, 255, 255)
NEAR_MM, FAR_MM = 40, 75        # 색 기준: 잘 맞음, 보통


def _write(img, items):
    for x, y, text, size, color in items:
        put(img, x, y, text, size, color, edge=WHITE)
    return img


def table_sheet(box):
    """위에서 본 테이블. (그림, (x, y) → 화소). 스캔 사진은 이음새와 그림자 때문에 점을 찾기 어려워 따로 그린다."""
    x0, x1, y0, y1 = box
    w, h = int(round(x1 - x0)), int(round(y1 - y0))
    img = np.full((h + MARGIN + TOP, w + 2 * MARGIN, 3), 255, np.uint8)
    img[TOP:TOP + h, MARGIN:MARGIN + w] = (205, 226, 240)
    cv2.rectangle(img, (MARGIN, TOP), (MARGIN + w, TOP + h), (120, 150, 170), 3)

    def at(p):
        return int(round(p[0] - x0)) + MARGIN, int(round(y1 - p[1])) + TOP
    cv2.rectangle(img, at((x0, 112)), at((108, -112)), (165, 165, 165), -1)            # 로봇 받침
    cv2.circle(img, at((25, 0)), 62, (235, 235, 235), -1, cv2.LINE_AA)
    cv2.circle(img, at((25, 0)), 62, (120, 120, 120), 3, cv2.LINE_AA)
    H, W = img.shape[:2]
    return _write(img, [(MARGIN + 385, H - MARGIN + 8, "▲  내가 서 있는 쪽  ▲", 32, BLUE), (40, TOP + 300, "로봇", 32, BLUE), (W - MARGIN + 50, TOP + 300, "벽", 32, BLUE)]), at


def wall_sheet(stickers):
    """앞에서 본 벽: 왼쪽 = 건너편, 오른쪽 = 내 쪽"""
    img = np.full((650 + MARGIN + TOP, 970 + 2 * MARGIN, 3), 255, np.uint8)
    img[TOP:TOP + 650, MARGIN:MARGIN + 970] = (225, 222, 215)
    ys, zs = [s["pos"][1] for s in stickers] or [0], [s["pos"][2] for s in stickers] or [300]
    middle, top = (max(ys) + min(ys)) / 2, max(max(zs) + 115, 640)
    k = 650 / top

    def at(p):
        return int(round(MARGIN + 485 - (p[1] - middle) * k * 1.25)), int(round(TOP + (top - p[2]) * k))
    a, b = max(MARGIN, at((0, max(ys) + 130, 0))[0]), min(MARGIN + 970, at((0, min(ys) - 150, 0))[0])
    cv2.rectangle(img, (a, TOP), (b, TOP + 650), WHITE, -1)
    cv2.rectangle(img, (a, TOP), (b, TOP + 650), (150, 150, 150), 3)
    for s in stickers:
        x, y = at(s["pos"])
        img[y - 26:y + 26, x - 26:x + 26] = cv2.resize(np.clip(s["patch"].astype(np.float32) * 1.5, 0, 255).astype(np.uint8), (52, 52))
    H, W = img.shape[:2]
    return _write(img, [(MARGIN + 385, H - MARGIN + 8, "▼  테이블  ▼", 32, BLUE), (12, TOP + 300, "건너편", 32, BLUE), (W - MARGIN + 30, TOP + 300, "내 쪽", 32, BLUE)]), at


def _dots(img, at, places):
    for p in places:
        cv2.circle(img, at(p), 9, (70, 70, 70), -1, cv2.LINE_AA)


def draw_note(title, lines):
    """글만 있는 그림"""
    img = np.full((520, 1100, 3), 255, np.uint8)
    return _write(img, [(MARGIN, 40, title, 40, RED)] + [(MARGIN, 130 + 48 * i, t, 27, (60, 60, 60)) for i, t in enumerate(lines)])


def draw_guide(dots, box, words, now, taking):
    """정확도 검사에서 점을 보는 순서. now: 지금 볼 점, taking: 기록하는 중"""
    img, at = table_sheet(box)
    _dots(img, at, [d["pos"] for d in dots])
    text = [(MARGIN, 14, words, 36, ORANGE if taking else (0, 0, 0)),
            (MARGIN, 60, "1번을 보며 기다리기 → 첫 삑에 2번으로   삑 2번 = 다음 줄 첫 점   삑 3번 = 끝", 24, GREY)]
    for i, d in enumerate(dots):
        x, y = at(d["pos"])
        if i and d["row"] == dots[i - 1]["row"]:
            a = at(dots[i - 1]["pos"])
            cv2.arrowedLine(img, (a[0] + 30, a[1]), (x - 30, y), (255, 0, 200), 3, tipLength=0.12)
        cv2.circle(img, (x, y), 34 if i == now else 24, (ORANGE if taking else RED) if i == now else (0, 160, 0), 9 if i == now else 4, cv2.LINE_AA)
        text.append((x - (18 if i > 8 else 9), y - 66, str(i + 1), 32, (0, 0, 220)))
    return _write(img, text)


def draw_result(res, box):
    """점 = 본 곳, 색 점 = 계산한 시선이 닿은 곳"""
    img, at = table_sheet(box)
    H, W = img.shape[:2]
    holes, before, after, text = res["holes"], res["raw"], res["corrected"], []
    _dots(img, at, [(h["x"], h["y"]) for h in holes])
    for h in holes:
        if not np.isfinite(h["corrected_point"]).all():
            continue
        c = at((h["x"], h["y"]))
        q = tuple(int(v) for v in np.clip(at(np.clip(h["corrected_point"], -5000, 5000)), (12, TOP + 12), (W - 12, H - MARGIN - 12)))
        color = GREEN if h["corrected_mm"] < NEAR_MM else ORANGE if h["corrected_mm"] < FAR_MM else RED
        cv2.line(img, c, q, color, 6, cv2.LINE_AA)
        cv2.circle(img, q, 15, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, q, 12, color, -1, cv2.LINE_AA)
        if color != GREEN:
            text.append((q[0] + 18, q[1] - 16, f"{h['corrected_mm'] / 10:.0f}cm", 24, color))
    near, usual = (sum(a <= h["corrected_mm"] < b for h in holes) for a, b in ((0, NEAR_MM), (NEAR_MM, FAR_MM)))
    text += [(MARGIN, 0, f"테이블 시선 오차: 보통 {after['mm_median'] / 10:.1f}cm   (보정 전 {before['mm_median'] / 10:.0f}cm)", 40, (30, 30, 30)),
             (MARGIN, 60, f"● 잘 맞음 {near}개", 27, GREEN), (MARGIN + 230, 60, f"● 보통 {usual}개", 27, ORANGE),
             (MARGIN + 420, 60, f"● 많이 벗어남 {len(holes) - near - usual}개", 27, RED),
             (MARGIN, H - 48, f"색 점 = 계산된 시선      맞힌 비율 {after['right_hole']:.0%}      각도 오차 {after['deg_median']:.1f}°", 24, GREY)]
    if res["order_shift"]:
        text.append((MARGIN + 30, TOP + 6, "순서가 한 칸 밀려서 당겨 계산함", 36, RED))
    return _write(img, text)


def draw_look_here(todo, done, dots, stickers, box, *, busy, face, problem):
    """지금 볼 한 곳. todo: 볼 곳의 번호 (점 다음이 스티커), done: 끝낸 번호들"""
    wall, color = todo >= len(dots), ORANGE if busy else RED
    if wall:
        img, at = wall_sheet(stickers)
        places = {len(dots) + i: s["pos"] for i, s in enumerate(stickers)}
    else:
        img, at = table_sheet(box)
        places = {i: d["pos"] for i, d in enumerate(dots)}
        y = max(62, at(places[todo])[1])
        band = img[y - 62:y + 62, MARGIN + 175:-MARGIN - 6]             # 볼 점이 있는 줄
        band[:] = (band * 0.45 + np.array((150, 235, 255)) * 0.55).astype(np.uint8)
        _dots(img, at, places.values())
    for k in done:
        if k in places and k != todo:
            x, y = at(places[k])
            cv2.circle(img, (x, y), 22, (60, 160, 40), -1, cv2.LINE_AA)
            cv2.polylines(img, [np.array([(x - 10, y), (x - 3, y + 8), (x + 11, y - 8)], np.int32)], False, WHITE, 5, cv2.LINE_AA)
    c = at(places[todo])
    cv2.circle(img, c, 26, color, 9, cv2.LINE_AA)
    arrow = np.array([(0, -36), (-26, -66), (-10, -66), (-10, -96), (10, -96), (10, -66), (26, -66)], np.int32) + c
    cv2.fillPoly(img, [arrow], color, cv2.LINE_AA)
    cv2.polylines(img, [arrow], True, WHITE, 2, cv2.LINE_AA)
    words = stickers[todo - len(dots)]["words"] if wall else dots[todo]["words"]
    what = "실제 벽의 이 스티커를" if wall else "실제 테이블의 이 점을"
    note = ("얼굴이 안 보입니다. 웹캠 앞에 서 주세요.", RED) if not face else (problem, RED) if problem else \
        (f"화면 말고 {what} 보면서  스페이스 키 (또는 마우스 클릭)", (50, 50, 50))
    H = img.shape[0]
    return _write(img, [(MARGIN, 0, "기록 중! 계속 보세요" if busy else words, 42, color), (MARGIN, 60, note[0], 27, note[1]),
                        (MARGIN, H - 58, f"{len(done)} / {len(dots) + len(stickers)} 완료", 32, (60, 130, 30)),
                        (MARGIN + 260, H - 50, "소리가 나면 다음      B = 이전 것 다시      Esc = 그만하기", 24, GREY)])
