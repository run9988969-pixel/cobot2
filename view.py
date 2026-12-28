"""화면용: 결과를 그리고 사진과 표로 저장하기"""
import csv
from datetime import datetime
import cv2
import numpy as np
from config import BASE

COLOR = (0, 200, 0)
FINAL_COLOR = (0, 230, 255)        # 최종 점 (노랑)


def put_text(view, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    x, y = max(0, min(x, view.shape[1] - tw - 6)), max(y, th + 10)
    cv2.rectangle(view, (x, y - th - 10), (x + tw + 6, y), color, -1)
    cv2.putText(view, text, (x + 3, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def draw(view, mask, finder, info, k):
    ys, xs = np.nonzero(mask)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    view[mask] = (view[mask] * 0.6 + np.array(COLOR) * 0.4).astype(np.uint8)
    cv2.rectangle(view, (x1, y1), (x2, y2), COLOR, 2)
    text = "?" if finder.name == "?" else f"{finder.name} {finder.score * 100:.0f}%"
    put_text(view, text, x1, y1, COLOR)
    if "camera_mm" not in info:
        put_text(view, "no depth", x1, y2 + 30, (0, 0, 200))
        return
    put_text(view, f"{info['distance_mm']:.0f}mm away  H{info['height_mm']:.0f} "
                   f"W{info['width_mm']:.0f}", x1, y2 + 30, COLOR)
    x, y, z = info["camera_mm"]                 # 잡을 곳과 손가락이 오는 방향 그리기
    u, v = int(x * k[0] / z + k[2]), int(y * k[1] / z + k[3])
    half = info["width_mm"] / 2 * k[0] / z
    angle = np.radians(info["angle_deg"])
    du, dv = int(half * np.cos(angle)), int(half * np.sin(angle))
    cv2.line(view, (u - du, v - dv), (u + du, v + dv), (0, 0, 255), 3)
    cv2.circle(view, (u, v), 6, (0, 0, 255), -1)


def why_not(final):
    """잡을 곳이 없는 이유 (예: too low 17, blocked 5)"""
    return ", ".join(f"{name} {count}" for name, count in final["reasons"].most_common()) or "no candidate"


def draw_final(view, final):
    """선택 기준으로 고른 최종 점(노랑)과 점수 보여주기. 이 점이 토픽으로 나감"""
    best = final["best"]
    if best is None:
        put_text(view, f"FINAL: no grasp ({why_not(final)})", 10, 30, (0, 0, 200))
        return
    parts = best["parts"]
    put_text(view, f"FINAL {best['score']:.0f}  H{best['height']:.0f} W{best['width']:.0f} {best['angle']:.0f}deg  "
                   f"from {best['name']}  (ok {final['passed']}/{final['total']})", 10, 30, (0, 120, 160))
    put_text(view, f"center {parts['center']:.0f}  side {parts['side']:.0f}  "
                   f"AI {parts['ai']:.0f}  edge {parts['edge']:.0f}", 10, 64, (0, 120, 160))
    a, b = (tuple(int(round(n)) for n in end) for end in best["ends"])
    spot = tuple(int(round(n)) for n in best["point"])
    cv2.line(view, a, b, (0, 0, 0), 7)
    cv2.line(view, a, b, FINAL_COLOR, 4)
    cv2.circle(view, spot, 9, (0, 0, 0), -1)
    cv2.circle(view, spot, 7, FINAL_COLOR, -1)


def save(view, info):
    """화면은 사진으로, 측정값은 objects.csv에 한 줄씩 저장"""
    folder = BASE / "results"
    folder.mkdir(exist_ok=True)
    numbers = [int(p.stem.split("_")[-1]) for p in folder.glob("result_object_*.jpg")
               if p.stem.split("_")[-1].isdigit()]
    path = folder / f"result_object_{max(numbers, default=0) + 1:03d}.jpg"
    cv2.imwrite(str(path), view)
    print(f"사진 저장: {path}")
    if not info or "camera_mm" not in info:
        print("측정값이 없어 표에는 적지 않았습니다.")
        return
    table = folder / "objects.csv"
    is_new = not table.exists()
    with open(table, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["시각", "사진", "이름", "확신", "거리mm", "높이mm", "폭mm", "각도",
                             "카메라X", "카메라Y", "카메라Z"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), path.name, info["name"],
                         info["confidence"], info["distance_mm"], info["height_mm"],
                         info["width_mm"], info["angle_deg"], *info["camera_mm"]])
    print(f"표에 추가: {table}")
