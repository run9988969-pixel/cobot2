"""실행용: 클릭한 물체의 최종 잡는 점(노랑)을 골라 토픽으로 보내기

실행: python3 live_object.py  (설정은 config.py)
"""
import json
import threading
import time
import cv2
import numpy as np
import rclpy
from camera_node import CameraNode, spin
from grasp_select import GraspSelector
from measurer import Measurer
from recognizer import Finder
from view import draw, draw_final, put_text, save, why_not

WINDOW = "robot camera + depth"


def make_info(finder, mask, measurer, depth, stamp, k):
    """물체 정보와 기존 방식의 점(빨강) 만들기. 빨강은 후보로만 쓰고 보내지 않음"""
    info = dict(name=finder.name, confidence=round(finder.score, 3), stamp=stamp,
                visible=mask is not None)
    if mask is not None:
        ys, xs = np.nonzero(mask)
        info["box"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        info.update(measurer.measure(depth, mask, k) or {})
    return info


def make_message(info, final):
    """토픽으로 보낼 내용 만들기: 최종 점(노랑)만 보내고, 없으면 위치를 빼고 이유를 보냄"""
    message = {key: info[key] for key in ("name", "confidence", "stamp", "visible", "box") if key in info}
    best = final["best"] if final else None
    if best is None:
        message.update(grasp_ok=False, reason=why_not(final) if final else "not visible")
        return message
    message.update(grasp_ok=True, camera_mm=[round(float(v), 1) for v in best["camera"]],
                   distance_mm=round(float(np.linalg.norm(best["camera"])), 1),
                   height_mm=round(best["height"], 1), width_mm=round(best["width"], 1),
                   angle_deg=round(best["angle"]), side_mm=round(best["block"], 1),
                   score=round(best["score"]))
    message["from"] = best["name"]
    return message


def main():
    print("모델을 불러오는 중입니다...")
    finder, measurer, selector = Finder(), Measurer(), GraspSelector()
    rclpy.init()
    node = CameraNode()
    threading.Thread(target=spin, args=(node,), daemon=True).start()

    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks[:] = [(x, y)]

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print("왼쪽 클릭: 물체 고르기 / r: 고르기 취소 / s: 저장 / q 또는 Esc: 끝내기")
    print("노랑: 최종 점 (토픽으로 나감) / 빨강: 기존 방식 (비교용, 보내지 않음)")

    view = np.zeros((360, 640, 3), np.uint8)
    put_text(view, "waiting for camera...", 20, 60, (80, 80, 80))
    shown, last_number, fps, info = None, 0, 0.0, None
    try:
        while True:
            number, data = node.latest()
            clicked = bool(clicks) and shown is not None
            if node.k is not None and (clicked or (data is not None and number != last_number)):
                start = time.time()
                if clicked:
                    x, y = clicks.pop()
                    data = shown                    # 클릭할 때 보고 있던 화면을 사용
                else:
                    last_number, shown = number, data
                frame, depth, stamp = data
                view, mask = frame.copy(), None
                if clicked and 0 <= y < frame.shape[0] and 0 <= x < frame.shape[1]:
                    mask = finder.select(frame, x, y)
                    selector.reset()
                elif finder.name is not None:
                    mask = finder.track(frame)

                if finder.name is None:
                    info = None
                    if clicked:
                        print(f"({x}, {y}): 물체를 찾지 못했습니다.")
                else:
                    red = make_info(finder, mask, measurer, depth, stamp, node.k)
                    final = None
                    if mask is not None:
                        final = selector(frame, depth, mask, node.k, measurer.plane, red)
                    info = make_message(red, final)
                    node.publish(info)
                    if mask is None:
                        put_text(view, f"{finder.name}: not visible", 10, 40, (0, 0, 200))
                    else:
                        draw(view, mask, finder, red, node.k)
                        draw_final(view, final)
                    if clicked:
                        print(f"고른 물체: {json.dumps(info, ensure_ascii=False)}")
                    else:
                        fps = 0.9 * fps + 0.1 / max(time.time() - start, 1e-3)
                        put_text(view, f"{fps:.0f} fps", 10, view.shape[0] - 10, (80, 80, 80))

            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(5) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                finder.clear()
                info = None
                print("고른 것을 취소했습니다.")
            if key == ord("s"):
                save(view, info)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
