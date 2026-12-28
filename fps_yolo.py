"""YOLO-World만 매 화면마다 돌려 속도 재기 (보기만 하고 토픽은 보내지 않음)"""
import threading
import time
import cv2
import numpy as np
import rclpy
from ultralytics import YOLOWorld
from camera_node import CameraNode, spin
from config import BASE, TARGETS, WORLD_CONF
from recognizer import read_boxes
from view import put_text

WINDOW = "FPS test: YOLO-World only"
WARM_UP = 10            # 처음 몇 장은 느리므로 평균에서 빼기


def main():
    print("모델을 불러오는 중입니다...")
    model = YOLOWorld(str(BASE / "yolov8s-worldv2.pt"))
    model.set_classes(TARGETS)
    rclpy.init()
    node = CameraNode()
    threading.Thread(target=spin, args=(node,), daemon=True).start()
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    print("클릭하지 않아도 됩니다. 20초쯤 두었다가 q 또는 Esc: 끝내고 평균 보기")

    view = np.zeros((360, 640, 3), np.uint8)
    put_text(view, "waiting for camera...", 20, 60, (80, 80, 80))
    times, last_number = [], 0
    try:
        while True:
            number, data = node.latest()
            if data is not None and number != last_number:
                last_number, frame = number, data[0]
                start = time.perf_counter()
                boxes = read_boxes(model.predict(frame, conf=WORLD_CONF, agnostic_nms=True, verbose=False)[0])
                times.append(time.perf_counter() - start)       # 모델이 계산한 시간만 재기

                view = frame.copy()
                for name, score, box in boxes:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(view, (x1, y1), (x2, y2), (0, 200, 0), 2)
                    put_text(view, f"{name} {score * 100:.0f}%", x1, y1, (0, 200, 0))
                ms = np.mean(times[-30:]) * 1000
                put_text(view, f"YOLO-World only: {ms:.1f} ms = {1000 / ms:.0f} fps", 10, 40, (80, 80, 80))
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        rclpy.try_shutdown()
    times = times[WARM_UP:]
    if times:
        ms = np.mean(times) * 1000
        print(f"\nYOLO-World만: 평균 {ms:.1f} ms = {1000 / ms:.1f} fps ({len(times)}장)")
    else:
        print("잰 화면이 부족합니다. 카메라(realsense)가 켜져 있는지 확인하세요.")


if __name__ == "__main__":
    main()
