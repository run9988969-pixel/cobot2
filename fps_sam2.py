"""SAM 2만 써서 클릭한 물체를 따라가며 속도 재기 (보기만 하고 토픽은 보내지 않음)"""
import threading
import time
import cv2
import numpy as np
import rclpy
from ultralytics.models.sam import SAM2DynamicInteractivePredictor
from camera_node import CameraNode, spin
from config import BASE, SAM_SIZE
from view import put_text

WINDOW = "FPS test: SAM 2 only"
WARM_UP = 10            # 처음 몇 장은 느리므로 평균에서 빼기


def read_mask(result, shape):
    if result.masks is None or len(result.masks.data) == 0:
        return None
    mask = result.masks.data[0].cpu().numpy().astype(np.uint8)
    return cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def main():
    print("모델을 불러오는 중입니다...")
    sam = SAM2DynamicInteractivePredictor(
        overrides=dict(model=str(BASE / "sam2.1_b.pt"), task="segment", mode="predict", imgsz=SAM_SIZE,
                       conf=0.01, quantize=16, save=False, verbose=False), max_obj_num=1)
    rclpy.init()
    node = CameraNode()
    threading.Thread(target=spin, args=(node,), daemon=True).start()
    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks[:] = [(x, y)]

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print("물체를 클릭하고 20초쯤 두었다가 q 또는 Esc: 끝내고 평균 보기")

    view = np.zeros((360, 640, 3), np.uint8)
    put_text(view, "waiting for camera...", 20, 60, (80, 80, 80))
    times, last_number, picked = [], 0, False
    try:
        while True:
            number, data = node.latest()
            if data is not None and number != last_number:
                last_number, frame = number, data[0]
                view, mask = frame.copy(), None
                if clicks:                      # 클릭한 점만 알려 주고 새로 기억하기 (YOLO 상자 없음)
                    x, y = clicks.pop()
                    sam.memory_bank, sam.obj_idx_set = [], set()
                    mask = read_mask(sam(source=frame, points=[[x, y]], labels=[1], obj_ids=[0],
                                         update_memory=True)[0], frame.shape)
                    picked, times = mask is not None, []
                elif picked:                    # 기억한 물체 따라가기: 이 시간만 재기
                    start = time.perf_counter()
                    mask = read_mask(sam(source=frame)[0], frame.shape)
                    times.append(time.perf_counter() - start)
                if mask is not None:
                    view[mask] = (view[mask] * 0.6 + np.array((0, 200, 0)) * 0.4).astype(np.uint8)
                text = "click an object"
                if times:
                    ms = np.mean(times[-30:]) * 1000
                    text = f"SAM 2 only: {ms:.1f} ms = {1000 / ms:.0f} fps"
                put_text(view, text, 10, 40, (80, 80, 80))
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
        print(f"\nSAM 2만: 평균 {ms:.1f} ms = {1000 / ms:.1f} fps ({len(times)}장)")
    else:
        print("잰 화면이 부족합니다. 물체를 클릭한 뒤 조금 더 기다려 주세요.")


if __name__ == "__main__":
    main()
