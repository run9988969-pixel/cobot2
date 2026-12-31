"""로봇 카메라 렌즈를 바라보는 시험 녹화 (녹화만 하고, 채점은 score_lens.py)

실행:  python3 record_lens.py --user P01
키:    Space = 다음 동작 녹화 / R = 방금 동작 다시 / Q = 끝내기
결과:  recordings/<시각>_<이름>/  color/*.jpg, depth/*.png, frames.csv, meta.json
로봇은 움직이지 않습니다.
"""
import argparse
import csv
import json
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from PIL import Image as Picture, ImageDraw, ImageFont
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

BASE = Path(__file__).resolve().parent
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SOUND = "/usr/share/sounds/freedesktop/stereo/"
READY, RECORD = 3.0, 5.0        # 준비 시간, 녹화 시간 (초)
SAVE_FPS = 10                   # 1초에 저장할 사진 수

# (이름, 안내, 렌즈를 보는 동작인지)
STEPS = [
    ("front", "고개 정면, 눈은 렌즈", True),
    ("head_left", "고개를 왼쪽으로 조금, 눈은 렌즈", True),
    ("head_right", "고개를 오른쪽으로 조금, 눈은 렌즈", True),
    ("head_down", "고개를 아래로 조금, 눈은 렌즈", True),
    ("away_left", "고개 정면, 눈만 렌즈의 왼쪽 먼 곳", False),
    ("away_right", "고개 정면, 눈만 렌즈의 오른쪽 먼 곳", False),
]


class Camera(Node):
    def __init__(self):
        super().__init__("record_lens")
        self.bridge, self.lock = CvBridge(), threading.Lock()
        self.data = self.k = None
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self.on_info, qos_profile_sensor_data)
        topics = ("/camera/color/image_raw", "/camera/aligned_depth_to_color/image_raw")
        subs = [Subscriber(self, Image, t, qos_profile=qos_profile_sensor_data) for t in topics]
        self.sync = ApproximateTimeSynchronizer(subs, 10, 0.02)
        self.sync.registerCallback(self.on_images)

    def on_info(self, msg):
        self.k = [msg.k[0], msg.k[4], msg.k[2], msg.k[5]]

    def on_images(self, color, depth):
        image = self.bridge.imgmsg_to_cv2(color, "bgr8")
        far = self.bridge.imgmsg_to_cv2(depth, "passthrough")
        with self.lock:
            self.data = (image, far, color.header.stamp.sec + color.header.stamp.nanosec * 1e-9)

    def latest(self):
        with self.lock:
            return self.data


def spin(node):
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass


def beep(name):
    subprocess.Popen(["pw-play", f"{SOUND}{name}.oga"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def screen(image, lines, color):
    """거울처럼 뒤집은 화면에 한글 안내 쓰기"""
    view = Picture.fromarray(cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(view)
    font = ImageFont.truetype(FONT, 26)
    draw.rectangle((0, 0, view.width, 12 + 36 * len(lines)), fill=(20, 20, 20))
    for i, line in enumerate(lines):
        draw.text((12, 6 + 36 * i), line, font=font, fill=color)
    return cv2.cvtColor(np.array(view), cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="P01", help="실명 대신 쓸 이름 (예: P01)")
    parser.add_argument("--note", default="", help="메모 (예: 안경 있음)")
    args = parser.parse_args()

    rclpy.init()
    camera = Camera()
    thread = threading.Thread(target=spin, args=(camera,), daemon=True)
    thread.start()
    end = time.time() + 10
    while (camera.latest() is None or camera.k is None) and time.time() < end:
        time.sleep(0.1)
    if camera.latest() is None or camera.k is None:
        rclpy.try_shutdown()
        thread.join(timeout=3)
        raise SystemExit("카메라 영상이 오지 않습니다. realsense가 켜져 있는지 확인하세요.")

    out = BASE / "recordings" / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.user}"
    (out / "color").mkdir(parents=True)
    (out / "depth").mkdir()
    height, width = camera.latest()[0].shape[:2]
    print(f"사진 크기 {width}x{height}, 저장 위치 {out}")

    rows, step, state, since, last = [], 0, "wait", 0.0, 0.0
    cv2.namedWindow("record_lens", cv2.WINDOW_NORMAL)
    while True:
        image, depth, stamp = camera.latest()
        now = time.time()
        passed = now - since
        if now - stamp > 1.0:
            view = screen(image, ["카메라 영상이 멈췄습니다"], (255, 90, 70))
            state = "wait" if state != "done" else state
        elif state == "done":
            view = screen(image, ["녹화 끝! Q를 누르세요", "R = 마지막 동작 다시"], (120, 220, 120))
        else:
            name, guide, lens = STEPS[step]
            title = f"{step + 1}/{len(STEPS)}  {guide}"
            if state == "wait":
                view = screen(image, [title, "Space = 시작   R = 앞 동작 다시   Q = 끝"], (255, 200, 90))
            elif state == "ready":
                view = screen(image, [title, f"준비 {READY - passed:.0f}"], (255, 200, 90))
                if passed > READY:
                    beep("message")
                    state, since, last = "record", now, 0.0
                    rows = [r for r in rows if r["step"] != name]
            else:
                view = screen(image, [title, f"녹화 중 {RECORD - passed:.0f}  (끝나면 소리가 납니다)"], (255, 90, 70))
                if stamp - last >= 1 / SAVE_FPS - 0.01:
                    last = stamp
                    file = f"{step + 1}_{name}_{sum(r['step'] == name for r in rows):03d}"
                    cv2.imwrite(str(out / "color" / f"{file}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    cv2.imwrite(str(out / "depth" / f"{file}.png"), depth)
                    rows.append(dict(file=file, step=name, lens=int(lens), stamp=f"{stamp:.4f}"))
                if passed > RECORD:
                    beep("complete")
                    step += 1
                    state = "done" if step == len(STEPS) else "wait"
        cv2.imshow("record_lens", view)
        key = cv2.waitKey(15) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and state == "wait":
            state, since = "ready", now
        if key == ord("r") and state in ("wait", "done") and step > 0:
            step, state = step - 1, "wait"

    with open(out / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ["file", "step", "lens", "stamp"])
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(user=args.user, note=args.note, k=camera.k, size=[width, height],
                time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    cv2.destroyAllWindows()
    rclpy.try_shutdown()
    thread.join(timeout=3)
    print(f"사진 {len(rows)}장 저장: {out}")
    print("채점:  ~/eyetrack/.venv/bin/python score_lens.py")


if __name__ == "__main__":
    main()
