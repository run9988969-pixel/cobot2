"""시작 모듈. 로그, 화면, 통신, 처리 과정을 켜고 끈다."""
import logging
import os
import signal
import sys
from pathlib import Path

from PyQt5.QtWidgets import QApplication, QTabWidget

from gaze_robot.gaze_panel import GazePanel
from picture_point.picture_panel import PicturePanel
from voice_processing.keyword_sender import KeywordSender
from voice_processing.pipeline import Pipeline
from voice_processing.voice_log import CallbackHandler, setup_logging
from voice_processing.window import Window

log = logging.getLogger("voice.main")


def use_own_qt():
    """pip 으로 설치한 OpenCV 는 불러올 때 Qt 부품 위치를 자기 폴더로 바꿔서 PyQt5 창이 뜨지 않는다. 그 설정만 지운다."""
    for name in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "cv2" in Path(os.environ.get(name, "")).parts:
            del os.environ[name]


def main():
    folder = setup_logging()
    use_own_qt()        # cv2 를 불러온 뒤, 창을 만들기 전에
    app = QApplication(sys.argv[:1])
    # 오른쪽 화면. 모듈은 폴더별로 나뉘어 있고 여기에서 탭으로 이어 붙인다.
    pictures, gaze, tabs = PicturePanel(), GazePanel(), QTabWidget()
    tabs.addTab(pictures, "사진")
    tabs.addTab(gaze, "gaze_robot")
    tabs.setCornerWidget(gaze.stop_button)
    window = Window(folder, tabs)
    screen_log = CallbackHandler(window.log_added.emit)
    logging.getLogger("voice").addHandler(screen_log)

    pipeline = Pipeline(
        window.state_changed.emit, window.sound_changed.emit, window.live_heard.emit,
        window.submitted.emit, window.text_heard.emit, window.command_sent.emit,
        window.this_sent.emit, window.direction_heard.emit,
        window.number_selected.emit, window.record_added.emit)
    for record in pipeline.history.load():
        window.add_row(record)
    sender = KeywordSender(lambda text: pipeline.submit("topic", text))
    window.count_receivers = sender.receivers
    window.start_button.clicked.connect(lambda: pipeline.start_pressed.set())
    window.stop_button.clicked.connect(lambda: pipeline.stop_pressed.set())
    window.direction_heard.connect(pictures.move_point)     # "오른쪽" 이라고 말하면 사진의 포인트를 옮김
    window.number_selected.connect(pictures.select_number)  # "3번 선택"
    pipeline.start(sender)

    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: app.quit())
    window.show()
    code = app.exec_()

    logging.getLogger("voice").removeHandler(screen_log)
    gaze.close_process()
    window.ros_timer.stop()
    pictures.close_process()
    pipeline.stop()
    sender.close()
    log.info("===== 프로그램 종료 =====")
    return code


if __name__ == "__main__":
    sys.exit(main())
