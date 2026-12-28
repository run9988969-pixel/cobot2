"""시작 모듈. 로그, 화면, 통신, 처리 과정을 켜고 끈다."""
import logging
import signal
import sys

from PyQt5.QtWidgets import QApplication

from voice_processing.keyword_sender import KeywordSender
from voice_processing.pipeline import Pipeline
from voice_processing.voice_log import CallbackHandler, setup_logging
from voice_processing.window import Window

log = logging.getLogger("voice.main")


def main():
    folder = setup_logging()
    app = QApplication(sys.argv[:1])
    window = Window(folder)
    screen_log = CallbackHandler(window.log_added.emit)
    logging.getLogger("voice").addHandler(screen_log)

    pipeline = Pipeline(
        window.state_changed.emit, window.sound_changed.emit, window.live_heard.emit,
        window.submitted.emit, window.text_heard.emit, window.command_sent.emit,
        window.this_sent.emit, window.record_added.emit)
    for record in pipeline.history.load():
        window.add_row(record)
    sender = KeywordSender(lambda text: pipeline.submit("topic", text))
    window.count_receivers = sender.receivers
    window.start_button.clicked.connect(lambda: pipeline.start_pressed.set())
    window.stop_button.clicked.connect(lambda: pipeline.stop_pressed.set())
    pipeline.start(sender)

    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: app.quit())
    window.show()
    code = app.exec_()

    logging.getLogger("voice").removeHandler(screen_log)
    window.ros_timer.stop()
    pipeline.stop()
    sender.close()
    log.info("===== 프로그램 종료 =====")
    return code


if __name__ == "__main__":
    sys.exit(main())
