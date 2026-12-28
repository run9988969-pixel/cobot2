"""로그 모듈.

날짜 폴더 안에 한 시간마다 새 파일로 남긴다.
logs/voice_2026-12-28/16_voice.log      실행 과정과 오류. 문장마다 붙는 #번호로 흐름을 따라갈 수 있다.
logs/voice_2026-12-28/16_history.jsonl  말한 문장과 키워드. 한 줄에 한 건.
"""
import json
import logging
import os
import platform
import re
import sys
import threading
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

from voice_processing.settings import log_dir

log = logging.getLogger("voice")
LIBRARIES = ["openai", "langchain-openai", "openwakeword", "sounddevice", "numpy", "PyQt5"]


def hourly_path(name, when=None):
    """logs/voice_날짜/시_이름. 폴더가 없으면 만든다."""
    when = when or datetime.now()
    folder = log_dir() / when.strftime("voice_%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{when:%H}_{name}"


class HourlyFileHandler(logging.Handler):
    """로그가 생긴 시각에 맞는 파일에 쓴다."""

    def emit(self, record):
        try:
            path = hourly_path("voice.log", datetime.fromtimestamp(record.created))
            with path.open("a", encoding="utf-8") as file:
                file.write(self.format(record) + "\n")
        except Exception:
            self.handleError(record)


class SafeFormatter(logging.Formatter):
    """API 키처럼 보이는 글자는 가리고 쓴다."""

    def format(self, record):
        return re.sub(r"sk-[\w*-]{6,}", "sk-(가림)", super().format(record))


class CallbackHandler(logging.Handler):
    """화면에 로그를 넘긴다."""

    def __init__(self, callback):
        super().__init__(logging.INFO)
        self.callback = callback

    def emit(self, record):
        # 화면에는 오류의 긴 추적 내용을 빼고 한 줄만 보여 준다.
        text = re.sub(r"sk-[\w*-]{6,}", "sk-(가림)", record.getMessage())
        self.callback(record.levelname, text)


def setup_logging():
    folder = log_dir()
    handler = HourlyFileHandler()
    handler.setFormatter(SafeFormatter(
        "%(asctime)s | %(levelname)-7s | %(name)-13s | %(threadName)-8s | %(message)s"))
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(SafeFormatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    log.setLevel(logging.DEBUG)
    log.propagate = False
    log.addHandler(handler)
    log.addHandler(console)

    def crash(kind, error, trace):
        log.critical("처리하지 못한 오류", exc_info=(kind, error, trace))

    sys.excepthook = crash
    threading.excepthook = lambda args: crash(args.exc_type, args.exc_value, args.exc_traceback)

    log.info("===== 프로그램 시작 =====")
    log.info("환경: python %s, %s, ROS %s, 도메인 %s, RMW %s",
             platform.python_version(), platform.platform(), os.environ.get("ROS_DISTRO"),
             os.environ.get("ROS_DOMAIN_ID", "0"), os.environ.get("RMW_IMPLEMENTATION", "기본값"))
    log.info("라이브러리: %s", ", ".join(f"{name} {_version(name)}" for name in LIBRARIES))
    return folder


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "없음"


class History:
    """말한 문장 기록"""

    def load(self, limit=100):
        """가장 최근 기록을 오래된 것부터 limit 건까지 돌려준다. 지난 날짜도 이어서 찾는다."""
        records = []
        for path in sorted(log_dir().glob("voice_????-??-??/??_history.jsonl"), reverse=True):
            for line in reversed(path.read_text(encoding="utf-8").splitlines()):
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    log.warning("%s 에서 읽을 수 없는 줄을 건너뜀: %.80s", path, line)
                if len(records) >= limit:
                    return records[::-1]
        return records[::-1]

    def add(self, record):
        with hourly_path("history.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
