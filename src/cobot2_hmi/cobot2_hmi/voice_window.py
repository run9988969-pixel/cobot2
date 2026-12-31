"""음성 창: 마이크가 듣는 것, 말한 문장, 알아들은 명령, 기록과 로그를 보여 준다.

보여 주기만 한다. 듣고 해석하는 일은 `cobot2_orchestrator`의 voice_gateway_node가 하고, 여기서는 말하기/멈추기를 부탁하고
로봇 정지(`/cobot2/emergency_stop`)를 부를 수 있다. 정지 버튼은 비상정지 버튼을 대신하지 않는다.
말한 문장은 이 PC의 data_dir에만 남긴다. 창을 꺼도 음성 노드는 계속 듣는다.
"""

from __future__ import annotations

from datetime import datetime
import html
import json
from pathlib import Path
import signal
import sys
import threading
import time

from cobot2_msgs.msg import VoiceEvent, VoiceSentence, VoiceStatus
from PyQt5.QtCore import pyqtSignal, QObject, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QLinearGradient, QPainter
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
    QPlainTextEdit, QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from rcl_interfaces.msg import Log
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_srvs.srv import SetBool, Trigger

VOICE_NODE = "voice_gateway_node"
LOGS_OF = (VOICE_NODE, "gaze_node", "scan_node", "gaze_collect", "gaze_app")
LOST_S = 3.0                    # 상태가 이만큼 안 오면 음성 노드가 꺼진 것으로 본다
KEEP = 100                      # 켤 때 보여 줄 지난 기록
GRAY, GREEN, ORANGE, RED, BLUE = "#8b95b2", "#2fd6a3", "#ffb454", "#ff6b7a", "#5b9dff"
STATES = {  # 상태: (짧은 이름, 안내 문장, 색)
    "": ("꺼짐", "음성 노드(voice_gateway_node)를 켜 주세요", GRAY),
    "off": ("마이크 안 씀", "마이크 없이 켜져 있습니다. 글로 넣은 문장만 받습니다", GRAY),
    "starting": ("준비 중", "모델과 마이크를 준비하고 있습니다", GRAY),
    "waiting": ("대기 중", "“헬로 로키”라고 말하거나 말하기를 눌러 주세요", BLUE),
    "listening": ("듣는 중", "말해 주세요. 끝내려면 “스톱”이라고 말하거나 멈추기를 누르세요", GREEN),
    "working": ("처리 중", "문장을 인식하고 명령을 찾고 있습니다", ORANGE),
    "mic_error": ("마이크 오류", "마이크를 열지 못했습니다. 연결과 모델 위치를 확인해 주세요", RED),
}
RESULTS = {  # 문장이 어떻게 되었는지: (글, 색)
    "writing": ("정확한 문장으로 바꾸는 중", GRAY),
    "gaze": ("시선으로 고르기", BLUE),
    "ignored": ("부른 말이 아님", "#8a8f98"),
    "no_command": ("명령·키워드 없음", GRAY),
}
COMMANDS = {"PLACE_AT": "옮겨줘", "PRESS": "눌러줘", "HANDOVER": "가져다줘", "RETURN_LOOKOUT": "돌아가", "PICK_HOLD": "집어줘", "PLACE_HELD": "내려놔"}
THIS = "이거·그거·저거"
LOG_COLORS = {Log.WARN: ORANGE, Log.ERROR: RED, Log.FATAL: RED}

STYLE = """
* { font-family: 'Noto Sans CJK KR', 'NanumGothic'; color: #e6eaf5; font-size: 14px; }
QMainWindow, #root { background: #10131c; }
#card { background: #191e2b; border: 1px solid #262d3f; border-radius: 14px; }
QLabel { background: transparent; }
#title { font-size: 22px; font-weight: 700; }
#caption { color: #8b95b2; font-size: 12px; font-weight: 600; }
#hint { color: #8b95b2; }
#number { font-size: 26px; font-weight: 700; }
#word { font-size: 17px; font-weight: 600; }
#sentence { font-size: 20px; font-weight: 600; }
QPushButton { background: #2f6fe0; border: none; border-radius: 10px; padding: 10px 20px;
              font-weight: 600; }
QPushButton:hover { background: #3f80f5; }
QPushButton#stop { background: #d64556; }
QPushButton#stop:hover { background: #ea5566; }
QPushButton:disabled, QPushButton#stop:disabled { background: #262d3f; color: #6b7490; }
QTableWidget, QPlainTextEdit { background: transparent; border: none;
              selection-background-color: #2a3550; }
QPlainTextEdit { font-size: 12px; }
QTableWidget::item { padding: 6px; border-bottom: 1px solid #232a3b; }
QHeaderView { background: transparent; }
QHeaderView::section { background: #191e2b; color: #8b95b2; border: none;
              border-bottom: 1px solid #262d3f; padding: 6px; font-size: 12px; }
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: #36405a; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {
              background: none; height: 0; }
"""


class SpectrumView(QWidget):
    """말할 때는 주파수 막대, 말하지 않을 때는 평평한 선"""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(130)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.target = []
        self.bars = []
        self.timer = QTimer(self, interval=33, timeout=self.animate)
        self.timer.start()

    def set_sound(self, bars):
        self.target = bars or [0.0] * len(self.target)
        if len(self.bars) != len(self.target):
            self.bars = [0.0] * len(self.target)

    def animate(self):
        if self.bars == self.target:
            return
        moved = [now + (goal - now) * (0.6 if goal > now else 0.3)
                 for now, goal in zip(self.bars, self.target)]
        self.bars = [goal if abs(goal - now) < 0.01 else now
                     for now, goal in zip(moved, self.target)]
        self.update()

    def paintEvent(self, _event):  # noqa: N802  Qt가 부르는 이름
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        width, middle = self.width(), self.height() / 2
        if not any(self.bars):
            painter.setBrush(QColor("#46506c"))
            painter.drawRoundedRect(QRectF(0, middle - 1.5, width, 3), 1.5, 1.5)
            return
        gradient = QLinearGradient(0, 0, width, 0)
        gradient.setColorAt(0, QColor("#5b9dff"))
        gradient.setColorAt(1, QColor("#2fd6a3"))
        painter.setBrush(gradient)
        step = width / len(self.bars)
        for index, value in enumerate(self.bars):
            half = max(1.5, value * (middle - 4))
            painter.drawRoundedRect(
                QRectF(index * step + step * 0.2, middle - half, step * 0.6, half * 2), 3, 3)


def card(caption):
    frame = QFrame(objectName="card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 14, 18, 14)
    layout.setSpacing(10)
    layout.addWidget(QLabel(caption, objectName="caption"))
    return frame, layout


def badge(label, text, color):
    label.setText(text)
    label.setStyleSheet(f"color: {color}; border: 1px solid {color}; border-radius: 12px;"
                        "padding: 4px 12px; font-weight: 600; font-size: 13px;")


def result_text(record):
    """처리 결과와 색"""
    if record["status"] == "error":
        return f"처리 실패: {record['error']}", RED
    if record["status"] in ("sent", "no_receiver"):
        names = ", ".join(COMMANDS.get(c, c) for _, c in record["commands"])
        what = f"{names or '키워드'} 전송"
        return (f"{what} · {record['receivers']}곳", GREEN) if record["status"] == "sent" else ("받는 노드 없음", ORANGE)
    return RESULTS.get(record["status"], (record["status"], GRAY))


def to_record(m):
    """VoiceSentence → 표와 파일에 남길 것"""
    def words(role):
        return [e.raw_text or e.canonical for e in m.events if e.kind != VoiceEvent.KIND_COMMAND and e.role == role and not e.is_deictic]
    return dict(id=m.id, time=datetime.now().isoformat(timespec="seconds"), text=m.text, source=m.source, status=m.status, receivers=m.receivers,
                error=m.error, this=[e.raw_text for e in m.events if e.is_deictic],
                commands=[(e.raw_text, e.canonical) for e in m.events if e.kind == VoiceEvent.KIND_COMMAND],
                objects=words("target"), destinations=words("destination"))


class History:
    """말한 문장 기록. 하루에 파일 하나, 한 줄에 한 건"""

    def __init__(self, folder):
        self.folder = Path(folder or "~/.local/share/cobot2/voice").expanduser()

    def load(self):
        """가장 최근 기록을 오래된 것부터"""
        out = []
        for f in sorted(self.folder.glob("history_*.jsonl"), reverse=True):
            for line in reversed(f.read_text(encoding="utf-8").splitlines()):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:            # 쓰다가 꺼진 줄
                    continue
                if len(out) >= KEEP:
                    return out[::-1]
        return out[::-1]

    def add(self, record):
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / f"history_{record['time'][:10]}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class CommandTile(QFrame):
    """명령이나 지시어 하나. 알아들으면 잠시 밝아지고 횟수가 올라간다."""

    def __init__(self, word, value):
        super().__init__(objectName="tile")
        self.count = 0
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 8, 16, 8)
        row.setSpacing(14)
        row.addWidget(QLabel(str(value), objectName="number"))
        row.addWidget(QLabel(word, objectName="word"))
        row.addStretch()
        self.counter = QLabel("0회", objectName="hint")
        row.addWidget(self.counter)
        self.off_timer = QTimer(self, interval=3000, singleShot=True)
        self.off_timer.timeout.connect(lambda: self.light(False))
        self.light(False)

    def light(self, on):
        border, back = ("#2fd6a3", "#17453b") if on else ("#262d3f", "#141925")
        self.setStyleSheet(
            f"#tile {{ background: {back}; border: 2px solid {border}; border-radius: 12px; }}")

    def recognized(self):
        self.count += 1
        self.counter.setText(f"{self.count}회")
        self.light(True)
        self.off_timer.start()


class VoiceBridge(QObject):
    """ROS와 잇는 부분. 신호는 창의 스레드에서 받는다."""

    status, sentence = pyqtSignal(object), pyqtSignal(object)
    log = pyqtSignal(int, str)

    def __init__(self, **kwargs):
        super().__init__()
        self.node = Node("voice_window", **kwargs)
        self.data_dir = self.node.declare_parameter("data_dir", "").value
        self.node.create_subscription(VoiceStatus, "/cobot2/voice_status", lambda m: self.status.emit(m), 10)
        self.node.create_subscription(VoiceSentence, "/cobot2/voice_sentence", lambda m: self.sentence.emit(m), 30)
        self.node.create_subscription(Log, "/rosout", lambda m: m.name in LOGS_OF and m.level >= Log.INFO and self.log.emit(m.level, m.msg), 50)
        self.listen_client = self.node.create_client(SetBool, "/cobot2/voice_listen")
        self.stop_client = self.node.create_client(Trigger, "/cobot2/emergency_stop")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except ExternalShutdownException:
            pass

    def receivers(self):
        """(음성 명령을 받는 곳, 시선 화면이 켜져 있는지)"""
        return self.node.count_subscribers("/voice/events"), self.node.count_publishers("/cobot2/gaze_status") > 0

    def listen(self, on):
        self._ask(self.listen_client, SetBool.Request(data=on), "말하기" if on else "멈추기")

    def stop_robot(self):
        self._ask(self.stop_client, Trigger.Request(), "로봇 정지")

    def _ask(self, client, request, name):
        if not client.service_is_ready():
            self.log.emit(Log.ERROR, f"{name}: 받는 프로그램이 꺼져 있습니다" + (". 비상정지 버튼을 누르세요!" if client is self.stop_client else ""))
            return
        client.call_async(request).add_done_callback(
            lambda f: self.log.emit(Log.INFO if f.result().success else Log.WARN, f"{name}: {f.result().message or '요청함'}"))

    def close(self):
        self.executor.shutdown()
        self.thread.join(timeout=2.0)
        self.node.destroy_node()


class Window(QMainWindow):
    def __init__(self, bridge):
        super().__init__()
        self.bridge, self.history = bridge, History(bridge.data_dir)
        self.state, self.seen, self.live = None, 0.0, False     # live: 말하는 도중의 임시 글자를 보여 주는 중
        self.current, self.last_record = 0, None                # current: 화면에 보여 줄 문장 번호
        self.setWindowTitle("Rokey 음성")
        self.resize(1080, 900)
        self.setStyleSheet(STYLE)
        self.build()
        for record in self.history.load():
            self.add_row(record)
        bridge.status.connect(self.on_status)
        bridge.sentence.connect(self.on_sentence)
        bridge.log.connect(self.show_log)
        self.show_state("")
        self.show_sound([], False)
        self.timer = QTimer(self, interval=1000, timeout=self.check)
        self.timer.start()
        self.check()

    def build(self):
        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        grid = QGridLayout(root)
        grid.setContentsMargins(22, 18, 22, 22)
        grid.setSpacing(14)

        header = QHBoxLayout()
        header.addWidget(QLabel("Rokey 음성", objectName="title"))
        header.addStretch()
        self.ros_badge, self.state_badge = QLabel(), QLabel()
        self.robot_button = QPushButton("로봇 정지", objectName="stop", clicked=self.bridge.stop_robot)
        for w in (self.ros_badge, self.state_badge, self.robot_button):
            header.addWidget(w)
        grid.addLayout(header, 0, 0)

        frame, layout = card("마이크")
        self.spectrum = SpectrumView()
        layout.addWidget(self.spectrum, 1)
        row = QHBoxLayout()
        self.speaking, self.hint = QLabel(), QLabel(objectName="hint")
        self.start_button = QPushButton("말하기", clicked=lambda: self.bridge.listen(True))
        self.stop_button = QPushButton("멈추기", objectName="stop", clicked=lambda: self.bridge.listen(False))
        row.addWidget(self.speaking)
        row.addWidget(self.hint)
        row.addStretch()
        row.addWidget(self.start_button)
        row.addWidget(self.stop_button)
        layout.addLayout(row)
        grid.addWidget(frame, 1, 0)

        frame, layout = card("명령  ·  /voice/events로 보냅니다")
        row = QHBoxLayout()
        row.setSpacing(12)
        self.tiles = {key: CommandTile(word, "") for key, word in {**COMMANDS, THIS: THIS}.items()}
        for tile in self.tiles.values():
            row.addWidget(tile)
        layout.addLayout(row)
        grid.addWidget(frame, 2, 0)

        frame, layout = card("방금 말한 문장")
        self.sentence = QLabel("아직 없습니다", objectName="sentence", wordWrap=True)
        self.sentence.setTextFormat(Qt.PlainText)
        self.sentence.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.sentence, 1)
        self.result = QLabel(objectName="hint", wordWrap=True)
        layout.addWidget(self.result)
        grid.addWidget(frame, 3, 0)

        frame, layout = card(f"말한 문장 기록  ·  {self.history.folder}")
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["시각", "문장", "명령", "도구", "목적지", "결과"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        for column, width in ((0, 105), (2, 200), (3, 130), (4, 90), (5, 220)):
            self.table.setColumnWidth(column, width)
        layout.addWidget(self.table)
        grid.addWidget(frame, 4, 0)

        frame, layout = card("로그")
        self.log_view = QPlainTextEdit(readOnly=True, maximumBlockCount=500)
        layout.addWidget(self.log_view)
        grid.addWidget(frame, 5, 0)
        for row_index, stretch in ((1, 3), (3, 2), (4, 4), (5, 2)):
            grid.setRowStretch(row_index, stretch)
        for b in root.findChildren(QPushButton):
            b.setFocusPolicy(Qt.NoFocus)                # 잘못 눌린 스페이스가 버튼을 누르지 않게

    # ------------------------------------------------------------ 소식 ---
    def check(self):
        """음성 노드와 받는 곳이 켜져 있는지"""
        if self.state and time.monotonic() - self.seen > LOST_S:
            self.show_state("")
            self.show_sound([], False)
        events, gaze = self.bridge.receivers()
        badge(self.ros_badge, f"명령 받는 곳 {events} · 시선 화면 {'켜짐' if gaze else '꺼짐'}", GREEN if events else GRAY)

    def on_status(self, m):
        self.seen = time.monotonic()
        if m.state != self.state:
            self.show_state(m.state)
        self.show_sound(list(m.bars), m.speaking)
        if m.live_text:
            self.live = True
            self.show_sentence(m.live_text, "말하는 중 · 임시 글자", draft=True)
        elif self.live and not m.speaking and m.state != "working":     # 문장이 되지 못한 잡음
            self.live = False
            self.show_last()

    def on_sentence(self, m):
        if m.status == "writing":
            text = self.sentence.text() if self.live else "받아 적는 중…"
            self.current, self.live = m.id, False
            self.show_sentence(text, RESULTS["writing"][0], draft=True)
            return
        record = to_record(m)
        for _, canonical in record["commands"]:
            if canonical in self.tiles:
                self.tiles[canonical].recognized()
        if record["this"]:
            self.tiles[THIS].recognized()
        self.add_row(record)
        self.last_record = record
        try:
            self.history.add(record)
        except OSError as e:
            self.show_log(Log.ERROR, f"기록을 저장하지 못했습니다: {e}")
        if m.id >= self.current and not self.live:      # 이미 다음 말을 하고 있으면 표에만 넣는다
            self.current = m.id
            self.show_last()

    # ------------------------------------------------------------ 화면 ---
    def show_state(self, state):
        self.state = state
        name, hint, color = STATES.get(state, (state, "", GRAY))
        badge(self.state_badge, name, color)
        self.hint.setText(hint)
        self.start_button.setEnabled(state == "waiting")
        self.stop_button.setEnabled(state == "listening")

    def show_sound(self, bars, speaking):
        self.spectrum.set_sound(bars)
        badge(self.speaking, "말하는 중" if speaking else "조용함", GREEN if speaking else "#6b7490")

    def show_sentence(self, text, note, draft=False, color=""):
        self.sentence.setText(text)
        self.sentence.setStyleSheet(f"color: {GRAY};" if draft else "")
        self.result.setText(note)
        self.result.setStyleSheet(f"color: {color};" if color else "")

    def show_last(self):
        if self.last_record is None:
            self.show_sentence("아직 없습니다", "")
        else:
            text, color = result_text(self.last_record)
            self.show_sentence(self.last_record["text"] or "(인식된 문장 없음)", text, color=color)

    def add_row(self, record):
        """새 기록을 맨 위에 넣는다."""
        when = datetime.fromisoformat(record["time"])
        text, color = result_text(record)
        spoken = [*record["this"], *(f"{word} → {canonical}" for word, canonical in record["commands"])]
        cells = [when.strftime("%H:%M:%S" if when.date() == datetime.now().date() else "%m/%d %H:%M"), record["text"],
                 *(", ".join(x) or "-" for x in (spoken, record["objects"], record["destinations"])), text]
        self.table.insertRow(0)
        for column, value in enumerate(cells):
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            self.table.setItem(0, column, item)
        self.table.item(0, 5).setForeground(QColor(color))
        self.table.setRowHeight(0, 36)

    def show_log(self, level, text):
        self.log_view.appendHtml(f"<span style='color:#6b7490'>{datetime.now():%H:%M:%S}</span> "
                                 f"<span style='color:{LOG_COLORS.get(level, '#a9b3cc')}'>{html.escape(text)}</span>")


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    app = QApplication(sys.argv[:1])
    bridge = VoiceBridge()
    try:
        window = Window(bridge)
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, lambda *_: app.quit())
        window.show()                                   # 창의 1초 타이머가 파이썬이 신호를 처리할 틈을 준다
        return app.exec_()
    finally:
        bridge.close()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
