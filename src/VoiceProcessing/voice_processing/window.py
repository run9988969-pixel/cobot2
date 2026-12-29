"""화면 모듈. 주파수, 말한 문장, 명령 번호, 키워드, 로그를 보여 준다."""
import html
from datetime import datetime

from PyQt5.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QLinearGradient, QPainter
from PyQt5.QtWidgets import (
    QAbstractItemView, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
    QPlainTextEdit, QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget)

from voice_processing import pipeline
from voice_processing.settings import COMMAND_TOPIC, COMMANDS, THIS_TOPIC

STATES = {  # 상태: (짧은 이름, 안내 문장, 색)
    pipeline.STARTING: ("준비 중", "모델과 마이크를 준비하고 있습니다", "#8b95b2"),
    pipeline.WAITING: ("대기 중", "“스타트” 또는 “hello rokey”라고 말하거나 말하기를 눌러 주세요", "#5b9dff"),
    pipeline.LISTENING: ("듣는 중", "말해 주세요. 끝내려면 “스톱”이라고 말하거나 멈추기를 누르세요", "#2fd6a3"),
    pipeline.WORKING: ("처리 중", "문장을 인식하고 키워드를 뽑고 있습니다", "#ffb454"),
    pipeline.MIC_ERROR: ("마이크 오류", "마이크를 열지 못했습니다. 연결을 확인해 주세요", "#ff6b7a"),
}
LOG_COLORS = {"WARNING": "#ffb454", "ERROR": "#ff6b7a", "CRITICAL": "#ff6b7a"}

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
QTabWidget::pane { border: none; }
QTabBar::tab { background: #191e2b; color: #8b95b2; border: 1px solid #262d3f; border-radius: 10px;
              padding: 8px 20px; margin: 0 8px 12px 0; font-weight: 600; }
QTabBar::tab:selected { background: #2a3550; color: #e6eaf5; }
QLineEdit { background: #191e2b; border: 1px solid #36405a; border-radius: 8px; padding: 8px; }
QMessageBox, QDialog { background: #191e2b; }
QCheckBox { spacing: 6px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #55607e; border-radius: 4px; }
QCheckBox::indicator:checked { background: #2f6fe0; }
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

    def paintEvent(self, _event):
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
    commands, this = record.get("commands", []), record.get("this")
    if record["status"] == "error":
        sent = f"{sent_text(record)} 전송됨, " if commands or this else ""
        return sent + record["error"], "#ff6b7a"
    if record["status"] == "sent":
        count = max([record["receivers"]] + [command["receivers"] for command in commands]
                    + ([this["receivers"]] if this else []))
        what = f"{sent_text(record)} 전송됨" if commands or this else "키워드 전송됨"
        return (f"{what} · {count}곳", "#2fd6a3") if count else (
            f"{what} · 받는 노드 없음", "#ffb454")
    if record["status"] == "command":
        return "조작용 말", "#5b9dff"
    if record["status"] == "direction":
        return "사진의 포인트 이동", "#5b9dff"
    if record["status"] == "no_keyword":
        return "명령·키워드 없음", "#8b95b2"
    return "", "#8b95b2"


def sent_text(record):
    """보낸 값. 예: true, 1번. 예전 기록에는 commands 나 this 가 없다."""
    values = ["true"] if record.get("this") else []
    if record.get("commands"):
        values.append(", ".join(str(c["number"]) for c in record["commands"]) + "번")
    return ", ".join(values)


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


class Window(QMainWindow):
    # 다른 스레드에서 보내는 소식은 신호로 받아야 화면을 안전하게 바꿀 수 있다.
    state_changed = pyqtSignal(str)
    sound_changed = pyqtSignal(object, bool)
    live_heard = pyqtSignal(str)
    submitted = pyqtSignal(int, str)
    text_heard = pyqtSignal(int, str)
    command_sent = pyqtSignal(str)
    this_sent = pyqtSignal(str)
    direction_heard = pyqtSignal(str, int)
    number_selected = pyqtSignal(int)
    record_added = pyqtSignal(dict)
    log_added = pyqtSignal(str, str)

    def __init__(self, log_folder, side_panel=None):
        """side_panel: 오른쪽에 붙일 화면 (사진). 없으면 음성 화면만 보여 준다."""
        super().__init__()
        self.count_receivers = None
        self.live = False       # 말하는 도중의 임시 글자를 보여 주는 중
        self.current = 0        # 화면에 보여 줄 문장 번호
        self.last_record = None
        self.setWindowTitle("Rokey 음성 키워드")
        self.resize(1760 if side_panel else 1080, 900)
        self.setStyleSheet(STYLE)
        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        grid = QGridLayout(root)
        grid.setContentsMargins(22, 18, 22, 22)
        grid.setSpacing(14)

        # 제목 줄
        header = QHBoxLayout()
        header.addWidget(QLabel("Rokey 음성 키워드", objectName="title"))
        header.addStretch()
        self.ros_badge, self.state_badge = QLabel(), QLabel()
        header.addWidget(self.ros_badge)
        header.addWidget(self.state_badge)
        grid.addLayout(header, 0, 0, 1, 3 if side_panel else 2)

        # 마이크
        frame, layout = card("마이크")
        self.spectrum = SpectrumView()
        layout.addWidget(self.spectrum, 1)
        row = QHBoxLayout()
        self.speaking = QLabel()
        self.hint = QLabel(objectName="hint")
        self.start_button = QPushButton("말하기")
        self.stop_button = QPushButton("멈추기", objectName="stop")
        row.addWidget(self.speaking)
        row.addWidget(self.hint)
        row.addStretch()
        row.addWidget(self.start_button)
        row.addWidget(self.stop_button)
        layout.addLayout(row)
        grid.addWidget(frame, 1, 0, 1, 2)

        # 명령
        frame, layout = card(
            f"명령  ·  번호는 {COMMAND_TOPIC}, true 는 {THIS_TOPIC} 로 보냅니다")
        row = QHBoxLayout()
        row.setSpacing(12)
        self.tiles = {
            word: CommandTile(word, command["number"]) for word, command in COMMANDS.items()}
        for tile in self.tiles.values():
            row.addWidget(tile)
        self.this_tile = CommandTile("이거·그거·저거", "true")
        row.addWidget(self.this_tile)
        layout.addLayout(row)
        grid.addWidget(frame, 2, 0, 1, 2)

        # 방금 말한 문장
        frame, layout = card("방금 말한 문장")
        self.sentence = QLabel("아직 없습니다", objectName="sentence", wordWrap=True)
        self.sentence.setTextFormat(Qt.PlainText)
        self.sentence.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.sentence, 1)
        self.result = QLabel(objectName="hint", wordWrap=True)
        layout.addWidget(self.result)
        grid.addWidget(frame, 3, 0, 1, 2)

        # 기록
        frame, layout = card("말한 문장 기록")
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
        grid.addWidget(frame, 4, 0, 1, 2)

        # 로그
        frame, layout = card(f"로그  ·  파일: {log_folder}")
        self.log_view = QPlainTextEdit(readOnly=True, maximumBlockCount=500)
        layout.addWidget(self.log_view)
        grid.addWidget(frame, 5, 0, 1, 2)

        for row_index, stretch in ((1, 3), (3, 2), (4, 4), (5, 2)):
            grid.setRowStretch(row_index, stretch)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        if side_panel:
            grid.addWidget(side_panel, 1, 2, 5, 1)
            grid.setColumnStretch(2, 4)

        self.state_changed.connect(self.show_state)
        self.sound_changed.connect(self.show_sound)
        self.live_heard.connect(self.show_live)
        self.submitted.connect(self.show_submitted)
        self.text_heard.connect(self.show_text)
        self.command_sent.connect(lambda word: self.tiles[word].recognized())
        self.this_sent.connect(lambda word: self.this_tile.recognized())
        self.record_added.connect(self.show_record)
        self.log_added.connect(self.show_log)
        self.show_state(pipeline.STARTING)
        self.show_sound(None, False)
        badge(self.ros_badge, "ROS2 준비 중", "#8b95b2")
        self.ros_timer = QTimer(self, interval=1000, timeout=self.show_ros)
        self.ros_timer.start()

    def show_state(self, state):
        name, hint, color = STATES[state]
        badge(self.state_badge, name, color)
        self.hint.setText(hint)
        self.start_button.setEnabled(state == pipeline.WAITING)
        self.stop_button.setEnabled(state == pipeline.LISTENING)

    def show_sound(self, bars, speaking):
        self.spectrum.set_sound(bars)
        badge(self.speaking, "말하는 중" if speaking else "조용함",
              "#2fd6a3" if speaking else "#6b7490")

    def show_ros(self):
        if self.count_receivers:
            command, keyword, this = self.count_receivers()
            badge(self.ros_badge, 
                  f"ROS2 받는 노드 · 명령 {command} · 이거 {this} · 키워드 {keyword}",
                  "#2fd6a3" if command or keyword or this else "#8b95b2")

    def show_sentence(self, text, note, draft=False):
        self.sentence.setText(text)
        self.sentence.setStyleSheet("color: #8b95b2;" if draft else "")
        self.result.setText(note)
        self.result.setStyleSheet("")

    def show_live(self, text):
        """말하는 도중의 임시 글자. 빈 글자는 문장이 되지 못한 잡음이라는 뜻이다."""
        if text:
            self.live = True
            self.show_sentence(text, "말하는 중 · 임시 글자", draft=True)
        elif self.live:
            self.live = False
            self.show_last()

    def show_last(self):
        if self.last_record:
            self.show_result(self.last_record)
        else:
            self.show_sentence("아직 없습니다", "")

    def show_submitted(self, number, source):
        """말이 끝났다. 정확한 문장이 올 때까지 임시 글자를 남겨 둔다."""
        if self.live and source != "mic":
            return
        self.current = number
        text = self.sentence.text() if self.live else "받아 적는 중…"
        self.live = False
        self.show_sentence(text, "정확한 문장으로 바꾸는 중", draft=True)

    def show_text(self, number, text):
        """키워드까지 찾기 전에 문장부터 보여 준다. 버린 소리는 빈 문장으로 온다."""
        if number != self.current or self.live:
            return
        if text:
            self.show_sentence(text, "명령과 키워드를 찾는 중")
        else:
            self.show_last()

    def show_record(self, record):
        self.add_row(record)
        self.last_record = record
        # 이미 다음 말을 하고 있으면 표에만 넣는다.
        if record["id"] == self.current and not self.live:
            self.show_result(record)

    def show_result(self, record):
        text, color = result_text(record)
        self.show_sentence(record["text"] or "(인식된 문장 없음)", text)
        self.result.setStyleSheet(f"color: {color};")

    def add_row(self, record):
        """새 기록을 맨 위에 넣는다."""
        self.table.insertRow(0)
        when = datetime.fromisoformat(record["time"])
        shown = when.strftime("%H:%M:%S" if when.date() == datetime.now().date() else "%m/%d %H:%M")
        text, color = result_text(record)
        spoken = [f"{record['this']['word']} → true"] if record.get("this") else []
        spoken += [f"{c['word']} → {c['number']}" for c in record.get("commands", [])]
        spoken += record.get("directions", [])
        cells = [shown, record["text"], ", ".join(spoken) or "-", ", ".join(record["objects"]) or "-",
                 ", ".join(record["destinations"]) or "-", text]
        for column, value in enumerate(cells):
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            self.table.setItem(0, column, item)
        self.table.item(0, 5).setForeground(QColor(color))
        self.table.setRowHeight(0, 36)

    def show_log(self, level, text):
        color = LOG_COLORS.get(level, "#a9b3cc")
        now = datetime.now().strftime("%H:%M:%S")
        self.log_view.appendHtml(
            f"<span style='color:#6b7490'>{now}</span> "
            f"<span style='color:{color}'>{html.escape(text)}</span>")
