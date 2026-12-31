"""앱 아래의 음성 칸: 듣는 상태, 말한 문장, 알아들은 명령. 어느 화면에서도 보인다.

보여 주고 말하기/멈추기와 로봇 정지를 부탁할 뿐이다. 정지는 비상정지 버튼을 대신하지 않는다. 듣고 해석하는 일은 `cobot2_orchestrator`의 voice_gateway_node가 한다.
"""

from __future__ import annotations

from datetime import datetime
import html
import time

from cobot2_hmi.voice_window import badge, GRAY, History, LOST_S, result_text, SpectrumView, STATES, to_record
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import Qt

STYLE = """
QFrame#voice { background: #151b27; border-top: 1px solid #3a4458; }
QFrame#voice QLabel { color: #f0f4fa; font-size: 16px; background: transparent; }
QFrame#voice QLabel#words { font-size: 22px; font-weight: 700; }
QFrame#voice QPushButton { background: #2a3140; color: #f0f4fa; border: none; border-radius: 12px; padding: 10px 20px; font-size: 18px; font-weight: 700; }
QFrame#voice QPushButton:hover { background: #364056; }
QFrame#voice QPushButton:disabled { color: #6b7688; }
QFrame#voice QPushButton#halt { background: #dc2626; }
QFrame#voice QPushButton#halt:hover { background: #ef4444; }
QFrame#voice QTextEdit { background: #0f131b; color: #c3ccdb; border: none; border-radius: 10px; padding: 8px; font-size: 15px; }
"""


class VoiceBar(QtWidgets.QFrame):
    listen, halt = QtCore.pyqtSignal(bool), QtCore.pyqtSignal()

    def __init__(self, folder="", writes=lambda: True):
        """folder: 말한 문장을 남길 폴더(비우면 음성 창과 같은 곳), writes: 여기서 남길지. 음성 창도 켜져 있으면 한쪽만 남긴다."""
        super().__init__(objectName="voice")
        self.setStyleSheet(STYLE)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.history, self.writes = History(folder), writes
        self.state, self.seen, self.live, self.current = "", 0.0, False, 0       # live: 말하는 도중의 임시 글자를 보여 주는 중
        self.last = ("", "", "")                                                 # 마지막 문장, 결과, 색
        lay, row, words = QtWidgets.QVBoxLayout(self), QtWidgets.QHBoxLayout(), QtWidgets.QVBoxLayout()
        lay.setContentsMargins(24, 10, 24, 10)
        row.setSpacing(16)
        self.badge, self.words, self.note = QtWidgets.QLabel(alignment=Qt.AlignCenter), QtWidgets.QLabel(objectName="words"), QtWidgets.QLabel()
        for w in (self.words, self.note):
            w.setTextFormat(Qt.PlainText)
            w.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)     # 긴 문장이 창을 넓히지 않게
            words.addWidget(w)
        self.badge.setMinimumWidth(110)
        self.sound = SpectrumView()
        self.sound.setMinimumHeight(0)
        self.sound.setFixedSize(150, 46)
        self.talk = QtWidgets.QPushButton("말하기", clicked=lambda: self.listen.emit(self.state != "listening"))
        self.more = QtWidgets.QPushButton("지난 말", clicked=lambda: self.past.setVisible(self.past.isHidden()))
        self.stop = QtWidgets.QPushButton("로봇 정지", objectName="halt", clicked=lambda: self.halt.emit())
        self.talk.setMinimumWidth(110)
        for b in (self.talk, self.more, self.stop):
            b.setFocusPolicy(Qt.NoFocus)                  # 잘못 누른 스페이스가 버튼을 누르지 않게
        row.addWidget(self.badge, 0, Qt.AlignVCenter)
        row.addWidget(self.sound)
        row.addLayout(words, 1)
        row.addWidget(self.talk)
        row.addWidget(self.more)
        row.addWidget(self.stop)
        self.past = QtWidgets.QTextEdit(readOnly=True, focusPolicy=Qt.NoFocus)
        self.past.document().setMaximumBlockCount(100)
        self.past.setFixedHeight(150)
        self.past.hide()
        lay.addLayout(row)
        lay.addWidget(self.past)
        try:
            for r in self.history.load():
                self.add(r)
        except OSError as e:
            self.said(f"지난 기록을 읽지 못했습니다: {e}")
        self.show_state("")
        self.timer = QtCore.QTimer(self, interval=1000, timeout=self.check)
        self.timer.start()

    def check(self):
        """음성 노드가 꺼졌는지"""
        if self.state and time.monotonic() - self.seen > LOST_S:
            self.live = False
            self.sound.set_sound([])
            self.show_state("")

    def show_state(self, state):
        self.state = state
        name, hint, color = STATES.get(state, (state, "", GRAY))
        badge(self.badge, "음성 꺼짐" if not state else name, color)
        self.talk.setText("멈추기" if state == "listening" else "말하기")
        self.talk.setEnabled(state in ("waiting", "listening"))
        self.show_last(hint)

    def show_last(self, hint=None):
        text, result, color = self.last
        self.hint = self.hint if hint is None else hint
        fresh = self.state == "waiting" and text
        self.put(text or "아직 말한 문장이 없습니다", result if fresh else self.hint, color if fresh else "", not text)

    def put(self, text, note, color="", draft=False):
        self.words.setText(text)
        self.words.setStyleSheet(f"color: {GRAY};" if draft else "")
        self.note.setText(note)
        self.note.setStyleSheet(f"color: {color or GRAY};")

    def said(self, text):
        """부탁의 결과나 잘못된 것"""
        self.note.setText(text)
        self.note.setStyleSheet("color: #ffb454;")

    # ------------------------------------------------------------ 소식 ---
    def on_status(self, m):
        self.seen = time.monotonic()
        if m.state != self.state:
            self.show_state(m.state)
        self.sound.set_sound(list(m.bars))
        if m.live_text:
            self.live = True
            self.put(m.live_text, "말하는 중 · 임시 글자", draft=True)
        elif self.live and not m.speaking and m.state != "working":     # 문장이 되지 못한 잡음
            self.live = False
            self.show_last()

    def on_sentence(self, m):
        if m.status == "writing":
            text = self.words.text() if self.live else "받아 적는 중…"
            self.current, self.live = m.id, False
            self.put(text, "정확한 문장으로 바꾸는 중", draft=True)
            return
        record = to_record(m)
        self.add(record)
        text, color = result_text(record)
        self.last = record["text"] or "(인식된 문장 없음)", text, color
        if m.id >= self.current and not self.live:                      # 이미 다음 말을 하고 있으면 기록에만 넣는다
            self.current = m.id
            self.put(self.last[0], text, color)
        try:
            if self.writes():
                self.history.add(record)
        except OSError as e:
            self.said(f"기록을 저장하지 못했습니다: {e}")

    def add(self, r):
        when, (text, color) = datetime.fromisoformat(r["time"]), result_text(r)
        self.past.append(f"<span style='color:#6b7490'>{when:%m/%d %H:%M:%S}</span> &nbsp; {html.escape(r['text'] or '(인식된 문장 없음)')} &nbsp; "
                         f"<span style='color:{color}'>{html.escape(text)}</span>")
