"""앱 오른쪽 아래의 말 안내: 지금 할 수 있는 말과 하는 일을 보여 준다."""

from __future__ import annotations

import html

from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt

from .voice_words import guide

STYLE = """
QFrame#guide { background: #1c222e; border: 1px solid #3a4458; border-radius: 12px; }
QFrame#guide QLabel { background: transparent; color: #c3ccdb; font-size: 16px; }
QFrame#guide QLabel#name { color: #a9b4c8; font-size: 14px; font-weight: 700; }
QFrame#guide QLabel#state { color: #f0f4fa; font-size: 20px; font-weight: 700; }
QFrame#guide QLabel#more { color: #facc15; font-size: 14px; }
"""


class VoiceGuide(QtWidgets.QFrame):
    def __init__(self):
        super().__init__(objectName="guide")
        self.setStyleSheet(STYLE)
        self.now = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(6)
        self.state, self.words, self.more = QtWidgets.QLabel(objectName="state"), QtWidgets.QLabel(), QtWidgets.QLabel(objectName="more")
        self.words.setTextFormat(Qt.RichText)
        for w in (QtWidgets.QLabel("지금 할 수 있는 말", objectName="name"), self.state, self.words, self.more):
            w.setWordWrap(True)
            lay.addWidget(w)

    def show_state(self, *state, **more):
        """voice_words.guide의 인자를 그대로 받는다."""
        now = title, words, note = guide(*state, **more)
        if now == self.now:
            return
        self.now = now
        self.state.setText(title)
        self.words.setText("<table cellspacing='0' cellpadding='3'>" + "".join(
            f"<tr><td style='color:#40e0ff; font-weight:700;'>“{html.escape(w)}”&nbsp;&nbsp;</td><td>{html.escape(what)}</td></tr>" for w, what in words) + "</table>")
        self.more.setText(note)
        self.words.setVisible(bool(words))
        self.more.setVisible(bool(note))
