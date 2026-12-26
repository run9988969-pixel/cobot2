"""카테고리별 색상 태그·필터·자동 스크롤을 지원하는 구조화 로그 콘솔 패널."""

from __future__ import annotations

import queue
import tkinter as tk
from tkinter import ttk
from typing import Dict, List, Tuple

from .ros_bridge import HmiRosBridge


LOG_TAG_STYLES: Dict[str, str] = {
    "PHASE": "#66d9e8",
    "PERCEPT": "#74c0fc",
    "MANUAL": "#d0bfff",
    "FORCE": "#ffa94d",
    "BUTTON": "#a9e34b",
    "OK": "#69db7c",
    "WARN": "#ffd43b",
    "ERROR": "#ff6b6b",
    "INFO": "#ced4da",
}


class StructuredLogPanel(ttk.LabelFrame):
    """심각도/모듈별 색상 강조 및 필터링이 가능한 디버그 로그 콘솔."""

    def __init__(self, parent, bridge: HmiRosBridge) -> None:
        super().__init__(parent, text="구조화 실행 · 센서 · 수동 제어 로그", padding=6)
        self.bridge = bridge
        self._history: List[Tuple[str, str]] = []
        self._max_lines = 400

        ctrl = ttk.Frame(self)
        ctrl.pack(fill="x", pady=(0, 4))

        self.filter_vars: Dict[str, tk.BooleanVar] = {}
        for cat in ("PHASE", "PERCEPT", "MANUAL", "FORCE", "BUTTON", "WARN", "ERROR"):
            var = tk.BooleanVar(value=True)
            self.filter_vars[cat] = var
            ttk.Checkbutton(ctrl, text=cat, variable=var, command=self._rerender).pack(side="left", padx=2)

        self.auto_scroll = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="자동스크롤", variable=self.auto_scroll).pack(side="right", padx=3)
        ttk.Button(ctrl, text="지우기", width=6, command=self._clear).pack(side="right", padx=2)

        text_frame = ttk.Frame(self)
        text_frame.pack(fill="both", expand=True)

        self.text = tk.Text(
            text_frame,
            height=9,
            bg="#121418",
            fg="#dee2e6",
            insertbackground="#ffffff",
            font=("Monospace", 9),
            state="disabled",
            wrap="word",
        )
        sb = ttk.Scrollbar(text_frame, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        self.text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        for tag, color in LOG_TAG_STYLES.items():
            self.text.tag_configure(tag, foreground=color)

    def _is_visible(self, cat: str) -> bool:
        if cat in self.filter_vars:
            return bool(self.filter_vars[cat].get())
        return True  # INFO, OK 등은 항상 표시

    def _append_line(self, cat: str, line: str) -> None:
        tag = cat if cat in LOG_TAG_STYLES else "INFO"
        self.text.configure(state="normal")
        self.text.insert("end", f"[{cat:7s}] {line}\n", tag)
        if self.auto_scroll.get():
            self.text.see("end")
        self.text.configure(state="disabled")

    def _rerender(self) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        for cat, line in self._history:
            if self._is_visible(cat):
                tag = cat if cat in LOG_TAG_STYLES else "INFO"
                self.text.insert("end", f"[{cat:7s}] {line}\n", tag)
        if self.auto_scroll.get():
            self.text.see("end")
        self.text.configure(state="disabled")

    def _clear(self) -> None:
        self._history.clear()
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def refresh(self) -> None:
        appended = False
        while True:
            try:
                cat, line = self.bridge.log_q.get_nowait()
            except queue.Empty:
                break
            self._history.append((cat, line))
            if len(self._history) > self._max_lines:
                self._history = self._history[-self._max_lines:]
            if self._is_visible(cat):
                self._append_line(cat, line)
                appended = True
        _ = appended
