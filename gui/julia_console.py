"""Interactive Julia Console dock widget backed by the shared Julia worker.

Evaluates code off the GUI thread via ``JuliaEngineClient.eval``. Because the
shared Julia worker is protected by a single lock, solver calls wait while a
console command is executing. If forward-dynamics playback is running when a
command is submitted, playback is paused for the duration of the command and
resumed afterwards.
"""

from __future__ import annotations

from typing import Callable, List, Optional

from PySide6.QtCore import QEvent, QSettings, Qt, QThread, Signal
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.kinematics.backends.julia_client import get_shared_julia_client

CONSOLE_BANNER = (
    "Julia Engine Console (connected to the live solver worker)\n"
    "WARNING: Code executes inside the live engine process in Main — "
    "mutating state can affect active solver sessions. Solver calls wait on the "
    "shared worker lock while a console command runs.\n"
    "Available bindings: sessions, dyn_sessions, Engine, Dynamics, Quat, "
    "Constraints, ForceElements\n"
    "Keys: Enter = run | Shift+Enter = newline | Up/Down = history | Ctrl+L = clear\n"
    "------------------------------------------------------------------------"
)

MAX_HISTORY = 200
SETTINGS_ORG = "MBD-PreProcessor"
SETTINGS_APP = "MBD-PreProcessor"
HISTORY_KEY = "julia_console/history"


class _JuliaEvalWorker(QThread):
    finished_eval = Signal(dict)
    failed_eval = Signal(str)

    def __init__(self, code: str, client=None, parent=None):
        super().__init__(parent)
        self.code = code
        self.client = client

    def run(self):
        try:
            client = self.client if self.client is not None else get_shared_julia_client()
            res = client.eval(self.code)
            self.finished_eval.emit(res)
        except Exception as exc:
            self.failed_eval.emit(str(exc))


class _ConsoleInputEdit(QPlainTextEdit):
    """Multi-line input box: Enter runs, Shift+Enter inserts newline, Up/Down cycles history."""

    submit_requested = Signal(str)
    clear_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._history: List[str] = []
        self._history_index: int = 0
        self._draft: str = ""
        self._busy: bool = False
        self.setPlaceholderText("Enter Julia expression (Enter to run, Shift+Enter for newline)...")
        self.setFixedHeight(64)

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)

    def set_history(self, items: List[str]) -> None:
        self._history = list(items[-MAX_HISTORY:])
        self._history_index = len(self._history)

    def history(self) -> List[str]:
        return list(self._history)

    def record_history(self, code: str) -> None:
        text = code.strip()
        if not text:
            return
        if not self._history or self._history[-1] != text:
            self._history.append(text)
            if len(self._history) > MAX_HISTORY:
                self._history = self._history[-MAX_HISTORY:]
        self._history_index = len(self._history)
        self._draft = ""

    def event(self, ev):
        if ev.type() == QEvent.ShortcutOverride:
            key = ev.key()
            mods = ev.modifiers()
            if key == Qt.Key_Space:
                ev.accept()
                return True
            if key == Qt.Key_L and (mods & Qt.ControlModifier):
                ev.accept()
                return True
        return super().event(ev)

    def keyPressEvent(self, ev):
        key = ev.key()
        mods = ev.modifiers()

        if key == Qt.Key_L and (mods & Qt.ControlModifier):
            self.clear_requested.emit()
            ev.accept()
            return

        if key in (Qt.Key_Return, Qt.Key_Enter):
            if mods & Qt.ShiftModifier:
                super().keyPressEvent(ev)
                return
            ev.accept()
            if not self._busy:
                code = self.toPlainText()
                if code.strip():
                    self.submit_requested.emit(code)
            return

        if key == Qt.Key_Up and not (mods & (Qt.ShiftModifier | Qt.ControlModifier)):
            cursor = self.textCursor()
            if cursor.blockNumber() == 0 and self._history:
                if self._history_index == len(self._history):
                    self._draft = self.toPlainText()
                if self._history_index > 0:
                    self._history_index -= 1
                    self.setPlainText(self._history[self._history_index])
                    self.moveCursor(QTextCursor.End)
                ev.accept()
                return

        if key == Qt.Key_Down and not (mods & (Qt.ShiftModifier | Qt.ControlModifier)):
            cursor = self.textCursor()
            if cursor.blockNumber() == self.blockCount() - 1 and self._history:
                if self._history_index < len(self._history):
                    self._history_index += 1
                    if self._history_index == len(self._history):
                        self.setPlainText(self._draft)
                    else:
                        self.setPlainText(self._history[self._history_index])
                    self.moveCursor(QTextCursor.End)
                ev.accept()
                return

        super().keyPressEvent(ev)


class JuliaConsoleDock(QDockWidget):
    """Bottom dock widget providing an interactive REPL to the live Julia worker."""

    eval_completed = Signal(dict)

    def __init__(
        self,
        parent=None,
        *,
        client=None,
        pause_simulation: Optional[Callable[[], bool]] = None,
        resume_simulation: Optional[Callable[[], None]] = None,
    ):
        super().__init__("Julia Console", parent)
        self.setObjectName("juliaConsoleDock")
        self.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.TopDockWidgetArea)
        self._client = client
        self._pause_simulation = pause_simulation
        self._resume_simulation = resume_simulation
        self._banner_shown = False
        self._worker: Optional[_JuliaEvalWorker] = None
        self._resume_after_eval = False

        container = QWidget(self)
        self.setWidget(container)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        mono = QFont("Monospace")
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSize(9)

        self.output_view = QPlainTextEdit()
        self.output_view.setReadOnly(True)
        self.output_view.setFont(mono)
        self.output_view.setMaximumBlockCount(10000)
        layout.addWidget(self.output_view, 1)

        input_row = QHBoxLayout()
        prompt_label = QLabel("julia>")
        prompt_label.setFont(mono)
        prompt_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        input_row.addWidget(prompt_label)

        self.input_edit = _ConsoleInputEdit()
        self.input_edit.setFont(mono)
        input_row.addWidget(self.input_edit, 1)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(4)
        self.run_button = QPushButton("Run")
        self.clear_button = QPushButton("Clear")
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: gray; font-size: 9pt;")
        btn_col.addWidget(self.run_button)
        btn_col.addWidget(self.clear_button)
        btn_col.addWidget(self.status_label)
        btn_col.addStretch()
        input_row.addLayout(btn_col)
        layout.addLayout(input_row)

        self.input_edit.submit_requested.connect(self.run_code)
        self.input_edit.clear_requested.connect(self.clear_output)
        self.run_button.clicked.connect(self._on_run_clicked)
        self.clear_button.clicked.connect(self.clear_output)
        self.visibilityChanged.connect(self._on_visibility_changed)

        self._load_history()

    @property
    def is_busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _settings(self) -> QSettings:
        return QSettings(SETTINGS_ORG, SETTINGS_APP)

    def _load_history(self) -> None:
        raw = self._settings().value(HISTORY_KEY, [])
        if isinstance(raw, str):
            items = [raw] if raw else []
        elif isinstance(raw, (list, tuple)):
            items = [str(x) for x in raw if str(x).strip()]
        else:
            items = []
        self.input_edit.set_history(items)

    def save_history(self) -> None:
        self._settings().setValue(HISTORY_KEY, self.input_edit.history()[-MAX_HISTORY:])

    def _on_visibility_changed(self, visible: bool) -> None:
        if visible:
            if not self._banner_shown:
                self._banner_shown = True
                self.output_view.appendPlainText(CONSOLE_BANNER)
            self.input_edit.setFocus()

    def _on_run_clicked(self) -> None:
        code = self.input_edit.toPlainText()
        if code.strip():
            self.run_code(code)

    def clear_output(self) -> None:
        self.output_view.clear()

    def _set_busy(self, busy: bool) -> None:
        self.input_edit.set_busy(busy)
        self.run_button.setEnabled(not busy)
        self.status_label.setText("Busy..." if busy else "Ready")
        self.status_label.setStyleSheet(
            "color: #d97706; font-weight: bold; font-size: 9pt;"
            if busy
            else "color: gray; font-size: 9pt;"
        )

    def run_code(self, code: str) -> bool:
        if self.is_busy:
            return False
        text = str(code)
        if not text.strip():
            return False

        self.input_edit.record_history(text)
        self.save_history()
        self.input_edit.clear()

        lines = text.splitlines() or [""]
        formatted = "\n".join(
            [f"julia> {lines[0]}"] + [f"       {ln}" for ln in lines[1:]]
        )
        self.output_view.appendPlainText(formatted)

        self._resume_after_eval = False
        if self._pause_simulation is not None:
            try:
                self._resume_after_eval = bool(self._pause_simulation())
            except Exception:
                self._resume_after_eval = False

        self._set_busy(True)
        worker = _JuliaEvalWorker(text, client=self._client, parent=self)
        self._worker = worker
        worker.finished_eval.connect(self._on_eval_finished)
        worker.failed_eval.connect(self._on_eval_failed)
        worker.finished.connect(self._on_worker_done)
        worker.start()
        return True

    def _on_eval_finished(self, res: dict) -> None:
        out = res.get("output") or ""
        val = res.get("result") or ""
        err = res.get("error")
        if out:
            self.output_view.appendPlainText(out.rstrip("\n"))
        if err:
            self.output_view.appendPlainText(f"ERROR: {err}")
        elif val:
            self.output_view.appendPlainText(val)
        self.output_view.verticalScrollBar().setValue(
            self.output_view.verticalScrollBar().maximum()
        )
        self.eval_completed.emit(res)

    def _on_eval_failed(self, message: str) -> None:
        self.output_view.appendPlainText(f"WORKER ERROR: {message}")
        self.output_view.verticalScrollBar().setValue(
            self.output_view.verticalScrollBar().maximum()
        )
        self.eval_completed.emit({"output": "", "result": "", "error": message})

    def _on_worker_done(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        self._set_busy(False)
        resume = self._resume_after_eval
        self._resume_after_eval = False
        if resume and self._resume_simulation is not None:
            try:
                self._resume_simulation()
            except Exception:
                pass

    def shutdown(self) -> None:
        self.save_history()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(5000)
