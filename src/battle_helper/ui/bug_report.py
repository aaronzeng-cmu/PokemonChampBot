"""Small, explicit bug-report form; it never gathers logs or diagnostics."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from ..hosted import MAX_BUG_REPORT_CHARS


class BugReportTab(QWidget):
    submitRequested = Signal(str)

    def __init__(self, *, server_configured: bool, parent=None):
        super().__init__(parent)
        self.server_configured = server_configured
        self.busy = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 10, 8, 10)
        heading = QLabel("Report a bug")
        layout.addWidget(heading)
        note = QLabel("Only the text you enter is sent. No recording or diagnostics are attached.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.message = QPlainTextEdit()
        self.message.setPlaceholderText("What happened? What did you expect instead?")
        self.message.setMaximumHeight(150)
        self.message.textChanged.connect(self._update_button)
        layout.addWidget(self.message)
        self.send = QPushButton("Send bug report")
        self.send.clicked.connect(self._submit)
        layout.addWidget(self.send)
        self.status = QLabel("" if server_configured else "Bug reports need a configured server.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._update_button()

    def _update_button(self):
        count = len(self.message.toPlainText().strip())
        self.send.setEnabled(self.server_configured and not self.busy and 10 <= count <= MAX_BUG_REPORT_CHARS)

    def _submit(self):
        if not self.send.isEnabled():
            return
        self.busy = True
        self.status.setText("Sending…")
        self._update_button()
        self.submitRequested.emit(self.message.toPlainText())

    def complete(self, *, receipt: str = "", error: str = ""):
        self.busy = False
        if receipt:
            self.message.clear()
            self.status.setText("Bug report sent. Thank you.")
        else:
            self.status.setText(error or "Bug report could not be sent. Try again later.")
        self._update_button()
