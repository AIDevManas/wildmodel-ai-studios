"""First-run setup and optional AI Pack (YOLO11 + PyTorch) auto-installer."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from bootstrap import ai_pack_installed, install_ai_pack
from ui.controls import ToggleSwitch
from ui.theme import PALETTE
from ui.widgets import Backdrop, Banner, GlassCard, LogConsole, PawMark, StatusPill, _font
from ui.workers import TaskManager


class FirstRunDialog(QDialog):
    aiPackInstalled = Signal()

    def __init__(
        self,
        runner: TaskManager | None = None,
        install_fn=install_ai_pack,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("WildModel AI Studios — First-Run Setup")
        self.setModal(True)
        self.setMinimumSize(620, 480)
        self.resize(660, 520)
        self._runner = runner or TaskManager(self)
        self._install_fn = install_fn
        self._installing = False

        self._build()
        self._runner.progress.connect(self._on_progress)
        self._runner.log.connect(self._on_log)
        self._runner.finished.connect(self._on_finished)
        self._runner.failed.connect(self._on_failed)
        self._refresh_status()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        backdrop = Backdrop()
        root.addWidget(backdrop)

        outer = QVBoxLayout(backdrop)
        outer.setContentsMargins(24, 22, 24, 22)
        outer.setSpacing(14)

        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(PawMark(38))
        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title = QLabel("First-Run Environment Setup")
        title.setFont(_font(18, QFont.DemiBold))
        title.setStyleSheet(f"color: {PALETTE['text']};")
        sub = QLabel("MANAS AUTOMATIONS · WildModel AI Studios")
        sub.setFont(_font(11))
        sub.setStyleSheet(f"color: {PALETTE['muted']};")
        title_col.addWidget(title)
        title_col.addWidget(sub)
        head.addLayout(title_col, 1)
        self.status_pill = StatusPill("Checking", "idle")
        head.addWidget(self.status_pill)
        outer.addLayout(head)

        card = GlassCard(padding=18)
        card.body.setSpacing(12)

        core_row = QHBoxLayout()
        core_row.setSpacing(8)
        core_title = QLabel("Core Studio (GUI, iNaturalist, OpenCV, Dataset Split)")
        core_title.setFont(_font(13, QFont.DemiBold))
        core_title.setStyleSheet(f"color: {PALETTE['text']};")
        self.core_pill = StatusPill("Ready", "ok")
        core_row.addWidget(core_title, 1)
        core_row.addWidget(self.core_pill)
        card.body.addLayout(core_row)

        ai_row = QHBoxLayout()
        ai_row.setSpacing(8)
        ai_col = QVBoxLayout()
        ai_col.setSpacing(2)
        ai_title = QLabel("AI Pack (YOLO11 + PyTorch)")
        ai_title.setFont(_font(13, QFont.DemiBold))
        ai_title.setStyleSheet(f"color: {PALETTE['text']};")
        ai_hint = QLabel(
            "Enables automatic animal cropping, classifier training, and inference (~1.5–2.5 GB)."
        )
        ai_hint.setWordWrap(True)
        ai_hint.setFont(_font(11))
        ai_hint.setStyleSheet(f"color: {PALETTE['muted']};")
        ai_col.addWidget(ai_title)
        ai_col.addWidget(ai_hint)
        self.ai_pill = StatusPill("Not installed", "warn")
        ai_row.addLayout(ai_col, 1)
        ai_row.addWidget(self.ai_pill, 0, Qt.AlignTop)
        card.body.addLayout(ai_row)

        mega_row = QHBoxLayout()
        mega_row.setSpacing(8)
        mega_label = QLabel("Also include MegaDetector (pytorchwildlife)")
        mega_label.setFont(_font(12))
        mega_label.setStyleSheet(f"color: {PALETTE['muted']};")
        self.mega_toggle = ToggleSwitch()
        self.mega_toggle.setAccessibleName("Include MegaDetector")
        mega_row.addWidget(mega_label, 1)
        mega_row.addWidget(self.mega_toggle)
        card.body.addLayout(mega_row)

        self.banner = Banner("", "warning")
        self.banner.hide()
        card.body.addWidget(self.banner)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        card.body.addWidget(self.progress)

        self.console = LogConsole()
        self.console.setMinimumHeight(130)
        card.body.addWidget(self.console, 1)
        outer.addWidget(card, 1)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.skip_button = QPushButton("Continue in Light Mode")
        self.skip_button.clicked.connect(self.accept)
        actions.addWidget(self.skip_button)

        actions.addStretch(1)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("ghost")
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self._cancel)
        actions.addWidget(self.cancel_button)

        self.install_button = QPushButton("Install AI Pack")
        self.install_button.setObjectName("primary")
        self.install_button.setMinimumWidth(180)
        self.install_button.clicked.connect(self._start_install)
        actions.addWidget(self.install_button)
        outer.addLayout(actions)

    def _refresh_status(self) -> None:
        installed = ai_pack_installed()
        if installed:
            self.ai_pill.set_status("Installed", "ok")
            self.status_pill.set_status("Ready", "ok")
            self.install_button.setText("Reinstall / Update AI Pack")
            self.skip_button.setText("Launch Studio")
        else:
            self.ai_pill.set_status("Optional", "warn")
            self.status_pill.set_status("Setup", "idle")
            self.install_button.setText("Install AI Pack")
            self.skip_button.setText("Skip for now")

    def _start_install(self) -> None:
        if self._installing or self._runner.busy:
            return
        include_mega = self.mega_toggle.isChecked()
        self._installing = True
        self.banner.hide()
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_button.show()
        self.cancel_button.setEnabled(True)
        self.install_button.setEnabled(False)
        self.skip_button.setEnabled(False)
        self.mega_toggle.setEnabled(False)
        self.status_pill.set_status("Installing", "busy")

        def job(ctx):
            return self._install_fn(
                progress=ctx.progress,
                log=ctx.log,
                cancelled=ctx.cancelled,
                include_megadetector=include_mega,
            )

        if not self._runner.start("setup:ai", job):
            self._reset_ui()

    def _cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self.console.append("WARN", "Cancelling installation…")
        self._runner.cancel()

    def _reset_ui(self) -> None:
        self._installing = False
        self.cancel_button.hide()
        self.install_button.setEnabled(True)
        self.skip_button.setEnabled(True)
        self.mega_toggle.setEnabled(True)

    def _on_progress(self, key: str, percent: int, message: str) -> None:
        if key != "setup:ai":
            return
        self.progress.setValue(max(0, min(100, int(percent))))
        self.status_pill.set_status(f"Installing {percent}%", "busy")

    def _on_log(self, level: str, message: str) -> None:
        if self._installing:
            self.console.append(level, message)

    def _on_finished(self, key: str, result) -> None:
        if key != "setup:ai":
            return
        self._reset_ui()
        self.progress.setValue(100)
        self.banner.set_message("AI Pack installed. All four studio stations are ready.", "success")
        self.banner.show()
        self._refresh_status()
        self.aiPackInstalled.emit()

    def _on_failed(self, key: str, message: str, detail: str) -> None:
        if key != "setup:ai":
            return
        self._reset_ui()
        self.progress.hide()
        self.status_pill.set_status("Needs attention", "error")
        self.banner.set_message(message, "danger")
        self.banner.show()
        self.console.append("ERROR", message)
