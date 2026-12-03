"""MANAS AUTOMATIONS WildModel AI Studios — application entry point."""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from bootstrap import ai_pack_installed, attach_ml_site_packages
from pipeline import INatClient
from project import WORKSPACE_DIR, Manifest, Paths, reset_workspace
from ui.main_window import MainWindow
from ui.pages.crop import CropPage
from ui.pages.fetch import FetchPage
from ui.pages.infer import InferPage
from ui.pages.train import TrainPage
from ui.setup_dialog import FirstRunDialog
from ui.theme import PALETTE, apply_theme
from ui.widgets import PawMark
from ui.workers import TaskManager

STEPS = [
    ("Fetch", "Build the record"),
    ("Crop", "Isolate subjects"),
    ("Train", "Fit the classifier"),
    ("Infer", "Run the model"),
]


def build_pages(paths: Paths, manifest: Manifest, client, runner) -> list[QWidget]:
    return [
        FetchPage(paths, manifest, client, runner),
        CropPage(paths, manifest, runner),
        TrainPage(paths, manifest, runner),
        InferPage(paths, manifest, runner),
    ]


def window_icon() -> QIcon:
    pixmap = QPixmap(128, 128)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(QColor(PALETTE["bg_mid"]))
    painter.setPen(Qt.NoPen)
    painter.drawRoundedRect(0, 0, 128, 128, 30, 30)
    mark = PawMark(96)
    mark.render(painter, QPoint(16, 16))
    painter.end()
    return QIcon(pixmap)


def _reset_workspace(window, paths, client, runner, connect_pages) -> None:
    if runner.busy:
        QMessageBox.warning(
            window,
            "A task is running",
            "Wait for the current task to finish, or cancel it, before resetting "
            "the workspace.",
        )
        return
    answer = QMessageBox.question(
        window,
        "Reset this workspace?",
        "This deletes downloaded photos, crops, the dataset, trained runs and "
        "exports. It cannot be undone. Continue?",
        QMessageBox.Yes | QMessageBox.No,
        QMessageBox.No,
    )
    if answer != QMessageBox.Yes:
        return
    for page in window.pages:
        if hasattr(page, "stop_watch"):
            page.stop_watch()
    reset_workspace(paths)
    manifest = window.manifest
    manifest.data.clear()
    manifest.data["version"] = 1
    manifest.save()
    pages = build_pages(paths, manifest, client, runner)
    window.replace_pages(pages)
    connect_pages(pages)
    window.refresh_stats()
    window.set_status("Ready", "idle")
    window.append_log("INFO", "Workspace reset. Choose a new region to begin.")


def open_ai_setup_dialog(window: MainWindow, runner: TaskManager) -> None:
    dialog = FirstRunDialog(runner=runner, parent=window)
    dialog.aiPackInstalled.connect(
        lambda: (
            hasattr(window.stack.currentWidget(), "refresh")
            and window.stack.currentWidget().refresh()
        )
    )
    dialog.exec()


def create_window() -> MainWindow:
    attach_ml_site_packages()
    paths = Paths(WORKSPACE_DIR).ensure()
    manifest = Manifest.load(paths.manifest_path)
    client = INatClient()
    runner = TaskManager()
    pages = build_pages(paths, manifest, client, runner)
    window = MainWindow(pages, STEPS, paths, manifest, runner)
    runner.log.connect(window.append_log)
    window.installAiRequested.connect(lambda: open_ai_setup_dialog(window, runner))

    def connect_pages(active_pages) -> None:
        fetch, crop, train, infer = active_pages
        fetch.resetRequested.connect(
            lambda: _reset_workspace(window, paths, client, runner, connect_pages)
        )
        crop.installAiRequested.connect(lambda: open_ai_setup_dialog(window, runner))
        train.installAiRequested.connect(lambda: open_ai_setup_dialog(window, runner))
        train.modelReady.connect(infer.set_model)
        train.modelReady.connect(lambda _path: window.show_page(3))

    connect_pages(pages)
    return window


def _maybe_run_first_setup(app: QApplication, window: MainWindow, runner: TaskManager, skip: bool) -> None:
    if skip or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    settings = QSettings("MANAS AUTOMATIONS", "WildModelAIStudios")
    if settings.value("setup/completed", False, bool):
        return
    if ai_pack_installed():
        settings.setValue("setup/completed", True)
        return
    open_ai_setup_dialog(window, runner)
    settings.setValue("setup/completed", True)


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv if argv is None else argv)
    skip_setup = "--skip-setup" in arguments
    qt_args = [arg for arg in arguments if arg != "--skip-setup"]

    attach_ml_site_packages()
    app = QApplication.instance() or QApplication(qt_args)
    app.setApplicationName("MANAS AUTOMATIONS WildModel AI Studios")
    app.setApplicationDisplayName("MANAS AUTOMATIONS — WildModel AI Studios")
    app.setOrganizationName("MANAS AUTOMATIONS")
    app.setWindowIcon(window_icon())
    apply_theme(app)

    window = create_window()
    window.restore_settings()
    window.show()
    _maybe_run_first_setup(app, window, window.runner, skip=skip_setup)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
