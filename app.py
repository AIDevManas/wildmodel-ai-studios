"""MANASAIDEV Wildlife Studio — application entry point."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

from project import WORKSPACE_DIR, Manifest, Paths
from ui.main_window import MainWindow
from ui.theme import PALETTE, apply_theme
from ui.widgets import GlassCard, PawMark, StatusPill, _font
from ui.workers import TaskManager

STEPS = [
    ("Fetch", "Build the record"),
    ("Crop", "Isolate subjects"),
    ("Train", "Fit the classifier"),
    ("Infer", "Run the model"),
]

PAGES = [
    (
        1,
        "Fetch a regional record",
        "Search an iNaturalist place, preview the species that live there, and "
        "download one licensed photo per observation.",
        "Region, species list and photo credits will appear here.",
    ),
    (
        2,
        "Crop the animal out",
        "Run the best available detector over every photo, keep the strongest "
        "subject, and label whole-frame fallbacks honestly.",
        "Detector choice, crop summary and the contact sheet will appear here.",
    ),
    (
        3,
        "Fit the classifier",
        "Balance the crops into a deterministic train/validation split, then "
        "fine-tune YOLO11-cls without overwriting an earlier run.",
        "Training controls, epoch loss and accuracy curves will appear here.",
    ),
    (
        4,
        "Score new footage",
        "Classify an image, a folder or a video — optionally inside a drawn "
        "region of interest — and export annotated frames with a CSV.",
        "Preview, ROI editor and results table will appear here.",
    ),
]


class PlaceholderPage(QWidget):
    """Temporary station body until the real page lands."""

    def __init__(self, number: int, title: str, body: str, detail: str, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 24)
        layout.setSpacing(14)

        card = GlassCard(padding=28)
        layout.addWidget(card, 1)

        eyebrow = QLabel(f"STATION {number:02d}")
        eyebrow.setFont(_font(9, QFont.DemiBold, 1.4))
        eyebrow.setStyleSheet(f"color: {PALETTE['muted']};")
        card.body.addWidget(eyebrow)

        heading = QLabel(title)
        heading.setFont(_font(24, QFont.DemiBold))
        heading.setStyleSheet(f"color: {PALETTE['text']};")
        heading.setWordWrap(True)
        card.body.addWidget(heading)

        copy = QLabel(body)
        copy.setWordWrap(True)
        copy.setMaximumWidth(620)
        copy.setFont(_font(13))
        copy.setStyleSheet(f"color: {PALETTE['muted']};")
        card.body.addWidget(copy)

        card.body.addSpacing(6)
        soon = StatusPill("Wiring next", "busy")
        card.body.addWidget(soon, 0, Qt.AlignLeft)

        card.body.addStretch(1)
        note = QLabel(detail)
        note.setWordWrap(True)
        note.setFont(_font(12))
        note.setStyleSheet(f"color: {PALETTE['muted']};")
        card.body.addWidget(note)


def build_pages() -> list[QWidget]:
    return [PlaceholderPage(*spec) for spec in PAGES]


def window_icon() -> QIcon:
    pixmap = QPixmap(128, 128)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(QColor(PALETTE["bg_mid"]))
    painter.setPen(Qt.NoPen)
    painter.drawRoundedRect(0, 0, 128, 128, 30, 30)
    mark = PawMark(96)
    mark.render(painter, QPixmap(96, 96).rect().topLeft())
    painter.end()
    return QIcon(pixmap)


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv if argv is None else argv)
    app = QApplication.instance() or QApplication(arguments)
    app.setApplicationName("MANASAIDEV Wildlife Studio")
    app.setApplicationDisplayName("MANASAIDEV — Wildlife Studio")
    app.setOrganizationName("MANASAIDEV")
    app.setWindowIcon(window_icon())
    apply_theme(app)

    paths = Paths(WORKSPACE_DIR).ensure()
    manifest = Manifest.load(paths.manifest_path)
    runner = TaskManager()
    window = MainWindow(build_pages(), STEPS, paths, manifest, runner)
    window.restore_settings()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
