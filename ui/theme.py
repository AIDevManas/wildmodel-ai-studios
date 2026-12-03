"""Glass theme tokens, bundled type and the application stylesheet."""

from __future__ import annotations

from pathlib import Path
from string import Template

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QGraphicsDropShadowEffect

from project import resource_dir

ASSET_DIR = resource_dir() / "assets"
FONT_PATH = ASSET_DIR / "fonts" / "Inter-Variable.ttf"

PALETTE = {
    "bg_top": "#07110D",
    "bg_mid": "#0B1A16",
    "bg_bottom": "#06100C",
    "text": "#ECF5F0",
    "muted": "#9DB3AA",
    "accent": "#46E3A0",
    "accent_hover": "#63EDB4",
    "accent_ink": "#062018",
    "amber": "#E5A84B",
    "danger": "#F07A6A",
    "surface": "#0E211B",
    "glass": "rgba(255, 255, 255, 6%)",
    "border": "rgba(255, 255, 255, 10%)",
}

RADIUS = {"card": 18, "control": 10, "small": 8}

TYPE = {
    "display": 30,
    "h1": 24,
    "h2": 18,
    "h3": 15,
    "body": 13,
    "small": 12,
    "micro": 10,
}

SPACING = 4
MOTION_MS = 180


def load_fonts() -> str:
    """Register the bundled variable Inter face and return its family."""
    if FONT_PATH.exists():
        font_id = QFontDatabase.addApplicationFont(str(FONT_PATH))
        families = QFontDatabase.applicationFontFamilies(font_id)
        if families:
            return families[0]
    return "Inter"


def shadow(widget, blur: int = 40, y: int = 12, alpha: int = 90):
    effect = QGraphicsDropShadowEffect(widget)
    effect.setBlurRadius(blur)
    effect.setOffset(0, y)
    effect.setColor(QColor(0, 0, 0, alpha))
    widget.setGraphicsEffect(effect)
    return effect


def svg_icon(name: str, color: str | None = None, size: int = 15) -> QIcon:
    """Render a bundled line SVG icon tinted to the requested colour."""
    path = ASSET_DIR / "icons" / f"{name}.svg"
    if not path.exists():
        return QIcon()
    renderer = QSvgRenderer(str(path))
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    renderer.render(painter, QRectF(0, 0, size * 2, size * 2))
    if color:
        painter.setCompositionMode(QPainter.CompositionMode_SourceIn)
        painter.fillRect(pixmap.rect(), QColor(color))
    painter.end()
    pixmap.setDevicePixelRatio(2.0)
    return QIcon(pixmap)


def build_stylesheet() -> str:
    icons = (ASSET_DIR / "icons").as_posix()
    values = dict(PALETTE)
    values.update(
        {
            "font": "Inter",
            "chevron_down": f"{icons}/chevron-down.svg",
            "chevron_up": f"{icons}/chevron-up.svg",
            "check": f"{icons}/check.svg",
            "radio_dot": f"{icons}/radio-dot.svg",
        }
    )
    return Template(_QSS).substitute(values)


def apply_theme(app) -> None:
    family = load_fonts()
    app.setStyle("Fusion")
    font = QFont(family)
    font.setPixelSize(TYPE["body"])
    app.setFont(font)

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(PALETTE["bg_top"]))
    palette.setColor(QPalette.WindowText, QColor(PALETTE["text"]))
    palette.setColor(QPalette.Base, QColor("#0A1713"))
    palette.setColor(QPalette.AlternateBase, QColor("#0C1B16"))
    palette.setColor(QPalette.Text, QColor(PALETTE["text"]))
    palette.setColor(QPalette.Button, QColor(PALETTE["surface"]))
    palette.setColor(QPalette.ButtonText, QColor(PALETTE["text"]))
    palette.setColor(QPalette.Highlight, QColor(PALETTE["accent"]))
    palette.setColor(QPalette.HighlightedText, QColor(PALETTE["accent_ink"]))
    palette.setColor(QPalette.ToolTipBase, QColor(PALETTE["surface"]))
    palette.setColor(QPalette.ToolTipText, QColor(PALETTE["text"]))
    palette.setColor(QPalette.PlaceholderText, QColor(157, 179, 170, 150))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor(157, 179, 170, 110))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(157, 179, 170, 110))
    app.setPalette(palette)

    app.setStyleSheet(build_stylesheet())


_QSS = """
* {
    outline: none;
}

QWidget {
    color: $text;
}

QWidget#page, QWidget#transparent, QWidget#backdrop {
    background: transparent;
}

QMainWindow, QDialog {
    background-color: $bg_top;
}

QLabel {
    background: transparent;
}

QLabel#h1 {
    font-size: 24px;
    font-weight: 600;
    color: $text;
}

QLabel#display {
    font-size: 30px;
    font-weight: 600;
    color: $text;
}

QLabel#h2 {
    font-size: 18px;
    font-weight: 600;
    color: $text;
}

QLabel#h3 {
    font-size: 15px;
    font-weight: 600;
    color: $text;
}

QLabel#body {
    font-size: 13px;
    color: rgba(236, 245, 240, 88%);
}

QLabel#caption {
    font-size: 12px;
    color: $muted;
}

QLabel#micro {
    font-size: 10px;
    font-weight: 600;
    color: $muted;
}

QLabel#value {
    font-size: 23px;
    font-weight: 600;
    color: $text;
}

QLabel#mono {
    font-family: "DejaVu Sans Mono";
    font-size: 12px;
    color: $muted;
}

QLabel#accent {
    color: $accent;
}

QLabel#valueChip {
    background-color: rgba(70, 227, 160, 12%);
    border: 1px solid rgba(70, 227, 160, 26%);
    border-radius: 8px;
    padding: 2px 8px;
    color: $text;
    font-size: 10px;
    font-weight: 600;
}

QLabel#danger {
    color: $danger;
}

QFrame#divider {
    background-color: $border;
    border: none;
    max-height: 1px;
    min-height: 1px;
}

QFrame#splitTrain {
    background-color: $accent;
    border: none;
    border-radius: 3px;
}

QFrame#splitVal {
    background-color: rgba(255, 255, 255, 26%);
    border: none;
    border-radius: 3px;
}

QLabel#annotatedPreview {
    background-color: rgba(0, 0, 0, 22%);
    border: 1px solid rgba(255, 255, 255, 8%);
    border-radius: 10px;
    color: $muted;
    font-size: 11px;
}

QPushButton {
    min-height: 38px;
    padding: 0 16px;
    border-radius: 10px;
    border: 1px solid $border;
    background-color: rgba(255, 255, 255, 4%);
    color: $text;
    font-weight: 500;
}

QPushButton:hover {
    background-color: rgba(255, 255, 255, 8%);
    border-color: rgba(70, 227, 160, 28%);
}

QPushButton:pressed {
    background-color: rgba(255, 255, 255, 3%);
}

QPushButton:focus {
    border-color: rgba(70, 227, 160, 50%);
}

QPushButton:disabled {
    color: rgba(157, 179, 170, 45%);
    background-color: rgba(255, 255, 255, 2%);
    border-color: rgba(255, 255, 255, 4%);
}

QPushButton#primary {
    background-color: $accent;
    border: 1px solid $accent;
    color: $accent_ink;
    font-weight: 600;
}

QPushButton#primary:hover {
    background-color: $accent_hover;
    border-color: $accent_hover;
}

QPushButton#primary:pressed {
    background-color: #39C88A;
    border-color: #39C88A;
}

QPushButton#primary:focus {
    border-color: rgba(236, 245, 240, 65%);
}

QPushButton#primary:disabled {
    background-color: rgba(70, 227, 160, 16%);
    border-color: rgba(70, 227, 160, 20%);
    color: rgba(236, 245, 240, 40%);
}

QPushButton#ghost {
    background: transparent;
    border: none;
    color: $muted;
    padding: 0 8px;
}

QPushButton#ghost:hover {
    background-color: rgba(255, 255, 255, 5%);
    color: $text;
}

QPushButton#ghost:checked {
    background-color: rgba(70, 227, 160, 14%);
    border: 1px solid rgba(70, 227, 160, 42%);
    color: $accent;
}

QPushButton#danger {
    color: $danger;
    border-color: rgba(240, 122, 106, 32%);
    background-color: rgba(240, 122, 106, 6%);
}

QPushButton#danger:hover {
    background-color: rgba(240, 122, 106, 12%);
    border-color: rgba(240, 122, 106, 55%);
}

QPushButton#link {
    background: transparent;
    border: none;
    color: $accent;
    padding: 0 2px;
    min-height: 22px;
    font-weight: 500;
}

QPushButton#link:hover {
    color: $accent_hover;
}

QPushButton[segment="true"] {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    min-height: 30px;
    padding: 0 6px;
    color: $muted;
    font-size: 11px;
    font-weight: 500;
}

QPushButton[segment="true"]:hover {
    background-color: rgba(255, 255, 255, 5%);
    color: $text;
}

QPushButton[segment="true"]:checked {
    background-color: rgba(70, 227, 160, 14%);
    border-color: rgba(70, 227, 160, 32%);
    color: $text;
}

QToolButton {
    border: 1px solid transparent;
    border-radius: 8px;
    background: transparent;
    color: $muted;
    padding: 4px;
}

QToolButton:hover {
    background-color: rgba(255, 255, 255, 7%);
    color: $text;
}

QLineEdit, QTextEdit, QPlainTextEdit,
QSpinBox, QDoubleSpinBox, QComboBox {
    min-height: 36px;
    padding: 0 11px;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 7%);
    background-color: rgba(0, 0, 0, 18%);
    color: $text;
    selection-background-color: rgba(70, 227, 160, 32%);
    selection-color: $text;
}

QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {
    border-color: rgba(255, 255, 255, 14%);
}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: rgba(70, 227, 160, 55%);
    background-color: rgba(0, 0, 0, 24%);
}

QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    color: rgba(157, 179, 170, 45%);
    background-color: rgba(0, 0, 0, 10%);
    border-color: rgba(255, 255, 255, 4%);
}

QLineEdit[invalid="true"] {
    border-color: rgba(240, 122, 106, 60%);
    background-color: rgba(240, 122, 106, 6%);
}

QComboBox {
    padding-right: 28px;
}

QComboBox::drop-down {
    width: 28px;
    border: none;
    background: transparent;
}

QComboBox::down-arrow {
    image: url($chevron_down);
    width: 12px;
    height: 12px;
}

QComboBox QAbstractItemView {
    background-color: $surface;
    border: 1px solid $border;
    border-radius: 10px;
    padding: 6px;
    selection-background-color: rgba(70, 227, 160, 14%);
    selection-color: $text;
    outline: none;
}

QComboBox QAbstractItemView::item {
    min-height: 30px;
    padding: 0 8px;
    border-radius: 6px;
}

QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 22px;
    border: none;
    border-left: 1px solid rgba(255, 255, 255, 7%);
    border-top-right-radius: 10px;
    background: transparent;
}

QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 22px;
    border: none;
    border-left: 1px solid rgba(255, 255, 255, 7%);
    border-bottom-right-radius: 10px;
    background: transparent;
}

QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: rgba(255, 255, 255, 6%);
}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url($chevron_up);
    width: 10px;
    height: 10px;
}

QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url($chevron_down);
    width: 10px;
    height: 10px;
}

QCheckBox, QRadioButton {
    spacing: 9px;
    color: $text;
    min-height: 24px;
}

QCheckBox::indicator, QRadioButton::indicator {
    width: 18px;
    height: 18px;
    border-radius: 5px;
    border: 1px solid rgba(255, 255, 255, 16%);
    background-color: rgba(0, 0, 0, 20%);
}

QRadioButton::indicator {
    border-radius: 9px;
}

QCheckBox::indicator:hover, QRadioButton::indicator:hover {
    border-color: rgba(70, 227, 160, 55%);
}

QCheckBox::indicator:checked {
    background-color: $accent;
    border-color: $accent;
    image: url($check);
}

QRadioButton::indicator:checked {
    background-color: $accent;
    border-color: $accent;
    image: url($radio_dot);
}

QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {
    border-color: rgba(255, 255, 255, 6%);
    background-color: rgba(255, 255, 255, 3%);
}

QCheckBox:disabled, QRadioButton:disabled {
    color: rgba(157, 179, 170, 45%);
}

QSlider {
    min-height: 28px;
}

QSlider::groove:horizontal {
    height: 4px;
    background-color: rgba(255, 255, 255, 10%);
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background-color: $accent;
    border-radius: 2px;
}

QSlider::add-page:horizontal {
    background-color: rgba(255, 255, 255, 8%);
    border-radius: 2px;
}

QSlider::sub-page:horizontal:disabled {
    background-color: rgba(157, 179, 170, 24%);
}

QSlider::add-page:horizontal:disabled {
    background-color: rgba(255, 255, 255, 5%);
}

QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
    border: 2px solid $accent;
    background-color: $text;
}

QSlider::handle:horizontal:hover {
    background-color: $accent;
    border-color: $accent_hover;
}

QSlider::handle:horizontal:disabled {
    background-color: $muted;
    border-color: rgba(157, 179, 170, 45%);
}

QProgressBar {
    min-height: 6px;
    max-height: 6px;
    border: none;
    border-radius: 3px;
    background-color: rgba(255, 255, 255, 8%);
    text-align: center;
    color: transparent;
}

QProgressBar::chunk {
    border-radius: 3px;
    background-color: $accent;
}

QTableWidget, QTableView {
    background-color: transparent;
    alternate-background-color: transparent;
    border: none;
    gridline-color: transparent;
    selection-background-color: rgba(70, 227, 160, 12%);
    selection-color: $text;
}

QTableWidget::item, QTableView::item {
    padding: 7px 10px;
    border-bottom: 1px solid rgba(255, 255, 255, 5%);
    color: $text;
}

QTableWidget::item:selected, QTableView::item:selected {
    background-color: rgba(70, 227, 160, 12%);
    color: $text;
}

QHeaderView {
    background: transparent;
}

QHeaderView::section {
    background-color: transparent;
    color: $muted;
    border: none;
    border-bottom: 1px solid $border;
    padding: 7px 10px;
    font-size: 10px;
    font-weight: 600;
}

QTableCornerButton::section {
    background: transparent;
    border: none;
}

QListWidget, QListView {
    background: transparent;
    border: none;
    outline: none;
}

QListWidget::item {
    min-height: 34px;
    padding: 6px 10px;
    border-radius: 8px;
    color: $text;
}

QListWidget::item:hover {
    background-color: rgba(255, 255, 255, 5%);
}

QListWidget::item:selected {
    background-color: rgba(70, 227, 160, 11%);
    color: $text;
}

QScrollBar:vertical {
    width: 8px;
    margin: 2px;
    background: transparent;
}

QScrollBar::handle:vertical {
    min-height: 32px;
    border-radius: 4px;
    background-color: rgba(255, 255, 255, 12%);
}

QScrollBar::handle:vertical:hover {
    background-color: rgba(255, 255, 255, 20%);
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    height: 0;
    background: transparent;
}

QScrollBar:horizontal {
    height: 8px;
    margin: 2px;
    background: transparent;
}

QScrollBar::handle:horizontal {
    min-width: 32px;
    border-radius: 4px;
    background-color: rgba(255, 255, 255, 12%);
}

QScrollBar::handle:horizontal:hover {
    background-color: rgba(255, 255, 255, 20%);
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    width: 0;
    background: transparent;
}

QScrollArea {
    background: transparent;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background: transparent;
}

QSplitter::handle {
    background: transparent;
}

QToolTip {
    background-color: $surface;
    color: $text;
    border: 1px solid $border;
    border-radius: 8px;
    padding: 7px 9px;
    font-size: 12px;
}

QMenu {
    background-color: $surface;
    border: 1px solid $border;
    border-radius: 10px;
    padding: 6px;
}

QMenu::item {
    padding: 7px 26px 7px 12px;
    border-radius: 6px;
    color: $text;
}

QMenu::item:selected {
    background-color: rgba(70, 227, 160, 12%);
}

QMenu::separator {
    height: 1px;
    margin: 6px 8px;
    background-color: $border;
}

QMessageBox {
    background-color: $surface;
}

QMessageBox QLabel {
    color: $text;
    min-width: 280px;
}

QFileDialog {
    background-color: $bg_top;
}
"""
