"""Glass chrome: backdrop, cards, rail, pills, stats, log and empty states."""

from __future__ import annotations

import random
from datetime import datetime

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .theme import PALETTE, RADIUS


def _rgba(hex_color: str, alpha: int) -> QColor:
    color = QColor(hex_color)
    color.setAlpha(alpha)
    return color


def _font(size: int, weight: QFont.Weight = QFont.Normal, spacing: float | None = None) -> QFont:
    font = QFont("Inter")
    font.setPixelSize(size)
    font.setWeight(weight)
    if spacing is not None:
        font.setLetterSpacing(QFont.AbsoluteSpacing, spacing)
    return font


class Backdrop(QWidget):
    """Three-stop forest gradient, soft colour orbs, grid and film grain."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("backdrop")
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self._noise = self._make_noise()

    @staticmethod
    def _make_noise() -> QPixmap:
        size = 160
        image = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
        image.fill(Qt.transparent)
        rng = random.Random(7)
        for _ in range(1500):
            image.setPixelColor(
                rng.randrange(size),
                rng.randrange(size),
                QColor(255, 255, 255, rng.choice([3, 4, 5, 6, 7])),
            )
        return QPixmap.fromImage(image)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect())
        width = rect.width()
        height = rect.height()

        gradient = QLinearGradient(0, 0, 0, height)
        gradient.setColorAt(0.0, QColor(PALETTE["bg_top"]))
        gradient.setColorAt(0.55, QColor(PALETTE["bg_mid"]))
        gradient.setColorAt(1.0, QColor(PALETTE["bg_bottom"]))
        painter.fillRect(rect, gradient)

        orbs = (
            (0.14, 0.06, 560, "#46E3A0", 24),
            (0.90, 0.24, 500, "#1C8F72", 34),
            (0.72, 1.02, 480, "#E5A84B", 13),
            (0.02, 0.86, 420, "#2AA37F", 18),
        )
        painter.setPen(Qt.NoPen)
        for x_ratio, y_ratio, radius, color, alpha in orbs:
            center = QPointF(width * x_ratio, height * y_ratio)
            radial = QRadialGradient(center, radius)
            core = QColor(color)
            core.setAlpha(alpha)
            edge = QColor(color)
            edge.setAlpha(0)
            radial.setColorAt(0.0, core)
            radial.setColorAt(0.55, core)
            radial.setColorAt(1.0, edge)
            painter.setBrush(QBrush(radial))
            painter.drawEllipse(center, radius, radius)

        painter.setPen(QPen(QColor(255, 255, 255, 7), 1))
        step = 24
        x = 0
        while x < width:
            painter.drawLine(int(x), 0, int(x), int(height))
            x += step
        y = 0
        while y < height:
            painter.drawLine(0, int(y), int(width), int(y))
            y += step

        painter.drawTiledPixmap(self.rect(), self._noise)

        vignette = QRadialGradient(
            QPointF(width / 2, height * 0.45), max(width, height) * 0.72
        )
        vignette.setColorAt(0.0, QColor(0, 0, 0, 0))
        vignette.setColorAt(0.62, QColor(0, 0, 0, 0))
        vignette.setColorAt(1.0, QColor(0, 0, 0, 92))
        painter.setBrush(QBrush(vignette))
        painter.drawRect(rect)


class GlassCard(QWidget):
    """A translucent rounded panel with a hairline border and top sheen."""

    def __init__(self, parent=None, padding: int = 20, radius: int = RADIUS["card"], tone: str = "default"):
        super().__init__(parent)
        self._radius = radius
        self._tone = tone
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(padding, padding, padding, padding)
        self.body.setSpacing(14)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

    def set_tone(self, tone: str) -> None:
        self._tone = tone
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, self._radius, self._radius)

        fills = {
            "default": QColor(255, 255, 255, 14),
            "warm": QColor(229, 168, 75, 12),
            "cool": QColor(28, 143, 114, 16),
        }
        painter.fillPath(path, fills.get(self._tone, fills["default"]))

        sheen = QLinearGradient(0, 0, 0, rect.height() * 0.55)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 18))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.save()
        painter.setClipPath(path)
        painter.fillRect(rect, sheen)
        painter.restore()

        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 26), 1))
        painter.drawPath(path)

        highlight = QLinearGradient(rect.left(), 0, rect.right(), 0)
        highlight.setColorAt(0.0, QColor(255, 255, 255, 0))
        highlight.setColorAt(0.5, QColor(255, 255, 255, 46))
        highlight.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setPen(QPen(QBrush(highlight), 1))
        painter.drawLine(
            int(rect.left() + self._radius),
            int(rect.top() + 1),
            int(rect.right() - self._radius),
            int(rect.top() + 1),
        )


class PawMark(QWidget):
    """The studio's field mark: a mint paw inside a soft glass square."""

    def __init__(self, size: int = 36, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        side = min(self.width(), self.height())
        rect = QRectF(0.5, 0.5, side - 1, side - 1)
        path = QPainterPath()
        path.addRoundedRect(rect, side * 0.3, side * 0.3)
        painter.fillPath(path, QColor(70, 227, 160, 22))
        painter.setPen(QPen(QColor(70, 227, 160, 62), 1))
        painter.drawPath(path)

        scale = side / 36.0
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(PALETTE["accent"]))
        toes = (
            (11.2, 15.2, 2.1),
            (14.8, 12.7, 2.3),
            (18.6, 12.9, 2.2),
            (21.8, 15.6, 2.0),
        )
        for x, y, radius in toes:
            painter.drawEllipse(QPointF(x * scale, y * scale), radius * scale, radius * scale)
        painter.drawEllipse(
            QPointF(16.8 * scale, 21.6 * scale), 5.7 * scale, 4.4 * scale
        )


class StepButton(QAbstractButton):
    """One numbered station in the workflow rail."""

    def __init__(self, index: int, title: str, subtitle: str, parent=None):
        super().__init__(parent)
        self.index = index
        self.title = title
        self.subtitle = subtitle
        self.is_active = False
        self.status = "pending"
        self._hover = False
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(66)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName(f"Step {index + 1}: {title}")

    def sizeHint(self) -> QSize:
        return QSize(224, 66)

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def set_active(self, active: bool) -> None:
        self.is_active = bool(active)
        self.update()

    def set_status(self, status: str) -> None:
        self.status = status
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 12, 12)

        if self.is_active:
            painter.fillPath(path, QColor(70, 227, 160, 14))
            painter.setPen(QPen(QColor(70, 227, 160, 34), 1))
            painter.drawPath(path)
            bar = QPainterPath()
            bar.addRoundedRect(QRectF(0, 21, 3, 24), 1.5, 1.5)
            painter.fillPath(bar, QColor(PALETTE["accent"]))
        elif self._hover:
            painter.fillPath(path, QColor(255, 255, 255, 9))
        if self.hasFocus():
            painter.setPen(QPen(QColor(70, 227, 160, 130), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)

        center = QPointF(30, self.height() / 2)
        painter.setPen(Qt.NoPen)
        if self.status == "active":
            painter.setBrush(QColor(PALETTE["accent"]))
            painter.setPen(QPen(QColor(PALETTE["accent"]), 1))
        elif self.status == "done":
            painter.setBrush(QColor(70, 227, 160, 24))
            painter.setPen(QPen(QColor(70, 227, 160, 72), 1))
        else:
            painter.setBrush(QColor(255, 255, 255, 10))
            painter.setPen(QPen(QColor(255, 255, 255, 26), 1))
        painter.drawEllipse(center, 14, 14)

        if self.status == "done":
            painter.setPen(QPen(QColor(PALETTE["accent"]), 1.8))
            painter.setBrush(Qt.NoBrush)
            painter.drawPolyline(
                QPolygonF(
                    [
                        QPointF(center.x() - 4.6, center.y()),
                        QPointF(center.x() - 1.4, center.y() + 3.4),
                        QPointF(center.x() + 5.0, center.y() - 3.8),
                    ]
                )
            )
        else:
            painter.setFont(_font(11, QFont.DemiBold))
            painter.setPen(
                QColor(PALETTE["accent_ink"])
                if self.status == "active"
                else QColor(PALETTE["muted"])
            )
            painter.drawText(
                QRectF(center.x() - 14, center.y() - 14, 28, 28),
                Qt.AlignCenter,
                str(self.index + 1),
            )

        title_color = (
            QColor(PALETTE["text"])
            if self.is_active or self.status == "done"
            else QColor(236, 245, 240, 196)
        )
        painter.setFont(_font(13, QFont.DemiBold))
        painter.setPen(title_color)
        painter.drawText(
            QRectF(56, 14, self.width() - 68, 18),
            Qt.AlignLeft | Qt.AlignVCenter,
            self.title,
        )

        painter.setFont(_font(11, QFont.Normal))
        painter.setPen(
            QColor(236, 245, 240, 128)
            if self.is_active
            else QColor(157, 179, 170, 132)
        )
        painter.drawText(
            QRectF(56, 33, self.width() - 68, 16),
            Qt.AlignLeft | Qt.AlignVCenter,
            self.subtitle,
        )


class StatTile(QWidget):
    """A compact label/value readout with a glass fill."""

    def __init__(self, label: str, value: str = "0", compact: bool = False, parent=None):
        super().__init__(parent)
        self.compact = compact
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        layout = QVBoxLayout(self)
        padding = 10 if compact else 14
        layout.setContentsMargins(padding, padding - 2, padding, padding - 2)
        layout.setSpacing(2)

        self.label = QLabel(label.upper())
        self.label.setFont(
            _font(8 if compact else 10, QFont.DemiBold, 0.4 if compact else 1.1)
        )
        self.label.setStyleSheet(f"color: {PALETTE['muted']};")
        self.value_label = QLabel(str(value))
        self.value_label.setFont(_font(17 if compact else 23, QFont.DemiBold))
        self.value_label.setStyleSheet(f"color: {PALETTE['text']};")
        self.value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.label)
        layout.addWidget(self.value_label)

    def sizeHint(self) -> QSize:
        return QSize(70 if self.compact else 130, 54 if self.compact else 80)

    def set_value(self, value) -> None:
        self.value_label.setText(str(value))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 12, 12)
        painter.fillPath(path, QColor(255, 255, 255, 10))
        painter.setPen(QPen(QColor(255, 255, 255, 18), 1))
        painter.drawPath(path)


class RailStats(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.tiles = [
            StatTile("Species", "0", compact=True),
            StatTile("Images", "0", compact=True),
            StatTile("Crops", "0", compact=True),
        ]
        for tile in self.tiles:
            layout.addWidget(tile, 1)

    @property
    def value_labels(self) -> list[str]:
        return [tile.value_label.text() for tile in self.tiles]

    def set_values(self, species: int, images: int, crops: int) -> None:
        for tile, value in zip(self.tiles, (species, images, crops)):
            tile.set_value(value)


class StepRail(QWidget):
    """Left workflow rail with the brand mark and live workspace counts."""

    stepSelected = Signal(int)

    def __init__(self, steps, parent=None):
        super().__init__(parent)
        self.setFixedWidth(264)
        self.current = 0
        self._buttons: list[StepButton] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setSpacing(10)
        header.addWidget(PawMark(34))
        brand = QVBoxLayout()
        brand.setSpacing(0)
        name = QLabel("MANAS AUTOMATIONS")
        name.setFont(_font(11, QFont.Bold, 1.1))
        name.setStyleSheet(f"color: {PALETTE['text']};")
        tagline = QLabel("WildModel AI Studios")
        tagline.setFont(_font(11))
        tagline.setStyleSheet(f"color: {PALETTE['muted']};")
        brand.addWidget(name)
        brand.addWidget(tagline)
        header.addLayout(brand)
        header.addStretch(1)
        layout.addLayout(header)
        layout.addSpacing(14)
        divider = QWidget()
        divider.setObjectName("divider")
        divider.setFixedHeight(1)
        layout.addWidget(divider)
        layout.addSpacing(12)

        eyebrow = QLabel("WORKFLOW")
        eyebrow.setFont(_font(9, QFont.DemiBold, 1.3))
        eyebrow.setStyleSheet(f"color: {PALETTE['muted']};")
        layout.addWidget(eyebrow)
        layout.addSpacing(2)

        for index, (title, subtitle) in enumerate(steps):
            button = StepButton(index, title, subtitle)
            button.clicked.connect(lambda checked=False, i=index: self._select(i))
            layout.addWidget(button)
            self._buttons.append(button)

        layout.addStretch(1)

        stats_label = QLabel("THIS WORKSPACE")
        stats_label.setFont(_font(9, QFont.DemiBold, 1.3))
        stats_label.setStyleSheet(f"color: {PALETTE['muted']};")
        layout.addWidget(stats_label)
        layout.addSpacing(4)
        self.stats = RailStats()
        layout.addWidget(self.stats)
        layout.addSpacing(10)
        note = QLabel("Local files only. Nothing leaves this machine.")
        note.setWordWrap(True)
        note.setFont(_font(10))
        note.setStyleSheet(f"color: {PALETTE['muted']};")
        layout.addWidget(note)

        self.set_current(0)

    def _select(self, index: int) -> None:
        if index == self.current:
            return
        self.set_current(index)
        self.stepSelected.emit(index)

    def set_current(self, index: int) -> None:
        if not self._buttons:
            return
        self.current = max(0, min(index, len(self._buttons) - 1))
        for position, button in enumerate(self._buttons):
            if position == self.current:
                button.set_status("active")
            elif position < self.current:
                button.set_status("done")
            else:
                button.set_status("pending")
            button.set_active(position == self.current)

    def set_status(self, index: int, status: str) -> None:
        if 0 <= index < len(self._buttons):
            self._buttons[index].set_status(status)
            self._buttons[index].update()


class StatusPill(QWidget):
    TONES = {
        "idle": (PALETTE["muted"], 20, 46),
        "busy": (PALETTE["accent"], 22, 55),
        "ok": (PALETTE["accent"], 22, 55),
        "warn": (PALETTE["amber"], 22, 55),
        "error": (PALETTE["danger"], 22, 55),
    }

    def __init__(self, text: str = "Idle", tone: str = "idle", parent=None):
        super().__init__(parent)
        self._text = text
        self._tone = tone
        self.setFixedHeight(26)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def set_status(self, text: str, tone: str = "idle") -> None:
        self._text = text
        self._tone = tone
        self.updateGeometry()
        self.update()

    def text(self) -> str:
        return self._text

    def sizeHint(self) -> QSize:
        metrics = self.fontMetrics()
        width = metrics.horizontalAdvance(self._text) + 34
        return QSize(max(64, width), 26)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color_hex, fill_alpha, border_alpha = self.TONES.get(
            self._tone, self.TONES["idle"]
        )
        color = QColor(color_hex)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 13, 13)
        fill = QColor(color)
        fill.setAlpha(fill_alpha)
        painter.fillPath(path, fill)
        border = QColor(color)
        border.setAlpha(border_alpha)
        painter.setPen(QPen(border, 1))
        painter.drawPath(path)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(QPointF(13, rect.center().y()), 3.2, 3.2)
        painter.setFont(_font(11, QFont.DemiBold))
        painter.setPen(QColor(PALETTE["text"]))
        painter.drawText(
            QRectF(22, 0, rect.width() - 28, rect.height()),
            Qt.AlignLeft | Qt.AlignVCenter,
            self._text,
        )


class Banner(QWidget):
    actionClicked = Signal()

    TONES = {
        "info": PALETTE["muted"],
        "warning": PALETTE["amber"],
        "warn": PALETTE["amber"],
        "danger": PALETTE["danger"],
        "error": PALETTE["danger"],
        "success": PALETTE["accent"],
        "ok": PALETTE["accent"],
    }

    def __init__(self, text: str = "", tone: str = "warning", parent=None):
        super().__init__(parent)
        self._tone = tone
        self.setVisible(False)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(34, 9, 12, 9)
        layout.setSpacing(10)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setFont(_font(12))
        self.label.setStyleSheet(f"color: {PALETTE['text']};")
        layout.addWidget(self.label, 1)
        self.action_button = QPushButton("")
        self.action_button.setObjectName("link")
        self.action_button.setCursor(Qt.PointingHandCursor)
        self.action_button.setVisible(False)
        self.action_button.clicked.connect(self.actionClicked.emit)
        layout.addWidget(self.action_button, 0, Qt.AlignVCenter)

    def text(self) -> str:
        return self.label.text()

    def set_text(self, text: str) -> None:
        self.label.setText(text)
        self.updateGeometry()

    def set_tone(self, tone: str) -> None:
        self._tone = tone
        self.update()

    def set_action(self, text: str | None = None) -> None:
        if text:
            self.action_button.setText(text)
            self.action_button.setVisible(True)
        else:
            self.action_button.setVisible(False)

    def set_message(self, text: str, tone: str = "warning", action: str | None = None) -> None:
        self.set_text(text)
        self.set_tone(tone)
        self.set_action(action)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor(self.TONES.get(self._tone, PALETTE["amber"]))
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 10, 10)
        fill = QColor(color)
        fill.setAlpha(18)
        painter.fillPath(path, fill)
        border = QColor(color)
        border.setAlpha(52)
        painter.setPen(QPen(border, 1))
        painter.drawPath(path)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(QPointF(17, rect.center().y()), 3.6, 3.6)


class _EmptyGlyph(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(64, 64)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(0.5, 0.5, 63, 63)
        path = QPainterPath()
        path.addRoundedRect(rect, 18, 18)
        painter.fillPath(path, QColor(70, 227, 160, 10))
        painter.setPen(QPen(QColor(70, 227, 160, 38), 1))
        painter.drawPath(path)

        painter.setPen(QPen(QColor(PALETTE["accent"]), 1.6))
        painter.setBrush(Qt.NoBrush)
        frame = QRectF(18, 22, 28, 21)
        painter.drawRoundedRect(frame, 3, 3)
        painter.drawEllipse(QPointF(24.5, 28), 2.2, 2.2)
        painter.drawPolyline(
            QPolygonF(
                [
                    QPointF(21, 40),
                    QPointF(29, 32),
                    QPointF(35, 38),
                    QPointF(38.5, 34.5),
                    QPointF(43, 40),
                ]
            )
        )


class EmptyState(QWidget):
    def __init__(self, title: str, body: str = "", parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(6)
        layout.addStretch(1)
        loot = QHBoxLayout()
        loot.addStretch(1)
        loot.addWidget(_EmptyGlyph())
        loot.addStretch(1)
        layout.addLayout(loot)
        self.title_label = QLabel(title)
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setFont(_font(13, QFont.DemiBold))
        self.title_label.setStyleSheet(f"color: {PALETTE['text']};")
        self.body_label = QLabel(body)
        self.body_label.setAlignment(Qt.AlignCenter)
        self.body_label.setWordWrap(True)
        self.body_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self.body_label.setFont(_font(12))
        self.body_label.setStyleSheet(f"color: {PALETTE['muted']};")
        layout.addWidget(self.title_label)
        layout.addWidget(self.body_label)
        layout.addStretch(1)

    def set_text(self, title: str, body: str = "") -> None:
        self.title_label.setText(title)
        self.body_label.setText(body)


class LogConsole(QPlainTextEdit):
    LEVEL_COLORS = {
        "INFO": PALETTE["muted"],
        "OK": PALETTE["accent"],
        "DONE": PALETTE["accent"],
        "WARN": PALETTE["amber"],
        "ERROR": PALETTE["danger"],
        "DEBUG": "#7E958C",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("log")
        self.setReadOnly(True)
        self.setUndoRedoEnabled(False)
        self.setFrameShape(QPlainTextEdit.NoFrame)
        self.setMaximumBlockCount(1500)
        self.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        mono.setPixelSize(11)
        self.setFont(mono)
        self.document().setDocumentMargin(10)

    def append(self, level: str, message: str) -> None:
        scrollbar = self.verticalScrollBar()
        at_bottom = scrollbar.value() >= scrollbar.maximum() - 4
        previous = scrollbar.value()

        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.End)
        if not self.document().isEmpty():
            cursor.insertBlock()

        timestamp = datetime.now().strftime("%H:%M:%S")
        timestamp_format = QTextCharFormat()
        timestamp_format.setForeground(QColor(157, 179, 170, 120))
        cursor.insertText(f"{timestamp}  ", timestamp_format)

        level_upper = (level or "INFO").upper()
        level_format = QTextCharFormat()
        level_format.setForeground(QColor(self.LEVEL_COLORS.get(level_upper, PALETTE["muted"])))
        level_format.setFontWeight(QFont.DemiBold)
        cursor.insertText(f"{level_upper:<5}  ", level_format)

        message_format = QTextCharFormat()
        message_format.setForeground(QColor(236, 245, 240, 220))
        cursor.insertText(str(message), message_format)

        self.setTextCursor(cursor)
        if at_bottom:
            scrollbar.setValue(scrollbar.maximum())
        else:
            scrollbar.setValue(previous)
