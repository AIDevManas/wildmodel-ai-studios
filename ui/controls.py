"""Glass form controls: toggle, segments, drop zone, sparkline and ROI editor."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .theme import PALETTE
from .widgets import _font

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class ToggleSwitch(QAbstractButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(42, 24)
        self.setAccessibleName("Toggle")
        self._hover = False

    def sizeHint(self) -> QSize:
        return QSize(42, 24)

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        track = QRectF(1, 3, self.width() - 2, self.height() - 6)
        path = QPainterPath()
        path.addRoundedRect(track, track.height() / 2, track.height() / 2)
        checked = self.isChecked()
        if not self.isEnabled():
            fill = QColor(255, 255, 255, 8)
        elif checked:
            fill = QColor(PALETTE["accent"])
            if self._hover:
                fill = QColor(PALETTE["accent_hover"])
        else:
            fill = QColor(255, 255, 255, 32 if self._hover else 24)
        painter.fillPath(path, fill)
        if not checked:
            painter.setPen(QPen(QColor(255, 255, 255, 32), 1))
            painter.drawPath(path)
        if self.hasFocus():
            painter.setPen(QPen(QColor(70, 227, 160, 140), 1.8))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(track.adjusted(-1, -1, 1, 1), track.height() / 2 + 1, track.height() / 2 + 1)

        knob_size = 16
        x = self.width() - knob_size - 4 if checked else 4
        knob = QRectF(x, (self.height() - knob_size) / 2, knob_size, knob_size)
        painter.setPen(Qt.NoPen)
        painter.setBrush(
            QColor(PALETTE["accent_ink"])
            if checked
            else QColor(236, 245, 240, 165)
        )
        painter.drawEllipse(knob)


class SegmentedControl(QWidget):
    changed = Signal(int)

    def __init__(self, options, parent=None):
        super().__init__(parent)
        self._buttons = []
        self._current = 0
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)
        for index, option in enumerate(options):
            button = QPushButton(str(option))
            button.setCheckable(True)
            button.setProperty("segment", "true")
            button.setCursor(Qt.PointingHandCursor)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            button.setMinimumHeight(30)
            self._group.addButton(button, index)
            button.clicked.connect(
                lambda checked=False, i=index: self._select(i)
            )
            layout.addWidget(button, 1)
            self._buttons.append(button)
        if self._buttons:
            self._buttons[0].setChecked(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def current(self) -> int:
        return self._current

    def set_current(self, index: int) -> None:
        if not self._buttons or not 0 <= index < len(self._buttons):
            return
        self._buttons[index].setChecked(True)
        if index == self._current:
            return
        self._current = index
        self.changed.emit(index)

    def _select(self, index: int) -> None:
        if index == self._current:
            return
        self._current = index
        self.changed.emit(index)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 11, 11)
        painter.fillPath(path, QColor(0, 0, 0, 42))
        painter.setPen(QPen(QColor(255, 255, 255, 20), 1))
        painter.drawPath(path)


class DropZone(QWidget):
    fileDropped = Signal(str)
    browseRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(104)
        self._active = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(3)
        layout.addStretch(1)
        self.title_label = QLabel("Drop an image or folder")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setFont(_font(13, QFont.DemiBold))
        self.title_label.setStyleSheet(f"color: {PALETTE['text']};")
        self.hint_label = QLabel("or browse from this panel")
        self.hint_label.setAlignment(Qt.AlignCenter)
        self.hint_label.setFont(_font(11))
        self.hint_label.setStyleSheet(f"color: {PALETTE['muted']};")
        layout.addWidget(self.title_label)
        layout.addWidget(self.hint_label)
        layout.addStretch(1)

    def set_texts(self, title: str, hint: str) -> None:
        self.title_label.setText(title)
        self.hint_label.setText(hint)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(rect, 14, 14)
        color = QColor(PALETTE["accent"]) if self._active else QColor(255, 255, 255)
        fill = QColor(color)
        fill.setAlpha(22 if self._active else 8)
        painter.fillPath(path, fill)
        pen = QPen(QColor(color.red(), color.green(), color.blue(), 90 if self._active else 30))
        pen.setWidthF(1.3)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.drawPath(path)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._active = True
            self.update()

    def dragLeaveEvent(self, event) -> None:
        self._active = False
        self.update()

    def dropEvent(self, event) -> None:
        self._active = False
        self.update()
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.fileDropped.emit(url.toLocalFile())
                event.acceptProposedAction()
                return

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.browseRequested.emit()
        super().mousePressEvent(event)


class SliderRow(QWidget):
    """A labelled slider with a live value chip."""

    valueChanged = Signal(int)

    def __init__(
        self,
        label: str,
        minimum: int,
        maximum: int,
        value: int,
        suffix: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._suffix = suffix
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        head = QHBoxLayout()
        head.setSpacing(8)
        self.label = QLabel(label)
        self.label.setFont(_font(12))
        self.label.setStyleSheet(f"color: {PALETTE['muted']};")
        self.value_chip = QLabel()
        self.value_chip.setObjectName("valueChip")
        self.value_chip.setFont(_font(10, QFont.DemiBold))
        self.value_chip.setAlignment(Qt.AlignCenter)
        head.addWidget(self.label)
        head.addStretch(1)
        head.addWidget(self.value_chip)
        layout.addLayout(head)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(minimum), int(maximum))
        self.slider.setValue(int(value))
        self.slider.setAccessibleName(label)
        self.slider.valueChanged.connect(self._on_value)
        layout.addWidget(self.slider)
        self._render(value)

    def _render(self, value: int) -> None:
        self.value_chip.setText(f"{value}{self._suffix}")

    def _on_value(self, value: int) -> None:
        self._render(value)
        self.valueChanged.emit(int(value))

    def value(self) -> int:
        return int(self.slider.value())

    def set_value(self, value: int) -> None:
        self.slider.setValue(int(value))


class Sparkline(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.values: list[float] = []
        self.setMinimumHeight(62)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def set_series(self, values) -> None:
        self.values = [float(value) for value in values]
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(220, 68)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(4, 8, -32, -8)
        baseline = rect.bottom()
        painter.setPen(QPen(QColor(255, 255, 255, 16), 1))
        painter.drawLine(int(rect.left()), int(baseline), int(rect.right()), int(baseline))
        painter.setPen(QPen(QColor(255, 255, 255, 10), 1, Qt.DashLine))
        painter.drawLine(
            int(rect.left()), int(rect.center().y()),
            int(rect.right()), int(rect.center().y()),
        )
        painter.setFont(_font(9))
        painter.setPen(QColor(157, 179, 170, 140))
        painter.drawText(QRectF(rect.right() + 4, rect.top() - 4, 26, 14), Qt.AlignRight | Qt.AlignVCenter, "100%")
        painter.drawText(QRectF(rect.right() + 4, baseline - 10, 26, 14), Qt.AlignRight | Qt.AlignVCenter, "0%")

        if not self.values:
            return

        low = min(0.0, min(self.values))
        high = max(1.0, max(self.values))
        span = max(1e-9, high - low)
        count = len(self.values)
        points = []
        for index, value in enumerate(self.values):
            x = rect.left() if count == 1 else rect.left() + rect.width() * index / (count - 1)
            y = baseline - (value - low) / span * rect.height()
            points.append(QPointF(x, y))

        if count == 1:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(PALETTE["accent"]))
            painter.drawEllipse(points[0], 4, 4)
            return

        line = QPainterPath()
        line.moveTo(points[0])
        for index in range(1, count):
            previous = points[index - 1]
            current = points[index]
            middle_x = (previous.x() + current.x()) / 2
            line.cubicTo(
                QPointF(middle_x, previous.y()),
                QPointF(middle_x, current.y()),
                current,
            )

        fill = QPainterPath(line)
        fill.lineTo(points[-1].x(), baseline)
        fill.lineTo(points[0].x(), baseline)
        fill.closeSubpath()
        gradient = QLinearGradient(0, rect.top(), 0, baseline)
        top = QColor(PALETTE["accent"])
        top.setAlpha(64)
        bottom = QColor(PALETTE["accent"])
        bottom.setAlpha(0)
        gradient.setColorAt(0, top)
        gradient.setColorAt(1, bottom)
        painter.fillPath(fill, gradient)

        pen = QPen(QColor(PALETTE["accent"]), 2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(line)

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(PALETTE["accent"]))
        painter.drawEllipse(points[-1], 3.4, 3.4)
        painter.setBrush(QColor(PALETTE["bg_top"]))
        painter.drawEllipse(points[-1], 1.5, 1.5)


class RoiEditor(QWidget):
    roiChanged = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image_path: Path | None = None
        self._pixmap: QPixmap | None = None
        self._roi: list[tuple[float, float]] = []
        self._closed = False
        self._editable = True
        self._image_rect = QRectF()
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)

    def set_image(self, path) -> None:
        self.image_path = Path(path)
        pixmap = QPixmap(str(self.image_path))
        self._pixmap = pixmap if not pixmap.isNull() else None
        self._roi = []
        self._closed = False
        self.update()

    def clear_image(self) -> None:
        self.image_path = None
        self._pixmap = None
        self._roi = []
        self._closed = False
        self.update()

    def set_roi(self, points) -> None:
        cleaned: list[tuple[float, float]] = []
        for point in points or []:
            if isinstance(point, dict):
                x, y = point.get("x", 0.0), point.get("y", 0.0)
            else:
                x, y = point[0], point[1]
            cleaned.append(
                (
                    min(max(float(x), 0.0), 1.0),
                    min(max(float(y), 0.0), 1.0),
                )
            )
        self._roi = cleaned
        self._closed = len(cleaned) >= 3
        self.update()
        self.roiChanged.emit(self.roi())

    def roi(self) -> list[tuple[float, float]]:
        return list(self._roi)

    def clear(self) -> None:
        self._roi = []
        self._closed = False
        self.update()
        self.roiChanged.emit([])

    def set_editable(self, editable: bool) -> None:
        self._editable = bool(editable)
        self.setCursor(Qt.CrossCursor if editable else Qt.ArrowCursor)
        self.update()

    def _target_rect(self) -> QRectF:
        inner = QRectF(self.rect()).adjusted(8, 8, -8, -8)
        if self._pixmap is None or inner.isEmpty():
            return inner
        scaled = self._pixmap.size().scaled(
            inner.size().toSize(), Qt.KeepAspectRatio
        )
        return QRectF(
            inner.left() + (inner.width() - scaled.width()) / 2,
            inner.top() + (inner.height() - scaled.height()) / 2,
            scaled.width(),
            scaled.height(),
        )

    def _to_widget(self, point: tuple[float, float]) -> QPointF:
        rect = self._image_rect
        return QPointF(
            rect.left() + point[0] * rect.width(),
            rect.top() + point[1] * rect.height(),
        )

    def _to_normalized(self, position) -> tuple[float, float] | None:
        rect = self._image_rect
        if rect.isEmpty() or not rect.contains(position):
            return None
        x = (position.x() - rect.left()) / rect.width()
        y = (position.y() - rect.top()) / rect.height()
        return (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))

    def mousePressEvent(self, event) -> None:
        if not self._editable:
            return super().mousePressEvent(event)
        self.setFocus()
        if event.button() == Qt.RightButton:
            if self._roi:
                self._roi.pop()
                self._closed = False
                self.update()
                self.roiChanged.emit(self.roi())
            return
        if event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        point = self._to_normalized(event.position())
        if point is None:
            return
        if self._closed:
            self._roi = []
            self._closed = False
        self._roi.append(point)
        self.update()
        self.roiChanged.emit(self.roi())

    def mouseDoubleClickEvent(self, event) -> None:
        if self._editable and len(self._roi) >= 3:
            self._closed = True
            self.update()
            self.roiChanged.emit(self.roi())

    def keyPressEvent(self, event) -> None:
        if self._editable and event.key() in (Qt.Key_Backspace, Qt.Key_Delete):
            if self._roi:
                self._roi.pop()
                self._closed = False
                self.update()
                self.roiChanged.emit(self.roi())
            return
        if self._editable and event.key() == Qt.Key_Escape:
            self.clear()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        outer = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        shell = QPainterPath()
        shell.addRoundedRect(outer, 12, 12)
        painter.fillPath(shell, QColor(0, 0, 0, 36))
        painter.setPen(QPen(QColor(255, 255, 255, 18), 1))
        painter.drawPath(shell)

        self._image_rect = self._target_rect()
        if self._pixmap is not None:
            painter.save()
            clip = QPainterPath()
            clip.addRoundedRect(self._image_rect, 8, 8)
            painter.setClipPath(clip)
            painter.drawPixmap(self._image_rect, self._pixmap, QRectF(self._pixmap.rect()))
            painter.restore()
        else:
            painter.setPen(QColor(PALETTE["muted"]))
            painter.setFont(_font(12))
            painter.drawText(
                self._image_rect,
                Qt.AlignCenter,
                "Choose an image to draw a region",
            )

        if self._roi:
            points = [self._to_widget(point) for point in self._roi]
            polygon = QPolygonF(points)
            if self._closed and len(points) >= 3:
                fill = QColor(PALETTE["accent"])
                fill.setAlpha(34)
                painter.setBrush(fill)
                painter.setPen(Qt.NoPen)
                painter.drawPolygon(polygon)
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(PALETTE["accent"]), 2))
                painter.drawPolygon(polygon)
            else:
                painter.setPen(QPen(QColor(PALETTE["accent"]), 2, Qt.DashLine))
                painter.setBrush(Qt.NoBrush)
                painter.drawPolyline(polygon)
                area = QPainterPath()
                if points:
                    area.moveTo(points[0])
                    for point in points[1:]:
                        area.lineTo(point)
                    if points:
                        area.lineTo(points[-1].x(), points[-1].y())
                fill = QColor(PALETTE["accent"])
                fill.setAlpha(18)
                painter.fillPath(area, fill)

            for index, point in enumerate(points):
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(PALETTE["accent"]))
                painter.drawEllipse(point, 8, 8)
                painter.setPen(QColor(PALETTE["accent_ink"]))
                painter.setFont(_font(8, QFont.Bold))
                painter.drawText(
                    QRectF(point.x() - 8, point.y() - 8, 16, 16),
                    Qt.AlignCenter,
                    str(index + 1),
                )

        if self._editable and self._roi and not self._closed:
            hint = "Double-click to close · right-click to undo"
            painter.setFont(_font(10))
            metrics = painter.fontMetrics()
            width = metrics.horizontalAdvance(hint) + 20
            hint_rect = QRectF(
                self._image_rect.left() + 10,
                self._image_rect.bottom() - 30,
                min(width, self._image_rect.width() - 20),
                22,
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(6, 16, 12, 190))
            painter.drawRoundedRect(hint_rect, 6, 6)
            painter.setPen(QColor(236, 245, 240, 190))
            painter.drawText(hint_rect, Qt.AlignCenter, hint)
