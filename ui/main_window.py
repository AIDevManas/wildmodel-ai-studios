"""Frameless glass window: title bar, rail, page header, stack and log drawer."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QParallelAnimationGroup,
    QRectF,
    QSettings,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QRegion,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .theme import PALETTE, shadow
from .widgets import (
    Backdrop,
    LogConsole,
    PawMark,
    StatusPill,
    StepRail,
    _font,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SETTINGS = QSettings("MANAS AUTOMATIONS", "WildModelAIStudios")


class _WindowButton(QAbstractButton):
    def __init__(self, kind: str, parent=None):
        super().__init__(parent)
        self.kind = kind
        self._hover = False
        self.setFixedSize(34, 28)
        self.setCursor(Qt.PointingHandCursor)
        labels = {
            "min": "Minimise",
            "max": "Maximise",
            "close": "Close",
            "menu": "Settings",
        }
        self.setToolTip(labels.get(kind, kind))
        self.setAccessibleName(labels.get(kind, kind))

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
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self._hover:
            fill = QColor(240, 122, 106, 26) if self.kind == "close" else QColor(255, 255, 255, 14)
            painter.setPen(Qt.NoPen)
            painter.setBrush(fill)
            painter.drawRoundedRect(rect, 7, 7)
        color = (
            QColor(PALETTE["danger"])
            if self.kind == "close" and self._hover
            else QColor(236, 245, 240, 185)
        )
        pen = QPen(color, 1.4)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        center = rect.center()
        if self.kind == "min":
            painter.drawLine(
                int(center.x() - 5), int(center.y() + 3),
                int(center.x() + 5), int(center.y() + 3),
            )
        elif self.kind == "max":
            painter.drawRoundedRect(
                QRectF(center.x() - 5, center.y() - 5, 10, 10), 2, 2
            )
        elif self.kind == "menu":
            painter.setBrush(color)
            for offset in (-4.5, 0, 4.5):
                painter.drawEllipse(QPointF(center.x() + offset, center.y()), 1.2, 1.2)
        else:
            painter.drawLine(
                int(center.x() - 4.5), int(center.y() - 4.5),
                int(center.x() + 4.5), int(center.y() + 4.5),
            )
            painter.drawLine(
                int(center.x() + 4.5), int(center.y() - 4.5),
                int(center.x() - 4.5), int(center.y() + 4.5),
            )


class TitleBar(QWidget):
    reduceMotionChanged = Signal(bool)
    installAiRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(44)
        self._drag_offset: QPoint | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 0, 8, 0)
        layout.setSpacing(8)

        product = QLabel("WildModel AI Studios")
        product.setFont(_font(11, QFont.Medium))
        product.setStyleSheet(f"color: {PALETTE['muted']};")
        layout.addWidget(product)
        layout.addStretch(1)

        self.menu_button = _WindowButton("menu")
        self.reduce_action = None
        menu = QMenu(self)
        menu.setObjectName("windowMenu")
        self.reduce_action = menu.addAction("Reduce motion")
        self.reduce_action.setCheckable(True)
        self.reduce_action.setChecked(
            SETTINGS.value("ui/reduce_motion", False, bool)
        )
        self.reduce_action.toggled.connect(self._set_reduce_motion)
        self.install_ai_action = menu.addAction("Install AI Pack (YOLO11 + PyTorch)…")
        self.install_ai_action.triggered.connect(self.installAiRequested.emit)
        menu.addSeparator()
        about = menu.addAction("WildModel AI Studios · local only")
        about.setEnabled(False)
        self.menu = menu
        self.menu_button.clicked.connect(self._open_menu)

        self.min_button = _WindowButton("min")
        self.max_button = _WindowButton("max")
        self.close_button = _WindowButton("close")
        for button in (self.menu_button, self.min_button, self.max_button, self.close_button):
            layout.addWidget(button)
        self.min_button.clicked.connect(lambda: self.window().showMinimized())
        self.max_button.clicked.connect(self.toggle_maximised)
        self.close_button.clicked.connect(lambda: self.window().close())

    def _open_menu(self) -> None:
        position = self.menu_button.mapToGlobal(
            QPoint(-self.menu.sizeHint().width() + self.menu_button.width(), self.menu_button.height() + 4)
        )
        self.menu.popup(position)

    def _set_reduce_motion(self, enabled: bool) -> None:
        SETTINGS.setValue("ui/reduce_motion", bool(enabled))
        self.reduceMotionChanged.emit(bool(enabled))

    @property
    def reduce_motion(self) -> bool:
        return bool(self.reduce_action.isChecked()) if self.reduce_action else False

    def toggle_maximised(self) -> None:
        window = self.window()
        if window.isMaximized():
            window.showNormal()
        else:
            window.showMaximized()
        if hasattr(window, "_apply_mask"):
            window._apply_mask()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_offset = (
                event.globalPosition().toPoint()
                - self.window().frameGeometry().topLeft()
            )
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if (
            self._drag_offset is not None
            and event.buttons() & Qt.LeftButton
            and not self.window().isMaximized()
        ):
            self.window().move(event.globalPosition().toPoint() - self._drag_offset)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.toggle_maximised()
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(QPen(QColor(255, 255, 255, 16), 1))
        painter.drawLine(0, self.height() - 1, self.width(), self.height() - 1)


class PageHeader(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(72)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(24, 13, 24, 12)
        layout.setSpacing(12)

        text = QVBoxLayout()
        text.setSpacing(1)
        self.title_label = QLabel("Fetch")
        self.title_label.setFont(_font(20, QFont.DemiBold))
        self.title_label.setStyleSheet(f"color: {PALETTE['text']};")
        self.subtitle_label = QLabel("Build the record")
        self.subtitle_label.setObjectName("caption")
        text.addWidget(self.title_label)
        text.addWidget(self.subtitle_label)
        layout.addLayout(text)
        layout.addStretch(1)
        self.status_pill = StatusPill("Ready", "idle")
        layout.addWidget(self.status_pill, 0, Qt.AlignVCenter)
        self.log_button = QPushButton("Activity")
        self.log_button.setObjectName("ghost")
        self.log_button.setFixedHeight(30)
        self.log_button.setToolTip("Show or hide the activity log (Ctrl+L)")
        layout.addWidget(self.log_button, 0, Qt.AlignVCenter)

    def set_step(self, title: str, subtitle: str) -> None:
        self.title_label.setText(title)
        self.subtitle_label.setText(subtitle)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(QPen(QColor(255, 255, 255, 14), 1))
        painter.drawLine(24, self.height() - 1, self.width() - 24, self.height() - 1)


class LogDrawer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMaximumHeight(0)
        self.setVisible(False)
        self._expanded = False
        self._animation: QPropertyAnimation | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 10, 24, 12)
        layout.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(8)
        label = QLabel("ACTIVITY")
        label.setFont(_font(9, QFont.DemiBold, 1.2))
        label.setStyleSheet(f"color: {PALETTE['muted']};")
        head.addWidget(label)
        head.addStretch(1)
        self.copy_button = QPushButton("Copy")
        self.copy_button.setObjectName("ghost")
        self.copy_button.setFixedHeight(24)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setObjectName("ghost")
        self.clear_button.setFixedHeight(24)
        self.close_button = QPushButton("Close")
        self.close_button.setObjectName("ghost")
        self.close_button.setFixedHeight(24)
        head.addWidget(self.copy_button)
        head.addWidget(self.clear_button)
        head.addWidget(self.close_button)
        layout.addLayout(head)

        self.console = LogConsole()
        layout.addWidget(self.console, 1)
        self.copy_button.clicked.connect(self._copy_log)
        self.clear_button.clicked.connect(self.console.clear)
        self.close_button.clicked.connect(lambda: self.set_expanded(False))

    def _copy_log(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.console.toPlainText())

    def set_expanded(self, expanded: bool, animate: bool = True) -> None:
        if expanded == self._expanded and not expanded:
            return
        self._expanded = expanded
        end = 180 if expanded else 0
        if animate and not SETTINGS.value("ui/reduce_motion", False, bool):
            if self._animation is not None:
                self._animation.stop()
            self.setVisible(True)
            animation = QPropertyAnimation(self, b"maximumHeight", self)
            animation.setDuration(180)
            animation.setEasingCurve(QEasingCurve.OutCubic)
            animation.setStartValue(self.maximumHeight())
            animation.setEndValue(end)
            if not expanded:
                animation.finished.connect(lambda: self.setVisible(False))
            self._animation = animation
            animation.start()
        else:
            self.setMaximumHeight(end)
            self.setVisible(bool(expanded))

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    @property
    def expanded(self) -> bool:
        return self._expanded

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 26))
        painter.setPen(QPen(QColor(255, 255, 255, 16), 1))
        painter.drawLine(0, 0, self.width(), 0)


class MainWindow(QMainWindow):
    workspaceReset = Signal()
    installAiRequested = Signal()

    def __init__(self, pages, steps, paths, manifest, runner, parent=None):
        super().__init__(parent)
        self.pages = list(pages)
        self.steps = list(steps)
        self.paths = paths
        self.manifest = manifest
        self.runner = runner

        self.setWindowTitle("MANAS AUTOMATIONS — WildModel AI Studios")
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Window)
        self.setMinimumSize(1120, 720)
        self.resize(1360, 860)
        self._page_animation: QParallelAnimationGroup | None = None
        self._animated_page: QWidget | None = None

        self.backdrop = Backdrop()
        self.setCentralWidget(self.backdrop)
        root = QVBoxLayout(self.backdrop)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.title_bar = TitleBar()
        root.addWidget(self.title_bar)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        root.addLayout(body, 1)

        self.rail = StepRail(self.steps)
        body.addWidget(self.rail)

        right = QWidget()
        right.setObjectName("transparent")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        body.addWidget(right, 1)

        self.header = PageHeader()
        right_layout.addWidget(self.header)
        self.stack = QStackedWidget()
        self.stack.setContentsMargins(0, 0, 0, 0)
        for page in self.pages:
            self.stack.addWidget(page)
        right_layout.addWidget(self.stack, 1)

        self.log_drawer = LogDrawer()
        self.log_console = self.log_drawer.console
        right_layout.addWidget(self.log_drawer)

        self.rail.stepSelected.connect(self.show_page)
        self.header.log_button.clicked.connect(self.toggle_log)
        self.title_bar.reduceMotionChanged.connect(self.set_reduce_motion)
        self.title_bar.installAiRequested.connect(self.installAiRequested.emit)
        self.runner.busyChanged.connect(self._on_busy_changed)
        self.runner.progress.connect(self._on_progress)
        self.runner.failed.connect(self._on_failed)
        self.runner.finished.connect(self._on_finished)

        for index in range(min(4, len(self.pages))):
            shortcut = QShortcut(QKeySequence(f"Ctrl+{index + 1}"), self)
            shortcut.activated.connect(lambda i=index: self.show_page(i))
        self.log_shortcut = QShortcut(QKeySequence("Ctrl+L"), self)
        self.log_shortcut.activated.connect(self.toggle_log)

        self.show_page(0)
        self.refresh_stats()
        QApplication.instance().installEventFilter(self)
        self._apply_mask()

    # -- navigation -----------------------------------------------------
    def show_page(self, index: int) -> None:
        if not self.pages:
            return
        index = max(0, min(index, len(self.pages) - 1))
        previous = self.stack.currentIndex()
        self.stack.setCurrentIndex(index)
        self.rail.set_current(index)
        if index < len(self.steps):
            title, subtitle = self.steps[index][:2]
            self.header.set_step(title, subtitle)
        current = self.stack.currentWidget()
        if index != previous:
            if hasattr(current, "refresh"):
                current.refresh()
            self.refresh_stats()
            self._animate_page(current)

    def replace_pages(self, pages) -> None:
        """Swap every station body, e.g. after a workspace reset."""
        for page in self.pages:
            self.stack.removeWidget(page)
            page.setParent(None)
            page.deleteLater()
        self.pages = list(pages)
        for page in self.pages:
            self.stack.addWidget(page)
        self.show_page(0)

    @property
    def reduce_motion(self) -> bool:
        return self.title_bar.reduce_motion

    def set_reduce_motion(self, enabled: bool) -> None:
        if self._page_animation is not None:
            self._page_animation.stop()
        self._finish_page_animation()
        if self.title_bar.reduce_action is not None:
            self.title_bar.reduce_action.blockSignals(True)
            self.title_bar.reduce_action.setChecked(bool(enabled))
            self.title_bar.reduce_action.blockSignals(False)
        SETTINGS.setValue("ui/reduce_motion", bool(enabled))

    def _animate_page(self, page: QWidget | None) -> None:
        if page is None or self.reduce_motion or not self.isVisible():
            return
        self._finish_page_animation()

        effect = QGraphicsOpacityEffect(page)
        effect.setOpacity(0.0)
        page.setGraphicsEffect(effect)
        page.move(0, 8)

        group = QParallelAnimationGroup(self)
        fade = QPropertyAnimation(effect, b"opacity", group)
        fade.setDuration(180)
        fade.setStartValue(0.0)
        fade.setEndValue(1.0)
        fade.setEasingCurve(QEasingCurve.OutCubic)
        rise = QPropertyAnimation(page, b"pos", group)
        rise.setDuration(180)
        rise.setStartValue(QPoint(0, 8))
        rise.setEndValue(QPoint(0, 0))
        rise.setEasingCurve(QEasingCurve.OutCubic)
        group.addAnimation(fade)
        group.addAnimation(rise)
        group.finished.connect(self._finish_page_animation)
        self._page_animation = group
        self._animated_page = page
        group.start()

    def _finish_page_animation(self) -> None:
        group, page = self._page_animation, self._animated_page
        self._page_animation = None
        self._animated_page = None
        if page is not None:
            page.setGraphicsEffect(None)
            page.move(0, 0)
        if group is not None:
            group.deleteLater()

    def toggle_log(self) -> None:
        self.log_drawer.set_expanded(not self.log_drawer.expanded)

    # -- status and data -------------------------------------------------
    def append_log(self, level: str, message: str) -> None:
        self.log_console.append(level, message)

    def set_status(self, text: str, tone: str = "idle") -> None:
        self.header.status_pill.set_status(text, tone)

    def set_stats(self, species: int, images: int, crops: int) -> None:
        self.rail.stats.set_values(species, images, crops)

    def refresh_stats(self) -> None:
        species_map = self.manifest.get("species") or {}
        if species_map:
            species = len(species_map)
        elif self.paths.raw_dir.exists():
            species = sum(1 for entry in self.paths.raw_dir.iterdir() if entry.is_dir())
        else:
            species = 0
        images = self._count(self.paths.raw_dir)
        crops = self._count(self.paths.cropped_dir)
        self.set_stats(species, images, crops)

    @staticmethod
    def _count(folder: Path) -> int:
        if not folder.exists():
            return 0
        return sum(
            1
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    # -- runner feedback -------------------------------------------------
    def _on_busy_changed(self, busy: bool) -> None:
        self.set_status("Working" if busy else "Ready", "busy" if busy else "idle")

    def _on_progress(self, key: str, percent: int, message: str) -> None:
        self.set_status(f"Working {percent}%", "busy")

    def _on_failed(self, key: str, message: str, detail: str) -> None:
        self.append_log("ERROR", message)
        if detail:
            for line in detail.rstrip().splitlines()[-6:]:
                self.append_log("DEBUG", line)
        self.set_status("Needs attention", "error")
        if not self.log_drawer.expanded:
            self.log_drawer.set_expanded(True)

    def _on_finished(self, key: str, result) -> None:
        self.set_status("Ready", "idle")
        self.refresh_stats()

    # -- window chrome ---------------------------------------------------
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_mask()

    def _apply_mask(self) -> None:
        if self.isMaximized():
            self.clearMask()
            return
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 18, 18)
        self.setMask(QRegion(path.toFillPolygon().toPolygon()))

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange:
            self._apply_mask()

    def _edges_at(self, global_position: QPoint):
        local = self.mapFromGlobal(global_position)
        margin = 6
        edges = Qt.Edges()
        if local.x() <= margin:
            edges |= Qt.LeftEdge
        elif local.x() >= self.width() - margin:
            edges |= Qt.RightEdge
        if local.y() <= margin:
            edges |= Qt.TopEdge
        elif local.y() >= self.height() - margin:
            edges |= Qt.BottomEdge
        return edges

    def eventFilter(self, obj, event) -> bool:
        try:
            if (
                event.type() == QEvent.MouseButtonPress
                and event.button() == Qt.LeftButton
                and not self.isMaximized()
                and isinstance(obj, QWidget)
                and obj.window() is self
            ):
                edges = self._edges_at(event.globalPosition().toPoint())
                if edges and self.windowHandle() is not None:
                    self.windowHandle().startSystemResize(edges)
                    return True
        except RuntimeError:
            return False
        return super().eventFilter(obj, event)

    def closeEvent(self, event) -> None:
        self.save_settings()
        if self.runner.busy:
            answer = QMessageBox.question(
                self,
                "Stop the running task?",
                "A task is still running. Cancel it and close the studio?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.runner.cancel()
            deadline = time.monotonic() + 3.0
            while self.runner.busy and time.monotonic() < deadline:
                QApplication.processEvents()
                time.sleep(0.02)
        for page in self.pages:
            if hasattr(page, "stop_watch"):
                page.stop_watch()
        QApplication.instance().removeEventFilter(self)
        event.accept()

    def save_settings(self) -> None:
        SETTINGS.setValue("window/geometry", self.saveGeometry())
        SETTINGS.setValue("window/page", self.stack.currentIndex())

    def restore_settings(self) -> None:
        geometry = SETTINGS.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        page = SETTINGS.value("window/page", 0)
        try:
            self.show_page(int(page))
        except (TypeError, ValueError):
            self.show_page(0)
