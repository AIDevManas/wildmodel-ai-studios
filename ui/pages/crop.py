"""Crop station: choose a detector, keep one subject crop per photo."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImageReader, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from detector import YOLO_DETECTOR_MODELS, create_detector, detector_status
from pipeline import CropSummary, IMAGE_SUFFIXES, crop_raw
from project import Manifest, Paths
from ui.controls import SegmentedControl, SliderRow, ToggleSwitch
from ui.theme import PALETTE, svg_icon
from ui.widgets import Banner, EmptyState, GlassCard, StatTile, _font

KINDS = ("auto", "megadetector", "yolo11", "full")
THUMB = 82


def _eyebrow(text: str) -> QLabel:
    label = QLabel(text)
    label.setFont(_font(9, QFont.DemiBold, 1.3))
    label.setStyleSheet(f"color: {PALETTE['muted']};")
    return label


def _count(folder: Path, predicate=None) -> int:
    if not folder.exists():
        return 0
    total = 0
    for path in folder.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if predicate is None or predicate(path):
            total += 1
    return total


class CropStrip(QWidget):
    """Recent specimen contact sheet, drawn as rounded 82 px thumbnails."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[tuple] = []
        self.setMinimumHeight(THUMB * 2 + 12)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def load(self, folder: Path) -> None:
        files: list[Path] = []
        if folder.exists():
            files = [
                path
                for path in folder.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ]
        files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        self.items = []
        for path in files[:18]:
            reader = QImageReader(str(path))
            reader.setAutoTransform(True)
            size = reader.size()
            if not size.isValid() or size.isEmpty():
                continue
            scale = max(THUMB * 2 / size.width(), THUMB * 2 / size.height())
            reader.setScaledSize(
                QSize(max(1, round(size.width() * scale)), max(1, round(size.height() * scale)))
            )
            image = reader.read()
            if image.isNull():
                continue
            fallback = path.name.endswith("__full.jpg")
            self.items.append((image, fallback))
        self.update()

    def paintEvent(self, event) -> None:
        if not self.items:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        gap = 10.0
        cols = max(1, int((self.width() + gap) // (THUMB + gap)))
        rows = max(1, int((self.height() + gap) // (THUMB + gap)))
        if cols > 1:
            gap = max(8.0, min(14.0, (self.width() - cols * THUMB) / (cols - 1)))
        step_x = THUMB + gap
        step_y = THUMB + 10.0
        limit = min(len(self.items), cols * rows)
        for index, (image, fallback) in enumerate(self.items[:limit]):
            row = index // cols
            col = index % cols
            left = col * step_x
            top = row * step_y
            rect = QRectF(left, top, THUMB, THUMB)
            path = QPainterPath()
            path.addRoundedRect(rect, 12, 12)
            painter.save()
            painter.setClipPath(path)
            source = image.rect()
            side = min(source.width(), source.height())
            crop = QRectF(
                source.left() + (source.width() - side) / 2,
                source.top() + (source.height() - side) / 2,
                side,
                side,
            )
            painter.drawImage(rect, image, crop)
            painter.restore()
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 255, 24), 1))
            painter.drawPath(path)
            if fallback:
                badge = QRectF(left + 5, top + THUMB - 19, 31, 14)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(229, 168, 75, 220))
                painter.drawRoundedRect(badge, 4, 4)
                painter.setFont(_font(8, QFont.Bold))
                painter.setPen(QColor(PALETTE["accent_ink"]))
                painter.drawText(badge, Qt.AlignCenter, "full")


class CropPage(QWidget):
    installAiRequested = Signal()

    def __init__(self, paths: Paths, manifest: Manifest, runner, detector_factory=create_detector, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.paths = paths
        self.manifest = manifest
        self.runner = runner
        self.detector_factory = detector_factory
        self.summary = CropSummary()
        self._running = False
        self._raw_count = 0
        self._effective_kind = "auto"
        self._build()
        self.runner.finished.connect(self._on_finished)
        self.runner.failed.connect(self._on_failed)
        self.runner.progress.connect(self._on_progress)
        self.refresh()

    # ------------------------------------------------------------------ ui
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 16, 24, 20)
        outer.setSpacing(14)

        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self._config_card())
        body.addWidget(self._preview_card(), 1)
        outer.addLayout(body, 1)

    def _config_card(self) -> GlassCard:
        card = GlassCard(padding=18)
        card.setFixedWidth(368)
        card.body.setSpacing(12)
        card.body.addWidget(_eyebrow("DETECTOR"))

        self.detector_segment = SegmentedControl(
            ["Auto", "MegaDetector", "YOLO", "Full frame"]
        )
        self.detector_segment.changed.connect(self._detector_changed)
        card.body.addWidget(self.detector_segment)

        yolo_row = QHBoxLayout()
        yolo_row.setSpacing(8)
        yolo_label = QLabel("YOLO model")
        yolo_label.setFont(_font(11))
        yolo_label.setStyleSheet(f"color: {PALETTE['muted']};")
        self.yolo_combo = QComboBox()
        self.yolo_combo.addItems(YOLO_DETECTOR_MODELS)
        self.yolo_combo.setMinimumHeight(34)
        self.yolo_combo.setAccessibleName("YOLO detector weights")
        self.yolo_combo.setToolTip("Choose YOLO11 or YOLOv8 weights when using Auto or YOLO detection")
        yolo_row.addWidget(yolo_label)
        yolo_row.addWidget(self.yolo_combo, 1)
        card.body.addLayout(yolo_row)

        hint = QLabel("Auto prefers MegaDetector, then selected YOLO. Nothing imports until you crop.")
        hint.setWordWrap(True)
        hint.setFont(_font(10))
        hint.setStyleSheet(f"color: {PALETTE['muted']};")
        card.body.addWidget(hint)

        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFixedHeight(1)
        card.body.addWidget(divider)

        self.padding_slider = SliderRow("Padding around the subject", 0, 40, 20, "%")
        self.confidence_slider = SliderRow("Minimum confidence", 10, 90, 25, "%")
        card.body.addWidget(self.padding_slider)
        card.body.addWidget(self.confidence_slider)

        fallback = QHBoxLayout()
        fallback.setSpacing(8)
        words = QVBoxLayout()
        words.setSpacing(0)
        title = QLabel("Keep whole frames when nothing is found")
        title.setFont(_font(12))
        title.setStyleSheet(f"color: {PALETTE['text']};")
        note = QLabel("Fallbacks are counted, not treated as detections")
        note.setFont(_font(10))
        note.setStyleSheet(f"color: {PALETTE['muted']};")
        words.addWidget(title)
        words.addWidget(note)
        self.fallback_toggle = ToggleSwitch()
        self.fallback_toggle.setChecked(True)
        self.fallback_toggle.setAccessibleName("Keep whole frames when nothing is found")
        fallback.addLayout(words)
        fallback.addStretch(1)
        fallback.addWidget(self.fallback_toggle)
        card.body.addLayout(fallback)

        card.body.addStretch(1)

        self.run_button = QPushButton("Crop images")
        self.run_button.setObjectName("primary")
        self.run_button.setIcon(svg_icon("crop", PALETTE["accent_ink"]))
        self.run_button.setMinimumHeight(40)
        self.run_button.setToolTip("Crop settings apply to every downloaded photo.")
        self.run_button.clicked.connect(self._run)
        card.body.addWidget(self.run_button)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(8)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        progress_row.addWidget(self.progress, 1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("ghost")
        self.cancel_button.setFixedHeight(30)
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self._cancel)
        progress_row.addWidget(self.cancel_button)
        card.body.addLayout(progress_row)
        return card

    def _preview_card(self) -> GlassCard:
        card = GlassCard(padding=18)
        card.body.setSpacing(12)

        self.banner = Banner("", "warning")
        self.banner.setVisible(False)
        self.banner.actionClicked.connect(self.installAiRequested.emit)
        card.body.addWidget(self.banner)

        tiles = QHBoxLayout()
        tiles.setSpacing(10)
        self.tiles = {
            "images": StatTile("Images", "0"),
            "crops": StatTile("Crops", "0"),
            "fallbacks": StatTile("Full frames", "0"),
            "empty": StatTile("Empty", "0"),
        }
        for tile in self.tiles.values():
            tiles.addWidget(tile, 1)
        card.body.addLayout(tiles)

        card.body.addSpacing(2)
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(_eyebrow("RECENT CROPS"))
        head.addStretch(1)
        self.strip_note = QLabel("")
        self.strip_note.setObjectName("caption")
        head.addWidget(self.strip_note)
        card.body.addLayout(head)

        self.crop_stack = QStackedWidget()
        self.crop_stack.setMinimumHeight(220)

        self.empty_state = EmptyState(
            "No crops yet",
            "Fetch photos first, then crop them here. If no detector is "
            "installed, full frames keep the pipeline moving.",
        )
        self.crop_stack.addWidget(self.empty_state)

        gallery = QWidget()
        gallery_layout = QVBoxLayout(gallery)
        gallery_layout.setContentsMargins(0, 2, 0, 0)
        gallery_layout.setSpacing(6)
        self.strip = CropStrip()
        gallery_layout.addWidget(self.strip, 1)
        note = QLabel("Newest first · full marks a whole-frame fallback")
        note.setFont(_font(10))
        note.setStyleSheet(f"color: {PALETTE['muted']};")
        gallery_layout.addWidget(note)
        self.gallery = gallery
        self.crop_stack.addWidget(gallery)
        card.body.addWidget(self.crop_stack, 1)
        return card

    # --------------------------------------------------------------- state
    def _kind(self) -> str:
        index = self.detector_segment.current()
        return KINDS[index] if 0 <= index < len(KINDS) else "auto"

    def _detector_changed(self, index: int) -> None:
        self._update_detector_state()

    def _update_detector_state(self) -> None:
        kind = self._kind()
        ready, message = detector_status(kind)
        self._effective_kind = kind if ready else "full"
        if not ready:
            self.banner.set_message(message, "warning", action="Install AI Pack")
            self.banner.show()
        else:
            self.banner.hide()
        if self._running:
            self.run_button.setText("Cropping…")
        elif not ready:
            self.run_button.setText("Use full frames")
        else:
            self.run_button.setText("Crop images")
        self.yolo_combo.setEnabled(kind in {"auto", "yolo11"} and not self._running)
        self.run_button.setEnabled(self._raw_count > 0 and not self._running)

    def refresh(self) -> None:
        images = _count(self.paths.raw_dir)
        crops = _count(
            self.paths.cropped_dir, lambda path: not path.name.endswith("__full.jpg")
        )
        fallbacks = _count(
            self.paths.cropped_dir, lambda path: path.name.endswith("__full.jpg")
        )
        manifest_crop = self.manifest.get("crop") or {}
        empty = int(manifest_crop.get("empty") or 0) if isinstance(manifest_crop, dict) else 0
        self._raw_count = images
        self.summary = CropSummary(
            images=images, crops=crops, fallbacks=fallbacks, empty=empty
        )
        values = {
            "images": images,
            "crops": crops,
            "fallbacks": fallbacks,
            "empty": empty,
        }
        for key, value in values.items():
            self.tiles[key].set_value(value)

        self.strip.load(self.paths.cropped_dir)
        total = crops + fallbacks
        if total:
            self.crop_stack.setCurrentWidget(self.gallery)
            self.strip_note.setText(f"{total} crops on disk")
        else:
            self.empty_state.set_text(
                "No crops yet",
                f"{images} photos are ready. Crop them to keep the strongest subject."
                if images
                else "Fetch photos first, then crop them here. If no detector is "
                "installed, full frames keep the pipeline moving.",
            )
            self.crop_stack.setCurrentWidget(self.empty_state)
            self.strip_note.setText("")
        self._update_detector_state()

    # ---------------------------------------------------------------- run
    def _run(self) -> None:
        if self._running or self._raw_count == 0:
            return
        kind = self._effective_kind
        chosen = self._kind()
        yolo_model = self.yolo_combo.currentText() or "yolo11n.pt"
        padding = self.padding_slider.value() / 100.0
        confidence = self.confidence_slider.value() / 100.0
        fallback = self.fallback_toggle.isChecked()
        self._running = True
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_button.setVisible(True)
        self.cancel_button.setEnabled(True)
        self.run_button.setEnabled(False)
        self.run_button.setText("Cropping…")

        def job(ctx):
            if kind != chosen:
                ctx.log(
                    "WARN",
                    f"The {chosen} detector is unavailable; used full frames instead.",
                )
            if self.detector_factory is create_detector:
                detector = self.detector_factory(
                    kind, confidence=confidence, yolo_model=yolo_model
                )
            else:
                detector = self.detector_factory(kind)
            return crop_raw(
                self.paths,
                self.manifest,
                detector,
                padding=padding,
                min_confidence=confidence,
                fallback=fallback,
                ctx=ctx,
            )

        if not self.runner.start("crop:run", job):
            self._reset_ui()

    def _cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self.run_button.setText("Stopping…")
        self.runner.cancel()

    def _reset_ui(self) -> None:
        self._running = False
        self.progress.hide()
        self.cancel_button.hide()
        self._update_detector_state()

    def _on_progress(self, key: str, percent: int, message: str) -> None:
        if key != "crop:run":
            return
        self.progress.show()
        self.progress.setValue(max(0, min(100, int(percent))))

    def _on_finished(self, key: str, result) -> None:
        if key != "crop:run":
            return
        if isinstance(result, CropSummary):
            self.summary = result
        self._reset_ui()
        self.refresh()

    def _on_failed(self, key: str, message: str, detail: str) -> None:
        if key != "crop:run":
            return
        self._reset_ui()
        self.banner.set_message(message, "danger")
        self.banner.show()
