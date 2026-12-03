"""Inference station: score images, folders, video or a watched folder."""

from __future__ import annotations

from pathlib import Path

import cv2
from PySide6.QtCore import QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from inference import (
    IMAGE_SUFFIXES,
    MediaResult,
    WatchLedger,
    build_engine,
    iter_new_images,
    write_results_csv,
)
from project import Manifest, Paths
from ui.controls import DropZone, RoiEditor, SegmentedControl, ToggleSwitch
from ui.theme import PALETTE, svg_icon
from ui.widgets import Banner, GlassCard, _font

KINDS = ("image", "folder", "video", "watch")
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def _eyebrow(text: str) -> QLabel:
    label = QLabel(text)
    label.setFont(_font(9, QFont.DemiBold, 1.3))
    label.setStyleSheet(f"color: {PALETTE['muted']};")
    return label


def _short_path(path: Path) -> str:
    text = str(path)
    if len(text) <= 52:
        return text
    return "…/" + "/".join(path.parts[-2:])


def _clamp(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


class PreviewLabel(QLabel):
    """A rounded preview that rescales its pixmap with the card."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("annotatedPreview")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumHeight(124)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._source: QPixmap | None = None
        self.set_placeholder("Annotated output appears here after a run.")

    def set_placeholder(self, text: str) -> None:
        self._source = None
        self.setPixmap(QPixmap())
        self.setText(text)

    def set_source_pixmap(self, pixmap: QPixmap) -> None:
        self._source = None if pixmap.isNull() else pixmap
        if self._source is None:
            self.set_placeholder("Annotated output appears here after a run.")
            return
        self.setText("")
        self._apply()

    def _apply(self) -> None:
        if self._source is None:
            return
        area = self.contentsRect().adjusted(6, 6, -6, -6).size()
        if area.width() < 10 or area.height() < 10:
            return
        self.setPixmap(
            self._source.scaled(area, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply()


class ElidedLabel(QLabel):
    """A one-line label that elides in the middle instead of clipping."""

    def __init__(self, text: str = "", parent=None):
        super().__init__("", parent)
        self._full = text
        self._color = QColor(PALETTE["muted"])
        self.setFont(_font(10))
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumHeight(16)
        self.setToolTip(text)
        self.setAccessibleName(text)

    def text(self) -> str:
        return self._full

    def setText(self, text: str) -> None:
        self._full = str(text)
        self.setToolTip(self._full)
        self.setAccessibleName(self._full)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setPen(self._color)
        painter.setFont(self.font())
        elided = painter.fontMetrics().elidedText(
            self._full, Qt.ElideMiddle, max(0, self.width() - 2)
        )
        painter.drawText(self.rect(), Qt.AlignLeft | Qt.AlignVCenter, elided)


class ConfidenceDelegate(QStyledItemDelegate):
    """Draws a crisp mini progress bar alongside the percentage."""

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(option.rect)
        if option.state & QStyle.State_Selected:
            painter.fillRect(option.rect, QColor(70, 227, 160, 26))
        value = index.data(Qt.UserRole)
        if isinstance(value, (int, float)):
            bar_w = min(42.0, max(20.0, rect.width() - 50.0))
            track = QRectF(rect.left() + 8, rect.center().y() - 2, bar_w, 4)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 255, 255, 22))
            painter.drawRoundedRect(track, 2, 2)
            fill = QRectF(track)
            fill.setWidth(max(3.0, track.width() * _clamp(value)))
            painter.setBrush(QColor(PALETTE["accent"]))
            painter.drawRoundedRect(fill, 2, 2)
        painter.setPen(QColor(255, 255, 255, 13))
        painter.drawLine(
            option.rect.left() + 10,
            option.rect.bottom(),
            option.rect.right() - 10,
            option.rect.bottom(),
        )
        painter.setPen(QColor(PALETTE["text"]))
        painter.setFont(_font(11, QFont.DemiBold))
        painter.drawText(
            option.rect.adjusted(0, 0, -10, 0),
            Qt.AlignRight | Qt.AlignVCenter,
            str(index.data(Qt.DisplayRole) or ""),
        )
        painter.restore()


class InferPage(QWidget):
    resultsChanged = Signal(list)

    def __init__(self, paths: Paths, manifest: Manifest, runner, engine_factory=build_engine, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.paths = paths
        self.manifest = manifest
        self.runner = runner
        self.engine_factory = engine_factory
        self.source_path: Path | None = None
        self._results: list[MediaResult] = []
        self._watch_results: list[MediaResult] = []
        self._row_media: list[MediaResult] = []
        self._roi: list[tuple[float, float]] = []
        self._running = False
        self._watching = False
        self._processed = 0
        self._build()
        self._watch_timer = QTimer(self)
        self._watch_timer.setInterval(2000)
        self._watch_timer.timeout.connect(self._watch_tick)
        self.runner.finished.connect(self._on_finished)
        self.runner.failed.connect(self._on_failed)
        self.runner.progress.connect(self._on_progress)
        self.refresh()

    # ------------------------------------------------------------------ ui
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 16, 24, 20)
        outer.setSpacing(12)

        outer.addWidget(self._model_card())

        self.banner = Banner("", "warning")
        self.banner.setVisible(False)
        outer.addWidget(self.banner)

        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self._source_card(), 1)
        body.addWidget(self._results_card(), 1)
        outer.addLayout(body, 1)

    def _model_card(self) -> GlassCard:
        card = GlassCard(padding=12)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(_eyebrow("MODEL"))

        self.model_edit = QLineEdit()
        self.model_edit.setPlaceholderText(
            "Checkpoint path — runs/run-01/weights/best.pt"
        )
        self.model_edit.setMinimumHeight(36)
        self.model_edit.setAccessibleName("Classifier checkpoint")
        self.model_edit.textChanged.connect(self._on_model_changed)
        row.addWidget(self.model_edit, 1)

        self.browse_model_button = QPushButton("Browse")
        self.browse_model_button.setFixedHeight(34)
        self.browse_model_button.clicked.connect(self._browse_model)
        row.addWidget(self.browse_model_button)

        self.latest_button = QPushButton("Use latest run")
        self.latest_button.setFixedHeight(34)
        self.latest_button.clicked.connect(self._use_latest)
        row.addWidget(self.latest_button)
        card.body.addLayout(row)
        return card

    def _source_card(self) -> GlassCard:
        card = GlassCard(padding=16)
        card.body.setSpacing(9)
        card.body.addWidget(_eyebrow("MEDIA SOURCE"))

        self.kind_segment = SegmentedControl(["Image", "Folder", "Video", "Watch"])
        self.kind_segment.changed.connect(self._mode_changed)
        card.body.addWidget(self.kind_segment)

        self.stack = QStackedWidget()
        self.dropzone = DropZone()
        self.dropzone.fileDropped.connect(self.set_source)
        self.dropzone.browseRequested.connect(self._browse)
        self.stack.addWidget(self.dropzone)

        self.roi_editor = RoiEditor()
        self.roi_editor.setMinimumHeight(176)
        self.roi_editor.roiChanged.connect(self._on_roi_changed)
        self.stack.addWidget(self.roi_editor)
        card.body.addWidget(self.stack, 1)
        self._update_drop_text()

        self.source_row = QWidget()
        self.source_row.setObjectName("transparent")
        path_row = QHBoxLayout(self.source_row)
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(6)
        self.path_label = ElidedLabel("No source selected")
        path_row.addWidget(self.path_label, 1)
        self.browse_button = QPushButton("Browse")
        self.browse_button.setObjectName("ghost")
        self.browse_button.setFixedHeight(28)
        self.browse_button.clicked.connect(self._browse)
        path_row.addWidget(self.browse_button)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setObjectName("ghost")
        self.clear_button.setFixedHeight(28)
        self.clear_button.setVisible(False)
        self.clear_button.clicked.connect(self._clear_source)
        path_row.addWidget(self.clear_button)
        card.body.addWidget(self.source_row)

        self.roi_row = QWidget()
        self.roi_row.setObjectName("transparent")
        roi_row = QHBoxLayout(self.roi_row)
        roi_row.setContentsMargins(0, 0, 0, 0)
        roi_row.setSpacing(8)
        self.draw_toggle = ToggleSwitch()
        self.draw_toggle.setChecked(True)
        self.draw_toggle.setAccessibleName("Draw ROI")
        self.draw_toggle.toggled.connect(self.roi_editor.set_editable)
        roi_row.addWidget(self.draw_toggle)
        draw_label = QLabel("Draw ROI")
        draw_label.setFont(_font(11))
        draw_label.setStyleSheet(f"color: {PALETTE['text']};")
        roi_row.addWidget(draw_label)
        self.roi_note = QLabel("Whole frame")
        self.roi_note.setObjectName("caption")
        roi_row.addWidget(self.roi_note)
        roi_row.addStretch(1)
        self.full_frame_button = QPushButton("Full frame")
        self.full_frame_button.setObjectName("ghost")
        self.full_frame_button.setFixedHeight(28)
        self.full_frame_button.setToolTip("Clear the ROI and score the whole frame")
        self.full_frame_button.clicked.connect(self._evaluate_full_frame)
        roi_row.addWidget(self.full_frame_button)
        self.clear_roi_button = QPushButton("Clear ROI")
        self.clear_roi_button.setObjectName("ghost")
        self.clear_roi_button.setFixedHeight(28)
        self.clear_roi_button.clicked.connect(self.roi_editor.clear)
        roi_row.addWidget(self.clear_roi_button)
        card.body.addWidget(self.roi_row)
        self._update_source_rows()

        run_row = QHBoxLayout()
        run_row.setSpacing(8)
        self.run_button = QPushButton("Run inference")
        self.run_button.setObjectName("primary")
        self.run_button.setIcon(svg_icon("play", PALETTE["accent_ink"]))
        self.run_button.setMinimumHeight(40)
        self.run_button.clicked.connect(self._run_clicked)
        run_row.addWidget(self.run_button, 1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("ghost")
        self.cancel_button.setFixedHeight(32)
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self._cancel)
        run_row.addWidget(self.cancel_button)
        card.body.addLayout(run_row)

        self.watch_label = QLabel("")
        self.watch_label.setObjectName("caption")
        self.watch_label.setVisible(False)
        card.body.addWidget(self.watch_label)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        card.body.addWidget(self.progress)
        return card

    def _results_card(self) -> GlassCard:
        card = GlassCard(padding=16)
        card.body.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(6)
        head.addWidget(_eyebrow("RESULTS"))
        self.counter = QLabel("No results")
        self.counter.setObjectName("caption")
        head.addWidget(self.counter)
        head.addStretch(1)
        self.save_button = QPushButton("Save CSV")
        self.save_button.setObjectName("ghost")
        self.save_button.setFixedHeight(26)
        self.save_button.clicked.connect(self._save_csv)
        head.addWidget(self.save_button)
        self.open_button = QPushButton("Open folder")
        self.open_button.setObjectName("ghost")
        self.open_button.setFixedHeight(26)
        self.open_button.clicked.connect(self._open_folder)
        head.addWidget(self.open_button)
        card.body.addLayout(head)

        self.annotated_label = PreviewLabel()
        self.annotated_label.setMinimumHeight(190)
        card.body.addWidget(self.annotated_label, 3)

        self.results_table = QTableWidget(0, 4)
        self.results_table.setHorizontalHeaderLabels(
            ["Source", "Species", "Confidence", "ROI"]
        )
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.verticalHeader().setDefaultSectionSize(30)
        self.results_table.setShowGrid(False)
        self.results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SingleSelection)
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        self.results_table.setColumnWidth(2, 92)
        header.setSectionResizeMode(3, QHeaderView.Fixed)
        self.results_table.setColumnWidth(3, 76)
        header.setHighlightSections(False)
        for column, alignment in (
            (0, Qt.AlignLeft | Qt.AlignVCenter),
            (1, Qt.AlignLeft | Qt.AlignVCenter),
            (2, Qt.AlignRight | Qt.AlignVCenter),
            (3, Qt.AlignLeft | Qt.AlignVCenter),
        ):
            item = self.results_table.horizontalHeaderItem(column)
            if item is not None:
                item.setTextAlignment(alignment)
        self.results_table.setItemDelegateForColumn(
            2, ConfidenceDelegate(self.results_table)
        )
        self.results_table.setMinimumHeight(120)
        self.results_table.itemSelectionChanged.connect(self._on_row_selected)
        card.body.addWidget(self.results_table, 2)

        self.note = QLabel("Pick a row to preview its annotated output.")
        self.note.setObjectName("caption")
        self.note.setWordWrap(True)
        card.body.addWidget(self.note)
        return card

    # --------------------------------------------------------------- state
    def _mode(self) -> str:
        index = self.kind_segment.current()
        return KINDS[index] if 0 <= index < len(KINDS) else "image"

    def _update_source_rows(self) -> None:
        has_source = self.source_path is not None
        self.source_row.setVisible(has_source)
        self.roi_row.setVisible(has_source)
        self.browse_button.setVisible(has_source)

    def _update_drop_text(self) -> None:
        texts = {
            "image": ("Drop an image", "or click to choose one"),
            "folder": ("Drop a folder of images", "or click to choose one"),
            "video": ("Drop a video", "or click to choose one"),
            "watch": ("Drop the folder to watch", "new files are scored every 2 s"),
        }
        title, hint = texts.get(self._mode(), texts["image"])
        self.dropzone.set_texts(title, hint)

    def _on_model_changed(self, text: str) -> None:
        self.banner.hide()
        self._update_actions()

    def _model_ok(self) -> bool:
        text = self.model_edit.text().strip()
        return bool(text) and Path(text).is_file()

    def _source_ok(self) -> bool:
        if self.source_path is None:
            return False
        kind = self._mode()
        if kind in {"folder", "watch"}:
            return self.source_path.is_dir()
        return self.source_path.is_file()

    def _update_actions(self) -> None:
        model_ok = self._model_ok()
        source_ok = self._source_ok()
        kind = self._mode()

        if kind == "watch":
            self.run_button.setText(
                "Stop watching" if self._watching else "Start watching"
            )
            self.run_button.setEnabled(self._watching or (model_ok and source_ok))
            self.watch_label.setVisible(True)
            state = "Watching" if self._watching else "Stopped"
            self.watch_label.setText(
                f"{state} · checked every 2 s · {self._processed} processed"
            )
        else:
            self.run_button.setText("Scoring…" if self._running else "Run inference")
            self.run_button.setEnabled(model_ok and source_ok and not self._running)
            self.watch_label.setVisible(False)

        if not model_ok:
            hint = "Choose a best.pt checkpoint first."
        elif not source_ok:
            hint = "Choose a source first."
        else:
            hint = ""
        self.run_button.setToolTip(hint)
        self.cancel_button.setVisible(self._running)
        self.cancel_button.setEnabled(self._running)
        if kind == "watch" and self._watching:
            self.run_button.setToolTip("Stop polling this folder")

    def refresh(self) -> None:
        inference = self.manifest.get("inference") or {}
        if not isinstance(inference, dict):
            inference = {}
        if not self._model_ok():
            model = inference.get("model")
            candidate = None
            if model:
                candidate = Path(str(model))
                if not candidate.is_absolute():
                    candidate = self.paths.root / candidate
            if (candidate is None or not candidate.exists()) and not self.model_edit.text().strip():
                candidate = self._latest_checkpoint()
            if candidate is not None and candidate.exists():
                self.model_edit.setText(str(candidate))

        if not self._roi and not self.roi_editor.roi():
            roi = inference.get("roi") or []
            points: list[tuple[float, float]] = []
            for point in roi:
                try:
                    if isinstance(point, dict):
                        points.append((_clamp(point.get("x", 0)), _clamp(point.get("y", 0))))
                    else:
                        points.append((_clamp(point[0]), _clamp(point[1])))
                except (TypeError, ValueError, IndexError):
                    continue
            if points:
                self._roi = points
                self.roi_editor.blockSignals(True)
                self.roi_editor.set_roi(points)
                self.roi_editor.blockSignals(False)
                self.roi_note.setText(f"{len(points)}-point ROI")
        self._update_actions()

    def stop_watch(self) -> None:
        if self._watching:
            self._set_watching(False)
        else:
            self._watch_timer.stop()

    def _latest_checkpoint(self) -> Path | None:
        training = self.manifest.get("training") or {}
        best = training.get("best") if isinstance(training, dict) else None
        if best:
            candidate = Path(str(best))
            if not candidate.is_absolute():
                candidate = self.paths.root / candidate
            if candidate.exists():
                return candidate
        runs = self.paths.runs_dir
        if not runs.exists():
            return None
        candidates = sorted(
            runs.glob("run-*/weights/best.pt"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None

    def set_model(self, path) -> None:
        self.model_edit.setText(str(path))
        self._persist_model()

    def _persist_model(self) -> None:
        text = self.model_edit.text().strip()
        if not text:
            return
        inference = self.manifest.get("inference") or {}
        if not isinstance(inference, dict):
            inference = {}
        inference["model"] = text
        self.manifest.set("inference", inference)
        self.manifest.save()

    def _use_latest(self) -> None:
        latest = self._latest_checkpoint()
        if latest is None:
            self.banner.set_message(
                "No checkpoint yet. Train a run first, then it will appear here.",
                "warning",
            )
            self.banner.show()
            return
        self.set_model(latest)
        self.banner.hide()

    def _browse_model(self) -> None:
        start = str(Path(self.model_edit.text()).parent) if self.model_edit.text() else str(self.paths.runs_dir)
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a classifier checkpoint", start, "Checkpoints (*.pt)"
        )
        if path:
            self.set_model(path)

    # --------------------------------------------------------------- source
    def set_source(self, path) -> None:
        path = Path(path)
        if path.is_dir():
            kind = "watch" if self._mode() == "watch" else "folder"
        elif path.suffix.lower() in VIDEO_SUFFIXES:
            kind = "video"
        else:
            kind = "image"
        index = KINDS.index(kind)
        self.kind_segment.blockSignals(True)
        self.kind_segment.set_current(index)
        self.kind_segment.blockSignals(False)
        self._update_drop_text()

        self.source_path = path
        self.path_label.setText(_short_path(path))
        self.path_label.setToolTip(str(path))
        self.clear_button.setVisible(True)
        self.banner.hide()

        preview = self._preview_for(path, kind)
        self.roi_editor.blockSignals(True)
        if preview is None:
            self.roi_editor.clear_image()
        else:
            self.roi_editor.set_image(preview)
        if self._roi:
            self.roi_editor.set_roi(self._roi)
        self.roi_editor.blockSignals(False)
        self.stack.setCurrentWidget(self.roi_editor)
        self._update_source_rows()
        self._update_actions()

    def _preview_for(self, path: Path, kind: str) -> Path | None:
        if kind == "image":
            return path
        if kind in {"folder", "watch"}:
            return self._first_image(path)
        if kind == "video":
            return self._video_frame(path)
        return None

    def _first_image(self, folder: Path) -> Path | None:
        if not folder.is_dir():
            return None
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                return path
        return None

    def _video_frame(self, path: Path) -> Path | None:
        try:
            capture = cv2.VideoCapture(str(path))
            try:
                ok, frame = capture.read()
            finally:
                capture.release()
            if not ok or frame is None:
                return None
            target = self.paths.exports_dir / "preview" / f"{path.stem}_frame0.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), frame)
            return target
        except Exception:
            return None

    def _clear_source(self) -> None:
        if self._watching:
            self._set_watching(False)
        self.source_path = None
        self.path_label.setText("No source selected")
        self.path_label.setToolTip("")
        self.clear_button.hide()
        self.roi_editor.clear_image()
        self.stack.setCurrentWidget(self.dropzone)
        self._update_source_rows()
        self._update_actions()

    def _mode_changed(self, index: int) -> None:
        self.banner.hide()
        if self._watching:
            self._set_watching(False)
        self._update_drop_text()
        kind = self._mode()
        keep = False
        if self.source_path is not None:
            if kind in {"folder", "watch"}:
                keep = self.source_path.is_dir()
            elif kind == "video":
                keep = self.source_path.suffix.lower() in VIDEO_SUFFIXES
            else:
                keep = self.source_path.is_file() and self.source_path.suffix.lower() in IMAGE_SUFFIXES
        if not keep:
            self._clear_source()
        else:
            preview = self._preview_for(self.source_path, kind)
            if preview is not None:
                self.roi_editor.blockSignals(True)
                self.roi_editor.set_image(preview)
                if self._roi:
                    self.roi_editor.set_roi(self._roi)
                self.roi_editor.blockSignals(False)
        self._update_actions()

    def _browse(self) -> None:
        start = (
            str(self.source_path.parent)
            if self.source_path is not None
            else str(self.paths.raw_dir)
        )
        kind = self._mode()
        if kind == "image":
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Choose an image",
                start,
                "Images (*.jpg *.jpeg *.png *.webp *.bmp)",
            )
        elif kind == "video":
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Choose a video",
                start,
                "Videos (*.mp4 *.avi *.mov *.mkv *.m4v)",
            )
        else:
            path = QFileDialog.getExistingDirectory(self, "Choose a folder", start)
        if path:
            self.set_source(path)

    # ------------------------------------------------------------------ roi
    def _on_roi_changed(self, points) -> None:
        self._roi = [(float(x), float(y)) for x, y in points]
        self.roi_note.setText(
            "Whole frame" if not self._roi else f"{len(self._roi)}-point ROI"
        )
        inference = self.manifest.get("inference") or {}
        if not isinstance(inference, dict):
            inference = {}
        inference["roi"] = [
            [round(x, 5), round(y, 5)] for x, y in self._roi
        ]
        self.manifest.set("inference", inference)
        self.manifest.save()

    def _evaluate_full_frame(self) -> None:
        self.roi_editor.clear()
        self.note.setText("Whole frame will be scored; the ROI is cleared.")

    # ------------------------------------------------------------------ run
    def _run_clicked(self) -> None:
        if self._mode() == "watch":
            self._toggle_watch()
        else:
            self._run()

    def _run(self) -> None:
        if self._running:
            return
        if not self._model_ok():
            self.banner.set_message(
                "Choose a trained best.pt checkpoint before running inference.",
                "warning",
            )
            self.banner.show()
            return
        if not self._source_ok():
            self.banner.set_message(
                "Choose an image, folder or video to score.", "warning"
            )
            self.banner.show()
            return
        self.banner.hide()
        model = self.model_edit.text().strip()
        source = self.source_path
        kind = self._mode()
        roi = self.roi_editor.roi()
        output = self.paths.exports_dir / "inference"
        self._persist_model()
        self._running = True
        self._show_progress(0)
        self._update_actions()

        def job(ctx):
            engine = self.engine_factory(model, roi=roi)
            ctx.log("INFO", f"Loaded classifier {Path(model).name}")
            if kind == "image":
                ctx.progress(15, "Scoring the image")
                return [engine.analyze_image(source, output)]
            if kind == "folder":
                return engine.analyze_folder(source, output, ctx=ctx)
            return engine.analyze_video(source, output, ctx=ctx)

        if not self.runner.start("infer:run", job):
            self._running = False
            self._show_progress(None)
            self._update_actions()

    def _cancel(self) -> None:
        if not self._running:
            return
        self.cancel_button.setEnabled(False)
        self.note.setText("Stopping after the current file…")
        self.runner.cancel()

    def _show_progress(self, value) -> None:
        if value is None:
            self.progress.hide()
            return
        self.progress.show()
        self.progress.setValue(max(0, min(100, int(value))))

    def _ledger(self) -> WatchLedger:
        return WatchLedger(self.paths.exports_dir / ".watch_state.json")

    def _toggle_watch(self) -> None:
        if self._watching:
            self._set_watching(False)
            return
        if not self._model_ok():
            self.banner.set_message(
                "Choose a trained best.pt checkpoint before watching a folder.",
                "warning",
            )
            self.banner.show()
            return
        if self.source_path is None or not self.source_path.is_dir():
            self.banner.set_message("Choose the folder to watch.", "warning")
            self.banner.show()
            return
        self.banner.hide()
        self._set_watching(True)

    def _set_watching(self, watching: bool) -> None:
        self._watching = bool(watching)
        if self._watching:
            self._watch_timer.start()
            self.note.setText(
                f"Watching {self.source_path.name if self.source_path else 'folder'} · "
                "new files are scored every 2 s."
            )
        else:
            self._watch_timer.stop()
            if self.source_path is not None:
                self.note.setText(f"Watch stopped · {self._processed} processed.")
        self._update_actions()

    def _watch_tick(self) -> None:
        if not self._watching or self.runner.busy or self._running:
            return
        folder = self.source_path
        if folder is None or not folder.is_dir() or not self._model_ok():
            return
        ledger = self._ledger()
        fresh = iter_new_images(folder, ledger.seen(), settle_seconds=2.0)
        if not fresh:
            return
        model = self.model_edit.text().strip()
        roi = self.roi_editor.roi()
        output = self.paths.exports_dir / "inference" / "watch"
        self._running = True
        self._show_progress(0)
        self._update_actions()

        def job(ctx):
            engine = self.engine_factory(model, roi=roi)
            results: list[MediaResult] = []
            for index, path in enumerate(fresh, start=1):
                if ctx.cancelled():
                    ctx.log("WARN", "Watch batch cancelled; finished files were kept.")
                    break
                results.append(engine.analyze_image(path, output))
                ctx.progress(
                    round(100 * index / len(fresh)),
                    f"Scored {index} of {len(fresh)} new files",
                )
            return results

        if not self.runner.start("infer:watch", job):
            self._running = False
            self._show_progress(None)
            self._update_actions()

    # -------------------------------------------------------------- results
    def show_results(self, results) -> None:
        self._results = [result for result in results or [] if isinstance(result, MediaResult)]
        self._row_media = []
        detections = 0
        self.results_table.blockSignals(True)
        self.results_table.setRowCount(0)
        for media in self._results:
            if not media.detections:
                self._append_row(media, None)
                continue
            for detection in media.detections:
                detections += 1
                self._append_row(media, detection)
        self.results_table.blockSignals(False)

        if not self._results:
            self.counter.setText("No results")
        elif detections:
            noun = "detection" if detections == 1 else "detections"
            self.counter.setText(f"{detections} {noun}")
        else:
            noun = "file" if len(self._results) == 1 else "files"
            self.counter.setText(f"{len(self._results)} {noun} · no animals")

        if self.results_table.rowCount():
            self.results_table.setCurrentCell(0, 0)
            self._show_annotated(self._row_media[0])
        self.resultsChanged.emit(self._results)

    def _append_row(self, media: MediaResult, detection) -> None:
        row = self.results_table.rowCount()
        self.results_table.insertRow(row)
        self._row_media.append(media)

        name = Path(str(media.source)).name or str(media.source)
        source_item = QTableWidgetItem(name)
        source_item.setToolTip(str(media.source))
        self.results_table.setItem(row, 0, source_item)

        top = detection.predictions[0] if detection is not None and detection.predictions else None
        is_species = False
        if top is not None:
            species, tooltip = self._species_display(top.label)
            is_species = True
        elif detection is None:
            species = media.message or ("No detections" if media.status == "ok" else media.status)
            tooltip = ""
        else:
            species = "—"
            tooltip = "No classification inside the ROI"
        species_item = QTableWidgetItem(species)
        if is_species:
            font = species_item.font()
            font.setItalic(True)
            species_item.setFont(font)
        if tooltip:
            species_item.setToolTip(tooltip)
        self.results_table.setItem(row, 1, species_item)

        confidence = QTableWidgetItem("—")
        confidence.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        if top is not None:
            confidence.setData(Qt.UserRole, float(top.confidence))
            confidence.setText(f"{top.confidence * 100:.0f}%")
        self.results_table.setItem(row, 2, confidence)

        if detection is None:
            roi_text = "—"
        else:
            roi_text = "Inside" if detection.roi else "Outside"
        roi_item = QTableWidgetItem(roi_text)
        if detection is not None and not detection.roi:
            roi_item.setForeground(QColor(PALETTE["muted"]))
        self.results_table.setItem(row, 3, roi_item)
        self.results_table.setRowHeight(row, 30)

    def _species_display(self, label: str) -> tuple[str, str]:
        records = self.manifest.get("species") or {}
        if isinstance(records, dict):
            for record in records.values():
                if isinstance(record, dict) and record.get("folder") == label:
                    scientific = str(record.get("scientific_name") or label)
                    common = str(record.get("common_name") or "")
                    return scientific, common
        return label, ""

    def _on_row_selected(self) -> None:
        row = self.results_table.currentRow()
        if 0 <= row < len(self._row_media):
            self._show_annotated(self._row_media[row])

    def _show_annotated(self, media: MediaResult | None) -> None:
        if media is not None and media.annotated:
            path = Path(str(media.annotated))
            if path.suffix.lower() in IMAGE_SUFFIXES:
                pixmap = QPixmap(str(path))
                if not pixmap.isNull():
                    self.annotated_label.set_source_pixmap(pixmap)
                    self.note.setText(f"Annotated · {path.name}")
                    return
            elif path.suffix.lower() in VIDEO_SUFFIXES:
                self.annotated_label.set_placeholder(
                    f"Annotated video saved · {path.name}"
                )
                self.note.setText(f"Video · {path.name}")
                return
        self.annotated_label.set_placeholder(
            "Annotated output appears here after a run."
        )
        if media is not None and media.message:
            self.note.setText(media.message)
        elif self._results:
            self.note.setText("No annotated preview for this detection.")
        else:
            self.note.setText("Pick a row to preview its annotated output.")

    def _save_csv(self) -> None:
        if not self._results:
            self.note.setText("Nothing to save yet. Run inference first.")
            return
        target = self.paths.exports_dir / "inference" / "results.csv"
        write_results_csv(self._results, target)
        self.note.setText(f"Saved {target.name} · {target.parent}")

    def _open_folder(self) -> None:
        folder = self.paths.exports_dir / "inference"
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # --------------------------------------------------------------- worker
    def _on_progress(self, key: str, percent: int, message: str) -> None:
        if key not in {"infer:run", "infer:watch"}:
            return
        self._show_progress(percent)
        if message:
            self.note.setText(message)

    def _on_finished(self, key: str, result) -> None:
        if key == "infer:watch":
            self._running = False
            self._show_progress(None)
            batch = [item for item in (result or []) if isinstance(item, MediaResult)]
            if batch:
                ledger = self._ledger()
                for media in batch:
                    ledger.mark(media.source)
                self._processed += len(batch)
                self._watch_results.extend(batch)
                write_results_csv(
                    self._watch_results,
                    self.paths.exports_dir / "inference" / "watch" / "results.csv",
                )
                self.show_results(batch)
                self.note.setText(
                    f"Watch scored {len(batch)} new files · {self._processed} processed."
                )
            self._update_actions()
            return
        if key != "infer:run":
            return
        self._running = False
        self._show_progress(None)
        results = [item for item in (result or []) if isinstance(item, MediaResult)]
        self.show_results(results)
        errors = [media for media in results if media.status == "error"]
        if errors:
            self.banner.set_message(
                errors[0].message or "Some files could not be read.", "warning"
            )
            self.banner.show()
        elif results and results[0].annotated:
            self.note.setText(f"Annotated output · {Path(results[0].annotated).name}")
        self._update_actions()

    def _on_failed(self, key: str, message: str, detail: str) -> None:
        if key not in {"infer:run", "infer:watch"}:
            return
        self._running = False
        self._show_progress(None)
        self.banner.set_message(message, "danger")
        self.banner.show()
        if key == "infer:watch" and self._watching:
            self._set_watching(False)
        self._update_actions()
