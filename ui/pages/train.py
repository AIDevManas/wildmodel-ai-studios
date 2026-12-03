"""Train station: build the split, fine-tune YOLO11-cls, watch the metrics."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pipeline import (
    IMAGE_SUFFIXES,
    DatasetSummary,
    TrainConfig,
    TrainResult,
    build_dataset,
    train_classifier,
    training_available,
)
from project import Manifest, Paths
from ui.controls import SliderRow, Sparkline
from ui.theme import PALETTE, svg_icon
from ui.widgets import Banner, GlassCard, StatTile, _font

MODELS = (
    "yolo11n-cls.pt",
    "yolo11s-cls.pt",
    "yolo11m-cls.pt",
    "yolo11l-cls.pt",
    "yolo11x-cls.pt",
    "yolov8n-cls.pt",
    "yolov8s-cls.pt",
    "yolov8m-cls.pt",
    "yolov8l-cls.pt",
    "yolov8x-cls.pt",
)
IMAGE_SIZES = (160, 224, 320, 416)
DEVICES = (
    ("Auto (CUDA, then CPU)", "auto"),
    ("CPU", "cpu"),
    ("GPU 0", "0"),
    ("GPU 1", "1"),
)


def _eyebrow(text: str) -> QLabel:
    label = QLabel(text)
    label.setFont(_font(9, QFont.DemiBold, 1.3))
    label.setStyleSheet(f"color: {PALETTE['muted']};")
    return label


def _field_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setFont(_font(10))
    label.setStyleSheet(f"color: {PALETTE['muted']};")
    return label


def _count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(
        1
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


class ClassTable(QTableWidget):
    """Keep the split table from claiming Qt's 192 px default height."""

    def sizeHint(self) -> QSize:
        return QSize(280, 130)


def _percent(value) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number * 100:.0f}%" if number <= 1.0 else f"{number:.0f}%"


class TrainPage(QWidget):
    modelReady = Signal(str)
    installAiRequested = Signal()

    def __init__(self, paths: Paths, manifest: Manifest, runner, train_fn=train_classifier, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.paths = paths
        self.manifest = manifest
        self.runner = runner
        self.train_fn = train_fn
        self._history: list[dict] = []
        self._best: Path | None = None
        self._running = False
        self._has_crops = False
        self._dataset_ready = False
        self._available = False
        self._build()
        self.runner.finished.connect(self._on_finished)
        self.runner.failed.connect(self._on_failed)
        self.runner.progress.connect(self._on_progress)
        self.runner.event.connect(self._on_event)
        self.refresh()

    # ------------------------------------------------------------------ ui
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        self.scroll = scroll

        content = QWidget()
        content.setObjectName("transparent")
        column = QVBoxLayout(content)
        column.setContentsMargins(24, 16, 24, 20)
        column.setSpacing(14)
        scroll.setWidget(content)

        top = QHBoxLayout()
        top.setSpacing(16)
        top.addWidget(self._dataset_card(), 1)
        top.addWidget(self._training_card(), 1)
        column.addLayout(top, 1)
        column.addWidget(self._metrics_card())

    def _dataset_card(self) -> GlassCard:
        card = GlassCard(padding=16)
        card.body.setSpacing(9)
        card.body.addWidget(_eyebrow("DATASET"))

        title = QLabel("Class split")
        title.setFont(_font(15, QFont.DemiBold))
        title.setStyleSheet(f"color: {PALETTE['text']};")
        card.body.addWidget(title)
        caption = QLabel("80/20, deterministic, class-safe with seed 42.")
        caption.setFont(_font(10))
        caption.setStyleSheet(f"color: {PALETTE['muted']};")
        card.body.addWidget(caption)

        self.class_table = ClassTable(0, 3)
        self.class_table.setHorizontalHeaderLabels(["Class", "Train", "Val"])
        self.class_table.verticalHeader().setVisible(False)
        self.class_table.verticalHeader().setDefaultSectionSize(28)
        self.class_table.setShowGrid(False)
        self.class_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.class_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.class_table.setSelectionMode(QAbstractItemView.SingleSelection)
        header = self.class_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setHighlightSections(False)
        for column, alignment in (
            (0, Qt.AlignLeft | Qt.AlignVCenter),
            (1, Qt.AlignRight | Qt.AlignVCenter),
            (2, Qt.AlignRight | Qt.AlignVCenter),
        ):
            item = self.class_table.horizontalHeaderItem(column)
            if item is not None:
                item.setTextAlignment(alignment)
        self.class_table.setMinimumHeight(130)
        card.body.addWidget(self.class_table, 1)

        split = QWidget()
        split.setObjectName("transparent")
        split_layout = QVBoxLayout(split)
        split_layout.setContentsMargins(0, 0, 0, 0)
        split_layout.setSpacing(6)

        bar = QWidget()
        bar.setObjectName("transparent")
        bar.setFixedHeight(6)
        self.split_bar = QHBoxLayout(bar)
        self.split_bar.setContentsMargins(0, 0, 0, 0)
        self.split_bar.setSpacing(2)
        self.train_segment = QFrame()
        self.train_segment.setObjectName("splitTrain")
        self.val_segment = QFrame()
        self.val_segment.setObjectName("splitVal")
        for segment in (self.train_segment, self.val_segment):
            segment.setFixedHeight(6)
            segment.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.split_bar.addWidget(self.train_segment, 1)
        self.split_bar.addWidget(self.val_segment, 1)
        split_layout.addWidget(bar)

        labels = QHBoxLayout()
        labels.setContentsMargins(0, 0, 0, 0)
        labels.setSpacing(6)
        self.train_label = QLabel("Train · —")
        self.val_label = QLabel("Val · —")
        for label in (self.train_label, self.val_label):
            label.setFont(_font(10))
            label.setStyleSheet(f"color: {PALETTE['muted']};")
        self.val_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        labels.addWidget(self.train_label)
        labels.addStretch(1)
        labels.addWidget(self.val_label)
        split_layout.addLayout(labels)
        self.split_block = split
        card.body.addWidget(split)

        self.skipped_label = QLabel("")
        self.skipped_label.setWordWrap(True)
        self.skipped_label.setFont(_font(10))
        self.skipped_label.setStyleSheet(f"color: {PALETTE['amber']};")
        self.skipped_label.hide()
        card.body.addWidget(self.skipped_label)

        self.fallback_label = QLabel("")
        self.fallback_label.setWordWrap(True)
        self.fallback_label.setFont(_font(10))
        self.fallback_label.setStyleSheet(f"color: {PALETTE['amber']};")
        self.fallback_label.hide()
        card.body.addWidget(self.fallback_label)

        self.dataset_hint = QLabel("Build the dataset from crops to unlock training.")
        self.dataset_hint.setWordWrap(True)
        self.dataset_hint.setObjectName("caption")
        card.body.addWidget(self.dataset_hint)

        self.build_button = QPushButton("Build dataset")
        self.build_button.setFixedHeight(38)
        self.build_button.clicked.connect(self._build_dataset)
        card.body.addWidget(self.build_button)
        return card

    def _training_card(self) -> GlassCard:
        card = GlassCard(padding=16)
        card.body.setSpacing(9)
        card.body.addWidget(_eyebrow("TRAINING"))

        title = QLabel("Fine-tune YOLO classifier")
        title.setFont(_font(15, QFont.DemiBold))
        title.setStyleSheet(f"color: {PALETTE['text']};")
        card.body.addWidget(title)

        model_row = QHBoxLayout()
        model_row.setSpacing(10)
        model_col = QVBoxLayout()
        model_col.setSpacing(3)
        model_col.addWidget(_field_label("Base model"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(MODELS)
        self.model_combo.setMinimumHeight(36)
        self.model_combo.setAccessibleName("Base model")
        model_col.addWidget(self.model_combo)
        model_row.addLayout(model_col, 3)

        device_col = QVBoxLayout()
        device_col.setSpacing(3)
        device_col.addWidget(_field_label("Device"))
        self.device_combo = QComboBox()
        for label, value in DEVICES:
            self.device_combo.addItem(label, value)
        self.device_combo.setMinimumHeight(36)
        self.device_combo.setAccessibleName("Training device")
        device_col.addWidget(self.device_combo)
        model_row.addLayout(device_col, 2)
        card.body.addLayout(model_row)

        self.epochs_slider = SliderRow("Epochs", 1, 100, 30)
        card.body.addWidget(self.epochs_slider)

        size_row = QHBoxLayout()
        size_row.setSpacing(10)
        size_col = QVBoxLayout()
        size_col.setSpacing(3)
        size_col.addWidget(_field_label("Image size"))
        self.imgsz_combo = QComboBox()
        for size in IMAGE_SIZES:
            self.imgsz_combo.addItem(str(size), size)
        self.imgsz_combo.setCurrentIndex(1)
        self.imgsz_combo.setMinimumHeight(36)
        self.imgsz_combo.setAccessibleName("Training image size")
        size_col.addWidget(self.imgsz_combo)
        size_row.addLayout(size_col, 1)

        batch_col = QVBoxLayout()
        batch_col.setSpacing(3)
        batch_col.addWidget(_field_label("Batch"))
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(16)
        self.batch_spin.setMinimumHeight(36)
        self.batch_spin.setAccessibleName("Training batch size")
        batch_col.addWidget(self.batch_spin)
        size_row.addLayout(batch_col, 1)
        card.body.addLayout(size_row)

        card.body.addStretch(1)

        self.banner = Banner("", "warning")
        self.banner.setVisible(False)
        self.banner.actionClicked.connect(self.installAiRequested.emit)
        card.body.addWidget(self.banner)

        action = QHBoxLayout()
        action.setSpacing(8)
        self.start_button = QPushButton("Start training")
        self.start_button.setObjectName("primary")
        self.start_button.setIcon(svg_icon("spark", PALETTE["accent_ink"]))
        self.start_button.setMinimumHeight(40)
        self.start_button.clicked.connect(self._start)
        action.addWidget(self.start_button, 1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("ghost")
        self.cancel_button.setFixedHeight(34)
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self._cancel)
        action.addWidget(self.cancel_button)
        card.body.addLayout(action)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        card.body.addWidget(self.progress)
        return card

    def _metrics_card(self) -> GlassCard:
        card = GlassCard(padding=14)
        card.body.setSpacing(9)
        self.metrics_card = card

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(_eyebrow("LAST RUN"))
        head.addStretch(1)
        self.use_button = QPushButton("Use in inference")
        self.use_button.setFixedHeight(30)
        self.use_button.setEnabled(False)
        self.use_button.setToolTip("Send this checkpoint to the inference station")
        self.use_button.clicked.connect(self._use_model)
        head.addWidget(self.use_button)
        card.body.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(18)

        left = QVBoxLayout()
        left.setSpacing(8)
        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.metrics = {
            "top1": StatTile("Top-1", "—", compact=True),
            "top5": StatTile("Top-5", "—", compact=True),
            "epochs": StatTile("Epochs", "0", compact=True),
        }
        for tile in self.metrics.values():
            tiles.addWidget(tile, 1)
        left.addLayout(tiles)
        self.epoch_label = QLabel("No run yet. Build the dataset, then start training.")
        self.epoch_label.setWordWrap(True)
        self.epoch_label.setFont(_font(11))
        self.epoch_label.setStyleSheet(f"color: {PALETTE['muted']};")
        left.addWidget(self.epoch_label)
        self.best_label = QLabel("No checkpoint yet")
        self.best_label.setFont(_font(10))
        self.best_label.setStyleSheet(f"color: {PALETTE['muted']};")
        self.best_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.addWidget(self.best_label)
        body.addLayout(left, 1)

        right = QVBoxLayout()
        right.setSpacing(2)
        self.sparkline = Sparkline()
        self.sparkline.setMinimumHeight(58)
        right.addWidget(self.sparkline, 1)
        caption = QLabel("Top-1 accuracy by epoch")
        caption.setFont(_font(9))
        caption.setStyleSheet(f"color: {PALETTE['muted']};")
        right.addWidget(caption)
        body.addLayout(right, 1)
        card.body.addLayout(body)
        return card

    # --------------------------------------------------------------- state
    def refresh(self) -> None:
        self._has_crops = self._count_crops() > 0
        self._load_dataset_table()
        dataset = self.manifest.get("dataset") or {}
        skipped = dataset.get("skipped") if isinstance(dataset, dict) else []
        if skipped:
            names = ", ".join(
                self._display_name(str(name)) for name in skipped[:4]
            )
            suffix = f" and {len(skipped) - 4} more" if len(skipped) > 4 else ""
            self.skipped_label.setText(
                f"Skipped {names}{suffix}. A class needs at least 2 crops."
            )
            self.skipped_label.show()
        else:
            self.skipped_label.hide()

        crop = self.manifest.get("crop") or {}
        fallbacks = int(crop.get("fallbacks") or 0) if isinstance(crop, dict) else 0
        if fallbacks:
            self.fallback_label.setText(
                f"{fallbacks} full-frame fallbacks are in the split. They may teach "
                "backgrounds instead of animals."
            )
            self.fallback_label.show()
        else:
            self.fallback_label.hide()

        self._available, message = training_available()
        if not self._available:
            self.banner.set_message(message, "warning", action="Install AI Pack")
            self.banner.show()
        else:
            self.banner.hide()

        classes = self.class_table.rowCount()
        self.build_button.setEnabled(self._has_crops and not self._running)
        self.build_button.setText("Rebuild dataset" if classes else "Build dataset")
        if not self._running:
            self._load_training()
        self._update_start()

    def _species_map(self) -> dict[str, tuple[str, str]]:
        mapping: dict[str, tuple[str, str]] = {}
        records = self.manifest.get("species") or {}
        if isinstance(records, dict):
            for record in records.values():
                if not isinstance(record, dict):
                    continue
                folder = record.get("folder")
                if not folder:
                    continue
                mapping[str(folder)] = (
                    str(record.get("scientific_name") or folder.replace("_", " ").capitalize()),
                    str(record.get("common_name") or ""),
                )
        return mapping

    def _display_name(self, folder: str) -> str:
        scientific, _ = self._species_map().get(
            folder, (folder.replace("_", " ").capitalize(), "")
        )
        return scientific

    def _count_crops(self) -> int:
        if not self.paths.cropped_dir.exists():
            return 0
        return sum(
            1
            for path in self.paths.cropped_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    def _load_dataset_table(self) -> None:
        classes: list[str] = []
        names = self.manifest.get("dataset", {}).get("names") if isinstance(self.manifest.get("dataset"), dict) else None
        if isinstance(names, list):
            classes = [str(name) for name in names]
        elif (self.paths.dataset_dir / "classes.txt").exists():
            classes = [
                line.strip()
                for line in (self.paths.dataset_dir / "classes.txt").read_text().splitlines()
                if line.strip()
            ]
        if not classes and self.paths.train_dir.exists():
            classes = sorted(path.name for path in self.paths.train_dir.iterdir() if path.is_dir())

        names_map = self._species_map()
        self.class_table.blockSignals(True)
        self.class_table.setRowCount(0)
        total_train = total_val = 0
        for row, name in enumerate(classes):
            train = _count_images(self.paths.train_dir / name)
            val = _count_images(self.paths.val_dir / name)
            if train + val == 0:
                continue
            total_train += train
            total_val += val
            self.class_table.insertRow(self.class_table.rowCount())
            position = self.class_table.rowCount() - 1
            scientific, common = names_map.get(
                name, (name.replace("_", " ").capitalize(), "")
            )
            class_item = QTableWidgetItem(scientific)
            class_font = class_item.font()
            class_font.setItalic(True)
            class_item.setFont(class_font)
            if common:
                class_item.setToolTip(common)
            self.class_table.setItem(position, 0, class_item)
            train_item = QTableWidgetItem(str(train))
            train_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            val_item = QTableWidgetItem(str(val))
            val_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.class_table.setItem(position, 1, train_item)
            self.class_table.setItem(position, 2, val_item)
            self.class_table.setRowHeight(position, 30)
        self.class_table.blockSignals(False)

        self._dataset_ready = (
            self.class_table.rowCount() > 0 and total_train > 0 and total_val > 0
        )
        total = total_train + total_val
        self.split_bar.setStretch(0, max(1, total_train))
        self.split_bar.setStretch(1, max(1, total_val))
        self.train_label.setText(f"Train · {total_train}")
        self.val_label.setText(f"Val · {total_val}")
        self.split_block.setVisible(total > 0)
        if self._dataset_ready:
            noun = "class" if self.class_table.rowCount() == 1 else "classes"
            self.dataset_hint.setText(
                f"{self.class_table.rowCount()} {noun} · {total_train} train · "
                f"{total_val} validation images"
            )
        else:
            self.dataset_hint.setText("Build the dataset from crops to unlock training.")

    def _load_training(self) -> None:
        training = self.manifest.get("training") or {}
        if not isinstance(training, dict):
            training = {}
        history = training.get("history") or []
        self._history = [row for row in history if isinstance(row, dict)]
        top1 = training.get("top1")
        top5 = training.get("top5")
        self.metrics["top1"].set_value(_percent(top1))
        self.metrics["top5"].set_value(_percent(top5))
        self.metrics["epochs"].set_value(str(len(self._history)))
        self.sparkline.set_series(
            [float(row.get("top1") or 0.0) for row in self._history]
        )
        if self._history:
            last = self._history[-1]
            self.epoch_label.setText(
                f"Epoch {last.get('epoch', len(self._history))} of "
                f"{training.get('epochs') or len(self._history)} · "
                f"loss {float(last.get('loss') or 0.0):.2f}"
            )
        elif not self._running:
            self.epoch_label.setText(
                "No run yet. Build the dataset, then start training."
            )
        best = training.get("best")
        self._best = None
        if best:
            candidate = Path(str(best))
            if not candidate.is_absolute():
                candidate = self.paths.root / candidate
            self._best = candidate
            shown = str(best)
            self.best_label.setText(f"Best · {shown}")
            self.best_label.setToolTip(str(candidate))
        else:
            self.best_label.setText("No checkpoint yet")
            self.best_label.setToolTip("")
        self.use_button.setEnabled(self._best is not None and self._best.exists())

    def _update_start(self) -> None:
        self.start_button.setEnabled(
            self._dataset_ready and self._available and not self._running
        )
        self.start_button.setToolTip(
            ""
            if self.start_button.isEnabled()
            else (
                "Build the dataset first."
                if not self._dataset_ready
                else "Install requirements-train.txt to train a model."
            )
        )

    def _config(self) -> TrainConfig:
        device = self.device_combo.currentData() or "auto"
        size = int(self.imgsz_combo.currentData() or 224)
        return TrainConfig(
            base_model=self.model_combo.currentText(),
            epochs=self.epochs_slider.value(),
            imgsz=size,
            batch=self.batch_spin.value(),
            device=str(device),
        )

    # --------------------------------------------------------------- build
    def _build_dataset(self) -> None:
        if self._running or not self._has_crops:
            return
        self.build_button.setEnabled(False)
        self.build_button.setText("Building…")
        self.banner.hide()

        def job(ctx):
            ctx.log("INFO", "Building a deterministic train/validation split.")
            summary = build_dataset(self.paths, self.manifest)
            ctx.progress(100, f"{summary.classes} classes · {summary.train} train · {summary.val} val")
            return summary

        if not self.runner.start("train:dataset", job):
            self.build_button.setEnabled(True)
            self.build_button.setText("Build dataset")

    def _handle_dataset(self, summary) -> None:
        self.build_button.setText("Build dataset")
        self.build_button.setEnabled(self._has_crops)
        self.refresh()
        if isinstance(summary, DatasetSummary) and summary.skipped:
            self.banner.set_message(
                f"{len(summary.skipped)} classes had fewer than 2 crops and were "
                "left out of the split.",
                "warning",
            )
            self.banner.show()

    # ---------------------------------------------------------------- train
    def _start(self) -> None:
        if self._running or not self._dataset_ready or not self._available:
            return
        config = self._config()
        self._running = True
        self._history = []
        self.sparkline.set_series([])
        self.metrics["top1"].set_value("—")
        self.metrics["top5"].set_value("—")
        self.metrics["epochs"].set_value(f"0/{config.epochs}")
        self.epoch_label.setText("Starting the trainer…")
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_button.setVisible(True)
        self.cancel_button.setEnabled(True)
        self.start_button.setEnabled(False)
        self.start_button.setText("Training…")
        self.build_button.setEnabled(False)

        def job(ctx):
            return self.train_fn(self.paths, self.manifest, config, ctx=ctx)

        if not self.runner.start("train:run", job):
            self._running = False
            self.start_button.setText("Start training")
            self.cancel_button.hide()
            self.progress.hide()
            self._update_start()

    def _cancel(self) -> None:
        if not self._running:
            return
        self.cancel_button.setEnabled(False)
        self.epoch_label.setText("Stopping after the current epoch…")
        self.runner.cancel()

    def _reset_run_ui(self) -> None:
        self._running = False
        self.progress.hide()
        self.cancel_button.hide()
        self.start_button.setText("Start training")
        self.build_button.setEnabled(self._has_crops)
        self._update_start()

    def _on_progress(self, key: str, percent: int, message: str) -> None:
        if key != "train:run":
            return
        self.progress.show()
        self.progress.setValue(max(0, min(100, int(percent))))
        if message:
            self.epoch_label.setText(message)

    def _on_event(self, key: str, name: str, payload) -> None:
        if key != "train:run" or name != "epoch" or not isinstance(payload, dict):
            return
        self._history.append(payload)
        top1 = float(payload.get("top1") or 0.0)
        top5 = float(payload.get("top5") or 0.0)
        self.metrics["top1"].set_value(_percent(top1))
        self.metrics["top5"].set_value(_percent(top5))
        self.metrics["epochs"].set_value(
            f"{int(payload.get('epoch') or len(self._history))}/{self.epochs_slider.value()}"
        )
        self.sparkline.set_series(
            [float(row.get("top1") or 0.0) for row in self._history]
        )
        self.epoch_label.setText(
            f"Epoch {int(payload.get('epoch') or len(self._history))} of "
            f"{self.epochs_slider.value()} · loss "
            f"{float(payload.get('loss') or 0.0):.2f}"
        )

    def _on_finished(self, key: str, result) -> None:
        if key == "train:dataset":
            self._handle_dataset(result)
            return
        if key != "train:run":
            return
        self._reset_run_ui()
        self.refresh()
        if isinstance(result, TrainResult):
            if result.cancelled:
                self.banner.set_message(
                    "Training stopped. The latest checkpoint was kept.", "warning"
                )
                self.banner.show()
            elif result.best is not None:
                self.banner.set_message(
                    f"Training finished. Top-1 {_percent(result.top1)}. "
                    "The best checkpoint is ready for inference.",
                    "success",
                )
                self.banner.show()

    def _on_failed(self, key: str, message: str, detail: str) -> None:
        if key == "train:dataset":
            self.build_button.setEnabled(self._has_crops)
            self.build_button.setText("Build dataset")
        elif key == "train:run":
            self._reset_run_ui()
        else:
            return
        self.banner.set_message(message, "danger")
        self.banner.show()

    def _use_model(self) -> None:
        if self._best is not None and self._best.exists():
            self.modelReady.emit(str(self._best))
