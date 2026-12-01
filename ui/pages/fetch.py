"""Fetch station: region search, species preview and download."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pipeline import Place, SpeciesPreview, TaxonChoice, download_photos
from project import Manifest, Paths, RegionSpec
from ui.controls import SliderRow, ToggleSwitch
from ui.theme import PALETTE
from ui.widgets import Banner, EmptyState, GlassCard, _font


def _eyebrow(text: str) -> QLabel:
    label = QLabel(text)
    label.setFont(_font(9, QFont.DemiBold, 1.3))
    label.setStyleSheet(f"color: {PALETTE['muted']};")
    return label


class FetchPage(QWidget):
    resetRequested = Signal()

    def __init__(self, paths: Paths, manifest: Manifest, client, runner, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.paths = paths
        self.manifest = manifest
        self.client = client
        self.runner = runner

        self._selected_place: Place | None = None
        self._taxon: TaxonChoice | None = None
        self._preview: list[SpeciesPreview] = []
        self._locked = False
        self._running = False
        self._download_total = 0

        self._build()
        self.runner.finished.connect(self._on_finished)
        self.runner.failed.connect(self._on_failed)
        self.runner.progress.connect(self._on_progress)
        self.refresh()

    # ------------------------------------------------------------------ ui
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 18, 24, 22)
        outer.setSpacing(10)

        self.lock_bar = QWidget()
        lock_layout = QHBoxLayout(self.lock_bar)
        lock_layout.setContentsMargins(0, 0, 0, 0)
        lock_layout.setSpacing(8)
        self.lock_banner = Banner("", "warning")
        self.lock_banner.show()
        lock_layout.addWidget(self.lock_banner, 1)
        self.reset_button = QPushButton("Reset workspace")
        self.reset_button.setObjectName("ghost")
        self.reset_button.setFixedHeight(38)
        self.reset_button.clicked.connect(lambda: self.resetRequested.emit())
        lock_layout.addWidget(self.reset_button, 0, Qt.AlignTop)
        self.lock_bar.hide()
        outer.addWidget(self.lock_bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll = scroll
        outer.addWidget(scroll, 1)

        content = QWidget()
        content.setObjectName("transparent")
        body = QHBoxLayout(content)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(16)
        scroll.setWidget(content)

        left = QWidget()
        left.setFixedWidth(380)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(14)
        left_layout.addWidget(self._region_card())
        left_layout.addWidget(self._sample_card())
        left_layout.addStretch(1)
        body.addWidget(left)

        body.addWidget(self._preview_card(), 1)

    def _region_card(self) -> GlassCard:
        card = GlassCard(padding=18)
        card.body.setSpacing(10)
        card.body.addWidget(_eyebrow("REGION"))

        search = QHBoxLayout()
        search.setSpacing(8)
        self.place_input = QLineEdit()
        self.place_input.setPlaceholderText("Search a place, e.g. Serengeti")
        self.place_input.setAccessibleName("iNaturalist place search")
        self.place_input.returnPressed.connect(self._search_places)
        self.search_button = QPushButton("Search")
        self.search_button.setFixedHeight(36)
        self.search_button.setMinimumWidth(78)
        self.search_button.clicked.connect(self._search_places)
        search.addWidget(self.place_input, 1)
        search.addWidget(self.search_button)
        card.body.addLayout(search)

        self.place_list = QListWidget()
        self.place_list.setMinimumHeight(0)
        self.place_list.setMaximumHeight(148)
        self.place_list.setVisible(False)
        self.place_list.currentRowChanged.connect(self._place_chosen)
        card.body.addWidget(self.place_list)

        manual = QHBoxLayout()
        manual.setSpacing(8)
        manual_label = QLabel("Enter a bounding box manually")
        manual_label.setFont(_font(12))
        manual_label.setStyleSheet(f"color: {PALETTE['muted']};")
        self.manual_toggle = ToggleSwitch()
        self.manual_toggle.setAccessibleName("Enter a bounding box manually")
        self.manual_toggle.toggled.connect(self._manual_toggled)
        manual.addWidget(manual_label)
        manual.addStretch(1)
        manual.addWidget(self.manual_toggle)
        card.body.addLayout(manual)

        self.manual_panel = QWidget()
        grid = QGridLayout(self.manual_panel)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        self.sw_lat = self._bbox_field("South latitude", "-2.50")
        self.ne_lat = self._bbox_field("North latitude", "-1.40")
        self.sw_lng = self._bbox_field("West longitude", "34.20")
        self.ne_lng = self._bbox_field("East longitude", "35.30")
        cells = (
            ("South", self.sw_lat, 0, 0),
            ("North", self.ne_lat, 0, 1),
            ("West", self.sw_lng, 2, 0),
            ("East", self.ne_lng, 2, 1),
        )
        for text, field, row, column in cells:
            label = QLabel(text)
            label.setFont(_font(10))
            label.setStyleSheet(f"color: {PALETTE['muted']};")
            grid.addWidget(label, row, column)
            grid.addWidget(field, row + 1, column)
        self.manual_panel.setVisible(False)
        card.body.addWidget(self.manual_panel)

        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFixedHeight(1)
        card.body.addWidget(divider)

        card.body.addWidget(_eyebrow("FILTER BY TAXON"))

        taxon_search = QHBoxLayout()
        taxon_search.setSpacing(8)
        self.taxon_input = QLineEdit()
        self.taxon_input.setPlaceholderText("Optional, e.g. Lion")
        self.taxon_input.setAccessibleName("Taxon filter search")
        self.taxon_input.returnPressed.connect(self._search_taxa)
        self.taxon_button = QPushButton("Find")
        self.taxon_button.setFixedHeight(36)
        self.taxon_button.setMinimumWidth(66)
        self.taxon_button.clicked.connect(self._search_taxa)
        taxon_search.addWidget(self.taxon_input, 1)
        taxon_search.addWidget(self.taxon_button)
        card.body.addLayout(taxon_search)

        self.taxon_list = QListWidget()
        self.taxon_list.setMaximumHeight(96)
        self.taxon_list.setVisible(False)
        self.taxon_list.itemClicked.connect(self._taxon_chosen)
        card.body.addWidget(self.taxon_list)

        self.taxon_hint = QLabel("")
        self.taxon_hint.setFont(_font(11))
        self.taxon_hint.setStyleSheet(f"color: {PALETTE['muted']};")
        self.taxon_hint.hide()
        card.body.addWidget(self.taxon_hint)

        self.taxon_chip = QWidget()
        chip = QHBoxLayout(self.taxon_chip)
        chip.setContentsMargins(0, 0, 0, 0)
        chip.setSpacing(6)
        self.taxon_chip_label = QLabel("")
        self.taxon_chip_label.setObjectName("valueChip")
        self.taxon_chip_label.setFont(_font(10, QFont.DemiBold))
        remove = QPushButton("×")
        remove.setObjectName("ghost")
        remove.setFixedSize(24, 24)
        remove.setToolTip("Remove the taxon filter")
        remove.setAccessibleName("Remove taxon filter")
        remove.clicked.connect(self._clear_taxon)
        chip.addWidget(self.taxon_chip_label)
        chip.addWidget(remove)
        chip.addStretch(1)
        self.taxon_chip.hide()
        card.body.addWidget(self.taxon_chip)
        return card

    @staticmethod
    def _bbox_field(name: str, placeholder: str) -> QLineEdit:
        field = QLineEdit()
        field.setPlaceholderText(placeholder)
        field.setAccessibleName(name)
        return field

    def _sample_card(self) -> GlassCard:
        card = GlassCard(padding=18)
        card.body.setSpacing(8)
        card.body.addWidget(_eyebrow("SAMPLE"))

        self.cap_slider = SliderRow("Photos per species", 10, 100, 60)
        self.max_species_slider = SliderRow("Species to preview", 5, 100, 40)
        self.min_obs_slider = SliderRow("Minimum observations", 1, 100, 8)
        card.body.addWidget(self.cap_slider)
        card.body.addWidget(self.max_species_slider)
        card.body.addWidget(self.min_obs_slider)

        licence = QHBoxLayout()
        licence.setSpacing(8)
        text = QVBoxLayout()
        text.setSpacing(0)
        title = QLabel("Licensed photos only")
        title.setFont(_font(12))
        title.setStyleSheet(f"color: {PALETTE['text']};")
        hint = QLabel("Creative Commons, no ND")
        hint.setFont(_font(10))
        hint.setStyleSheet(f"color: {PALETTE['muted']};")
        text.addWidget(title)
        text.addWidget(hint)
        self.licensed_toggle = ToggleSwitch()
        self.licensed_toggle.setChecked(True)
        self.licensed_toggle.setAccessibleName("Licensed photos only")
        licence.addLayout(text)
        licence.addStretch(1)
        licence.addWidget(self.licensed_toggle)
        card.body.addLayout(licence)

        note = QLabel(
            "One photo per observation keeps related shots on the same side "
            "of the split."
        )
        note.setWordWrap(True)
        note.setFont(_font(10))
        note.setStyleSheet(f"color: {PALETTE['muted']};")
        card.body.addWidget(note)
        return card

    def _preview_card(self) -> GlassCard:
        card = GlassCard(padding=18)
        card.body.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(_eyebrow("SPECIES IN THIS REGION"))
        head.addStretch(1)
        self._preview_button = QPushButton("Preview species")
        self._preview_button.setFixedHeight(32)
        self._preview_button.clicked.connect(self._preview_species)
        head.addWidget(self._preview_button, 0, Qt.AlignVCenter)
        note = QLabel("Research grade")
        note.setObjectName("caption")
        head.addWidget(note)
        card.body.addLayout(head)

        self.error_banner = Banner("", "warning")
        card.body.addWidget(self.error_banner)

        self.preview_stack = QStackedWidget()
        self.preview_stack.setMinimumHeight(300)

        self.empty_state = EmptyState(
            "Search a place to see its species",
            "Preview lists what people have photographed nearby, with counts "
            "high enough to train on.",
        )
        self.preview_stack.addWidget(self.empty_state)

        self.species_table = QTableWidget(0, 3)
        self.species_table.setHorizontalHeaderLabels(["Species", "Common name", "Obs."])
        self.species_table.verticalHeader().setVisible(False)
        self.species_table.setShowGrid(False)
        self.species_table.setAlternatingRowColors(False)
        self.species_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.species_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.species_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.species_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setHighlightSections(False)
        for column, alignment in (
            (0, Qt.AlignLeft | Qt.AlignVCenter),
            (1, Qt.AlignLeft | Qt.AlignVCenter),
            (2, Qt.AlignRight | Qt.AlignVCenter),
        ):
            header_item = self.species_table.horizontalHeaderItem(column)
            if header_item is not None:
                header_item.setTextAlignment(alignment)
        self.species_table.itemChanged.connect(self._selection_changed)
        self.preview_stack.addWidget(self.species_table)
        self.preview_stack.setCurrentWidget(self.empty_state)
        card.body.addWidget(self.preview_stack, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        card.body.addWidget(self.progress)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.selection_label = QLabel("No species selected")
        self.selection_label.setObjectName("caption")
        self.selection_label.setWordWrap(True)
        footer.addWidget(self.selection_label, 1)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("ghost")
        self.cancel_button.setFixedHeight(38)
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self._cancel)
        footer.addWidget(self.cancel_button)

        self.download_button = QPushButton("Download photos")
        self.download_button.setObjectName("primary")
        self.download_button.setMinimumWidth(168)
        self.download_button.setEnabled(False)
        self.download_button.clicked.connect(self._download)
        footer.addWidget(self.download_button)
        card.body.addLayout(footer)
        return card

    # ------------------------------------------------------------- region
    def _search_places(self) -> None:
        query = self.place_input.text().strip()
        if not query:
            self._show_error("Type a place name first.")
            return
        self._hide_error()
        self.search_button.setEnabled(False)
        if not self.runner.start(
            "fetch:places", lambda ctx: self.client.search_places(query, limit=8)
        ):
            self.search_button.setEnabled(True)

    def _handle_places(self, places) -> None:
        self.search_button.setEnabled(True)
        self.place_list.clear()
        for place in places:
            item = QListWidgetItem(place.display_name or place.name)
            item.setData(Qt.UserRole, place)
            item.setToolTip(place.display_name or place.name)
            self.place_list.addItem(item)
        self.place_list.setVisible(bool(places))
        if places:
            self.place_list.setFixedHeight(min(148, 8 + 36 * len(places)))
        if not places:
            self._selected_place = None
            self._show_error("No places matched that search. Try a broader name.")
            return
        self.place_list.setCurrentRow(0)

    def _place_chosen(self, row: int) -> None:
        if row < 0:
            return
        item = self.place_list.item(row)
        if item is None:
            return
        place = item.data(Qt.UserRole)
        if not isinstance(place, Place):
            return
        self._selected_place = place
        if place.bbox is not None:
            south, west, north, east = place.bbox
            self.sw_lat.setText(f"{south:.4f}")
            self.sw_lng.setText(f"{west:.4f}")
            self.ne_lat.setText(f"{north:.4f}")
            self.ne_lng.setText(f"{east:.4f}")
        if self.manual_toggle.isChecked():
            self.manual_toggle.setChecked(False)
        self._hide_error()

    def _manual_toggled(self, checked: bool) -> None:
        self.manual_panel.setVisible(bool(checked))
        if checked and self._selected_place is not None:
            place = self._selected_place
            if place.bbox is not None and not self.sw_lat.text().strip():
                south, west, north, east = place.bbox
                self.sw_lat.setText(f"{south:.4f}")
                self.sw_lng.setText(f"{west:.4f}")
                self.ne_lat.setText(f"{north:.4f}")
                self.ne_lng.setText(f"{east:.4f}")

    def selected_region(self) -> RegionSpec | None:
        taxon_id = self._taxon.id if self._taxon is not None else None
        taxon_name = self._taxon.name if self._taxon is not None else None
        if self.manual_toggle.isChecked():
            south = self._number(self.sw_lat, "south latitude")
            west = self._number(self.sw_lng, "west longitude")
            north = self._number(self.ne_lat, "north latitude")
            east = self._number(self.ne_lng, "east longitude")
            name = self._selected_place.name if self._selected_place else "Custom region"
            return RegionSpec(
                name=name,
                bbox=(south, west, north, east),
                taxon_id=taxon_id,
                taxon_name=taxon_name,
            )
        place = self._selected_place
        if place is None:
            return None
        return RegionSpec(
            name=place.name,
            place_id=place.id,
            bbox=place.bbox,
            taxon_id=taxon_id,
            taxon_name=taxon_name,
        )

    @staticmethod
    def _number(field: QLineEdit, label: str) -> float:
        text = field.text().strip().replace(",", ".")
        if not text:
            raise ValueError(f"Enter the {label}.")
        try:
            return float(text)
        except ValueError as exc:
            raise ValueError(f"The {label} must be a number.") from exc

    # -------------------------------------------------------------- taxon
    def _search_taxa(self) -> None:
        query = self.taxon_input.text().strip()
        if not query:
            return
        self.taxon_hint.hide()
        self.taxon_list.hide()
        if not self.runner.start(
            "fetch:taxa", lambda ctx: self.client.search_taxa(query, limit=8)
        ):
            return

    def _handle_taxa(self, taxa) -> None:
        self.taxon_list.clear()
        for taxon in taxa:
            label = f"{taxon.common_name} · {taxon.name}" if taxon.common_name != taxon.name else taxon.name
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, taxon)
            self.taxon_list.addItem(item)
        self.taxon_list.setVisible(bool(taxa))
        if not taxa:
            self.taxon_hint.setText("No taxon matched that name.")
            self.taxon_hint.show()

    def _taxon_chosen(self, item: QListWidgetItem) -> None:
        taxon = item.data(Qt.UserRole)
        if not isinstance(taxon, TaxonChoice):
            return
        self._taxon = taxon
        self.taxon_chip_label.setText(
            f"{taxon.common_name} · {taxon.name}"
            if taxon.common_name != taxon.name
            else taxon.name
        )
        self.taxon_chip.show()
        self.taxon_list.hide()
        self.taxon_input.clear()

    def _clear_taxon(self) -> None:
        self._taxon = None
        self.taxon_chip.hide()

    # ------------------------------------------------------------ preview
    def _preview_species(self) -> None:
        try:
            region = self.selected_region()
        except ValueError as exc:
            self._show_error(str(exc))
            return
        if region is None:
            self._show_error("Search for a place, or switch on manual coordinates.")
            return
        self._hide_error()
        self.preview_button.setEnabled(False)
        minimum = self.min_obs_slider.value()
        maximum = self.max_species_slider.value()
        started = self.runner.start(
            "fetch:preview",
            lambda ctx: self.client.preview_species(
                region, min_observations=minimum, max_species=maximum
            ),
        )
        if not started:
            self.preview_button.setEnabled(True)

    def _handle_preview(self, species) -> None:
        self.preview_button.setEnabled(True)
        self._preview = list(species)
        self._populate_table()
        if self._preview:
            self.preview_stack.setCurrentWidget(self.species_table)
        else:
            self.empty_state.set_text(
                "No species met the threshold",
                "Lower minimum observations or widen the region, then preview again.",
            )
            self.preview_stack.setCurrentWidget(self.empty_state)
        self._update_selection()

    def _populate_table(self) -> None:
        self.species_table.blockSignals(True)
        self.species_table.setRowCount(0)
        for row, species in enumerate(self._preview):
            self.species_table.insertRow(row)
            name = QTableWidgetItem(species.scientific_name)
            name.setFlags(
                Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable
            )
            name.setCheckState(Qt.Checked)
            name.setData(Qt.UserRole, species)
            font = name.font()
            font.setItalic(True)
            name.setFont(font)
            common = QTableWidgetItem(species.common_name)
            observed = QTableWidgetItem(f"{species.observed:,}")
            observed.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.species_table.setItem(row, 0, name)
            self.species_table.setItem(row, 1, common)
            self.species_table.setItem(row, 2, observed)
            self.species_table.setRowHeight(row, 34)
        self.species_table.blockSignals(False)

    def checked_species(self) -> list[SpeciesPreview]:
        selected: list[SpeciesPreview] = []
        for row in range(self.species_table.rowCount()):
            item = self.species_table.item(row, 0)
            if item is not None and item.checkState() == Qt.Checked:
                species = item.data(Qt.UserRole)
                if isinstance(species, SpeciesPreview):
                    selected.append(species)
        return selected

    def _selection_changed(self, item) -> None:
        self._update_selection()

    def _update_selection(self) -> None:
        checked = self.checked_species()
        if self._locked:
            downloads = self.manifest.get("downloads") or []
            noun = "photo is" if len(downloads) == 1 else "photos are"
            self.selection_label.setText(
                f"{len(downloads)} {noun} already in this workspace."
            )
            self.download_button.setEnabled(False)
            self.download_button.setText("Workspace locked")
            return
        if not checked:
            self.selection_label.setText("No species selected")
            self.download_button.setEnabled(False)
            self.download_button.setText("Download photos")
            return
        cap = self.cap_slider.value()
        total = sum(max(1, min(cap, species.observed or cap)) for species in checked)
        self.selection_label.setText(
            f"{len(checked)} species · up to {total} photos"
        )
        self.download_button.setText(f"Download {len(checked)} species")
        self.download_button.setEnabled(not self._running)

    # ----------------------------------------------------------- download
    def _download(self) -> None:
        if self._running or self._locked:
            return
        species = self.checked_species()
        if not species:
            return
        try:
            region = self.selected_region()
        except ValueError as exc:
            self._show_error(str(exc))
            return
        if region is None:
            self._show_error("Choose a region before downloading.")
            return
        cap = self.cap_slider.value()
        licensed = self.licensed_toggle.isChecked()
        self._running = True
        self._hide_error()
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_button.setVisible(True)
        self.cancel_button.setEnabled(True)
        self.download_button.setEnabled(False)
        self.download_button.setText(f"Downloading {len(species)} of {cap}…")
        self.selection_label.setText(
            f"Downloading {len(species)} of {cap} · one photo per observation"
        )
        started = self.runner.start(
            "fetch:download",
            lambda ctx: download_photos(
                self.paths,
                self.manifest,
                self.client,
                region,
                species,
                cap=cap,
                licensed_only=licensed,
                ctx=ctx,
            ),
        )
        if not started:
            self._reset_download_ui()

    def _cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self.selection_label.setText("Stopping after the current photo…")
        self.runner.cancel()

    def _handle_download(self, summary) -> None:
        downloaded = int(getattr(summary, "downloaded", 0) or 0)
        failed = int(getattr(summary, "failed", 0) or 0)
        skipped = int(getattr(summary, "skipped", 0) or 0)
        self.progress.setValue(100)
        self._reset_download_ui()
        if downloaded:
            message = f"Downloaded {downloaded} photos"
            if skipped:
                message += f", skipped {skipped} already here"
            if failed:
                message += f", {failed} unreadable"
            message += ". Attribution is recorded in CREDITS.csv."
            self.error_banner.set_message(message, "success")
            self.error_banner.show()
        elif not failed:
            self.error_banner.set_message(
                "Nothing new to download. The workspace already has these photos.",
                "info",
            )
            self.error_banner.show()
        self.refresh()
        self._update_selection()

    def _reset_download_ui(self) -> None:
        self._running = False
        self.progress.hide()
        self.cancel_button.hide()
        self.download_button.setEnabled(not self._locked)
        self.download_button.setText("Download photos")

    def _on_progress(self, key: str, percent: int, message: str) -> None:
        if key != "fetch:download":
            return
        self.progress.show()
        self.progress.setValue(max(0, min(100, int(percent))))
        if message:
            self.selection_label.setText(message)

    def _on_finished(self, key: str, result) -> None:
        if key == "fetch:places":
            self._handle_places(result or [])
        elif key == "fetch:taxa":
            self._handle_taxa(result or [])
        elif key == "fetch:preview":
            self._handle_preview(result or [])
        elif key == "fetch:download":
            self._handle_download(result)

    def _on_failed(self, key: str, message: str, detail: str) -> None:
        if not key.startswith("fetch:"):
            return
        if key == "fetch:places":
            self.search_button.setEnabled(True)
        elif key == "fetch:preview":
            self.preview_button.setEnabled(True)
        elif key == "fetch:download":
            self._reset_download_ui()
        self._show_error(message)

    # ------------------------------------------------------------- status
    def _show_error(self, message: str) -> None:
        self.error_banner.set_message(message, "warning")
        self.error_banner.show()

    def _hide_error(self) -> None:
        self.error_banner.hide()

    def refresh(self) -> None:
        downloads = self.manifest.get("downloads") or []
        self._locked = bool(downloads)
        if self._locked:
            region = self.manifest.get("region") or {}
            name = region.get("name") or "This workspace"
            species = self.manifest.get("species") or {}
            photo_noun = "photo" if len(downloads) == 1 else "photos"
            self.lock_banner.set_message(
                f"{name} already has {len(downloads)} {photo_noun} across "
                f"{len(species)} species. Reset the workspace to fetch another region.",
                "warning",
            )
            self.lock_bar.show()
            self.empty_state.set_text(
                "This workspace already has photos",
                "Reset the workspace from the banner above before fetching a new region.",
            )
            for widget in (
                self.place_input,
                self.search_button,
                self.place_list,
                self.manual_toggle,
                self.sw_lat,
                self.sw_lng,
                self.ne_lat,
                self.ne_lng,
                self.taxon_input,
                self.taxon_button,
                self.cap_slider,
                self.max_species_slider,
                self.min_obs_slider,
                self.licensed_toggle,
            ):
                widget.setEnabled(False)
            self.preview_button.setEnabled(False)
            self.download_button.setEnabled(False)
            self.species_table.setEnabled(False)
            self._update_selection()
        else:
            self.lock_bar.hide()
            for widget in (
                self.place_input,
                self.search_button,
                self.place_list,
                self.manual_toggle,
                self.sw_lat,
                self.sw_lng,
                self.ne_lat,
                self.ne_lng,
                self.taxon_input,
                self.taxon_button,
                self.cap_slider,
                self.max_species_slider,
                self.min_obs_slider,
                self.licensed_toggle,
            ):
                widget.setEnabled(True)
            self.preview_button.setEnabled(True)
            self.species_table.setEnabled(True)
            if not self._running:
                self._update_selection()

    # preview_button is created inside the preview card after the region card.
    @property
    def preview_button(self) -> QPushButton:
        return self._preview_button
