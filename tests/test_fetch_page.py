import pytest
from PySide6.QtCore import QObject, Signal
from ui.pages.fetch import FetchPage
from project import Manifest, Paths
from pipeline import Place, SpeciesPreview


class FakeRunner(QObject):
    busyChanged = Signal(bool)
    progress = Signal(str, int, str)
    log = Signal(str, str)
    event = Signal(str, str, object)
    finished = Signal(str, object)
    failed = Signal(str, str, str)

    def __init__(self):
        super().__init__()
        self.busy = False
        self.calls = []

    def start(self, key, fn):
        self.calls.append(key)
        from project import TaskContext
        result = fn(TaskContext())
        self.finished.emit(key, result)
        return True

    def cancel(self):
        pass


class FakeClient:
    def search_places(self, query, limit=8):
        return [
            Place(46551, "Serengeti", "Serengeti, TZ, MA", (-2.5, 34.2, -1.4, 35.3)),
            Place(51000, "Ngorongoro", "Ngorongoro, TZ", (-3.3, 34.9, -2.4, 36.0)),
        ]

    def search_taxa(self, query, limit=8):
        return []

    def preview_species(self, region, min_observations=8, max_species=40):
        if region.place_id == 51000:
            return [SpeciesPreview(41965, "Acinonyx jubatus", "Cheetah", 420, None)]
        return [SpeciesPreview(41964, "Panthera leo", "Lion", 1384, None)]


def test_search_and_clicking_region_automatically_displays_species(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    page = FetchPage(
        paths,
        Manifest.load(paths.manifest_path),
        FakeClient(),
        FakeRunner(),
        fetch_tiles=False,
    )
    page.place_input.setText("Serengeti")
    page.search_button.click()
    assert page.place_list.count() == 2
    assert page.selected_region().place_id == 46551
    assert page.species_table.rowCount() == 1
    assert page.species_table.item(0, 0).text() == "Panthera leo"
    assert "1 species" in page.selection_label.text()

    page.place_list.setCurrentRow(1)
    assert page.selected_region().place_id == 51000
    assert page.species_table.item(0, 0).text() == "Acinonyx jubatus"


def test_manual_bbox_validation_shows_inline_error(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    page = FetchPage(
        paths,
        Manifest.load(paths.manifest_path),
        FakeClient(),
        FakeRunner(),
        fetch_tiles=False,
    )
    page.manual_toggle.setChecked(True)
    page.sw_lat.setText("10")
    page.sw_lng.setText("10")
    page.ne_lat.setText("5")
    page.ne_lng.setText("12")
    page.ne_lng.editingFinished.emit()
    assert "south" in page.error_banner.text().lower()


def test_map_draw_box_and_expand_auto_preview(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    runner = FakeRunner()
    page = FetchPage(
        paths,
        Manifest.load(paths.manifest_path),
        FakeClient(),
        runner,
        fetch_tiles=False,
    )
    page.expand_map_button.setChecked(True)
    assert page.preview_card.isHidden() is True
    page.expand_map_button.setChecked(False)
    assert page.preview_card.isHidden() is False

    page.draw_box_button.setChecked(True)
    assert page.map_widget.draw_mode() is True
    page.map_widget.bboxSelected.emit(-2.5, 34.2, -1.4, 35.3)
    assert page.draw_box_button.isChecked() is False
    drawn = page.selected_region()
    assert drawn.name == "Map selection"
    assert drawn.bbox == (-2.5, 34.2, -1.4, 35.3)
    assert "fetch:preview" in runner.calls
    assert page.species_table.rowCount() == 1
