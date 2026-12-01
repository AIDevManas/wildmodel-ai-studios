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
        return [Place(46551, "Serengeti", "Serengeti, TZ, MA", (-2.5, 34.2, -1.4, 35.3))]

    def search_taxa(self, query, limit=8):
        return []

    def preview_species(self, region, min_observations=8, max_species=40):
        return [SpeciesPreview(41964, "Panthera leo", "Lion", 1384, None)]


def test_search_and_preview_populate_the_page(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    page = FetchPage(paths, Manifest.load(paths.manifest_path), FakeClient(), FakeRunner())
    page.place_input.setText("Serengeti")
    page.search_button.click()
    assert page.place_list.count() == 1
    page.place_list.setCurrentRow(0)
    assert page.selected_region().place_id == 46551
    page.preview_button.click()
    assert page.species_table.rowCount() == 1
    assert "1 species" in page.selection_label.text()


def test_manual_bbox_validation_shows_inline_error(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    page = FetchPage(paths, Manifest.load(paths.manifest_path), FakeClient(), FakeRunner())
    page.manual_toggle.setChecked(True)
    page.sw_lat.setText("10")
    page.sw_lng.setText("10")
    page.ne_lat.setText("5")
    page.ne_lng.setText("12")
    page.preview_button.click()
    assert "south" in page.error_banner.text().lower()
