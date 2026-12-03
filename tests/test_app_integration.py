import cv2
import numpy as np

import app
from detector import _megadetector_available
from project import Manifest, Paths, reset_workspace
from ui.pages.crop import CropPage
from ui.pages.fetch import FetchPage
from ui.pages.infer import InferPage
from ui.pages.train import TrainPage


def test_build_pages_returns_the_four_steps(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "WORKSPACE_DIR", tmp_path / "wildlife_project")
    window = app.create_window()
    assert [type(page) for page in window.pages] == [
        FetchPage,
        CropPage,
        TrainPage,
        InferPage,
    ]
    assert window.windowTitle() == "MANAS AUTOMATIONS — WildModel AI Studios"
    assert window.rail._buttons[0].is_active


def test_show_page_refreshes_crop_and_train_after_new_files(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "WORKSPACE_DIR", tmp_path / "wildlife_project")
    window = app.create_window()
    fetch, crop, train, infer = window.pages

    assert crop.run_button.isEnabled() is False
    raw_species = window.paths.raw_dir / "panthera_leo"
    raw_species.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(raw_species / "1.jpg"), np.zeros((40, 40, 3), np.uint8))

    window.show_page(1)
    assert crop.run_button.isEnabled() is True
    assert crop.tiles["images"].value_label.text() == "1"

    crop_species = window.paths.cropped_dir / "panthera_leo"
    crop_species.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(crop_species / "1.jpg"), np.zeros((32, 32, 3), np.uint8))
    cv2.imwrite(str(crop_species / "2.jpg"), np.zeros((32, 32, 3), np.uint8))

    window.show_page(2)
    assert train.build_button.isEnabled() is True

    ckpt = window.paths.runs_dir / "run-01" / "weights" / "best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"pt")
    window.show_page(3)
    assert infer.model_edit.text().endswith("best.pt")


def test_log_drawer_close_button_collapses_and_does_not_reopen(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "WORKSPACE_DIR", tmp_path / "wildlife_project")
    window = app.create_window()
    window.set_reduce_motion(True)
    window.toggle_log()
    assert window.log_drawer.expanded is True

    window.log_drawer.close_button.click()
    assert window.log_drawer.expanded is False

    window.append_log("INFO", "sample message")
    window.log_drawer.copy_button.click()
    assert "sample message" in qapp.clipboard().text()


def test_fetch_download_button_stays_visible_at_minimum_window_size(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "WORKSPACE_DIR", tmp_path / "wildlife_project")
    window = app.create_window()
    window.resize(1120, 720)
    window.show()
    qapp.processEvents()

    fetch = window.pages[0]
    from pipeline import Place, SpeciesPreview

    fetch._handle_places(
        [
            Place(1, "Serengeti", "Serengeti National Park, TZ", (-2.5, 34.2, -1.4, 35.3)),
            Place(2, "Ngorongoro", "Ngorongoro Conservation Area, TZ", (-3.3, 34.9, -2.4, 36.0)),
            Place(3, "Maasai Mara", "Maasai Mara National Reserve, KE", (-1.5, 34.8, -1.2, 35.3)),
        ]
    )
    fetch._handle_preview(
        [SpeciesPreview(41964, "Panthera leo", "Lion", 100, None)]
    )
    qapp.processEvents()

    bottom_of_btn = fetch.download_button.mapTo(window, fetch.download_button.rect().bottomLeft()).y()
    assert bottom_of_btn <= window.height()


def test_reset_workspace_clears_credits_csv_and_keeps_notes(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    (tmp_path / "CREDITS.csv").write_text("species,file\nLion,raw/1.jpg\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("keep me", encoding="utf-8")
    reset_workspace(paths)
    assert not (tmp_path / "CREDITS.csv").exists()
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_infer_refresh_preserves_user_model_and_roi(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    old_pt = tmp_path / "old.pt"
    new_pt = tmp_path / "custom.pt"
    old_pt.write_bytes(b"old")
    new_pt.write_bytes(b"new")
    manifest.set("inference", {"model": str(old_pt), "roi": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]]})
    manifest.save()

    from tests.test_fetch_page import FakeRunner

    page = InferPage(paths, manifest, FakeRunner())
    page.set_model(new_pt)
    page.roi_editor.set_roi([(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)])
    page.refresh()

    assert page.model_edit.text() == str(new_pt)
    assert len(page.roi_editor.roi()) == 4
    page.stop_watch()


def test_megadetector_availability_checks_canonical_module_name(monkeypatch):
    import detector

    monkeypatch.setattr(
        detector, "_can_import", lambda name: name == "PytorchWildlife"
    )
    assert _megadetector_available() is True
