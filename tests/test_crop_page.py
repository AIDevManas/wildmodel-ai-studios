import numpy as np, cv2
from ui.pages.crop import CropPage
from project import Manifest, Paths
import ui.pages.crop as crop_page
from tests.test_fetch_page import FakeRunner


def test_crop_page_reports_missing_detector(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(crop_page, "detector_status", lambda kind: (False, "Install requirements-train.txt for animal detection."))
    paths = Paths(root=tmp_path).ensure()
    page = CropPage(paths, Manifest.load(paths.manifest_path), FakeRunner())
    page.refresh()
    assert "full frames" in page.run_button.text().lower()
    assert page.banner.isVisible() or "requirements-train" in page.banner.text()


def test_crop_page_updates_summary(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    for i in range(3):
        d = paths.raw_dir / "alpha"
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{i}.jpg"), np.zeros((60, 60, 3), np.uint8))
    page = CropPage(paths, manifest, FakeRunner())
    page.detector_segment.set_current(3)  # full frame
    page.run_button.click()
    assert page.summary.crops == 3
    assert "3" in page.tiles["crops"].value_label.text()
