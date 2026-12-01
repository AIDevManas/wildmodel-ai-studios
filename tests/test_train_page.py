from ui.pages.train import TrainPage
from project import Manifest, Paths
import ui.pages.train as train_page
from tests.test_fetch_page import FakeRunner


def test_train_page_blocks_without_dataset(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    page = TrainPage(paths, Manifest.load(paths.manifest_path), FakeRunner())
    page.refresh()
    assert page.start_button.isEnabled() is False
    assert "Build the dataset" in page.dataset_hint.text()


def test_train_page_builds_and_reports_missing_training_extra(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(train_page, "training_available", lambda: (False, "Install requirements-train.txt."))
    paths = Paths(root=tmp_path).ensure()
    (paths.cropped_dir / "alpha").mkdir(parents=True)
    for i in range(4):
        (paths.cropped_dir / "alpha" / f"{i}.jpg").write_bytes(b"x")
    page = TrainPage(paths, Manifest.load(paths.manifest_path), FakeRunner())
    page.build_button.click()
    assert page.class_table.rowCount() == 1
    assert page.start_button.isEnabled() is False
    assert "requirements-train" in page.banner.text()
