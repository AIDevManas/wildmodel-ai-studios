from pathlib import Path
import numpy as np, cv2
from ui.pages.infer import InferPage
from project import Manifest, Paths
from tests.test_fetch_page import FakeRunner


def test_set_model_and_source(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    page = InferPage(paths, Manifest.load(paths.manifest_path), FakeRunner())
    page.set_model(tmp_path / "best.pt")
    assert page.model_edit.text().endswith("best.pt")
    img = tmp_path / "a.jpg"
    cv2.imwrite(str(img), np.zeros((80, 120, 3), np.uint8))
    page.set_source(img)
    assert page.source_path == img
    assert page.roi_editor.image_path == img


def test_results_table_updates(qapp, tmp_path):
    from inference import MediaResult, DetectionResult, Prediction
    paths = Paths(root=tmp_path).ensure()
    page = InferPage(paths, Manifest.load(paths.manifest_path), FakeRunner())
    page.show_results([MediaResult("a.jpg", [DetectionResult((0.1, 0.1, 0.5, 0.5), True, "ok",
                                                           [Prediction("panthera_leo", 0.91)])],
                                   Prediction("panthera_leo", 0.91), None)])
    assert page.results_table.rowCount() == 1
    assert "panthera_leo" in page.results_table.item(0, 1).text()
