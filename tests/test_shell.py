from PySide6.QtWidgets import QWidget

from project import Manifest, Paths
from ui.main_window import MainWindow
from ui.workers import TaskManager


def make_window(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    pages = [QWidget() for _ in range(4)]
    return MainWindow(
        pages,
        [
            ("Fetch", "Build the record"),
            ("Crop", "Isolate subjects"),
            ("Train", "Fit the classifier"),
            ("Infer", "Run the model"),
        ],
        paths,
        Manifest.load(paths.manifest_path),
        TaskManager(),
    )


def test_window_has_four_steps_and_navigates(qapp, tmp_path):
    window = make_window(tmp_path)
    assert len(window.rail._buttons) == 4
    window.show_page(2)
    assert window.stack.currentIndex() == 2
    assert window.rail.current == 2


def test_log_drawer_and_stats(qapp, tmp_path):
    window = make_window(tmp_path)
    window.append_log("INFO", "hello")
    assert "hello" in window.log_console.toPlainText()
    window.set_stats(12, 240, 210)
    assert window.rail.stats.value_labels == ["12", "240", "210"]
