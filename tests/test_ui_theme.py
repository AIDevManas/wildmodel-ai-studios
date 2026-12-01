from PySide6.QtCore import QSize

from ui.theme import apply_theme, load_fonts
from ui.widgets import Backdrop, LogConsole, StatTile, StepRail


def test_font_and_stylesheet_apply(qapp):
    assert load_fonts() == "Inter"
    apply_theme(qapp)
    assert "46E3A0" in qapp.styleSheet()


def test_backdrop_renders_at_size(qapp):
    widget = Backdrop()
    widget.resize(400, 300)
    assert widget.grab().size() == QSize(400, 300)


def test_step_rail_emits_and_tracks_state(qapp):
    rail = StepRail([("Fetch", "Build the record"), ("Crop", "Isolate subjects")])
    seen = []
    rail.stepSelected.connect(seen.append)
    rail._buttons[1].click()
    assert seen == [1]
    rail.set_current(1)
    assert rail.current == 1


def test_log_console_and_stat_tile(qapp):
    log = LogConsole()
    log.append("ERROR", "network failed")
    assert "network failed" in log.toPlainText()
    tile = StatTile("SPECIES", "0")
    tile.set_value("12")
    assert tile.value_label.text() == "12"
