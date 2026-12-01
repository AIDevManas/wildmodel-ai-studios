from ui.controls import RoiEditor, SegmentedControl, Sparkline, ToggleSwitch


def test_toggle_and_segmented(qapp):
    toggle = ToggleSwitch()
    toggle.click()
    assert toggle.isChecked() is True
    seg = SegmentedControl(["Auto", "YOLO", "Full frame"])
    seen = []
    seg.changed.connect(seen.append)
    seg.set_current(2)
    assert seg.current() == 2 and seen == [2]


def test_sparkline_and_roi_editor(qapp):
    spark = Sparkline()
    spark.set_series([0.1, 0.4, 0.8])
    assert spark.values == [0.1, 0.4, 0.8]
    editor = RoiEditor()
    editor.set_roi([(0.1, 0.1), (0.8, 0.1), (0.8, 0.8)])
    assert editor.roi() == [(0.1, 0.1), (0.8, 0.1), (0.8, 0.8)]
    editor.clear()
    assert editor.roi() == []
