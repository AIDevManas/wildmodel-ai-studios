import numpy as np

import detector
from detector import (
    Detection,
    WholeImageDetector,
    create_detector,
    crop_regions,
    detector_status,
    pad_box,
    select_primary,
)


def test_pad_box_clamps_to_frame():
    assert pad_box((0, 0, 100, 100), 0.2, 100, 80) == (0, 0, 100, 80)
    assert pad_box((50, 50, 90, 70), 0.2, 100, 80) == (42, 46, 98, 74)


def test_select_primary_rejects_tiny_high_confidence_box():
    detections = [Detection((0, 0, 2, 2), 0.99), Detection((10, 10, 80, 60), 0.60)]
    assert select_primary(detections, 200, 100).confidence == 0.60


def test_whole_image_detector_covers_frame():
    result = WholeImageDetector().detect(np.zeros((40, 60, 3), np.uint8))
    assert result[0].box == (0, 0, 60, 40)


def test_crop_regions_returns_padded_crop():
    image = np.zeros((100, 200, 3), np.uint8)
    crops = crop_regions(image, [Detection((10, 10, 110, 80), 0.9)], padding=0.2)
    assert len(crops) == 1
    assert crops[0][1].shape[:2] == (94, 130)


def test_auto_falls_back_to_whole_when_ml_is_missing(monkeypatch):
    monkeypatch.setattr(detector, "_can_import", lambda name: False)
    assert isinstance(create_detector("auto"), WholeImageDetector)
    available, reason = detector_status("auto")
    assert available is False
    assert "requirements-train" in reason


def test_create_detector_passes_selected_yolo_model(monkeypatch):
    seen = {}

    class DummyYolo:
        def __init__(self, device=None, confidence=0.25, model_name="yolo11n.pt"):
            seen["device"] = device
            seen["confidence"] = confidence
            seen["model_name"] = model_name

    monkeypatch.setattr(detector, "YoloAnimalDetector", DummyYolo)
    detector.create_detector("yolo", confidence=0.4, yolo_model="yolov8s.pt")
    assert seen["model_name"] == "yolov8s.pt"
    assert seen["confidence"] == 0.4
