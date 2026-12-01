import csv

import cv2
import numpy as np
import pytest

import inference
from detector import Detection
from inference import (
    InferenceEngine,
    InferenceUnavailable,
    MediaResult,
    Prediction,
    SpeciesClassifier,
    WatchLedger,
    iter_new_images,
    point_in_polygon,
    write_results_csv,
)

POLY = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]


def test_roi_is_winding_independent_and_includes_boundary():
    assert point_in_polygon((0.5, 0.5), POLY)
    assert point_in_polygon((0.5, 0.5), list(reversed(POLY)))
    assert not point_in_polygon((0.95, 0.5), POLY)
    assert point_in_polygon((0.1, 0.5), POLY)


class FakeDetector:
    name = "fake"

    def detect(self, image):
        return [Detection((10, 10, 80, 80), 0.9), Detection((150, 10, 190, 50), 0.8)]


class FakeClassifier:
    labels = ["panthera_leo"]

    def predict(self, image, top_k=3):
        return [Prediction("panthera_leo", 0.92)]


def test_analyze_image_filters_roi_and_writes_rows(tmp_path):
    image_path = tmp_path / "frame.jpg"
    cv2.imwrite(str(image_path), np.zeros((100, 200, 3), np.uint8))
    out = tmp_path / "out"
    engine = InferenceEngine(
        FakeClassifier(),
        FakeDetector(),
        roi=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
    )
    result = engine.analyze_image(image_path, out)
    assert len(result.detections) == 2
    assert [detection.status for detection in result.detections] == ["ok", "outside_roi"]
    assert result.primary.label == "panthera_leo"
    assert result.annotated and (out / "frame_annotated.jpg").exists()
    csv_path = out / "results.csv"
    write_results_csv([result], csv_path)
    rows = list(csv.DictReader(csv_path.open()))
    assert len(rows) == 2
    assert rows[1]["status"] == "outside_roi"
    assert rows[0]["label"] == "panthera_leo"


def test_folder_and_video_paths(tmp_path):
    source = tmp_path / "frames"
    source.mkdir()
    for index in range(2):
        cv2.imwrite(str(source / f"{index}.jpg"), np.zeros((80, 120, 3), np.uint8))
    out = tmp_path / "out"
    engine = InferenceEngine(FakeClassifier(), FakeDetector())
    results = engine.analyze_folder(source, out)
    assert len(results) == 2
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (120, 80)
    )
    for _ in range(6):
        writer.write(np.zeros((80, 120, 3), np.uint8))
    writer.release()
    results = engine.analyze_video(video, out, frame_stride=3)
    assert len(results) == 2
    assert (out / "clip_annotated.avi").exists()


def test_watch_ledger_and_settle(tmp_path):
    folder = tmp_path / "watch"
    folder.mkdir()
    old = folder / "old.jpg"
    old.write_bytes(b"x")
    import os
    import time

    os.utime(old, (time.time() - 10, time.time() - 10))
    assert [path.name for path in iter_new_images(folder, set())] == ["old.jpg"]
    ledger = WatchLedger(tmp_path / "state.json")
    ledger.mark(old)
    assert "old.jpg" in WatchLedger(tmp_path / "state.json").seen()


def test_missing_ultralytics_is_readable(monkeypatch, tmp_path):
    monkeypatch.setattr(
        inference,
        "_yolo_class",
        lambda: (_ for _ in ()).throw(
            InferenceUnavailable("Install requirements-train.txt to run inference.")
        ),
    )
    with pytest.raises(InferenceUnavailable):
        SpeciesClassifier(tmp_path / "best.pt")
