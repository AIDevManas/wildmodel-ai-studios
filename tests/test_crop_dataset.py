import cv2
import numpy as np

from detector import Detection
from pipeline import build_dataset, crop_raw
from project import Manifest, Paths


class FakeDetector:
    name = "fake"

    def __init__(self, boxes=None):
        self.boxes = boxes or []

    def detect(self, image):
        return [Detection(b, c) for b, c in self.boxes]


def test_crop_raw_keeps_one_primary_crop_per_image(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    image = np.zeros((100, 200, 3), np.uint8)
    (paths.raw_dir / "panthera_leo").mkdir(parents=True)
    cv2.imwrite(str(paths.raw_dir / "panthera_leo" / "10.jpg"), image)
    summary = crop_raw(
        paths,
        manifest,
        FakeDetector([((10, 10, 110, 80), 0.9), ((150, 10, 190, 60), 0.8)]),
    )
    assert summary.crops == 1
    assert len(list((paths.cropped_dir / "panthera_leo").glob("*.jpg"))) == 1


def test_crop_raw_fallback_is_marked(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    (paths.raw_dir / "panthera_leo").mkdir(parents=True)
    cv2.imwrite(
        str(paths.raw_dir / "panthera_leo" / "10.jpg"),
        np.zeros((80, 80, 3), np.uint8),
    )
    summary = crop_raw(paths, manifest, FakeDetector([]), fallback=True)
    assert summary.fallbacks == 1
    assert list((paths.cropped_dir / "panthera_leo").glob("*__full.jpg"))


def test_build_dataset_skips_single_image_class(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    for folder, count in {"alpha": 5, "beta": 1, "gamma": 3}.items():
        directory = paths.cropped_dir / folder
        directory.mkdir(parents=True)
        for index in range(count):
            (directory / f"{index}.jpg").write_bytes(b"x")
    summary = build_dataset(paths, manifest)
    assert summary.classes == 2
    assert "beta" in summary.skipped
    assert len(list((paths.train_dir / "alpha").glob("*.jpg"))) == 4
    assert len(list((paths.val_dir / "alpha").glob("*.jpg"))) == 1
    assert len(list((paths.train_dir / "gamma").glob("*.jpg"))) == 2


def test_build_dataset_is_deterministic(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    for index in range(10):
        directory = paths.cropped_dir / "alpha"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{index}.jpg").write_bytes(b"x")
    manifest = Manifest.load(paths.manifest_path)
    first_summary = build_dataset(paths, manifest)
    first = sorted(p.name for p in (first_summary.root / "val" / "alpha").iterdir())
    second_summary = build_dataset(paths, manifest)
    second = sorted(p.name for p in (second_summary.root / "val" / "alpha").iterdir())
    assert first == second
