from pathlib import Path
from types import SimpleNamespace

import pipeline
from pipeline import (
    TrainConfig,
    next_run_dir,
    parse_results_csv,
    train_classifier,
    training_available,
)
from project import Manifest, Paths, TaskContext


def test_next_run_dir_never_overwrites(tmp_path):
    (tmp_path / "run-01").mkdir()
    assert next_run_dir(tmp_path).name == "run-02"


def test_parse_results_csv_handles_spaces(tmp_path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch,metrics/accuracy_top1,metrics/accuracy_top5\n1, 0.50, 0.80\n2, 0.70, 0.90\n"
    )
    rows = parse_results_csv(csv_path)
    assert rows[-1]["top1"] == 0.70
    assert rows[-1]["top5"] == 0.90


def test_training_available_reports_missing_extra(monkeypatch):
    monkeypatch.setattr(pipeline, "_can_import", lambda name: False)
    ok, hint = training_available()
    assert ok is False
    assert "requirements-train.txt" in hint


def test_train_classifier_writes_run_and_manifest(tmp_path, monkeypatch):
    paths = Paths(root=tmp_path).ensure()
    (paths.train_dir / "alpha").mkdir(parents=True)
    (paths.val_dir / "alpha").mkdir(parents=True)
    manifest = Manifest.load(paths.manifest_path)

    class FakeYOLO:
        def __init__(self, base):
            self.base = base
            self.callbacks = {}

        def add_callback(self, event, callback):
            self.callbacks[event] = callback

        def train(self, **kwargs):
            run = Path(kwargs["project"]) / kwargs["name"]
            (run / "weights").mkdir(parents=True)
            (run / "weights" / "best.pt").write_bytes(b"x")
            (run / "results.csv").write_text(
                "epoch,metrics/accuracy_top1,metrics/accuracy_top5\n1,0.5,0.8\n2,0.7,0.9\n"
            )
            for epoch in range(2):
                trainer = SimpleNamespace(
                    epoch=epoch,
                    epochs=2,
                    save_dir=str(run),
                    metrics={
                        "metrics/accuracy_top1": 0.5 + epoch * 0.2,
                        "metrics/accuracy_top5": 0.8 + epoch * 0.1,
                    },
                )
                self.callbacks["on_train_epoch_end"](trainer)

    monkeypatch.setattr(pipeline, "_yolo_class", lambda: FakeYOLO)
    result = train_classifier(paths, manifest, TrainConfig(epochs=2, device="cpu"))
    assert result.best and result.best.name == "best.pt"
    assert result.top1 == 0.7
    assert manifest.get("training")["best"].endswith("best.pt")


def test_cancelled_training_returns_partial_result(tmp_path, monkeypatch):
    paths = Paths(root=tmp_path).ensure()
    (paths.train_dir / "alpha").mkdir(parents=True)
    (paths.val_dir / "alpha").mkdir(parents=True)
    manifest = Manifest.load(paths.manifest_path)

    class FakeYOLO:
        def __init__(self, base):
            self.callbacks = {}

        def add_callback(self, event, callback):
            self.callbacks[event] = callback

        def train(self, **kwargs):
            run = Path(kwargs["project"]) / kwargs["name"]
            run.mkdir(parents=True)
            for epoch in range(3):
                trainer = SimpleNamespace(
                    epoch=epoch, epochs=3, save_dir=str(run), metrics={}
                )
                self.callbacks["on_train_epoch_end"](trainer)

    ctx = TaskContext(cancelled=lambda: True)
    monkeypatch.setattr(pipeline, "_yolo_class", lambda: FakeYOLO)
    result = train_classifier(paths, manifest, TrainConfig(epochs=3), ctx=ctx)
    assert result.cancelled is True
