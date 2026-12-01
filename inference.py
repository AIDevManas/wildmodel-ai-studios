"""ROI-aware inference for images, folders, video and watch folders."""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from detector import Detector, Detection, create_detector

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ACCENT = (160, 227, 70)
MUTED = (150, 170, 160)
AMBER = (75, 168, 229)
WHITE = (240, 245, 240)


class InferenceUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


@dataclass
class DetectionResult:
    box_norm: tuple[float, float, float, float]
    roi: bool
    status: str
    predictions: list[Prediction] = field(default_factory=list)


@dataclass
class MediaResult:
    source: str
    detections: list[DetectionResult]
    primary: Prediction | None
    annotated: str | None
    status: str = "ok"
    message: str = ""


def _as_point(value) -> tuple[float, float]:
    if isinstance(value, dict):
        return float(value.get("x", 0.0)), float(value.get("y", 0.0))
    return float(value[0]), float(value[1])


def _on_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
    epsilon: float = 1e-9,
) -> bool:
    px, py = point
    ax, ay = start
    bx, by = end
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    if abs(cross) > epsilon:
        return False
    return (
        min(ax, bx) - epsilon <= px <= max(ax, bx) + epsilon
        and min(ay, by) - epsilon <= py <= max(ay, by) + epsilon
    )


def point_in_polygon(
    point: tuple[float, float], polygon: Sequence
) -> bool:
    """Return True for a point inside or on the edge, whatever the winding."""
    points = [_as_point(entry) for entry in polygon]
    if len(points) < 3:
        return False
    for index, start in enumerate(points):
        if _on_segment(point, start, points[index - 1]):
            return True

    x, y = point
    inside = False
    previous = points[-1]
    for current in points:
        xi, yi = current
        xj, yj = previous
        if (yi > y) != (yj > y):
            intersect_x = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < intersect_x:
                inside = not inside
        previous = current
    return inside


def roi_contains(polygon: Sequence, center_norm: tuple[float, float]) -> bool:
    if not polygon:
        return True
    return point_in_polygon(center_norm, polygon)


def normalize_box(
    box: tuple[int, int, int, int], width: int, height: int
) -> tuple[float, float, float, float]:
    if width <= 0 or height <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    x1, y1, x2, y2 = box
    left = min(max(x1 / width, 0.0), 1.0)
    top = min(max(y1 / height, 0.0), 1.0)
    right = min(max(x2 / width, 0.0), 1.0)
    bottom = min(max(y2 / height, 0.0), 1.0)
    return (left, top, right, bottom)


def _can_import(module_name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _yolo_class():
    if not _can_import("ultralytics"):
        raise InferenceUnavailable(
            "Install requirements-train.txt to run inference: "
            "pip install -r requirements-train.txt"
        )
    from ultralytics import YOLO

    return YOLO


class SpeciesClassifier:
    """Small wrapper that turns a YOLO11-cls checkpoint into label scores."""

    def __init__(self, model_path: str | Path) -> None:
        yolo_class = _yolo_class()
        try:
            self.model = yolo_class(str(model_path))
        except Exception as exc:
            raise InferenceUnavailable(
                f"Could not load the model at {model_path}. Pick another best.pt "
                "or train a new run."
            ) from exc
        names = getattr(self.model, "names", None) or {}
        if isinstance(names, dict):
            self.labels = [str(names[key]) for key in sorted(names)]
        else:
            self.labels = [str(name) for name in names]

    def predict(self, image_bgr: np.ndarray, top_k: int = 3) -> list[Prediction]:
        results = self.model.predict(source=image_bgr, verbose=False)
        if not results:
            return []
        probabilities = getattr(results[0], "probs", None)
        if probabilities is None:
            return []
        data = probabilities.data
        if hasattr(data, "cpu"):
            data = data.cpu().numpy()
        values = np.asarray(data, dtype=float).ravel()
        if values.size == 0:
            return []
        order = np.argsort(-values)[: max(1, int(top_k))]
        predictions: list[Prediction] = []
        for index in order:
            label = (
                self.labels[int(index)]
                if 0 <= int(index) < len(self.labels)
                else str(index)
            )
            predictions.append(Prediction(label, float(values[int(index)])))
        return predictions


class InferenceEngine:
    def __init__(
        self,
        classifier,
        detector: Detector | None = None,
        roi: Sequence | None = None,
        top_k: int = 3,
    ) -> None:
        self.classifier = classifier
        self.detector = detector
        self.roi = [_as_point(entry) for entry in (roi or [])]
        self.top_k = top_k

    def _detections(self, image: np.ndarray) -> list[Detection]:
        if self.detector is None:
            height, width = image.shape[:2]
            return [Detection((0, 0, width, height), 1.0, "full frame")]
        return self.detector.detect(image)

    def _evaluate(
        self, image: np.ndarray, source: str
    ) -> tuple[MediaResult, np.ndarray]:
        height, width = image.shape[:2]
        results: list[DetectionResult] = []
        best: Prediction | None = None
        for detection in self._detections(image):
            box_norm = normalize_box(detection.box, width, height)
            center = (
                (box_norm[0] + box_norm[2]) / 2.0,
                (box_norm[1] + box_norm[3]) / 2.0,
            )
            inside = roi_contains(self.roi, center)
            predictions: list[Prediction] = []
            if inside:
                x1, y1, x2, y2 = detection.box
                x1 = max(0, min(int(x1), width))
                y1 = max(0, min(int(y1), height))
                x2 = max(0, min(int(x2), width))
                y2 = max(0, min(int(y2), height))
                crop = image[y1:y2, x1:x2]
                if crop.size:
                    predictions = self.classifier.predict(crop, top_k=self.top_k)
                if predictions and (
                    best is None or predictions[0].confidence > best.confidence
                ):
                    best = predictions[0]
            results.append(
                DetectionResult(
                    box_norm,
                    inside,
                    "ok" if inside else "outside_roi",
                    predictions,
                )
            )
        annotated = self._annotate(image, results)
        return (
            MediaResult(
                source=str(source),
                detections=results,
                primary=best,
                annotated=None,
            ),
            annotated,
        )

    def _annotate(
        self, image: np.ndarray, results: list[DetectionResult]
    ) -> np.ndarray:
        canvas = image.copy()
        height, width = canvas.shape[:2]
        if self.roi:
            points = np.array(
                [
                    [
                        int(round(min(max(x, 0.0), 1.0) * width)),
                        int(round(min(max(y, 0.0), 1.0) * height)),
                    ]
                    for x, y in self.roi
                ],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [points], True, ACCENT, 2, cv2.LINE_AA)
        for result in results:
            x1, y1, x2, y2 = result.box_norm
            start = (int(x1 * width), int(y1 * height))
            end = (int(x2 * width), int(y2 * height))
            color = ACCENT if result.roi else MUTED
            cv2.rectangle(canvas, start, end, color, 2, cv2.LINE_AA)
            if result.predictions:
                top = result.predictions[0]
                caption = f"{top.label} {top.confidence:.2f}"
            elif not result.roi:
                caption = "outside ROI"
            else:
                caption = "no prediction"
            text_y = max(16, start[1] - 6)
            cv2.putText(
                canvas,
                caption,
                (start[0], text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        return canvas

    def analyze_image(
        self, image_path: str | Path, output_dir: str | Path | None = None
    ) -> MediaResult:
        path = Path(image_path)
        image = cv2.imread(str(path))
        if image is None:
            return MediaResult(
                source=str(path),
                detections=[],
                primary=None,
                annotated=None,
                status="error",
                message="Could not read that image. Choose a JPEG, PNG or WebP file.",
            )
        result, canvas = self._evaluate(image, str(path))
        destination_dir = Path(output_dir) if output_dir else path.parent
        destination_dir.mkdir(parents=True, exist_ok=True)
        annotated_path = destination_dir / f"{path.stem}_annotated.jpg"
        cv2.imwrite(
            str(annotated_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        )
        result.annotated = str(annotated_path)
        return result

    def analyze_folder(
        self,
        folder: str | Path,
        output_dir: str | Path,
        ctx=None,
        recursive: bool = False,
    ) -> list[MediaResult]:
        source = Path(folder)
        pattern = "**/*" if recursive else "*"
        files = sorted(
            path
            for path in source.glob(pattern)
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        results: list[MediaResult] = []
        for index, path in enumerate(files, start=1):
            if ctx is not None and ctx.cancelled():
                if ctx is not None:
                    ctx.log("WARN", "Inference cancelled; finished files were kept.")
                break
            results.append(self.analyze_image(path, output_dir))
            if ctx is not None:
                ctx.progress(
                    min(100, round(100 * index / max(1, len(files)))),
                    f"Scored {index} of {len(files)} images",
                )
        write_results_csv(results, Path(output_dir) / "results.csv")
        return results

    def analyze_video(
        self,
        path: str | Path,
        output_dir: str | Path,
        frame_stride: int = 15,
        ctx=None,
    ) -> list[MediaResult]:
        source = Path(path)
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            return [
                MediaResult(
                    source=str(source),
                    detections=[],
                    primary=None,
                    annotated=None,
                    status="error",
                    message="Could not open that video. Try an MP4 or AVI file.",
                )
            ]
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        annotated_path = destination / f"{source.stem}_annotated.avi"
        writer = cv2.VideoWriter(
            str(annotated_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            fps,
            (width or 2, height or 2),
        )
        stride = max(1, int(frame_stride))
        results: list[MediaResult] = []
        last_canvas: np.ndarray | None = None
        index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % stride == 0:
                    if ctx is not None and ctx.cancelled():
                        ctx.log("WARN", "Video inference cancelled; partial output kept.")
                        break
                    result, canvas = self._evaluate(
                        frame, f"{source.name}#frame={index}"
                    )
                    result.annotated = str(annotated_path)
                    results.append(result)
                    last_canvas = canvas
                    if ctx is not None and total:
                        ctx.progress(
                            min(100, round(100 * index / total)),
                            f"Scored frame {index} of {total}",
                        )
                    writer.write(canvas)
                else:
                    writer.write(last_canvas if last_canvas is not None else frame)
                index += 1
        finally:
            capture.release()
            writer.release()
        write_results_csv(results, destination / "results.csv")
        return results


def write_results_csv(results: Iterable[MediaResult], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "source",
        "detection_index",
        "roi",
        "label",
        "confidence",
        "status",
    ]
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            if not result.detections:
                writer.writerow(
                    {
                        "source": result.source,
                        "detection_index": "",
                        "roi": "",
                        "label": "",
                        "confidence": "",
                        "status": result.status,
                    }
                )
                continue
            for index, detection in enumerate(result.detections):
                top = detection.predictions[0] if detection.predictions else None
                writer.writerow(
                    {
                        "source": result.source,
                        "detection_index": index,
                        "roi": "yes" if detection.roi else "no",
                        "label": top.label if top else "",
                        "confidence": f"{top.confidence:.4f}" if top else "",
                        "status": detection.status,
                    }
                )


def iter_new_images(
    folder: str | Path, seen: set[str], settle_seconds: float = 2.0
) -> list[Path]:
    source = Path(folder)
    if not source.is_dir():
        return []
    now = time.time()
    fresh: list[Path] = []
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.name in seen:
            continue
        try:
            modified = path.stat().st_mtime
        except OSError:
            continue
        if now - modified < settle_seconds:
            continue
        fresh.append(path)
    return fresh


class WatchLedger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._seen: set[str] = set()
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                data = []
            if isinstance(data, dict):
                data = data.get("seen", [])
            if isinstance(data, list):
                self._seen = {str(item) for item in data}

    def seen(self) -> set[str]:
        return set(self._seen)

    def mark(self, path: str | Path) -> None:
        self._seen.add(Path(path).name)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(
            json.dumps({"seen": sorted(self._seen)}, indent=2), encoding="utf-8"
        )
        os.replace(temporary, self.path)


def build_engine(
    model_path: str | Path,
    roi: Sequence | None = None,
    detector_kind: str = "auto",
    top_k: int = 3,
) -> InferenceEngine:
    classifier = SpeciesClassifier(model_path)
    normalized = (detector_kind or "auto").lower()
    detector = (
        None
        if normalized in {"none", "full", "full frame", "full-frame", "whole"}
        else create_detector(detector_kind)
    )
    return InferenceEngine(classifier, detector, roi=roi, top_k=top_k)
