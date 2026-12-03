"""Pluggable animal detection with padded crops.

Heavy backends are imported only when a detector is actually created, so the
studio launches and the dataset tools work with the light dependency set.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

COCO_ANIMAL_NAMES = {
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}
INSTALL_HINT = (
    "Install requirements-train.txt (ultralytics and torch) for animal detection; "
    "full frames will be used otherwise."
)


class DetectorUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    confidence: float
    label: str = "animal"

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _can_import(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def pad_box(
    box: tuple[int, int, int, int], padding: float, width: int, height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)

    pad_x = round((x2 - x1) * max(0.0, padding))
    pad_y = round((y2 - y1) * max(0.0, padding))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def select_primary(
    detections: Sequence[Detection],
    width: int,
    height: int,
    min_area_ratio: float = 0.01,
) -> Detection | None:
    if not detections or width <= 0 or height <= 0:
        return None
    frame_area = float(width * height)
    eligible = []
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if area / frame_area >= min_area_ratio:
            eligible.append(detection)
    if not eligible:
        return None
    return max(eligible, key=lambda detection: detection.confidence)


def crop_regions(
    image: np.ndarray, detections: Sequence[Detection], padding: float
) -> list[tuple[Detection, np.ndarray]]:
    if image.ndim < 2:
        return []
    height, width = image.shape[:2]
    crops: list[tuple[Detection, np.ndarray]] = []
    for detection in detections:
        padded = pad_box(detection.box, padding, width, height)
        x1, y1, x2, y2 = padded
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crops.append((Detection(padded, detection.confidence, detection.label), crop))
    return crops


class Detector(Protocol):
    name: str

    def detect(self, image_bgr: np.ndarray) -> list[Detection]: ...


class WholeImageDetector:
    name = "Full frame"

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        height, width = image_bgr.shape[:2]
        return [Detection((0, 0, width, height), 1.0, "full frame")]


YOLO_DETECTOR_MODELS: tuple[str, ...] = (
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolo11l.pt",
    "yolo11x.pt",
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
    "yolov8x.pt",
)


class YoloAnimalDetector:
    name = "YOLO11 COCO animals"

    def __init__(
        self,
        device: str | int | None = None,
        confidence: float = 0.25,
        model_name: str = "yolo11n.pt",
    ) -> None:
        if not _can_import("ultralytics"):
            raise DetectorUnavailable(INSTALL_HINT)
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - guarded above
            raise DetectorUnavailable(INSTALL_HINT) from exc
        chosen = model_name or "yolo11n.pt"
        self.name = f"{chosen.removesuffix('.pt')} COCO animals"
        self._model = YOLO(chosen)
        self._device = device
        self._confidence = confidence

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        predictions = self._model.predict(
            source=image_bgr,
            conf=self._confidence,
            device=self._device,
            verbose=False,
        )
        results: list[Detection] = []
        for prediction in predictions:
            boxes = getattr(prediction, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            for coords, score, class_id in zip(xyxy, scores, classes):
                if class_id not in COCO_ANIMAL_NAMES:
                    continue
                x1, y1, x2, y2 = (int(round(value)) for value in coords[:4])
                results.append(
                    Detection(
                        (x1, y1, x2, y2),
                        float(score),
                        COCO_ANIMAL_NAMES[class_id],
                    )
                )
        return results


class MegaDetectorWrapper:
    name = "MegaDetector"

    def __init__(self, device: str | None = None, confidence: float = 0.25) -> None:
        if not _megadetector_available():
            raise DetectorUnavailable(
                "MegaDetector needs pytorchwildlife. Install it with "
                "'pip install pytorchwildlife' or choose YOLO11 / Full frame."
            )
        try:
            from PytorchWildlife.models import detection as pw_detection

            self._model = pw_detection.MegaDetectorV6(
                device=device or "cpu", pretrained=True
            )
        except Exception as exc:
            raise DetectorUnavailable(
                "MegaDetector could not be loaded. Install pytorchwildlife and try "
                "again, or choose YOLO11 / Full frame."
            ) from exc
        self._confidence = confidence

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        try:
            result = self._model.single_image_detection(
                image_bgr, det_conf_thres=self._confidence
            )
        except TypeError:
            result = self._model.single_image_detection(image_bgr)
        detections: list[Detection] = []
        raw = result.get("detections", result) if isinstance(result, dict) else {}
        boxes = raw.get("bboxes", []) if isinstance(raw, dict) else []
        labels = raw.get("labels", []) if isinstance(raw, dict) else []
        for index, entry in enumerate(boxes):
            coords = list(entry)[:4]
            score = float(list(entry)[4]) if len(entry) > 4 else 1.0
            if score < self._confidence:
                continue
            x1, y1, x2, y2 = (int(round(value)) for value in coords)
            label = str(labels[index]) if index < len(labels) else "animal"
            detections.append(Detection((x1, y1, x2, y2), score, label))
        return detections


def _megadetector_available() -> bool:
    return _can_import("PytorchWildlife") or _can_import("pytorchwildlife")


def _yolo_available() -> bool:
    return _can_import("ultralytics")


def detector_status(kind: str = "auto") -> tuple[bool, str]:
    normalized = (kind or "auto").lower()
    if normalized in {"whole", "none", "full", "full frame", "full-frame"}:
        return True, "Full frames will be used; install requirements-train.txt for cropping."
    if normalized == "megadetector":
        if _megadetector_available():
            return True, "MegaDetector is ready."
        return False, (
            "MegaDetector is not installed. Install pytorchwildlife, or choose "
            "YOLO11 / Full frame. " + INSTALL_HINT
        )
    if normalized in {"yolo", "yolo11"}:
        if _yolo_available():
            return True, "YOLO11 COCO animals is ready."
        return False, "YOLO11 is not installed. " + INSTALL_HINT
    if _megadetector_available():
        return True, "Auto will use MegaDetector."
    if _yolo_available():
        return True, "Auto will use YOLO11 COCO animals."
    return False, "No animal detector is installed. " + INSTALL_HINT


def create_detector(
    kind: str = "auto",
    device: str | int | None = None,
    confidence: float = 0.25,
    yolo_model: str = "yolo11n.pt",
) -> Detector:
    normalized = (kind or "auto").lower()
    if normalized in {"whole", "none", "full", "full frame", "full-frame"}:
        return WholeImageDetector()
    if normalized == "megadetector":
        return MegaDetectorWrapper(device=device, confidence=confidence)
    if normalized in {"yolo", "yolo11"}:
        return YoloAnimalDetector(
            device=device, confidence=confidence, model_name=yolo_model
        )
    if normalized == "auto":
        if _megadetector_available():
            try:
                return MegaDetectorWrapper(device=device, confidence=confidence)
            except DetectorUnavailable:
                pass
        if _yolo_available():
            try:
                return YoloAnimalDetector(
                    device=device, confidence=confidence, model_name=yolo_model
                )
            except DetectorUnavailable:
                pass
        return WholeImageDetector()
    raise ValueError(f"Unknown detector: {kind}")
