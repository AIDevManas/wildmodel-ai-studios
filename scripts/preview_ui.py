"""Render every station with synthetic data for visual review.

Builds a throwaway workspace under the system temp directory, writes
photo-like scenes, crops, a dataset split, a fake training run and annotated
inference outputs, then screenshots each page at 1360×860 and 1120×720.

    .venv/bin/python scripts/preview_ui.py --out docs/screenshots

The screenshots use demo data only. No model is trained and no network calls
are made by this script.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Deterministic captures: never depend on a compositor or a GL context.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app import STEPS, build_pages  # noqa: E402
from inference import DetectionResult, MediaResult, Prediction  # noqa: E402
from pipeline import (  # noqa: E402
    INatClient,
    Place,
    RegionSpec,
    SpeciesPreview,
    build_dataset,
)
from project import Manifest, Paths  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402
from ui.theme import PALETTE, apply_theme  # noqa: E402
from ui.workers import TaskManager  # noqa: E402

SPECIES = [
    ("Panthera leo", "Lion", "panthera_leo", (74, 118, 176)),
    ("Loxodonta africana", "African bush elephant", "loxodonta_africana", (150, 143, 132)),
    ("Acinonyx jubatus", "Cheetah", "acinonyx_jubatus", (92, 158, 190)),
    ("Crocuta crocuta", "Spotted hyena", "crocuta_crocuta", (110, 120, 146)),
    ("Equus quagga", "Plains zebra", "equus_quagga", (188, 182, 170)),
    ("Giraffa camelopardalis", "Giraffe", "giraffa_camelopardalis", (96, 150, 186)),
]

EXTRA_PREVIEW = [
    ("Syncerus caffer", "African buffalo", 1291),
    ("Connochaetes taurinus", "Blue wildebeest", 984),
    ("Hippopotamus amphibius", "Hippopotamus", 731),
    ("Struthio camelus", "Common ostrich", 612),
    ("Gyps africanus", "White-backed vulture", 488),
    ("Phacochoerus africanus", "Common warthog", 403),
]


# --------------------------------------------------------------------- art
def _gradient(height: int, width: int, top, bottom) -> np.ndarray:
    ramp = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    image = np.array(top, np.float32) * (1 - ramp) + np.array(bottom, np.float32) * ramp
    return np.repeat(image, width, axis=1)


def _draw_legs(img, cx: float, cy: float, scale: float, color, spread: float = 1.0) -> None:
    for offset in (-0.62, -0.2, 0.22, 0.62):
        x = int(cx + offset * 72 * scale * spread)
        width = max(4, int(13 * scale))
        top = int(cy + 8 * scale)
        bottom = int(cy + 92 * scale)
        cv2.rectangle(img, (x, top), (x + width, bottom), color, -1)


def _spots(img, cx, cy, rx, ry, color, count, rng, radius=None) -> None:
    for _ in range(count):
        angle = rng.uniform(0, 2 * np.pi)
        distance = np.sqrt(rng.uniform(0, 1))
        x = int(cx + np.cos(angle) * rx * distance * 0.82)
        y = int(cy + np.sin(angle) * ry * distance * 0.82)
        r = int(radius or max(2, 4 * np.sqrt(rx * ry) / 66))
        cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)


def _stripes(img, cx, cy, rx, ry, color, count, rng) -> None:
    for index in range(count):
        x = int(cx - rx * 0.72 + index * (rx * 1.44 / max(1, count - 1)))
        wobble = int(rng.integers(-5, 6))
        cv2.line(
            img,
            (x, int(cy - ry * 0.86)),
            (x + wobble, int(cy + ry * 0.86)),
            color,
            max(2, int(rx / 34)),
            cv2.LINE_AA,
        )


def _draw_animal(img, kind: str, cx: float, cy: float, scale: float, tint, rng) -> None:
    dark = tuple(max(0, int(channel * 0.68)) for channel in tint)
    light = tuple(min(255, int(channel * 1.16)) for channel in tint)
    cy = cy + 16
    shadow = tuple(max(0, int(channel * 0.35)) for channel in tint)

    cv2.ellipse(
        img,
        (int(cx + 6 * scale), int(cy + 94 * scale)),
        (int(118 * scale), int(19 * scale)),
        0,
        0,
        360,
        shadow,
        -1,
        cv2.LINE_AA,
    )

    if kind == "elephant":
        _draw_legs(img, cx, cy, scale, dark, spread=0.9)
        cv2.ellipse(
            img, (int(cx), int(cy)), (int(112 * scale), int(72 * scale)), 0, 0, 360, tint, -1, cv2.LINE_AA
        )
        _spots(img, cx, cy - 8 * scale, 100 * scale, 58 * scale, light, 12, rng, radius=3)
        cv2.ellipse(
            img, (int(cx - 108 * scale), int(cy - 22 * scale)), (int(52 * scale), int(55 * scale)), 0, 0, 360, tint, -1, cv2.LINE_AA
        )
        cv2.ellipse(
            img, (int(cx - 92 * scale), int(cy - 26 * scale)), (int(38 * scale), int(47 * scale)), 0, 0, 360, dark, -1, cv2.LINE_AA
        )
        cv2.ellipse(
            img, (int(cx - 150 * scale), int(cy - 8 * scale)), (int(26 * scale), int(19 * scale)), 0, 0, 360, tint, -1, cv2.LINE_AA
        )
        points = np.array(
            [
                [int(cx - 164 * scale), int(cy + 2 * scale)],
                [int(cx - 172 * scale), int(cy + 46 * scale)],
                [int(cx - 190 * scale), int(cy + 82 * scale)],
                [int(cx - 202 * scale), int(cy + 96 * scale)],
            ],
            np.int32,
        )
        cv2.polylines(img, [points], False, tint, max(7, int(17 * scale)), cv2.LINE_AA)
        for dx in (-14, 18):
            cv2.line(
                img,
                (int(cx + (dx - 148) * scale), int(cy + 12 * scale)),
                (int(cx + (dx - 156) * scale), int(cy + 92 * scale)),
                light,
                max(2, int(4 * scale)),
                cv2.LINE_AA,
            )
    elif kind == "giraffe":
        _draw_legs(img, cx, cy, scale, dark, spread=0.85)
        cv2.ellipse(
            img, (int(cx), int(cy)), (int(92 * scale), int(56 * scale)), 0, 0, 360, tint, -1, cv2.LINE_AA
        )
        neck = np.array(
            [
                [int(cx - 40 * scale), int(cy - 22 * scale)],
                [int(cx - 96 * scale), int(cy - 168 * scale)],
                [int(cx - 62 * scale), int(cy - 180 * scale)],
                [int(cx - 8 * scale), int(cy - 34 * scale)],
            ],
            np.int32,
        )
        cv2.fillPoly(img, [neck], tint)
        cv2.ellipse(
            img, (int(cx - 92 * scale), int(cy - 188 * scale)), (int(31 * scale), int(22 * scale)), 12, 0, 360, tint, -1, cv2.LINE_AA
        )
        cv2.line(
            img,
            (int(cx - 72 * scale), int(cy - 206 * scale)),
            (int(cx - 66 * scale), int(cy - 224 * scale)),
            dark,
            max(2, int(5 * scale)),
            cv2.LINE_AA,
        )
        cv2.circle(img, (int(cx - 104 * scale), int(cy - 244 * scale)), max(2, int(6 * scale)), dark, -1, cv2.LINE_AA)
        cv2.circle(img, (int(cx - 56 * scale), int(cy - 244 * scale)), max(2, int(6 * scale)), dark, -1, cv2.LINE_AA)
        _spots(img, cx, cy, 80 * scale, 46 * scale, light, 26, rng, radius=5)
        _spots(img, cx - 72 * scale, cy - 108 * scale, 24 * scale, 68 * scale, light, 18, rng, radius=4)
    elif kind == "zebra":
        _draw_legs(img, cx, cy, scale, dark, spread=0.95)
        cv2.ellipse(
            img, (int(cx), int(cy)), (int(92 * scale), int(55 * scale)), 0, 0, 360, (208, 205, 194), -1, cv2.LINE_AA
        )
        cv2.ellipse(
            img, (int(cx - 96 * scale), int(cy - 40 * scale)), (int(34 * scale), int(23 * scale)), 18, 0, 360, (206, 202, 190), -1, cv2.LINE_AA
        )
        cv2.ellipse(
            img, (int(cx - 112 * scale), int(cy - 62 * scale)), (int(7 * scale), int(18 * scale)), 8, 0, 360, dark, -1, cv2.LINE_AA
        )
        _stripes(img, cx, cy, 88 * scale, 51 * scale, (46, 44, 40), 12, rng)
        for offset in (-124, -96, -66, -40):
            cv2.line(
                img,
                (int(cx + offset * scale), int(cy - 15 * scale)),
                (int(cx + (offset + 6) * scale), int(cy + 50 * scale)),
                (46, 44, 40),
                max(2, int(7 * scale)),
                cv2.LINE_AA,
            )
        cv2.line(
            img,
            (int(cx + 88 * scale), int(cy - 12 * scale)),
            (int(cx + 122 * scale), int(cy - 44 * scale)),
            dark,
            max(3, int(7 * scale)),
            cv2.LINE_AA,
        )
    elif kind == "lion":
        _draw_legs(img, cx, cy, scale, dark, spread=0.92)
        cv2.ellipse(
            img, (int(cx), int(cy)), (int(104 * scale), int(60 * scale)), 0, 0, 360, tint, -1, cv2.LINE_AA
        )
        cv2.ellipse(
            img, (int(cx - 98 * scale), int(cy - 40 * scale)), (int(60 * scale), int(62 * scale)), 0, 0, 360, (58, 84, 122), -1, cv2.LINE_AA
        )
        cv2.ellipse(
            img, (int(cx - 98 * scale), int(cy - 40 * scale)), (int(38 * scale), int(40 * scale)), 0, 0, 360, tint, -1, cv2.LINE_AA
        )
        cv2.circle(img, (int(cx - 112 * scale), int(cy - 50 * scale)), max(2, int(5 * scale)), (28, 36, 40), -1, cv2.LINE_AA)
        cv2.circle(img, (int(cx - 84 * scale), int(cy - 50 * scale)), max(2, int(5 * scale)), (28, 36, 40), -1, cv2.LINE_AA)
        cv2.line(
            img,
            (int(cx + 102 * scale), int(cy - 20 * scale)),
            (int(cx + 152 * scale), int(cy + 18 * scale)),
            tint,
            max(3, int(7 * scale)),
            cv2.LINE_AA,
        )
        cv2.circle(img, (int(cx + 158 * scale), int(cy + 22 * scale)), max(3, int(9 * scale)), dark, -1, cv2.LINE_AA)
    elif kind == "cheetah":
        _draw_legs(img, cx, cy, scale, dark, spread=0.9)
        cv2.ellipse(
            img, (int(cx), int(cy)), (int(100 * scale), int(50 * scale)), 0, 0, 360, tint, -1, cv2.LINE_AA
        )
        cv2.ellipse(
            img, (int(cx - 98 * scale), int(cy - 52 * scale)), (int(34 * scale), int(30 * scale)), 0, 0, 360, tint, -1, cv2.LINE_AA
        )
        cv2.circle(img, (int(cx - 110 * scale), int(cy - 58 * scale)), max(2, int(4 * scale)), (30, 34, 36), -1, cv2.LINE_AA)
        _spots(img, cx, cy, 88 * scale, 42 * scale, (44, 48, 52), 44, rng, radius=2)
        _spots(img, cx - 96 * scale, cy - 52 * scale, 24 * scale, 20 * scale, (44, 48, 52), 10, rng, radius=2)
        cv2.line(
            img,
            (int(cx + 96 * scale), int(cy + 8 * scale)),
            (int(cx + 144 * scale), int(cy + 36 * scale)),
            tint,
            max(3, int(7 * scale)),
            cv2.LINE_AA,
        )
    else:  # hyena
        _draw_legs(img, cx, cy, scale, dark, spread=0.9)
        cv2.ellipse(
            img, (int(cx), int(cy)), (int(98 * scale), int(54 * scale)), -8, 0, 360, tint, -1, cv2.LINE_AA
        )
        cv2.ellipse(
            img, (int(cx - 104 * scale), int(cy + 12 * scale)), (int(37 * scale), int(28 * scale)), 12, 0, 360, tint, -1, cv2.LINE_AA
        )
        cv2.circle(img, (int(cx - 118 * scale), int(cy + 4 * scale)), max(2, int(4 * scale)), (30, 34, 36), -1, cv2.LINE_AA)
        _spots(img, cx, cy, 84 * scale, 44 * scale, (48, 50, 54), 22, rng, radius=3)
        for offset in (-72, -120, -56):
            cv2.line(
                img,
                (int(cx + offset * scale), int(cy - 8 * scale)),
                (int(cx + (offset + 10) * scale), int(cy - 42 * scale)),
                dark,
                max(2, int(5 * scale)),
                cv2.LINE_AA,
            )
        cv2.line(
            img,
            (int(cx + 92 * scale), int(cy - 12 * scale)),
            (int(cx + 132 * scale), int(cy - 34 * scale)),
            tint,
            max(3, int(6 * scale)),
            cv2.LINE_AA,
        )


def _scene(rng, kind: str, tint, variant: int) -> np.ndarray:
    height, width = 420, 640
    image = _gradient(height, width, (58, 74, 52), (31, 48, 34))
    glow = np.zeros_like(image)
    sun_x = int(rng.integers(430, 610))
    cv2.circle(glow, (sun_x, 92), int(rng.integers(58, 84)), (58, 52, 34), -1, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 36)
    image = np.clip(image + glow, 0, 255)

    horizon = 206
    for _ in range(9):
        cx = int(rng.integers(-40, width + 40))
        cv2.ellipse(
            image,
            (cx, horizon + int(rng.integers(-8, 24))),
            (int(rng.integers(80, 180)), int(rng.integers(22, 58))),
            0,
            0,
            360,
            (43, 60, 46),
            -1,
            cv2.LINE_AA,
        )
    image = cv2.GaussianBlur(image, (0, 0), 2.2)

    grass = np.zeros_like(image)
    for _ in range(900):
        x = int(rng.integers(0, width))
        y = int(rng.integers(horizon + 8, height))
        tone = rng.integers(-12, 18)
        colour = (int(47 + tone), int(76 + tone), int(46 + tone * 0.6))
        cv2.line(grass, (x, y), (x + int(rng.integers(-3, 4)), y - int(rng.integers(4, 16))), colour, 1)
    image = np.clip(image.astype(np.int16) + (grass // 2), 0, 255).astype(np.uint8)

    animal_x = width // 2 + int(rng.integers(-54, 44))
    animal_y = horizon + 38 + int(rng.integers(-6, 12))
    scale = 0.9 + variant * 0.05 + rng.uniform(-0.05, 0.08)
    _draw_animal(image, kind, animal_x, animal_y, scale, tint, rng)

    vignette = np.ones((height, width), np.float32)
    ys = np.linspace(-1, 1, height)[:, None]
    xs = np.linspace(-1, 1, width)[None, :]
    vignette = np.clip(1.0 - 0.28 * (xs**2 + ys**2), 0.55, 1.0)
    image = np.clip(image.astype(np.float32) * vignette[:, :, None], 0, 255)
    noise = rng.normal(0, 3.2, (height, width, 1))
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    return image


def _crop_around(image: np.ndarray, variant: int) -> np.ndarray:
    height, width = image.shape[:2]
    margin = [74, 64, 84, 58][variant % 4]
    cx = width // 2
    half = 196 - margin // 4
    x1 = max(0, cx - half)
    x2 = min(width, cx + half)
    y1 = max(0, 54 + (variant % 3) * 6)
    y2 = min(height, 370)
    crop = image[y1:y2, x1:x2]
    return cv2.resize(crop, (460, 360), interpolation=cv2.INTER_AREA)


def _annotate(image: np.ndarray, label: str, confidence: float) -> np.ndarray:
    output = image.copy()
    height, width = output.shape[:2]
    x1, y1 = int(width * 0.28), int(height * 0.30)
    x2, y2 = int(width * 0.72), int(height * 0.88)
    cv2.rectangle(output, (x1, y1), (x2, y2), (160, 227, 70), 2, cv2.LINE_AA)
    text = f"{label} {confidence:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(output, (x1, max(0, y1 - th - 12)), (x1 + tw + 12, y1), (160, 227, 70), -1)
    cv2.putText(
        output,
        text,
        (x1 + 6, y1 - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (12, 26, 20),
        1,
        cv2.LINE_AA,
    )
    return output


def _build_demo_workspace(root: Path) -> tuple[Paths, Manifest, dict[str, list[Path]]]:
    if root.exists():
        shutil.rmtree(root)
    paths = Paths(root=root).ensure()
    manifest = Manifest.load(paths.manifest_path)
    rng = np.random.default_rng(20261201)

    region = RegionSpec(
        name="Serengeti National Park",
        place_id=46551,
        bbox=(-2.5148, 34.3158, -1.9555, 35.3107),
    )
    manifest.set("region", region.to_dict())

    records = {}
    raw_files: dict[str, list[Path]] = {}
    for taxon_id, (scientific, common, folder, tint) in enumerate(SPECIES, start=1001):
        records[str(taxon_id)] = {
            "taxon_id": taxon_id,
            "scientific_name": scientific,
            "common_name": common,
            "folder": folder,
            "observed": 420 + taxon_id * 3,
        }
        species_dir = paths.raw_dir / folder
        species_dir.mkdir(parents=True, exist_ok=True)
        raw_files[folder] = []
        for index in range(6):
            image = _scene(rng, folder, tint, index)
            target = species_dir / f"{folder}_{index + 1:02d}.jpg"
            cv2.imwrite(str(target), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            raw_files[folder].append(target)
    manifest.set("species", records)

    crops: dict[str, list[Path]] = {}
    for taxon_index, (_scientific, _common, folder, _tint) in enumerate(SPECIES):
        crop_dir = paths.cropped_dir / folder
        crop_dir.mkdir(parents=True, exist_ok=True)
        crops[folder] = []
        for index in range(5):
            image = cv2.imread(str(raw_files[folder][index]))
            crop = _crop_around(image, index + taxon_index)
            target = crop_dir / f"{folder}_{index + 1:02d}.jpg"
            cv2.imwrite(str(target), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
            stamp = time.time() - 3600 + taxon_index * 60 + index
            os.utime(target, (stamp, stamp))
            crops[folder].append(target)

    manifest.set(
        "crop",
        {
            "images": sum(len(files) for files in raw_files.values()),
            "crops": sum(len(files) for files in crops.values()),
            "fallbacks": 0,
            "empty": 0,
        },
    )
    manifest.save()

    dataset = build_dataset(paths, manifest)
    run_dir = paths.runs_dir / "run-01"
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)
    (run_dir / "weights" / "best.pt").write_bytes(b"preview-only checkpoint")
    history = []
    for epoch in range(1, 13):
        top1 = 0.45 + 0.44 * (1 - np.exp(-epoch / 3.4))
        top5 = min(0.995, top1 + 0.075)
        history.append(
            {
                "epoch": epoch,
                "top1": round(float(top1 + rng.normal(0, 0.006)), 4),
                "top5": round(float(top5 + rng.normal(0, 0.004)), 4),
                "loss": round(float(2.4 * np.exp(-epoch / 4.2) + 0.18 + rng.normal(0, 0.02)), 4),
            }
        )
    lines = ["epoch,top1,top5,loss"]
    lines += [
        f"{row['epoch']},{row['top1']},{row['top5']},{row['loss']}" for row in history
    ]
    (run_dir / "results.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest.set(
        "dataset",
        {
            **{
                key: value
                for key, value in (manifest.get("dataset") or {}).items()
            },
            "classes": dataset.classes,
            "train": dataset.train,
            "val": dataset.val,
            "skipped": dataset.skipped,
        },
    )
    manifest.set(
        "training",
        {
            "run": "runs/run-01",
            "best": str(run_dir / "weights" / "best.pt"),
            "top1": history[-1]["top1"],
            "top5": history[-1]["top5"],
            "epochs": 12,
            "history": history,
        },
    )
    manifest.save()
    return paths, manifest, raw_files


def _place_rows() -> list[Place]:
    return [
        Place(
            46551,
            "Serengeti National Park",
            "Serengeti National Park, TZ, MA",
            (-2.5148, 34.3158, -1.9555, 35.3107),
        ),
        Place(
            10554,
            "Ngorongoro Conservation Area",
            "Ngorongoro Conservation Area, Arusha, TZ",
            (-3.3833, 34.9333, -2.4833, 36.0),
        ),
        Place(
            26127,
            "Maasai Mara National Reserve",
            "Maasai Mara National Reserve, Narok, KE",
            (-1.5833, 34.85, -1.2, 35.35),
        ),
    ]


def _preview_rows() -> list[SpeciesPreview]:
    rows = [
        SpeciesPreview(taxon_id=1000 + index, scientific_name=scientific,
                       common_name=common, observed=1200 - index * 73)
        for index, (scientific, common, _folder, _tint) in enumerate(SPECIES, start=1)
    ]
    rows += [
        SpeciesPreview(taxon_id=2000 + index, scientific_name=scientific,
                       common_name=common, observed=count)
        for index, (scientific, common, count) in enumerate(EXTRA_PREVIEW, start=1)
    ]
    return rows


def _synthetic_results(
    paths: Paths, manifest: Manifest, raw_files: dict[str, list[Path]]
) -> list[MediaResult]:
    output_dir = paths.exports_dir / "inference"
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[MediaResult] = []
    plan = [
        ("panthera_leo", "Lion", 0.94, True),
        ("loxodonta_africana", "African elephant", 0.87, True),
        ("acinonyx_jubatus", "Cheetah", 0.72, True),
        ("crocuta_crocuta", "Spotted hyena", 0.0, False),
    ]
    for index, (folder, label, confidence, inside) in enumerate(plan):
        source = raw_files[folder][0]
        image = cv2.imread(str(source))
        annotated = source
        if inside:
            annotated_path = output_dir / f"{source.stem}_annotated.jpg"
            cv2.imwrite(str(annotated_path), _annotate(image, label, confidence))
            annotated = annotated_path
        detections = [
            DetectionResult(
                box_norm=(0.27, 0.28, 0.73, 0.89),
                roi=inside,
                status="ok" if inside else "outside_roi",
                predictions=[Prediction(folder, confidence)] if inside else [],
            )
        ]
        results.append(
            MediaResult(
                source=str(source),
                detections=detections,
                primary=Prediction(folder, confidence) if inside else None,
                annotated=str(annotated) if inside else None,
                status="ok" if inside else "outside_roi",
                message="" if inside else "Subject outside the ROI",
            )
        )
    training = manifest.get("training") or {}
    manifest.set(
        "inference",
        {
            "model": training.get("best"),
            "roi": [[0.26, 0.28], [0.74, 0.28], [0.74, 0.88], [0.26, 0.88]],
        },
    )
    manifest.save()
    return results


def _wait(app: QApplication, milliseconds: int = 320) -> None:
    deadline = time.monotonic() + milliseconds / 1000
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def _contrast(foreground: str, background: str) -> float:
    def channel(value: int) -> float:
        value = value / 255
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    def luminance(hex_colour: str) -> float:
        text = hex_colour.lstrip("#")
        r, g, b = (int(text[index : index + 2], 16) for index in (0, 2, 4))
        return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)

    first, second = luminance(foreground), luminance(background)
    lighter, darker = max(first, second), min(first, second)
    return (lighter + 0.05) / (darker + 0.05)


class _PreviewClient:
    def search_places(self, query, limit=8):
        return _place_rows()

    def search_taxa(self, query, limit=8):
        return []

    def preview_species(self, region, min_observations=8, max_species=40):
        return _preview_rows()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs" / "screenshots",
        help="Screenshot destination (default: docs/screenshots)",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("/tmp/opencode/wildlife-preview"),
        help="Demo workspace folder (default: /tmp/opencode/wildlife-preview)",
    )
    args = parser.parse_args(argv)

    paths, manifest, raw_files = _build_demo_workspace(args.workspace)
    results = _synthetic_results(paths, manifest, raw_files)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    qt = QApplication.instance() or QApplication([])
    qt.setApplicationName("MANAS AUTOMATIONS WildModel AI Studios")
    apply_theme(qt)

    runner = TaskManager()
    pages = build_pages(paths, manifest, _PreviewClient(), runner)
    fetch, crop, train, infer = pages

    window = MainWindow(pages, STEPS, paths, manifest, runner)
    window.resize(1360, 860)
    window.show_page(0)
    window.show()
    _wait(qt)

    fetch.place_input.setText("Serengeti")
    fetch._handle_places(_place_rows())
    _wait(qt, 180)
    fetch._handle_preview(_preview_rows())
    fetch.cap_slider.set_value(10)
    for row in range(6, fetch.species_table.rowCount()):
        item = fetch.species_table.item(row, 0)
        if item is not None:
            item.setCheckState(Qt.Unchecked)
    fetch._update_selection()

    crop.detector_segment.set_current(3)
    crop.refresh()

    if not train._available:
        train._available = True
        train.banner.hide()
        train._update_start()

    infer.set_model(manifest.get("training", {}).get("best"))
    infer.set_source(raw_files["panthera_leo"][0])
    infer.show_results(results)
    infer.roi_editor.set_roi(
        [(0.26, 0.28), (0.74, 0.28), (0.74, 0.88), (0.26, 0.88)]
    )

    names = ["fetch", "crop", "train", "infer"]
    sizes = [(1360, 860), (1120, 720)]
    for index, name in enumerate(names):
        window.show_page(index)
        for width, height in sizes:
            window.resize(width, height)
            _wait(qt, 380)
            target = out_dir / f"{index + 1:02d}-{name}-{width}x{height}.png"
            window.grab().save(str(target))
            shown = target.resolve()
            try:
                shown = shown.relative_to(ROOT)
            except ValueError:
                pass
            print(f"saved {shown}")

    print("\nContrast on the page background:")
    for label, colour in (
        ("body", PALETTE["text"]),
        ("muted", PALETTE["muted"]),
        ("accent", PALETTE["accent"]),
    ):
        ratio = _contrast(colour, PALETTE["bg_mid"])
        print(f"  {label:<7} {colour}  {ratio:.2f}:1")
    window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
