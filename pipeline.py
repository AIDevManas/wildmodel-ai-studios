"""iNaturalist data access and the local dataset pipeline."""

from __future__ import annotations

import csv
import io
import random
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import urlparse

import cv2
import requests
from PIL import Image
from pyinaturalist import (
    get_observation_species_counts,
    get_observations,
    get_places_autocomplete,
    get_taxa_autocomplete,
)

from detector import Detector, crop_regions, select_primary
from project import Manifest, Paths, RegionSpec, TaskContext, unique_species_folder

ALLOWED_LICENSES = {"cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa"}


@dataclass(frozen=True)
class Place:
    id: int
    name: str
    display_name: str
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class TaxonChoice:
    id: int
    name: str
    common_name: str
    rank: str


@dataclass(frozen=True)
class SpeciesPreview:
    taxon_id: int
    scientific_name: str
    common_name: str
    observed: int
    photo_url: str | None = None


@dataclass(frozen=True)
class PhotoRecord:
    photo_id: int
    observation_id: int
    url: str
    license_code: str
    attribution: str
    observed_on: str | None
    source_page: str


def _coordinates(value):
    """Yield every (lng, lat) pair from a GeoJSON coordinate tree."""
    if isinstance(value, (list, tuple)):
        if len(value) >= 2 and all(isinstance(item, (int, float)) for item in value[:2]):
            yield float(value[0]), float(value[1])
        else:
            for item in value:
                yield from _coordinates(item)


def _bbox_from_geojson(geometry) -> tuple[float, float, float, float] | None:
    if not geometry:
        return None
    coordinates = list(_coordinates(geometry.get("coordinates")))
    if not coordinates:
        return None
    longitudes = [point[0] for point in coordinates]
    latitudes = [point[1] for point in coordinates]
    return (min(latitudes), min(longitudes), max(latitudes), max(longitudes))


def _regional_params(region: RegionSpec) -> dict:
    if region.place_id is not None:
        params: dict = {"place_id": region.place_id}
    elif region.bbox is not None:
        south, west, north, east = region.bbox
        params = {"swlat": south, "swlng": west, "nelat": north, "nelng": east}
    else:  # RegionSpec guarantees one of these
        raise ValueError("The region needs a place or a bounding box.")
    if region.taxon_id is not None:
        params["taxon_id"] = region.taxon_id
    return params


class INatClient:
    """Thin, testable wrapper around the iNaturalist API."""

    def search_places(self, query: str, limit: int = 8) -> list[Place]:
        response = get_places_autocomplete(q=query, per_page=limit)
        places: list[Place] = []
        for entry in response.get("results", []):
            places.append(
                Place(
                    id=int(entry["id"]),
                    name=entry.get("name") or entry.get("display_name") or "",
                    display_name=entry.get("display_name") or entry.get("name") or "",
                    bbox=_bbox_from_geojson(entry.get("bounding_box_geojson")),
                )
            )
        return places

    def search_taxa(self, query: str, limit: int = 8) -> list[TaxonChoice]:
        response = get_taxa_autocomplete(q=query, per_page=limit)
        taxa: list[TaxonChoice] = []
        for entry in response.get("results", []):
            name = entry.get("name") or ""
            taxa.append(
                TaxonChoice(
                    id=int(entry["id"]),
                    name=name,
                    common_name=entry.get("preferred_common_name") or name,
                    rank=entry.get("rank") or "",
                )
            )
        return taxa

    def preview_species(
        self,
        region: RegionSpec,
        min_observations: int = 8,
        max_species: int = 40,
    ) -> list[SpeciesPreview]:
        params = _regional_params(region)
        response = get_observation_species_counts(
            quality_grade="research",
            photos=True,
            per_page=min(max(1, max_species), 200),
            **params,
        )
        species: list[SpeciesPreview] = []
        for entry in response.get("results", []):
            taxon = entry.get("taxon") or {}
            count = int(entry.get("count") or 0)
            if count < min_observations:
                continue
            photo = taxon.get("default_photo") or {}
            species.append(
                SpeciesPreview(
                    taxon_id=int(taxon["id"]),
                    scientific_name=taxon.get("name") or "Unknown",
                    common_name=taxon.get("preferred_common_name") or taxon.get("name") or "Unknown",
                    observed=count,
                    photo_url=photo.get("medium_url") or photo.get("square_url"),
                )
            )
            if len(species) >= max_species:
                break
        return species

    def iter_species_photos(
        self,
        region: RegionSpec,
        species: SpeciesPreview,
        cap: int = 60,
        licensed_only: bool = True,
    ) -> Iterator[PhotoRecord]:
        params = _regional_params(region)
        params.pop("taxon_id", None)
        response = get_observations(
            taxon_id=species.taxon_id,
            quality_grade="research",
            photos=True,
            per_page=200,
            order_by="votes",
            **params,
        )
        seen_observations: set[int] = set()
        produced = 0
        for observation in response.get("results", []):
            observation_id = int(observation.get("id") or 0)
            if observation_id in seen_observations:
                continue
            photos = observation.get("photos") or []
            if not photos:
                continue
            photo = photos[0]
            license_code = photo.get("license_code") or ""
            if licensed_only and license_code not in ALLOWED_LICENSES:
                continue
            url = photo.get("url") or ""
            if not url:
                continue
            seen_observations.add(observation_id)
            yield PhotoRecord(
                photo_id=int(photo.get("id") or 0),
                observation_id=observation_id,
                url=url.replace("/square.", "/large."),
                license_code=license_code,
                attribution=photo.get("attribution") or "",
                observed_on=observation.get("observed_on"),
                source_page=f"https://www.inaturalist.org/observations/{observation_id}",
            )
            produced += 1
            if produced >= cap:
                return


@dataclass
class DownloadSummary:
    downloaded: int = 0
    skipped: int = 0
    failed: int = 0
    per_species: dict[str, int] = field(default_factory=dict)


USER_AGENT = "MANAS-AUTOMATIONS-WildModel-AI-Studios/1.0 (regional classifier; local research tool)"


def _download_bytes(url: str, timeout: int = 30) -> bytes:
    response = requests.get(
        url, timeout=timeout, headers={"User-Agent": USER_AGENT}
    )
    response.raise_for_status()
    return response.content


def _fetch_with_retries(url: str, fetch: Callable[[str], bytes], ctx: TaskContext) -> bytes | None:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            return fetch(url)
        except Exception as exc:  # network, TLS, timeout, HTTP
            last_error = exc
            if attempt < 3:
                ctx.log("WARN", f"Photo attempt {attempt} failed: {exc}")
                time.sleep(0.4 * attempt)
    ctx.log("ERROR", f"Gave up on {url}: {last_error}")
    return None


def _append_credit(path: Path, row: dict) -> None:
    fields = [
        "species",
        "common_name",
        "photo_id",
        "license",
        "attribution",
        "observed_on",
        "source",
        "file",
    ]
    new_file = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fields})


def download_photos(
    paths: Paths,
    manifest: Manifest,
    client: INatClient,
    region: RegionSpec,
    species: list[SpeciesPreview],
    cap: int = 60,
    licensed_only: bool = True,
    ctx: TaskContext | None = None,
    fetch: Callable[[str], bytes] | None = None,
) -> DownloadSummary:
    """Download one photo per observation and record attribution."""
    context = ctx or TaskContext()
    fetcher = fetch or _download_bytes
    paths.ensure()
    manifest.set("region", region.to_dict())
    species_data = manifest.get("species")
    if not isinstance(species_data, dict):
        species_data = {}
        manifest.set("species", species_data)
    downloads = manifest.get("downloads")
    if not isinstance(downloads, list):
        downloads = []
        manifest.set("downloads", downloads)

    known_photo_ids = {
        int(entry.get("photo_id"))
        for entry in downloads
        if isinstance(entry, dict) and entry.get("photo_id") is not None
    }
    existing_folders = {
        entry.get("folder") for entry in species_data.values() if entry.get("folder")
    }

    summary = DownloadSummary()
    total_planned = sum(max(1, min(cap, item.observed or cap)) for item in species)
    completed = 0
    cancelled = False

    try:
        for item in species:
            if context.cancelled():
                cancelled = True
                break
            key = str(item.taxon_id)
            record = species_data.get(key) or {}
            folder = record.get("folder") or unique_species_folder(
                item.scientific_name, item.taxon_id, existing_folders
            )
            existing_folders.add(folder)
            record.update(
                {
                    "taxon_id": item.taxon_id,
                    "scientific_name": item.scientific_name,
                    "common_name": item.common_name,
                    "folder": folder,
                    "observed": item.observed,
                }
            )
            record.setdefault("downloaded", 0)
            species_data[key] = record
            summary.per_species.setdefault(folder, 0)
            destination_dir = paths.raw_dir / folder
            destination_dir.mkdir(parents=True, exist_ok=True)

            for photo in client.iter_species_photos(
                region, item, cap=cap, licensed_only=licensed_only
            ):
                if context.cancelled():
                    cancelled = True
                    break
                suffix = Path(urlparse(photo.url).path).suffix.lower()
                if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
                    suffix = ".jpg"
                stem = photo.photo_id or photo.observation_id
                destination = destination_dir / f"{stem}{suffix}"
                if destination.exists() or (
                    photo.photo_id and photo.photo_id in known_photo_ids
                ):
                    summary.skipped += 1
                    completed += 1
                    context.progress(
                        min(100, round(100 * completed / max(1, total_planned))),
                        f"{summary.downloaded} photos downloaded ({summary.skipped} skipped)",
                    )
                    continue

                payload = _fetch_with_retries(photo.url, fetcher, context)
                if payload is None:
                    summary.failed += 1
                    completed += 1
                    context.progress(
                        min(100, round(100 * completed / max(1, total_planned))),
                        f"Skipped an unreadable photo of {item.scientific_name}",
                    )
                    continue
                try:
                    Image.open(io.BytesIO(payload)).verify()
                except Exception as exc:
                    summary.failed += 1
                    completed += 1
                    context.log(
                        "ERROR", f"Downloaded file is not an image ({photo.url}): {exc}"
                    )
                    continue

                temporary = destination.with_name(destination.name + ".part")
                try:
                    temporary.write_bytes(payload)
                    temporary.replace(destination)
                finally:
                    if temporary.exists():
                        temporary.unlink()

                downloads.append(
                    {
                        "photo_id": photo.photo_id,
                        "observation_id": photo.observation_id,
                        "taxon_id": item.taxon_id,
                        "species": item.scientific_name,
                        "common_name": item.common_name,
                        "folder": folder,
                        "file": str(destination.relative_to(paths.root)),
                        "license": photo.license_code,
                        "attribution": photo.attribution,
                        "observed_on": photo.observed_on,
                        "source": photo.source_page,
                    }
                )
                known_photo_ids.add(photo.photo_id)
                record["downloaded"] = int(record.get("downloaded") or 0) + 1
                summary.downloaded += 1
                summary.per_species[folder] += 1
                completed += 1
                _append_credit(
                    paths.root / "CREDITS.csv",
                    {
                        **downloads[-1],
                        "license": photo.license_code,
                    },
                )
                context.progress(
                    min(100, round(100 * completed / max(1, total_planned))),
                    f"{summary.downloaded} photos downloaded",
                )
            if cancelled:
                break
    finally:
        manifest.save()

    if cancelled:
        context.log("WARN", "Download cancelled; completed photos were kept.")
    context.progress(100, f"{summary.downloaded} photos downloaded")
    return summary


@dataclass
class CropSummary:
    images: int = 0
    crops: int = 0
    fallbacks: int = 0
    empty: int = 0
    per_species: dict[str, int] = field(default_factory=dict)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def crop_raw(
    paths: Paths,
    manifest: Manifest,
    detector: Detector,
    padding: float = 0.2,
    min_confidence: float = 0.25,
    fallback: bool = True,
    ctx: TaskContext | None = None,
) -> CropSummary:
    """Keep the single best animal crop per raw image."""
    context = ctx or TaskContext()
    paths.ensure()
    if paths.cropped_dir.exists():
        shutil.rmtree(paths.cropped_dir)
    paths.cropped_dir.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(
        path
        for path in paths.raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    summary = CropSummary()
    species_data = manifest.get("species")
    if not isinstance(species_data, dict):
        species_data = {}

    for index, source in enumerate(raw_files, start=1):
        if context.cancelled():
            context.log("WARN", "Cropping cancelled; finished crops were kept.")
            break
        folder = source.parent.name
        image = cv2.imread(str(source))
        if image is None:
            summary.empty += 1
            context.log("ERROR", f"Could not read {source.name}; skipped it.")
            continue
        height, width = image.shape[:2]
        detections = [
            detection
            for detection in detector.detect(image)
            if detection.confidence >= min_confidence
        ]
        primary = select_primary(detections, width, height)
        destination_dir = paths.cropped_dir / folder
        destination_dir.mkdir(parents=True, exist_ok=True)

        if primary is not None:
            crops = crop_regions(image, [primary], padding)
            if crops:
                destination = destination_dir / f"{source.stem}.jpg"
                cv2.imwrite(
                    str(destination), crops[0][1], [int(cv2.IMWRITE_JPEG_QUALITY), 95]
                )
                summary.crops += 1
                summary.per_species[folder] = summary.per_species.get(folder, 0) + 1
            else:
                summary.empty += 1
        elif fallback:
            destination = destination_dir / f"{source.stem}__full.jpg"
            shutil.copy2(source, destination)
            summary.fallbacks += 1
            summary.per_species[folder] = summary.per_species.get(folder, 0) + 1
            context.log(
                "WARN", f"No animal found in {source.name}; kept the full frame."
            )
        else:
            summary.empty += 1
            context.log("WARN", f"No animal found in {source.name}; skipped it.")

        summary.images += 1
        context.progress(
            min(100, round(100 * index / max(1, len(raw_files)))),
            f"Cropped {summary.crops + summary.fallbacks} of {len(raw_files)} images",
        )

    for key, record in species_data.items():
        if not isinstance(record, dict):
            continue
        folder = record.get("folder")
        record["cropped"] = summary.per_species.get(folder, 0)
    manifest.set("crop", {
        "images": summary.images,
        "crops": summary.crops,
        "fallbacks": summary.fallbacks,
        "empty": summary.empty,
        "padding": padding,
        "min_confidence": min_confidence,
    })
    manifest.save()
    context.progress(100, f"{summary.crops + summary.fallbacks} crops ready")
    return summary


@dataclass
class DatasetSummary:
    root: Path
    classes: int
    train: int
    val: int
    fallbacks: int
    skipped: list[str] = field(default_factory=list)


def build_dataset(
    paths: Paths,
    manifest: Manifest,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> DatasetSummary:
    """Rebuild train/val with a deterministic, class-safe split."""
    paths.ensure()
    for directory in (paths.train_dir, paths.val_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)

    class_dirs = (
        sorted(path for path in paths.cropped_dir.iterdir() if path.is_dir())
        if paths.cropped_dir.exists()
        else []
    )
    skipped: list[str] = []
    accepted: list[str] = []
    train_total = 0
    val_total = 0
    fallbacks = 0

    for class_dir in class_dirs:
        files = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        fallbacks += sum(1 for path in files if path.stem.endswith("__full"))
        if len(files) < 2:
            skipped.append(class_dir.name)
            continue
        rng = random.Random(f"{seed}:{class_dir.name}")
        shuffled = files[:]
        rng.shuffle(shuffled)
        val_count = max(1, round(len(shuffled) * val_fraction))
        val_count = min(val_count, len(shuffled) - 1)
        val_files = shuffled[:val_count]
        train_files = shuffled[val_count:]
        for split, selection in (("train", train_files), ("val", val_files)):
            target = paths.dataset_dir / split / class_dir.name
            target.mkdir(parents=True, exist_ok=True)
            for source in selection:
                shutil.copy2(source, target / source.name)
        accepted.append(class_dir.name)
        train_total += len(train_files)
        val_total += len(val_files)

    (paths.dataset_dir / "classes.txt").write_text(
        "\n".join(accepted) + ("\n" if accepted else ""), encoding="utf-8"
    )
    manifest.set(
        "dataset",
        {
            "root": str(paths.dataset_dir.relative_to(paths.root)),
            "classes": len(accepted),
            "names": accepted,
            "train": train_total,
            "val": val_total,
            "fallbacks": fallbacks,
            "skipped": skipped,
            "val_fraction": val_fraction,
            "seed": seed,
        },
    )
    manifest.save()
    return DatasetSummary(
        root=paths.dataset_dir,
        classes=len(accepted),
        train=train_total,
        val=val_total,
        fallbacks=fallbacks,
        skipped=skipped,
    )


@dataclass
class TrainConfig:
    base_model: str = "yolo11n-cls.pt"
    epochs: int = 30
    imgsz: int = 224
    batch: int = 16
    device: str = "auto"


@dataclass
class TrainResult:
    run_dir: Path | None
    best: Path | None
    top1: float | None
    top5: float | None
    history: list[dict]
    cancelled: bool = False


class TrainingUnavailable(RuntimeError):
    pass


class TrainingCancelled(RuntimeError):
    pass


def _can_import(module_name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _yolo_class():
    if not _can_import("ultralytics"):
        raise TrainingUnavailable(
            "Install requirements-train.txt to train a model. "
            "The rest of the studio still works without it."
        )
    from ultralytics import YOLO

    return YOLO


def training_available() -> tuple[bool, str]:
    if not _can_import("ultralytics"):
        return False, (
            "Install requirements-train.txt to train a model: "
            "pip install -r requirements-train.txt"
        )
    return True, "YOLO11 classification is ready."


def next_run_dir(runs_root: Path) -> Path:
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    highest = 0
    for entry in runs_root.iterdir():
        match = re.fullmatch(r"run-(\d+)", entry.name)
        if match and entry.is_dir():
            highest = max(highest, int(match.group(1)))
    return runs_root / f"run-{highest + 1:02d}"


def parse_results_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not Path(path).exists():
        return rows
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            row = {
                (key or "").strip(): (value or "").strip()
                for key, value in raw.items()
            }
            try:
                epoch = int(float(row.get("epoch") or 0))
            except ValueError:
                continue
            if epoch <= 0:
                continue
            rows.append(
                {
                    "epoch": epoch,
                    "top1": _as_float(row.get("metrics/accuracy_top1") or row.get("top1")),
                    "top5": _as_float(row.get("metrics/accuracy_top5") or row.get("top5")),
                    "loss": _as_float(
                        row.get("train/loss")
                        or row.get("val/loss")
                        or row.get("loss")
                    ),
                }
            )
    return rows


def _as_float(value) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def train_classifier(
    paths: Paths,
    manifest: Manifest,
    config: TrainConfig,
    ctx: TaskContext | None = None,
) -> TrainResult:
    context = ctx or TaskContext()
    paths.ensure()
    class_folders = (
        [path for path in paths.train_dir.iterdir() if path.is_dir()]
        if paths.train_dir.exists()
        else []
    )
    if not class_folders:
        raise ValueError("Build the dataset before training: no training images found.")
    if not paths.val_dir.exists() or not any(paths.val_dir.iterdir()):
        raise ValueError("Build the dataset before training: no validation images found.")

    yolo_class = _yolo_class()
    run_dir = next_run_dir(paths.runs_dir)
    history: list[dict] = []
    cancelled = False
    total_epochs = max(1, int(config.epochs))

    def _record_epoch(trainer) -> dict:
        metrics = getattr(trainer, "metrics", {}) or {}
        epoch_number = int(getattr(trainer, "epoch", 0)) + 1
        loss_val = _as_float(metrics.get("train/loss", metrics.get("loss")))
        if loss_val is None:
            tloss = getattr(trainer, "tloss", None)
            if tloss is not None:
                try:
                    loss_val = float(tloss.item() if hasattr(tloss, "item") else tloss)
                except (TypeError, ValueError):
                    loss_val = None
        row = {
            "epoch": epoch_number,
            "top1": _as_float(metrics.get("metrics/accuracy_top1")) or 0.0,
            "top5": _as_float(metrics.get("metrics/accuracy_top5")) or 0.0,
            "loss": loss_val if loss_val is not None else 0.0,
        }
        if history and history[-1].get("epoch") == epoch_number:
            history[-1] = row
        else:
            history.append(row)
        return row

    def on_epoch_end(trainer) -> None:
        if context.cancelled():
            raise TrainingCancelled("Training cancelled.")
        row = _record_epoch(trainer)
        context.emit("epoch", row)
        context.progress(
            min(100, round(100 * row["epoch"] / total_epochs)),
            f"Epoch {row['epoch']} of {total_epochs}: top-1 {row['top1']:.2f}",
        )

    def on_fit_epoch_end(trainer) -> None:
        if context.cancelled():
            raise TrainingCancelled("Training cancelled.")
        row = _record_epoch(trainer)
        context.emit("epoch", row)
        context.progress(
            min(100, round(100 * row["epoch"] / total_epochs)),
            f"Epoch {row['epoch']} of {total_epochs}: top-1 {row['top1']:.2f}",
        )

    model = yolo_class(config.base_model)
    supports_append = hasattr(model, "add_callback")
    if supports_append:
        model.add_callback("on_train_epoch_end", on_epoch_end)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    kwargs = {
        "data": str(paths.dataset_dir),
        "project": str(paths.runs_dir),
        "name": run_dir.name,
        "exist_ok": False,
        "epochs": total_epochs,
        "imgsz": int(config.imgsz),
        "batch": int(config.batch),
        "plots": False,
        "verbose": False,
    }
    if config.device and config.device != "auto":
        kwargs["device"] = config.device
    if not supports_append:
        kwargs["callbacks"] = {"on_train_epoch_end": on_epoch_end}

    try:
        model.train(**kwargs)
    except TrainingCancelled:
        cancelled = True
        context.log("WARN", "Training cancelled; the latest checkpoint was kept.")
    finally:
        actual_run = Path(getattr(getattr(model, "trainer", None), "save_dir", run_dir))
        if not actual_run.exists():
            actual_run = run_dir
        parsed = parse_results_csv(actual_run / "results.csv")
        if parsed:
            history = parsed
        best = actual_run / "weights" / "best.pt"
        best_path = best if best.exists() else None
        top1 = history[-1]["top1"] if history else None
        top5 = history[-1]["top5"] if history else None
        manifest.set(
            "training",
            {
                "run": str(actual_run.relative_to(paths.root))
                if actual_run.is_relative_to(paths.root)
                else str(actual_run),
                "best": str(best_path.relative_to(paths.root))
                if best_path is not None and best_path.is_relative_to(paths.root)
                else (str(best_path) if best_path else None),
                "base_model": config.base_model,
                "epochs": total_epochs,
                "top1": top1,
                "top5": top5,
                "cancelled": cancelled,
                "history": history,
            },
        )
        manifest.save()

    return TrainResult(
        run_dir=actual_run,
        best=best_path,
        top1=top1,
        top5=top5,
        history=history,
        cancelled=cancelled,
    )
