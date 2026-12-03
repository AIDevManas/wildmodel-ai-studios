"""Project paths, region validation, manifest persistence and task plumbing."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

PROJECT_DIR = Path(__file__).resolve().parent


def resource_dir() -> Path:
    """Return bundled read-only asset root (PyInstaller _MEIPASS or source root)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        return Path(meipass)
    return PROJECT_DIR


def user_data_dir() -> Path:
    """Return a writable per-user data directory across Linux, macOS and Windows."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "MANAS AUTOMATIONS" / "WildModel AI Studios"


def default_workspace_dir() -> Path:
    """Choose the project workspace directory safely for source or packaged runs."""
    override = os.environ.get("WILDMODEL_WORKSPACE", "").strip()
    if override:
        return Path(override).expanduser()
    if getattr(sys, "frozen", False) or os.environ.get("APPIMAGE"):
        return user_data_dir() / "wildlife_project"
    return PROJECT_DIR / "wildlife_project"


WORKSPACE_DIR = default_workspace_dir()

GENERATED_DIRS = ("raw", "cropped", "dataset", "runs", "exports")

ProgressCallback = Callable[[int, str], None]
LogCallback = Callable[[str, str], None]
EventCallback = Callable[[str, Any], None]
CancelCheck = Callable[[], bool]


def _noop_progress(percent: int, message: str) -> None:
    pass


def _noop_log(level: str, message: str) -> None:
    pass


def _noop_event(name: str, payload: Any) -> None:
    pass


def _never_cancelled() -> bool:
    return False


@dataclass
class TaskContext:
    progress: ProgressCallback = _noop_progress
    log: LogCallback = _noop_log
    emit: EventCallback = _noop_event
    cancelled: CancelCheck = _never_cancelled


def sanitize_species_name(name: str) -> str:
    """Turn a scientific name into a safe, stable folder name."""
    normalized = unicodedata.normalize("NFKD", name)
    ascii_name = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_name = ascii_name.replace("'", "").replace("\u2019", "")
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")
    return slug or "unknown"


def unique_species_folder(name: str, taxon_id: int | None, existing: set[str]) -> str:
    base = sanitize_species_name(name)
    if base not in existing:
        return base
    candidate = f"{base}_{taxon_id}" if taxon_id is not None else f"{base}_2"
    if candidate not in existing:
        return candidate
    index = 3
    while f"{base}_{index}" in existing:
        index += 1
    return f"{base}_{index}"


def validate_bbox(
    sw_lat: float, sw_lng: float, ne_lat: float, ne_lng: float
) -> tuple[float, float, float, float]:
    values = tuple(float(value) for value in (sw_lat, sw_lng, ne_lat, ne_lng))
    south, west, north, east = values
    if not -90.0 <= south <= 90.0 or not -90.0 <= north <= 90.0:
        raise ValueError("Latitude must be between -90 and 90 degrees.")
    if not -180.0 <= west <= 180.0 or not -180.0 <= east <= 180.0:
        raise ValueError("Longitude must be between -180 and 180 degrees.")
    if south >= north:
        raise ValueError("South latitude must be less than north latitude.")
    if west >= east:
        raise ValueError("West longitude must be less than east longitude.")
    return values


@dataclass(frozen=True)
class RegionSpec:
    name: str
    place_id: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    taxon_id: int | None = None
    taxon_name: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Give the region a name.")
        if self.bbox is not None:
            object.__setattr__(self, "bbox", validate_bbox(*self.bbox))
        if self.place_id is None and self.bbox is None:
            raise ValueError("Provide an iNaturalist place or a bounding box.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "place_id": self.place_id,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "taxon_id": self.taxon_id,
            "taxon_name": self.taxon_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RegionSpec":
        bbox = data.get("bbox")
        return cls(
            name=data["name"],
            place_id=data.get("place_id"),
            bbox=tuple(bbox) if bbox is not None else None,
            taxon_id=data.get("taxon_id"),
            taxon_name=data.get("taxon_name"),
        )


@dataclass(frozen=True)
class Paths:
    root: Path = WORKSPACE_DIR

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def cropped_dir(self) -> Path:
        return self.root / "cropped"

    @property
    def dataset_dir(self) -> Path:
        return self.root / "dataset"

    @property
    def train_dir(self) -> Path:
        return self.dataset_dir / "train"

    @property
    def val_dir(self) -> Path:
        return self.dataset_dir / "val"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def exports_dir(self) -> Path:
        return self.root / "exports"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def ensure(self) -> "Paths":
        for directory in (
            self.root,
            self.raw_dir,
            self.cropped_dir,
            self.dataset_dir,
            self.train_dir,
            self.val_dir,
            self.runs_dir,
            self.exports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return self


class Manifest:
    """A small JSON document written atomically after each stage."""

    def __init__(self, path: Path, data: dict[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = dict(data) if data is not None else {"version": 1}
        self.data.setdefault("version", 1)

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        target = Path(path)
        if not target.exists():
            return cls(target)
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"The manifest is not valid JSON: {target}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"The manifest must contain an object: {target}")
        return cls(target, data)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self.data, handle, indent=2, ensure_ascii=False, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)


def reset_workspace(paths: Paths) -> None:
    """Delete generated content while leaving unrelated files untouched."""
    for name in GENERATED_DIRS:
        target = paths.root / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    for filename in (paths.manifest_path, paths.root / "CREDITS.csv"):
        if filename.exists():
            filename.unlink()
    paths.ensure()
