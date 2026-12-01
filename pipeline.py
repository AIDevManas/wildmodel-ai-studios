"""iNaturalist data access and the local dataset pipeline."""

from __future__ import annotations

import csv
import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import urlparse

import requests
from PIL import Image
from pyinaturalist import (
    get_observation_species_counts,
    get_observations,
    get_places_autocomplete,
    get_taxa_autocomplete,
)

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


USER_AGENT = "MANASAIDEV-Wildlife-Studio/1.0 (regional classifier; local research tool)"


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
                if destination.exists() or photo.photo_id in known_photo_ids:
                    summary.skipped += 1
                    completed += 1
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
