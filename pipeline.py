"""iNaturalist data access and the local dataset pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from pyinaturalist import (
    get_observation_species_counts,
    get_observations,
    get_places_autocomplete,
    get_taxa_autocomplete,
)

from project import RegionSpec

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
