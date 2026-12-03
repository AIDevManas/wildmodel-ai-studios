"""Free OpenStreetMap geocoding, Web Mercator projection, and tile helpers."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

import requests

TILE_SIZE = 256
MIN_ZOOM = 1
MAX_ZOOM = 17
MAX_MERCATOR_LAT = 85.05112878

USER_AGENT = "WildModel-AI-Studios/1.0 (MANAS AUTOMATIONS; open-source wildlife desktop app)"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

TILE_PROVIDERS: dict[str, dict[str, str]] = {
    "osm": {
        "label": "OSM",
        "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "attribution": "© OpenStreetMap",
    },
    "topo": {
        "label": "Topo",
        "url": "https://tile.opentopomap.org/{z}/{x}/{y}.png",
        "attribution": "© OpenStreetMap · OpenTopoMap",
    },
    "satellite": {
        "label": "Satellite",
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attribution": "© Esri, Maxar",
    },
}

# Coarse natural-earth-style polygons (lon, lat) used as a clean cartographic
# fallback before tiles arrive or when running completely offline.
WORLD_LAND_POLYGONS: tuple[tuple[tuple[float, float], ...], ...] = (
    # Africa + Eurasia landmass simplified outline
    (
        (-17.5, 14.7), (-16.0, 21.0), (-13.2, 27.6), (-5.8, 35.8), (-1.5, 35.3),
        (3.0, 36.8), (10.2, 37.3), (11.5, 33.1), (20.0, 32.5), (32.5, 31.2),
        (34.5, 36.5), (27.0, 38.5), (26.0, 41.0), (22.5, 40.5), (19.5, 42.0),
        (13.8, 45.6), (12.4, 44.0), (16.0, 40.5), (18.4, 39.8), (15.5, 38.0),
        (12.3, 41.8), (8.9, 44.4), (5.0, 43.3), (3.1, 42.4), (-0.5, 38.5),
        (-5.6, 36.0), (-9.3, 38.7), (-9.2, 43.0), (-1.8, 43.4), (-4.5, 48.4),
        (2.0, 51.0), (8.5, 54.0), (8.1, 57.1), (10.7, 57.7), (12.6, 55.6),
        (10.5, 59.9), (5.3, 60.4), (10.4, 63.4), (18.9, 69.6), (28.0, 71.1),
        (40.0, 67.5), (44.0, 66.0), (60.0, 69.5), (73.0, 72.5), (104.0, 77.2),
        (135.0, 71.5), (170.0, 69.0), (179.0, 66.0), (170.0, 60.0), (156.5, 51.0),
        (141.0, 53.0), (135.0, 43.5), (129.0, 35.1), (126.5, 37.5), (121.5, 38.9),
        (121.9, 31.2), (114.2, 22.3), (108.5, 21.5), (109.2, 12.2), (104.9, 8.6),
        (100.5, 13.7), (103.8, 1.3), (98.5, 8.0), (96.2, 16.5), (91.8, 22.3),
        (86.9, 20.5), (80.3, 13.1), (77.5, 8.1), (72.8, 19.0), (67.0, 24.8),
        (61.5, 25.2), (56.3, 26.2), (51.5, 25.3), (48.0, 29.5), (56.5, 22.5),
        (54.0, 17.0), (45.0, 12.8), (43.4, 12.6), (43.2, 15.0), (38.0, 21.5),
        (33.8, 27.2), (32.6, 29.9), (32.5, 31.0), (35.0, 29.5), (43.3, 11.6),
        (51.3, 11.9), (49.0, 4.5), (41.5, -1.6), (39.7, -4.1), (40.5, -10.5),
        (35.0, -19.8), (32.9, -25.9), (31.0, -29.8), (27.9, -33.0), (20.0, -34.8),
        (18.4, -34.0), (14.5, -22.9), (13.2, -8.8), (9.4, 0.4), (9.7, 4.0),
        (3.4, 6.4), (-4.0, 5.3), (-10.8, 6.3), (-13.7, 9.5), (-17.5, 14.7),
    ),
    # Madagascar
    (
        (49.3, -12.0), (50.4, -15.5), (47.5, -25.0), (44.0, -25.2),
        (43.3, -20.2), (46.3, -15.7), (49.3, -12.0),
    ),
    # Great Britain & Ireland
    (
        (-5.5, 50.1), (-3.0, 51.4), (-4.8, 55.0), (-5.0, 58.5),
        (-2.0, 57.6), (-1.4, 55.0), (1.7, 52.5), (1.3, 51.1), (-5.5, 50.1),
    ),
    # North America
    (
        (-168.0, 65.5), (-162.0, 70.0), (-135.0, 69.5), (-95.0, 70.0),
        (-82.0, 63.0), (-64.0, 60.0), (-55.6, 52.0), (-60.0, 46.5),
        (-70.0, 41.8), (-75.5, 35.2), (-80.2, 25.8), (-82.5, 27.9),
        (-89.0, 29.2), (-97.2, 26.0), (-96.1, 19.2), (-90.4, 21.3),
        (-87.0, 21.0), (-83.5, 15.0), (-79.5, 9.0), (-77.3, 8.6),
        (-85.0, 10.5), (-92.2, 14.5), (-105.5, 20.5), (-110.0, 23.0),
        (-117.1, 32.5), (-122.4, 37.8), (-124.5, 48.4), (-135.0, 57.0),
        (-150.0, 60.5), (-162.0, 55.0), (-166.0, 60.0), (-168.0, 65.5),
    ),
    # South America
    (
        (-77.5, 9.0), (-72.0, 11.8), (-62.0, 10.6), (-50.0, 1.5),
        (-35.0, -6.0), (-38.5, -13.0), (-43.2, -23.0), (-52.0, -33.8),
        (-58.0, -38.5), (-65.0, -43.0), (-68.5, -54.8), (-74.0, -52.5),
        (-73.5, -42.0), (-71.6, -33.0), (-70.3, -18.5), (-77.1, -12.0),
        (-81.3, -4.7), (-79.9, -2.2), (-77.5, 9.0),
    ),
    # Australia
    (
        (114.1, -22.0), (122.2, -17.9), (130.8, -12.4), (136.8, -12.2),
        (142.5, -10.8), (150.5, -22.5), (153.6, -28.2), (149.9, -37.5),
        (144.9, -38.4), (138.6, -35.0), (129.0, -31.7), (115.1, -34.3),
        (114.1, -22.0),
    ),
)

# Notable East African & major reference lakes drawn as subtle water features offline
MAJOR_LAKES_POLYGONS: tuple[tuple[tuple[float, float], ...], ...] = (
    # Lake Victoria (immediately west of Serengeti)
    (
        (31.8, -0.3), (33.3, 0.4), (34.7, -0.1), (34.0, -1.6),
        (33.9, -2.6), (32.8, -2.9), (31.7, -2.2), (31.8, -0.3),
    ),
    # Lake Tanganyika
    (
        (29.1, -3.4), (29.7, -4.9), (30.6, -6.9), (31.1, -8.8),
        (30.5, -8.7), (29.5, -6.5), (29.0, -4.5), (29.1, -3.4),
    ),
    # Lake Malawi
    (
        (34.0, -9.5), (34.7, -11.2), (34.9, -13.4), (35.2, -14.4),
        (34.5, -14.1), (34.2, -12.0), (33.9, -10.3), (34.0, -9.5),
    ),
    # Lake Turkana
    (
        (35.9, 4.5), (36.3, 4.3), (36.7, 2.7), (36.5, 2.4),
        (36.0, 3.0), (35.8, 3.9), (35.9, 4.5),
    ),
    # North American Great Lakes (Lakes Superior + Michigan-Huron outline)
    (
        (-92.1, 46.8), (-88.5, 48.8), (-84.6, 46.5), (-83.5, 45.8),
        (-82.4, 43.0), (-84.8, 45.8), (-87.9, 42.0), (-87.1, 45.2),
        (-90.8, 46.8), (-92.1, 46.8),
    ),
)


@dataclass(frozen=True)
class GeoPlace:
    """Geocoded geographic place or coordinate match from Nominatim."""

    name: str
    display_name: str
    lat: float
    lon: float
    bbox: tuple[float, float, float, float] | None = None
    source: str = "nominatim"


def clamp_lat(lat: float) -> float:
    return max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, float(lat)))


def wrap_lon(lon: float) -> float:
    value = (float(lon) + 180.0) % 360.0 - 180.0
    return 180.0 if value == -180.0 and float(lon) > 0 else value


def normalize_bbox(
    bbox: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Return ordered, clamped (south, west, north, east) coordinates."""
    s, w, n, e = (float(v) for v in bbox)
    south, north = clamp_lat(min(s, n)), clamp_lat(max(s, n))
    west, east = max(-180.0, min(w, e)), min(180.0, max(w, e))
    return (south, west, north, east)


def lat_lon_to_world_px(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    """Convert geographic (lat, lon) to Web Mercator pixel coordinates at `zoom`."""
    scale = TILE_SIZE * (2**zoom)
    lat_rad = math.radians(clamp_lat(lat))
    x = ((wrap_lon(lon) + 180.0) / 360.0) * scale
    sin_lat = math.sin(lat_rad)
    y = (0.5 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)) * scale
    return (x, y)


def world_px_to_lat_lon(px: float, py: float, zoom: int) -> tuple[float, float]:
    """Convert Web Mercator pixel coordinates at `zoom` back to (lat, lon)."""
    scale = TILE_SIZE * (2**zoom)
    lon = wrap_lon((px / scale) * 360.0 - 180.0)
    clamped_y = max(0.0, min(float(scale), float(py)))
    n = math.pi - 2.0 * math.pi * clamped_y / scale
    lat = math.degrees(math.atan(math.sinh(n)))
    return (clamp_lat(lat), lon)


def world_px_to_tile(px: float, py: float) -> tuple[int, int]:
    return (int(math.floor(px / TILE_SIZE)), int(math.floor(py / TILE_SIZE)))


def fit_bbox_view(
    bbox: tuple[float, float, float, float],
    width_px: int,
    height_px: int,
    padding: float = 0.28,
) -> tuple[float, float, int]:
    """Return (center_lat, center_lon, zoom) that fits `bbox` inside viewport."""
    south, west, north, east = normalize_bbox(bbox)
    center_lat = (south + north) / 2.0
    center_lon = (west + east) / 2.0
    usable_h = (height_px - 64) if height_px > 120 else height_px
    avail_w = max(64.0, width_px * (1.0 - padding))
    avail_h = max(48.0, usable_h * (1.0 - padding))
    for z in range(14, MIN_ZOOM - 1, -1):
        sw_x, sw_y = lat_lon_to_world_px(south, west, z)
        ne_x, ne_y = lat_lon_to_world_px(north, east, z)
        span_w = abs(ne_x - sw_x)
        span_h = abs(sw_y - ne_y)
        if span_w <= avail_w and span_h <= avail_h:
            return (center_lat, center_lon, z)
    return (center_lat, center_lon, MIN_ZOOM)


def bbox_dimensions_km(
    bbox: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Return approximate (width_km, height_km) for a geographic bounding box."""
    south, west, north, east = normalize_bbox(bbox)
    mid_lat = (south + north) / 2.0
    height_km = abs(north - south) * 111.32
    width_km = abs(east - west) * 111.32 * max(0.05, math.cos(math.radians(mid_lat)))
    return (width_km, height_km)


def meters_per_pixel(lat: float, zoom: int) -> float:
    return 156543.03392 * math.cos(math.radians(clamp_lat(lat))) / (2**zoom)


def nice_scale_bar(lat: float, zoom: int, max_px: int = 92) -> tuple[int, str]:
    """Return (pixel_width, formatted_distance) for a cartographic scale bar."""
    mpp = max(0.01, meters_per_pixel(lat, zoom))
    max_meters = mpp * max_px
    steps = (
        50, 100, 200, 500,
        1_000, 2_000, 5_000, 10_000, 20_000, 50_000,
        100_000, 200_000, 500_000, 1_000_000, 2_000_000, 5_000_000,
    )
    chosen = steps[0]
    for step in steps:
        if step <= max_meters:
            chosen = step
        else:
            break
    px = max(24, int(round(chosen / mpp)))
    label = f"{chosen // 1000} km" if chosen >= 1000 else f"{chosen} m"
    return (px, label)


_COORD_RE = re.compile(
    r"^\s*([-+]?\d+(?:\.\d+)?)\s*[,;\s]\s*([-+]?\d+(?:\.\d+)?)\s*$"
)


def parse_coordinate_query(query: str) -> GeoPlace | None:
    """Parse direct 'lat, lon' text input into a bounded GeoPlace."""
    match = _COORD_RE.match(query or "")
    if not match:
        return None
    lat = float(match.group(1))
    lon = float(match.group(2))
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    delta = 0.25
    bbox = normalize_bbox((lat - delta, lon - delta, lat + delta, lon + delta))
    label = f"{lat:.4f}, {lon:.4f}"
    return GeoPlace(
        name=label,
        display_name=f"Coordinates ({label})",
        lat=lat,
        lon=lon,
        bbox=bbox,
        source="coordinates",
    )


def _nominatim_bbox(raw: Iterable | None, lat: float, lon: float) -> tuple[float, float, float, float]:
    values = list(raw) if raw else []
    if len(values) == 4:
        try:
            # Nominatim returns [south, north, west, east]
            south, north, west, east = (float(v) for v in values)
            return normalize_bbox((south, west, north, east))
        except (TypeError, ValueError):
            pass
    delta = 0.2
    return normalize_bbox((lat - delta, lon - delta, lat + delta, lon + delta))


def geocode_osm(
    query: str,
    limit: int = 6,
    session: requests.Session | None = None,
) -> list[GeoPlace]:
    """Search global places via the free OpenStreetMap Nominatim API."""
    cleaned = (query or "").strip()
    if not cleaned:
        return []

    direct = parse_coordinate_query(cleaned)
    if direct is not None:
        return [direct]

    http = session or requests
    response = http.get(
        NOMINATIM_URL,
        params={
            "q": cleaned,
            "format": "jsonv2",
            "limit": max(1, min(int(limit), 10)),
            "addressdetails": 0,
        },
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout=10,
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        return []

    places: list[GeoPlace] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            lat = float(row["lat"])
            lon = float(row["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        display = str(row.get("display_name") or row.get("name") or f"{lat:.4f}, {lon:.4f}")
        short_name = str(row.get("name") or display.split(",")[0].strip())
        bbox = _nominatim_bbox(row.get("boundingbox"), lat, lon)
        places.append(
            GeoPlace(
                name=short_name,
                display_name=display,
                lat=lat,
                lon=lon,
                bbox=bbox,
                source="nominatim",
            )
        )
    return places


def tile_url(provider: str, z: int, x: int, y: int) -> str:
    spec = TILE_PROVIDERS.get(provider) or TILE_PROVIDERS["osm"]
    return spec["url"].format(z=z, x=x, y=y)


def tile_attribution(provider: str) -> str:
    spec = TILE_PROVIDERS.get(provider) or TILE_PROVIDERS["osm"]
    return spec["attribution"]
