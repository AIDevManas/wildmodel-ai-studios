import map_service
from ui.map_widget import InteractiveMapWidget


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, params, headers, timeout))
        return _FakeResponse(self.payload)


def test_mercator_round_trip():
    lat, lon, zoom = -2.154, 34.832, 9
    px, py = map_service.lat_lon_to_world_px(lat, lon, zoom)
    out_lat, out_lon = map_service.world_px_to_lat_lon(px, py, zoom)
    assert abs(out_lat - lat) < 1e-6
    assert abs(out_lon - lon) < 1e-6


def test_fit_bbox_view_and_scale_bar():
    bbox = (-2.5, 34.2, -1.4, 35.3)
    clat, clon, zoom = map_service.fit_bbox_view(bbox, 640, 220)
    assert -2.1 < clat < -1.8
    assert 34.6 < clon < 34.9
    assert map_service.MIN_ZOOM <= zoom <= map_service.MAX_ZOOM

    px, label = map_service.nice_scale_bar(clat, zoom)
    assert px >= 24
    assert label.endswith(("km", "m"))


def test_geocode_osm_parses_coordinates_without_http():
    places = map_service.geocode_osm("-2.15, 34.83")
    assert len(places) == 1
    place = places[0]
    assert place.source == "coordinates"
    assert abs(place.lat - (-2.15)) < 1e-6
    assert abs(place.lon - 34.83) < 1e-6
    assert place.bbox == (-2.4, 34.58, -1.9, 35.08)


def test_geocode_osm_queries_nominatim_and_orders_bbox():
    session = _FakeSession(
        [
            {
                "name": "Yellowstone National Park",
                "display_name": "Yellowstone National Park, Wyoming, USA",
                "lat": "44.5964",
                "lon": "-110.5472",
                "boundingbox": ["44.132", "45.107", "-111.155", "-109.825"],
            }
        ]
    )
    results = map_service.geocode_osm("Yellowstone", limit=5, session=session)
    assert len(results) == 1
    assert results[0].name == "Yellowstone National Park"
    assert results[0].bbox == (44.132, -111.155, 45.107, -109.825)
    assert session.calls[0][2]["User-Agent"] == map_service.USER_AGENT


def test_tile_urls_and_widget_interaction(qapp, tmp_path):
    assert "tile.openstreetmap.org" in map_service.tile_url("osm", 5, 19, 16)
    assert "tile.opentopomap.org" in map_service.tile_url("topo", 5, 19, 16)
    assert "arcgisonline.com" in map_service.tile_url("satellite", 5, 19, 16)
    assert list(map_service.TILE_PROVIDERS) == ["osm", "topo", "satellite"]

    widget = InteractiveMapWidget(cache_dir=tmp_path, fetch_tiles=False)
    widget.resize(500, 220)
    assert widget.provider() == "osm"
    widget.set_bbox((-2.5, 34.2, -1.4, 35.3), label="Serengeti", fit=True)
    assert widget.bbox() == (-2.5, 34.2, -1.4, 35.3)
    before = widget.zoom()
    widget.zoom_in()
    assert widget.zoom() == before + 1
    widget.set_provider("satellite")
    assert widget.provider() == "satellite"
    widget.repaint()
