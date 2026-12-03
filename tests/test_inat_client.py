import pipeline
from pipeline import INatClient, SpeciesPreview
from project import RegionSpec

PLACE = {
    "id": 46551,
    "name": "Serengeti",
    "display_name": "Serengeti, TZ, MA",
    "bounding_box_geojson": {
        "type": "Polygon",
        "coordinates": [
            [
                [34.2161827087, -2.500797987],
                [34.2161827087, -1.4196383953],
                [35.3037720157, -1.4196383953],
                [35.3037720157, -2.500797987],
                [34.2161827087, -2.500797987],
            ]
        ],
    },
}

COUNTS = {
    "results": [
        {
            "count": 1384,
            "taxon": {
                "id": 41964,
                "name": "Panthera leo",
                "rank": "species",
                "preferred_common_name": "Lion",
                "default_photo": {"medium_url": "https://x/lion.jpg"},
            },
        },
        {
            "count": 12,
            "taxon": {
                "id": 2,
                "name": "Loxodonta africana",
                "rank": "species",
                "preferred_common_name": "African Elephant",
                "default_photo": None,
            },
        },
        {
            "count": 3,
            "taxon": {
                "id": 3,
                "name": "Rare thing",
                "rank": "species",
                "preferred_common_name": None,
                "default_photo": None,
            },
        },
    ]
}

OBS = {
    "results": [
        {
            "id": 100,
            "observed_on": "2020-01-02",
            "photos": [
                {
                    "id": 10,
                    "license_code": "cc-by",
                    "attribution": "(c) A",
                    "url": "https://static.inaturalist.org/photos/10/square.jpg",
                }
            ],
        },
        {
            "id": 101,
            "observed_on": "2020-01-03",
            "photos": [
                {
                    "id": 11,
                    "license_code": "cc-nd",
                    "attribution": "(c) B",
                    "url": "https://static.inaturalist.org/photos/11/square.jpg",
                }
            ],
        },
    ]
}


def test_search_places_maps_geojson_bbox(monkeypatch):
    monkeypatch.setattr(pipeline, "get_places_autocomplete", lambda **kw: {"results": [PLACE]})
    places = INatClient().search_places("Serengeti")
    assert len(places) == 1
    assert places[0].id == 46551
    assert places[0].bbox == (-2.500797987, 34.2161827087, -1.4196383953, 35.3037720157)


def test_preview_filters_caps_and_falls_back_to_scientific_name(monkeypatch):
    monkeypatch.setattr(pipeline, "get_observation_species_counts", lambda **kw: COUNTS)
    region = RegionSpec(name="Serengeti", place_id=46551, bbox=(-2.5, 34.2, -1.4, 35.3))
    species = INatClient().preview_species(region, min_observations=8, max_species=2)
    assert [s.scientific_name for s in species] == ["Panthera leo", "Loxodonta africana"]
    assert species[1].common_name == "African Elephant"
    assert species[0].photo_url == "https://x/lion.jpg"
    fallback = INatClient().preview_species(region, min_observations=1, max_species=3)
    assert fallback[2].common_name == "Rare thing"


def test_iter_species_photos_keeps_one_photo_per_observation(monkeypatch):
    captured = {}

    def fake_obs(**kwargs):
        captured.update(kwargs)
        return OBS

    monkeypatch.setattr(pipeline, "get_observations", fake_obs)
    region = RegionSpec(
        name="Serengeti",
        place_id=46551,
        bbox=(-2.5, 34.2, -1.4, 35.3),
        taxon_id=41944,
        taxon_name="Felidae",
    )
    species = SpeciesPreview(41964, "Panthera leo", "Lion", 1384, None)
    photos = list(INatClient().iter_species_photos(region, species, cap=5, licensed_only=True))
    assert captured["taxon_id"] == 41964
    assert len(photos) == 1
    assert photos[0].photo_id == 10
    assert photos[0].url.endswith("/large.jpg")
    assert photos[0].source_page.endswith("/observations/100")


def test_manual_bbox_is_sent_as_sw_ne(monkeypatch):
    captured = {}

    def fake_counts(**kwargs):
        captured.update(kwargs)
        return {"results": []}

    monkeypatch.setattr(pipeline, "get_observation_species_counts", fake_counts)
    region = RegionSpec(name="Study area", bbox=(-3.5, 34.0, -1.5, 35.5))
    INatClient().preview_species(region)
    assert captured["swlat"] == -3.5 and captured["nelat"] == -1.5
    assert "place_id" not in captured
