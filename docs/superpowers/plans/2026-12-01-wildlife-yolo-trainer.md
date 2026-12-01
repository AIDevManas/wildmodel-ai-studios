# Region-Specific Wildlife YOLO Trainer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a working PySide6 desktop studio that fetches regional iNaturalist photos, crops animals, trains a YOLO11 classifier, and runs inference with ROI filtering.

**Architecture:** A single frameless window hosts four step pages (Fetch → Crop → Train → Infer) backed by one `wildlife_project/` workspace and an atomic `manifest.json`. All slow work runs through one `TaskManager` QThread; pages never touch disk or network directly. Detection, training and inference imports are lazy so the GUI runs without torch/ultralytics.

**Tech Stack:** Python 3.12, PySide6-Essentials 6.12, pyinaturalist, requests, OpenCV (headless), Pillow, numpy, pytest; optional ultralytics/torch for detection + training.

**Spec:** `docs/superpowers/specs/2026-12-01-wildlife-yolo-trainer-design.md`

## Global Constraints

- Python 3.12; UI uses `PySide6-Essentials==6.12.0` only — no QtWebEngine, QtLocation or QtCharts.
- Workspace is always `<repo>/wildlife_project/`; all generated paths come from `Paths`.
- Unit tests never touch the network, ultralytics, torch, or the real user workspace.
- Heavy imports (`ultralytics`, `torch`, `pytorchwildlife`) happen only inside functions that need them.
- One region per workspace; changing region after downloads requires `reset_workspace`.
- Download caps: 60 photos/species default (range 5–100), 40 species default (range 5–100), minimum 8 observations (range 1–50).
- Crop: padding 20% default (range 0–40%), confidence 0.25 default (range 0.10–0.90), minimum box area 1% of frame, one primary crop per image.
- Split: 80/20, seed 42, per class, at least 1 validation image, classes with 1 crop skipped.
- Training defaults: `yolo11n-cls.pt`, 30 epochs (1–100), imgsz 224, batch 16, device `auto`.
- Only CC0, CC-BY, CC-BY-SA, CC-BY-NC, CC-BY-NC-SA photos are used when the licence filter is on.
- UI palette: bg `#07110D`/`#0B1A16`/`#06100C`, text `#ECF5F0`, muted `#9DB3AA`, accent `#46E3A0`, amber `#E5A84B`, danger `#F07A6A`; Inter typeface; radius 18 cards / 12 controls; 4px spacing grid.
- Frame budget: 1360×860 default, 1120×720 minimum; no layout clipping at either size.
- No UI writes from worker threads; only signals cross the thread boundary.
- One task at a time globally; all long actions expose cancel.
- Every user-visible error is a short sentence plus a next action, never a bare traceback in the main panel.

## Review Focus

1. Species names with apostrophes, slashes, accents or non-Latin characters — must produce a safe, unique folder and remain readable (Task 1).
2. Detector boxes touching or crossing a frame edge — padding must clamp, never invert or overflow (Task 2).
3. A class with a single crop — the split must skip it, not crash or fabricate a validation image (Task 5).
4. An interrupted download that is resumed — no duplicates, no corrupt files, manifest stays valid (Task 4).
5. ROI polygons drawn clockwise or right-to-left — containment must be winding-independent (Task 7).

---

### Task 1: Project Model and Workspace

**Files:**
- Create: `.gitignore`, `requirements.txt`, `requirements-train.txt`, `requirements-dev.txt`, `pytest.ini`, `project.py`, `conftest.py`, `tests/__init__.py`
- Test: `tests/test_project.py`

**Interfaces:**
- Produces: `PROJECT_DIR: Path`, `WORKSPACE_DIR: Path`
- Produces: `Paths(root: Path = WORKSPACE_DIR)` with `raw_dir`, `cropped_dir`, `dataset_dir`, `train_dir`, `val_dir`, `runs_dir`, `exports_dir`, `manifest_path`, `ensure() -> Paths`
- Produces: `RegionSpec(name, place_id=None, bbox=None, taxon_id=None, taxon_name=None)` with `to_dict()`, `from_dict()`; bbox is `(sw_lat, sw_lng, ne_lat, ne_lng)`
- Produces: `sanitize_species_name(name: str) -> str`, `unique_species_folder(name, taxon_id, existing) -> str`, `validate_bbox(sw_lat, sw_lng, ne_lat, ne_lng) -> tuple`
- Produces: `Manifest(path)` with `.data`, `.get(key, default=None)`, `.set(key, value)`, `.save()`, `Manifest.load(path)`
- Produces: `reset_workspace(paths: Paths) -> None`
- Produces: `TaskContext(progress, log, emit, cancelled)` with no-op defaults

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_project.py
import json
import pytest
from project import (Manifest, Paths, RegionSpec, reset_workspace,
                     sanitize_species_name, unique_species_folder, validate_bbox)


def test_sanitize_species_name_handles_apostrophes_accents_and_slashes():
    assert sanitize_species_name("Augustine's lungless salamander") == "augustines_lungless_salamander"
    assert sanitize_species_name("Cinclodes / Olrog") == "cinclodes_olrog"
    assert sanitize_species_name("Aotus trivirgatus") == "aotus_trivirgatus"
    assert sanitize_species_name("  ") == "unknown"


def test_unique_species_folder_appends_taxon_id_on_collision():
    existing = {"puma_concolor"}
    assert unique_species_folder("Puma concolor", 1234, existing) == "puma_concolor_1234"
    assert unique_species_folder("Panthera leo", 41964, existing) == "panthera_leo"


def test_validate_bbox_rejects_inverted_and_out_of_range():
    assert validate_bbox(-3.5, 34.0, -1.5, 35.5) == (-3.5, 34.0, -1.5, 35.5)
    with pytest.raises(ValueError):
        validate_bbox(-1.0, 34.0, -3.0, 35.5)
    with pytest.raises(ValueError):
        validate_bbox(-91.0, 34.0, -3.0, 35.5)
    with pytest.raises(ValueError):
        validate_bbox(-3.5, 36.0, -1.5, 34.0)


def test_region_spec_round_trip():
    region = RegionSpec(name="Serengeti", place_id=46551, bbox=(-2.5, 34.2, -1.4, 35.3))
    assert RegionSpec.from_dict(region.to_dict()) == region
    with pytest.raises(ValueError):
        RegionSpec(name="", bbox=(-2.5, 34.2, -1.4, 35.3))


def test_manifest_round_trip_is_atomic(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = Manifest.load(path)
    manifest.set("region", {"name": "Serengeti"})
    manifest.save()
    assert not list(tmp_path.glob("*.tmp"))
    assert Manifest.load(path).get("region")["name"] == "Serengeti"
    assert json.loads(path.read_text())["version"] == 1


def test_reset_workspace_only_clears_generated_content(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    (paths.raw_dir / "photo.jpg").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("keep")
    reset_workspace(paths)
    assert not (paths.raw_dir / "photo.jpg").exists()
    assert paths.raw_dir.is_dir()
    assert (tmp_path / "notes.txt").read_text() == "keep"
    assert Manifest.load(paths.manifest_path).get("version") == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_project.py -q`
Expected: `ModuleNotFoundError: No module named 'project'`

- [ ] **Step 3: Implement `project.py` and support files**

`project.py` owns only paths, region validation, manifest persistence and the task context. `Manifest.save` writes `manifest.json.tmp` beside the target, flushes, then `os.replace`. `reset_workspace` deletes only `raw/`, `cropped/`, `dataset/`, `runs/`, `exports/` and `manifest.json`, then recreates the tree. `sanitize_species_name` uses `unicodedata.normalize("NFKD")`, drops apostrophes, lowercases, replaces non-`[a-z0-9]` runs with `_`, and falls back to `unknown`.

`requirements.txt`: PySide6-Essentials 6.12.0, pyinaturalist, opencv-python-headless, Pillow, numpy, requests.
`requirements-train.txt`: ultralytics>=8.3, torch>=2.2, torchvision>=0.17 (comment that MegaDetector additionally needs `pytorchwildlife`).
`requirements-dev.txt`: `-r requirements.txt`, pytest.
`conftest.py` inserts the repo root on `sys.path` and sets `QT_QPA_PLATFORM=offscreen` by default.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_project.py -q`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git init
git add .gitignore requirements*.txt pytest.ini project.py conftest.py tests/__init__.py tests/test_project.py
git commit -m "feat: project workspace, region model and atomic manifest"
```

---

### Task 2: Pluggable Detector

**Files:**
- Create: `detector.py`
- Test: `tests/test_detector.py`

**Interfaces:**
- Consumes: nothing (numpy/OpenCV only)
- Produces: `Detection(box: tuple[int,int,int,int], confidence: float, label: str = "animal")` with `.center -> tuple[float,float]`
- Produces: `pad_box(box, padding: float, width: int, height: int) -> tuple[int,int,int,int]`
- Produces: `select_primary(detections, width, height, min_area_ratio=0.01) -> Detection | None`
- Produces: `crop_regions(image, detections, padding) -> list[tuple[Detection, np.ndarray]]`
- Produces: `WholeImageDetector`, `YoloAnimalDetector`, `MegaDetectorWrapper`, all with `.name` and `.detect(image_bgr) -> list[Detection]`
- Produces: `create_detector(kind="auto", device=None) -> Detector`; `detector_status(kind) -> tuple[bool, str]`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_detector.py
import numpy as np
import detector
from detector import (Detection, WholeImageDetector, create_detector, crop_regions,
                      detector_status, pad_box, select_primary)


def test_pad_box_clamps_to_frame():
    assert pad_box((0, 0, 100, 100), 0.2, 100, 80) == (0, 0, 100, 80)
    assert pad_box((50, 50, 90, 70), 0.2, 100, 80) == (42, 46, 98, 74)


def test_select_primary_rejects_tiny_high_confidence_box():
    detections = [Detection((0, 0, 2, 2), 0.99), Detection((10, 10, 80, 60), 0.60)]
    assert select_primary(detections, 200, 100).confidence == 0.60


def test_whole_image_detector_covers_frame():
    result = WholeImageDetector().detect(np.zeros((40, 60, 3), np.uint8))
    assert result[0].box == (0, 0, 60, 40)


def test_crop_regions_returns_padded_crop():
    image = np.zeros((100, 200, 3), np.uint8)
    crops = crop_regions(image, [Detection((10, 10, 110, 80), 0.9)], padding=0.2)
    assert len(crops) == 1
    assert crops[0][1].shape[:2] == (94, 130)


def test_auto_falls_back_to_whole_when_ml_is_missing(monkeypatch):
    monkeypatch.setattr(detector, "_can_import", lambda name: False)
    assert isinstance(create_detector("auto"), WholeImageDetector)
    available, reason = detector_status("auto")
    assert available is False
    assert "requirements-train" in reason
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_detector.py -q`
Expected: import failure for `detector`.

- [ ] **Step 3: Implement `detector.py`**

`pad_box` rounds padding per axis, clamps to `[0, width] × [0, height]`, and guarantees `x2 > x1` / `y2 > y1`. `select_primary` filters boxes below `min_area_ratio` then picks max confidence.

`YoloAnimalDetector` lazily imports `ultralytics.YOLO`, loads `yolo11n.pt`, and keeps COCO class ids `{14..23}` only (bird through giraffe). `MegaDetectorWrapper` lazily imports `pytorchwildlife.models.detection`, raises `DetectorUnavailable` with an install hint if unavailable. `create_detector("auto")` tries MegaDetector, then YOLO, then whole-image; `detector_status` reports which happened without loading weights.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_detector.py -q`
Expected: all pass, no ultralytics import.

- [ ] **Step 5: Commit**

```bash
git add detector.py tests/test_detector.py
git commit -m "feat: pluggable animal detector with padded primary crops"
```

---

### Task 3: iNaturalist Client

**Files:**
- Create: `pipeline.py`
- Test: `tests/test_inat_client.py`

**Interfaces:**
- Consumes: `RegionSpec`, `TaskContext` from `project.py`; `pyinaturalist` API functions
- Produces: `Place(id, name, display_name, bbox)`, `TaxonChoice(id, name, common_name, rank)`
- Produces: `SpeciesPreview(taxon_id, scientific_name, common_name, observed, photo_url)`
- Produces: `PhotoRecord(photo_id, observation_id, url, license_code, attribution, observed_on, source_page)`
- Produces: `INatClient(session=None)` with `search_places(query, limit=8)`, `search_taxa(query, limit=8)`, `preview_species(region, min_observations=8, max_species=40)`, `iter_species_photos(region, species, cap=60, licensed_only=True)`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_inat_client.py
import pipeline
from pipeline import INatClient, SpeciesPreview
from project import RegionSpec

PLACE = {"id": 46551, "name": "Serengeti", "display_name": "Serengeti, TZ, MA",
         "bounding_box_geojson": {"type": "Polygon", "coordinates": [[
             [34.2161827087, -2.500797987], [34.2161827087, -1.4196383953],
             [35.3037720157, -1.4196383953], [35.3037720157, -2.500797987],
             [34.2161827087, -2.500797987]]]}}

COUNTS = {"results": [
    {"count": 1384, "taxon": {"id": 41964, "name": "Panthera leo", "rank": "species",
     "preferred_common_name": "Lion", "default_photo": {"medium_url": "https://x/lion.jpg"}}},
    {"count": 12, "taxon": {"id": 2, "name": "Loxodonta africana", "rank": "species",
     "preferred_common_name": "African Elephant", "default_photo": None}},
    {"count": 3, "taxon": {"id": 3, "name": "Rare thing", "rank": "species",
     "preferred_common_name": None, "default_photo": None}},
]}

OBS = {"results": [
    {"id": 100, "observed_on": "2020-01-02", "photos": [
        {"id": 10, "license_code": "cc-by", "attribution": "(c) A",
         "url": "https://static.inaturalist.org/photos/10/square.jpg"}]},
    {"id": 101, "observed_on": "2020-01-03", "photos": [
        {"id": 11, "license_code": "cc-nd", "attribution": "(c) B",
         "url": "https://static.inaturalist.org/photos/11/square.jpg"}]},
]}


def test_search_places_maps_geojson_bbox(monkeypatch):
    monkeypatch.setattr(pipeline, "get_places_autocomplete", lambda **kw: {"results": [PLACE]})
    place = INatClient().search_places("Serengeti")[0]
    assert place.id == 46551
    assert place.bbox == (-2.500797987, 34.2161827087, -1.4196383953, 35.3037720157)


def test_preview_filters_caps_and_falls_back_to_scientific_name(monkeypatch):
    monkeypatch.setattr(pipeline, "get_observation_species_counts", lambda **kw: COUNTS)
    region = RegionSpec(name="Serengeti", place_id=46551, bbox=(-2.5, 34.2, -1.4, 35.3))
    species = INatClient().preview_species(region, min_observations=8, max_species=2)
    assert [s.scientific_name for s in species] == ["Panthera leo", "Loxodonta africana"]
    assert species[1].common_name == "Loxodonta africana"
    assert species[0].photo_url == "https://x/lion.jpg"


def test_iter_species_photos_keeps_one_photo_per_observation(monkeypatch):
    monkeypatch.setattr(pipeline, "get_observations", lambda **kw: OBS)
    region = RegionSpec(name="Serengeti", place_id=46551, bbox=(-2.5, 34.2, -1.4, 35.3))
    species = SpeciesPreview(41964, "Panthera leo", "Lion", 1384, None)
    photos = list(INatClient().iter_species_photos(region, species, cap=5, licensed_only=True))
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
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_inat_client.py -q`
Expected: import failure for `pipeline`.

- [ ] **Step 3: Implement the client**

Use module-level imports from `pyinaturalist` (`get_places_autocomplete`, `get_taxa_autocomplete`, `get_observation_species_counts`, `get_observations`) so tests can monkeypatch them. Preview calls `get_observation_species_counts(place_id=... | swlat/swlng/nelat/nelng, taxon_id=..., quality_grade="research", photos=True, per_page=max_species)`; counts below `min_observations` are dropped. Photo iteration calls `get_observations(..., taxon_id=species.taxon_id, quality_grade="research", photos=True, per_page=200, order_by="votes")`, takes only `photos[0]` of each observation, filters licences client-side, swaps `/square.` for `/large.`, and stops at `cap`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_inat_client.py -q`
Expected: 4 passed, no network.

- [ ] **Step 5: Commit**

```bash
git add pipeline.py tests/test_inat_client.py
git commit -m "feat: iNaturalist place, taxon and species preview client"
```

---

### Task 4: Photo Download and Credits

**Files:**
- Modify: `pipeline.py`
- Test: `tests/test_download.py`

**Interfaces:**
- Consumes: `INatClient.iter_species_photos`, `Manifest`, `Paths`, `TaskContext`
- Produces: `DownloadSummary(downloaded, skipped, failed, per_species)`
- Produces: `download_photos(paths, manifest, client, region, species, cap=60, licensed_only=True, ctx=None, fetch=None) -> DownloadSummary`
- Writes: `raw/<folder>/<photo_id>.<ext>`, `CREDITS.csv`, manifest `region` + `downloads` + `species.<taxon_id>`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_download.py
import io
import csv
import pytest
from PIL import Image
from pipeline import PhotoRecord, SpeciesPreview, download_photos
from project import Manifest, Paths, RegionSpec, TaskContext

REGION = RegionSpec(name="Serengeti", place_id=46551, bbox=(-2.5, 34.2, -1.4, 35.3))
SPECIES = [SpeciesPreview(1, "Panthera leo", "Lion", 50, None)]


def jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "green").save(buf, format="JPEG")
    return buf.getvalue()


class FakeClient:
    def __init__(self, records):
        self.records = records

    def iter_species_photos(self, *args, **kwargs):
        yield from self.records


def record(photo_id=10, obs=100):
    return PhotoRecord(photo_id, obs, f"https://x/photos/{photo_id}/square.jpg",
                       "cc-by", "(c) A", "2020-01-02", f"https://x/observations/{obs}")


def test_download_writes_file_credit_and_manifest(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    summary = download_photos(paths, manifest, FakeClient([record()]), REGION, SPECIES,
                              fetch=lambda url: jpeg_bytes())
    assert summary.downloaded == 1
    assert (paths.raw_dir / "panthera_leo" / "10.jpg").exists()
    assert manifest.get("region")["place_id"] == 46551
    assert manifest.get("downloads")[0]["license"] == "cc-by"
    assert "Panthera leo" in (tmp_path / "CREDITS.csv").read_text()


def test_download_skips_existing_photo(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    target = paths.raw_dir / "panthera_leo" / "10.jpg"
    target.parent.mkdir(parents=True)
    target.write_bytes(jpeg_bytes())
    summary = download_photos(paths, manifest, FakeClient([record()]), REGION, SPECIES,
                              fetch=lambda url: pytest.fail("must not refetch"))
    assert summary.skipped == 1
    assert summary.downloaded == 0


def test_bad_image_is_a_failed_download_not_a_crash(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    summary = download_photos(paths, manifest, FakeClient([record()]), REGION, SPECIES,
                              fetch=lambda url: b"not an image")
    assert summary.failed == 1
    assert not (paths.raw_dir / "panthera_leo" / "10.jpg").exists()


def test_cancel_stops_after_current_photo(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    calls = {"n": 0}
    state = {"cancel": False}

    def fetch(url):
        calls["n"] += 1
        state["cancel"] = True
        return jpeg_bytes()

    ctx = TaskContext(cancelled=lambda: state["cancel"])
    summary = download_photos(paths, manifest, FakeClient([record(10), record(11)]),
                              REGION, SPECIES, fetch=fetch, ctx=ctx)
    assert calls["n"] == 1
    assert summary.downloaded == 1
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_download.py -q`
Expected: `ImportError: cannot import name 'download_photos'`.

- [ ] **Step 3: Implement downloading**

For each species, derive a unique folder against folders already in the manifest, record `observed`, then iterate candidates. Skip if `raw/<folder>/<id>.<ext>` exists or the photo id is already in `downloads`. Fetch to memory, validate with Pillow `Image.open(BytesIO(...)).verify()`, write via a `.part` file then `os.replace`, and append the credit row. Retry 3× with 0.4 s backoff; log each failure. Emit progress across the planned total and check `ctx.cancelled()` between photos. `CREDITS.csv` is append-only with a header.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_download.py -q`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add pipeline.py tests/test_download.py
git commit -m "feat: resumable photo download with credits and manifest records"
```

---

### Task 5: Cropping and Dataset Split

**Files:**
- Modify: `pipeline.py`
- Test: `tests/test_crop_dataset.py`

**Interfaces:**
- Consumes: `Detector`, `select_primary`, `crop_regions`, `Paths`, `Manifest`
- Produces: `CropSummary(images, crops, fallbacks, empty, per_species)`
- Produces: `crop_raw(paths, manifest, detector, padding=0.2, min_confidence=0.25, fallback=True, ctx=None) -> CropSummary`
- Produces: `DatasetSummary(root, classes, train, val, fallbacks, skipped)`
- Produces: `build_dataset(paths, manifest, val_fraction=0.2, seed=42) -> DatasetSummary`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_crop_dataset.py
import cv2
import numpy as np
from detector import Detection
from pipeline import build_dataset, crop_raw
from project import Manifest, Paths


class FakeDetector:
    name = "fake"

    def __init__(self, boxes=None):
        self.boxes = boxes or []

    def detect(self, image):
        return [Detection(b, c) for b, c in self.boxes]


def test_crop_raw_keeps_one_primary_crop_per_image(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    image = np.zeros((100, 200, 3), np.uint8)
    (paths.raw_dir / "panthera_leo").mkdir(parents=True)
    cv2.imwrite(str(paths.raw_dir / "panthera_leo" / "10.jpg"), image)
    summary = crop_raw(paths, manifest, FakeDetector([((10, 10, 110, 80), 0.9),
                                                      ((150, 10, 190, 60), 0.8)]))
    assert summary.crops == 1
    assert len(list((paths.cropped_dir / "panthera_leo").glob("*.jpg"))) == 1


def test_crop_raw_fallback_is_marked(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    (paths.raw_dir / "panthera_leo").mkdir(parents=True)
    cv2.imwrite(str(paths.raw_dir / "panthera_leo" / "10.jpg"), np.zeros((80, 80, 3), np.uint8))
    summary = crop_raw(paths, manifest, FakeDetector([]), fallback=True)
    assert summary.fallbacks == 1
    assert list((paths.cropped_dir / "panthera_leo").glob("*__full.jpg"))


def test_build_dataset_skips_single_image_class(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    for folder, count in {"alpha": 5, "beta": 1, "gamma": 3}.items():
        d = paths.cropped_dir / folder
        d.mkdir(parents=True)
        for i in range(count):
            (d / f"{i}.jpg").write_bytes(b"x")
    summary = build_dataset(paths, manifest)
    assert summary.classes == 2
    assert "beta" in summary.skipped
    assert len(list((paths.train_dir / "alpha").glob("*.jpg"))) == 4
    assert len(list((paths.val_dir / "alpha").glob("*.jpg"))) == 1
    assert len(list((paths.train_dir / "gamma").glob("*.jpg"))) == 2


def test_build_dataset_is_deterministic(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    for i in range(10):
        d = paths.cropped_dir / "alpha"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{i}.jpg").write_bytes(b"x")
    manifest = Manifest.load(paths.manifest_path)
    first_summary = build_dataset(paths, manifest)
    first = sorted(p.name for p in (first_summary.root / "val" / "alpha").iterdir())
    second_summary = build_dataset(paths, manifest)
    second = sorted(p.name for p in (second_summary.root / "val" / "alpha").iterdir())
    assert first == second
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_crop_dataset.py -q`
Expected: import failure for `crop_raw` / `build_dataset`.

- [ ] **Step 3: Implement**

`crop_raw` walks `raw/<folder>/*`, reads BGR, filters detections below `min_confidence`, calls `select_primary`, writes a high-quality JPEG of the padded crop. Empty results copy the source as `<stem>__full.jpg` when `fallback`, otherwise count as empty. Update manifest species `cropped` counts and save at the end. `build_dataset` clears `dataset/train` and `dataset/val`, groups crops by folder, skips classes with fewer than 2, shuffles with `random.Random(f"{seed}:{folder}")`, copies `max(1, round(n * val_fraction))` to val (capped at `n-1`), writes `classes.txt`, records skipped classes and fallback count in the manifest, and returns the summary.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_crop_dataset.py -q`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add pipeline.py tests/test_crop_dataset.py
git commit -m "feat: padded primary cropping and deterministic class-safe split"
```

---

### Task 6: Training Wrapper

**Files:**
- Modify: `pipeline.py`
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: `Paths`, `Manifest`, `TaskContext`
- Produces: `TrainConfig(base_model="yolo11n-cls.pt", epochs=30, imgsz=224, batch=16, device="auto")`
- Produces: `TrainResult(run_dir, best, top1, top5, history, cancelled)`
- Produces: `next_run_dir(runs_root) -> Path`, `parse_results_csv(path) -> list[dict]`, `training_available() -> tuple[bool, str]`, `train_classifier(paths, manifest, config, ctx=None) -> TrainResult`
- Produces: events `ctx.emit("epoch", {"epoch": int, "top1": float, "top5": float, "loss": float})`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_training.py
from pathlib import Path
import pytest
import pipeline
from pipeline import (TrainConfig, TrainingUnavailable, next_run_dir,
                      parse_results_csv, train_classifier, training_available)
from project import Manifest, Paths, TaskContext


def test_next_run_dir_never_overwrites(tmp_path):
    (tmp_path / "run-01").mkdir()
    assert next_run_dir(tmp_path).name == "run-02"


def test_parse_results_csv_handles_spaces(tmp_path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text("epoch,metrics/accuracy_top1,metrics/accuracy_top5\n1, 0.50, 0.80\n2, 0.70, 0.90\n")
    rows = parse_results_csv(csv_path)
    assert rows[-1]["top1"] == 0.70
    assert rows[-1]["top5"] == 0.90


def test_training_available_reports_missing_extra(monkeypatch):
    monkeypatch.setattr(pipeline, "_can_import", lambda name: False)
    ok, hint = training_available()
    assert ok is False
    assert "requirements-train.txt" in hint


def test_train_classifier_writes_run_and_manifest(tmp_path, monkeypatch):
    paths = Paths(root=tmp_path).ensure()
    (paths.train_dir / "alpha").mkdir(parents=True)
    (paths.val_dir / "alpha").mkdir(parents=True)
    manifest = Manifest.load(paths.manifest_path)

    class FakeYOLO:
        def __init__(self, base):
            self.base = base

        def train(self, **kwargs):
            run = Path(kwargs["project"]) / kwargs["name"]
            (run / "weights").mkdir(parents=True)
            (run / "weights" / "best.pt").write_bytes(b"x")
            (run / "results.csv").write_text(
                "epoch,metrics/accuracy_top1,metrics/accuracy_top5\n1,0.5,0.8\n2,0.7,0.9\n")
            from types import SimpleNamespace
            for epoch in range(2):
                trainer = SimpleNamespace(epoch=epoch, epochs=2, save_dir=str(run),
                                          metrics={"metrics/accuracy_top1": 0.5 + epoch * 0.2})
                kwargs["callbacks"]["on_train_epoch_end"](trainer)

    monkeypatch.setattr(pipeline, "_yolo_class", lambda: FakeYOLO)
    result = train_classifier(paths, manifest, TrainConfig(epochs=2, device="cpu"))
    assert result.best and result.best.name == "best.pt"
    assert result.top1 == 0.7
    assert manifest.get("training")["best"].endswith("best.pt")


def test_cancelled_training_returns_partial_result(tmp_path, monkeypatch):
    paths = Paths(root=tmp_path).ensure()
    (paths.train_dir / "alpha").mkdir(parents=True)
    (paths.val_dir / "alpha").mkdir(parents=True)
    manifest = Manifest.load(paths.manifest_path)
    state = {"n": 0}

    class FakeYOLO:
        def __init__(self, base): pass

        def train(self, **kwargs):
            from types import SimpleNamespace
            run = Path(kwargs["project"]) / kwargs["name"]
            run.mkdir(parents=True)
            for epoch in range(3):
                trainer = SimpleNamespace(epoch=epoch, epochs=3, save_dir=str(run), metrics={})
                kwargs["callbacks"]["on_train_epoch_end"](trainer)

    ctx = TaskContext(cancelled=lambda: True)
    monkeypatch.setattr(pipeline, "_yolo_class", lambda: FakeYOLO)
    result = train_classifier(paths, manifest, TrainConfig(epochs=3), ctx=ctx)
    assert result.cancelled is True
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_training.py -q`
Expected: import failure for training symbols.

- [ ] **Step 3: Implement**

`_yolo_class()` imports `ultralytics.YOLO` and raises `TrainingUnavailable("Install requirements-train.txt to train a model.")` if missing. `train_classifier` refuses when `paths.train_dir` has no class folders, builds callbacks that parse `trainer.metrics`, append history, emit progress and events, and raise `TrainingCancelled` when `ctx.cancelled()` is true. Catch that exception, still parse any `results.csv`, register `weights/best.pt` only if it exists, update the manifest with model/run/top1/cancelled, and return. Use `exist_ok=False` so a run is never overwritten.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_training.py -q`
Expected: 5 passed, ultralytics never imported.

- [ ] **Step 5: Commit**

```bash
git add pipeline.py tests/test_training.py
git commit -m "feat: cancellable YOLO11 classification training wrapper"
```

---

### Task 7: Inference Engine and ROI

**Files:**
- Create: `inference.py`
- Test: `tests/test_inference.py`

**Interfaces:**
- Produces: `Prediction(label, confidence)`, `DetectionResult(box_norm, roi, status, predictions)`
- Produces: `MediaResult(source, detections, primary, annotated, status="ok", message="")`
- Produces: `point_in_polygon(point, polygon) -> bool`, `roi_contains(polygon, center_norm) -> bool`, `normalize_box(box, width, height) -> tuple`
- Produces: `SpeciesClassifier(model_path)` with `.labels` and `.predict(image_bgr, top_k=3)`
- Produces: `InferenceEngine(classifier, detector=None, roi=None, top_k=3)` with `analyze_image`, `analyze_folder(folder, output_dir, ctx, recursive=False)`, `analyze_video(path, output_dir, frame_stride=15, ctx=None)`
- Produces: `write_results_csv(results, path)`, `iter_new_images(folder, seen, settle_seconds=2.0)`, `WatchLedger(path)` with `.seen()`, `.mark(path)`
- Produces: `build_engine(model_path, roi=None, detector_kind="auto", top_k=3)`
- Produces: `InferenceUnavailable`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_inference.py
import csv
import cv2
import numpy as np
import pytest
import inference
from inference import (InferenceEngine, InferenceUnavailable, MediaResult, Prediction,
                       SpeciesClassifier, WatchLedger, iter_new_images, point_in_polygon,
                       write_results_csv)
from detector import Detection

POLY = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]


def test_roi_is_winding_independent_and_includes_boundary():
    assert point_in_polygon((0.5, 0.5), POLY)
    assert point_in_polygon((0.5, 0.5), list(reversed(POLY)))
    assert not point_in_polygon((0.95, 0.5), POLY)
    assert point_in_polygon((0.1, 0.5), POLY)


class FakeDetector:
    name = "fake"

    def detect(self, image):
        return [Detection((10, 10, 80, 80), 0.9), Detection((150, 10, 190, 50), 0.8)]


class FakeClassifier:
    labels = ["panthera_leo"]

    def predict(self, image, top_k=3):
        return [Prediction("panthera_leo", 0.92)]


def test_analyze_image_filters_roi_and_writes_rows(tmp_path):
    image_path = tmp_path / "frame.jpg"
    cv2.imwrite(str(image_path), np.zeros((100, 200, 3), np.uint8))
    out = tmp_path / "out"
    engine = InferenceEngine(FakeClassifier(), FakeDetector(), roi=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)])
    result = engine.analyze_image(image_path, out)
    assert len(result.detections) == 2
    assert [d.status for d in result.detections] == ["ok", "outside_roi"]
    assert result.primary.label == "panthera_leo"
    assert result.annotated and (out / "frame_annotated.jpg").exists()
    csv_path = out / "results.csv"
    write_results_csv([result], csv_path)
    rows = list(csv.DictReader(csv_path.open()))
    assert len(rows) == 2
    assert rows[1]["status"] == "outside_roi"
    assert rows[0]["label"] == "panthera_leo"


def test_folder_and_video_paths(tmp_path):
    src = tmp_path / "frames"
    src.mkdir()
    for i in range(2):
        cv2.imwrite(str(src / f"{i}.jpg"), np.zeros((80, 120, 3), np.uint8))
    out = tmp_path / "out"
    engine = InferenceEngine(FakeClassifier(), FakeDetector())
    results = engine.analyze_folder(src, out)
    assert len(results) == 2
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (120, 80))
    for _ in range(6):
        writer.write(np.zeros((80, 120, 3), np.uint8))
    writer.release()
    results = engine.analyze_video(video, out, frame_stride=3)
    assert len(results) == 2
    assert (out / "clip_annotated.avi").exists()


def test_watch_ledger_and_settle(tmp_path):
    folder = tmp_path / "watch"
    folder.mkdir()
    old = folder / "old.jpg"
    old.write_bytes(b"x")
    import os, time
    os.utime(old, (time.time() - 10, time.time() - 10))
    assert [p.name for p in iter_new_images(folder, set())] == ["old.jpg"]
    ledger = WatchLedger(tmp_path / "state.json")
    ledger.mark(old)
    assert "old.jpg" in WatchLedger(tmp_path / "state.json").seen()


def test_missing_ultralytics_is_readable(monkeypatch, tmp_path):
    monkeypatch.setattr(inference, "_yolo_class", lambda: (_ for _ in ()).throw(
        InferenceUnavailable("Install requirements-train.txt to run inference.")))
    with pytest.raises(InferenceUnavailable):
        SpeciesClassifier(tmp_path / "best.pt")
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_inference.py -q`
Expected: import failure for `inference`.

- [ ] **Step 3: Implement**

Ray-cast with boundary inclusion; normalise boxes by frame size. The engine detects (or uses the full frame), maps centres into the ROI, skips classification for outside detections, classifies in-ROI crops, picks the highest-confidence in-ROI prediction as `primary`, and annotates with the ROI outline, boxes and labels. CSV is one row per detection with `source, detection_index, roi, label, confidence, status`. Video samples every `frame_stride` frames, writes an annotated video at source FPS with the sampled result repeated across the stride, and writes `results.csv` in the output folder. `WatchLedger` stores a JSON set of names; `iter_new_images` skips seen names and files modified in the last 2 s.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_inference.py -q`
Expected: 5 passed, no ultralytics import.

- [ ] **Step 5: Commit**

```bash
git add inference.py tests/test_inference.py
git commit -m "feat: ROI-aware inference for images, folders and video"
```

---

### Task 8: Glass Theme and Chrome Widgets

**Files:**
- Create: `ui/__init__.py`, `ui/theme.py`, `ui/widgets.py`, `DESIGN.md`, `assets/fonts/OFL.txt`
- Modify: `conftest.py` (add session-scoped `qapp` fixture)
- Test: `tests/test_ui_theme.py`

**Interfaces:**
- Produces: `PALETTE`, `RADIUS`, `load_fonts() -> str`, `apply_theme(app)`, `shadow(widget, blur=40, y=12, alpha=90)`
- Produces: `Backdrop`, `GlassCard`, `StepRail(steps)` with `stepSelected(int)`, `set_current(int)`, `set_status(int, str)`, `.stats` (three `StatTile`s exposed as `.value_labels`), buttons expose `.is_active`; `StatusPill`, `StatTile`, `LogConsole`, `Banner`, `EmptyState`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_ui_theme.py
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QApplication
from ui.theme import apply_theme, load_fonts
from ui.widgets import Backdrop, GlassCard, LogConsole, StatTile, StepRail


def test_font_and_stylesheet_apply(qapp):
    assert load_fonts() == "Inter"
    apply_theme(qapp)
    assert "46E3A0" in qapp.styleSheet()


def test_backdrop_renders_at_size(qapp):
    w = Backdrop()
    w.resize(400, 300)
    assert w.grab().size() == QSize(400, 300)


def test_step_rail_emits_and_tracks_state(qapp):
    rail = StepRail([("Fetch", "Build the record"), ("Crop", "Isolate subjects")])
    seen = []
    rail.stepSelected.connect(seen.append)
    rail._buttons[1].click()
    assert seen == [1]
    rail.set_current(1)
    assert rail.current == 1


def test_log_console_and_stat_tile(qapp):
    log = LogConsole()
    log.append("ERROR", "network failed")
    assert "network failed" in log.toPlainText()
    tile = StatTile("SPECIES", "0")
    tile.set_value("12")
    assert tile.value_label.text() == "12"
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_ui_theme.py -q`
Expected: import failure for `ui`.

- [ ] **Step 3: Implement theme and chrome**

`theme.py` loads `assets/fonts/Inter-Variable.ttf` with `QFontDatabase`, sets the app font to Inter, applies a full QSS (inputs inset darker, focus ring `rgba(70,227,160,0.55)`, scrollbars 8 px, tooltips, table headers, combo popups) and stores tokens in `PALETTE`. `Backdrop.paintEvent` draws the three-stop vertical gradient, three soft radial orbs, a 24 px grid at 3% alpha, and cached noise; rebuild the cache on resize. `GlassCard` paints its own rounded translucent fill with a top-edge highlight and 1 px border. `StepRail` is 264 px wide with numbered 32 px markers, title, subtitle, and pending/active/done states. `LogConsole` uses `QPlainTextEdit` with level colours and auto-scroll only at the bottom. `Banner` tones: info/warning/danger.

`DESIGN.md` records the palette, type scale, spacing, radii, depth strategy and motion rules from the spec.

- [ ] **Step 4: Run tests + visual harness**

Run: `.venv/bin/pytest tests/test_ui_theme.py -q`
Expected: 4 passed.
Render a 900×600 widget board to `docs/screenshots/widgets.png` with a small script and inspect it for clipped text, weak contrast and glass banding.

- [ ] **Step 5: Commit**

```bash
git add ui/__init__.py ui/theme.py ui/widgets.py DESIGN.md assets/fonts tests/test_ui_theme.py docs/screenshots/widgets.png
git commit -m "feat: glass theme system and chrome widgets"
```

---

### Task 9: Task Manager and Form Controls

**Files:**
- Create: `ui/workers.py`, `ui/controls.py`
- Test: `tests/test_workers.py`, `tests/test_controls.py`

**Interfaces:**
- Produces: `TaskManager` with signals `busyChanged(bool)`, `progress(str,int,str)`, `log(str,str)`, `event(str,str,object)`, `finished(str,object)`, `failed(str,str,str)`; methods `start(key, fn) -> bool`, `cancel()`, property `busy`
- Produces: `ToggleSwitch`, `SegmentedControl(options)` with `changed(int)`, `DropZone` with `fileDropped(str)`, `Sparkline` with `set_series(list[float])`, `RoiEditor` with `roiChanged(list)`, `set_image(path)`, `set_roi(points)`, `roi()`, `clear()`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_workers.py
from PySide6.QtCore import QEventLoop, QTimer
from ui.workers import TaskManager


def wait_until(predicate, timeout=3000):
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: loop.quit() if predicate() else None)
    timer.start(10)
    QTimer.singleShot(timeout, loop.quit)
    loop.exec()
    timer.stop()


def test_task_manager_runs_and_reports(qapp):
    manager = TaskManager()
    done, logs = [], []
    manager.finished.connect(lambda key, value: done.append((key, value)))
    manager.progress.connect(lambda key, pct, msg: logs.append(pct))
    assert manager.start("t", lambda ctx: 7) is True
    wait_until(lambda: done)
    assert done == [("t", 7)]
    assert manager.busy is False


def test_task_manager_rejects_second_task_and_cancels(qapp):
    manager = TaskManager()
    state = {"stop": False}

    def job(ctx):
        while not ctx.cancelled():
            pass
        return "stopped"

    assert manager.start("a", job)
    assert manager.start("b", lambda ctx: 1) is False
    done = []
    manager.finished.connect(lambda key, value: done.append(value))
    manager.cancel()
    wait_until(lambda: done)
    assert done == ["stopped"]
```

```python
# tests/test_controls.py
from ui.controls import RoiEditor, SegmentedControl, Sparkline, ToggleSwitch


def test_toggle_and_segmented(qapp):
    toggle = ToggleSwitch()
    toggle.click()
    assert toggle.isChecked() is True
    seg = SegmentedControl(["Auto", "YOLO", "Full frame"])
    seen = []
    seg.changed.connect(seen.append)
    seg.set_current(2)
    assert seg.current() == 2 and seen == [2]


def test_sparkline_and_roi_editor(qapp):
    spark = Sparkline()
    spark.set_series([0.1, 0.4, 0.8])
    assert spark.values == [0.1, 0.4, 0.8]
    editor = RoiEditor()
    editor.set_roi([(0.1, 0.1), (0.8, 0.1), (0.8, 0.8)])
    assert editor.roi() == [(0.1, 0.1), (0.8, 0.1), (0.8, 0.8)]
    editor.clear()
    assert editor.roi() == []
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_workers.py tests/test_controls.py -q`
Expected: import failure.

- [ ] **Step 3: Implement**

`TaskManager` creates a fresh `QThread` per task with a `TaskContext` wired to its signals and a `threading.Event`. It refuses `start` while busy, emits `busyChanged`, keeps the worker referenced until `finished`, and re-raises nothing into the UI thread. `RoiEditor` scales the image into the widget with letterboxing, stores normalised points, adds a point on left click when editable, closes on double-click, draws a translucent accent fill and numbered vertices, and emits the list. `Sparkline` paints a smooth accent line with a soft gradient fill; empty series draws a flat baseline.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_workers.py tests/test_controls.py -q`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add ui/workers.py ui/controls.py conftest.py tests/test_workers.py tests/test_controls.py
git commit -m "feat: single-task worker manager and glass form controls"
```

---

### Task 10: Window Shell and App Entry

**Files:**
- Create: `ui/main_window.py`, `app.py`, `run.sh`
- Test: `tests/test_shell.py`

**Interfaces:**
- Consumes: `Backdrop`, `GlassCard`, `StepRail`, `StatusPill`, `LogConsole`, `TaskManager`
- Produces: `MainWindow(pages, steps, paths, manifest, runner)` with `show_page(int)`, `append_log(level, message)`, `set_stats(species, images, crops)`, signal `workspaceReset`; exposes `.pages`, `.rail`, `.stack`, `.log_console`
- Produces: `app.WORKSPACE_DIR` (alias for `project.WORKSPACE_DIR`), `app.main() -> int`
- `run.sh` sets `LD_LIBRARY_PATH="$PWD/vendor/lib"` then runs `.venv/bin/python app.py "$@"`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_shell.py
from PySide6.QtWidgets import QWidget
from ui.main_window import MainWindow
from ui.workers import TaskManager
from project import Manifest, Paths


def make_window(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    pages = [QWidget() for _ in range(4)]
    return MainWindow(pages, [("Fetch", "Build the record"), ("Crop", "Isolate subjects"),
                              ("Train", "Fit the classifier"), ("Infer", "Run the model")],
                      paths, Manifest.load(paths.manifest_path), TaskManager())


def test_window_has_four_steps_and_navigates(qapp, tmp_path):
    window = make_window(tmp_path)
    assert len(window.rail._buttons) == 4
    window.show_page(2)
    assert window.stack.currentIndex() == 2
    assert window.rail.current == 2


def test_log_drawer_and_stats(qapp, tmp_path):
    window = make_window(tmp_path)
    window.append_log("INFO", "hello")
    assert "hello" in window.log_console.toPlainText()
    window.set_stats(12, 240, 210)
    assert window.rail.stats.value_labels == ["12", "240", "210"]
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_shell.py -q`
Expected: import failure for `ui.main_window`.

- [ ] **Step 3: Implement the shell**

Frameless rounded window with `Backdrop`; custom 44 px title bar (drag, double-click maximise, min/max/close), 264 px rail, 72 px header with step title/subtitle and status pill, stacked pages, collapsible 180 px log drawer (animated `maximumHeight`, respects reduce-motion), and 6 px edge resize zones. `Ctrl+1…4` switches pages; `Ctrl+L` toggles the log. Page transitions fade opacity and rise 8 px over 180 ms. Closing while busy asks for confirmation, cancels, and waits up to 3 s. Geometry, last page and reduce-motion persist through `QSettings`. `app.py` currently builds four placeholder pages so the shell runs end to end.

`vendor/lib/libxcb-cursor.so.0` is already present; `run.sh` is executable and is the documented launch path on this X11 machine.

- [ ] **Step 4: Run tests + screenshot**

Run: `.venv/bin/pytest tests/test_shell.py -q`
Expected: 2 passed.
Run `QT_QPA_PLATFORM=offscreen .venv/bin/python -c "...MainWindow...grab().save('docs/screenshots/shell.png')"` and inspect the image; fix any clipped header, rail or log text.

- [ ] **Step 5: Commit**

```bash
git add ui/main_window.py app.py run.sh vendor/lib tests/test_shell.py docs/screenshots/shell.png
git commit -m "feat: frameless glass window shell with step navigation and log drawer"
```

---

### Task 11: Fetch Page

**Files:**
- Create: `ui/pages/__init__.py`, `ui/pages/fetch.py`
- Test: `tests/test_fetch_page.py`

**Interfaces:**
- Consumes: `Paths`, `Manifest`, `INatClient`, `TaskManager`, `RegionSpec`, controls
- Produces: `FetchPage(paths, manifest, client, runner)` with `refresh()`, `selected_region() -> RegionSpec | None`, signal `resetRequested`; exposes `place_input`, `search_button`, `place_list`, `manual_toggle`, `sw_lat`, `sw_lng`, `ne_lat`, `ne_lng`, `preview_button`, `species_table`, `selection_label`, `error_banner`, `download_button`, `progress`, `cancel_button`
- Task keys: `fetch:places`, `fetch:taxa`, `fetch:preview`, `fetch:download`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_fetch_page.py
import pytest
from PySide6.QtCore import QObject, Signal
from ui.pages.fetch import FetchPage
from project import Manifest, Paths
from pipeline import Place, SpeciesPreview


class FakeRunner(QObject):
    busyChanged = Signal(bool)
    progress = Signal(str, int, str)
    log = Signal(str, str)
    event = Signal(str, str, object)
    finished = Signal(str, object)
    failed = Signal(str, str, str)

    def __init__(self):
        super().__init__()
        self.busy = False
        self.calls = []

    def start(self, key, fn):
        self.calls.append(key)
        from project import TaskContext
        result = fn(TaskContext())
        self.finished.emit(key, result)
        return True

    def cancel(self):
        pass


class FakeClient:
    def search_places(self, query, limit=8):
        return [Place(46551, "Serengeti", "Serengeti, TZ, MA", (-2.5, 34.2, -1.4, 35.3))]

    def search_taxa(self, query, limit=8):
        return []

    def preview_species(self, region, min_observations=8, max_species=40):
        return [SpeciesPreview(41964, "Panthera leo", "Lion", 1384, None)]


def test_search_and_preview_populate_the_page(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    page = FetchPage(paths, Manifest.load(paths.manifest_path), FakeClient(), FakeRunner())
    page.place_input.setText("Serengeti")
    page.search_button.click()
    assert page.place_list.count() == 1
    page.place_list.setCurrentRow(0)
    assert page.selected_region().place_id == 46551
    page.preview_button.click()
    assert page.species_table.rowCount() == 1
    assert "1 species" in page.selection_label.text()


def test_manual_bbox_validation_shows_inline_error(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    page = FetchPage(paths, Manifest.load(paths.manifest_path), FakeClient(), FakeRunner())
    page.manual_toggle.setChecked(True)
    page.sw_lat.setText("10")
    page.sw_lng.setText("10")
    page.ne_lat.setText("5")
    page.ne_lng.setText("12")
    page.preview_button.click()
    assert "south" in page.error_banner.text().lower()
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_fetch_page.py -q`
Expected: import failure for `ui.pages.fetch`.

- [ ] **Step 3: Implement the page**

Two-column layout inside a transparent `QScrollArea`: left 380 px form, right flexible preview. Left: Region card (search field + Search button + result list; manual toggle revealing four bbox fields; taxon search + removable chip) and Sample card (three sliders with value chips, licence toggle). Right: preview card with checkable species table (`Species`, `Common name`, `Obs.`), empty state ("Search a place to see its species"), selection summary, primary Download button, progress bar and cancel. Place selection fills bbox fields. Preview key uses the current region and filters. Download sends only checked species and shows "Downloading 3 of 60". Region controls disable when `manifest.get("downloads")` is non-empty and a warning banner offers "Reset workspace" (emits `resetRequested`). All copy is sentence case and specific.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_fetch_page.py -q`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add ui/pages/__init__.py ui/pages/fetch.py tests/test_fetch_page.py
git commit -m "feat: region and species fetch page"
```

---

### Task 12: Crop Page

**Files:**
- Create: `ui/pages/crop.py`
- Test: `tests/test_crop_page.py`

**Interfaces:**
- Consumes: `TaskManager`, `Paths`, `Manifest`, `detector_status`, `create_detector`, `crop_raw`
- Produces: `CropPage(paths, manifest, runner, detector_factory=create_detector)` with `refresh()`; exposes `detector_segment`, `run_button`, `banner`, `summary`, `tiles` (dict of `StatTile`)
- Task key: `crop:run`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_crop_page.py
import numpy as np, cv2
from ui.pages.crop import CropPage
from project import Manifest, Paths
import ui.pages.crop as crop_page
from tests.test_fetch_page import FakeRunner


def test_crop_page_reports_missing_detector(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(crop_page, "detector_status", lambda kind: (False, "Install requirements-train.txt for animal detection."))
    paths = Paths(root=tmp_path).ensure()
    page = CropPage(paths, Manifest.load(paths.manifest_path), FakeRunner())
    page.refresh()
    assert "full frames" in page.run_button.text().lower()
    assert page.banner.isVisible() or "requirements-train" in page.banner.text()


def test_crop_page_updates_summary(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    for i in range(3):
        d = paths.raw_dir / "alpha"
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{i}.jpg"), np.zeros((60, 60, 3), np.uint8))
    page = CropPage(paths, manifest, FakeRunner())
    page.detector_segment.set_current(3)  # full frame
    page.run_button.click()
    assert page.summary.crops == 3
    assert "3" in page.tiles["crops"].value_label.text()
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_crop_page.py -q`
Expected: import failure.

- [ ] **Step 3: Implement the page**

Header line "Separate the animal from the scene" with subtitle. Left config card: detector segmented control (Auto / MegaDetector / YOLO11 / Full frame), padding slider 0–40%, confidence slider 10–90%, fallback toggle, primary "Crop images" button, progress + cancel. Right: four stat tiles (Images / Crops / Full frames / Empty), thumbnail strip of up to 12 recent crops (72 px rounded), and an empty state. `refresh()` reads raw/cropped counts, calls `detector_status("auto")`, and changes the banner and button label when ML is absent. The worker lambda creates the detector *inside* the task, then calls `crop_raw`; never import ultralytics on the UI thread.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_crop_page.py -q`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add ui/pages/crop.py tests/test_crop_page.py
git commit -m "feat: crop page with detector choice and crop previews"
```

---

### Task 13: Train Page

**Files:**
- Create: `ui/pages/train.py`
- Test: `tests/test_train_page.py`

**Interfaces:**
- Consumes: `TaskManager`, `build_dataset`, `train_classifier`, `training_available`, `TrainConfig`, `Sparkline`
- Produces: `TrainPage(paths, manifest, runner, train_fn=train_classifier)` with `refresh()`, signal `modelReady(str)`; exposes `build_button`, `start_button`, `dataset_hint`, `class_table`, `banner`
- Task keys: `train:dataset`, `train:run`
- Event: `epoch` payload `{"epoch": int, "top1": float, "top5": float, "loss": float}`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_train_page.py
from ui.pages.train import TrainPage
from project import Manifest, Paths
import ui.pages.train as train_page
from tests.test_fetch_page import FakeRunner


def test_train_page_blocks_without_dataset(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    page = TrainPage(paths, Manifest.load(paths.manifest_path), FakeRunner())
    page.refresh()
    assert page.start_button.isEnabled() is False
    assert "Build the dataset" in page.dataset_hint.text()


def test_train_page_builds_and_reports_missing_training_extra(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(train_page, "training_available", lambda: (False, "Install requirements-train.txt."))
    paths = Paths(root=tmp_path).ensure()
    (paths.cropped_dir / "alpha").mkdir(parents=True)
    for i in range(4):
        (paths.cropped_dir / "alpha" / f"{i}.jpg").write_bytes(b"x")
    page = TrainPage(paths, Manifest.load(paths.manifest_path), FakeRunner())
    page.build_button.click()
    assert page.class_table.rowCount() == 1
    assert page.start_button.isEnabled() is False
    assert "requirements-train" in page.banner.text()
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_train_page.py -q`
Expected: import failure.

- [ ] **Step 3: Implement the page**

Two columns: a dataset card (class table `Class / Train / Val`, Build dataset, skipped classes and fallback warning) and a training card (base model combo, epochs slider, imgsz combo, batch spin, device combo, Start/Cancel, progress). Below, a metrics card with Top-1, Top-5, epochs-done tiles, a Sparkline of top-1 per epoch, current epoch line, best-model path and "Use in inference". `refresh()` reads the dataset and manifest, enables Start only when train/ and val/ exist and training is available. The worker emits `epoch` events; the page updates the sparkline and tiles without blocking. A missing training extra shows an amber banner with the exact pip command and keeps Start disabled.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_train_page.py -q`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add ui/pages/train.py tests/test_train_page.py
git commit -m "feat: dataset and training page with live metrics"
```

---

### Task 14: Inference Page

**Files:**
- Create: `ui/pages/infer.py`
- Test: `tests/test_infer_page.py`

**Interfaces:**
- Consumes: `TaskManager`, `build_engine`, `MediaResult`, `RoiEditor`, `WatchLedger`, `iter_new_images`
- Produces: `InferPage(paths, manifest, runner, engine_factory=build_engine)` with `set_model(path)`, `refresh()`, `set_source(path)`, `show_results(list)`; exposes `model_edit`, `roi_editor`, `results_table`, `source_path`; signal `resultsChanged(list)`
- Task keys: `infer:run`, `infer:watch`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_infer_page.py
from pathlib import Path
import numpy as np, cv2
from ui.pages.infer import InferPage
from project import Manifest, Paths
from tests.test_fetch_page import FakeRunner


def test_set_model_and_source(qapp, tmp_path):
    paths = Paths(root=tmp_path).ensure()
    page = InferPage(paths, Manifest.load(paths.manifest_path), FakeRunner())
    page.set_model(tmp_path / "best.pt")
    assert page.model_edit.text().endswith("best.pt")
    img = tmp_path / "a.jpg"
    cv2.imwrite(str(img), np.zeros((80, 120, 3), np.uint8))
    page.set_source(img)
    assert page.source_path == img
    assert page.roi_editor.image_path == img


def test_results_table_updates(qapp, tmp_path):
    from inference import MediaResult, DetectionResult, Prediction
    paths = Paths(root=tmp_path).ensure()
    page = InferPage(paths, Manifest.load(paths.manifest_path), FakeRunner())
    page.show_results([MediaResult("a.jpg", [DetectionResult((0.1, 0.1, 0.5, 0.5), True, "ok",
                                                           [Prediction("panthera_leo", 0.91)])],
                                   Prediction("panthera_leo", 0.91), None)])
    assert page.results_table.rowCount() == 1
    assert "panthera_leo" in page.results_table.item(0, 1).text()
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_infer_page.py -q`
Expected: import failure.

- [ ] **Step 3: Implement the page**

Model row (path field, Browse, "Use latest run"). Media segmented control (Image / Folder / Video / Watch), drop zone, source path. Left card: preview with `RoiEditor` and controls "Draw ROI" toggle, Clear, "Evaluate full frame". Right: results table (`Source`, `Species`, `Confidence`, `ROI`) + confidence bars, annotated preview, export/open-folder buttons. Run/Cancel with progress. Watch mode: folder picker, start/stop, a 2 s `QTimer` that only enqueues when the runner is idle, ledger persisted at `exports/.watch_state.json`, and a processed counter. Errors appear in an inline banner; recoverable failures keep previous results. ROI is saved into the manifest whenever it changes. `refresh()` loads the manifest's best model and ROI.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_infer_page.py -q`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add ui/pages/infer.py tests/test_infer_page.py
git commit -m "feat: inference page with ROI editor and watch mode"
```

---

### Task 15: Integration, Docs and Visual Verification

**Files:**
- Modify: `app.py`, `README.md`, `requirements*.txt`, `.gitignore`
- Create: `scripts/preview_ui.py`, `scripts/live_smoke.py`, `docs/screenshots/*.png`
- Test: `tests/test_app_integration.py`

**Interfaces:**
- Consumes: all four pages, `MainWindow`, `INatClient`, `Paths`, `Manifest`
- Produces: `app.build_pages(paths, manifest, client, runner) -> list[QWidget]`, `app.create_window() -> MainWindow`, `app.main()`

- [ ] **Step 1: Write the failing integration tests**

```python
# tests/test_app_integration.py
import app
from ui.pages.fetch import FetchPage
from ui.pages.crop import CropPage
from ui.pages.train import TrainPage
from ui.pages.infer import InferPage


def test_build_pages_returns_the_four_steps(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "WORKSPACE_DIR", tmp_path / "wildlife_project")
    window = app.create_window()
    assert [type(p) for p in window.pages] == [FetchPage, CropPage, TrainPage, InferPage]
    assert window.windowTitle().startswith("MANASAIDEV")
    assert window.rail._buttons[0].is_active
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_app_integration.py -q`
Expected: fails because `app` still uses placeholders.

- [ ] **Step 3: Wire the real application**

`app.build_pages` constructs each page with the shared paths/manifest/client/runner; `create_window` wires `FetchPage.resetRequested` to a confirm-and-reset flow, `TrainPage.modelReady` to `InferPage.set_model` + switch to step 4, `TaskManager` logs to the drawer and status pill, and updates rail stats from the manifest. `main()` applies the theme, restores geometry, and launches.

Add `README.md`: what it does, install (two tiers), launch with `./run.sh`, workflow, licence/attribution notes, detector fallback explanation, hardware notes, troubleshooting (missing libxcb-cursor, CUDA, iNat rate limits), and the xcb vendor note. Add `scripts/live_smoke.py` (place search → preview → optional 3-photo download → full-frame crop → dataset build) and `scripts/preview_ui.py` (demo workspace with synthetic crops; screenshots every page at 1360×860 and 1120×720).

- [ ] **Step 4: Run the complete verification**

```bash
.venv/bin/pytest -q
QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/live_smoke.py --place "Serengeti" --download 3
.venv/bin/python scripts/preview_ui.py --out docs/screenshots
```

Expected: all tests pass; live smoke prints species count and downloads 3 real photos into `/tmp`, then crops and splits without error; screenshots exist. Inspect every screenshot; fix clipping, unreadable text, broken glass layering, and misaligned controls. Confirm body text contrast ≥ 4.5:1 on its actual background.

- [ ] **Step 5: Commit**

```bash
git add app.py README.md requirements*.txt .gitignore scripts docs/screenshots tests/test_app_integration.py
git commit -m "feat: wire the four-step studio, docs and verification assets"
```

---

## Self-Review

- **Spec coverage:** region/taxon selection (Tasks 3, 11), download + attribution (4), detector/crop + fallback (2, 5, 12), balancing/split (5, 13), training + live metrics (6, 13), inference + ROI + video/watch (7, 14), glass UI + accessibility/reduced motion (8–10), resumable manifest (1), graceful missing ML deps (2, 6, 12, 13), reset flow (1, 10, 15). No spec section lacks a task.
- **Type consistency:** `bbox` is `(sw_lat, sw_lng, ne_lat, ne_lng)` throughout; `Detection.box` is pixel `(x1,y1,x2,y2)`; `DetectionResult.box_norm` is normalised; task keys are prefixed by page; TaskContext signatures match worker and pipeline.
- **Review focus:** the five risk tests live in Tasks 1, 2, 5, 4 and 7 respectively.
