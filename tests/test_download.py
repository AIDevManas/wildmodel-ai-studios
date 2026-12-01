import io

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
    return PhotoRecord(
        photo_id,
        obs,
        f"https://x/photos/{photo_id}/square.jpg",
        "cc-by",
        "(c) A",
        "2020-01-02",
        f"https://x/observations/{obs}",
    )


def test_download_writes_file_credit_and_manifest(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    summary = download_photos(
        paths,
        manifest,
        FakeClient([record()]),
        REGION,
        SPECIES,
        fetch=lambda url: jpeg_bytes(),
    )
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
    summary = download_photos(
        paths,
        manifest,
        FakeClient([record()]),
        REGION,
        SPECIES,
        fetch=lambda url: pytest.fail("must not refetch"),
    )
    assert summary.skipped == 1
    assert summary.downloaded == 0


def test_bad_image_is_a_failed_download_not_a_crash(tmp_path):
    paths = Paths(root=tmp_path).ensure()
    manifest = Manifest.load(paths.manifest_path)
    summary = download_photos(
        paths,
        manifest,
        FakeClient([record()]),
        REGION,
        SPECIES,
        fetch=lambda url: b"not an image",
    )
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
    summary = download_photos(
        paths,
        manifest,
        FakeClient([record(10), record(11)]),
        REGION,
        SPECIES,
        fetch=fetch,
        ctx=ctx,
    )
    assert calls["n"] == 1
    assert summary.downloaded == 1
