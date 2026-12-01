import json

import pytest

from project import (
    Manifest,
    Paths,
    RegionSpec,
    reset_workspace,
    sanitize_species_name,
    unique_species_folder,
    validate_bbox,
)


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
