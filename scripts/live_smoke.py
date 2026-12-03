"""End-to-end smoke test against the live iNaturalist API.

Searches a place, previews its research-grade species, optionally downloads a
handful of licensed photos, crops them with the full-frame fallback, and builds
a deterministic train/val split. Everything lands in a throwaway workspace.

Examples:
    .venv/bin/python scripts/live_smoke.py --place "Serengeti"
    .venv/bin/python scripts/live_smoke.py --place "Serengeti" --download 3
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detector import create_detector  # noqa: E402
from pipeline import (  # noqa: E402
    INatClient,
    RegionSpec,
    build_dataset,
    crop_raw,
    download_photos,
)
from project import Manifest, Paths, TaskContext  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--place",
        default="Serengeti",
        help="Place name to search on iNaturalist (default: Serengeti)",
    )
    parser.add_argument(
        "--download",
        type=int,
        default=0,
        metavar="N",
        help="Download N licensed photos from the first previewed species",
    )
    parser.add_argument(
        "--min-observations",
        type=int,
        default=8,
        help="Minimum research-grade observations per species (default: 8)",
    )
    parser.add_argument(
        "--max-species",
        type=int,
        default=8,
        help="Maximum previewed species (default: 8)",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Workspace directory (default: a fresh folder under the system temp dir)",
    )
    return parser.parse_args(argv)


def _context() -> TaskContext:
    def progress(percent: int, message: str) -> None:
        if message:
            print(f"  [{percent:3d}%] {message}")

    def log(level: str, message: str) -> None:
        print(f"  {level:<5} {message}")

    return TaskContext(progress=progress, log=log)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.download < 0:
        raise SystemExit("--download must be zero or greater.")

    if args.workspace is None:
        workspace = Path(tempfile.mkdtemp(prefix="wildlife-smoke-"))
        temporary = True
    else:
        workspace = args.workspace.expanduser().resolve()
        temporary = False
        if workspace.exists():
            shutil.rmtree(workspace)
        workspace.mkdir(parents=True)

    paths = Paths(root=workspace).ensure()
    manifest = Manifest.load(paths.manifest_path)
    client = INatClient()
    context = _context()

    print(f"Workspace: {paths.root}")
    print(f"Searching place: {args.place!r}")
    try:
        places = client.search_places(args.place, limit=8)
    except Exception as exc:
        print(f"Place search failed: {exc}", file=sys.stderr)
        print("Check the network connection and iNaturalist availability.", file=sys.stderr)
        return 1
    if not places:
        print("No places matched that search.", file=sys.stderr)
        return 1

    place = places[0]
    print(f"Chosen place: {place.display_name or place.name} (id {place.id})")
    region = RegionSpec(name=place.name, place_id=place.id, bbox=place.bbox)

    print(
        f"Previewing species with at least {args.min_observations} observations…"
    )
    try:
        species = client.preview_species(
            region,
            min_observations=args.min_observations,
            max_species=args.max_species,
        )
    except Exception as exc:
        print(f"Species preview failed: {exc}", file=sys.stderr)
        return 1
    manifest.set("region", region.to_dict())
    manifest.save()

    print(f"Species found: {len(species)}")
    for item in species:
        print(f"  {item.scientific_name:<32} {item.common_name:<28} {item.observed:>6} obs")
    if not species:
        print("No species met the threshold; widen the region or lower the minimum.")
        return 1

    if args.download == 0:
        print("Preview only. Pass --download N to fetch photos and build a split.")
        return 0

    chosen = [species[0]]
    cap = max(1, args.download)
    print(f"Downloading up to {cap} photo(s) for {chosen[0].scientific_name}…")
    try:
        summary = download_photos(
            paths,
            manifest,
            client,
            region,
            chosen,
            cap=cap,
            licensed_only=True,
            ctx=context,
        )
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    print(f"Downloaded {summary.downloaded}; skipped {summary.skipped}; failed {summary.failed}")
    if summary.downloaded == 0:
        print("No photos were downloaded, so there is nothing to crop.", file=sys.stderr)
        return 1

    print("Cropping with the full-frame fallback…")
    detector = create_detector("full")
    crop_summary = crop_raw(paths, manifest, detector, ctx=context)
    print(
        f"Crops: {crop_summary.crops}; fallbacks: {crop_summary.fallbacks}; "
        f"empty: {crop_summary.empty}"
    )

    print("Building the deterministic train/val split…")
    dataset = build_dataset(paths, manifest)
    print(
        f"Dataset: {dataset.classes} classes · {dataset.train} train · "
        f"{dataset.val} val · skipped {len(dataset.skipped)}"
    )
    print(f"Dataset root: {dataset.root}")
    if dataset.classes == 0:
        print("Every class was skipped; a class needs at least two crops.", file=sys.stderr)
        return 1

    print("Smoke test complete.")
    if temporary:
        print(f"Temporary workspace kept for inspection: {paths.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
