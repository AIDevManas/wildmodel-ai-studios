# MANAS AUTOMATIONS — WildModel AI Studios

A local-first desktop application for building region-specific wildlife classifiers from iNaturalist research-grade observations.

Instead of training against thousands of species your cameras will never see, WildModel AI Studios focuses on one region at a time:

1. **Fetch** — Search an iNaturalist place (or enter a SW/NE bounding box), switch between Street / Topographic / Satellite map layers, filter by taxon, automatically view species with research-grade observation counts, and download one photo per observation with licence and attribution tracking.
2. **Crop** — Isolate the primary animal in each photo using MegaDetector, YOLO11 COCO animals (`yolo11n/s/m/l/x` + YOLOv8), or a whole-frame fallback, with configurable padding and confidence thresholds.
3. **Train** — Build a deterministic, class-safe 80/20 train/validation split (`seed=42`) and fine-tune a `YOLO11-cls` / `YOLOv8-cls` model with live per-epoch metrics and cancellation support.
4. **Infer** — Score single images, folders, videos, or a watched camera-trap folder, with optional polygon ROI filtering, annotated outputs, and CSV export.

## Walkthrough & Previews

> Full 55s walkthrough video with voiceover: [`docs/wildmodel-walkthrough.mp4`](docs/wildmodel-walkthrough.mp4)

| 1. Fetch & Interactive Map | 2. Crop & YOLO Model Picker |
| :---: | :---: |
| ![Fetch & Interactive Map](docs/screenshots/01-fetch-map.gif) | ![Crop & YOLO Model Picker](docs/screenshots/02-crop-yolo.gif) |

| 3. Train Split & Live Metrics | 4. Infer, Polygon ROI & Predictions |
| :---: | :---: |
| ![Train Split & Live Metrics](docs/screenshots/03-train-split.gif) | ![Infer, Polygon ROI & Predictions](docs/screenshots/04-infer-roi.gif) |

## Installation

### 1. Light GUI and dataset stack (required)

Runs the full desktop studio, iNaturalist search/preview/download, whole-frame cropping, dataset splitting, and UI previews (~400 MB):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Optional ML training, detection, and inference stack

Adds `ultralytics`, `torch`, and `torchvision` for YOLO11 animal detection, classification training, and model inference:

```bash
.venv/bin/pip install -r requirements-train.txt
```

For MegaDetector support, also install `pytorchwildlife`:

```bash
.venv/bin/pip install pytorchwildlife
```

Without `requirements-train.txt`, the studio still launches cleanly, lets you fetch/crop/split data using full frames, and displays clear install guidance on the Crop and Train pages instead of crashing.

## Launching & First-Run Auto-Install

Double-click or run the launcher for your OS:

- **Linux:** `./run.sh` (prepends `vendor/lib` for `libxcb-cursor.so.0`)
- **Windows:** `run.bat`
- **macOS:** `run.command`

On the **first run from source**, the launcher automatically invokes `bootstrap.py` to create `.venv` and install `requirements.txt`.

When the studio opens for the first time without `ultralytics` / `torch`, a **First-Run Environment Setup** dialog appears (and is always reachable later from the `⋯` menu → **Install AI Pack (YOLO11 + PyTorch)…**):
- **Install AI Pack** downloads `ultralytics`, `torch`, and `torchvision` (plus optional `pytorchwildlife` MegaDetector) with live progress — into `.venv` when running from source, or into a per-user `ml_env` directory when running as a standalone `.exe`, `.app`, or `.AppImage`.
- **Skip for now** launches immediately in Light Mode (Fetch + Full-Frame Crop + Dataset Split).

Pass `--skip-setup` to skip the first-run dialog.

## Building Standalone Installers (.exe, macOS .dmg, Linux .AppImage)

PyInstaller bundles must be built natively on each target OS (or automatically across all three OSes via `.github/workflows/release.yml`):

- **Linux `.AppImage`:** `bash packaging/build_linux_appimage.sh` → `dist/WildModel-AI-Studios-x86_64.AppImage`
- **Windows `.exe`:** `pwsh packaging/build_windows.ps1` → `dist/WildModel-AI-Studios.exe`
- **macOS `.app` & `.dmg`:** `bash packaging/build_macos.sh` → `dist/WildModel-AI-Studios-macOS.dmg`

Keyboard shortcuts:
- `Ctrl+1` … `Ctrl+4`: switch between Fetch, Crop, Train, and Infer stations
- `Ctrl+L`: toggle the Activity log drawer
- `Backspace` / `Delete` / `Esc` inside the ROI editor: undo last vertex or clear ROI

## Workspace Layout

All project data lives locally under `wildlife_project/`:

- `raw/<species>/` — downloaded iNaturalist photos (`<photo_id>.<ext>`)
- `cropped/<species>/` — padded primary animal crops (`<stem>__full.jpg` for whole-frame fallbacks)
- `dataset/train|val/<species>/` and `dataset/classes.txt` — deterministic 80/20 split
- `runs/run-NN/` — non-overwriting YOLO11-cls training runs and `weights/best.pt`
- `exports/` — annotated images/videos, `results.csv`, and `.watch_state.json`
- `manifest.json` — atomic project state tracking region, species, counts, training metrics, and ROI
- `CREDITS.csv` — append-only attribution and licence log

Each workspace holds one region. To switch regions after downloading photos, use **Reset workspace** from the warning banner on the Fetch page.

## Licences and Attribution

- By default, **Licensed photos only** is enabled and downloads only `cc0`, `cc-by`, `cc-by-sa`, `cc-by-nc`, and `cc-by-nc-sa` photos (excluding no-derivatives).
- Every downloaded photo records its photo ID, observation URL, licence code, observer attribution, and observation date in `manifest.json` and `CREDITS.csv`.
- Downloads take one photo per observation (`order_by="votes"`) so shots from the same observation cannot leak across train and validation splits.

## Detector Fallback Behaviour

On the Crop station, **Auto** selects the strongest available detector:

1. **MegaDetector** (`PytorchWildlife`, if `pytorchwildlife` is installed)
2. **YOLO11 COCO animals** (`yolo11n.pt`, filtered to COCO animal classes 14–23, if `ultralytics` is installed)
3. **Full frame** (copies the full image when neither ML backend is installed, or marks `<stem>__full.jpg` when fallback is enabled and no animal exceeds the confidence and 1% minimum-area thresholds)

## Hardware Notes

- Designed to run comfortably on CPU for data preparation and small-GPU laptops (e.g. 4 GB VRAM with `yolo11n-cls.pt`, `imgsz=224`, `batch=16`).
- Select `Auto (CUDA, then CPU)`, `CPU`, `GPU 0`, or `GPU 1` on the Train page.

## Verification and Scripts

Run the unit and offscreen Qt test suite:

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -q
```

Preview all four stations with synthetic data (outputs PNGs at `1360x860` and `1120x720`):

```bash
.venv/bin/python scripts/preview_ui.py --out docs/screenshots
```

Run an end-to-end live iNaturalist API smoke test in a temporary directory:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/live_smoke.py --place "Serengeti" --download 3
```

## Troubleshooting

- **Qt `xcb` plugin fails to load (`libxcb-cursor.so.0` missing):** Always launch with `./run.sh`, which includes `vendor/lib` in `LD_LIBRARY_PATH`, or install `libxcb-cursor0` via your system package manager.
- **Training or detection buttons disabled / amber banner shown:** Install the optional ML dependencies with `.venv/bin/pip install -r requirements-train.txt`.
- **iNaturalist rate limits or transient HTTP errors:** Failed image downloads retry 3 times with backoff and are logged without aborting the batch; re-running Download skips already-saved photo IDs and resumes cleanly.
- **Want to start a different region:** Click **Reset workspace** on the Fetch banner to clear generated directories, `manifest.json`, and `CREDITS.csv` while preserving any unrelated notes in `wildlife_project/`.
