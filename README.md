<div align="center">

# WildModel AI Studios

**Local-first desktop studio for building region-specific wildlife YOLO classifiers from iNaturalist observations.**

[![Built by MANASAUTOMATIONS](https://img.shields.io/badge/Built%20by-MANASAUTOMATIONS-0F172A?style=for-the-badge)](https://github.com/AIDevManas)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-2563EB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PySide6 Desktop](https://img.shields.io/badge/UI-PySide6%20Desktop-10B981?style=for-the-badge)](https://doc.qt.io/qtforpython-6/)
[![YOLO11 & YOLOv8](https://img.shields.io/badge/Models-YOLO11%20%7C%20YOLOv8%20%7C%20MegaDetector-F59E0B?style=for-the-badge)](https://docs.ultralytics.com/)
[![OS Support](https://img.shields.io/badge/OS-Linux%20%7C%20Windows%20%7C%20macOS-475569?style=for-the-badge)](#standalone-installers)

[Walkthrough & Previews](#walkthrough--live-previews) · [Four Stations](#the-four-stations) · [Quick Start](#quick-start) · [Standalone Installers](#standalone-installers) · [Workspace Layout](#workspace-layout)

</div>

---

Instead of training generic models against thousands of species your camera traps will never encounter, **WildModel AI Studios** focuses on one ecological region at a time — taking you from iNaturalist place search and animal detection cropping to fine-tuned `YOLO11-cls` / `YOLOv8-cls` inference completely on your own machine.

## Walkthrough & Live Previews

> **Full Video Walkthrough (55s with AI voiceover):** [`docs/wildmodel-walkthrough.mp4`](docs/wildmodel-walkthrough.mp4)

<table>
  <tr>
    <td align="center" width="50%">
      <strong>1. Fetch &amp; Interactive Map</strong><br>
      <sub>Search iNaturalist regions, switch OSM / Topo / Satellite layers, draw SW–NE boxes &amp; download licensed photos</sub><br><br>
      <img src="docs/screenshots/01-fetch-map.gif" alt="Fetch station with interactive map and iNaturalist species preview" width="100%">
    </td>
    <td align="center" width="50%">
      <strong>2. Crop &amp; Animal Detection</strong><br>
      <sub>Isolate subjects with MegaDetector v6 or 10 YOLO COCO animal weights with smart padding</sub><br><br>
      <img src="docs/screenshots/02-crop-yolo.gif" alt="Crop station selecting YOLO animal detection weights" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>3. Train Custom Classifier</strong><br>
      <sub>Build deterministic 80/20 splits and fine-tune YOLO11-cls / YOLOv8-cls with live epoch curves</sub><br><br>
      <img src="docs/screenshots/03-train-split.gif" alt="Train station building split and plotting live training metrics" width="100%">
    </td>
    <td align="center" width="50%">
      <strong>4. Infer &amp; Polygon ROI</strong><br>
      <sub>Score photos, folders, videos, or watched camera-trap folders with custom polygon ROIs &amp; CSV export</sub><br><br>
      <img src="docs/screenshots/04-infer-roi.gif" alt="Infer station drawing polygon ROI and reviewing predictions" width="100%">
    </td>
  </tr>
</table>

---

## The Four Stations

| Station | Capabilities |
| :--- | :--- |
| **1. Fetch** | Unified **iNaturalist Place Search** + interactive Web Mercator map (**OSM**, **Topo**, **Satellite**). Click regions or draw SW–NE bounding boxes, filter by taxon, automatically view species & research-grade counts, and download **1 photo per observation** (`order_by="votes"`) with full licence & attribution logging in `CREDITS.csv`. |
| **2. Crop** | Primary animal detection & padded cropping using **MegaDetector v6** (`pytorchwildlife`), **10 YOLO COCO animal weights** (`yolo11n/s/m/l/x.pt`, `yolov8n/s/m/l/x.pt` across COCO classes 14–23), or automatic **Full frame** fallback when no animal exceeds confidence / `1%` minimum-area thresholds. |
| **3. Train** | Deterministic class-safe **80/20** train/validation split (`seed=42`) and fine-tuning across **10 classifier weights** (`yolo11n/s/m/l/x-cls.pt`, `yolov8n/s/m/l/x-cls.pt`), selectable image sizes (`160`, `224`, `320`, `416`), hardware routing (`Auto`, `CPU`, `GPU 0`, `GPU 1`), live per-epoch loss/top-1 sparkline, and safe cancellation. |
| **4. Infer** | Run predictions on a **single photo**, **folder**, **video**, or **watched camera-trap folder**, draw an optional **polygon ROI** directly on frame previews, render top predictions on annotated exports, and write structured `results.csv` logs. |

---

## Quick Start

### Option 1 — Auto-Bootstrap Launcher (Recommended)

Double-click or run your OS launcher. On first run from source, [`bootstrap.py`](bootstrap.py) creates `.venv` and installs [`requirements.txt`](requirements.txt) automatically:

| OS | Launcher | Notes |
| :--- | :--- | :--- |
| **Linux** | `./run.sh` | Prepends `vendor/lib` for `libxcb-cursor.so.0` |
| **Windows** | `run.bat` | Launches GUI via `.venv` or bootstraps on first run |
| **macOS** | `run.command` | Double-clickable Finder launcher |

When launched without `ultralytics` / `torch`, the **First-Run Environment Setup** dialog lets you choose:
- **Install AI Pack** — installs `ultralytics`, `torch`, and `torchvision` (plus optional `pytorchwildlife`) with live progress (into `.venv` from source, or a per-user `ml_env` directory in packaged builds).
- **Skip for now** — starts immediately in **Light Mode** (Fetch, Full-Frame Crop, and 80/20 Dataset Split).

*(Pass `--skip-setup` to bypass the first-run setup prompt, or reopen it anytime from `⋯` → **Install AI Pack (YOLO11 + PyTorch)…**.)*

### Option 2 — Manual Python Setup

```bash
# 1. Core Desktop Studio & iNaturalist / Map Stack (~400 MB)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Optional YOLO11 / YOLOv8 Detection, Training & Inference
.venv/bin/pip install -r requirements-train.txt

# 3. Optional MegaDetector v6 Support
.venv/bin/pip install pytorchwildlife

# Launch
./run.sh
```

---

## Standalone Installers

Native PyInstaller bundles can be built per OS or automated across Linux, Windows, and macOS via [`.github/workflows/release.yml`](.github/workflows/release.yml):

| Platform | Build Command | Output Artifact |
| :--- | :--- | :--- |
| **Linux** | `bash packaging/build_linux_appimage.sh` | `dist/WildModel-AI-Studios-x86_64.AppImage` |
| **Windows** | `pwsh packaging/build_windows.ps1` | `dist/WildModel-AI-Studios.exe` |
| **macOS** | `bash packaging/build_macos.sh` | `dist/WildModel-AI-Studios-macOS.dmg` |

---

## Keyboard Shortcuts

- **`Ctrl + 1` … `Ctrl + 4`** — Switch between Fetch, Crop, Train, and Infer stations
- **`Ctrl + L`** — Toggle the Activity log drawer
- **`Backspace` / `Delete` / `Esc`** *(inside ROI editor)* — Undo last vertex or clear ROI polygon

---

## Workspace Layout

All regional data stays cleanly under `wildlife_project/`:

```text
wildlife_project/
├── raw/<species>/             # Downloaded iNaturalist photos (<photo_id>.<ext>)
├── cropped/<species>/         # Padded primary crops (<stem>__full.jpg on fallback)
├── dataset/
│   ├── train/<species>/       # Deterministic 80% split (seed=42)
│   ├── val/<species>/         # Deterministic 20% split (no observation leakage)
│   └── classes.txt
├── runs/run-NN/weights/best.pt
├── exports/                   # Annotated media, results.csv, .watch_state.json
├── manifest.json              # Atomic workspace state, metrics & ROI metadata
└── CREDITS.csv                # Append-only CC licence & observer attribution log
```

> [!NOTE]
> Each workspace tracks one region at a time. To switch regions after downloading photos, click **Reset workspace** on the Fetch banner (clears generated directories, `manifest.json`, and `CREDITS.csv`).

---

## Licences, Attribution & Fallbacks

- **Attribution-safe defaults:** **Licensed photos only** is enabled by default, keeping only `cc0`, `cc-by`, `cc-by-sa`, `cc-by-nc`, and `cc-by-nc-sa` photos (excluding no-derivatives).
- **Zero train/val leakage:** Downloads keep a single top-voted photo per observation ID so shots of the same animal sighting never split across train and validation sets.
- **Crop detector fallback order (`Auto`):** **MegaDetector v6** → **YOLO11 COCO animals** (`yolo11n.pt`) → **Full frame** copy.
- **Hardware friendly:** Runs dataset prep smoothly on CPU and trains cleanly on 4 GB VRAM laptops (`yolo11n-cls.pt`, `imgsz=224`, `batch=16`).

---

## Development & Verification

```bash
# Run unit & offscreen Qt integration test suite
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -q

# Render offscreen UI previews across all four stations
.venv/bin/python scripts/preview_ui.py --out /tmp/wildmodel-previews

# Run end-to-end live iNaturalist API smoke test in a temp directory
QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/live_smoke.py --place "Serengeti" --download 3
```

<details>
<summary><strong>Troubleshooting</strong></summary>

- **Qt `xcb` plugin error (`libxcb-cursor.so.0` missing):** Launch with `./run.sh` (includes `vendor/lib` in `LD_LIBRARY_PATH`) or install `libxcb-cursor0` via your system package manager.
- **Detection / Training buttons disabled or amber banner shown:** Click **Install AI Pack** from the `⋯` menu or run `.venv/bin/pip install -r requirements-train.txt`.
- **Transient iNaturalist HTTP / rate-limit errors:** Image downloads automatically retry 3 times with backoff; re-running **Download** resumes cleanly by skipping saved photo IDs.

</details>

---

<div align="center">
  <sub>Built by <strong>MANASAUTOMATIONS</strong> · <a href="https://github.com/AIDevManas">github.com/AIDevManas</a></sub>
</div>
