# Region-Specific Wildlife YOLO Trainer — Design

**Status:** approved 2026-12-01 (approved with a glassmorphism UI amendment)
**Project root:** `/home/manasaidev/MANASAIDEV`

## Intent

Give a researcher, conservationist or serious wildlife enthusiast a single desktop
application that builds a species classifier for one region, using iNaturalist
research-grade photographs. The user picks a place (or draws a bounding box), previews
which species actually occur there, downloads a capped set of photos, crops the animals
out with a detector, trains a YOLO11 classification model, and runs it on new images,
folders, videos or a watched camera-trap folder — optionally only inside a drawn
region of interest (ROI).

The "why" is focus: a global classifier is diluted by thousands of species the user will
never see. A regional, crop-first classifier trains quickly on a small GPU and produces
confidence scores that mean something locally.

## Goals

1. End-to-end flow in one window: Fetch → Crop → Train → Infer.
2. Region selection by iNaturalist place search or manual lat/lon bounding box.
3. Species preview with observation counts and per-species selection before downloading.
4. Download research-grade photos, grouped by species, with attribution and licence
   metadata recorded.
5. Detector-driven padded crops with a whole-image fallback.
6. Balanced train/val split and YOLO11-cls training with live per-epoch feedback.
7. Inference on image, folder, video, and watched folder, with optional polygon ROI,
   annotated output and CSV export.
8. A professional glassmorphism interface: dark gradient field, blurred colour orbs,
   translucent cards, one accent colour, consistent spacing and motion.
9. Resumable projects: every stage reads/writes `manifest.json`.
10. Graceful degradation: the GUI runs with light dependencies; training features explain
    exactly what to install when ML dependencies are absent.

## Non-goals

- Cloud training, accounts, or uploading the user's data anywhere.
- A full GIS map widget. Region preview is a stylised coordinate/field-notes card, not a
  slippy map (QtLocation/QtWebEngine would add hundreds of MB).
- Object-detection model training. Detection is pretrained; only classification trains.
- Multi-user projects, databases, or a server mode.
- Shipping model weights. Detection weights download on first use.
- Windows/macOS packaging. Source-run on Linux first, code kept portable.

## Anti-goals (failure even if it technically works)

- A beautiful shell that cannot actually fetch, crop and train.
- Silent partial downloads or crashes that leave a workspace the next run cannot resume.
- UI freezes during network or training work.
- Fake progress: a bar that completes before the work does.
- Glass effects that make text unreadable or the app unusable at 1080p.
- Overwriting a user's previous run without asking.

## Constraints

- Python 3.12, PySide6 6.12 (Essentials only), OpenCV headless, pyinaturalist, requests,
  Pillow, numpy. These install in a project venv (~400 MB).
- Heavy ML stack (torch, torchvision, ultralytics) is optional and installed from
  `requirements-train.txt`. This machine has ~2.9 GB free, so the app must not require
  them to launch.
- GTX 1650 (4 GB) available; CUDA training is supported but not required.
- Download volume is user-bounded: default at most 60 photos/species, 40 species, minimum
  8 observations/species.
- iNaturalist API etiquette: identified User-Agent, polite page sizes, retry with backoff.
- Only CC-licensed photos by default (checkbox to include all rights reserved for personal
  research use). Attribution is written to `manifest.json` and a `CREDITS.csv`.
- No API keys required.

## Approaches considered

### UI architecture

1. **Wizard with separate windows** — clear sequence, but constant context switching and
   awkward back/forward navigation.
2. **CLI plus thin GUI wrapper** — fastest to build, but hides the dataset state and makes
   the regional preview and ROI editor hard to expose.
3. **Single frameless window, left step rail, stacked pages, shared log drawer** — chosen.
   Mirrors the pipeline, keeps state visible, and gives room for the glass dashboard.

### Detector

1. **MegaDetector only** — best coverage of reptiles/amphibians/insects, but adds the
   PyTorchWildlife stack and a large weights download; unusable without the heavy extra.
2. **COCO YOLO11 animals only** — light and already part of the training stack, but misses
   most non-mammal/bird species.
3. **Pluggable detector with ordered fallbacks** — chosen. `auto` tries MegaDetector when
   installed, then YOLO11 COCO animal classes, then whole-image. The detector choice is
   explicit in the UI so the user knows what produced the crops.

### Region source

1. **Manual bbox only** — no dependencies, but users rarely know coordinates.
2. **Place search only** — convenient but fails for custom study areas.
3. **Place search plus manual bbox toggle** — chosen. Place search fills the bbox;
   manual mode accepts SW/NE coordinates.

## Architecture

```
app.py                 entry point; QApplication, font/theme bootstrap, MainWindow
ui/theme.py            palette, QSS, font loading, shadow helpers
ui/widgets.py          GlassCard, GradientButton, StepRail, StatTile, LogConsole,
                       DropZone, Sparkline, ToggleSwitch, SegmentedControl
ui/pages/fetch.py      region/taxon form, species preview table, download controls
ui/pages/crop.py       detector choice, padding, preview strip, crop progress
ui/pages/train.py      split summary, training config, live metrics, run history
ui/pages/infer.py      media source, ROI editor, results gallery, export
ui/main_window.py      frameless shell, backdrop, navigation, worker lifecycle
ui/workers.py          QThread worker adapters and cancellation
pipeline.py            iNaturalist fetch, download, crop, dataset split, train
detector.py            Detection, padded_crop, PluggableDetector
inference.py           classifier wrapper, ROI geometry, image/folder/video/watch runs
project.py             ProjectPaths, RegionSpec, Manifest, atomic JSON persistence
tests/                 pytest unit + offscreen Qt smoke tests
assets/fonts/          bundled Inter (SIL OFL)
assets/icons/          line SVG icons drawn by QSvgRenderer
wildlife_project/      generated workspace (raw/, cropped/, dataset/, runs/, exports/)
```

`app.py` is the only entry point. The UI never performs I/O directly; it calls pipeline or
inference objects on a worker thread and receives Qt signals.

### Data model

`manifest.json` (atomic write via temp file + replace) holds:

```json
{
  "version": 1,
  "region": {"place_id": 123, "name": "Serengeti", "bbox": [-3.5, 34.0, -1.5, 35.5],
             "taxon_id": 47178, "taxon_name": "Birds"},
  "species": {"augustine's lungless salamander": {"taxon_id": 1, "observed": 42,
              "downloaded": 18, "cropped": 16, "train": 12, "val": 4}},
  "detector": "auto",
  "downloads": [{"file": "raw/species/x.jpg", "observer": "...", "license": "cc-by",
                 "source": "https://..."}],
  "dataset": {"path": "...", "classes": 12, "train": 420, "val": 96},
  "training": {"model": "yolo11n-cls.pt", "epochs": 30, "run": "runs/cls/run-01",
               "best": "runs/cls/run-01/weights/best.pt", "top1": 0.87},
  "roi": [[0.1,0.2],[0.8,0.2],[0.8,0.9],[0.1,0.9]]
}
```

Species folder names are sanitised: lowercase, apostrophes removed, non-alphanumerics to
`_`, collapsed. The mapping to the original scientific name stays in the manifest.

### Pipeline behaviour

- **Preview:** one `observations/species_counts` request (research grade, photos, place or
  bbox, taxon filter), giving the species list with observation counts without downloading
  images or hitting the 10,000-row observation window. Results are checkable; defaults to
  all species with at least `min_observations`.
- **Download:** one photo per research-grade observation, fetching up to `cap`
  observations per species, skipping duplicates by photo ID, writing
  `raw/<species>/<photo_id>.<ext>`. Retries 3× with backoff. A failed
  photo is logged, not fatal. Progress is photos-completed / photos-planned.
- **Crop:** the detector runs per raw image and keeps the single highest-confidence animal
  box above `conf` and 1% of the frame. The box is padded by `padding` (default 0.2 of box
  size) and clamped. Crops are written as high-quality JPEG. If nothing is detected and the
  fallback is enabled, the full image is copied as `<stem>__full.jpg` and counted separately
  so the user can see it.
- **Split:** per class, deterministic shuffle (seed 42), 80/20, at least 1 val image when
  the class has ≥ 2, classes with < 2 crops are skipped and reported. Copies (not moves)
  into `dataset/train|val/<species>/`.
- **Train:** lazily imports ultralytics; refuses with a readable message if missing.
  `YOLO(base).train(data=dataset, epochs, imgsz, batch, device, project=runs/cls,
  name=run-NN, exist_ok=False)`. Each epoch callback updates the manifest metrics and
  emits a progress signal. Cancellation stops after the current epoch.
- **Runs:** never overwrite. `run-01`, `run-02`, … chosen atomically. `best.pt` registered
  only when training returns a valid checkpoint.

### Inference behaviour

- Loads a `.pt` classifier; derives class names from the model.
- Image: detect (optional) → crop → classify. Without a detector, classifies the full
  image. ROI filters detections before classification using the detection centre; one CSV
  row is written per detection, with `status=outside_roi` when skipped. The gallery shows
  the highest-confidence in-ROI detection.
- Folder: processes images and writes `results.csv`; video: samples every Nth frame,
  annotates and writes MP4 plus CSV; watch folder: polls every 2 s for new files and
  processes each once.
- ROI polygon is stored normalised (0–1) so it survives resolution changes.
- Annotated images show species, confidence, and the ROI outline.
- Outputs go to `exports/<timestamp>/` and never overwrite.

### UI / visual system

- **Window:** frameless 1360×860 (min 1120×720), rounded 18 px shell, custom title bar
  with drag, minimise/maximise/close. On maximised state, corners square off.
- **Backdrop:** deep `#07110D → #0B1A16 → #06100C` vertical gradient with three large
  radial orbs (emerald `#2BD98B`, teal `#1FA9A0`, amber `#E5A84B`) rendered once to a
  blurred QPixmap so it costs nothing per frame. A faint 24 px grid and film grain keep it
  from looking like a flat gradient.
- **Glass:** cards use `rgba(255,255,255,0.055)`, 1 px `rgba(255,255,255,0.10)` border,
  18 px radius, and a soft drop shadow. No stacked blur effects (performance); the blurred
  backdrop does the frosted work.
- **Type:** bundled Inter; display 28/32 semibold, page title 22, body 13.5/20, label 11
  uppercase tracked +0.08em, numeric 13 tabular. Muted `#9DB3AA`, primary `#ECF5F0`,
  accent `#46E3A0`.
- **Layout:** 264 px left rail (brand, 4 steps with state dots and subtitles, workspace
  stats, version), 1 px hairline, main column with 72 px header and a scrollable content
  area. 24 px gutters, 8 px spacing scale.
- **Controls:** 44 px primary gradient buttons, glass secondary, 40 px inputs, custom
  focus ring in accent at 35% alpha. Segmented control for detector/media type. Toggle
  switches for licence/fallback. Sliders with value chips.
- **Motion:** 180 ms page cross-fade + 8 px rise, 120 ms hover lift on cards, progress bar
  with a slow sheen, log lines fade in. All animations short and interruptible; no
  looping decoration except the progress sheen while work runs.
- **States:** empty (illustrated field-notes card), loading (skeleton shimmer), error
  (amber inline banner, never a modal for recoverable errors), success (small accent dot
  and status pill). Every long action has a cancel.
- **Accessibility:** contrast ≥ 4.5:1 for body text on glass, focus-visible everywhere,
  keyboard tab order follows the step rail, Enter triggers the page's primary action,
  `Ctrl+1..4` switches steps. Motion respects a "reduce motion" app setting.
- **Log drawer:** collapsible bottom console, 180 px, monospaced 11.5, levels coloured,
  timestamps, clear and copy buttons, auto-scroll only when already at the bottom.

### Error handling

- Network failures surface inline with the HTTP status and a Retry action; partial
  downloads remain resumable.
- Missing optional packages are detected at page load; the affected card shows an install
  hint (`pip install -r requirements-train.txt`) and its buttons stay disabled rather than
  crashing.
- Invalid bbox / empty species selection / zero crops block the next step with a specific,
  human message.
- Every worker catches exceptions, emits `failed(message, traceback)`, and the UI logs the
  traceback to the console while showing the short message.
- On close during work, the app asks before aborting; workers are given a cancellation
  grace period.

## Testing and verification

- `pytest` unit tests: species grouping and caps, filename sanitisation, bbox validation,
  padding/clamping, deterministic split, ROI containment, manifest round-trip/atomicity,
  dataset class counts, inference CSV rows with a fake predictor.
- Offscreen Qt smoke tests (`QT_QPA_PLATFORM=offscreen`): window constructs, all four
  pages exist, step navigation works, primary buttons disabled without a project/model,
  workers emit completion signals with mocked pipeline.
- Visual verification: render the real window to PNG at 1360×860 and 1120×720 on the
  available X display, inspect both, and check text contrast and clipping.
- Live network verification is opt-in (one small place lookup + one species preview) to
  avoid hammering the API and filling the disk.

## Decisions left to the builder

- Exact icon set and the brand mark (a minimal paw/contour line mark).
- Whether to show a species thumbnail in the preview table (yes if it does not slow the
  preview pass; one representative photo URL is already in the observation payload).
- Exact easing curve for page transitions (aim for a restrained ease-out, 180 ms).
- Run-history presentation in the Train page (a compact list is enough).
- Whether to bundle the Inter font or fall back to Noto Sans (bundle if the download is
  available; the visual system assumes Inter).

## Resolved during plan review (2026-12-01)

These are the builder's calls after an independent review of the design. They were
validated against the live iNaturalist API response shapes.

1. **One region per workspace.** `wildlife_project/` holds one region. If downloads
   already exist and the user picks a different place or bbox, the UI asks to reset the
   workspace first. `reset_workspace(paths)` only deletes known generated subdirectories.
2. **Preview uses `observations/species_counts`.** One request returns the species list
   with exact observation counts for the region/taxon query, avoiding the API's 10,000
   observation window. It is capped at the requested `max_species` (≤ 100).
3. **One photo per observation.** Download keeps the first eligible photo of each
   research-grade observation, sorted by votes. Photos of the same observation cannot
   straddle train/val, so a per-photo split is effectively group-safe.
4. **One crop per image.** Crop keeps the single highest-confidence animal box above
   `min_confidence` and covering at least 1% of the frame. Whole-image fallbacks are
   tagged, counted, and included in the split; the Train page warns with the count.
5. **Class identity is the queried species taxon.** Downloads are grouped by the
   preview's taxon id, so subspecies observations collapse into their species class.
   Folders use `sanitize_species_name`; a collision appends `_<taxon_id>` and the
   manifest stores the mapping.
6. **Inference reports per detection.** ROI filters detections before classification.
   Out-of-ROI detections appear in the CSV with `status=outside_roi` and no species.
   The gallery highlights the highest-confidence in-ROI detection.
7. **No detector is explicit, not silent.** The Crop page shows an amber banner and the
   button becomes "Use full frames" when neither detector can load.
8. **Watch mode persists what it has seen** in `exports/.watch_state.json` and only
   processes files whose size is unchanged for 2 seconds.
9. **Acceptance bar on this machine:** GUI, live place/species preview, and a small real
   photo fetch must work in the light venv; the training path is verified with mocks.
   A one-epoch real training run is optional and uses the existing heavy venv, not a new
   multi-GB install.

## Review focus

The five inputs most likely to bite a real user, each pinned by a test in the plan:

1. A species name containing apostrophes, slashes, or non-Latin characters.
2. A photo whose detector box touches the frame edge (padding must clamp, not go negative).
3. A class with one image (split must not fabricate a val set or crash).
4. A cancelled or network-interrupted download that is resumed later (no duplicate files,
   manifest stays valid).
5. An ROI polygon drawn right-to-left / clockwise (containment must not depend on winding
   order).
