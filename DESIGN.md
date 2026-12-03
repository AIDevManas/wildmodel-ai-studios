# DESIGN — MANAS AUTOMATIONS WildModel AI Studios

## Direction

**A field station at dusk.** Deep forest green glass, mist-soft light, a single mint
signal for what the model found, and amber only when the pipeline needs a human
decision. The interface should feel like quiet scientific equipment, not a generic
SaaS dashboard.

- **Human:** a field ecologist or reserve researcher at a desk, back from a camera-trap
  or iNaturalist haul, with a laptop GPU and no ML ops team.
- **Job:** move one regional photo set through fetch → crop → train → infer without
  losing track of what happened to any image.
- **Feel:** calm, precise, slightly nocturnal. Dense where the work is, generous around
  the one action that matters on each page.

### Domain and colour world

Territory: reserves, transects, camera traps, field notebooks, mist, canopy, dried
grass, amber head-torch light, specimen labels.

Colour comes from that world: near-black forest floor, deep pine, lichen mint, dry
grass amber, clay red for failure. Accent is mint because it reads as "confirmed
detection" against the dark green, not because it is fashionable.

### Signature

The **paw mark** and the **numbered field ledger** rail. Every screen carries the paw
in its brand block; the rail is a vertical transect of four stations with live species,
image and crop counts. It could not belong to a generic admin panel.

### Defaults rejected

- Blue-grey SaaS dashboard → forest-green tinted glass with a warm amber caution.
- Purple AI gradient → one mint accent, used only for action and confirmation.
- Card grid everywhere → rail-led, single-focus pages with one primary button.
- Drop-shadow-heavy "glassmorphism" → self-painted translucent fills, hairline borders
  and a top sheen; depth comes from layering, not blurry black halos.

## Tokens

| Role | Value | Use |
| --- | --- | --- |
| Background top | `#07110D` | window top |
| Background mid | `#0B1A16` | middle of the gradient |
| Background bottom | `#06100C` | window floor |
| Text | `#ECF5F0` | primary copy |
| Muted | `#9DB3AA` | captions, labels, metadata |
| Accent | `#46E3A0` | primary action, confirmed detection, focus |
| Accent hover | `#63EDB4` | primary hover |
| Accent ink | `#062018` | text on mint |
| Amber | `#E5A84B` | caution, fallback, missing optional ML |
| Danger | `#F07A6A` | failed downloads, destructive reset |
| Surface | `#0E211B` | menus, tooltips, popovers |
| Glass fill | `rgba(255,255,255,6%)` | cards |
| Hairline | `rgba(255,255,255,10%)` | borders, dividers |

Alpha rules: body copy is `#ECF5F0` at 88% on glass; metadata is muted at 70–85%.
Never place muted text below 4.5:1 on its actual surface.

## Type

Bundled **Inter Variable** (`assets/fonts/Inter-Variable.ttf`, SIL OFL 1.1).

| Token | px | Weight | Use |
| --- | --- | --- | --- |
| display | 30 | 600 | rare page hero |
| h1 | 24 | 600 | page title |
| h2 | 18 | 600 | card title |
| h3 | 15 | 600 | section title |
| body | 13 | 400 | default copy, inputs |
| small | 12 | 400 | captions, helper text |
| micro | 10 | 600 | eyebrows, labels (tracked +0.8–1.3 px) |
| value | 23 | 600 | stat values |
| compact value | 17 | 600 | rail stats |

Weight and colour carry hierarchy before size. Titles use 600; labels use 600 at micro
size; body stays regular. Numbers in stats and tables are tabular by convention.

## Space and shape

- Base unit **4 px**; component padding 12–20; page padding 24; section gap 14–18.
- Rail width **264 px**; title bar **44 px**; page header **72 px**.
- Radius: cards **18 px**, controls **10 px**, chips/rows **8 px**, pills fully round.
- Default window **1360×860**; minimum **1120×720**. No clipping at either size.
- Content is a two-column workbench where the left column is a fixed 360–380 px form
  and the right column is flexible preview/results.

## Depth

One strategy: **layered glass**. Cards paint their own translucent fill, a 1 px
`rgba(255,255,255,10%)` border, a 1 px top highlight and a soft top sheen. Inputs are
inset (darker than the card), not raised. Drop shadows are reserved for floating
overlays and the log drawer; no shadow on ordinary cards.

Backdrop: three-stop vertical gradient, four soft radial orbs (mint, teal, amber),
a 24 px grid at ~3% white, a tiled film grain and a vignette. The backdrop is cached;
it never animates.

## Components

- **Step rail:** paw mark + wordmark, eyebrow `WORKFLOW`, four 66 px stations. Pending
  marker is a hollow circle; active is filled mint with a 3 px left bar; done is a mint
  check on a tinted circle. Bottom block shows `SPECIES / IMAGES / CROPS`.
- **Primary button:** mint fill, dark ink, 38 px height, 10 px radius, 600 weight.
  One per page. Secondary buttons are glass; destructive actions use clay red.
- **Inputs:** 36 px height, inset near-black fill, 10 px radius. Focus ring is
  `rgba(70,227,160,55%)`; invalid fields use a clay-red border.
- **Stat tile:** micro tracked label over a 23 px value, glass fill, 12 px radius.
  Compact variant uses 8 px label and 17 px value for the rail.
- **Status pill:** 26 px, tinted fill, dot + 11 px label. Idle muted, busy/ok mint,
  caution amber, failure clay.
- **Banner:** tinted 10 px-radius strip with a 3.6 px dot and a 12 px sentence. Amber
  for fallbacks or missing optional ML; clay for failures; mint for success.
- **Empty state:** 64 px framed glyph, 13 px title, 12 px sentence, centred with air.
- **Log console:** inset monospace well, 11 px, timestamp muted, level colour-coded,
  auto-scroll only when already at the bottom.

## Motion

- Page switch: 180 ms fade + 8 px rise, ease-out.
- Hover/press: 120–160 ms; press feedback is a tonal shift, not scale.
- Log drawer: 180 ms `maximumHeight`, skipped when reduce-motion is on.
- No animation on high-frequency actions, table updates or log lines.
- Reduced motion is a persisted preference; it removes movement, keeps opacity.

## Voice

Sentence case. Specific verbs: "Download 3 species", "Crop images", "Build the
dataset", "Run inference". Errors name the next action: "Install requirements-train.txt
to crop animals, or use full frames." No bare tracebacks in the main panel; the log
keeps the technical detail.

## Accessibility

- Focus is always visible (mint border on controls, 2 px ring on custom rail buttons).
- Body text ≥ 4.5:1 on its real surface; muted labels are paired with larger or bolder
  values, never used for essential instructions alone.
- Controls are keyboard reachable; `Ctrl+1…4` moves between steps, `Ctrl+L` toggles
  the log. Tables and lists keep native keyboard behaviour.
- Colour never carries meaning alone: status also has a text label, fallback rows say
  "full frame", outside-ROI rows say `outside_roi`.
- Hit targets: 38 px buttons, 36 px inputs, 34 px list rows, 28 px slider rows.
