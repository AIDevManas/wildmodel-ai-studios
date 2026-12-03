"""Generate multi-platform application icons (.png, .ico, .iconset) for packaging."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "icons"

BG = (11, 26, 22, 255)
GLASS_FILL = (70, 227, 160, 26)
BORDER = (70, 227, 160, 90)
MINT = (70, 227, 160, 255)


def render_icon(size: int) -> Image.Image:
    # Supersample 4x for crisp antialiasing
    ss = size * 4
    img = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    radius = round(ss * 0.24)
    draw.rounded_rectangle((2, 2, ss - 3, ss - 3), radius=radius, fill=BG)

    overlay = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.rounded_rectangle(
        (2, 2, ss - 3, ss - 3),
        radius=radius,
        fill=GLASS_FILL,
        outline=BORDER,
        width=max(3, ss // 72),
    )
    img = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(img)

    scale = ss / 36.0
    toes = (
        (11.2, 14.8, 2.2),
        (14.8, 12.2, 2.4),
        (18.6, 12.4, 2.3),
        (21.8, 15.2, 2.1),
    )
    for cx, cy, r in toes:
        x0, y0 = (cx - r) * scale, (cy - r) * scale
        x1, y1 = (cx + r) * scale, (cy + r) * scale
        draw.ellipse((x0, y0, x1, y1), fill=MINT)

    px, py, rx, ry = 16.8 * scale, 21.8 * scale, 6.0 * scale, 4.7 * scale
    draw.ellipse((px - rx, py - ry, px + rx, py + ry), fill=MINT)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    iconset = OUT_DIR / "wildmodel.iconset"
    iconset.mkdir(parents=True, exist_ok=True)

    render_icon(512).save(OUT_DIR / "wildmodel.png")
    render_icon(256).save(OUT_DIR / "wildmodel-256.png")

    ico_sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    render_icon(256).save(OUT_DIR / "wildmodel.ico", format="ICO", sizes=ico_sizes)

    for px in (16, 32, 128, 256, 512):
        render_icon(px).save(iconset / f"icon_{px}x{px}.png")
        if px <= 256:
            render_icon(px * 2).save(iconset / f"icon_{px}x{px}@2x.png")

    print(f"Generated icons in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
