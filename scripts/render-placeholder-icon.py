"""Render the placeholder app icon: a blue-tinted dark squircle with a waveform in the accent colour.

A stand-in, and meant to be replaced: the real icon should be drawn by hand and exported into `assets/icons/png/`, which
`make app-icon` then packs (see `scripts/pack-app-icon.mjs` for why this repository does not rasterize artwork).
This exists so that the app has *an* icon, drawn natively at each size rather than shrunk: a 16 px icon is a different
drawing from a 1024 px one, with fewer and thicker bars.

    uv run --no-project --with pillow python scripts/render-placeholder-icon.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent.parent / "assets" / "icons" / "png"
SLOTS = {
    "icon_16x16.png": 16, "icon_16x16@2x.png": 32, "icon_32x32.png": 32, "icon_32x32@2x.png": 64,
    "icon_128x128.png": 128, "icon_128x128@2x.png": 256, "icon_256x256.png": 256, "icon_256x256@2x.png": 512,
    "icon_512x512.png": 512, "icon_512x512@2x.png": 1024,
}

TOP, BOTTOM = (28, 39, 51), (13, 17, 23)  # --raised .. --bg
ACCENT = (94, 184, 255)
# Relative bar heights, left to right. Fewer, fatter bars below 64 px.
BARS_LARGE = [0.28, 0.5, 0.78, 0.5, 0.92, 0.62, 0.36, 0.2]
BARS_SMALL = [0.45, 0.9, 0.6, 0.3]
SS = 4  # supersampling


def render(size: int) -> Image.Image:
    n = size * SS
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))

    # The body: macOS leaves ~10% of the canvas as margin around the squircle.
    margin = round(n * 0.098)
    body = (margin, margin, n - margin, n - margin)
    radius = round((n - 2 * margin) * 0.225)

    gradient = Image.new("RGBA", (n, n))
    px = gradient.load()
    for y in range(n):
        t = y / (n - 1)
        row = tuple(round(TOP[i] + (BOTTOM[i] - TOP[i]) * t) for i in range(3)) + (255,)
        for x in range(n):
            px[x, y] = row
    mask = Image.new("L", (n, n), 0)
    ImageDraw.Draw(mask).rounded_rectangle(body, radius=radius, fill=255)

    # Depth: a soft shadow under the body, only where there is room for one (not at 16 px).
    if size >= 64:
        shadow = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        offset = round(n * 0.012)
        ImageDraw.Draw(shadow).rounded_rectangle(
            (body[0], body[1] + offset, body[2], body[3] + offset), radius=radius, fill=(0, 0, 0, 110)
        )
        img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(n * 0.012)))
    img.paste(gradient, (0, 0), mask)

    bars = BARS_SMALL if size <= 32 else BARS_LARGE
    inner = (n - 2 * margin) * 0.62
    span_x = margin + ((n - 2 * margin) - inner) / 2
    pitch = inner / len(bars)
    width = pitch * (0.62 if size > 32 else 0.7)
    mid = n / 2
    layer = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for i, h in enumerate(bars):
        half = inner * h / 2
        x = span_x + pitch * i + (pitch - width) / 2
        draw.rounded_rectangle((x, mid - half, x + width, mid + half), radius=width / 2, fill=ACCENT + (255,))
    if size >= 64:  # a glow, which would only be mud at small sizes
        glow = layer.filter(ImageFilter.GaussianBlur(n * 0.02))
        glow.putalpha(glow.getchannel("A").point(lambda a: a * 0.55))
        img.alpha_composite(glow)
    img.alpha_composite(layer)
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, size in SLOTS.items():
        render(size).save(OUT / name)
        print(f"{name}: {size}x{size}")


if __name__ == "__main__":
    main()
