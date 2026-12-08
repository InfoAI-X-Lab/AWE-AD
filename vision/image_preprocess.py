from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter


def load_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def resize_keep_aspect(image: Image.Image, max_side: int) -> Image.Image:
    w, h = image.size
    if max(w, h) <= max_side:
        return image.copy()
    scale = max_side / float(max(w, h))
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)


def enhance_for_defects(image: Image.Image) -> Image.Image:
    """Light local enhancement useful for small scratches and stains."""
    out = ImageEnhance.Contrast(image).enhance(1.25)
    out = ImageEnhance.Sharpness(out).enhance(1.35)
    return out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=3))

