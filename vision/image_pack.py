from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .crop_generator import CropRegion, describe_regions, make_grid_crops
from .image_preprocess import enhance_for_defects, load_rgb, resize_keep_aspect


def _font(size: int = 18) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def make_contact_sheet(
    regions: list[CropRegion],
    cell_size: int = 224,
    label_height: int = 26,
    background: tuple[int, int, int] = (245, 245, 245),
    fit_mode: str = "stretch",
) -> Image.Image:
    if not regions:
        raise ValueError("regions cannot be empty")
    grid_size = regions[0].grid_size
    sheet = Image.new("RGB", (grid_size * cell_size, grid_size * (cell_size + label_height)), background)
    draw = ImageDraw.Draw(sheet)
    font = _font(16)
    for region in regions:
        x = region.col * cell_size
        y = region.row * (cell_size + label_height)
        if fit_mode == "keep":
            crop = resize_keep_aspect(region.image, cell_size)
            canvas = Image.new("RGB", (cell_size, cell_size), (255, 255, 255))
            px = (cell_size - crop.size[0]) // 2
            py = (cell_size - crop.size[1]) // 2
            canvas.paste(crop, (px, py))
        else:
            canvas = region.image.resize((cell_size, cell_size), Image.Resampling.LANCZOS)
        sheet.paste(canvas, (x, y + label_height))
        draw.rectangle((x, y, x + cell_size - 1, y + label_height - 1), fill=(30, 30, 30))
        draw.text((x + 6, y + 4), f"{region.region_id} {region.spatial_name}", fill=(255, 255, 255), font=font)
        draw.rectangle((x, y + label_height, x + cell_size - 1, y + label_height + cell_size - 1), outline=(30, 30, 30), width=1)
    return sheet


def save_inspection_pack(
    query_path: str | Path,
    output_dir: str | Path,
    grid_sizes: list[int],
    max_full_side: int = 1024,
    make_enhanced: bool = True,
    crop_fit: str = "stretch",
) -> tuple[list[Path], str]:
    """Create images passed to the MLLM and return their paths plus region text."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    image = load_rgb(query_path)
    full = resize_keep_aspect(image, max_full_side)
    full_path = output / "query_full.jpg"
    full.save(full_path, quality=95)

    paths = [full_path]
    all_regions: list[CropRegion] = []
    for size in grid_sizes:
        regions = make_grid_crops(image, size, prefix=f"G{size}")
        all_regions.extend(regions)
        sheet = make_contact_sheet(regions, fit_mode=crop_fit)
        sheet_path = output / f"query_grid_{size}x{size}.jpg"
        sheet.save(sheet_path, quality=95)
        paths.append(sheet_path)

    if make_enhanced:
        enhanced_path = output / "query_enhanced.jpg"
        resize_keep_aspect(enhance_for_defects(image), max_full_side).save(enhanced_path, quality=95)
        paths.append(enhanced_path)

    return paths, describe_regions(all_regions)


def save_support_pack(
    support_paths: list[Path],
    output_dir: str | Path,
    max_side: int = 768,
) -> list[Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for idx, path in enumerate(support_paths, start=1):
        if not path.exists():
            continue
        image = resize_keep_aspect(load_rgb(path), max_side)
        dst = output / f"support_{idx:02d}.jpg"
        image.save(dst, quality=95)
        out.append(dst)
    return out
