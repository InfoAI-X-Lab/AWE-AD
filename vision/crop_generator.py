from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from PIL import Image


@dataclass(frozen=True)
class CropRegion:
    region_id: str
    grid_size: int
    row: int
    col: int
    box: tuple[int, int, int, int]
    image: Image.Image

    @property
    def spatial_name(self) -> str:
        vertical = "top" if self.row == 0 else "bottom" if self.row == self.grid_size - 1 else "center"
        horizontal = "left" if self.col == 0 else "right" if self.col == self.grid_size - 1 else "center"
        if vertical == "center" and horizontal == "center":
            return "center"
        if vertical == "center":
            return horizontal
        if horizontal == "center":
            return vertical
        return f"{vertical} {horizontal}"


def make_grid_crops(image: Image.Image, grid_size: int, prefix: str | None = None) -> list[CropRegion]:
    if grid_size <= 0:
        raise ValueError("grid_size must be positive")
    w, h = image.size
    prefix = prefix or f"G{grid_size}"
    regions: list[CropRegion] = []
    index = 1
    for r in range(grid_size):
        for c in range(grid_size):
            left = round(c * w / grid_size)
            right = round((c + 1) * w / grid_size)
            top = round(r * h / grid_size)
            bottom = round((r + 1) * h / grid_size)
            box = (left, top, right, bottom)
            regions.append(
                CropRegion(
                    region_id=f"{prefix}-{index:02d}",
                    grid_size=grid_size,
                    row=r,
                    col=c,
                    box=box,
                    image=image.crop(box),
                )
            )
            index += 1
    return regions


def describe_regions(regions: Iterable[CropRegion]) -> str:
    lines = []
    for region in regions:
        lines.append(
            f"{region.region_id}: {region.spatial_name}, "
            f"grid={region.grid_size}x{region.grid_size}, box={region.box}"
        )
    return "\n".join(lines)

