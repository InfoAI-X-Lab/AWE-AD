from __future__ import annotations

import re
from dataclasses import dataclass


SPATIAL_KEYWORDS = {
    "top": "top",
    "upper": "top",
    "bottom": "bottom",
    "lower": "bottom",
    "left": "left",
    "right": "right",
    "center": "center",
    "middle": "center",
}

PART_KEYWORDS = [
    "label",
    "cap",
    "bottle",
    "seal",
    "side",
    "edge",
    "corner",
    "surface",
    "hole",
    "screw",
    "zipper",
    "cable",
    "grid",
    "wood",
    "tile",
    "carpet",
    "leather",
    "flap",
    "package",
    "bottom",
    "top",
]


@dataclass(frozen=True)
class ParsedOption:
    key: str
    text: str
    region_type: str
    spatial_terms: tuple[str, ...]
    part_terms: tuple[str, ...]


def normalize_option_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"^[a-d][\).:\s]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .")


def parse_option(key: str, text: str) -> ParsedOption:
    norm = normalize_option_text(text)
    spatial = tuple(v for k, v in SPATIAL_KEYWORDS.items() if re.search(rf"\b{k}\b", norm))
    parts = tuple(p for p in PART_KEYWORDS if re.search(rf"\b{re.escape(p)}\b", norm))
    if spatial and parts:
        region_type = "compositional"
    elif spatial:
        region_type = "spatial"
    elif parts:
        region_type = "part"
    else:
        region_type = "semantic"
    return ParsedOption(key=key, text=text, region_type=region_type, spatial_terms=spatial, part_terms=parts)


def parse_options(options: dict[str, str]) -> list[ParsedOption]:
    return [parse_option(k, options[k]) for k in sorted(options)]


def build_option_brief(options: dict[str, str]) -> str:
    rows = []
    for parsed in parse_options(options):
        rows.append(
            f"{parsed.key}: {parsed.text} "
            f"(type={parsed.region_type}, spatial={list(parsed.spatial_terms)}, parts={list(parsed.part_terms)})"
        )
    return "\n".join(rows)

