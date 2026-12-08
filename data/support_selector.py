from __future__ import annotations

import random
from pathlib import Path

from .mmad_loader import MMADQuestion


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = item.replace("\\", "/")
        if norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    return out


def select_support_images(
    sample: MMADQuestion,
    mmad_root: str | Path,
    num_shots: int = 1,
    mode: str = "mixed",
    seed: int = 42,
) -> list[Path]:
    """Select normal support images from MMAD template lists."""
    root = Path(mmad_root)
    mode = mode.lower()
    if mode not in {"similar", "random", "mixed"}:
        raise ValueError(f"Unsupported support mode: {mode}")

    candidates: list[str]
    if mode == "similar":
        candidates = list(sample.similar_templates)
    elif mode == "random":
        candidates = list(sample.random_templates)
    else:
        candidates = list(sample.similar_templates) + list(sample.random_templates)

    candidates = _dedupe_keep_order(candidates)
    rng = random.Random(f"{seed}:{sample.sample_id}:{mode}")
    if mode == "mixed":
        similar = list(sample.similar_templates)
        randoms = list(sample.random_templates)
        chosen: list[str] = []
        if similar:
            chosen.append(similar[0])
        rest = _dedupe_keep_order(similar[1:] + randoms)
        rng.shuffle(rest)
        chosen.extend(rest)
    else:
        chosen = list(candidates)
        if mode == "random":
            rng.shuffle(chosen)

    selected = [root / rel for rel in _dedupe_keep_order(chosen)[: max(0, num_shots)]]
    return [p for p in selected if p.exists()]

