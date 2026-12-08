from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class MMADQuestion:
    """One MMAD multiple-choice question attached to one image."""

    sample_id: str
    image_rel_path: str
    image_path: Path
    dataset: str
    category: str
    defect_name: str
    task_type: str
    question_index: int
    question: str
    options: dict[str, str]
    answer: str
    annotation: Any
    similar_templates: tuple[str, ...]
    random_templates: tuple[str, ...]
    mask_rel_path: str | None = None
    mask_path: Path | None = None


def load_domain_knowledge(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_image_key(image_key: str) -> tuple[str, str, str]:
    """Return dataset, category, defect-like name from an MMAD image key."""
    parts = image_key.replace("\\", "/").split("/")
    dataset = parts[0] if parts else "unknown"
    category = parts[1] if len(parts) > 1 else "unknown"
    defect_name = "unknown"
    if "image" in parts:
        idx = parts.index("image")
        if idx + 1 < len(parts):
            defect_name = parts[idx + 1]
    elif len(parts) > 3:
        defect_name = parts[-2]
    return dataset, category, defect_name


def load_mmad_questions(
    mmad_root: str | Path,
    mmad_json: str | Path | None = None,
) -> list[MMADQuestion]:
    root = Path(mmad_root)
    json_path = Path(mmad_json) if mmad_json else root / "mmad.json"
    with json_path.open("r", encoding="utf-8") as f:
        raw: dict[str, dict[str, Any]] = json.load(f)

    questions: list[MMADQuestion] = []
    for image_key, item in raw.items():
        dataset, category, defect_name = parse_image_key(image_key)
        raw_image_rel = item.get("image_path") or image_key
        image_rel = raw_image_rel if (root / raw_image_rel).exists() else image_key
        mask_rel = item.get("mask_path")
        conversations = item.get("conversation") or []
        similar = tuple(item.get("similar_templates") or ())
        random = tuple(item.get("random_templates") or ())
        for idx, conv in enumerate(conversations):
            options = {str(k).upper(): str(v) for k, v in (conv.get("Options") or {}).items()}
            answer = str(conv.get("Answer", "")).strip().upper()
            if not options or not answer:
                continue
            sample_id = f"{len(questions):08d}_{idx:02d}"
            questions.append(
                MMADQuestion(
                    sample_id=sample_id,
                    image_rel_path=image_rel,
                    image_path=root / image_rel,
                    dataset=dataset,
                    category=category,
                    defect_name=defect_name,
                    task_type=str(conv.get("type", "Unknown")),
                    question_index=idx,
                    question=str(conv.get("Question", "")),
                    options=options,
                    answer=answer,
                    annotation=conv.get("annotation"),
                    similar_templates=similar,
                    random_templates=random,
                    mask_rel_path=mask_rel,
                    mask_path=(root / mask_rel) if mask_rel else None,
                )
            )
    return questions


def filter_questions(
    questions: Iterable[MMADQuestion],
    datasets: set[str] | None = None,
    tasks: set[str] | None = None,
    categories: set[str] | None = None,
) -> list[MMADQuestion]:
    out: list[MMADQuestion] = []
    for q in questions:
        if datasets and q.dataset not in datasets:
            continue
        if tasks and q.task_type not in tasks:
            continue
        if categories and q.category not in categories:
            continue
        out.append(q)
    return out
