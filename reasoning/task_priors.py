from __future__ import annotations

import json
import re
from typing import Any


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if not text:
        return {}
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}
    return {}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _evidence_text(raw_response: str) -> str:
    """Use observed evidence only; ignore normal_reference abnormal_cues."""
    data = _extract_json(raw_response)
    parts: list[str] = []
    for row in data.get("region_inspection") or []:
        if isinstance(row, dict):
            parts.extend([str(row.get("abnormal_type", "")), str(row.get("reason", ""))])
    for row in data.get("option_verification") or []:
        if isinstance(row, dict) and str(row.get("direct_visible_evidence", "")).lower() == "yes":
            parts.append(str(row.get("reason", "")))
    return _norm(" ".join(parts))


def _option_with_phrase(options: dict[str, str], phrases: list[str]) -> str | None:
    matches = [k for k, v in options.items() if any(phrase in v.lower() for phrase in phrases)]
    return matches[0] if len(matches) == 1 else None


def _apply_all_of_above_prior(
    *,
    question: str,
    options: dict[str, str],
    raw_response: str,
) -> tuple[str | None, dict[str, Any]]:
    all_key = _option_with_phrase(options, ["all of the above"])
    if not all_key:
        return None, {}

    q = question.lower()
    broad_question = any(
        phrase in q
        for phrase in (
            "subcomponents",
            "main elements",
            "information",
            "provided on the label",
            "effect",
            "potential effect",
        )
    )
    if not broad_question:
        return None, {}

    raw = raw_response.lower()
    hits: list[str] = []
    for key, value in options.items():
        if key == all_key:
            continue
        words = [
            word
            for word in re.findall(r"[a-z]{4,}", value.lower())
            if word not in {"with", "that", "this", "above", "from", "there"}
        ]
        if any(word in raw for word in words):
            hits.append(key)

    if len(hits) >= 2:
        return all_key, {"reason": "multiple option components/effects are supported", "matched_options": hits}
    return None, {}


def _apply_defect_subtype_prior(
    *,
    dataset: str,
    category: str,
    task_type: str,
    options: dict[str, str],
    raw_response: str,
) -> tuple[str | None, dict[str, Any]]:
    if task_type != "Defect Classification":
        return None, {}

    evidence = _evidence_text(raw_response)
    opts = {k: v.lower() for k, v in options.items()}

    def choose(match_words: list[str], option_phrases: list[str], label: str) -> tuple[str | None, dict[str, Any]]:
        if not any(word in evidence for word in match_words):
            return None, {}
        matches = [key for key, value in opts.items() if any(phrase in value for phrase in option_phrases)]
        if len(matches) == 1:
            return matches[0], {"reason": label, "evidence": evidence[:240]}
        return None, {}

    if "pcb" in category.lower():
        pred, meta = choose(
            ["discoloration", "darkened", "thermal", "heat", "melt"],
            ["melt"],
            "pcb discoloration/thermal cue maps to melt subtype",
        )
        if pred:
            return pred, meta

    pred, meta = choose(
        ["missing chunk", "missing chunks", "missing piece", "broken edge", "chipped"],
        ["chip"],
        "missing chunk or broken edge maps to chip subtype",
    )
    if pred:
        return pred, meta

    pred, meta = choose(
        ["bent pin", "broken head", "broken metal", "deformation", "deformed", "bent or broken", "bent"],
        ["structural", "deformation", "structural discrepancy"],
        "bent/deformed physical cue maps to structural subtype",
    )
    if pred:
        return pred, meta

    if dataset == "MVTec-LOCO":
        pred, meta = choose(
            ["count mismatch", "extra", "missing parts", "missing component", "normal has", "query image has"],
            ["packaging or sorting", "sorting error"],
            "count mismatch in LOCO bag-like product maps to packaging/sorting subtype",
        )
        if pred:
            return pred, meta

    # Conservative color rule: do not override shape/structure evidence.
    if not any(word in evidence for word in ["bent", "broken", "missing chunk", "deformation", "deformed", "chip"]):
        pred, meta = choose(
            ["brownish", "discoloration", "color variation", "color difference", "stain"],
            ["discoloration", "color variation", "color difference"],
            "visible color cue maps to color/discoloration subtype",
        )
        if pred:
            return pred, meta

    return None, {}


def apply_task_priors(
    fusion: dict[str, Any],
    *,
    dataset: str,
    category: str,
    task_type: str,
    question: str,
    options: dict[str, str],
    raw_response: str,
) -> dict[str, Any]:
    """Apply conservative task-specific priors after model evidence aggregation."""
    for name, fn in (
        (
            "all_of_above",
            lambda: _apply_all_of_above_prior(question=question, options=options, raw_response=raw_response),
        ),
        (
            "defect_subtype",
            lambda: _apply_defect_subtype_prior(
                dataset=dataset,
                category=category,
                task_type=task_type,
                options=options,
                raw_response=raw_response,
            ),
        ),
    ):
        pred, meta = fn()
        if pred and pred != fusion.get("final_answer"):
            fusion = dict(fusion)
            fusion["task_prior_answer"] = pred
            fusion["task_prior_name"] = name
            fusion["task_prior_meta"] = meta
            fusion["final_answer"] = pred
    return fusion

