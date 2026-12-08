from __future__ import annotations

import json
import re
from typing import Any


_GRID_TAGS = {
    "G3-01": {"top_left", "top", "left", "corner"},
    "G3-02": {"top_center", "top", "center"},
    "G3-03": {"top_right", "top", "right", "corner"},
    "G3-04": {"center_left", "middle", "center", "left"},
    "G3-05": {"center", "middle"},
    "G3-06": {"center_right", "middle", "center", "right"},
    "G3-07": {"bottom_left", "bottom", "left", "corner"},
    "G3-08": {"bottom_center", "bottom", "center"},
    "G3-09": {"bottom_right", "bottom", "right", "corner"},
}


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


def _find_windows(raw: str, marker_pattern: str, stop_pattern: str | None = None) -> list[str]:
    matches = list(re.finditer(marker_pattern, raw, flags=re.IGNORECASE))
    windows: list[str] = []
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        if stop_pattern:
            stop = re.search(stop_pattern, raw[match.start() : end], flags=re.IGNORECASE | re.DOTALL)
            if stop:
                end = match.start() + stop.start()
        windows.append(raw[match.start() : end])
    return windows


def _quoted_field(text: str, field: str) -> str:
    match = re.search(rf'"{re.escape(field)}"\s*:\s*"([^"]*)"', text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else ""


def _regions_from_text(raw: str) -> list[dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    for window in _find_windows(raw, r'"region_id"\s*:'):
        rid = _quoted_field(window, "region_id").upper()
        if not rid:
            continue
        body = _norm(window)
        positive = any(word in body for word in ("visible abnormality yes", "evidence strength strong", "evidence strength medium", "support comparison inconsistent"))
        if rid == "FULL" or rid == "full":
            positive = positive and any(word in body for word in ("abnormal", "defect", "inconsistent", "missing", "deform", "different", "misalign"))
        if positive:
            regions.append(
                {
                    "region_id": "full" if rid == "FULL" else rid,
                    "text": " ".join(
                        part
                        for part in (
                            _quoted_field(window, "abnormal_type"),
                            _quoted_field(window, "reason"),
                        )
                        if part
                    ),
                    "strength": _quoted_field(window, "evidence_strength").lower(),
                }
            )
    return regions


def _options_from_text(raw: str) -> list[dict[str, Any]]:
    tail = raw.split('"option_verification"', 1)[-1]
    out: list[dict[str, Any]] = []
    for window in _find_windows(tail, r'"option"\s*:'):
        option = _quoted_field(window, "option").upper()
        if not option:
            continue
        body = _norm(window)
        direct = _quoted_field(window, "direct_visible_evidence").lower()
        contradiction = _quoted_field(window, "contradiction").lower()
        score_match = re.search(r'"evidence_score"\s*:\s*([0-9.]+)', window, flags=re.IGNORECASE)
        evidence_score = float(score_match.group(1)) if score_match else 0.0
        positive = direct == "yes" or evidence_score >= 0.65
        negative = direct == "no" or contradiction == "yes"
        regions = re.findall(r'"(G[35]-\d{2}|full)"', window, flags=re.IGNORECASE)
        out.append(
            {
                "option": option,
                "positive": positive,
                "negative": negative,
                "text": _quoted_field(window, "reason"),
                "regions": [r.upper() if r.lower() != "full" else "full" for r in regions],
                "body": body,
            }
        )
    return out


def _extract_evidence(raw_response: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    data = _extract_json(raw_response)
    regions: list[dict[str, Any]] = []
    options: list[dict[str, Any]] = []
    if data:
        for row in data.get("region_inspection") or []:
            if not isinstance(row, dict):
                continue
            body = _norm(" ".join(str(row.get(k, "")) for k in ("visible_abnormality", "evidence_strength", "support_comparison", "abnormal_type", "reason")))
            positive = any(word in body for word in ("yes", "strong", "medium", "inconsistent"))
            if positive:
                rid = str(row.get("region_id") or "uncertain")
                regions.append(
                    {
                        "region_id": rid.upper() if rid.lower() != "full" else "full",
                        "text": " ".join(str(row.get(k, "")) for k in ("abnormal_type", "reason")),
                        "strength": str(row.get("evidence_strength", "")).lower(),
                    }
                )
        for row in data.get("option_verification") or []:
            if not isinstance(row, dict):
                continue
            option = str(row.get("option") or "").upper()
            if not option:
                continue
            direct = str(row.get("direct_visible_evidence", "")).lower()
            contradiction = str(row.get("contradiction", "")).lower()
            try:
                evidence_score = float(row.get("evidence_score", 0.0))
            except (TypeError, ValueError):
                evidence_score = 0.0
            options.append(
                {
                    "option": option,
                    "positive": direct == "yes" or evidence_score >= 0.65,
                    "negative": direct == "no" or contradiction == "yes",
                    "text": str(row.get("reason", "")),
                    "regions": [str(r).upper() if str(r).lower() != "full" else "full" for r in (row.get("supporting_regions") or [])],
                    "body": _norm(str(row.get("reason", ""))),
                }
            )
    if not regions:
        regions = _regions_from_text(raw_response)
    if not options:
        options = _options_from_text(raw_response)
    evidence_text = _norm(
        " ".join([str(r.get("text", "")) for r in regions] + [str(o.get("text", "")) for o in options if o.get("positive")])
    )
    return regions, options, evidence_text


def _option_tags(text: str) -> set[str]:
    t = _norm(text)
    tags: set[str] = set()
    phrase_tags = {
        "top left": "top_left",
        "top right": "top_right",
        "bottom left": "bottom_left",
        "bottom right": "bottom_right",
        "top center": "top_center",
        "bottom center": "bottom_center",
        "center left": "center_left",
        "center right": "center_right",
    }
    for phrase, tag in phrase_tags.items():
        if phrase in t:
            tags.update(tag.split("_"))
            tags.add(tag)
    for word in ("top", "bottom", "left", "right", "center", "middle", "corner", "corners"):
        if re.search(rf"\b{word}\b", t):
            tags.add("corner" if word == "corners" else word)
    if "middle" in tags:
        tags.add("center")
    if any(word in t for word in ("all over", "entire", "throughout", "scattered", "distributed", "across")):
        tags.add("entire")
    if "label" in t:
        tags.add("label")
    if any(word in t for word in ("cap", "cork")):
        tags.add("cap")
    if "neck" in t:
        tags.add("neck")
    if any(word in t for word in ("bottle", "body", "inside", "liquid", "juice")) and "cap" not in tags and "label" not in tags:
        tags.add("body")
    if any(word in t for word in ("cable", "wire", "connector", "grid")):
        tags.add("cable")
    if any(word in t for word in ("fruit", "banana", "peach", "orange", "granola")):
        tags.add("food")
    return tags


def _region_match_score(option_tags: set[str], region_id: str) -> float:
    tags = _GRID_TAGS.get(region_id.upper(), set())
    if not tags:
        return 0.0
    score = 0.0
    for exact in ("top_left", "top_right", "bottom_left", "bottom_right", "top_center", "bottom_center", "center_left", "center_right"):
        if exact in option_tags and exact in tags:
            score += 4.0
    if "center" in option_tags and "center" in tags:
        score += 1.8
    if "top" in option_tags and "top" in tags:
        score += 1.4
    if "bottom" in option_tags and "bottom" in tags:
        score += 1.4
    if "left" in option_tags and "left" in tags:
        score += 1.1
    if "right" in option_tags and "right" in tags:
        score += 1.1
    if "corner" in option_tags and "corner" in tags:
        score += 0.8
    return score


def _semantic_score(
    option_text: str,
    option_tags: set[str],
    evidence_text: str,
    *,
    category: str,
    defect_name: str,
) -> float:
    opt = _norm(option_text)
    category_l = category.lower()
    defect_l = defect_name.lower()
    score = 0.0

    if category_l == "juice_bottle":
        neck_deformation = any(
            word in evidence_text
            for word in ("neck", "bent neck", "deformed", "deformation", "top of bottle")
        )
        if neck_deformation:
            if "top" in option_tags or "neck" in option_tags:
                score += 6.0
            if "cap" in option_tags and not any(word in evidence_text for word in ("cap", "cork")):
                score -= 0.8
        logical_content = any(
            phrase in evidence_text
            for phrase in (
                "liquid",
                "juice",
                "fill level",
                "fruit",
                "banana",
                "cherry",
                "wrong color",
                "white liquid",
                "red liquid",
                "clear liquid",
                "content",
            )
        )
        if logical_content and "logical" in defect_l:
            if "center" in option_tags or "body" in option_tags or "inside" in opt:
                score += 5.5
            if "label" in option_tags and not any(
                word in evidence_text for word in ("tear", "peel", "sticker", "misaligned", "damaged")
            ):
                score -= 1.2
        label_physical = any(
            word in evidence_text
            for word in ("label", "sticker", "text", "upside", "inverted", "misaligned", "peel", "tear")
        )
        if label_physical and "label" in option_tags and not logical_content:
            score += 3.0

    if category_l == "splicing_connectors":
        cable_global = any(
            word in evidence_text
            for word in ("cable", "wire", "connector", "misalign", "misaligned", "routing", "color")
        )
        if cable_global:
            if "entire" in option_tags and (
                "cable" in option_tags or "grid" in opt or "distributed" in opt or "across" in opt
            ):
                score += 8.0
            elif "center" in option_tags:
                score += 1.2

    if category_l == "breakfast_box":
        if "fruit" in evidence_text and any(word in opt for word in ("fruit", "orange", "peach", "banana")):
            score += 2.5
        if "granola" in evidence_text and "granola" in opt:
            score += 2.5

    if any(word in evidence_text for word in ("all over", "entire", "throughout", "distributed", "scattered")) and "entire" in option_tags:
        score += 4.0
    if "entire" in option_tags and any(word in opt for word in ("all over", "entire", "throughout", "across", "distributed")):
        score += 0.5
    return score


def _score_option(
    key: str,
    text: str,
    *,
    regions: list[dict[str, Any]],
    option_rows: list[dict[str, Any]],
    evidence_text: str,
    category: str,
    defect_name: str,
) -> float:
    tags = _option_tags(text)
    score = _semantic_score(
        text,
        tags,
        evidence_text,
        category=category,
        defect_name=defect_name,
    )
    distinct_grid_regions = {
        str(region.get("region_id", "")).upper()
        for region in regions
        if str(region.get("region_id", "")).upper() in _GRID_TAGS
    }
    if "entire" in tags:
        if len(distinct_grid_regions) >= 3:
            score += 4.0
        elif len(distinct_grid_regions) == 2:
            score += 2.0
    for region in regions:
        rid = str(region.get("region_id", ""))
        weight = 1.15 if str(region.get("strength", "")).lower() == "strong" else 1.0
        score += _region_match_score(tags, rid) * weight

    for row in option_rows:
        if row.get("option") != key:
            continue
        row_regions = [str(r) for r in row.get("regions") or []]
        for rid in row_regions:
            score += _region_match_score(tags, rid) * 0.8
        row_text = _norm(str(row.get("text", "")))
        score += _semantic_score(
            text,
            tags,
            row_text,
            category=category,
            defect_name=defect_name,
        ) * 0.5
        if row.get("positive"):
            score += 0.7
        if row.get("negative"):
            score -= 0.25
    return round(score, 4)


def apply_option_region_matching(
    fusion: dict[str, Any],
    *,
    dataset: str,
    category: str,
    defect_name: str,
    task_type: str,
    options: dict[str, str],
    raw_response: str,
) -> dict[str, Any]:
    """Match localization options against observed crop/part evidence."""
    if dataset != "MVTec-LOCO" or task_type != "Defect Localization" or not options:
        return fusion

    regions, option_rows, evidence_text = _extract_evidence(raw_response)
    if not regions and not evidence_text:
        return fusion

    scores = {
        key: _score_option(
            key,
            value,
            regions=regions,
            option_rows=option_rows,
            evidence_text=evidence_text,
            category=category,
            defect_name=defect_name,
        )
        for key, value in options.items()
    }
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    if not ranked:
        return fusion

    best, best_score = ranked[0]
    current = fusion.get("final_answer")
    current_score = scores.get(str(current), 0.0)
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin_over_current = best_score - current_score
    margin_over_second = best_score - second_score
    should_override = (
        best != current
        and best_score >= 3.5
        and (margin_over_current >= 1.4 or not fusion.get("evidence_valid"))
        and margin_over_second >= 0.4
    )

    out = dict(fusion)
    out["option_region_answer"] = best if should_override else current
    out["option_region_scores"] = scores
    out["option_region_meta"] = {
        "input_answer": current,
        "output_answer": best if should_override else current,
        "regions": regions,
        "positive_options": [row for row in option_rows if row.get("positive")],
        "evidence_text": evidence_text[:400],
        "best_score": best_score,
        "current_score": current_score,
        "margin_over_current": round(margin_over_current, 4),
        "margin_over_second": round(margin_over_second, 4),
        "overrode": should_override,
    }
    if should_override:
        out["final_answer"] = best
    return out
