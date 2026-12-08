from __future__ import annotations

from typing import Any

from .schema import YES_NO_WEIGHT


def aggregate_answer(evidence: dict[str, Any], valid_options: set[str]) -> tuple[str | None, dict[str, float]]:
    """Compute a final answer from option-level structured evidence."""
    scores = {opt: 0.0 for opt in valid_options}
    rows = evidence.get("option_verification") or []
    if not isinstance(rows, list):
        return None, scores

    for row in rows:
        if not isinstance(row, dict):
            continue
        opt = str(row.get("option", "")).strip().upper()
        if opt not in scores:
            continue
        score = float(row.get("evidence_score", 0.0) or 0.0)
        direct = YES_NO_WEIGHT.get(str(row.get("direct_visible_evidence", "")).lower(), 0.1)
        contradiction = str(row.get("contradiction", "")).lower()
        contradiction_penalty = 0.35 if contradiction == "yes" else 0.1 if contradiction == "uncertain" else 0.0
        support_bonus = min(0.15, 0.03 * len(row.get("supporting_regions") or []))
        scores[opt] = max(0.0, min(1.0, 0.70 * score + 0.25 * direct + support_bonus - contradiction_penalty))

    best = max(scores, key=lambda k: scores[k]) if scores else None
    if best is None:
        return None, scores

    # If all option evidence is empty, keep model final_answer as fallback later.
    if scores[best] <= 0.05:
        return None, scores
    return best, scores

