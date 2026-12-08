from __future__ import annotations

from typing import Any

from .evidence_aggregator import aggregate_answer
from .json_validator import extract_answer_fallback, validate_response


def _answer_candidates(text: Any, valid_options: set[str]) -> list[str]:
    candidates: list[str] = []
    for char in str(text).upper():
        if char in valid_options and char not in candidates:
            candidates.append(char)
    return candidates


def _tie_break_with_model_candidates(
    aggregate_pred: str | None,
    model_answer: Any,
    option_scores: dict[str, float],
    valid_options: set[str],
) -> str | None:
    candidates = _answer_candidates(model_answer, valid_options)
    if not candidates:
        return aggregate_pred
    best_score = max(option_scores.values()) if option_scores else 0.0
    for candidate in candidates:
        if option_scores.get(candidate, 0.0) >= best_score - 1e-6:
            return candidate
    return aggregate_pred or candidates[0]


def choose_final_answer(raw_text: str, valid_options: set[str]) -> dict[str, Any]:
    validation = validate_response(raw_text, valid_options)
    if validation.data:
        aggregate_pred, option_scores = aggregate_answer(validation.data, valid_options)
        model_pred = validation.data.get("final_answer")
        final = _tie_break_with_model_candidates(aggregate_pred, model_pred, option_scores, valid_options)
        if final not in valid_options:
            final = aggregate_pred if aggregate_pred in valid_options else extract_answer_fallback(raw_text, valid_options)
        return {
            "final_answer": final,
            "model_answer": model_pred,
            "aggregate_answer": aggregate_pred,
            "option_scores": option_scores,
            "evidence_valid": validation.valid,
            "validation_errors": validation.errors,
            "evidence": validation.data,
        }

    fallback = extract_answer_fallback(raw_text, valid_options)
    return {
        "final_answer": fallback,
        "model_answer": fallback,
        "aggregate_answer": None,
        "option_scores": {opt: 0.0 for opt in valid_options},
        "evidence_valid": False,
        "validation_errors": validation.errors,
        "evidence": None,
    }
