from __future__ import annotations

REQUIRED_TOP_LEVEL_KEYS = {
    "normal_reference",
    "region_inspection",
    "option_verification",
    "final_answer",
    "confidence",
}

EVIDENCE_STRENGTH_WEIGHT = {
    "strong": 1.0,
    "medium": 0.65,
    "weak": 0.35,
    "none": 0.0,
    "uncertain": 0.15,
}

YES_NO_WEIGHT = {
    "yes": 1.0,
    "no": 0.0,
    "uncertain": 0.25,
}

