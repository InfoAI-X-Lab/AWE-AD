from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .schema import REQUIRED_TOP_LEVEL_KEYS


@dataclass
class ValidationResult:
    valid: bool
    data: dict[str, Any] | None
    errors: list[str]


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    candidate = text[start : end + 1]
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def validate_response(text: str, valid_options: set[str]) -> ValidationResult:
    errors: list[str] = []
    data = extract_json_object(text)
    if data is None:
        return ValidationResult(False, None, ["response is not valid JSON"])

    missing = REQUIRED_TOP_LEVEL_KEYS - set(data)
    if missing:
        errors.append(f"missing top-level keys: {sorted(missing)}")

    final_answer = str(data.get("final_answer", "")).strip().upper()
    if final_answer not in valid_options:
        errors.append(f"final_answer must be one of {sorted(valid_options)}, got {final_answer!r}")
    else:
        data["final_answer"] = final_answer

    option_rows = data.get("option_verification")
    if not isinstance(option_rows, list):
        errors.append("option_verification must be a list")
    else:
        seen: set[str] = set()
        for i, row in enumerate(option_rows):
            if not isinstance(row, dict):
                errors.append(f"option_verification[{i}] is not an object")
                continue
            opt = str(row.get("option", "")).strip().upper()
            if opt in valid_options:
                row["option"] = opt
                seen.add(opt)
            try:
                score = float(row.get("evidence_score", 0.0))
            except (TypeError, ValueError):
                score = 0.0
                errors.append(f"option_verification[{i}].evidence_score is not numeric")
            row["evidence_score"] = max(0.0, min(1.0, score))
        missing_options = valid_options - seen
        if missing_options:
            errors.append(f"missing option verification rows: {sorted(missing_options)}")

    region_rows = data.get("region_inspection")
    if not isinstance(region_rows, list):
        errors.append("region_inspection must be a list")

    try:
        data["confidence"] = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        data["confidence"] = 0.0
        errors.append("confidence is not numeric")

    return ValidationResult(valid=not errors, data=data, errors=errors)


def extract_answer_fallback(text: str, valid_options: set[str]) -> str | None:
    data = extract_json_object(text)
    if data:
        ans = str(data.get("final_answer", "")).strip().upper()
        if ans in valid_options:
            return ans

    tail = text[-3000:]
    patterns = [
        r"final[_\s-]*answer\s*[\"']?\s*:?\s*[\"']?\s*([A-Z])\b",
        r"final\s+answer\s+(?:is|should\s+be|would\s+be)\s*(?:option\s*)?([A-Z])\b",
        r"\banswer\s*(?:is|:)\s*(?:option\s*)?([A-Z])\b",
        r"\bchoose\s*(?:option\s*)?([A-Z])\b",
        r"\bselect\s*(?:option\s*)?([A-Z])\b",
    ]
    for pattern in patterns:
        matches = [match.group(1).upper() for match in re.finditer(pattern, tail, flags=re.IGNORECASE)]
        matches = [ans for ans in matches if ans in valid_options]
        if matches:
            return matches[-1]
    return None
