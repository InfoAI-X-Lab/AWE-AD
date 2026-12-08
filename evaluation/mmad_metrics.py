from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


MMAD_CAPABILITY_ORDER = [
    "Anomaly Detection",
    "Defect Classification",
    "Defect Localization",
    "Defect Description",
    "Defect Analysis",
    "Object Classification",
    "Object Analysis",
]

MMAD_TASK_TO_CAPABILITY = {
    "Anomaly Detection": "Anomaly Detection",
    "Defect Classification": "Defect Classification",
    "Defect Localization": "Defect Localization",
    "Defect Description": "Defect Description",
    "Defect Analysis": "Defect Analysis",
    "Object Classification": "Object Classification",
    "Object Analysis": "Object Analysis",
    "Object Details": "Object Analysis",
    "Object Structure": "Object Analysis",
}


def update_counts(counts: dict[str, dict[str, int]], key: str, correct: bool) -> None:
    row = counts.setdefault(key, {"total": 0, "correct": 0})
    row["total"] += 1
    row["correct"] += int(bool(correct))


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_dataset: dict[str, dict[str, int]] = {}
    by_task: dict[str, dict[str, int]] = {}
    by_dataset_task: dict[str, dict[str, int]] = {}
    total = 0
    correct = 0
    for row in rows:
        pred = str(row.get("pred", "")).upper()
        answer = str(row.get("answer", "")).upper()
        ok = bool(pred and pred == answer)
        total += 1
        correct += int(ok)
        update_counts(by_dataset, str(row.get("dataset", "unknown")), ok)
        update_counts(by_task, str(row.get("task_type", "unknown")), ok)
        update_counts(by_dataset_task, f"{row.get('dataset', 'unknown')}::{row.get('task_type', 'unknown')}", ok)
    by_dataset_metrics = _with_accuracy(by_dataset)
    by_task_metrics = _with_accuracy(by_task)
    by_dataset_task_metrics = _with_accuracy(by_dataset_task)
    capability_metrics = _seven_capability_metrics(rows)
    macro_task_accuracy = (
        sum(float(values["accuracy"]) for values in by_task_metrics.values()) / len(by_task_metrics)
        if by_task_metrics
        else 0.0
    )
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "macro_task_accuracy": macro_task_accuracy,
        "by_dataset": by_dataset_metrics,
        "by_task": by_task_metrics,
        "by_dataset_task": by_dataset_task_metrics,
        **capability_metrics,
        "decision_diagnostics": _decision_diagnostics(rows),
    }


def _is_normal_sample(row: dict[str, Any]) -> bool:
    image_path = str(row.get("image_rel_path") or row.get("image") or "").replace("\\", "/").lower()
    defect_name = str(row.get("defect_name") or "").strip().lower()
    return defect_name == "good" or "/good/" in f"/{image_path.strip('/')}/"


def _seven_capability_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    dataset_capability: dict[tuple[str, str], dict[str, int]] = {}
    for row in rows:
        task = str(row.get("task_type", "unknown"))
        capability = MMAD_TASK_TO_CAPABILITY.get(task)
        if capability is None:
            continue
        dataset = str(row.get("dataset", "unknown"))
        key = (dataset, capability)
        stats = dataset_capability.setdefault(
            key,
            {
                "total": 0,
                "correct": 0,
                "normal_total": 0,
                "normal_correct": 0,
                "abnormal_total": 0,
                "abnormal_correct": 0,
            },
        )
        pred = str(row.get("pred", "")).upper()
        answer = str(row.get("answer", "")).upper()
        correct = bool(pred and pred == answer)
        stats["total"] += 1
        stats["correct"] += int(correct)
        if capability == "Anomaly Detection":
            split = "normal" if _is_normal_sample(row) else "abnormal"
            stats[f"{split}_total"] += 1
            stats[f"{split}_correct"] += int(correct)

    by_dataset_capability: dict[str, dict[str, float | int]] = {}
    for (dataset, capability), stats in sorted(dataset_capability.items()):
        total = stats["total"]
        correct = stats["correct"]
        metric: dict[str, float | int] = {
            "total": total,
            "correct": correct,
            "raw_accuracy": correct / total if total else 0.0,
        }
        if capability == "Anomaly Detection":
            normal_total = stats["normal_total"]
            abnormal_total = stats["abnormal_total"]
            normal_accuracy = stats["normal_correct"] / normal_total if normal_total else 0.0
            abnormal_accuracy = stats["abnormal_correct"] / abnormal_total if abnormal_total else 0.0
            metric.update(
                {
                    "normal_total": normal_total,
                    "normal_correct": stats["normal_correct"],
                    "normal_accuracy": normal_accuracy,
                    "abnormal_total": abnormal_total,
                    "abnormal_correct": stats["abnormal_correct"],
                    "abnormal_accuracy": abnormal_accuracy,
                    "accuracy": (normal_accuracy + abnormal_accuracy) / 2,
                }
            )
        else:
            metric["accuracy"] = metric["raw_accuracy"]
        by_dataset_capability[f"{dataset}::{capability}"] = metric

    by_capability: dict[str, dict[str, float | int]] = {}
    for capability in MMAD_CAPABILITY_ORDER:
        matching = [
            values
            for key, values in by_dataset_capability.items()
            if key.endswith(f"::{capability}")
        ]
        if not matching:
            continue
        total = sum(int(values["total"]) for values in matching)
        correct = sum(int(values["correct"]) for values in matching)
        by_capability[capability] = {
            "total": total,
            "correct": correct,
            "raw_accuracy": correct / total if total else 0.0,
            "accuracy": sum(float(values["accuracy"]) for values in matching) / len(matching),
        }

    macro_capability_accuracy = (
        sum(float(values["accuracy"]) for values in by_capability.values()) / len(by_capability)
        if by_capability
        else 0.0
    )
    return {
        "by_capability": by_capability,
        "by_dataset_capability": by_dataset_capability,
        "macro_capability_accuracy": macro_capability_accuracy,
    }


def _decision_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    evidence_valid = sum(bool(row.get("evidence_valid")) for row in rows)
    binder_changed = 0
    rematch_applicable = 0
    rematch_evaluated = 0
    rematch_overrides = 0
    rematch_corrected = 0
    rematch_harmed = 0

    for row in rows:
        model_answer = str(row.get("model_answer") or "").upper()
        aggregate_answer = str(row.get("aggregate_answer") or "").upper()
        flags = row.get("ablation_flags") if isinstance(row.get("ablation_flags"), dict) else {}
        binder_enabled = flags.get("use_binder", True)
        if binder_enabled and model_answer and aggregate_answer and model_answer != aggregate_answer:
            binder_changed += 1

        if row.get("dataset") == "MVTec-LOCO" and row.get("task_type") == "Defect Localization":
            rematch_applicable += 1
        meta = row.get("option_region_meta")
        if not isinstance(meta, dict):
            continue
        rematch_evaluated += 1
        if not meta.get("overrode"):
            continue
        rematch_overrides += 1
        before = str(meta.get("input_answer") or "").upper()
        after = str(meta.get("output_answer") or row.get("pred") or "").upper()
        answer = str(row.get("answer") or "").upper()
        if before != answer and after == answer:
            rematch_corrected += 1
        elif before == answer and after != answer:
            rematch_harmed += 1

    return {
        "evidence_valid": evidence_valid,
        "evidence_valid_rate": evidence_valid / total if total else 0.0,
        "binder_changed": binder_changed,
        "binder_changed_rate": binder_changed / total if total else 0.0,
        "rematch_applicable": rematch_applicable,
        "rematch_evaluated": rematch_evaluated,
        "rematch_overrides": rematch_overrides,
        "rematch_override_rate": rematch_overrides / rematch_evaluated if rematch_evaluated else 0.0,
        "rematch_corrected": rematch_corrected,
        "rematch_harmed": rematch_harmed,
        "rematch_net_corrections": rematch_corrected - rematch_harmed,
    }


def _with_accuracy(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, float | int]]:
    out: dict[str, dict[str, float | int]] = {}
    for key, row in sorted(counts.items()):
        total = row["total"]
        correct = row["correct"]
        out[key] = {"total": total, "correct": correct, "accuracy": correct / total if total else 0.0}
    return out


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
