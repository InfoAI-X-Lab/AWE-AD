from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.mmad_metrics import summarize_rows
from data.mmad_loader import load_domain_knowledge
from reasoning.answer_fusion import choose_final_answer
from reasoning.context_tiebreak import apply_domain_tiebreak
from reasoning.option_region_matching import apply_option_region_matching
from reasoning.task_priors import apply_task_priors


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute final answers from saved raw_response fields.")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--domain-knowledge", default=r"data/MMAD/domain_knowledge.json")
    args = parser.parse_args()
    domain_knowledge = load_domain_knowledge(args.domain_knowledge)

    rows = []
    with Path(args.input_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            valid_options = set(row.get("options") or {})
            fusion = choose_final_answer(row.get("raw_response") or "", valid_options)
            fusion = apply_domain_tiebreak(
                fusion,
                dataset=row.get("dataset", ""),
                category=row.get("category", ""),
                task_type=row.get("task_type", ""),
                question=row.get("question", ""),
                options=row.get("options") or {},
                domain_knowledge=domain_knowledge,
            )
            fusion = apply_task_priors(
                fusion,
                dataset=row.get("dataset", ""),
                category=row.get("category", ""),
                task_type=row.get("task_type", ""),
                question=row.get("question", ""),
                options=row.get("options") or {},
                raw_response=row.get("raw_response") or "",
            )
            fusion = apply_option_region_matching(
                fusion,
                dataset=row.get("dataset", ""),
                category=row.get("category", ""),
                defect_name=row.get("defect_name", ""),
                task_type=row.get("task_type", ""),
                options=row.get("options") or {},
                raw_response=row.get("raw_response") or "",
            )
            row["pred"] = fusion["final_answer"] or ""
            row["model_answer"] = fusion["model_answer"]
            row["aggregate_answer"] = fusion["aggregate_answer"]
            row["option_scores"] = fusion["option_scores"]
            row["context_tiebreak_answer"] = fusion.get("context_tiebreak_answer")
            row["context_tiebreak_scores"] = fusion.get("context_tiebreak_scores")
            row["task_prior_answer"] = fusion.get("task_prior_answer")
            row["task_prior_name"] = fusion.get("task_prior_name")
            row["task_prior_meta"] = fusion.get("task_prior_meta")
            row["option_region_answer"] = fusion.get("option_region_answer")
            row["option_region_scores"] = fusion.get("option_region_scores")
            row["option_region_meta"] = fusion.get("option_region_meta")
            row["evidence_valid"] = fusion["evidence_valid"]
            row["validation_errors"] = fusion["validation_errors"]
            row["correct"] = row["pred"] == row.get("answer")
            rows.append(row)

    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    payload = {"metrics": summarize_rows(rows), "predictions": rows}
    if args.output_json:
        output_json = Path(args.output_json)
        output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_json.parent / "metrics.json").write_text(
            json.dumps(payload["metrics"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(payload["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
