from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.mmad_metrics import load_jsonl, summarize_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MMAD prediction JSONL.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()
    rows = load_jsonl(args.predictions)
    metrics = summarize_rows(rows)
    text = json.dumps(metrics, ensure_ascii=False, indent=2)
    print(text)
    if args.output_json:
        Path(args.output_json).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

