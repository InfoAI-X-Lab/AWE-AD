from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(root / "scripts" / "run_mmad_qwen35.py"),
        "--per-dataset-task",
        "1",
        "--datasets",
        "DS-MVTec",
        "VisA",
        "GoodsAD",
        "MVTec-LOCO",
        "--num-shots",
        "1",
        "--support-mode",
        "mixed",
        "--grid-sizes",
        "3",
        "--output-dir",
        str(root / "outputs" / "demo"),
        "--dry-run",
    ]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()

