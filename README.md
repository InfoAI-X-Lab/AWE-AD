# AWE-AD

Answer with Evidence: Training-Free Industrial Anomaly Detection via Evidence-Constrained MLLM Inference.

This package contains the main inference pipeline and evaluation utilities from the local `AWE` development version. Machine-specific paths have been replaced with portable examples. Run all commands from this directory.

## Installation

```bash
pip install -r requirements.txt
```

Local model inference requires a compatible PyTorch/Transformers environment and the model checkpoints. The dependency file contains the original minimum versions; it is not a pinned, verified environment lock file.

## Data and models

Prepare the MMAD benchmark and checkpoints separately:

```text
AWE-AD/
  data/MMAD/
    domain_knowledge.json
    [dataset image folders]
    mmad.json
  models/
    Qwen3.5-9B/
    Qwen3.5-4B/
```

Dataset image folders include `DS-MVTec/`, `VisA/`, `GoodsAD/`, and `MVTec-LOCO/`. Image paths in the question JSON must resolve relative to `data/MMAD`.

Edit `configs/server_qwen35_local.json` and `configs/server_qwen35_4b_local.json` for your machine. Configuration sections retain the original `api` key even for local inference; do not rename it to `model`. CLI arguments override configuration defaults. The runners load JSON configs; the retained YAML files are legacy examples.

## Main inference runner

Check data loading, image packing and output generation without loading a model:

```bash
python scripts/run_mmad_qwen35.py --config configs/server_qwen35_local.json --dry-run --limit-samples 2 --output-dir outputs/dry_run --cleanup-packs
```

Run local Qwen inference:

```bash
python scripts/run_mmad_qwen35.py --config configs/server_qwen35_local.json
```

The main runner uses structured inspection, evidence aggregation, task priors and conditional region-option rematching.

The 9B example config defaults to one question per dataset/task bucket. Use `--per-dataset-task 0 --limit-samples 0` to evaluate all questions in the selected datasets. The 4B config retains its own sample-count defaults; set these arguments explicitly when comparing model sizes. Use a separate output directory for each run.

Current input protocol: the main prompt includes dataset name, object category and task type, with `Defect folder/name` fixed to `none`. Answer rematching and category-card selection retain their original use of dataset-derived defect names.

## Utilities and outputs

- `scripts/evaluate_predictions.py`: evaluate saved prediction JSONL.
- `scripts/reaggregate_predictions.py`: recompute decisions from saved responses.
- `scripts/generate_category_cards.py`: optional API-assisted category cards.
- `scripts/run_demo.py`: run a small mock demo.
- `scripts/run_local_demo.sh`: run local inference with environment-variable overrides on Linux.

The source includes local Qwen, Gemma and InternVL backends, an Ollama backend and a SiliconFlow-compatible API backend. API runs use `SILICONFLOW_API_KEY` from the environment or a local `.env`; never commit credentials. Category-card generation uses the API unless `--dry-run` is set.

The main runner writes `predictions.jsonl`, `predictions.json` and `metrics.json` under its output directory.

## Release contents

Source, configurations and scripts are included. Git history, IDE settings, caches, credentials, dataset images, model weights and generated experiment outputs are excluded. Original directories are unchanged.

No license has been selected in this package. The copyright holder should add the intended license before distributing it as licensed open-source software.
