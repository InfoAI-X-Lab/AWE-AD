from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.mmad_loader import MMADQuestion, filter_questions, load_domain_knowledge, load_mmad_questions
from data.support_selector import select_support_images
from evaluation.mmad_metrics import summarize_rows
from model.api_backend import SiliconFlowAPIBackend, load_dotenv
from model.gemma_it_backend import GemmaITVLBackend
from model.internvl_backend import InternVLVLBackend
from model.ollama_backend import OllamaVisionBackend
from model.qwen35_vl_backend import GenerationConfig, MockBackend, Qwen35VLBackend
from prompts.inspection_prompt import build_inspection_prompt, build_repair_prompt
from reasoning.answer_fusion import choose_final_answer
from reasoning.context_tiebreak import apply_domain_tiebreak
from reasoning.json_validator import extract_answer_fallback
from reasoning.json_validator import validate_response
from reasoning.option_region_matching import apply_option_region_matching
from reasoning.task_priors import apply_task_priors
from vision.crop_generator import make_grid_crops
from vision.image_pack import save_inspection_pack, save_support_pack
from vision.image_preprocess import load_rgb


def load_run_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    raise ValueError(f"Only JSON config files are supported by --config: {p}")


def _cfg(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _defaults_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    quantization = _cfg(cfg, "api", "quantization", default=None)
    device_map = _cfg(cfg, "api", "device_map", default=None)
    defaults: dict[str, Any] = {
        "backend": _cfg(cfg, "api", "provider", default=None),
        "model_path": _cfg(cfg, "api", "model_path", default=None),
        "model_family": _cfg(cfg, "api", "model_family", default=None),
        "api_model": _cfg(cfg, "api", "model", default=None),
        "ollama_url": _cfg(cfg, "api", "ollama_url", default=None) or _cfg(cfg, "api", "base_url", default=None),
        "dtype": quantization,
        "device": "auto" if device_map == "auto" else device_map,
        "trust_remote_code": _cfg(cfg, "api", "trust_remote_code", default=None),
        "enable_thinking": _cfg(cfg, "api", "enable_thinking", default=None),
        "temperature": _cfg(cfg, "generation", "temperature", default=None),
        "max_new_tokens": _cfg(cfg, "generation", "observation_max_tokens", default=None),
        "mmad_root": _cfg(cfg, "data", "mmad_root", default=None),
        "mmad_json": _cfg(cfg, "data", "mmad_json", default=None),
        "domain_knowledge": _cfg(cfg, "data", "domain_knowledge", default=None),
        "support_mode": _cfg(cfg, "data", "support_mode", default=None),
        "num_shots": _cfg(cfg, "data", "num_shots", default=None),
        "output_dir": _cfg(cfg, "run", "output_dir", default=None),
        "datasets": _cfg(cfg, "run", "datasets", default=None),
        "tasks": _cfg(cfg, "run", "tasks", default=None),
        "categories": _cfg(cfg, "run", "categories", default=None),
        "sample_ids": _cfg(cfg, "run", "sample_ids", default=None),
        "limit_samples": _cfg(cfg, "run", "limit_samples", default=None),
        "per_dataset_task": _cfg(cfg, "run", "per_dataset_task", default=None),
        "seed": _cfg(cfg, "run", "seed", default=None),
        "grid_sizes": _cfg(cfg, "run", "grid_sizes", default=None),
        "max_full_side": _cfg(cfg, "run", "max_full_side", default=None),
        "support_max_side": _cfg(cfg, "run", "support_max_side", default=None),
        "internvl_max_patches": _cfg(cfg, "run", "internvl_max_patches", default=None),
        "cleanup_packs": _cfg(cfg, "run", "cleanup_packs", default=None),
    }
    if defaults["grid_sizes"] is None and _cfg(cfg, "npm", "region_grid", default=None):
        defaults["grid_sizes"] = [_cfg(cfg, "npm", "region_grid")]
    if defaults["max_new_tokens"] is None:
        defaults["max_new_tokens"] = _cfg(cfg, "generation", "answer_max_tokens", default=None)
    return {key: value for key, value in defaults.items() if value is not None}


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default="")
    config_args, _ = config_parser.parse_known_args()
    config = load_run_config(config_args.config) if config_args.config else {}
    defaults = _defaults_from_config(config)

    parser = argparse.ArgumentParser(description="Run local Qwen3.5-9B on MMAD QA.")
    parser.add_argument("--config", default=config_args.config, help="Optional JSON config file.")
    parser.add_argument("--mmad-root", default=defaults.get("mmad_root", r"data/MMAD"))
    parser.add_argument("--mmad-json", default=defaults.get("mmad_json", r"data/MMAD/mmad.json"))
    parser.add_argument("--domain-knowledge", default=defaults.get("domain_knowledge", r"data/MMAD/domain_knowledge.json"))
    parser.add_argument("--model-path", default=defaults.get("model_path", r"models/Qwen3.5-9B"))
    parser.add_argument("--model-family", choices=["qwen", "gemma", "internvl"], default=defaults.get("model_family", "qwen"))
    parser.add_argument("--backend", choices=["local", "api", "ollama", "mock"], default=defaults.get("backend", "local"))
    parser.add_argument("--env-file", default=r".env")
    parser.add_argument("--api-key-env", default="SILICONFLOW_API_KEY")
    parser.add_argument("--api-model", default=defaults.get("api_model", "Qwen/Qwen3.5-9B"))
    parser.add_argument("--base-url", default="https://api.siliconflow.cn/v1/chat/completions")
    parser.add_argument("--ollama-url", default=defaults.get("ollama_url", "http://127.0.0.1:11434/api/chat"))
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--enable-thinking", action="store_true", default=defaults.get("enable_thinking", False))
    parser.add_argument("--output-dir", default=defaults.get("output_dir", str(PROJECT_ROOT / "outputs" / "qwen35_mmad")))
    parser.add_argument("--output-jsonl", default="")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--datasets", nargs="*", default=defaults.get("datasets", []))
    parser.add_argument("--tasks", nargs="*", default=defaults.get("tasks", []))
    parser.add_argument("--categories", nargs="*", default=defaults.get("categories", []))
    parser.add_argument("--sample-ids", nargs="*", default=defaults.get("sample_ids", []))
    parser.add_argument("--limit-samples", type=int, default=defaults.get("limit_samples", 0))
    parser.add_argument("--per-dataset-task", type=int, default=defaults.get("per_dataset_task", 0))
    parser.add_argument("--seed", type=int, default=defaults.get("seed", 42))
    parser.add_argument("--num-shots", type=int, default=defaults.get("num_shots", 1))
    parser.add_argument("--support-mode", choices=["similar", "random", "mixed"], default=defaults.get("support_mode", "mixed"))
    parser.add_argument("--grid-sizes", nargs="*", type=int, default=defaults.get("grid_sizes", [3, 5]))
    parser.add_argument("--max-full-side", type=int, default=defaults.get("max_full_side", 1024))
    parser.add_argument("--support-max-side", type=int, default=defaults.get("support_max_side", 768))
    parser.add_argument("--internvl-max-patches", type=int, default=defaults.get("internvl_max_patches", 4))
    parser.add_argument("--enhanced", dest="enhanced", action="store_true", default=True)
    parser.add_argument("--no-enhanced", dest="enhanced", action="store_false")
    parser.add_argument("--crop-fit", choices=["stretch", "keep"], default="stretch")
    parser.add_argument("--device", default=defaults.get("device", "cuda"))
    parser.add_argument("--dtype", default=defaults.get("dtype", "bfloat16"))
    parser.add_argument("--trust-remote-code", action="store_true", default=defaults.get("trust_remote_code", True))
    parser.add_argument("--max-new-tokens", type=int, default=defaults.get("max_new_tokens", 1200))
    parser.add_argument("--temperature", type=float, default=defaults.get("temperature", 0.0))
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--repair-retries", type=int, default=1)
    parser.add_argument("--ad-negative-review", dest="ad_negative_review", action="store_true", default=False)
    parser.add_argument("--no-ad-negative-review", dest="ad_negative_review", action="store_false")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Use a mock backend and do not load Qwen.")
    parser.add_argument(
        "--cleanup-packs",
        action="store_true",
        default=defaults.get("cleanup_packs", False),
        help="Delete generated image packs after each sample.",
    )
    return parser.parse_args()


def balanced_sample(questions: list[MMADQuestion], per_dataset_task: int, seed: int) -> list[MMADQuestion]:
    if per_dataset_task <= 0:
        return questions
    buckets: dict[tuple[str, str], list[MMADQuestion]] = defaultdict(list)
    for q in questions:
        buckets[(q.dataset, q.task_type)].append(q)
    rng = random.Random(seed)
    out: list[MMADQuestion] = []
    for key in sorted(buckets):
        bucket = buckets[key]
        rng.shuffle(bucket)
        out.extend(bucket[:per_dataset_task])
    rng.shuffle(out)
    return out


def load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["sample_id"])
            except Exception:
                continue
    return done


def write_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def option_key_by_text(options: dict[str, str], text: str) -> str | None:
    target = text.lower()
    for key, value in options.items():
        norm = value.strip().lower().strip(".! ")
        if norm == target or target in norm.split():
            return key
    return None


def save_region_crop(image_path: Path, region_id: str, output_path: Path) -> Path | None:
    try:
        grid_text, index_text = region_id.upper().split("-", 1)
        grid_size = int(grid_text.replace("G", ""))
        index = int(index_text)
    except Exception:
        return None
    image = load_rgb(image_path)
    regions = make_grid_crops(image, grid_size, prefix=f"G{grid_size}")
    if index < 1 or index > len(regions):
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    regions[index - 1].image.resize((448, 448), Image.Resampling.LANCZOS).save(output_path, quality=95)
    return output_path


def save_ad_review_pack(sample: MMADQuestion, support_paths: list[Path], output_dir: Path) -> list[Path]:
    """Save focused query/support crops for a second-pass AD negative review."""
    output_dir.mkdir(parents=True, exist_ok=True)
    focus_regions = ["G3-02", "G3-05", "G3-08"]
    if not any(word in sample.category.lower() for word in ("bottle", "juice")):
        focus_regions = ["G3-02", "G3-05"]
    paths: list[Path] = []
    for region in focus_regions:
        dst = save_region_crop(sample.image_path, region, output_dir / f"query_{region}.jpg")
        if dst:
            paths.append(dst)
    for support_index, support_path in enumerate(support_paths[:2], start=1):
        for region in focus_regions:
            dst = save_region_crop(support_path, region, output_dir / f"support{support_index}_{region}.jpg")
            if dst:
                paths.append(dst)
    return paths


def build_ad_negative_review_prompt(sample: MMADQuestion, no_key: str, yes_key: str) -> str:
    return f"""You are reviewing a previous Anomaly Detection answer that said "{no_key}: No".

Question:
{sample.question}

Options:
{json.dumps(sample.options, ensure_ascii=False)}

Images are focused crops in this order:
1. Query top/neck crop, query main label crop, query lower label crop.
2. Matching normal support crops in the same order.

Compare query crops directly against normal support crops.
Look for small localized differences that may be defects:
- unexpected sticker, extra label, misplaced patch, mark, peel, tear, missing/changed label
- abnormal region near cap/neck, upper label, main label, lower label, side edge

Important:
- If a local object/patch/mark appears in query but not in support, answer "{yes_key}".
- Do not dismiss a localized extra yellow patch near the neck/cap as normal reflection if support crops do not contain it.
- If focused crops are visually consistent with support, answer "{no_key}".

Return valid JSON only:
{{"final_answer":"{yes_key} or {no_key}","visual_difference":"yes/no/uncertain","reason":"short"}}
"""


def build_backend(args: argparse.Namespace):
    if args.dry_run or args.backend == "mock":
        return MockBackend()
    if args.backend == "api":
        load_dotenv(args.env_file)
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Missing API key env var: {args.api_key_env}. Check --env-file.")
        return SiliconFlowAPIBackend(
            api_key=api_key,
            model=args.api_model,
            base_url=args.base_url,
            timeout=args.timeout,
            max_retries=args.max_retries,
            enable_thinking=args.enable_thinking,
        )
    if args.backend == "ollama":
        return OllamaVisionBackend(
            model=args.api_model,
            base_url=args.ollama_url,
            timeout=args.timeout,
            max_retries=args.max_retries,
        )
    if args.model_family == "gemma":
        backend = GemmaITVLBackend(
            args.model_path,
            device=args.device,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
        )
        backend.load()
        return backend
    if args.model_family == "internvl":
        backend = InternVLVLBackend(
            args.model_path,
            device=args.device,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            max_num_patches=args.internvl_max_patches,
        )
        backend.load()
        return backend
    backend = Qwen35VLBackend(
        args.model_path,
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        enable_thinking=args.enable_thinking,
    )
    backend.load()
    return backend


def iter_questions(args: argparse.Namespace) -> list[MMADQuestion]:
    questions = load_mmad_questions(args.mmad_root, args.mmad_json)
    questions = filter_questions(
        questions,
        datasets=set(args.datasets) if args.datasets else None,
        tasks=set(args.tasks) if args.tasks else None,
        categories=set(args.categories) if args.categories else None,
    )
    if args.sample_ids:
        wanted = set(args.sample_ids)
        questions = [q for q in questions if q.sample_id in wanted]
    questions = balanced_sample(questions, args.per_dataset_task, args.seed)
    rng = random.Random(args.seed)
    if args.per_dataset_task <= 0:
        rng.shuffle(questions)
    if args.limit_samples and args.limit_samples > 0:
        questions = questions[: args.limit_samples]
    return questions


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = Path(args.output_jsonl) if args.output_jsonl else output_dir / "predictions.jsonl"
    output_json = Path(args.output_json) if args.output_json else output_dir / "predictions.json"
    metrics_json = output_dir / "metrics.json"

    questions = iter_questions(args)
    done = load_done_ids(output_jsonl) if args.resume else set()
    domain_knowledge = load_domain_knowledge(args.domain_knowledge)
    backend = build_backend(args)
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
    )

    print(f"loaded questions={len(questions)} done={len(done)} backend={args.backend} dry_run={args.dry_run}", flush=True)
    rows: list[dict] = []
    if args.resume and output_jsonl.exists():
        with output_jsonl.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]

    start = time.time()
    for index, sample in enumerate(questions, start=1):
        if sample.sample_id in done:
            continue
        sample_dir = output_dir / "packs" / sample.sample_id
        query_paths, region_text = save_inspection_pack(
            sample.image_path,
            sample_dir / "query",
            grid_sizes=args.grid_sizes,
            max_full_side=args.max_full_side,
            make_enhanced=args.enhanced,
            crop_fit=args.crop_fit,
        )
        support = select_support_images(
            sample,
            args.mmad_root,
            num_shots=args.num_shots,
            mode=args.support_mode,
            seed=args.seed,
        )
        support_paths = save_support_pack(support, sample_dir / "support", max_side=args.support_max_side)
        image_paths = query_paths + support_paths

        prompt = build_inspection_prompt(
            sample,
            region_text,
            domain_knowledge=domain_knowledge,
        )
        raw = backend.generate(prompt, image_paths, gen_cfg)
        valid_options = set(sample.options)
        validation = validate_response(raw, valid_options)
        repair_raw = None
        for _ in range(max(0, args.repair_retries)):
            if validation.valid:
                break
            repair_prompt = build_repair_prompt(raw, sorted(valid_options))
            repair_raw = backend.generate(repair_prompt, [], gen_cfg)
            validation = validate_response(repair_raw, valid_options)
            if validation.valid:
                raw = repair_raw
                break

        fusion = choose_final_answer(raw, valid_options)
        fusion = apply_domain_tiebreak(
            fusion,
            dataset=sample.dataset,
            category=sample.category,
            task_type=sample.task_type,
            question=sample.question,
            options=sample.options,
            domain_knowledge=domain_knowledge,
        )
        fusion = apply_task_priors(
            fusion,
            dataset=sample.dataset,
            category=sample.category,
            task_type=sample.task_type,
            question=sample.question,
            options=sample.options,
            raw_response=raw,
        )
        fusion = apply_option_region_matching(
            fusion,
            dataset=sample.dataset,
            category=sample.category,
            defect_name=sample.defect_name,
            task_type=sample.task_type,
            options=sample.options,
            raw_response=raw,
        )
        ad_review_raw = None
        ad_review_answer = None
        no_key = option_key_by_text(sample.options, "no")
        yes_key = option_key_by_text(sample.options, "yes")
        if (
            args.ad_negative_review
            and "anomaly detection" in sample.task_type.lower()
            and no_key
            and yes_key
            and fusion.get("final_answer") == no_key
        ):
            review_paths = save_ad_review_pack(sample, support, sample_dir / "ad_negative_review")
            if review_paths:
                review_prompt = build_ad_negative_review_prompt(sample, no_key=no_key, yes_key=yes_key)
                ad_review_raw = backend.generate(review_prompt, review_paths, gen_cfg)
                ad_review_answer = extract_answer_fallback(ad_review_raw, valid_options)
                if ad_review_answer == yes_key:
                    fusion = dict(fusion)
                    fusion["ad_negative_review_answer"] = ad_review_answer
                    fusion["final_answer"] = yes_key
        pred = fusion["final_answer"] or ""
        correct = pred == sample.answer
        row = {
            "sample_id": sample.sample_id,
            "image_rel_path": sample.image_rel_path,
            "dataset": sample.dataset,
            "category": sample.category,
            "defect_name": sample.defect_name,
            "task_type": sample.task_type,
            "question_index": sample.question_index,
            "question": sample.question,
            "options": sample.options,
            "answer": sample.answer,
            "pred": pred,
            "correct": correct,
            "model_answer": fusion["model_answer"],
            "aggregate_answer": fusion["aggregate_answer"],
            "option_scores": fusion["option_scores"],
            "context_tiebreak_answer": fusion.get("context_tiebreak_answer"),
            "context_tiebreak_scores": fusion.get("context_tiebreak_scores"),
            "task_prior_answer": fusion.get("task_prior_answer"),
            "task_prior_name": fusion.get("task_prior_name"),
            "task_prior_meta": fusion.get("task_prior_meta"),
            "option_region_answer": fusion.get("option_region_answer"),
            "option_region_scores": fusion.get("option_region_scores"),
            "option_region_meta": fusion.get("option_region_meta"),
            "ad_negative_review_answer": fusion.get("ad_negative_review_answer") or ad_review_answer,
            "ad_negative_review_raw": ad_review_raw,
            "evidence_valid": fusion["evidence_valid"],
            "validation_errors": fusion["validation_errors"],
            "raw_response": raw,
            "repair_response": repair_raw,
        }
        write_jsonl(output_jsonl, row)
        rows.append(row)

        if args.cleanup_packs:
            shutil.rmtree(sample_dir, ignore_errors=True)

        elapsed = max(1e-6, time.time() - start)
        acc = sum(1 for r in rows if r.get("correct")) / len(rows)
        print(
            f"[{len(rows)}] {sample.sample_id} {sample.dataset} {sample.task_type} "
            f"pred={pred} answer={sample.answer} correct={correct} acc={acc:.3f} speed={len(rows)/elapsed:.3f} q/s",
            flush=True,
        )

    metrics = summarize_rows(rows)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with metrics_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"metrics: total={metrics['total']} correct={metrics['correct']} acc={metrics['accuracy']:.4f}")
    print(f"saved jsonl: {output_jsonl}")
    print(f"saved json: {output_json}")
    print(f"saved metrics: {metrics_json}")


if __name__ == "__main__":
    main()
