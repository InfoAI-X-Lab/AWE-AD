from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.mmad_loader import MMADQuestion, filter_questions, load_mmad_questions
from data.support_selector import select_support_images
from model.api_backend import SiliconFlowAPIBackend, load_dotenv
from model.qwen35_vl_backend import GenerationConfig
from vision.image_pack import save_inspection_pack, save_support_pack


CARD_W = 1800
CARD_H = 1280
MARGIN = 44
BG = (248, 250, 252)
INK = (31, 41, 51)
MUTED = (91, 102, 115)
LINE = (170, 181, 194)
BLUE = (75, 123, 236)
BLUE_LIGHT = (232, 240, 255)
GREEN = (47, 166, 106)
GREEN_LIGHT = (233, 247, 239)
AMBER = (217, 150, 44)
AMBER_LIGHT = (255, 244, 223)
RED = (214, 90, 90)
RED_LIGHT = (253, 236, 236)
WHITE = (255, 255, 255)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one API-assisted visual category card for each MMAD dataset/category."
    )
    parser.add_argument("--mmad-root", default=r"data/MMAD")
    parser.add_argument("--mmad-json", default=r"data/MMAD/mmad.json")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "category_cards"))
    parser.add_argument("--env-file", default=r".env")
    parser.add_argument("--api-key-env", default="SILICONFLOW_API_KEY")
    parser.add_argument("--api-model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--base-url", default="https://api.siliconflow.cn/v1/chat/completions")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=900)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=[])
    parser.add_argument("--categories", nargs="*", default=[])
    parser.add_argument("--num-shots", type=int, default=1)
    parser.add_argument("--support-mode", choices=["similar", "random", "mixed"], default="mixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-size", type=int, default=3)
    parser.add_argument("--crop-fit", choices=["keep", "stretch"], default="keep")
    parser.add_argument("--panel-background", choices=["white", "auto"], default="white")
    parser.add_argument("--max-full-side", type=int, default=640)
    parser.add_argument("--support-max-side", type=int, default=480)
    parser.add_argument("--limit-categories", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.4, help="Seconds to sleep between API calls.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--refresh-api", action="store_true", help="Call API again even when raw JSON already exists.")
    parser.add_argument("--dry-run", action="store_true", help="Do not call API; print selected categories and render mock cards.")
    return parser.parse_args()


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_TITLE = font(38, True)
F_H1 = font(28, True)
F_H2 = font(23, True)
F_BODY = font(20)
F_SMALL = font(17)
F_TINY = font(15)


def slugify(text: str) -> str:
    text = text.replace("\\", "_").replace("/", "_").strip()
    text = re.sub(r"[^0-9A-Za-z._-]+", "_", text)
    return text.strip("_") or "unknown"


def draw_round_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] = LINE,
    width: int = 2,
    radius: int = 16,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def auto_background(image: Image.Image) -> tuple[int, int, int]:
    w, h = image.size
    points = [
        image.getpixel((0, 0)),
        image.getpixel((w - 1, 0)),
        image.getpixel((0, h - 1)),
        image.getpixel((w - 1, h - 1)),
    ]
    return tuple(sum(point[i] for point in points) // len(points) for i in range(3))


def fit_image(
    image_path: Path,
    size: tuple[int, int],
    fill: tuple[int, int, int] | str = WHITE,
) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    canvas_fill = auto_background(image) if fill == "auto" else fill
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, canvas_fill)
    x = (size[0] - image.size[0]) // 2
    y = (size[1] - image.size[1]) // 2
    canvas.paste(image, (x, y))
    return canvas


def paste_panel(
    card: Image.Image,
    draw: ImageDraw.ImageDraw,
    title: str,
    image_path: Path | None,
    box: tuple[int, int, int, int],
    accent: tuple[int, int, int] = BLUE,
    panel_background: str = "white",
) -> None:
    draw_round_rect(draw, box, WHITE, LINE, 2, 18)
    x1, y1, x2, y2 = box
    draw.text((x1 + 18, y1 + 14), title, fill=INK, font=F_H2)
    draw.line((x1 + 18, y1 + 52, x2 - 18, y1 + 52), fill=accent, width=3)
    if image_path and image_path.exists():
        img = fit_image(
            image_path,
            (x2 - x1 - 36, y2 - y1 - 78),
            fill="auto" if panel_background == "auto" else WHITE,
        )
        card.paste(img, (x1 + 18, y1 + 66))
    else:
        draw.text((x1 + 24, y1 + 86), "image unavailable", fill=MUTED, font=F_BODY)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, max_width: int, font_obj: ImageFont.ImageFont) -> list[str]:
    words = str(text).replace("\n", " ").split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        if draw.textbbox((0, 0), trial, font=font_obj)[2] <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    max_width: int,
    font_obj: ImageFont.ImageFont = F_BODY,
    fill: tuple[int, int, int] = MUTED,
    line_gap: int = 7,
    max_lines: int | None = None,
) -> int:
    lines = wrap_text(draw, text, max_width, font_obj)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".") + " ..."
    _, _, _, line_h = draw.textbbox((0, 0), "Ag", font=font_obj)
    for line in lines:
        draw.text((x, y), line, fill=fill, font=font_obj)
        y += line_h + line_gap
    return y


def draw_chip(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
) -> int:
    bbox = draw.textbbox((0, 0), text, font=F_SMALL)
    w = bbox[2] - bbox[0] + 24
    draw.rounded_rectangle((x, y, x + w, y + 34), radius=17, fill=fill, outline=outline, width=2)
    draw.text((x + 12, y + 8), text, fill=outline, font=F_SMALL)
    return x + w + 10


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def normalize_analysis(obj: dict[str, Any], raw: str, sample: MMADQuestion) -> dict[str, Any]:
    normality = obj.get("normality_memory") if isinstance(obj.get("normality_memory"), dict) else {}
    suspicious = obj.get("suspicious_regions")
    if not isinstance(suspicious, list):
        suspicious = []
    inspection = obj.get("inspection_focus")
    if not isinstance(inspection, list):
        inspection = []
    return {
        "figure_title": str(obj.get("figure_title") or f"{sample.dataset} / {sample.category}"),
        "normality_memory": {
            "structure": str(normality.get("structure") or "Check normal part layout, count, and geometry."),
            "texture": str(normality.get("texture") or "Compare surface texture and repeated local patterns."),
            "color_material": str(normality.get("color_material") or "Compare expected color, material, reflection, and finish."),
            "allowed_variation": str(normality.get("allowed_variation") or "Separate benign appearance variation from defect evidence."),
        },
        "query_observation": str(obj.get("query_observation") or "Inspect the query against normal support evidence."),
        "suspicious_regions": [str(x) for x in suspicious[:4]],
        "inspection_focus": [str(x) for x in inspection[:4]],
        "caption": str(obj.get("caption") or "Category-level visual card generated from one representative MMAD sample."),
        "raw_response": raw,
    }


def mock_analysis(sample: MMADQuestion) -> dict[str, Any]:
    return {
        "figure_title": f"{sample.dataset} / {sample.category}",
        "normality_memory": {
            "structure": "Summarize stable part layout and expected object geometry from the support image.",
            "texture": "Check local surface regularity and repeated patterns with the crop sheet.",
            "color_material": "Compare normal color, material finish, and reflections with support evidence.",
            "allowed_variation": "Mark benign variations separately from visible defect evidence.",
        },
        "query_observation": "Dry-run placeholder. API will fill this field with image-specific observations.",
        "suspicious_regions": ["G3-05: inspect central object region", "G3-06: compare right-side details if visible"],
        "inspection_focus": ["Use full image for object logic", "Use crop IDs for option-region matching"],
        "caption": "Dry-run category card. Re-run without --dry-run to call the MLLM API.",
        "raw_response": "",
    }


def build_prompt(sample: MMADQuestion, region_text: str, support_count: int) -> str:
    return f"""You are preparing a category-level visual card for an industrial anomaly QA paper.

Input images are provided in this order:
1. Query full image.
2. Query 3x3 crop sheet with stable region IDs.
3. Optional enhanced query image.
4. {support_count} normal support image(s), if available.

Dataset: {sample.dataset}
Category: {sample.category}
Question type example: {sample.task_type}
Example question:
{sample.question}

Region index:
{region_text}

Return valid JSON only. Do not include markdown.
Use concise text suitable for a paper figure.

Schema:
{{
  "figure_title": "short title",
  "normality_memory": {{
    "structure": "one sentence about normal part layout/count/geometry",
    "texture": "one sentence about normal texture or repeated pattern",
    "color_material": "one sentence about expected color/material/reflection",
    "allowed_variation": "one sentence about benign variation"
  }},
  "query_observation": "one sentence describing the representative query image",
  "suspicious_regions": [
    "G3-xx: short visual evidence or 'none obvious'"
  ],
  "inspection_focus": [
    "short instruction for how MGVR should inspect this category"
  ],
  "caption": "one concise caption explaining what this category card demonstrates"
}}
"""


def build_api(args: argparse.Namespace) -> SiliconFlowAPIBackend:
    load_dotenv(args.env_file)
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {args.api_key_env}. Check --env-file {args.env_file}")
    return SiliconFlowAPIBackend(
        api_key=api_key,
        model=args.api_model,
        base_url=args.base_url,
        timeout=args.timeout,
        max_retries=args.max_retries,
        enable_thinking=args.enable_thinking,
    )


def group_by_dataset_category(questions: list[MMADQuestion]) -> dict[tuple[str, str], list[MMADQuestion]]:
    groups: dict[tuple[str, str], list[MMADQuestion]] = defaultdict(list)
    for q in questions:
        groups[(q.dataset, q.category)].append(q)
    return groups


def choose_representative(samples: list[MMADQuestion], seed: int) -> MMADQuestion:
    rng = random.Random(seed)
    shuffled = list(samples)
    rng.shuffle(shuffled)
    task_rank = {
        "anomaly detection": 0,
        "defect localization": 1,
        "defect classification": 2,
        "defect description": 3,
        "defect analysis": 4,
        "object classification": 5,
        "object analysis": 6,
    }

    def score(q: MMADQuestion) -> tuple[int, int, int, str]:
        defect = q.defect_name.lower()
        normal_like = defect in {"good", "normal", "ok", "none", "unknown"}
        has_support = bool(q.similar_templates or q.random_templates)
        rank = task_rank.get(q.task_type.lower(), 20)
        return (1 if normal_like else 0, 0 if has_support else 1, rank, q.sample_id)

    return sorted(shuffled, key=score)[0]


def render_card(
    output_png: Path,
    sample: MMADQuestion,
    query_full: Path | None,
    query_grid: Path | None,
    support: Path | None,
    analysis: dict[str, Any],
    panel_background: str = "white",
) -> None:
    card = Image.new("RGB", (CARD_W, CARD_H), BG)
    draw = ImageDraw.Draw(card)

    draw.text((MARGIN, 34), analysis["figure_title"], fill=INK, font=F_TITLE)
    y_meta = 88
    x = MARGIN
    x = draw_chip(draw, x, y_meta, sample.dataset, BLUE_LIGHT, BLUE)
    x = draw_chip(draw, x, y_meta, sample.category, GREEN_LIGHT, GREEN)
    draw_chip(draw, x, y_meta, sample.task_type, AMBER_LIGHT, AMBER)

    draw.text((MARGIN, 142), "Representative query and support evidence", fill=INK, font=F_H1)
    paste_panel(card, draw, "Query full image", query_full, (44, 186, 514, 650), BLUE, panel_background)
    paste_panel(card, draw, "3x3 crop sheet", query_grid, (548, 186, 1042, 650), GREEN, panel_background)
    paste_panel(card, draw, "Normal support", support, (1076, 186, 1518, 650), AMBER, panel_background)

    draw_round_rect(draw, (44, 690, 862, 1190), WHITE, LINE, 2, 18)
    draw.text((70, 718), "Class-wise Normality Memory", fill=INK, font=F_H1)
    normality = analysis["normality_memory"]
    slot_specs = [
        ("Structure", normality["structure"], GREEN, GREEN_LIGHT),
        ("Texture", normality["texture"], AMBER, AMBER_LIGHT),
        ("Color/material", normality["color_material"], BLUE, BLUE_LIGHT),
        ("Allowed variation", normality["allowed_variation"], RED, RED_LIGHT),
    ]
    y = 770
    for title, body, accent, fill in slot_specs:
        draw.rounded_rectangle((70, y, 832, y + 58), radius=14, fill=fill, outline=accent, width=2)
        draw.text((92, y + 15), title, fill=accent, font=F_H2)
        draw_wrapped(draw, body, 342, y + 15, 455, F_SMALL, MUTED, 4, max_lines=2)
        y += 70

    draw_round_rect(draw, (904, 690, 1756, 1190), WHITE, LINE, 2, 18)
    draw.text((930, 718), "API-generated inspection notes", fill=INK, font=F_H1)
    y = 770
    draw.text((930, y), "Query observation", fill=BLUE, font=F_H2)
    y = draw_wrapped(draw, analysis["query_observation"], 930, y + 34, 780, F_BODY, MUTED, 7, max_lines=3) + 14
    draw.text((930, y), "Suspicious regions", fill=RED, font=F_H2)
    y += 34
    regions = analysis.get("suspicious_regions") or ["none obvious"]
    for item in regions[:3]:
        y = draw_wrapped(draw, f"- {item}", 952, y, 760, F_SMALL, MUTED, 5, max_lines=2)
    y += 12
    draw.text((930, y), "Inspection focus", fill=GREEN, font=F_H2)
    y += 34
    for item in (analysis.get("inspection_focus") or [])[:3]:
        y = draw_wrapped(draw, f"- {item}", 952, y, 760, F_SMALL, MUTED, 5, max_lines=2)

    draw_wrapped(draw, analysis["caption"], 44, 1220, 1640, F_SMALL, MUTED, 4, max_lines=2)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    card.save(output_png, quality=95)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    cards_dir = out_dir / "cards"
    packs_dir = out_dir / "packs"
    raw_dir = out_dir / "api_json"
    index_jsonl = out_dir / "category_cards.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    questions = load_mmad_questions(args.mmad_root, args.mmad_json)
    questions = filter_questions(
        questions,
        datasets=set(args.datasets) if args.datasets else None,
        categories=set(args.categories) if args.categories else None,
    )
    groups = group_by_dataset_category(questions)
    selected = [(key, choose_representative(samples, args.seed)) for key, samples in sorted(groups.items())]
    if args.limit_categories and args.limit_categories > 0:
        selected = selected[: args.limit_categories]

    print(f"selected dataset/category groups: {len(selected)}", flush=True)
    for (dataset, category), sample in selected:
        print(f"- {dataset}/{category}: {sample.sample_id} {sample.task_type} {sample.image_rel_path}", flush=True)

    if not selected:
        return

    backend = None if args.dry_run else build_api(args)
    gen_cfg = GenerationConfig(max_new_tokens=args.max_new_tokens, temperature=args.temperature)
    index_rows: list[dict[str, Any]] = []

    for i, ((dataset, category), sample) in enumerate(selected, start=1):
        slug = f"{slugify(dataset)}__{slugify(category)}"
        card_png = cards_dir / f"{slug}.png"
        raw_json = raw_dir / f"{slug}.json"
        if card_png.exists() and raw_json.exists() and not args.overwrite:
            print(f"[{i}/{len(selected)}] skip existing {dataset}/{category}", flush=True)
            index_rows.append(json.loads(raw_json.read_text(encoding="utf-8")))
            continue

        pack_dir = packs_dir / slug
        query_paths, region_text = save_inspection_pack(
            sample.image_path,
            pack_dir / "query",
            grid_sizes=[args.grid_size],
            max_full_side=args.max_full_side,
            make_enhanced=True,
            crop_fit=args.crop_fit,
        )
        support_candidates = select_support_images(
            sample,
            args.mmad_root,
            num_shots=args.num_shots,
            mode=args.support_mode,
            seed=args.seed,
        )
        support_paths = save_support_pack(support_candidates, pack_dir / "support", max_side=args.support_max_side)

        if raw_json.exists() and not args.dry_run and not args.refresh_api:
            cached = json.loads(raw_json.read_text(encoding="utf-8"))
            analysis = cached.get("analysis", {})
        elif args.dry_run:
            analysis = mock_analysis(sample)
        else:
            assert backend is not None
            prompt = build_prompt(sample, region_text, len(support_paths))
            raw = backend.generate(prompt, query_paths + support_paths, gen_cfg)
            analysis = normalize_analysis(extract_json_object(raw), raw, sample)
            time.sleep(max(0.0, args.sleep))

        query_full = query_paths[0] if query_paths else None
        query_grid = next((p for p in query_paths if f"grid_{args.grid_size}x{args.grid_size}" in p.name), None)
        support = support_paths[0] if support_paths else None
        render_card(card_png, sample, query_full, query_grid, support, analysis, panel_background=args.panel_background)

        row = {
            "dataset": dataset,
            "category": category,
            "sample_id": sample.sample_id,
            "image_rel_path": sample.image_rel_path,
            "task_type": sample.task_type,
            "card_png": str(card_png),
            "raw_json": str(raw_json),
            "analysis": analysis,
        }
        write_json(raw_json, row)
        index_rows.append(row)
        print(f"[{i}/{len(selected)}] saved {card_png}", flush=True)

    with index_jsonl.open("w", encoding="utf-8") as f:
        for row in index_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"saved index: {index_jsonl}", flush=True)


if __name__ == "__main__":
    main()
