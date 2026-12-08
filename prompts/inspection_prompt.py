from __future__ import annotations

import json
from typing import Any

from data.mmad_loader import MMADQuestion
from data.question_parser import build_option_brief


def _compact_domain_knowledge(domain_knowledge: dict[str, Any], sample: MMADQuestion) -> str:
    if not domain_knowledge:
        return "No external domain knowledge is provided."
    dataset_key = "MVTec" if sample.dataset in {"DS-MVTec", "MVTec-AD"} else sample.dataset
    category_info = domain_knowledge.get(dataset_key, {}).get(sample.category)
    if category_info is None:
        return "No category-specific domain knowledge is available."
    text = json.dumps(category_info, ensure_ascii=False)
    return text[:2400]


def _task_specific_rules(sample: MMADQuestion) -> str:
    task = sample.task_type.lower()
    category = sample.category.lower()
    question = sample.question.lower()
    rules: list[str] = []
    if "anomaly detection" in task or "is there any defect" in question:
        rules.extend(
            [
                "For Anomaly Detection, verify both the Yes and No options.",
                "Do not stop after inspecting the main object center.",
                "Compare query and support in top, neck/cap, label, side, and bottom regions when visible.",
                "A small extra patch, misplaced label, tear, peel, missing part, wrong color, or foreign mark is enough for Yes.",
                "If a localized area exists in query but not support, treat it as suspicious even if the rest is normal.",
            ]
        )
    if any(word in category for word in ("bottle", "juice")):
        rules.extend(
            [
                "For bottles, explicitly inspect cap/neck, upper label, main label, lower label, fill level, and side edges.",
                "With a 3x3 grid, G3-02 usually contains the bottle cap/neck and must be inspected before answering No.",
                "A small unexpected sticker or mark near the neck/cap can be a structural label anomaly.",
            ]
        )
    if "object structure" in task or "layout" in question:
        rules.append("For layout/structure questions, answer what is asked about the objects themselves, not the container grid unless the option explicitly names the container.")
    if "object analysis" in task or "purpose" in question or "function" in question:
        rules.append("For purpose/function questions, prefer the most category-specific function over a generic related function.")
    if sample.dataset == "MVTec-LOCO" and "defect localization" in task:
        rules.extend(
            [
                "For MVTec-LOCO localization, first name the abnormal crop IDs, then map them to option regions.",
                "Use the 3x3 map literally: G3-01 top-left, G3-02 top, G3-03 top-right, G3-04 left, G3-05 center, G3-06 right, G3-07 bottom-left, G3-08 bottom, G3-09 bottom-right.",
                "If an option says across/entire/distributed and the anomaly is a cable routing/color/order issue, prefer the whole-cable option over only the crop where it is easiest to see.",
                "For juice bottles, top means cap/neck/upper shoulder; center/body means liquid/fill/content; label means a physical label defect.",
                "If multiple options receive yes evidence, choose the option whose wording best matches the abnormal crop IDs and object part.",
            ]
        )
    return "\n".join(f"- {rule}" for rule in rules) if rules else "- No extra task-specific rule."


def build_inspection_prompt(
    sample: MMADQuestion,
    region_description: str,
    domain_knowledge: dict[str, Any] | None = None,
) -> str:
    options_text = "\n".join(f"{k}. {v}" for k, v in sorted(sample.options.items()))
    option_brief = build_option_brief(sample.options)
    dk = _compact_domain_knowledge(domain_knowledge or {}, sample)
    valid_options = ", ".join(sorted(sample.options))
    return f"""You are an industrial visual quality inspector for MMAD multiple-choice anomaly QA.

Images are provided in this order:
1. Query full image.
2. Query crop contact sheets such as 3x3 and 5x5, with visible region IDs.
3. Enhanced query image, if present.
4. Normal support images, if present.

Task metadata:
- Dataset: {sample.dataset}
- Object category: {sample.category}
- Defect folder/name: none
- Task type: {sample.task_type}

Question:
{sample.question}

Options:
{options_text}

Parsed option hints:
{option_brief}

Region map:
{region_description}

Category/domain knowledge:
{dk}

Task-specific rules:
{_task_specific_rules(sample)}

Inspection rules:
- Do not answer from semantic prior alone. Use direct visible evidence.
- Use the normal support images as the reference for normal appearance.
- Small defects may only appear in the crop contact sheets. Inspect crop IDs explicitly.
- Keep output compact. Do not inspect every normal crop.
- region_inspection must contain at most 4 rows: "full" plus up to 3 suspicious or answer-relevant crop IDs.
- Use short phrases only. Every reason must be 12 words or fewer.
- If the question assumes that a defect exists, do not choose a normal/no-defect option unless the option explicitly and visibly matches.
- If evidence is weak, use "uncertain" instead of inventing details.
- Verify every option independently before selecting the final answer.
- option_verification must include every listed option exactly once.
- final_answer must be one single letter only. Never output multiple letters such as "B, C".
- If multiple options look plausible, choose the one that best matches the question wording and the most specific category/domain prior.
- For Object Analysis or purpose/function questions, prefer the exact product function over a generic related function.
- Return exactly one valid JSON object. The first character must be "{{" and the last character must be "}}".
- Do not output analysis, thinking steps, markdown fences, or any text outside the JSON object.

Required JSON schema:
{{
  "normal_reference": {{
    "object_structure": "short text",
    "normal_texture": "short text",
    "normal_color": "short text",
    "allowed_variations": ["short text"],
    "abnormal_cues": ["short text"]
  }},
  "region_inspection": [
    {{
      "region_id": "G3-01 or full or uncertain",
      "visible_abnormality": "yes/no/uncertain",
      "abnormal_type": "scratch/crack/stain/missing/deformation/contamination/color/shape/other/none/uncertain",
      "evidence_strength": "strong/medium/weak/none/uncertain",
      "support_comparison": "consistent/inconsistent/uncertain",
      "reason": "12 words or fewer"
    }}
  ],
  "option_verification": [
    {{
      "option": "A",
      "direct_visible_evidence": "yes/no/uncertain",
      "supporting_regions": ["region ids"],
      "contradiction": "yes/no/uncertain",
      "evidence_score": 0.0,
      "reason": "12 words or fewer"
    }}
  ],
  "final_answer": "{valid_options}",
  "confidence": 0.0
}}

Set evidence_score from 0 to 1. The final_answer must be one of: {valid_options}.
"""


def build_repair_prompt(raw_response: str, valid_options: list[str]) -> str:
    return f"""Rewrite the following model response into valid JSON only.
Do not add markdown. Keep the same final answer if possible.
The final_answer must be one of: {", ".join(valid_options)}.

Raw response:
{raw_response[:6000]}
"""
