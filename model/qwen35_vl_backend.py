from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass
class GenerationConfig:
    max_new_tokens: int = 1200
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False


class Qwen35VLBackend:
    """Local HuggingFace backend for Qwen3.5-9B vision-language weights."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda",
        dtype: str = "bfloat16",
        trust_remote_code: bool = True,
        enable_thinking: bool = False,
    ) -> None:
        self.model_path = str(model_path)
        self.device = device
        self.dtype_name = dtype
        self.trust_remote_code = trust_remote_code
        self.enable_thinking = enable_thinking
        self.processor: Any = None
        self.model: Any = None
        self.torch: Any = None

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor

        self.torch = torch
        dtype = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get(self.dtype_name.lower(), torch.bfloat16)

        model_cls = self._resolve_model_class()
        self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=self.trust_remote_code)
        kwargs = {
            "torch_dtype": dtype,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.device in {"auto", "cuda"}:
            kwargs["device_map"] = "auto"
        self.model = model_cls.from_pretrained(self.model_path, **kwargs)
        if self.device not in {"auto", "cuda"}:
            self.model.to(self.device)
        self.model.eval()

    def _resolve_model_class(self) -> Any:
        import transformers

        for name in (
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "AutoModelForCausalLM",
        ):
            cls = getattr(transformers, name, None)
            if cls is not None:
                return cls
        raise RuntimeError("No compatible AutoModel class found in transformers.")

    def _input_device(self) -> Any:
        if self.torch is None:
            return None
        try:
            return self.model.get_input_embeddings().weight.device
        except Exception:
            pass
        if self.device == "auto":
            return self.torch.device("cuda" if self.torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda"):
            return self.torch.device(self.device)
        if hasattr(self.model, "device"):
            return self.model.device
        return self.torch.device(self.device)

    def _prepare_inputs(self, text: str, images: list[Image.Image]) -> dict[str, Any]:
        try:
            from qwen_vl_utils import process_vision_info

            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": image} for image in images] + [{"type": "text", "text": text}],
                }
            ]
            image_inputs, video_inputs = process_vision_info(messages)
            return self.processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt")
        except Exception:
            if images:
                try:
                    return self.processor(text=[text], images=images, return_tensors="pt")
                except TypeError as exc:
                    raise RuntimeError(
                        f"The loaded model/processor at {self.model_path!r} does not appear to accept image inputs. "
                        "MMAD C0/C5 requires a vision-language model. Check whether this path points to a VL/Instruct-VL checkpoint."
                    ) from exc
            return self.processor(text=[text], return_tensors="pt")

    def generate(
        self,
        prompt: str,
        image_paths: list[str | Path],
        generation_config: GenerationConfig | None = None,
    ) -> str:
        if self.model is None or self.processor is None:
            self.load()
        cfg = generation_config or GenerationConfig()
        images = [Image.open(path).convert("RGB") for path in image_paths]
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image} for image in images] + [{"type": "text", "text": prompt}],
            }
        ]
        if hasattr(self.processor, "apply_chat_template"):
            try:
                text = self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            placeholders = "\n".join(["<image>"] * len(images))
            text = f"{placeholders}\n{prompt}" if placeholders else prompt

        inputs = self._prepare_inputs(text, images)
        input_device = self._input_device()
        inputs = {k: v.to(input_device) if input_device is not None and hasattr(v, "to") else v for k, v in inputs.items()}
        gen_kwargs = {
            "max_new_tokens": cfg.max_new_tokens,
            "do_sample": cfg.do_sample,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
        }
        if not cfg.do_sample:
            gen_kwargs.pop("temperature", None)
            gen_kwargs.pop("top_p", None)
        with self.torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        input_len = inputs["input_ids"].shape[-1]
        generated = output_ids[:, input_len:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()


class MockBackend:
    """Dry-run backend that avoids loading the large local model."""

    def generate(self, prompt: str, image_paths: list[str | Path], generation_config: GenerationConfig | None = None) -> str:
        return """{
  "normal_reference": {
    "object_structure": "mock normal structure",
    "normal_texture": "mock texture",
    "normal_color": "mock color",
    "allowed_variations": ["mock variation"],
    "abnormal_cues": ["mock cue"]
  },
  "region_inspection": [
    {
      "region_id": "full",
      "visible_abnormality": "uncertain",
      "abnormal_type": "uncertain",
      "evidence_strength": "weak",
      "support_comparison": "uncertain",
      "reason": "dry run"
    }
  ],
  "option_verification": [
    {"option": "A", "direct_visible_evidence": "uncertain", "supporting_regions": ["full"], "contradiction": "no", "evidence_score": 0.51, "reason": "dry run"},
    {"option": "B", "direct_visible_evidence": "uncertain", "supporting_regions": [], "contradiction": "uncertain", "evidence_score": 0.25, "reason": "dry run"},
    {"option": "C", "direct_visible_evidence": "no", "supporting_regions": [], "contradiction": "yes", "evidence_score": 0.10, "reason": "dry run"},
    {"option": "D", "direct_visible_evidence": "no", "supporting_regions": [], "contradiction": "yes", "evidence_score": 0.10, "reason": "dry run"}
  ],
  "final_answer": "A",
  "confidence": 0.51
}"""
