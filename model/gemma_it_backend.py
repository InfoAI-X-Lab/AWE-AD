from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from .qwen35_vl_backend import GenerationConfig


class GemmaITVLBackend:
    """Local HuggingFace backend for Gemma instruction-tuned VLMs."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda",
        dtype: str = "bfloat16",
        trust_remote_code: bool = True,
    ) -> None:
        self.model_path = str(model_path)
        self.device = device
        self.dtype_name = dtype
        self.trust_remote_code = trust_remote_code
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
        if self.device in {"auto", "cuda"} or self.device.startswith("cuda"):
            kwargs["device_map"] = "auto"
        self.model = model_cls.from_pretrained(self.model_path, **kwargs)
        if self.device not in {"auto", "cuda"} and not self.device.startswith("cuda"):
            self.model.to(self.device)
        self.model.eval()

    def _resolve_model_class(self) -> Any:
        import transformers

        for name in (
            "AutoModelForImageTextToText",
            "AutoModelForMultimodalLM",
            "AutoModelForVision2Seq",
            "Gemma4ForConditionalGeneration",
            "Gemma3ForConditionalGeneration",
            "Gemma3nForConditionalGeneration",
            "AutoModelForCausalLM",
        ):
            cls = getattr(transformers, name, None)
            if cls is not None:
                return cls
        raise RuntimeError("No compatible Gemma AutoModel class found in transformers.")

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

    def _image_token(self) -> str:
        tokenizer = getattr(self.processor, "tokenizer", None)
        for owner in (self.processor, tokenizer):
            if owner is None:
                continue
            for attr in ("image_token", "image_soft_token", "boi_token"):
                value = getattr(owner, attr, None)
                if isinstance(value, str) and value:
                    return value
            for token in getattr(owner, "additional_special_tokens", None) or []:
                if isinstance(token, str) and "image" in token.lower():
                    return token
        name = self.model_path.lower()
        return "<image_soft_token>" if "e4b" in name or "3n" in name else "<start_of_image>"

    def _fallback_inputs(self, prompt: str, images: list[Image.Image]) -> dict[str, Any]:
        if images:
            placeholders = "\n".join([self._image_token()] * len(images))
            text = f"{placeholders}\n\n{prompt}"
            try:
                return self.processor(text=[text], images=[images], return_tensors="pt")
            except Exception:
                return self.processor(text=[text], images=images, return_tensors="pt")
        return self.processor(text=[prompt], return_tensors="pt")

    def _prepare_inputs(self, prompt: str, images: list[Image.Image]) -> dict[str, Any]:
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image} for image in images] + [{"type": "text", "text": prompt}],
            }
        ]
        if hasattr(self.processor, "apply_chat_template"):
            try:
                return self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            except (TypeError, ValueError):
                pass
        return self._fallback_inputs(prompt, images)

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
        inputs = self._prepare_inputs(prompt, images)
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
        generated = output_ids[:, input_len:] if output_ids.shape[-1] > input_len else output_ids
        text = self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        if not text:
            text = self.processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        return text
