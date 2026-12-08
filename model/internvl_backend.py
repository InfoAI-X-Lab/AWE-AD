from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from .qwen35_vl_backend import GenerationConfig


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InternVLVLBackend:
    """Local HuggingFace backend for InternVL-style chat models."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda",
        dtype: str = "bfloat16",
        trust_remote_code: bool = True,
        max_num_patches: int = 12,
    ) -> None:
        self.model_path = str(model_path)
        self.device = device
        self.dtype_name = dtype
        self.trust_remote_code = trust_remote_code
        self.max_num_patches = max_num_patches
        self.model: Any = None
        self.tokenizer: Any = None
        self.torch: Any = None
        self.dtype: Any = None

    def load(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.dtype = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get(self.dtype_name.lower(), torch.bfloat16)

        kwargs = {
            "torch_dtype": self.dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.device in {"auto", "cuda"} or self.device.startswith("cuda"):
            kwargs["device_map"] = "auto"

        tokenizer_kwargs = {
            "trust_remote_code": self.trust_remote_code,
            "use_fast": False,
        }
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                fix_mistral_regex=True,
                **tokenizer_kwargs,
            )
        except TypeError:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                **tokenizer_kwargs,
            )
        loaded_with_fallback = False
        try:
            self.model = AutoModel.from_pretrained(self.model_path, **kwargs)
        except FileNotFoundError as exc:
            if "transformers_modules" not in str(exc) or not str(exc).endswith(".py'"):
                raise
            model_cls = self._load_local_remote_code_model_class()
            fallback_kwargs = dict(kwargs)
            fallback_kwargs.pop("device_map", None)
            if not hasattr(model_cls, "all_tied_weights_keys"):
                setattr(model_cls, "all_tied_weights_keys", {})
            self.model = model_cls.from_pretrained(self.model_path, **fallback_kwargs)
            loaded_with_fallback = True
        if loaded_with_fallback and (self.device in {"auto", "cuda"} or self.device.startswith("cuda")):
            self.model.to(self.torch.device("cuda" if self.device in {"auto", "cuda"} else self.device))
        elif self.device not in {"auto", "cuda"} and not self.device.startswith("cuda"):
            self.model.to(self.device)
        self.model.eval()

    def _load_local_remote_code_model_class(self) -> Any:
        """Fallback for broken HF dynamic-module cache with local InternVL weights."""

        src = Path(self.model_path)
        py_files = list(src.glob("*.py"))
        required = src / "modeling_internvl_chat.py"
        if not required.exists():
            raise FileNotFoundError(f"Missing InternVL remote-code file: {required}")

        package_name = re.sub(r"\W+", "_", f"local_internvl_{src.name}").strip("_")
        package_root = Path.home() / ".cache" / "qwen35_mmad_inspector" / "remote_code" / package_name
        package_root.mkdir(parents=True, exist_ok=True)
        (package_root / "__init__.py").write_text("", encoding="utf-8")
        for py_file in py_files:
            (package_root / py_file.name).write_text(py_file.read_text(encoding="utf-8"), encoding="utf-8")

        parent = str(package_root.parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        module = importlib.import_module(f"{package_name}.modeling_internvl_chat")
        model_cls = getattr(module, "InternVLChatModel", None)
        if model_cls is None:
            raise RuntimeError(f"InternVLChatModel not found in {required}")
        return model_cls

    def _target_device(self) -> Any:
        if self.torch is None:
            return None
        if self.device.startswith("cuda"):
            return self.torch.device(self.device)
        if self.device == "auto" or self.device == "cuda":
            return self.torch.device("cuda" if self.torch.cuda.is_available() else "cpu")
        if hasattr(self.model, "device"):
            return self.model.device
        return self.torch.device(self.device)

    @staticmethod
    def _closest_aspect_ratio(aspect_ratio: float, target_ratios: set[tuple[int, int]], width: int, height: int, image_size: int) -> tuple[int, int]:
        best_ratio_diff = float("inf")
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
        return best_ratio

    @classmethod
    def _dynamic_preprocess(
        cls,
        image: Image.Image,
        min_num: int = 1,
        max_num: int = 12,
        image_size: int = 448,
        use_thumbnail: bool = True,
    ) -> list[Image.Image]:
        width, height = image.size
        aspect_ratio = width / height
        target_ratios = {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        }
        target_ratio = cls._closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size)
        target_width = image_size * target_ratio[0]
        target_height = image_size * target_ratio[1]
        blocks = target_ratio[0] * target_ratio[1]
        resized = image.resize((target_width, target_height), Image.Resampling.BICUBIC)
        processed: list[Image.Image] = []
        for i in range(blocks):
            box = (
                (i % (target_width // image_size)) * image_size,
                (i // (target_width // image_size)) * image_size,
                ((i % (target_width // image_size)) + 1) * image_size,
                ((i // (target_width // image_size)) + 1) * image_size,
            )
            processed.append(resized.crop(box))
        if use_thumbnail and len(processed) != 1:
            processed.append(image.resize((image_size, image_size), Image.Resampling.BICUBIC))
        return processed

    def _load_image(self, image_path: str | Path) -> tuple[Any, int]:
        import torch
        from torchvision import transforms
        from torchvision.transforms.functional import InterpolationMode

        transform = transforms.Compose(
            [
                transforms.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                transforms.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        image = Image.open(image_path).convert("RGB")
        tiles = self._dynamic_preprocess(image, max_num=self.max_num_patches, image_size=448, use_thumbnail=True)
        pixel_values = torch.stack([transform(tile) for tile in tiles])
        return pixel_values, len(tiles)

    def generate(
        self,
        prompt: str,
        image_paths: list[str | Path],
        generation_config: GenerationConfig | None = None,
    ) -> str:
        if self.model is None or self.tokenizer is None:
            self.load()
        cfg = generation_config or GenerationConfig()
        device = self._target_device()

        pixel_batches: list[Any] = []
        num_patches_list: list[int] = []
        for image_path in image_paths:
            pixels, num_patches = self._load_image(image_path)
            pixel_batches.append(pixels)
            num_patches_list.append(num_patches)

        pixel_values = None
        question = prompt
        if pixel_batches:
            pixel_values = self.torch.cat(pixel_batches, dim=0).to(device=device, dtype=self.dtype)
            image_prefix = "\n".join(f"Image-{idx}: <image>" for idx in range(1, len(image_paths) + 1))
            question = f"{image_prefix}\n\n{prompt}"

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
            response = self.model.chat(
                self.tokenizer,
                pixel_values,
                question,
                gen_kwargs,
                num_patches_list=num_patches_list if pixel_batches else None,
            )
        return str(response).strip()
