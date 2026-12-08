from __future__ import annotations

import base64
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

import requests

from .qwen35_vl_backend import GenerationConfig


def load_dotenv(path: str | Path | None) -> None:
    if not path:
        return
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def image_to_data_url(path: str | Path) -> str:
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "image/jpeg"
    encoded = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class SiliconFlowAPIBackend:
    """OpenAI-compatible multimodal chat backend used for quick API demos."""

    def __init__(
        self,
        api_key: str,
        model: str = "Qwen/Qwen3.5-9B",
        base_url: str = "https://api.siliconflow.cn/v1/chat/completions",
        timeout: int = 300,
        max_retries: int = 4,
        enable_thinking: bool = False,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.enable_thinking = enable_thinking

    def generate(
        self,
        prompt: str,
        image_paths: list[str | Path],
        generation_config: GenerationConfig | None = None,
    ) -> str:
        cfg = generation_config or GenerationConfig()
        content: str | list[dict[str, Any]]
        if image_paths:
            content = [{"type": "text", "text": prompt}]
            for path in image_paths:
                content.append({"type": "image_url", "image_url": {"url": image_to_data_url(path)}})
        else:
            content = prompt

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": cfg.max_new_tokens,
            "temperature": cfg.temperature,
            "enable_thinking": self.enable_thinking,
        }
        if cfg.do_sample:
            payload["top_p"] = cfg.top_p

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = requests.post(self.base_url, headers=headers, json=payload, timeout=self.timeout)
                if response.status_code >= 400:
                    raise RuntimeError(f"API error {response.status_code}: {response.text[:1200]}")
                data = response.json()
                message = data["choices"][0].get("message", {})
                return message.get("content") or message.get("reasoning_content") or ""
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2**attempt)
        raise RuntimeError(f"API request failed after {self.max_retries} attempts: {last_error}")

