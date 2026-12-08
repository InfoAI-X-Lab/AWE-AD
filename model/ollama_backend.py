from __future__ import annotations

import base64
import time
from pathlib import Path

import requests

from .qwen35_vl_backend import GenerationConfig


class OllamaVisionBackend:
    """Ollama multimodal chat backend using the local /api/chat endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434/api/chat",
        timeout: int = 300,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    @staticmethod
    def _image_b64(path: str | Path) -> str:
        return base64.b64encode(Path(path).read_bytes()).decode("ascii")

    def generate(
        self,
        prompt: str,
        image_paths: list[str | Path],
        generation_config: GenerationConfig | None = None,
    ) -> str:
        cfg = generation_config or GenerationConfig()
        message: dict = {
            "role": "user",
            "content": prompt,
        }
        if image_paths:
            message["images"] = [self._image_b64(path) for path in image_paths]

        payload = {
            "model": self.model,
            "messages": [message],
            "stream": False,
            "options": {
                "temperature": cfg.temperature,
                "num_predict": cfg.max_new_tokens,
            },
        }
        if cfg.do_sample:
            payload["options"]["top_p"] = cfg.top_p

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = requests.post(self.base_url, json=payload, timeout=self.timeout)
                if response.status_code >= 400:
                    raise RuntimeError(f"Ollama error {response.status_code}: {response.text[:1200]}")
                data = response.json()
                message = data.get("message") or {}
                return str(message.get("content") or data.get("response") or "").strip()
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2**attempt)
        raise RuntimeError(f"Ollama request failed after {self.max_retries} attempts: {last_error}")
