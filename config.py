from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """运行参数集中管理，便于测试时替换模型配置。"""

    model: str = "qwen2.5:1.5b-instruct"
    base_url: str = "http://localhost:11434"
    timeout: float = 60.0
    top_k: int = 5
    excerpt_length: int = 360
    backend: str = "onnx"
    local_model_dir: str = "models/qwen2.5-1.5b-instruct-onnx"
    max_new_tokens: int = 160


@dataclass(frozen=True)
class ConfigError(ValueError):
    """配置值不合法。"""


def load_settings() -> Settings:
    defaults = Settings()
    raw_timeout = os.getenv("OLLAMA_TIMEOUT", str(defaults.timeout))
    raw_top_k = os.getenv("NOTE_RAG_TOP_K", str(defaults.top_k))
    try:
        timeout = float(raw_timeout)
        top_k = int(raw_top_k)
    except ValueError as exc:
        raise ConfigError("OLLAMA_TIMEOUT 必须是数字，NOTE_RAG_TOP_K 必须是整数。") from exc
    if timeout <= 0 or top_k <= 0:
        raise ConfigError("超时时间和候选数量必须大于 0。")
    return Settings(
        model=os.getenv("OLLAMA_MODEL", defaults.model),
        base_url=os.getenv("OLLAMA_BASE_URL", defaults.base_url).rstrip("/"),
        timeout=timeout,
        top_k=top_k,
        excerpt_length=defaults.excerpt_length,
        backend=os.getenv("NOTE_RAG_BACKEND", defaults.backend).strip().lower(),
        local_model_dir=os.getenv("NOTE_RAG_MODEL_DIR", defaults.local_model_dir),
        max_new_tokens=defaults.max_new_tokens,
    )
