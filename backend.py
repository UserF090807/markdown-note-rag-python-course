from __future__ import annotations

from config import ConfigError, Settings
from llm_client import OllamaClient


def create_client(settings: Settings):
    if settings.backend == "ollama":
        return OllamaClient(settings)
    if settings.backend == "onnx":
        from local_llm import OnnxLocalClient

        return OnnxLocalClient(settings)
    raise ConfigError("NOTE_RAG_BACKEND 只能是 onnx 或 ollama。")
