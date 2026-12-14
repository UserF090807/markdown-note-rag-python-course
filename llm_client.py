from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any

from config import Settings
from errors import LLMResponseError, LLMServiceError, LLMTimeoutError


class OllamaClient:
    """通过本机 HTTP 接口访问 Ollama，只发送非流式聊天请求。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.settings.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0},
        }
        request = urllib.request.Request(
            f"{self.settings.base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.settings.timeout) as response:
                body = response.read().decode("utf-8")
        except (TimeoutError, socket.timeout) as exc:
            raise LLMTimeoutError(
                f"模型响应超时（{self.settings.timeout:g} 秒），请稍后重试或增大 OLLAMA_TIMEOUT。"
            ) from exc
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            finally:
                exc.close()
            raise LLMServiceError(f"Ollama 返回 HTTP {exc.code}：{detail or exc.reason}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise LLMTimeoutError(f"连接模型超时：{exc.reason}") from exc
            raise LLMServiceError(
                "无法连接模型服务。请先运行 `ollama serve`，并确认 OLLAMA_BASE_URL 正确。"
            ) from exc
        except OSError as exc:
            raise LLMServiceError(f"读取模型响应失败：{exc}") from exc

        try:
            data: Any = json.loads(body)
            content = data["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("空回复")
            return content.strip()
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise LLMResponseError("Ollama 返回内容格式不符合 /api/chat 接口约定。") from exc
