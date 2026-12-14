from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from config import Settings
from errors import LLMResponseError, LLMServiceError


class OnnxLocalClient:
    """在进程内运行 Qwen2.5 ONNX 模型，提供与 OllamaClient 相同的 chat 接口。"""

    def __init__(self, settings: Settings) -> None:
        model_dir = Path(settings.local_model_dir).expanduser().resolve()
        model_path = model_dir / "model_q4.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        if not model_path.is_file() or not tokenizer_path.is_file():
            raise LLMServiceError(
                f"本地 ONNX 模型不完整：{model_dir}。请先运行 python scripts/download_model.py。"
            )
        try:
            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise LLMServiceError(f"加载本地 ONNX 模型失败：{exc}") from exc
        self.settings = settings
        self.end_token_id = self.tokenizer.token_to_id("<|im_end|>")
        past_inputs = [item for item in self.session.get_inputs() if item.name.startswith("past_key_values.")]
        self.past_names = [item.name for item in past_inputs]
        self.empty_pasts = {
            item.name: np.zeros(
                tuple(1 if index == 0 else 0 if isinstance(dim, str) or dim is None else dim for index, dim in enumerate(item.shape)),
                dtype=np.float32,
            )
            for item in past_inputs
        }
        self.present_outputs = [item.name for item in self.session.get_outputs() if item.name.startswith("present.")]

    def _prompt_ids(self, system_prompt: str, user_prompt: str) -> list[int]:
        text = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        ids = self._prompt_ids(system_prompt, user_prompt)
        if not ids:
            raise LLMResponseError("本地模型收到的提示词为空。")
        try:
            generated = self._greedy_generate(ids, self.settings.max_new_tokens)
        except Exception as exc:
            raise LLMServiceError(f"本地模型推理失败：{exc}") from exc
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not text:
            raise LLMResponseError("本地模型返回了空回复。")
        return text

    def _greedy_generate(self, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
        past: dict[str, np.ndarray] = {}
        offset = 0
        for start in range(0, len(prompt_ids), 2048):
            chunk = prompt_ids[start : start + 2048]
            outputs = self._run_chunk(chunk, offset, past)
            offset += len(chunk)
            next_token = self._pick_next(outputs["logits"][0, -1], [])
            past = {
                input_name: outputs[output_name]
                for input_name, output_name in zip(self.past_names, self.present_outputs)
            }

        generated: list[int] = []
        for _ in range(max_new_tokens):
            if next_token == self.end_token_id:
                break
            generated.append(next_token)
            outputs = self._run_chunk([next_token], offset, past)
            offset += 1
            next_token = self._pick_next(outputs["logits"][0, -1], generated)
            past = {
                input_name: outputs[output_name]
                for input_name, output_name in zip(self.past_names, self.present_outputs)
            }
        return generated

    @staticmethod
    def _pick_next(logits: np.ndarray, generated: list[int], penalty: float = 1.15) -> int:
        scores = logits.astype(np.float32, copy=True)
        for token_id in set(generated):
            scores[token_id] /= penalty if scores[token_id] > 0 else 1.0 / penalty
        return int(np.argmax(scores))

    def _run_chunk(
        self, new_ids: list[int], offset: int, past: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        length = len(new_ids)
        total_length = offset + length
        feed: dict[str, Any] = {
            "input_ids": np.asarray([new_ids], dtype=np.int64),
            "attention_mask": np.ones((1, total_length), dtype=np.int64),
            "position_ids": np.arange(offset, total_length, dtype=np.int64)[None, :],
        }
        for name in self.past_names:
            feed[name] = past.get(name, self.empty_pasts[name])
        values = self.session.run(None, feed)
        names = [item.name for item in self.session.get_outputs()]
        return dict(zip(names, values))
