from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Protocol

from errors import LLMResponseError
from storage import discover_markdown_files, read_markdown, save_index


class ChatClient(Protocol):
    def chat(self, system_prompt: str, user_prompt: str) -> str: ...


SYSTEM_PROMPT = """你是本地 Markdown 笔记索引器。只输出一个 JSON 对象，不要输出 Markdown 代码块。
对象格式为 {"summary":"一句话摘要","keywords":["关键词1","关键词2"]}。
摘要必须准确概括正文且不超过 80 个汉字；关键词给出 2 至 6 个，便于以后检索。"""


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise LLMResponseError("模型没有按约定返回 JSON 摘要。")
    try:
        value = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMResponseError("模型返回的摘要 JSON 无法解析。") from exc
    if not isinstance(value, dict):
        raise LLMResponseError("模型返回的摘要不是 JSON 对象。")
    return value


def validate_entry_fields(value: dict[str, Any]) -> tuple[str, list[str]]:
    summary = value.get("summary")
    keywords = value.get("keywords")
    if not isinstance(summary, str) or not summary.strip():
        raise LLMResponseError("模型摘要缺少 summary 字段。")
    if not isinstance(keywords, list) or not keywords:
        raise LLMResponseError("模型摘要缺少非空的 keywords 列表。")
    words: list[str] = []
    seen: set[str] = set()
    for keyword in keywords:
        if not isinstance(keyword, str):
            raise LLMResponseError("模型返回的关键词不是字符串。")
        word = keyword.strip()[:30]
        folded = word.casefold()
        if word and folded not in seen:
            seen.add(folded)
            words.append(word)
    if not words:
        raise LLMResponseError("模型返回的关键词全部为空。")
    return summary.strip()[:120], words[:8]


def summarize_note(note: dict[str, Any], client: ChatClient) -> dict[str, Any]:
    user_prompt = (
        f"文件名：{note['filename']}\n标题：{note['title']}\n正文：\n{note['body'][:6000]}"
    )
    value = extract_json_object(client.chat(SYSTEM_PROMPT, user_prompt))
    summary, keywords = validate_entry_fields(value)
    return {
        "filename": note["filename"],
        "title": note["title"],
        "summary": summary,
        "keywords": keywords,
    }


def build_index(notes_dir: Path, index_path: Path, client: ChatClient) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in discover_markdown_files(notes_dir):
        note = read_markdown(path, notes_dir)
        if note is not None:
            entries.append(summarize_note(note, client))
    save_index(index_path, entries)
    return entries
