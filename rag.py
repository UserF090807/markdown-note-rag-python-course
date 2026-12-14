from __future__ import annotations

import re
from typing import Any

from errors import LLMResponseError
from search import extract_excerpts

NO_RESULT = "笔记中没有相关内容"
RAG_SYSTEM_PROMPT = """你是严格的笔记问答助手。只能使用用户提供的候选笔记材料回答，不能使用外部知识，
也不能补全材料没有说过的结论。候选材料编号对应来源。若材料不足以回答，正文只能写：
笔记中没有相关内容
若可以回答，先给出简洁中文回答，最后另起一行写：SOURCES: 编号
例如 SOURCES: 1,2。没有内容时写 SOURCES: 无。不要输出其他来源格式。"""


def build_materials(
    candidates: list[dict[str, Any]], bodies: dict[str, str], query: str, length: int
) -> str:
    blocks: list[str] = []
    for number, entry in enumerate(candidates, start=1):
        excerpts = extract_excerpts(bodies.get(entry["filename"], ""), query, length)
        material = "\n……\n".join(excerpts) or "（正文为空）"
        blocks.append(
            f"<材料 编号={number} 文件={entry['filename']}>\n{material}\n</材料>"
        )
    return "\n\n".join(blocks)


def answer_question(
    query: str,
    candidates: list[dict[str, Any]],
    bodies: dict[str, str],
    client: Any,
    excerpt_length: int = 360,
) -> tuple[str, list[str]]:
    materials = build_materials(candidates, bodies, query, excerpt_length)
    user_prompt = f"问题：{query}\n\n只能使用以下候选材料：\n\n{materials}"
    raw = client.chat(RAG_SYSTEM_PROMPT, user_prompt)
    answer, source_ids = parse_rag_answer(raw)

    if answer == NO_RESULT:
        if source_ids:
            raise LLMResponseError("模型声称没有相关内容，却同时标注了来源。")
        return NO_RESULT, []
    if not source_ids:
        raise LLMResponseError("模型回答没有按约定标注笔记来源。")
    if any(number < 1 or number > len(candidates) for number in source_ids):
        raise LLMResponseError("模型引用了不存在的候选材料编号。")
    filenames = [
        candidates[number - 1]["filename"] for number in sorted(set(source_ids))
    ]
    return answer, filenames


def parse_rag_answer(raw: str) -> tuple[str, list[int]]:
    lines = raw.strip().splitlines()
    match = re.fullmatch(r"SOURCES\s*[:：]\s*(.+)", lines[-1].strip(), re.IGNORECASE) if lines else None
    if match is None:
        raise LLMResponseError("模型回答缺少约定的 SOURCES 来源行。")
    answer = "\n".join(lines[:-1]).strip()
    if not answer:
        raise LLMResponseError("模型只返回来源，没有返回回答正文。")
    source_text = match.group(1).strip()
    if source_text in {"无", "None", "none", ""}:
        source_ids: list[int] = []
    else:
        parts = [part.strip() for part in re.split(r"[,，、\s]+", source_text) if part.strip()]
        if not parts or not all(part.isdigit() for part in parts):
            raise LLMResponseError("模型来源行不是合法的材料编号。")
        source_ids = [int(part) for part in parts]
    return answer, source_ids
