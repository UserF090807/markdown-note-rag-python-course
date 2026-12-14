from __future__ import annotations

import re
from typing import Any

from errors import LLMResponseError
from search import extract_excerpts

NO_RESULT = "笔记中没有相关内容"
RAG_SYSTEM_PROMPT = """任务：根据候选材料回答中文问题。只能使用材料，不能使用外部知识。
材料足够时必须概括材料事实，即使问题只是关键词也要回答。输出恰好两行：
第一行写一句基于材料的中文答案；第二行只写 SOURCES: 1。
只有材料完全无关时，第一行才写“笔记中没有相关内容”，第二行写 SOURCES: 无。
不要重复问题或输出标题。"""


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
    if not lines:
        raise LLMResponseError("模型回答缺少约定的 SOURCES 来源行。")
    last_line = lines[-1].strip()
    match = re.search(r"SOURCES\s*[:：]\s*(.+)$", last_line, re.IGNORECASE)
    if match is None:
        raise LLMResponseError("模型回答缺少约定的 SOURCES 来源行。")
    answer_lines = list(lines[:-1])
    answer_before_source = last_line[: match.start()].strip()
    if answer_before_source:
        answer_lines.append(answer_before_source)
    answer = "\n".join(answer_lines).strip()
    if not answer:
        raise LLMResponseError("模型只返回来源，没有返回回答正文。")
    source_text = match.group(1).strip().rstrip("。.!！")
    if source_text in {"无", "None", "none", ""}:
        source_ids: list[int] = []
    else:
        normalized = re.sub(r"材料编号\s*=\s*", "", source_text)
        parts = [part.strip() for part in re.split(r"[,，、\s]+", normalized) if part.strip()]
        if not parts or not all(part.isdigit() for part in parts):
            raise LLMResponseError("模型来源行不是合法的材料编号。")
        source_ids = [int(part) for part in parts]
    return answer, source_ids
