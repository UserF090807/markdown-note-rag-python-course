from __future__ import annotations

from typing import Any


def find_candidates(
    entries: list[dict[str, Any]], query: str, top_k: int
) -> list[dict[str, Any]]:
    """按标题、摘要、关键词做不区分英文字母大小写的包含匹配。"""
    needle = query.strip().casefold()
    matched: list[tuple[int, str, dict[str, Any]]] = []
    for entry in entries:
        score = 0
        if needle in entry["title"].casefold():
            score += 3
        if needle in entry["summary"].casefold():
            score += 2
        score += sum(1 for word in entry["keywords"] if needle in word.casefold())
        if score:
            matched.append((score, entry["filename"].casefold(), entry))
    matched.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in matched[:top_k]]


def extract_excerpts(
    body: str, query: str, length: int = 360, maximum: int = 3
) -> list[str]:
    """截取命中段落附近的原文；标记命中时还要保留正文开头。"""
    needle = query.strip().casefold()
    paragraphs = [" ".join(part.split()) for part in body.splitlines() if part.strip()]
    excerpts: list[str] = []
    for paragraph in paragraphs:
        position = paragraph.casefold().find(needle)
        if position < 0:
            continue
        budget = max(length - len(query), 40)
        before = budget // 2
        start = max(0, position - before)
        excerpt = paragraph[start : start + length]
        if excerpt not in excerpts:
            excerpts.append(excerpt)
        if len(excerpts) >= maximum:
            break
    if not excerpts and paragraphs:
        excerpts.append(" ".join(paragraphs)[:length])
    return excerpts
