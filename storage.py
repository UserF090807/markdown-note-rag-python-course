from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from errors import IndexDataError, NotesFileError

INDEX_VERSION = 1


def ensure_notes_directory(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise NotesFileError(f"笔记目录不存在：{resolved}")
    if not resolved.is_dir():
        raise NotesFileError(f"笔记目录参数不是文件夹：{resolved}")
    return resolved


def discover_markdown_files(notes_dir: Path) -> list[Path]:
    return sorted(
        (path for path in notes_dir.rglob("*.md") if path.is_file()),
        key=lambda path: path.relative_to(notes_dir).as_posix().casefold(),
    )


def read_markdown(path: Path, notes_dir: Path) -> dict[str, Any] | None:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise NotesFileError(f"笔记不是有效的 UTF-8 文本：{path}") from exc
    except OSError as exc:
        raise NotesFileError(f"无法读取笔记 {path}：{exc}") from exc
    if not text.strip():
        return None

    lines = text.splitlines()
    title = ""
    title_index = -1
    for index, line in enumerate(lines):
        match = re.match(r"^#\s+(.+?)\s*#*\s*$", line.strip())
        if match:
            title = match.group(1).strip()
            title_index = index
            break
    if not title:
        title = path.stem
    body = "\n".join(line for index, line in enumerate(lines) if index != title_index).strip()
    return {
        "filename": path.relative_to(notes_dir).as_posix(),
        "title": title,
        "body": body,
    }


def load_index(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise IndexDataError(f"索引文件不存在：{path}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IndexDataError(f"索引文件损坏或无法读取：{path}") from exc
    validate_index(data)
    return data["entries"]


def validate_index(data: Any) -> None:
    if not isinstance(data, dict) or data.get("version") != INDEX_VERSION:
        raise IndexDataError("索引版本无效，请使用 --rebuild 重建。")
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise IndexDataError("索引缺少 entries 列表，请使用 --rebuild 重建。")
    for entry in entries:
        if not isinstance(entry, dict):
            raise IndexDataError("索引条目格式错误，请使用 --rebuild 重建。")
        if not all(isinstance(entry.get(key), str) for key in ("filename", "title", "summary")):
            raise IndexDataError("索引条目缺少文件名、标题或摘要，请重建索引。")
        keywords = entry.get("keywords")
        if not isinstance(keywords, list) or not keywords or not all(
            isinstance(word, str) and word.strip() for word in keywords
        ):
            raise IndexDataError("索引条目的关键词格式错误，请重建索引。")


def save_index(path: Path, entries: list[dict[str, Any]]) -> None:
    data = {"version": INDEX_VERSION, "entries": entries}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    except OSError as exc:
        raise IndexDataError(f"无法保存索引 {path}：{exc}") from exc
