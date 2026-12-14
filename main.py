from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import ConfigError, Settings, load_settings
from errors import InputError, NoteRagError
from indexer import build_index
from backend import create_client
from rag import answer_question
from search import find_candidates
from storage import ensure_notes_directory, load_index, read_markdown


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="扫描 Markdown 笔记，先用文本匹配检索，再让本地模型依据材料回答。"
    )
    parser.add_argument("--notes-dir", type=Path, required=True, help="存放 .md 笔记的目录")
    parser.add_argument("--query", help="要查询的关键词；不填则进入连续查询模式")
    parser.add_argument("--rebuild", action="store_true", help="重新调用模型生成全部索引")
    parser.add_argument("--index-file", type=Path, help="自定义 index.json 路径")
    parser.add_argument("--model", help="Ollama 模型名（默认读取 OLLAMA_MODEL）")
    parser.add_argument("--top-k", type=int, help="最多交给模型的候选数")
    return parser


def settings_from_args(args: argparse.Namespace, defaults: Settings) -> Settings:
    if args.top_k is not None and args.top_k <= 0:
        raise InputError("--top-k 必须大于 0。")
    return Settings(
        model=args.model or defaults.model,
        base_url=defaults.base_url,
        timeout=defaults.timeout,
        top_k=args.top_k or defaults.top_k,
        excerpt_length=defaults.excerpt_length,
    )


def prepare_index(
    notes_dir: Path, index_path: Path, settings: Settings, rebuild: bool
) -> list[dict]:
    if rebuild or not index_path.exists():
        print("正在读取笔记并调用本地模型生成索引...")
        entries = build_index(notes_dir, index_path, create_client(settings))
        print(f"索引已生成：{index_path}（{len(entries)} 篇笔记）")
        return entries
    entries = load_index(index_path)
    print(f"已复用索引：{index_path}（{len(entries)} 篇笔记）")
    return entries


def query_once(
    query: str, entries: list[dict], notes_dir: Path, settings: Settings
) -> None:
    cleaned = query.strip()
    if not cleaned:
        raise InputError("查询词不能为空，请输入关键词。")
    candidates = find_candidates(entries, cleaned, settings.top_k)
    print(f"命中候选：{len(candidates)} 篇")
    if not candidates:
        print("未找到：笔记中没有相关内容（未调用模型）。")
        return
    bodies: dict[str, str] = {}
    for entry in candidates:
        note = read_markdown(notes_dir / entry["filename"], notes_dir)
        bodies[entry["filename"]] = "" if note is None else note["body"]
    print("候选笔记：" + "、".join(entry["filename"] for entry in candidates))
    print("正在让模型依据候选材料整合答案...")
    answer, filenames = answer_question(
        cleaned, candidates, bodies, create_client(settings), settings.excerpt_length
    )
    print("\n回答：" + answer)
    print("引用笔记：" + ("、".join(filenames) if filenames else "无"))


def interactive(entries: list[dict], notes_dir: Path, index_path: Path, settings: Settings) -> None:
    print("输入关键词开始查询；/rebuild 重建索引；/exit 退出。")
    while True:
        try:
            text = input("\n检索> ")
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return
        command = text.strip()
        try:
            if not command:
                print("查询词不能为空。")
            elif command.lower() == "/exit":
                print("已退出。")
                return
            elif command.lower() == "/rebuild":
                entries = prepare_index(notes_dir, index_path, settings, rebuild=True)
            else:
                query_once(command, entries, notes_dir, settings)
        except NoteRagError as exc:
            print(f"处理失败：{exc}")


def run(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        settings = settings_from_args(args, load_settings())
        notes_dir = ensure_notes_directory(args.notes_dir)
        index_path = (args.index_file or notes_dir / "data" / "index.json").resolve()
        entries = prepare_index(notes_dir, index_path, settings, args.rebuild)
        if args.query is not None:
            query_once(args.query, entries, notes_dir, settings)
        else:
            interactive(entries, notes_dir, index_path, settings)
        return 0
    except (ConfigError, NoteRagError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(run())
