from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from errors import IndexDataError, LLMResponseError, NotesFileError
from indexer import extract_json_object, validate_entry_fields
from rag import NO_RESULT, answer_question, parse_rag_answer
from search import extract_excerpts, find_candidates
from storage import discover_markdown_files, load_index, read_markdown, save_index


class FakeClient:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.reply


class StorageTests(unittest.TestCase):
    def test_only_markdown_is_discovered_and_blank_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.md").write_text("# 标题\n\n正文", encoding="utf-8")
            (root / "empty.md").write_text("  \n", encoding="utf-8")
            (root / "other.txt").write_text("正文", encoding="utf-8")
            self.assertEqual([p.name for p in discover_markdown_files(root)], ["a.md", "empty.md"])
            self.assertIsNone(read_markdown(root / "empty.md", root))
            note = read_markdown(root / "a.md", root)
            self.assertEqual((note["title"], note["body"]), ("标题", "正文"))

    def test_non_utf8_note_has_readable_exception(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "bad.md"
            path.write_bytes(b"\xff\xfe")
            with self.assertRaisesRegex(NotesFileError, "UTF-8"):
                read_markdown(path, root)

    def test_corrupt_index_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            path.write_text("{broken", encoding="utf-8")
            with self.assertRaisesRegex(IndexDataError, "损坏"):
                load_index(path)

    def test_index_round_trip_preserves_chinese(self) -> None:
        entries = [{"filename": "a.md", "title": "标题", "summary": "摘要", "keywords": ["词"]}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data" / "index.json"
            save_index(path, entries)
            self.assertIn("标题", path.read_text(encoding="utf-8"))
            self.assertEqual(load_index(path), entries)


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = [
            {"filename": "a.md", "title": "Python 学习", "summary": "记录函数", "keywords": ["入门"]},
            {"filename": "b.md", "title": "阅读", "summary": "pyTHon 书单", "keywords": ["阅读"]},
        ]

    def test_match_is_case_insensitive_and_ranked(self) -> None:
        result = find_candidates(self.entries, "python", 5)
        self.assertEqual([item["filename"] for item in result], ["a.md", "b.md"])

    def test_synonym_is_not_matched(self) -> None:
        self.assertEqual(find_candidates(self.entries, "编程", 5), [])

    def test_excerpt_contains_hit_or_falls_back_to_beginning(self) -> None:
        body = "第一段。\n这是关于间隔重复的说明。"
        self.assertIn("间隔重复", extract_excerpts(body, "间隔重复")[0])
        self.assertEqual(extract_excerpts(body, "不存在", 4), ["第一段。"])


class ModelFormatTests(unittest.TestCase):
    def test_summary_accepts_fenced_json_and_deduplicates_keywords(self) -> None:
        value = extract_json_object('```json\n{"summary":"一句话","keywords":["A","a"]}\n```')
        self.assertEqual(validate_entry_fields(value), ("一句话", ["A"]))

    def test_summary_missing_fields_is_error(self) -> None:
        with self.assertRaises(LLMResponseError):
            validate_entry_fields({"summary": "只有摘要"})

    def test_rag_answer_returns_only_valid_citations(self) -> None:
        self.assertEqual(parse_rag_answer("回答\nSOURCES: 1，2"), ("回答", [1, 2]))
        self.assertEqual(parse_rag_answer(f"{NO_RESULT}\nSOURCES: 无"), (NO_RESULT, []))

    def test_source_marker_on_same_line_is_accepted(self) -> None:
        parsed = parse_rag_answer("一次番茄钟通常持续 25 分钟。 SOURCES: 1")
        self.assertEqual(parsed, ("一次番茄钟通常持续 25 分钟。", [1]))

    def test_rag_answer_requires_sources(self) -> None:
        with self.assertRaisesRegex(LLMResponseError, "来源"):
            parse_rag_answer("没有按格式回答")

    def test_material_prompt_contains_source_and_policy(self) -> None:
        client = FakeClient("先拆分任务，再设 25 分钟专注。\nSOURCES: 1")
        candidates = [{"filename": "番茄.md"}]
        answer, files = answer_question(
            "番茄", candidates, {"番茄.md": "番茄时段为 25 分钟。"}, client
        )
        self.assertEqual(files, ["番茄.md"])
        self.assertIn("只能使用", client.calls[0][0])
        self.assertIn("番茄.md", client.calls[0][1])


if __name__ == "__main__":
    unittest.main()
