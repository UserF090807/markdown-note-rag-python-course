from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

BASE_URL = (
    "https://hf-mirror.com/onnx-community/Qwen2.5-1.5B-Instruct/resolve/main"
)
FILES = [
    ("model_q4.onnx", "onnx/model_q4.onnx", "70c24509f760fed9a8f50391165c46a87660197028a42c4547763f1c173ddea6"),
    ("tokenizer.json", "tokenizer.json", None),
    ("tokenizer_config.json", "tokenizer_config.json", None),
    ("config.json", "config.json", None),
    ("generation_config.json", "generation_config.json", None),
]


def download(url: str, destination: Path, expected_hash: str | None) -> None:
    if destination.exists():
        if expected_hash is None or file_hash(destination) == expected_hash:
            print(f"已存在：{destination.name}")
            return
        destination.unlink()
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"正在下载 {destination.name}...")
    request = urllib.request.Request(url, headers={"User-Agent": "note-rag-homework/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
    except OSError as exc:
        raise SystemExit(f"下载失败：{exc}。可重新运行本脚本继续。") from exc
    if expected_hash and file_hash(partial) != expected_hash:
        partial.unlink(missing_ok=True)
        raise SystemExit("模型 SHA-256 校验失败，已删除不完整文件。")
    partial.replace(destination)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 Qwen2.5-1.5B-Instruct 的 Q4 ONNX 模型")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/qwen2.5-1.5b-instruct-onnx"),
        help="模型保存目录",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for filename, remote_path, expected_hash in FILES:
        download(f"{BASE_URL}/{remote_path}", output / filename, expected_hash)
    print(f"模型已就绪：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
