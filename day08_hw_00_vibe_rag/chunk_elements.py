"""Split parsed PDF elements into metadata-preserving chunks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "outputs" / "parsed_elements.jsonl"
OUTPUT_PATH = BASE_DIR / "outputs" / "chunks.jsonl"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 0


def load_elements(input_path: Path = INPUT_PATH) -> list[dict[str, Any]]:
    with input_path.open(encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def normalize_layout_spaces(text: str) -> str:
    """Collapse alignment padding inside lines while keeping line breaks."""
    lines = [re.sub(r"[\t\f\v ]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def chunk_elements(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks: list[dict[str, Any]] = []

    for element in elements:
        content = normalize_layout_spaces(element["content"])
        metadata = {key: value for key, value in element.items() if key != "content"}

        if len(content) <= CHUNK_SIZE:
            pieces = [content]
        else:
            document = Document(page_content=content, metadata=metadata)
            pieces = [chunk.page_content for chunk in splitter.split_documents([document])]

        for piece in pieces:
            chunks.append({**metadata, "content": piece})

    return chunks


def save_chunks(chunks: list[dict[str, Any]], output_path: Path = OUTPUT_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for chunk in chunks:
            output_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main() -> None:
    elements = load_elements()
    chunks = chunk_elements(elements)
    save_chunks(chunks)
    print(f"저장 완료: {OUTPUT_PATH}")
    print(f"파싱 요소 수: {len(elements)}")
    print(f"청크 수: {len(chunks)}")
    print(f"최대 청크 길이: {max(len(chunk['content']) for chunk in chunks)}자")


if __name__ == "__main__":
    main()
