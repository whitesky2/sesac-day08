"""Load chunk documents into a persistent Chroma vector store."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from embeddings import create_embeddings


BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "outputs" / "chunks.jsonl"
PERSIST_DIRECTORY = BASE_DIR / "chroma_db"
COLLECTION_NAME = "youth_welfare_2026"


def load_chunks(input_path: Path = CHUNKS_PATH) -> list[dict[str, Any]]:
    """Read chunks from the JSONL file produced by stage two."""
    with input_path.open(encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def chunks_to_documents(chunks: list[dict[str, Any]]) -> list[Document]:
    """Keep chunk text as page content and the remaining fields as metadata."""
    return [
        Document(
            page_content=chunk["content"],
            metadata={key: value for key, value in chunk.items() if key != "content"},
        )
        for chunk in chunks
    ]


def create_chunk_ids(chunks: list[dict[str, Any]]) -> list[str]:
    """Create stable IDs from canonical JSON so repeated ingestion upserts."""
    ids = []
    for chunk in chunks:
        canonical_chunk = json.dumps(
            chunk,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        ids.append(hashlib.sha256(canonical_chunk.encode("utf-8")).hexdigest())
    return ids


def create_vector_store() -> Chroma:
    """Create or reopen the persistent cosine-distance Chroma collection."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=create_embeddings(),
        persist_directory=str(PERSIST_DIRECTORY),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def ingest_chunks() -> tuple[int, int, int]:
    """Upsert the stage-two chunks and return input, unique-ID, and stored counts."""
    chunks = load_chunks()
    documents = chunks_to_documents(chunks)
    ids = create_chunk_ids(chunks)

    vector_store = create_vector_store()
    existing_ids = set(vector_store.get(include=[])["ids"])
    stale_ids = existing_ids - set(ids)
    if stale_ids:
        vector_store.delete(ids=sorted(stale_ids))
    vector_store.add_documents(documents=documents, ids=ids)
    stored_count = len(vector_store.get(include=[])["ids"])

    return len(chunks), len(set(ids)), stored_count


def main() -> None:
    chunk_count, unique_id_count, stored_count = ingest_chunks()
    print(f"입력 청크 수: {chunk_count}")
    print(f"고유 ID 수: {unique_id_count}")
    print(f"Chroma 저장 레코드 수: {stored_count}")


if __name__ == "__main__":
    main()
