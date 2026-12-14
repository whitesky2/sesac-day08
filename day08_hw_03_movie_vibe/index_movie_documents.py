"""Bekko embeddings with Chroma: persist the 2026 movie Documents."""

import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


BASE_DIR = Path(__file__).parent
DOCUMENTS_PATH = BASE_DIR / "outputs" / "movie_documents_2026.json"
PERSIST_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "movies_2026"
MODEL_NAME = "hotchpotch/bekko-embedding-v1-a25m"


def load_documents():
    rows = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))
    return [
        Document(
            id=str(row["id"]),
            page_content=row["page_content"],
            metadata=row["metadata"],
        )
        for row in rows
    ]


def main():
    documents = load_documents()
    ids = [str(document.id) for document in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("Document ID가 중복됩니다.")

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    vector_store.add_documents(documents, ids=ids)

    stored_count = vector_store._collection.count()
    print("적재한 Document 수:", len(documents))
    print("Chroma 컬렉션 문서 수:", stored_count)
    print("Document ID 중복:", len(ids) - len(set(ids)))
    print("컬렉션:", COLLECTION_NAME)
    print("저장 위치: chroma_db/")

    if stored_count != len(documents):
        raise SystemExit("Chroma 문서 수가 입력 Document 수와 다릅니다.")


if __name__ == "__main__":
    main()
