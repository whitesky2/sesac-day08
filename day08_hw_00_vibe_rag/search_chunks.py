"""Search stored chunks with optional section metadata filtering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from vector_store import create_vector_store


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "outputs" / "search_results.jsonl"
TOP_K = 5

EVALUATION_QUESTIONS = [
    (
        1,
        "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?",
        "고용지원",
    ),
    (
        2,
        "국민내일배움카드로 훈련을 받을 때 근로장려금 수급자는 훈련비를 최대 몇 퍼센트까지 지원받습니까?",
        "고용지원",
    ),
    (3, "창업기숙사 서울센터의 정원은 몇 명입니까?", "고용지원"),
    (
        4,
        "해외일경험지원사업(WELL)으로 호주에 가면 국가별 지원금은 얼마입니까?",
        "고용지원",
    ),
    (5, "청년월세 지원으로 받을 수 있는 임대료 지원 한도는 모두 얼마입니까?", "주거대출"),
]


def search_chunks(
    question: str,
    section: str | None = None,
    title: str | None = None,
    k: int = TOP_K,
    vector_store: Chroma | None = None,
) -> list[tuple[Document, float]]:
    """Return the k closest chunks, optionally restricted by metadata."""
    store = vector_store or create_vector_store()
    filters = {
        key: value
        for key, value in (("section", section), ("title", title))
        if value is not None
    }
    if not filters:
        return store.similarity_search_with_score(question, k=k)
    metadata_filter: dict[str, Any]
    if len(filters) == 1:
        metadata_filter = filters
    else:
        metadata_filter = {"$and": [{key: value} for key, value in filters.items()]}
    return store.similarity_search_with_score(
        question,
        k=k,
        filter=metadata_filter,
    )


def _result_record(
    question_number: int,
    question: str,
    mode: str,
    section_filter: str | None,
    rank: int,
    document: Document,
    distance: float,
) -> dict[str, Any]:
    return {
        "question_number": question_number,
        "question": question,
        "search_mode": mode,
        "section_filter": section_filter,
        "rank": rank,
        "distance": distance,
        "page": document.metadata.get("page"),
        "pdf_page": document.metadata.get("pdf_page"),
        "section": document.metadata.get("section"),
        "title": document.metadata.get("title"),
        "element_type": document.metadata.get("element_type"),
        "subsection": document.metadata.get("subsection"),
        "content": document.page_content,
    }


def evaluate_searches(
    vector_store: Chroma,
) -> list[dict[str, Any]]:
    """Run each evaluation question with and without its section filter."""
    records: list[dict[str, Any]] = []

    for question_number, question, section in EVALUATION_QUESTIONS:
        for mode, section_filter in (
            ("unfiltered", None),
            ("section_filtered", section),
        ):
            results = search_chunks(
                question,
                section=section_filter,
                k=TOP_K,
                vector_store=vector_store,
            )
            for rank, (document, distance) in enumerate(results, start=1):
                if section_filter is not None and document.metadata.get("section") != section_filter:
                    raise ValueError(
                        f"필터 결과의 절 이름이 다릅니다: {document.metadata.get('section')}"
                    )
                records.append(
                    _result_record(
                        question_number,
                        question,
                        mode,
                        section_filter,
                        rank,
                        document,
                        distance,
                    )
                )

    return records


def save_results(
    records: list[dict[str, Any]],
    output_path: Path = OUTPUT_PATH,
) -> None:
    """Write ranked search results as JSON Lines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    vector_store = create_vector_store()
    records = evaluate_searches(vector_store)
    save_results(records)

    print(f"질문 수: {len(EVALUATION_QUESTIONS)}")
    print(f"검색 조건 수: {len(EVALUATION_QUESTIONS) * 2}")
    print(f"상위 검색 개수(k): {TOP_K}")
    print(f"저장 결과 수: {len(records)}")
    print(f"저장 위치: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
