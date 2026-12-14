"""Answer a question using retrieved youth-welfare chunks as evidence."""

from __future__ import annotations

import re
from functools import lru_cache

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from search_chunks import search_chunks
from vector_store import create_vector_store


load_dotenv()

TOP_K = 5
NO_ANSWER = "안내서에서 확인할 수 없습니다."

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "너는 청년 복지서비스 안내서에 근거해 답하는 도우미다. "
            "아래 검색 자료에 있는 내용만 사용해 한국어로 간결하게 답한다. "
            "각 사실 주장 뒤에는 검색 자료에 표시된 [자료 N] 형식의 근거 ID를 붙인다. "
            "자료에 없는 쪽 번호를 직접 쓰지 않는다. "
            f"검색 자료만으로 답을 확인할 수 없으면 정확히 '{NO_ANSWER}'라고 답한다.",
        ),
        (
            "human",
            "검색 자료:\n{context}\n\n질문: {question}",
        ),
    ]
)

SOURCE_ID_PATTERN = re.compile(r"\[자료\s+(\d+)\]")


@lru_cache(maxsize=1)
def _get_vector_store() -> Chroma:
    """Reuse the local Chroma collection and Bekko embedding object."""
    return create_vector_store()


@lru_cache(maxsize=1)
def _get_chat_model() -> ChatUpstage:
    """Reuse the configured Solar chat model."""
    return ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    )


def _format_context(
    results: list[tuple[Document, float]],
) -> tuple[str, dict[str, int]]:
    context_parts = []
    source_pages: dict[str, int] = {}

    for index, (document, _) in enumerate(results, start=1):
        source_id = f"자료 {index}"
        page = document.metadata["page"]
        source_pages[source_id] = page
        context_parts.append(
            f"[{source_id}]\n"
            f"원본 쪽: {page}\n"
            f"절: {document.metadata.get('section', '')}\n"
            f"제목: {document.metadata.get('title', '')}\n"
            f"본문:\n{document.page_content}"
        )

    return "\n\n".join(context_parts), source_pages


def _replace_source_ids(answer: str, source_pages: dict[str, int]) -> str:
    valid_citation_count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal valid_citation_count
        source_id = f"자료 {match.group(1)}"
        page = source_pages.get(source_id)
        if page is None:
            return ""
        valid_citation_count += 1
        return f"[근거: 원본 {page}쪽]"

    formatted_answer = SOURCE_ID_PATTERN.sub(replace, answer).strip()
    if NO_ANSWER in formatted_answer:
        return NO_ANSWER
    if valid_citation_count == 0:
        return NO_ANSWER
    return formatted_answer


def _matching_title(question: str, vector_store: Chroma) -> str | None:
    """Find a named title or the title of the strongest lexical match."""
    stored = vector_store.get(include=["metadatas", "documents"])
    metadata = stored.get("metadatas", [])
    documents = stored.get("documents", [])
    titles = {item["title"] for item in metadata if item and item.get("title")}
    normalized_question = re.sub(r"\s+", " ", question).strip()
    matches = [title for title in titles if title in normalized_question]
    if matches:
        return max(matches, key=len)

    particles = (
        "입니까", "습니까", "으로", "에서", "에게", "까지", "부터",
        "은", "는", "을", "를", "이", "가", "에", "로", "과", "와", "도",
    )
    terms = set()
    for token in re.findall(r"[가-힣A-Za-z0-9]+", question):
        term = token.lower()
        for particle in particles:
            if term.endswith(particle) and len(term) > len(particle) + 1:
                term = term[: -len(particle)]
                break
        if len(term) >= 2:
            terms.add(term)

    title_scores: dict[str, int] = {}
    for item, document in zip(metadata, documents):
        if not item or not item.get("title") or not document:
            continue
        searchable_text = re.sub(
            r"[^가-힣a-z0-9]+",
            "",
            f"{item['title']} {document}".lower(),
        )
        score = sum(
            re.sub(r"[^가-힣a-z0-9]+", "", term) in searchable_text
            for term in terms
        )
        title = item["title"]
        title_scores[title] = max(title_scores.get(title, 0), score)

    if not title_scores:
        return None
    best_score = max(title_scores.values())
    best_titles = [title for title, score in title_scores.items() if score == best_score]
    return best_titles[0] if best_score >= 2 and len(best_titles) == 1 else None


def answer_question(question: str) -> str:
    """Search the top five chunks and answer with verified original-page citations."""
    vector_store = _get_vector_store()
    title = _matching_title(question, vector_store)
    results = search_chunks(
        question,
        k=TOP_K,
        title=title,
        vector_store=vector_store,
    )
    if not results:
        return NO_ANSWER

    context, source_pages = _format_context(results)
    messages = ANSWER_PROMPT.format_messages(
        context=context,
        question=question,
    )
    response = _get_chat_model().invoke(messages)
    return _replace_source_ids(str(response.content), source_pages)
