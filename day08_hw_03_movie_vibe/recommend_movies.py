"""Extract search conditions and recommend only movies found in Chroma."""

import json
import re
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage
from pydantic import BaseModel, Field

from search_movies import make_vector_store, search_movies


BASE_DIR = Path(__file__).parent
DOCUMENTS_PATH = BASE_DIR / "outputs" / "movie_documents_2026.json"
RESULT_LIMIT = 3


class MovieSearchConditions(BaseModel):
    """Semantic query and supported metadata filters extracted from a question."""

    search_query: str = Field(
        description="질문에서 장르·시기·평점 조건을 뺀 이야기의 의미 검색어",
        min_length=1,
    )
    release_months: list[Annotated[int, Field(ge=1, le=12)]] | None = Field(
        default=None,
        description="개봉 월 조건. 봄은 3,4,5월, 여름은 7,8,9월. 조건이 없으면 null",
    )
    min_vote_average: float | None = Field(
        default=None,
        ge=0,
        le=10,
        description="평점 하한. 예: 7점 이상은 7.0. 조건이 없으면 null",
    )
    genres_any: list[str] | None = Field(
        default=None,
        description="이 목록 중 하나라도 포함되는 장르. DB의 장르 이름을 그대로 사용하고 조건이 없으면 null",
    )


class MovieRecommendation(BaseModel):
    """Grounded answer and IDs of the movies it recommends."""

    answer: str = Field(description="검색된 영화만 근거로 쓴 한국어 2~3문장 추천 답변")
    recommended_tmdb_ids: list[int] = Field(
        description="검색 결과 중 답변에서 추천한 영화의 TMDB ID 목록"
    )


def load_available_genres():
    """Read genre labels that actually occur in the saved movie Documents."""
    rows = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))
    return sorted(
        {
            genre
            for row in rows
            for genre in row["metadata"]["genres"]
        }
    )


def make_chat_model():
    """Create the Upstage chat model without printing its credentials."""
    load_dotenv()
    return ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")


def extract_conditions(question, chat_model, available_genres):
    """Use structured output to separate story search text from metadata filters."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "사용자 영화 질문을 검색 조건으로 바꿉니다. "
                "search_query에는 이야기의 배경·사건·분위기만 간결하게 남기고, "
                "metadata 조건은 다른 필드로 분리합니다. "
                "계절은 봄=[3,4,5], 여름=[7,8,9]로 해석합니다. "
                "'N월 이후/부터'는 해당 월을 포함해 12월까지로 해석합니다. "
                "장르는 질문에 장르 조건으로 명시된 경우에만 제공된 목록에서 고릅니다. "
                "우주 배경 같은 이야기 설명만으로 SF 장르 필터를 추론하지 않습니다. "
                "질문에 없는 조건은 null로 둡니다.\n"
                "사용 가능한 장르: {available_genres}",
            ),
            ("human", "{question}"),
        ]
    )
    structured_model = chat_model.with_structured_output(MovieSearchConditions)
    return (prompt | structured_model).invoke(
        {"available_genres": ", ".join(available_genres), "question": question}
    )


def build_where(conditions):
    """Convert extracted conditions into a Chroma metadata where filter."""
    clauses = []

    if conditions.release_months:
        clauses.append({"release_month": {"$in": conditions.release_months}})
    if conditions.min_vote_average is not None:
        clauses.append({"vote_average": {"$gte": conditions.min_vote_average}})
    if conditions.genres_any:
        genre_clauses = [
            {"genres": {"$contains": genre}}
            for genre in conditions.genres_any
        ]
        clauses.append(
            genre_clauses[0]
            if len(genre_clauses) == 1
            else {"$or": genre_clauses}
        )

    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def normalize_months_from_question(question, conditions):
    """Keep season and month-after filters aligned with their literal wording."""
    if "봄" in question:
        conditions.release_months = [3, 4, 5]
    elif "여름" in question:
        conditions.release_months = [7, 8, 9]
    else:
        match = re.search(r"(\d{1,2})월\s*(?:이후|부터)", question)
        if match:
            first_month = int(match.group(1))
            if 1 <= first_month <= 12:
                conditions.release_months = list(range(first_month, 13))


def write_answer(question, conditions, movies, chat_model):
    """Generate a title-bearing recommendation from retrieved movie context only."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "너는 2026년 개봉 영화 추천 도우미다. 한국어로 2~3문장으로 답한다. "
                "반드시 제공된 검색 결과만 근거로 삼고, 제목·사실을 새로 만들지 않는다. "
                "추천할 영화의 제목과 개봉일을 답에 포함하고, 그 영화의 TMDB ID를 반환한다. "
                "검색 결과가 비어 있으면 이 함수는 호출되지 않는다.",
            ),
            (
                "human",
                "사용자 질문:\n{question}\n\n"
                "추출된 조건:\n{conditions}\n\n"
                "검색된 영화만 담은 JSON 컨텍스트:\n{movie_context}",
            ),
        ]
    )
    structured_model = chat_model.with_structured_output(MovieRecommendation)
    movie_context = [
        {
            "tmdb_id": movie["tmdb_id"],
            "title": movie["title"],
            "release_date": movie["release_date"],
            "genres": movie["genres"],
            "vote_average": movie["vote_average"],
            "page_content": movie["page_content"],
        }
        for movie in movies
    ]
    return (prompt | structured_model).invoke(
        {
            "question": question,
            "conditions": conditions.model_dump_json(exclude_none=True),
            "movie_context": json.dumps(movie_context, ensure_ascii=False),
        }
    )


def recommend_movie(question, chat_model=None, vector_store=None):
    """Extract, search, and return a grounded movie recommendation."""
    if chat_model is None:
        chat_model = make_chat_model()
    conditions = extract_conditions(
        question,
        chat_model,
        load_available_genres(),
    )
    if not conditions.search_query.strip():
        conditions.search_query = question
    normalize_months_from_question(question, conditions)

    where = build_where(conditions)
    if vector_store is None:
        vector_store = make_vector_store()
    movies = search_movies(
        vector_store,
        conditions.search_query,
        where=where,
        k=RESULT_LIMIT,
    )

    if not movies:
        answer = MovieRecommendation(
            answer="요청하신 조건에 맞는 영화를 찾지 못했습니다.",
            recommended_tmdb_ids=[],
        )
    else:
        answer = write_answer(question, conditions, movies, chat_model)
        allowed_ids = {movie["tmdb_id"] for movie in movies}
        if not set(answer.recommended_tmdb_ids).issubset(allowed_ids):
            raise ValueError("추천 답에 검색 결과에 없는 영화 ID가 포함됐습니다.")

    return {
        "question": question,
        "conditions": conditions.model_dump(),
        "where": where,
        "movies": movies,
        "answer": answer.answer,
        "recommended_tmdb_ids": answer.recommended_tmdb_ids,
    }


def main():
    question = input("영화 질문을 입력하세요: ").strip()
    if not question:
        raise SystemExit("질문을 입력해야 합니다.")

    result = recommend_movie(question)
    print("검색어:", result["conditions"]["search_query"])
    print("적용 필터:", json.dumps(result["where"], ensure_ascii=False))
    print("추천 답:", result["answer"])
    print("검색된 영화:")
    for movie in result["movies"]:
        print(
            f"- {movie['title']} | {movie['release_date']} | "
            f"{' / '.join(movie['genres'])} | 평점 {movie['vote_average']}"
        )


if __name__ == "__main__":
    main()
