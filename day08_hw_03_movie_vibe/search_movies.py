"""Search the 2026 movie collection with optional Chroma metadata filters."""

import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


BASE_DIR = Path(__file__).parent
OUTPUT_PATH = BASE_DIR / "outputs" / "mission_search_results_2026.json"
PERSIST_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "movies_2026"
MODEL_NAME = "hotchpotch/bekko-embedding-v1-a25m"
RESULT_LIMIT = 3

MISSIONS = [
    {
        "mission": "A",
        "name": "의미 검색",
        "question": "우주를 배경으로 인류가 생존을 위해 도전하는 이야기",
        "where": None,
    },
    {
        "mission": "B",
        "name": "조건 하나 필터링",
        "question": "우주를 배경으로 인류가 생존을 위해 도전하는 이야기",
        "where": {"genres": {"$contains": "SF"}},
    },
    {
        "mission": "C",
        "name": "여러 조건 조합",
        "question": "어두운 분위기의 판타지 또는 SF 영화",
        "where": {
            "$and": [
                {"release_month": {"$gte": 10}},
                {"vote_average": {"$gte": 7.0}},
                {
                    "$or": [
                        {"genres": {"$contains": "SF"}},
                        {"genres": {"$contains": "판타지"}},
                    ]
                },
            ]
        },
    },
]


def make_vector_store():
    """Open the existing persistent Chroma collection with Bekko embeddings."""
    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def search_movies(vector_store, question, where=None, k=RESULT_LIMIT):
    """Return the nearest movies for a question, optionally narrowed by metadata."""
    matches = vector_store.similarity_search_with_score(
        question,
        k=k,
        filter=where,
    )
    return [
        {
            "tmdb_id": document.metadata["tmdb_id"],
            "title": document.metadata["title"],
            "release_date": document.metadata["release_date"],
            "genres": document.metadata["genres"],
            "vote_average": document.metadata["vote_average"],
            "page_content": document.page_content,
            "cosine_distance": float(distance),
        }
        for document, distance in matches
    ]


def run_missions(vector_store):
    results = []
    for mission in MISSIONS:
        results.append(
            {
                **mission,
                "k": RESULT_LIMIT,
                "results": search_movies(
                    vector_store,
                    mission["question"],
                    where=mission["where"],
                ),
            }
        )
    return results


def main():
    vector_store = make_vector_store()
    results = run_missions(vector_store)
    output = {
        "collection": COLLECTION_NAME,
        "embedding_model": MODEL_NAME,
        "distance_metric": "cosine",
        "distance_note": "cosine_distance가 작을수록 질문과 더 가깝습니다.",
        "missions": results,
    }
    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for mission in results:
        print(
            f"미션 {mission['mission']} ({mission['name']}): "
            f"{len(mission['results'])}편"
        )
        for movie in mission["results"]:
            print(
                f"- {movie['title']} | {movie['release_date']} | "
                f"평점 {movie['vote_average']} | "
                f"cosine 거리 {movie['cosine_distance']:.4f}"
            )
    print("저장 위치: outputs/mission_search_results_2026.json")


if __name__ == "__main__":
    main()
