"""2026년 영화 데이터를 LangChain Document로 만들고 JSON으로 저장합니다."""

import json
from datetime import date
from pathlib import Path

from langchain_core.documents import Document


BASE_DIR = Path(__file__).parent
MOVIES_PATH = BASE_DIR / "outputs" / "movies_2026_ko.json"
GENRES_PATH = BASE_DIR / "outputs" / "tmdb_genres_ko.json"
OUTPUT_PATH = BASE_DIR / "outputs" / "movie_documents_2026.json"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_documents(movies, genre_rows):
    genre_names = {genre["id"]: genre["name"] for genre in genre_rows}
    documents = []

    for movie in movies:
        movie_id = movie["id"]
        title = movie["title"]
        release_date = date.fromisoformat(movie["release_date"])
        overview = movie["overview"].strip()

        if release_date.year != 2026:
            raise ValueError(f"2026년 개봉작이 아닙니다: {movie_id}")
        if not overview:
            raise ValueError(f"줄거리가 비어 있습니다: {movie_id}")

        movie_genres = [genre_names[genre_id] for genre_id in movie["genre_ids"]]
        page_content = (
            f"제목: {title}\n"
            f"장르: {' / '.join(movie_genres)}\n"
            f"줄거리: {overview}"
        )
        metadata = {
            "tmdb_id": int(movie_id),
            "title": str(title),
            "release_date": release_date.isoformat(),
            "release_month": release_date.month,
            "genres": movie_genres,
            "vote_average": float(movie["vote_average"]),
            "vote_count": int(movie["vote_count"]),
        }
        documents.append(
            Document(
                id=str(movie_id),
                page_content=page_content,
                metadata=metadata,
            )
        )

    return documents


def main():
    movies = load_json(MOVIES_PATH)
    genre_rows = load_json(GENRES_PATH)
    documents = make_documents(movies, genre_rows)

    document_ids = [document.id for document in documents]
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Document ID가 중복됩니다.")
    if len(documents) != len(movies):
        raise ValueError("영화 수와 Document 수가 다릅니다.")

    serialized_documents = [
        {
            "id": document.id,
            "page_content": document.page_content,
            "metadata": document.metadata,
        }
        for document in documents
    ]
    OUTPUT_PATH.write_text(
        json.dumps(serialized_documents, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("영화 수:", len(movies))
    print("Document 수:", len(documents))
    print("중복 ID:", len(document_ids) - len(set(document_ids)))
    print("첫 Document 제목:", documents[0].metadata["title"])
    print("저장 위치: outputs/movie_documents_2026.json")


if __name__ == "__main__":
    main()
