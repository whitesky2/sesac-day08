"""TMDB에서 줄거리가 있는 2026년 영화를 모아 JSON으로 저장합니다."""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


TARGET_COUNT = 30
MAX_PAGE = 500
API_URL = "https://api.themoviedb.org/3/discover/movie"


def main():
    load_dotenv()
    access_token = os.getenv("TMDB_ACCESS_TOKEN")
    print("TMDB_ACCESS_TOKEN 설정 여부:", bool(access_token))

    if not access_token:
        raise SystemExit("8일차 폴더의 .env에 TMDB_ACCESS_TOKEN을 설정하세요.")

    headers = {"Authorization": f"Bearer {access_token}"}
    base_params = {
        "primary_release_date.gte": "2026-01-01",
        "primary_release_date.lte": "2026-12-31",
        "language": "ko-KR",
        "sort_by": "popularity.desc",
    }

    movies = []
    seen_ids = set()
    skipped_empty_overview = 0
    page = 1
    total_pages = None

    while len(movies) < TARGET_COUNT and page <= MAX_PAGE:
        params = {**base_params, "page": page}
        try:
            response = requests.get(API_URL, headers=headers, params=params, timeout=30)
        except requests.RequestException:
            raise SystemExit("TMDB 요청에 실패했습니다. 네트워크 연결을 확인하세요.")

        print(f"페이지 {page} HTTP 상태 코드:", response.status_code)
        if response.status_code != 200:
            raise SystemExit(f"영화 목록 요청이 실패했습니다 (HTTP {response.status_code}).")

        try:
            data = response.json()
            results = data["results"]
            total_pages = data["total_pages"]
        except (ValueError, KeyError, TypeError):
            raise SystemExit("TMDB 응답에서 영화 목록을 읽지 못했습니다.")

        for movie in results:
            release_date = movie.get("release_date", "")
            if not release_date.startswith("2026-"):
                continue

            overview = movie.get("overview", "")
            if not overview.strip():
                skipped_empty_overview += 1
                continue

            movie_id = movie.get("id")
            if movie_id in seen_ids:
                continue

            seen_ids.add(movie_id)
            movies.append(movie)

        print(f"줄거리 있는 누적 영화 수: {len(movies)}")

        if len(movies) >= TARGET_COUNT:
            break
        if page >= total_pages:
            break
        page += 1

    if len(movies) < TARGET_COUNT:
        raise SystemExit(
            f"줄거리가 있는 영화가 {len(movies)}편뿐입니다. "
            "저장하지 않았습니다."
        )

    output_path = Path(__file__).parent / "outputs" / "movies_2026_ko.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(movies, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("저장 영화 수:", len(movies))
    print("빈 줄거리로 제외한 수:", skipped_empty_overview)
    print("전체 페이지 수:", total_pages)
    print("첫 영화:", movies[0]["title"])
    print("저장 위치: outputs/movies_2026_ko.json")


if __name__ == "__main__":
    main()
