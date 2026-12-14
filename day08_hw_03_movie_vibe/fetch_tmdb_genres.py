"""TMDB 영화 장르 목록을 받아 outputs/에 저장합니다."""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


def main():
    load_dotenv()
    access_token = os.getenv("TMDB_ACCESS_TOKEN")
    print("TMDB_ACCESS_TOKEN 설정 여부:", bool(access_token))

    if not access_token:
        raise SystemExit("8일차 폴더의 .env에 TMDB_ACCESS_TOKEN을 설정하세요.")

    try:
        response = requests.get(
            "https://api.themoviedb.org/3/genre/movie/list",
            headers={"Authorization": f"Bearer {access_token}"},
            params={"language": "ko-KR"},
            timeout=30,
        )
    except requests.RequestException:
        raise SystemExit("TMDB 요청에 실패했습니다. 네트워크 연결을 확인하세요.")

    print("HTTP 상태 코드:", response.status_code)
    if response.status_code != 200:
        raise SystemExit(f"장르 목록 요청이 실패했습니다 (HTTP {response.status_code}).")

    try:
        genres = response.json()["genres"]
    except (ValueError, KeyError, TypeError):
        raise SystemExit("TMDB 응답에서 장르 목록을 읽지 못했습니다.")

    output_path = Path(__file__).parent / "outputs" / "tmdb_genres_ko.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(genres, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("한국어 장르 이름:", ", ".join(genre["name"] for genre in genres))
    print("저장 위치: outputs/tmdb_genres_ko.json")


if __name__ == "__main__":
    main()
