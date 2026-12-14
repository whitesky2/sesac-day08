"""대화로 2026년 개봉 영화를 검색하고 추천합니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import streamlit as st
from recommend_movies import make_chat_model, recommend_movie
from search_movies import make_vector_store


NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_movie_resources():
    """Solar 모델과 Chroma 벡터 DB를 앱 실행 중 재사용합니다."""
    return make_chat_model(), make_vector_store()


def make_reply(question):
    """질문 하나를 6단계 영화 추천 함수에 전달합니다."""
    chat_model, vector_store = load_movie_resources()
    return recommend_movie(
        question,
        chat_model=chat_model,
        vector_store=vector_store,
    )


def format_conditions(conditions):
    """Turn extracted metadata conditions into compact display text."""
    parts = []
    months = conditions.get("release_months")
    if months:
        parts.append("개봉 월 " + ", ".join(f"{month}월" for month in months))
    min_rating = conditions.get("min_vote_average")
    if min_rating is not None:
        parts.append(f"평점 {min_rating:g}점 이상")
    genres = conditions.get("genres_any")
    if genres:
        parts.append("장르 " + " 또는 ".join(genres))
    return " · ".join(parts) if parts else "추가 필터 없음"


def render_recommendation(result):
    """Render movie cards, the recommendation answer, then extracted filters."""
    for movie in result["movies"]:
        with st.container(border=True):
            st.markdown(f"#### {movie['title']}")
            st.caption(
                f"{movie['release_date']} · {' / '.join(movie['genres'])} · "
                f"평점 {movie['vote_average']}"
            )
            _, separator, overview = movie["page_content"].partition("줄거리:")
            st.write(overview.strip() if separator else movie["page_content"])

    st.markdown(result["answer"])

    with st.expander("검색 조건"):
        st.write("검색어:", result["conditions"]["search_query"])
        st.write("필터:", format_conditions(result["conditions"]))


st.set_page_config(page_title="2026 영화 찾기",   # 브라우저 탭에 보이는 제목
                   page_icon=":material/movie:")  # 브라우저 탭에 보이는 아이콘
st.title("2026 개봉 영화 찾기")
st.caption("2026년 개봉 영화에서 이야기와 조건에 맞는 작품을 찾아 추천합니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("보고 싶은 영화의 이야기와 조건을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and "result" in message:
            render_recommendation(message["result"])
        else:
            st.markdown(message["content"])

question = st.chat_input("예: 봄에 개봉한 로맨스 영화 추천해 줘")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            result = make_reply(question)
        render_recommendation(result)
    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "result": result}
    )

st.divider()
st.caption(f"데이터 출처: TMDB. {NOTICE}")
