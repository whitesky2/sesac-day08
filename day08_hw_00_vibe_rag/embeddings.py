from langchain_huggingface import HuggingFaceEmbeddings


def create_embeddings() -> HuggingFaceEmbeddings:
    """Bekko 임베딩 객체를 만들고 반환합니다."""
    return HuggingFaceEmbeddings(
        model_name="hotchpotch/bekko-embedding-v1-a25m",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
