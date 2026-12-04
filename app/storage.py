from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy

from app.config import Settings
from app.errors import StorageError


def collection_name(settings: Settings) -> str:
    if settings.llm_provider == "gemini":
        model = settings.gemini_embedding_model
    else:
        model = settings.ollama_embedding_model
    safe_model = "".join(char if char.isalnum() else "_" for char in model).strip("_").lower()
    return f"sec_filing_chunks__{settings.llm_provider}__{safe_model}"


def build_vector_store(
    settings: Settings,
    embeddings: Embeddings,
    *,
    pre_delete_collection: bool = False,
) -> PGVector:
    try:
        return PGVector(
            embeddings=embeddings,
            collection_name=collection_name(settings),
            connection=settings.database_url,
            use_jsonb=True,
            distance_strategy=DistanceStrategy.COSINE,
            pre_delete_collection=pre_delete_collection,
        )
    except Exception as exc:
        raise StorageError("Vector store initialization failed") from exc
