from functools import lru_cache
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from app.config import Settings
from app.errors import StorageError

POOL_SIZE = 10
MAX_OVERFLOW = 30  # plus POOL_SIZE covers the default 40-thread request pool
POOL_TIMEOUT_SECONDS = 10
CONNECT_TIMEOUT_SECONDS = 5


def collection_name(settings: Settings) -> str:
    if settings.llm_provider == "gemini":
        model = settings.gemini_embedding_model
    else:
        model = settings.ollama_embedding_model
    safe_model = "".join(char if char.isalnum() else "_" for char in model).strip("_").lower()
    return f"sec_filing_chunks__{settings.llm_provider}__{safe_model}"


def engine_args(statement_timeout_ms: int) -> dict[str, Any]:
    return {
        "pool_size": POOL_SIZE,
        "max_overflow": MAX_OVERFLOW,
        "pool_timeout": POOL_TIMEOUT_SECONDS,
        "pool_pre_ping": True,
        "connect_args": {
            "connect_timeout": CONNECT_TIMEOUT_SECONDS,
            "options": f"-c statement_timeout={statement_timeout_ms}",
        },
    }


@lru_cache
def _engine(database_url: str, statement_timeout_ms: int) -> Engine:
    return create_engine(database_url, **engine_args(statement_timeout_ms))


def collection_is_empty(settings: Settings) -> bool:
    try:
        with _engine(settings.database_url, settings.db_statement_timeout_ms).connect() as conn:
            exists = conn.execute(
                text(
                    "SELECT EXISTS ("
                    "SELECT 1 FROM langchain_pg_embedding e "
                    "JOIN langchain_pg_collection c ON c.uuid = e.collection_id "
                    "WHERE c.name = :name)"
                ),
                {"name": collection_name(settings)},
            ).scalar_one()
    except Exception as exc:
        raise StorageError("Collection check failed") from exc
    return not exists


def delete_stale_chunks(settings: Settings, keep_ids: list[str]) -> int:
    """Delete chunks in the active collection that are not part of the current index."""
    try:
        with _engine(settings.database_url, settings.db_statement_timeout_ms).begin() as conn:
            result = conn.execute(
                text(
                    "DELETE FROM langchain_pg_embedding e "
                    "USING langchain_pg_collection c "
                    "WHERE e.collection_id = c.uuid AND c.name = :name "
                    "AND e.id <> ALL(:keep)"
                ),
                {"name": collection_name(settings), "keep": keep_ids},
            )
    except Exception as exc:
        raise StorageError("Stale chunk cleanup failed") from exc
    return result.rowcount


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
            connection=_engine(settings.database_url, settings.db_statement_timeout_ms),
            use_jsonb=True,
            distance_strategy=DistanceStrategy.COSINE,
            pre_delete_collection=pre_delete_collection,
        )
    except Exception as exc:
        raise StorageError("Vector store initialization failed") from exc
