import hashlib
import json
import threading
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

_store_lock = threading.Lock()


def collection_name(settings: Settings) -> str:
    if settings.llm_provider == "gemini":
        model = settings.gemini_embedding_model
    else:
        model = settings.ollama_embedding_model
    safe_model = "".join(char if char.isalnum() else "_" for char in model).strip("_").lower()
    # The hash keeps models whose sanitized names collide (model-a / model_a) in separate collections.
    digest = hashlib.sha256(f"{settings.llm_provider}:{model}".encode()).hexdigest()[:8]
    return f"sec_filing_chunks__{settings.llm_provider}__{safe_model}__{digest}"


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
            # A fresh database has no langchain tables yet; that means no index.
            tables = conn.execute(
                text(
                    "SELECT to_regclass('langchain_pg_embedding') IS NOT NULL "
                    "AND to_regclass('langchain_pg_collection') IS NOT NULL"
                )
            ).scalar_one()
            if not tables:
                return True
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


_UPSERT_CHUNK = text(
    "INSERT INTO langchain_pg_embedding (id, collection_id, embedding, document, cmetadata) "
    "VALUES (:id, CAST(:collection_id AS uuid), CAST(:embedding AS vector), :document, "
    "CAST(:cmetadata AS jsonb)) "
    "ON CONFLICT (id) DO UPDATE SET collection_id = EXCLUDED.collection_id, "
    "embedding = EXCLUDED.embedding, document = EXCLUDED.document, "
    "cmetadata = EXCLUDED.cmetadata"
)

_DELETE_DOCUMENT_CHUNKS = text(
    "DELETE FROM langchain_pg_embedding e USING langchain_pg_collection c "
    "WHERE e.collection_id = c.uuid AND c.name = :name "
    "AND e.cmetadata ->> 'document_id' = :document_id "
    "AND e.id <> ALL(:keep)"
)

_DELETE_STALE_CHUNKS = text(
    "DELETE FROM langchain_pg_embedding e USING langchain_pg_collection c "
    "WHERE e.collection_id = c.uuid AND c.name = :name "
    "AND e.id <> ALL(:keep)"
)


def _lock_key(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big", signed=True)


def write_index(
    settings: Settings,
    *,
    texts: list[str],
    vectors: list[list[float]],
    metadatas: list[dict[str, Any]],
    ids: list[str],
    ids_by_document: dict[str, list[str]],
    prune: bool = False,
) -> int:
    """Upsert chunks and prune stale ones in one transaction.

    Readers see either the old index or the new one, never a mix, and any failure
    rolls the whole run back. ``prune`` also removes chunks of filings absent from
    this run, so callers must verify the input is the complete corpus first.
    """
    lengths = {len(texts), len(vectors), len(metadatas), len(ids)}
    if len(lengths) != 1:
        raise StorageError("Index write input length mismatch")
    name = collection_name(settings)
    rows = [
        {
            "id": chunk_id,
            "collection_id": None,
            "embedding": str(vector),
            "document": text,
            "cmetadata": json.dumps(metadata),
        }
        for chunk_id, text, vector, metadata in zip(ids, texts, vectors, metadatas)
    ]
    try:
        with _engine(settings.database_url, settings.db_statement_timeout_ms).begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _lock_key(name)})
            conn.execute(
                text(
                    "INSERT INTO langchain_pg_collection (uuid, name, cmetadata) "
                    "VALUES (gen_random_uuid(), :name, '{}'::json) "
                    "ON CONFLICT (name) DO NOTHING"
                ),
                {"name": name},
            )
            collection_id = conn.execute(
                text("SELECT uuid FROM langchain_pg_collection WHERE name = :name"),
                {"name": name},
            ).scalar_one()
            for row in rows:
                row["collection_id"] = str(collection_id)
            conn.execute(_UPSERT_CHUNK, rows)
            pruned = 0
            for document_id, document_ids in ids_by_document.items():
                pruned += conn.execute(
                    _DELETE_DOCUMENT_CHUNKS,
                    {"name": name, "document_id": document_id, "keep": document_ids},
                ).rowcount
            if prune:
                pruned += conn.execute(_DELETE_STALE_CHUNKS, {"name": name, "keep": ids}).rowcount
    except StorageError:
        raise
    except Exception as exc:
        raise StorageError("Index write failed") from exc
    return pruned


def build_vector_store(settings: Settings, embeddings: Embeddings) -> PGVector:
    try:
        # langchain_postgres registers its ORM classes on first construction without a
        # lock, so concurrent first calls raise "Table already defined". Serialize it.
        with _store_lock:
            return PGVector(
                embeddings=embeddings,
                collection_name=collection_name(settings),
                connection=_engine(settings.database_url, settings.db_statement_timeout_ms),
                use_jsonb=True,
                distance_strategy=DistanceStrategy.COSINE,
            )
    except Exception as exc:
        raise StorageError("Vector store initialization failed") from exc
