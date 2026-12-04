import os

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import get_settings
from app.indexer import index_documents, make_chunk_id
from app.storage import build_vector_store, collection_name


class _FakeEmbeddings:
    """Deterministic local vectors: this test checks Postgres collection isolation, not model quality."""

    dimensions = 8

    def embed_documents(self, texts):
        return [[float(len(text) % 7)] * self.dimensions for text in texts]

    def embed_query(self, text):
        return [float(len(text) % 7)] * self.dimensions


def _text(tmp_path):
    (tmp_path / "filings").mkdir()
    (tmp_path / "filings" / "collection-isolation-check.md").write_text(
        "---\nticker: NVDA\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\n"
        "Collection isolation integration check.",
        encoding="utf-8",
    )


@pytest.mark.integration
def test_real_rag_api():
    if os.getenv("RUN_INTEGRATION_TESTS") != "1":
        pytest.skip("Set RUN_INTEGRATION_TESTS=1 to call the configured services")
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ask",
            json={"question": "What supply-chain risks does NVIDIA describe?", "ticker": "NVDA"},
        )
    assert response.status_code == 200
    assert response.json()["sources"]


@pytest.mark.integration
def test_model_collections_keep_the_same_filing(tmp_path, monkeypatch):
    if os.getenv("RUN_INTEGRATION_TESTS") != "1":
        pytest.skip("Set RUN_INTEGRATION_TESTS=1 to call the configured services")

    _text(tmp_path)
    base = get_settings()
    configurations = []
    for suffix in ("a", "b"):
        settings = base.model_copy(deep=True)
        settings.llm_provider = "ollama"
        settings.ollama_embedding_model = f"collection-isolation-{suffix}"
        settings.documents_dir = tmp_path / "filings"
        configurations.append((settings, _FakeEmbeddings()))

    indexed = []
    chunk_ids = {}
    try:
        for settings, embeddings in configurations:
            monkeypatch.setattr("app.indexer.get_settings", lambda settings=settings: settings)
            monkeypatch.setattr(
                "app.indexer.build_models", lambda _, embeddings=embeddings: (None, embeddings)
            )
            collection = collection_name(settings)
            chunk_ids[collection] = make_chunk_id(
                collection, "collection-isolation-check", 0, "Collection isolation integration check."
            )
            result = index_documents()
            assert result == {"documents": 1, "chunks_indexed": 1, "chunks_pruned": 0}
            indexed.append((settings, embeddings))
            found = build_vector_store(settings, embeddings).similarity_search(
                "Collection isolation integration check", k=1
            )
            assert [doc.metadata["document_id"] for doc in found] == ["collection-isolation-check"]

        assert len(chunk_ids) == 2
        assert len(set(chunk_ids.values())) == 2
        # The second indexing must not have moved or overwritten the first collection's row.
        for settings, embeddings in indexed:
            found = build_vector_store(settings, embeddings).similarity_search(
                "Collection isolation integration check", k=1
            )
            assert [doc.metadata["document_id"] for doc in found] == ["collection-isolation-check"]
    finally:
        for settings, embeddings in indexed:
            build_vector_store(settings, embeddings).delete_collection()
