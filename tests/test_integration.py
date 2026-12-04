import os

import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.config import get_settings
from app.indexer import index_documents, make_chunk_id
from app.providers import build_models
from app.storage import build_vector_store, collection_name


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

    base = get_settings()
    configurations = [base.model_copy(deep=True)]
    if base.llm_provider == "gemini":
        if not base.gemini_api_key:
            pytest.skip("Gemini integration requires GEMINI_API_KEY")
        alternate = base.model_copy(deep=True)
        alternate.llm_provider = "ollama"
    else:
        alternate = base.model_copy(deep=True)
        alternate.ollama_embedding_model = f"{base.ollama_embedding_model}:collection-test"
    configurations.append(alternate)

    monkeypatch.setattr("app.config.ROOT_DIR", tmp_path)
    (tmp_path / "filings").mkdir()
    (tmp_path / "filings" / "collection-isolation-check.md").write_text(
        "---\nticker: NVDA\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\n"
        "Collection isolation integration check.",
        encoding="utf-8",
    )

    indexed_ids = []
    snapshots = {}
    try:
        for settings in configurations:
            monkeypatch.setattr("app.indexer.get_settings", lambda settings=settings: settings)
            monkeypatch.setattr("app.indexer.build_models", lambda _, settings=settings: build_models(settings))
            _, embeddings = build_models(settings)
            collection = collection_name(settings)
            chunk_id = make_chunk_id(
                collection, "collection-isolation-check", 0, "Collection isolation integration check."
            )
            indexed_ids.append((settings, chunk_id))
            result = index_documents()
            assert result == {"documents": 1, "chunks_indexed": 1}
            assert chunk_id in [
                make_chunk_id(collection, "collection-isolation-check", i, "Collection isolation integration check.")
                for i in range(result["chunks_indexed"])
            ]
            assert result == {"documents": 1, "chunks_indexed": 1}
            store = build_vector_store(settings, embeddings)
            found = store.similarity_search("Collection isolation integration check", k=1)
            assert found and found[0].metadata["document_id"] == "collection-isolation-check"
            snapshots[collection] = found[0].page_content
    finally:
        for settings, chunk_id in indexed_ids:
            store = build_vector_store(settings, build_models(settings)[1])
            store.delete(ids=[chunk_id], collection_only=True)

    assert len(snapshots) == 2
    assert all(content == "Collection isolation integration check." for content in snapshots.values())
