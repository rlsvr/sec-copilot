import os

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.api import app, get_rag_service
from app.config import get_settings
from app.providers import build_models
from app.storage import build_vector_store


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
def test_model_collections_keep_the_same_filing():
    if os.getenv("RUN_INTEGRATION_TESTS") != "1":
        pytest.skip("Set RUN_INTEGRATION_TESTS=1 to call the configured services")

    settings = get_settings()
    document = Document(
        page_content="Collection isolation integration check.",
        metadata={"document_id": "collection-isolation-check", "ticker": "NVDA"},
    )
    if settings.llm_provider == "gemini" and not settings.gemini_api_key:
        pytest.skip("Gemini integration requires GEMINI_API_KEY")

    original_provider = settings.llm_provider
    original_ollama_model = settings.ollama_embedding_model
    original_gemini_model = settings.gemini_embedding_model
    stores = []
    try:
        for provider, model in (("ollama", original_ollama_model), ("gemini", original_gemini_model)):
            settings.llm_provider = provider
            if provider == "ollama":
                settings.ollama_embedding_model = model
            else:
                settings.gemini_embedding_model = model
            _, embeddings = build_models(settings)
            store = build_vector_store(settings, embeddings)
            store.add_documents([document], ids=[f"integration-{provider}-{model}"])
            result = store.similarity_search("Collection isolation integration check", k=1)
            assert result and result[0].metadata["document_id"] == "collection-isolation-check"
            stores.append(store)
    finally:
        settings.llm_provider = original_provider
        settings.ollama_embedding_model = original_ollama_model
        settings.gemini_embedding_model = original_gemini_model
    get_rag_service.cache_clear()
    assert len(stores) == 2
    for store in stores:
        result = store.similarity_search("Collection isolation integration check", k=1)
        assert result and result[0].metadata["document_id"] == "collection-isolation-check"
        assert result[0].page_content == document.page_content
