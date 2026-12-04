from pathlib import Path

import pytest

from app.indexer import index_documents, make_chunk_id, parse_markdown


def test_make_chunk_id_includes_collection():
    assert make_chunk_id("collection-a", "filing", 0, "Excerpt") != make_chunk_id(
        "collection-b", "filing", 0, "Excerpt"
    )


def test_parse_markdown_normalizes_ticker_and_accepts_crlf(tmp_path: Path):
    filing = tmp_path / "filing.md"
    filing.write_bytes(
        b"---\r\nticker: nvda\r\nfiling_type: 10-K\r\nperiod: FY2025\r\nsection: Risk Factors\r\n---\r\n\r\nExcerpt."
    )
    doc = parse_markdown(filing)
    assert doc.metadata["ticker"] == "NVDA"
    assert doc.page_content == "Excerpt."


def test_indexing_same_documents_in_different_collections_keeps_distinct_ids(monkeypatch, tmp_path: Path):
    from app import indexer
    from app.config import Settings

    (tmp_path / "filing.md").write_text(
        "---\nticker: NVDA\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\nSupplier risk details.",
        encoding="utf-8",
    )
    settings = Settings(_env_file=None, documents_dir=tmp_path, llm_provider="ollama")
    monkeypatch.setattr(indexer, "get_settings", lambda: settings)
    monkeypatch.setattr(indexer, "build_models", lambda _: (None, object()))
    stores = {}

    class FakeStore:
        def __init__(self):
            self.documents = {}

        def add_documents(self, documents, ids):
            self.documents.update(zip(ids, documents))

    def fake_build_vector_store(settings, embeddings, **kwargs):
        from app.storage import collection_name

        collection = collection_name(settings)
        stores.setdefault(collection, FakeStore())
        return stores[collection]

    monkeypatch.setattr(indexer, "build_vector_store", fake_build_vector_store)

    index_documents()
    settings.ollama_embedding_model = "different-embedding-model"
    index_documents()

    assert len(stores) == 2
    assert all(len(store.documents) == 1 for store in stores.values())
    assert {next(iter(store.documents.values())).metadata["document_id"] for store in stores.values()} == {
        "filing"
    }
    assert len({next(iter(store.documents)) for store in stores.values()}) == 2


def test_parse_markdown_rejects_empty_required_field(tmp_path: Path):
    filing = tmp_path / "empty.md"
    filing.write_text(
        "---\nticker: \nfiling_type: 10-K\nperiod: FY2025\nsection: Risk Factors\n---\nBody",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing or empty"):
        parse_markdown(filing)
