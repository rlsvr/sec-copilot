from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.config import Settings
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


def _write_filing(tmp_path: Path) -> Settings:
    (tmp_path / "filing.md").write_text(
        "---\nticker: NVDA\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\nSupplier risk details.",
        encoding="utf-8",
    )
    return Settings(_env_file=None, documents_dir=tmp_path, llm_provider="ollama")


class _FakeEmbeddings:
    def __init__(self, order: list[str] | None = None):
        self.order = order

    def embed_documents(self, texts):
        if self.order is not None:
            self.order.append("embed")
        return [[0.1] for _ in texts]


class _FakeStore:
    def __init__(self, order: list[str] | None = None):
        self.ids = []
        self.texts = []
        self.order = order

    def add_embeddings(self, texts, embeddings, metadatas, ids):
        if self.order is not None:
            self.order.append("upsert")
        self.ids = list(ids)
        self.texts = list(texts)


def test_indexing_same_documents_in_different_collections_keeps_distinct_ids(monkeypatch, tmp_path: Path):
    from app import indexer

    settings = _write_filing(tmp_path)
    monkeypatch.setattr(indexer, "get_settings", lambda: settings)
    monkeypatch.setattr(indexer, "build_models", lambda _: (None, _FakeEmbeddings()))
    stores = {}

    def fake_build_vector_store(settings, embeddings):
        from app.storage import collection_name

        collection = collection_name(settings)
        stores.setdefault(collection, _FakeStore())
        return stores[collection]

    monkeypatch.setattr(indexer, "build_vector_store", fake_build_vector_store)
    monkeypatch.setattr(indexer, "index_lock", lambda settings: nullcontext())
    monkeypatch.setattr(indexer, "delete_stale_document_chunks", lambda settings, document_id, ids: 0)

    index_documents()
    settings.ollama_embedding_model = "different-embedding-model"
    index_documents()

    assert len(stores) == 2
    assert all(len(store.ids) == 1 for store in stores.values())
    assert len({next(iter(store.ids)) for store in stores.values()}) == 2


def test_indexing_prunes_only_the_chunks_of_processed_documents(monkeypatch, tmp_path: Path):
    from app import indexer

    settings = _write_filing(tmp_path)
    store = _FakeStore()
    per_document = []
    global_prune = Mock()
    monkeypatch.setattr(indexer, "get_settings", lambda: settings)
    monkeypatch.setattr(indexer, "build_models", lambda _: (None, _FakeEmbeddings()))
    monkeypatch.setattr(indexer, "build_vector_store", lambda settings, embeddings: store)
    monkeypatch.setattr(indexer, "index_lock", lambda settings: nullcontext())
    monkeypatch.setattr(
        indexer,
        "delete_stale_document_chunks",
        lambda settings, document_id, ids: per_document.append((document_id, list(ids))) or 0,
    )
    monkeypatch.setattr(indexer, "delete_stale_chunks", global_prune)

    index_documents()

    assert per_document == [("filing", store.ids)]
    global_prune.assert_not_called()


def test_reset_upserts_before_pruning_without_dropping_the_collection(monkeypatch, tmp_path: Path):
    from app import indexer

    settings = _write_filing(tmp_path)
    order = []
    store = _FakeStore(order)
    pruned = []
    monkeypatch.setattr(indexer, "get_settings", lambda: settings)
    monkeypatch.setattr(indexer, "build_models", lambda _: (None, _FakeEmbeddings(order)))
    monkeypatch.setattr(
        indexer, "build_vector_store", lambda settings, embeddings: order.append("store") or store
    )
    monkeypatch.setattr(indexer, "index_lock", lambda settings: nullcontext())
    monkeypatch.setattr(indexer, "delete_stale_document_chunks", lambda settings, document_id, ids: 0)
    monkeypatch.setattr(
        indexer, "delete_stale_chunks", lambda settings, ids: pruned.append(list(ids)) or 0
    )

    result = index_documents(prune=True)

    assert order == ["embed", "store", "upsert"]
    assert pruned == [store.ids]
    assert result["chunks_pruned"] == 0


def test_indexing_embeds_in_bounded_batches(monkeypatch, tmp_path: Path):
    from app import indexer

    body = "Supplier concentration risk. " * 2000
    (tmp_path / "filing.md").write_text(
        "---\nticker: NVDA\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\n" + body,
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        documents_dir=tmp_path,
        llm_provider="ollama",
        chunk_size=100,
        chunk_overlap=0,
    )
    batch_sizes = []

    class BatchEmbeddings:
        def embed_documents(self, texts):
            batch_sizes.append(len(texts))
            return [[0.1] for _ in texts]

    store = _FakeStore()
    monkeypatch.setattr(indexer, "get_settings", lambda: settings)
    monkeypatch.setattr(indexer, "build_models", lambda _: (None, BatchEmbeddings()))
    monkeypatch.setattr(indexer, "build_vector_store", lambda settings, embeddings: store)
    monkeypatch.setattr(indexer, "index_lock", lambda settings: nullcontext())
    monkeypatch.setattr(indexer, "delete_stale_document_chunks", lambda settings, document_id, ids: 0)

    result = index_documents()

    assert len(batch_sizes) > 1
    assert max(batch_sizes) <= indexer.EMBED_BATCH_SIZE
    assert sum(batch_sizes) == result["chunks_indexed"] == len(store.ids)


def test_parse_markdown_accepts_utf8_bom(tmp_path: Path):
    filing = tmp_path / "filing.md"
    filing.write_bytes(
        b"\xef\xbb\xbf---\nticker: nvda\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\n\nExcerpt."
    )
    doc = parse_markdown(filing)
    assert doc.metadata["ticker"] == "NVDA"


def test_parse_markdown_rejects_empty_required_field(tmp_path: Path):
    filing = tmp_path / "empty.md"
    filing.write_text(
        "---\nticker: \nfiling_type: 10-K\nperiod: FY2025\nsection: Risk Factors\n---\nBody",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing or empty"):
        parse_markdown(filing)
