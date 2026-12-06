from pathlib import Path

import pytest

from app.config import Settings
from app.indexer import index_documents, load_manifest, make_chunk_id, parse_markdown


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


def _patch(monkeypatch, indexer, settings, order=None, write=None):
    monkeypatch.setattr(indexer, "get_settings", lambda: settings)
    monkeypatch.setattr(indexer, "build_models", lambda _: (None, _FakeEmbeddings(order)))

    def fake_build_store(settings, embeddings):
        if order is not None:
            order.append("store")

    monkeypatch.setattr(indexer, "build_vector_store", fake_build_store)
    if write is not None:
        monkeypatch.setattr(indexer, "write_index", write)


def test_indexing_same_documents_in_different_collections_keeps_distinct_ids(monkeypatch, tmp_path: Path):
    from app import indexer

    settings = _write_filing(tmp_path)
    captured = []

    def fake_write(settings, **kwargs):
        captured.append(tuple(kwargs["ids"]))
        return 0

    _patch(monkeypatch, indexer, settings, write=fake_write)

    index_documents()
    settings.ollama_embedding_model = "different-embedding-model"
    index_documents()

    assert len(captured) == 2
    assert len(set(captured)) == 2
    assert all(len(ids) == 1 for ids in captured)


def test_indexing_prunes_only_the_chunks_of_processed_documents(monkeypatch, tmp_path: Path):
    from app import indexer

    settings = _write_filing(tmp_path)
    captured = {}

    def fake_write(settings, **kwargs):
        captured.update(kwargs)
        return 3

    _patch(monkeypatch, indexer, settings, write=fake_write)

    result = index_documents()

    assert captured["prune"] is False
    assert captured["ids_by_document"] == {"filing": captured["ids"]}
    assert result == {"documents": 1, "chunks_indexed": 1, "chunks_pruned": 3}


def test_indexing_embeds_and_prepares_storage_before_writing(monkeypatch, tmp_path: Path):
    from app import indexer

    settings = _write_filing(tmp_path)
    order = []

    def fake_write(settings, **kwargs):
        order.append("write")
        return 0

    _patch(monkeypatch, indexer, settings, order=order, write=fake_write)

    index_documents()

    assert order == ["embed", "store", "write"]


def test_reset_requires_a_matching_manifest(monkeypatch, tmp_path: Path):
    from app import indexer

    settings = _write_filing(tmp_path)
    _patch(monkeypatch, indexer, settings, write=lambda settings, **kwargs: 0)

    with pytest.raises(ValueError, match="manifest"):
        index_documents(prune=True)

    (tmp_path / "MANIFEST").write_text("other.md\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest mismatch"):
        index_documents(prune=True)


def test_reset_with_a_matching_manifest_requests_a_global_prune(monkeypatch, tmp_path: Path):
    from app import indexer

    settings = _write_filing(tmp_path)
    (tmp_path / "MANIFEST").write_text("filing.md\n", encoding="utf-8")
    captured = {}

    def fake_write(settings, **kwargs):
        captured.update(kwargs)
        return 1

    _patch(monkeypatch, indexer, settings, write=fake_write)

    result = index_documents(prune=True)

    assert captured["prune"] is True
    assert result["chunks_pruned"] == 1


def test_load_manifest_ignores_comments_and_blank_lines(tmp_path: Path):
    manifest = tmp_path / "MANIFEST"
    manifest.write_text("# comment\n\nfiling.md\n other.md \n", encoding="utf-8")

    assert load_manifest(manifest) == {"filing.md", "other.md"}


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

    captured = {}

    def fake_write(settings, **kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(indexer, "get_settings", lambda: settings)
    monkeypatch.setattr(indexer, "build_models", lambda _: (None, BatchEmbeddings()))
    monkeypatch.setattr(indexer, "build_vector_store", lambda settings, embeddings: None)
    monkeypatch.setattr(indexer, "write_index", fake_write)

    result = index_documents()

    assert len(batch_sizes) > 1
    assert max(batch_sizes) <= indexer.EMBED_BATCH_SIZE
    assert sum(batch_sizes) == result["chunks_indexed"] == len(captured["ids"])


def test_parse_markdown_accepts_utf8_bom(tmp_path: Path):
    filing = tmp_path / "filing.md"
    filing.write_bytes(
        b"\xef\xbb\xbf---\nticker: nvda\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\n\nExcerpt."
    )
    doc = parse_markdown(filing)
    assert doc.metadata["ticker"] == "NVDA"


@pytest.mark.parametrize("prune", [False, True])
def test_indexing_rejects_an_empty_filing_beside_a_valid_one(monkeypatch, tmp_path: Path, prune):
    from app import indexer

    settings = _write_filing(tmp_path)
    (tmp_path / "empty.md").write_text(
        "---\nticker: NVDA\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\n\n",
        encoding="utf-8",
    )
    if prune:
        (tmp_path / "MANIFEST").write_text("filing.md\nempty.md\n", encoding="utf-8")
    written = []
    _patch(monkeypatch, indexer, settings, write=lambda settings, **kwargs: written.append(kwargs) or 0)

    with pytest.raises(ValueError, match="Empty filing body"):
        index_documents(prune=prune)

    assert written == []


def test_chunk_ids_are_per_document_so_adding_a_filing_does_not_renumber_others(monkeypatch, tmp_path: Path):
    from app import indexer

    body = "Supplier concentration risk. " * 40
    (tmp_path / "a-first.md").write_text(
        "---\nticker: AMD\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\n" + body,
        encoding="utf-8",
    )
    (tmp_path / "b-second.md").write_text(
        "---\nticker: NVDA\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\nShort filing.",
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        documents_dir=tmp_path,
        llm_provider="ollama",
        chunk_size=100,
        chunk_overlap=0,
    )
    captured = {}

    def fake_write(settings, **kwargs):
        captured["ids_by_document"] = {k: list(v) for k, v in kwargs["ids_by_document"].items()}
        return 0

    _patch(monkeypatch, indexer, settings, write=fake_write)
    index_documents()
    before = captured["ids_by_document"]["b-second"]

    # A new filing that sorts first gains chunks; the other filing's IDs must not change.
    (tmp_path / "a-another.md").write_text(
        "---\nticker: AAPL\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\n" + body,
        encoding="utf-8",
    )
    index_documents()

    assert captured["ids_by_document"]["b-second"] == before


def test_parse_markdown_rejects_empty_required_field(tmp_path: Path):
    filing = tmp_path / "empty.md"
    filing.write_text(
        "---\nticker: \nfiling_type: 10-K\nperiod: FY2025\nsection: Risk Factors\n---\nBody",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing or empty"):
        parse_markdown(filing)


def test_parse_markdown_rejects_duplicate_fields(tmp_path: Path):
    filing = tmp_path / "duplicate.md"
    filing.write_text(
        "---\nticker: NVDA\nticker: AMD\nfiling_type: 10-K\nperiod: FY2025\nsection: Risks\n---\nBody",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate frontmatter"):
        parse_markdown(filing)


def test_parse_markdown_rejects_malformed_lines(tmp_path: Path):
    filing = tmp_path / "malformed.md"
    filing.write_text(
        "---\nticker: NVDA\nperiod FY2025\n---\nBody",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Malformed frontmatter"):
        parse_markdown(filing)
