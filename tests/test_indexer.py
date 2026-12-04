from pathlib import Path

import pytest

from app.indexer import parse_markdown


def test_parse_markdown_normalizes_ticker_and_accepts_crlf(tmp_path: Path):
    filing = tmp_path / "filing.md"
    filing.write_bytes(
        b"---\r\nticker: nvda\r\nfiling_type: 10-K\r\nperiod: FY2025\r\nsection: Risk Factors\r\n---\r\n\r\nExcerpt."
    )
    doc = parse_markdown(filing)
    assert doc.metadata["ticker"] == "NVDA"
    assert doc.page_content == "Excerpt."


def test_parse_markdown_rejects_empty_required_field(tmp_path: Path):
    filing = tmp_path / "empty.md"
    filing.write_text(
        "---\nticker: \nfiling_type: 10-K\nperiod: FY2025\nsection: Risk Factors\n---\nBody",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing or empty"):
        parse_markdown(filing)
