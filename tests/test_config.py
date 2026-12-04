import pytest
from pydantic import ValidationError

from app.config import Settings


def test_chunk_overlap_must_be_less_than_chunk_size():
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP must be smaller"):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


def test_gemini_requires_nonblank_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="GEMINI_API_KEY is required"):
        Settings(_env_file=None, llm_provider="gemini")
    with pytest.raises(ValidationError, match="GEMINI_API_KEY is required"):
        Settings(_env_file=None, llm_provider="gemini", gemini_api_key="   ")
