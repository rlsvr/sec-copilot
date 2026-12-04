import pytest
from pydantic import ValidationError

from app.config import Settings


def test_gemini_requires_nonblank_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="GEMINI_API_KEY is required"):
        Settings(_env_file=None, llm_provider="gemini")
    with pytest.raises(ValidationError, match="GEMINI_API_KEY is required"):
        Settings(_env_file=None, llm_provider="gemini", gemini_api_key="   ")
