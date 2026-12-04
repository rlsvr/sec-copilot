import pytest
from pydantic import ValidationError

from app.config import Settings


def test_gemini_requires_nonblank_api_key():
    with pytest.raises(ValidationError, match="GEMINI_API_KEY is required"):
        Settings(llm_provider="gemini", gemini_api_key="   ")
