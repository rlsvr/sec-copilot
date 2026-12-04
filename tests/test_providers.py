from app.config import Settings
from app.providers import build_models


def test_gemini_embeddings_accept_timeout_option():
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="test-key",
        model_timeout_seconds=12,
    )
    _, embeddings = build_models(settings)
    assert embeddings.request_options == {"timeout": 12}
