import urllib.request
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.config import Settings

MODEL_PROBE_TIMEOUT_SECONDS = 2.0


class _TimeoutEmbeddingClient:
    def __init__(self, client: Any, timeout: float):
        self._client = client
        self._timeout = timeout

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def embed_content(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self._timeout
        return self._client.embed_content(*args, **kwargs)

    def batch_embed_contents(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self._timeout
        return self._client.batch_embed_contents(*args, **kwargs)


def _build_gemini_embeddings(settings: Settings, key: str) -> Embeddings:
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=key,
    )
    embeddings.client = _TimeoutEmbeddingClient(embeddings.client, settings.model_timeout_seconds)
    return embeddings


def _http_ok(url: str, headers: dict[str, str] | None = None) -> bool:
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=MODEL_PROBE_TIMEOUT_SECONDS) as response:
            return 200 <= response.status < 300
    except (OSError, ValueError):
        return False


def model_reachable(settings: Settings) -> bool:
    """Cheap provider probe: does the configured backend answer at all right now?"""
    if settings.llm_provider == "ollama":
        return _http_ok(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
    key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    return _http_ok(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1",
        {"x-goog-api-key": key},
    )


def build_models(settings: Settings) -> tuple[BaseChatModel, Embeddings]:
    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key or not settings.gemini_api_key.get_secret_value().strip():
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        key = settings.gemini_api_key.get_secret_value().strip()
        return (
            ChatGoogleGenerativeAI(
                model=settings.gemini_chat_model,
                google_api_key=key,
                timeout=settings.model_timeout_seconds,
                temperature=0,
                max_retries=1,
                max_output_tokens=1024,
            ),
            _build_gemini_embeddings(settings, key),
        )
    return (
        ChatOllama(
            model=settings.ollama_chat_model,
            base_url=settings.ollama_base_url,
            client_kwargs={"timeout": settings.model_timeout_seconds},
            temperature=0,
            num_predict=512,
        ),
        OllamaEmbeddings(
            model=settings.ollama_embedding_model,
            base_url=settings.ollama_base_url,
            client_kwargs={"timeout": settings.model_timeout_seconds},
        ),
    )
