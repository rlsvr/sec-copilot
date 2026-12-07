import hashlib
import http.client
import json
import threading
import time
import urllib.request
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.config import Settings

MODEL_PROBE_TIMEOUT_SECONDS = 2.0
PROBE_CACHE_SECONDS = 10.0
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class _TimeoutEmbeddingClient:
    """Add a default timeout to SDK calls that accept a ``timeout`` kwarg.

    shortcut: langchain-google-genai has no timeout option for embeddings (its
    ``request_options`` field is unused in 2.1.x), so this wraps the SDK client.
    Drop the wrapper when the package accepts a timeout directly; the test
    ``test_gemini_embeddings_pass_timeout_to_sdk`` will fail loudly if the
    underlying call signature stops accepting ``timeout``.
    """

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


def _get_json(
    url: str,
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
) -> Any | None:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, headers=headers or {})
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=MODEL_PROBE_TIMEOUT_SECONDS) as response:
            if not 200 <= response.status < 300:
                return None
            return json.loads(response.read())
    # urllib can raise http.client exceptions (IncompleteRead, BadStatusLine) that are not OSError.
    except (OSError, ValueError, http.client.HTTPException):
        return None


def _ollama_model_supports(settings: Settings, model: str, capability: str) -> bool:
    data = _get_json(
        f"{settings.ollama_base_url.rstrip('/')}/api/show",
        payload={"model": model},
    )
    if not isinstance(data, dict):
        return False
    capabilities = data.get("capabilities")
    # Older Ollama builds omit capabilities; a successful lookup is the best check then.
    return capability in capabilities if isinstance(capabilities, list) else True


def _gemini_model_supports(key: str, model: str, method: str) -> bool:
    data = _get_json(
        f"{GEMINI_API_BASE}/models/{model.removeprefix('models/')}",
        {"x-goog-api-key": key},
    )
    if not isinstance(data, dict):
        return False
    methods = data.get("supportedGenerationMethods")
    return method in methods if isinstance(methods, list) else True


def _gemini_key(settings: Settings) -> str:
    return settings.gemini_api_key.get_secret_value().strip() if settings.gemini_api_key else ""


def _probe_models(settings: Settings) -> bool:
    if settings.llm_provider == "ollama":
        return _ollama_model_supports(
            settings, settings.ollama_chat_model, "completion"
        ) and _ollama_model_supports(settings, settings.ollama_embedding_model, "embedding")
    key = _gemini_key(settings)
    return _gemini_model_supports(
        key, settings.gemini_chat_model, "generateContent"
    ) and _gemini_model_supports(key, settings.gemini_embedding_model, "embedContent")


_probe_cache: dict[tuple[str, ...], tuple[float, bool]] = {}
# /ready calls this from the thread pool, so concurrent probes must not race on the dict.
_probe_lock = threading.Lock()


def model_reachable(settings: Settings) -> bool:
    """Ready if the configured models exist and support the required operations."""
    key = (
        settings.llm_provider,
        settings.ollama_base_url,
        settings.ollama_chat_model,
        settings.ollama_embedding_model,
        settings.gemini_chat_model,
        settings.gemini_embedding_model,
        # Credential changes must not reuse an earlier probe result.
        hashlib.sha256(_gemini_key(settings).encode()).hexdigest()[:12],
    )
    now = time.monotonic()
    with _probe_lock:
        cached = _probe_cache.get(key)
        if cached and now - cached[0] < PROBE_CACHE_SECONDS:
            return cached[1]
    reachable = _probe_models(settings)
    with _probe_lock:
        # Only one key per process in practice; evict stale entries so keys cannot grow forever.
        for stale in [k for k, (at, _) in _probe_cache.items() if now - at >= PROBE_CACHE_SECONDS]:
            del _probe_cache[stale]
        _probe_cache[key] = (now, reachable)
    return reachable


def build_models(settings: Settings) -> tuple[BaseChatModel, Embeddings]:
    if settings.llm_provider == "gemini":
        key = _gemini_key(settings)
        if not key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return (
            ChatGoogleGenerativeAI(
                model=settings.gemini_chat_model,
                google_api_key=key,
                timeout=settings.model_timeout_seconds,
                temperature=0,
                max_retries=1,
                # Thinking tokens count toward max_output_tokens on Gemini thinking models.
                max_output_tokens=4096,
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
