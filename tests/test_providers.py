from unittest.mock import Mock

from app.config import Settings
from app.providers import build_models


def test_gemini_embeddings_pass_timeout_to_sdk(monkeypatch):
    from app import providers

    sdk_client = Mock()
    sdk_client.embed_content.return_value.embedding.values = [0.1]
    sdk_client.batch_embed_contents.return_value.embeddings = [Mock(values=[0.1]), Mock(values=[0.2])]

    class FakeChat:
        def __init__(self, **kwargs):
            pass

    class FakeEmbeddings:
        def __init__(self, **kwargs):
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            self._embeddings = GoogleGenerativeAIEmbeddings.model_construct(
                model="models/test",
                task_type=None,
                client=sdk_client,
            )

        @property
        def client(self):
            return self._embeddings.client

        @client.setter
        def client(self, value):
            self._embeddings.client = value

        @property
        def async_client(self):
            return self._embeddings.async_client

        @async_client.setter
        def async_client(self, value):
            self._embeddings.async_client = value

        def __getattr__(self, name):
            return getattr(self._embeddings, name)

    monkeypatch.setattr(providers, "ChatGoogleGenerativeAI", FakeChat)
    monkeypatch.setattr(providers, "GoogleGenerativeAIEmbeddings", FakeEmbeddings)
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key="test-key",
        model_timeout_seconds=12,
    )
    _, embeddings = build_models(settings)

    assert embeddings.embed_query("q") == [0.1]
    assert embeddings.embed_documents(["d1", "d2"]) == [[0.1], [0.2]]
    assert sdk_client.embed_content.call_args.kwargs["timeout"] == 12
    assert sdk_client.batch_embed_contents.call_args.kwargs["timeout"] == 12
    embeddings.client.embed_content("request", timeout=None)
    embeddings.client.batch_embed_contents("request", timeout=None)
    assert sdk_client.embed_content.call_args.kwargs["timeout"] == 12
    assert sdk_client.batch_embed_contents.call_args.kwargs["timeout"] == 12
    assert embeddings.client._client is sdk_client


def test_gemini_chat_limits_output_tokens(monkeypatch):
    from app import providers

    captured = {}

    class FakeChat:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(providers, "ChatGoogleGenerativeAI", FakeChat)
    monkeypatch.setattr(providers, "_build_gemini_embeddings", lambda settings, key: object())
    settings = Settings(_env_file=None, llm_provider="gemini", gemini_api_key="test-key")

    providers.build_models(settings)

    assert captured["max_output_tokens"] == 1024


def test_model_reachable_probes_the_configured_provider(monkeypatch):
    from app import providers

    calls = []
    monkeypatch.setattr(
        providers,
        "_http_ok",
        lambda url, headers=None: calls.append((url, headers)) or True,
    )

    ollama = Settings(_env_file=None, llm_provider="ollama", ollama_base_url="http://host:11434/")
    assert providers.model_reachable(ollama)
    assert calls[-1] == ("http://host:11434/api/tags", None)

    gemini = Settings(_env_file=None, llm_provider="gemini", gemini_api_key="secret")
    assert providers.model_reachable(gemini)
    assert calls[-1] == (
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1",
        {"x-goog-api-key": "secret"},
    )


def test_model_probe_treats_transport_errors_as_unreachable(monkeypatch):
    from app import providers

    def offline(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(providers.urllib.request, "urlopen", offline)

    assert providers._http_ok("http://127.0.0.1:1/api/tags") is False
