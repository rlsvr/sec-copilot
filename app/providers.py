from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.config import Settings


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
            ),
            GoogleGenerativeAIEmbeddings(
                model=settings.gemini_embedding_model,
                google_api_key=key,
                request_options={"timeout": settings.model_timeout_seconds},
            ),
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
