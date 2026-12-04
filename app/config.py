from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = Field(default=8000, ge=1, le=65535)
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/sec_rag"
    llm_provider: Literal["gemini", "ollama"] = "ollama"
    gemini_api_key: SecretStr | None = None
    gemini_chat_model: str = "gemini-3.5-flash"
    gemini_embedding_model: str = "models/gemini-embedding-001"
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "qwen2.5:3b"
    ollama_embedding_model: str = "nomic-embed-text"
    chunk_size: int = Field(default=1000, ge=100, le=5000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    retrieval_top_k: int = Field(default=4, ge=1, le=20)
    retrieval_score_threshold: float = Field(default=0.25, ge=0, le=1)
    model_timeout_seconds: float = Field(default=45, gt=0, le=300)
    db_statement_timeout_ms: int = Field(default=15000, ge=1000, le=300000)
    documents_dir: Path = ROOT_DIR / "data" / "filings"

    @model_validator(mode="after")
    def validate_settings(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @model_validator(mode="after")
    def require_gemini_key(self) -> Self:
        if self.llm_provider == "gemini" and not (
            self.gemini_api_key and self.gemini_api_key.get_secret_value().strip()
        ):
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
