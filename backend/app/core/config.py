from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "AI SQL BI Agent"
    app_version: str = "2.0.0"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    allowed_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    # LLM
    openai_api_key: str = Field(default="", repr=False)
    default_llm_model: str = "gpt-4.1-mini"
    allowed_llm_models: str = "gpt-4.1-mini,gpt-5-mini,gpt-4.1,gpt-5"
    llm_timeout_seconds: float = 30.0
    llm_cache_ttl_seconds: int = 600

    # Storage & Execution Guardrails
    session_storage_dir: Path = REPO_ROOT / "data" / "sessions"
    session_ttl_minutes: int = 60
    max_upload_mb: int = 25
    max_download_mb: int = 25
    duckdb_memory_limit: str = "256MB"
    duckdb_threads: int = 2
    query_timeout_seconds: float = 5.0
    max_result_rows: int = 1000
    max_sql_repair_attempts: int = 2

    # Rate Limiting
    rate_limit_default: str = "60/minute"
    rate_limit_ai: str = "20/minute"

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        return value.upper()

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def allowed_models_set(self) -> set[str]:
        return {model.strip() for model in self.allowed_llm_models.split(",") if model.strip()}

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_download_bytes(self) -> int:
        return self.max_download_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
