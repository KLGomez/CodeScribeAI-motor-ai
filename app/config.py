import os
from functools import lru_cache
from typing import List, Union

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

KNOWN_PLACEHOLDERS = {
    "shared_secret",
    "secret",
    "test",
    "change_me",
    "dev_ai_secret_codescribe_local_only",
    "fallback_secret_change_me",
    "your_secret_here",
}


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_FALLBACK_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
ALLOWED_GEMINI_THINKING_LEVELS = ("low", "medium", "high")


def _parse_comma_separated_list(value: Union[List[str], str]) -> List[str]:
    if isinstance(value, str):
        if not value.strip():
            return []
        return [item.strip() for item in value.split(",") if item.strip()]
    return value or []


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "production"
    debug: bool = False
    port: int = 8000

    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_fallback_models: Union[List[str], str] = list(DEFAULT_GEMINI_FALLBACK_MODELS)
    gemini_thinking_level: str = "low"
    gemini_max_output_tokens: int = 8192
    gemini_timeout_seconds: int = 60
    analysis_timeout_seconds: int = 300
    pause_analyses: bool = False

    ai_service_secret: str = ""
    internal_secret: str = ""

    github_fallback_token: str = ""

    # Graph & Observability (M-11, M-12)
    use_graph: bool = True
    debug_graph: bool = False
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""

    # Scope and limit configuration
    max_source_files: int = 20
    max_chars_per_file: int = 6000
    max_bundle_chars: int = 80000
    max_files_per_repo: int = 40
    max_file_size_kb: int = 100

    # Concurrency
    max_concurrent_analyses: int = 3

    # Network & CORS
    cors_origins: Union[List[str], str] = []
    allowed_origins: Union[List[str], str] = []

    @field_validator("cors_origins", "allowed_origins", "gemini_fallback_models", mode="before")
    @classmethod
    def parse_list_fields(cls, value: Union[List[str], str]) -> List[str]:
        return _parse_comma_separated_list(value)

    @field_validator("gemini_model")
    @classmethod
    def normalize_gemini_model(cls, value: str) -> str:
        return value.strip().removeprefix("models/").strip() or DEFAULT_GEMINI_MODEL

    @property
    def gemini_candidates(self) -> list[str]:
        """Respeta el orden y evita consumir intentos con alias repetidos."""
        names = [self.gemini_model, *self.gemini_fallback_models]
        normalized = (name.strip().removeprefix("models/") for name in names)
        return list(dict.fromkeys(name for name in normalized if name))

    @field_validator("gemini_thinking_level")
    @classmethod
    def validate_gemini_thinking_level(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in ALLOWED_GEMINI_THINKING_LEVELS:
            raise ValueError(
                f"[ConfigError] GEMINI_THINKING_LEVEL inválido: '{value}'. "
                f"Valores permitidos: {', '.join(ALLOWED_GEMINI_THINKING_LEVELS)}"
            )
        return normalized

    @model_validator(mode="after")
    def validate_and_normalize(self) -> "Settings":
        # Synchronize ai_service_secret and internal_secret without overriding explicit kwargs
        effective_secret = self.internal_secret or self.ai_service_secret
        self.ai_service_secret = effective_secret
        self.internal_secret = effective_secret

        if not self.gemini_api_key:
            self.gemini_api_key = os.getenv("GOOGLE_API_KEY", "")

        fallback_single = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()
        if fallback_single and "gemini_fallback_models" not in self.model_fields_set:
            self.gemini_fallback_models = [fallback_single] + [
                m for m in self.gemini_fallback_models if m != fallback_single
            ]

        if not self.cors_origins and self.allowed_origins:
            self.cors_origins = list(self.allowed_origins)

        env = (self.environment or "").strip().lower()

        if env == "production":
            if not self.ai_service_secret or self.ai_service_secret.lower() in KNOWN_PLACEHOLDERS or len(self.ai_service_secret) < 16:
                raise ValueError(
                    "[ConfigError] AI_SERVICE_SECRET / INTERNAL_SECRET es obligatorio, no puede ser un placeholder conocido y debe tener al menos 16 caracteres en producción"
                )
            if not self.gemini_api_key or self.gemini_api_key.lower() in KNOWN_PLACEHOLDERS:
                raise ValueError(
                    "[ConfigError] GEMINI_API_KEY o GOOGLE_API_KEY es obligatorio y válido en entorno de producción"
                )
        elif env == "development":
            if not self.ai_service_secret:
                self.ai_service_secret = "dev_ai_secret_codescribe_local_only"
                self.internal_secret = "dev_ai_secret_codescribe_local_only"

        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
