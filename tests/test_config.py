import pytest

from app.config import Settings


def test_production_fails_without_secret():
    with pytest.raises(ValueError, match="AI_SERVICE_SECRET / INTERNAL_SECRET es obligatorio"):
        Settings(
            environment="production",
            internal_secret="",
            ai_service_secret="",
            gemini_api_key="valid_gemini_api_key_1234567890",
        )


def test_production_fails_with_placeholder_secret():
    with pytest.raises(ValueError, match="AI_SERVICE_SECRET / INTERNAL_SECRET es obligatorio"):
        Settings(
            environment="production",
            internal_secret="shared_secret",
            gemini_api_key="valid_gemini_api_key_1234567890",
        )


def test_production_fails_without_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY o GOOGLE_API_KEY es obligatorio"):
        Settings(
            environment="production",
            internal_secret="a_very_secure_production_secret_32bytes",
            gemini_api_key="",
        )


def test_production_succeeds_with_valid_credentials():
    settings = Settings(
        environment="production",
        internal_secret="a_very_secure_production_secret_32bytes",
        gemini_api_key="a_valid_production_gemini_api_key",
    )
    assert settings.environment == "production"
    assert settings.internal_secret == "a_very_secure_production_secret_32bytes"
    assert settings.gemini_api_key == "a_valid_production_gemini_api_key"


def test_development_defaults_to_local_secret():
    settings = Settings(
        environment="development",
        internal_secret="",
        ai_service_secret="",
        gemini_api_key="",
    )
    assert settings.environment == "development"
    assert settings.ai_service_secret == "dev_ai_secret_codescribe_local_only"


def test_explicit_empty_secret_not_overridden_by_env_internal_secret(monkeypatch):
    monkeypatch.setenv("INTERNAL_SECRET", "env_secret_that_must_not_override_kwarg")
    with pytest.raises(ValueError, match="AI_SERVICE_SECRET / INTERNAL_SECRET es obligatorio"):
        Settings(
            environment="production",
            internal_secret="",
            ai_service_secret="",
            gemini_api_key="valid_gemini_api_key_1234567890",
        )


def test_allowed_origins_copied_to_cors_origins():
    settings = Settings(
        environment="development",
        allowed_origins="https://app.example.com, https://admin.example.com",
    )
    assert settings.allowed_origins == ["https://app.example.com", "https://admin.example.com"]
    assert settings.cors_origins == ["https://app.example.com", "https://admin.example.com"]


def test_gemini_fallback_models_and_singular_env(monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-custom-fallback")
    settings = Settings(environment="development")
    assert settings.gemini_fallback_models[0] == "gemini-custom-fallback"
    assert "gemini-3.6-flash" in settings.gemini_fallback_models
    assert "gemini-3.5-flash-lite" in settings.gemini_fallback_models

    explicit_settings = Settings(
        environment="development",
        gemini_fallback_models="gemini-3.6-flash,gemini-3.8-flash",
    )
    assert explicit_settings.gemini_fallback_models == ["gemini-3.6-flash", "gemini-3.8-flash"]


def test_new_config_defaults():
    settings = Settings(environment="development")
    assert settings.gemini_max_output_tokens == 8192
    assert settings.analysis_timeout_seconds == 300
    assert settings.pause_analyses is False
    assert settings.gemini_thinking_level == "low"


@pytest.mark.parametrize("level", ["low", "medium", "high", "LOW", "Medium"])
def test_gemini_thinking_level_valid_values(level):
    settings = Settings(environment="development", gemini_thinking_level=level)
    assert settings.gemini_thinking_level == level.lower()


@pytest.mark.parametrize("invalid_level", ["minimal", "none", "ultra", ""])
def test_gemini_thinking_level_rejects_invalid_values(invalid_level):
    with pytest.raises(ValueError, match="GEMINI_THINKING_LEVEL inválido"):
        Settings(environment="development", gemini_thinking_level=invalid_level)
