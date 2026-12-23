"""Comprueba los intentos de Gemini desde FastAPI con respuestas HTTP locales."""
import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.github_client import RepositoryFilesResult
from app.main import app


@pytest.fixture
def run_analysis(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "synthetic-key")
    monkeypatch.setenv("AI_SERVICE_SECRET", "synthetic-test-only")
    monkeypatch.setenv("INTERNAL_SECRET", "synthetic-test-only")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash")
    monkeypatch.setenv("PAUSE_ANALYSES", "false")
    monkeypatch.setenv("USE_GRAPH", "true")
    monkeypatch.setattr("app.services.llm_service.TRANSIENT_RETRY_DELAY_SECONDS", 0)
    repo = RepositoryFilesResult(files={"main.py": "print(42)"}, files_analyzed=1, files_total=1, truncated=False)
    monkeypatch.setattr("app.services.analyzer.fetch_repository_files", lambda *args, **kwargs: repo)

    def run(statuses, text="## 1. Propósito\nImprime un número."):
        attempts = []

        async def send(self, request, **kwargs):
            assert request.url.host == "generativelanguage.googleapis.com"
            attempts.append(request.url.path.split("/")[-1].split(":")[0])
            status = statuses[len(attempts) - 1]
            if status == 200:
                payload = {
                    "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 7, "totalTokenCount": 17},
                }
            else:
                reason = "UNAVAILABLE" if status == 503 else "PERMISSION_DENIED"
                payload = {"error": {"code": status, "message": reason, "status": reason}}
            return httpx.Response(status, json=payload, request=request)

        monkeypatch.setattr(httpx.AsyncClient, "send", send)
        with TestClient(app) as client:
            result = client.post("/analyze", headers={"X-Internal-Secret": "synthetic-test-only"},
                                 json={"repoUrl": "https://github.com/example/demo", "jobId": "j", "userId": "u"})
        return result, attempts

    return run


def test_fallback_recovers_after_two_503(run_analysis, monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash,gemini-3.6-flash")
    response, attempts = run_analysis([503, 503, 200])
    assert attempts == ["gemini-3.5-flash", "gemini-3.5-flash", "gemini-3.6-flash"]
    assert response.status_code == 200
    data = response.json()
    assert [call["completed"] for call in data["calls"]] == [False, False, True]
    assert data["tokensUsed"] == 17
    assert "Imprime un número" in data["markdown"]


def test_no_fallback_preserves_failed_calls(run_analysis, monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "")
    response, attempts = run_analysis([503, 503])
    assert attempts == ["gemini-3.5-flash"] * 2
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "AI_UNAVAILABLE"
    assert len(detail["calls"]) == 2


def test_last_configured_model_recovers_without_duplicate_attempts(run_analysis, monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.6-flash,models/gemini-3.6-flash,gemini-3.5-flash-lite",
    )
    response, attempts = run_analysis([503, 503, 503, 503, 200])
    assert response.status_code == 200
    assert attempts == ["gemini-3.8-flash"] * 2 + ["gemini-3.6-flash"] * 2 + ["gemini-3.5-flash-lite"]
    data = response.json()
    assert [call["model"].removeprefix("models/") for call in data["calls"]] == attempts
    assert data["tokensUsed"] == 17


def test_permission_denied_stops_immediately(run_analysis, monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "gemini-3.6-flash")
    response, attempts = run_analysis([403])
    assert attempts == ["gemini-3.5-flash"]
    assert response.status_code == 403


@pytest.mark.parametrize("graph,count", [("true", 2), ("false", 1)])
def test_blank_document_is_never_successful(run_analysis, monkeypatch, graph, count):
    monkeypatch.setenv("USE_GRAPH", graph)
    response, attempts = run_analysis([200] * count, text="   ")
    assert len(attempts) == count
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "AI_UNAVAILABLE"
    assert sum(call["totalTokens"] for call in detail["calls"]) == 17 * count
