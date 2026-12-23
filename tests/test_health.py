import unittest

from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app


class TestHealthEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("status", data)
        self.assertEqual(data["service"], "documentador-ai-service")
        self.assertIn("model", data)
        self.assertIn("geminiConfigured", data)


def test_ready_returns_503_without_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    client = TestClient(app)
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "GEMINI_NOT_CONFIGURED"


def test_ready_returns_503_when_paused(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "valid_test_key_123456")
    monkeypatch.setenv("PAUSE_ANALYSES", "true")
    get_settings.cache_clear()

    client = TestClient(app)
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["detail"]["reason"] == "SERVICE_PAUSED"


def test_ready_returns_200_when_configured(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "valid_test_key_123456")
    monkeypatch.setenv("PAUSE_ANALYSES", "false")
    get_settings.cache_clear()

    client = TestClient(app)
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


if __name__ == "__main__":
    unittest.main()


def test_startup_warns_without_distinct_fallback(monkeypatch, caplog):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "models/gemini-3.8-flash")
    get_settings.cache_clear()
    with TestClient(app):
        assert "Gemini sin modelos alternativos" in caplog.text
