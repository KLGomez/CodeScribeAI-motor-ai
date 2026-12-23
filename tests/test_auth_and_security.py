from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app, create_app
from app.schemas.request import AnalyzeRequest


def test_secret_masking_in_request_model():
    req = AnalyzeRequest(
        repoUrl="https://github.com/KLGomez/repo",
        githubToken="ghp_super_secret_personal_access_token_12345",
        userId="user-123",
        jobId="job-456",
    )
    # Ensure repr masks the secret
    assert "ghp_super_secret" not in repr(req)
    assert "**********" in repr(req)
    # Ensure raw secret is retrievable via get_secret_value
    assert req.githubToken.get_secret_value() == "ghp_super_secret_personal_access_token_12345"


def test_analyze_forbidden_without_secret():
    client = TestClient(app)
    response = client.post(
        "/analyze",
        json={
            "repoUrl": "https://github.com/KLGomez/repo",
            "githubToken": "token",
            "userId": "user-1",
            "jobId": "job-1",
        },
    )
    assert response.status_code in (403, 422)


def test_analyze_forbidden_with_invalid_secret():
    client = TestClient(app)
    response = client.post(
        "/analyze",
        headers={"X-Internal-Secret": "invalid_unauthorized_secret_99999"},
        json={
            "repoUrl": "https://github.com/KLGomez/repo",
            "githubToken": "token",
            "userId": "user-1",
            "jobId": "job-1",
        },
    )
    assert response.status_code == 403
    assert response.json()["detail"] == "Invalid internal secret"


def test_cors_does_not_permit_arbitrary_origins():
    client = TestClient(app)
    response = client.get(
        "/health",
        headers={"Origin": "https://attacker.evil.com"},
    )
    assert response.status_code == 200
    allow_origin = response.headers.get("access-control-allow-origin")
    assert allow_origin != "*"
    assert allow_origin != "https://attacker.evil.com"


def test_production_hides_docs_redoc_and_openapi(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("AI_SERVICE_SECRET", "a_very_secure_production_secret_32bytes")
    monkeypatch.setenv("GEMINI_API_KEY", "valid_gemini_api_key_1234567890")
    get_settings.cache_clear()

    prod_app = create_app()
    client = TestClient(prod_app)

    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_request_id_header_propagated_and_generated():
    client = TestClient(app)

    res_propagated = client.get("/health", headers={"X-Request-Id": "req-custom-123"})
    assert res_propagated.status_code == 200
    assert res_propagated.headers.get("x-request-id") == "req-custom-123"

    res_generated = client.get("/health")
    assert res_generated.status_code == 200
    assert res_generated.headers.get("x-request-id")
