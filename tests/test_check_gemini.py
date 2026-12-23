"""Pruebas aisladas del selector, el diagnóstico y las respuestas vacías."""
import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.check_gemini import check_model, generate
from app.config import Settings
from app.core.exceptions import AiUnavailableException
from app.graph.nodes import validate_node
from app.services.llm_service import LLMService


def test_unique_candidates():
    settings = Settings(
        _env_file=None, environment="development", gemini_model=" models/primary ",
        gemini_fallback_models=["primary", "models/second", "second", "third"],
    )
    assert settings.gemini_candidates == ["primary", "second", "third"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status,methods,expected", [
    (200, ["generateContent"], True),
    (200, ["embedContent"], False),
    (404, [], False),
    (403, [], False),
])
async def test_catalog(status, methods, expected):
    def handler(request):
        assert request.url.path == "/v1beta/models/test"
        return httpx.Response(status, json={"supportedGenerationMethods": methods})

    async with httpx.AsyncClient(
        base_url="https://example.test/v1beta/", transport=httpx.MockTransport(handler)
    ) as client:
        assert await check_model(client, "test") is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("count,expected", [(6, True), (1, False)])
async def test_synthetic_document(monkeypatch, count, expected):
    text = "\n".join(f"## {i}. Sección\nEjemplo." for i in range(1, count + 1))
    monkeypatch.setattr(LLMService, "_build_llm", lambda self, name: FakeListChatModel(responses=[text]))
    assert await generate("test") is expected


def test_empty_after_correction_is_not_a_document():
    assert LLMService._extract_text_from_ai_message([{"type": "image"}]) == ""
    assert not validate_node({"document": "", "attempts": 1})["is_valid"]
    with pytest.raises(AiUnavailableException):
        validate_node({"document": "  ", "attempts": 2})

@pytest.mark.asyncio
@pytest.mark.parametrize("second", ["", "## 1. Resultado\nContenido recuperado."])
async def test_empty_generation_is_retried_once(second):
    from unittest.mock import patch

    from pydantic import SecretStr

    from app.core.github_client import RepositoryFilesResult
    from app.graph.builder import build_analysis_graph
    from app.services.usage import Usage, current_usage

    repo = RepositoryFilesResult(files={"app.py": "print(1)"}, files_analyzed=1, files_total=1, truncated=False)
    graph = build_analysis_graph(llm_service=LLMService(custom_llm=FakeListChatModel(responses=["", second])))
    usage = Usage()
    token = current_usage.set(usage)
    try:
        with patch("app.services.analyzer.fetch_repository_files", return_value=repo):
            run = graph.ainvoke({
                "repo_url": "https://github.com/example/demo",
                "github_token": SecretStr("test"), "job_id": "test",
                "attempts": 0, "tokens_used": 0, "summaries": [],
            })
            if second:
                result = await run
                assert result["document"] == second
            else:
                with pytest.raises(AiUnavailableException):
                    await run
        assert len(usage.calls) == 2
    finally:
        current_usage.reset(token)
