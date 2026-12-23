import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.api.routes.analyze import analyze_repository
from app.core.github_client import RepositoryFilesResult, fetch_repository_files, public_revision
from app.schemas.request import AnalyzeRequest
from app.schemas.response import AnalyzeResponse
from app.services.analyzer import AnalyzerService
from app.services.llm_service import LLMService
from app.services.usage import current_usage, invoke_measured

URL = "https://github.com/team/repo"


def request(**kwargs):
    return AnalyzeRequest(repoUrl=URL, jobId="job", userId="owner", **kwargs)


def message(total):
    return AIMessage(content="summary", usage_metadata={
        "input_tokens": total - 1, "output_tokens": 1, "total_tokens": total,
    })


@pytest.mark.asyncio
async def test_parallel_calls_are_isolated_by_analysis():
    async def run(amount):
        async def analyze(**kwargs):
            async def group():
                model = GenericFakeChatModel(messages=iter([message(amount)]))
                await LLMService(custom_llm=model).summarize_group("group", "repo", "data")
            await asyncio.gather(group(), group())
            return AnalyzeResponse(markdown="doc", tokensUsed=999, durationMs=1, sections=[])

        return await analyze_repository(request(), analyzer=MagicMock(analyze=analyze))

    first, second = await asyncio.gather(run(11), run(35))
    assert first.tokensUsed == 22
    assert second.tokensUsed == 70
    assert len(first.calls) == 2
    assert first.calls[0].inputTokens == 10
    assert first.calls[0].outputTokens == 1
    assert current_usage.get() is None


@pytest.mark.asyncio
async def test_timeout_keeps_partial_calls():
    async def analyze(**kwargs):
        await invoke_measured(AsyncMock(ainvoke=AsyncMock(return_value=message(18))), {}, "test")
        await invoke_measured(MagicMock(ainvoke=asyncio.sleep), 2, "test")

    with pytest.raises(HTTPException) as caught:
        await analyze_repository(request(remainingMs=100), analyzer=MagicMock(analyze=analyze))
    assert caught.value.status_code == 504
    calls = caught.value.detail["calls"]
    assert [call["totalTokens"] for call in calls] == [18, None]
    assert not calls[1]["completed"]
    assert current_usage.get() is None


@pytest.mark.asyncio
async def test_public_revision_pins_blob_fallback():
    repo = MagicMock(private=False, default_branch="main")
    repo.get_branch.return_value.commit.sha = "a" * 40
    repo.get_git_tree.return_value.tree = [MagicMock(path="main.py", type="blob", size=20)]
    repo.get_git_blob.side_effect = RuntimeError()
    repo.get_contents.return_value.decoded_content = b"pass"

    async def analyze(**kwargs):
        await asyncio.to_thread(fetch_repository_files, URL, "")
        return AnalyzeResponse(markdown="doc", tokensUsed=0, durationMs=1, sections=[])

    with patch("app.core.github_client._resolve_repository_with_fallback", return_value=repo):
        assert public_revision(URL) == "a" * 40
        result = await analyze_repository(request(), analyzer=MagicMock(analyze=analyze))
        assert result.commitSha == "a" * 40
        repo.get_git_tree.assert_called_once_with(result.commitSha, recursive=True)
        repo.get_contents.assert_called_once_with("main.py", ref=result.commitSha)
        repo.private = True
        assert public_revision(URL) is None
        with pytest.raises(HTTPException) as caught:
            await analyze_repository(request(), analyzer=MagicMock(analyze=analyze))
        assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_graph_counts_correction_once(monkeypatch):
    monkeypatch.setattr("app.services.analyzer.get_settings", lambda: MagicMock(use_graph=True, analysis_timeout_seconds=30))
    files = RepositoryFilesResult(files={"main.py": "print(42)"}, files_analyzed=1, files_total=1, truncated=False)
    corrected = message(20)
    corrected.content = "## Corrección"
    model = GenericFakeChatModel(messages=iter([message(10), corrected]))
    analyzer = AnalyzerService(LLMService(custom_llm=model))
    with patch("app.services.analyzer.fetch_repository_files", return_value=files):
        result = await analyze_repository(request(), analyzer=analyzer)
    assert [call.totalTokens for call in result.calls] == [10, 20]
    assert result.tokensUsed == 30
