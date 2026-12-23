import asyncio
import logging
from functools import lru_cache
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import get_settings
from app.core.exceptions import ServiceException
from app.core.github_client import public_revision
from app.core.security import verify_internal_secret
from app.schemas.request import AnalyzeRequest, RevisionRequest
from app.schemas.response import AnalyzeResponse
from app.services.analyzer import AnalyzerService
from app.services.usage import Usage, current_usage

logger = logging.getLogger(__name__)
router = APIRouter()

_semaphore: Optional[asyncio.Semaphore] = None


@lru_cache
def get_analyzer() -> AnalyzerService:
    return AnalyzerService()


def get_semaphore() -> asyncio.Semaphore:
    global _semaphore
    if _semaphore is None:
        settings = get_settings()
        _semaphore = asyncio.Semaphore(settings.max_concurrent_analyses)
    return _semaphore


@router.post("/revision")
async def revision(request: RevisionRequest, _: None = Depends(verify_internal_secret)) -> dict:
    try:
        sha = await asyncio.wait_for(asyncio.to_thread(public_revision, request.repoUrl), timeout=5)
    except Exception:
        sha = None
    return {"commitSha": sha}


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_repository(
    request: AnalyzeRequest,
    _: None = Depends(verify_internal_secret),
    analyzer: AnalyzerService = Depends(get_analyzer),
) -> AnalyzeResponse:
    settings = get_settings()
    if settings.pause_analyses:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "SERVICE_PAUSED",
                "calls": [],
                "message": "Servicio temporalmente pausado por mantenimiento.",
            },
        )

    # Notice: request.githubToken is SecretStr, repr masks it as **********
    logger.info(f"Received analysis request for job {request.jobId} -> {request.repoUrl}")

    budget = min(settings.analysis_timeout_seconds, request.remainingMs / 1000 if request.remainingMs else float("inf"))
    deadline = asyncio.get_running_loop().time() + budget
    sem = get_semaphore()
    try:
        await asyncio.wait_for(sem.acquire(), timeout=min(2.0, budget))
    except asyncio.TimeoutError:
        logger.warning(f"Concurrency limit reached. Rejecting job {request.jobId}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "AI_BUSY",
                "message": "El motor está al máximo de su capacidad. Reintenta en unos instantes.",
            },
            headers={"Retry-After": "30"},
        )

    usage = Usage()
    token = current_usage.set(usage)

    def details(code: str, message: str) -> dict:
        return {"code": code, "message": message, "calls": [call.model_dump() for call in usage.calls]}

    try:
        result = await asyncio.wait_for(
            analyzer.analyze(
                repo_url=request.repoUrl,
                github_token=request.githubToken.get_secret_value(),
                job_id=request.jobId,
            ),
            timeout=deadline - asyncio.get_running_loop().time(),
        )
        result.calls = usage.calls
        result.commitSha = usage.commit
        if usage.calls:
            result.tokensUsed = sum(call.totalTokens or 0 for call in usage.calls)
        return result
    except asyncio.TimeoutError as exc:
        raise HTTPException(504, detail=details("AI_TIMEOUT", "Se agotó el plazo del análisis.")) from exc
    except ServiceException as se:
        logger.warning(f"Service exception for job {request.jobId} [{se.code}]: {se.message}")
        raise HTTPException(
            status_code=se.status_code,
            detail=details(se.code, se.message),
        )
    except ValueError as ve:
        logger.warning(f"Invalid request for job {request.jobId}: {ve}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=details("INVALID_REQUEST", str(ve)),
        )
    except Exception as exc:
        logger.error(
            f"Unexpected error processing job {request.jobId}: {type(exc).__name__}",
            exc_info=False,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=details("AI_UNAVAILABLE", "Error interno durante la generación de documentación."),
        )
    finally:
        current_usage.reset(token)
        sem.release()
