import os

from fastapi import APIRouter, HTTPException, status

from app.config import get_settings

router = APIRouter()


@router.get("/health")
def health():
    settings = get_settings()
    has_gemini_key = bool(settings.gemini_api_key or os.getenv("GOOGLE_API_KEY"))

    return {
        "status": "ok" if has_gemini_key else "degraded",
        "service": "documentador-ai-service",
        "model": settings.gemini_model,
        "geminiConfigured": has_gemini_key,
        "environment": settings.environment,
    }


@router.get("/ready")
def ready():
    settings = get_settings()
    has_gemini_key = bool(settings.gemini_api_key or os.getenv("GOOGLE_API_KEY"))

    if settings.pause_analyses or not has_gemini_key:
        reason = "SERVICE_PAUSED" if settings.pause_analyses else "GEMINI_NOT_CONFIGURED"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "not_ready",
                "reason": reason,
                "service": "documentador-ai-service",
            },
        )

    return {
        "status": "ready",
        "service": "documentador-ai-service",
        "model": settings.gemini_model,
        "environment": settings.environment,
    }
