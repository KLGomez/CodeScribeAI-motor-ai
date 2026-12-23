import contextvars
import json
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import analyze, health
from app.config import get_settings

request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "requestId": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        return json.dumps(payload, ensure_ascii=False)


def _configure_logging(is_prod: bool) -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.addFilter(RequestIdFilter())
    if is_prod:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] [%(request_id)s] %(name)s: %(message)s")
        )
    root_logger.handlers = [handler]


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info(f"🚀 CodeScribe AI Service starting on port {settings.port} (env: {settings.environment})")
    from app.services.llm_service import VERIFIED_GEMINI_MODELS

    fallback_count = len(settings.gemini_candidates) - 1
    if fallback_count:
        logger.info("Gemini: %d modelos alternativos configurados", fallback_count)
    else:
        logger.warning("Gemini sin modelos alternativos. Revisar GEMINI_FALLBACK_MODELS.")

    if settings.gemini_model not in VERIFIED_GEMINI_MODELS:
        logger.warning(
            f"⚠️ El modelo configurado '{settings.gemini_model}' no figura en la lista de modelos verificados "
            f"({VERIFIED_GEMINI_MODELS}). Se recomienda verificar disponibilidad en Gemini API."
        )
    yield
    logger.info("🛑 CodeScribe AI Service stopping")


def create_app() -> FastAPI:
    settings = get_settings()
    is_prod = (settings.environment or "").strip().lower() == "production"
    _configure_logging(is_prod)

    app = FastAPI(
        title="CodeScribe AI Service",
        description="Microservicio de análisis de código y generación de documentación con Gemini",
        version="1.0.0",
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
        token = request_id_ctx.set(request_id)
        try:
            response = await call_next(request)
        finally:
            request_id_ctx.reset(token)
        response.headers["X-Request-Id"] = request_id
        return response

    # Only add CORS if explicitly configured (by default empty, strictly internal communication)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

    app.include_router(health.router, tags=["Health"])
    app.include_router(analyze.router, tags=["Analysis"])

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    app_settings = get_settings()
    uvicorn.run("app.main:app", host="0.0.0.0", port=app_settings.port, reload=app_settings.debug)
