import time
import uuid

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.ai.providers import LLMProvider, OpenAIProvider
from app.api.datasets import router as datasets_router
from app.api.health import router as health_router
from app.api.queries import router as queries_router
from app.api.semantic import router as semantic_router
from app.api.sessions import router as sessions_router
from app.core.config import REPO_ROOT, Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.engine.storage import SessionStorageManager
from app.semantic.loader import SemanticRegistry

limiter = Limiter(key_func=get_remote_address)


def create_app(
    settings: Settings | None = None,
    llm_provider: LLMProvider | None = None,
) -> FastAPI:
    """Application factory for AI SQL BI Agent V2.0."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    logger = get_logger("app")

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="AI-powered self-service Business Intelligence & Text-to-SQL platform.",
    )

    app.state.settings = cfg
    app.state.storage = SessionStorageManager(cfg)
    app.state.semantic_registry = SemanticRegistry()
    app.state.llm_provider = llm_provider or OpenAIProvider(cfg)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Session-ID", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        start = time.perf_counter()
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unhandled_exception",
            path=request.url.path,
            error_type=type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred."},
        )

    app.include_router(health_router)
    app.include_router(sessions_router)
    app.include_router(datasets_router)
    app.include_router(semantic_router)
    app.include_router(queries_router)

    frontend_dir = REPO_ROOT / "frontend"
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_frontend() -> FileResponse:
            return FileResponse(frontend_dir / "index.html")

    return app


app = create_app()
