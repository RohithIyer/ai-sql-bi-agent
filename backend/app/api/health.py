from datetime import UTC, datetime

from fastapi import APIRouter, Depends

from app.api.dependencies import get_app_settings
from app.core.config import Settings

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def liveness() -> dict[str, str]:
    """Minimal unauthenticated liveness probe."""
    return {"status": "ok"}


@router.get("/ready")
async def readiness(settings: Settings = Depends(get_app_settings)) -> dict[str, object]:
    """Readiness probe reporting service metadata without leaking tenant/session state."""
    return {
        "status": "ready",
        "version": settings.app_version,
        "timestamp": datetime.now(UTC).isoformat(),
        "llm_configured": bool(settings.openai_api_key),
    }
