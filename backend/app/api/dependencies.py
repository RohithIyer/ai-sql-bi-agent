from fastapi import HTTPException, Request

from app.ai.providers import LLMProvider
from app.core.config import Settings
from app.engine.storage import SessionStorageManager
from app.semantic.loader import SemanticRegistry


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_storage(request: Request) -> SessionStorageManager:
    return request.app.state.storage


def get_semantic_registry(request: Request) -> SemanticRegistry:
    return request.app.state.semantic_registry


def get_llm_provider(request: Request) -> LLMProvider:
    return request.app.state.llm_provider


def require_session(storage: SessionStorageManager, session_id: str) -> str:
    try:
        storage.validate_session_id(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not storage.session_exists(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return session_id
