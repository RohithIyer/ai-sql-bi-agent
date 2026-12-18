from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.api.dependencies import get_semantic_registry, get_storage, require_session
from app.engine.storage import SessionStorageManager
from app.semantic.loader import SemanticRegistry, SemanticValidationError, parse_semantic_yaml
from app.semantic.models import SemanticModel

router = APIRouter(prefix="/api/sessions/{session_id}/semantic", tags=["semantic"])


class SemanticYamlRequest(BaseModel):
    yaml_content: str


@router.put("", response_model=SemanticModel)
async def attach_semantic_model(
    session_id: str,
    payload: SemanticYamlRequest,
    storage: SessionStorageManager = Depends(get_storage),
    registry: SemanticRegistry = Depends(get_semantic_registry),
) -> SemanticModel:
    sid = require_session(storage, session_id)
    try:
        model = parse_semantic_yaml(payload.yaml_content)
    except SemanticValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return registry.set_model(sid, model)


@router.get("", response_model=SemanticModel | None)
async def get_semantic_model(
    session_id: str,
    storage: SessionStorageManager = Depends(get_storage),
    registry: SemanticRegistry = Depends(get_semantic_registry),
) -> SemanticModel | None:
    sid = require_session(storage, session_id)
    return registry.get_model(sid)


@router.delete("")
async def detach_semantic_model(
    session_id: str,
    storage: SessionStorageManager = Depends(get_storage),
    registry: SemanticRegistry = Depends(get_semantic_registry),
) -> dict[str, object]:
    sid = require_session(storage, session_id)
    removed = registry.delete_model(sid)
    return {"status": "deleted" if removed else "not_attached", "session_id": sid}
