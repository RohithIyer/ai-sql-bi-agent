from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.api.dependencies import get_semantic_registry, get_storage, require_session
from app.core.config import REPO_ROOT
from app.engine.ingestion import ingest_bytes_to_session
from app.engine.models import DatasetSchema, SessionInfo
from app.engine.storage import SessionStorageManager
from app.semantic.loader import SemanticRegistry, load_semantic_file
from app.semantic.models import SemanticModel

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


class SessionDetailResponse(BaseModel):
    session_id: str
    schema_info: DatasetSchema
    semantic_model: SemanticModel | None = None


@router.post("", response_model=SessionInfo, status_code=201)
async def create_session(
    storage: SessionStorageManager = Depends(get_storage),
) -> SessionInfo:
    storage.cleanup_expired_sessions()
    return storage.create_session()


@router.get("/{session_id}", response_model=SessionDetailResponse)
async def get_session(
    session_id: str,
    storage: SessionStorageManager = Depends(get_storage),
    semantic_registry: SemanticRegistry = Depends(get_semantic_registry),
) -> SessionDetailResponse:
    sid = require_session(storage, session_id)
    return SessionDetailResponse(
        session_id=sid,
        schema_info=storage.get_dataset_schema(sid),
        semantic_model=semantic_registry.get_model(sid),
    )


@router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    storage: SessionStorageManager = Depends(get_storage),
    semantic_registry: SemanticRegistry = Depends(get_semantic_registry),
) -> dict[str, object]:
    sid = require_session(storage, session_id)
    storage.delete_session(sid)
    semantic_registry.delete_model(sid)
    return {"status": "deleted", "session_id": sid}


@router.post("/{session_id}/load-sample/{sample_name}", response_model=SessionDetailResponse)
async def load_sample_dataset(
    session_id: str,
    sample_name: str,
    storage: SessionStorageManager = Depends(get_storage),
    semantic_registry: SemanticRegistry = Depends(get_semantic_registry),
) -> SessionDetailResponse:
    """One-click loader for bundled sample datasets + matching YAML semantic models."""
    sid = require_session(storage, session_id)
    sample_dir = REPO_ROOT / "sample_data"

    if sample_name == "amazon_sales":
        csv_path = sample_dir / "amazon_sales_2025.csv"
        sem_path = sample_dir / "semantic" / "amazon_sales.yaml"
        ingest_bytes_to_session(storage, sid, csv_path.read_bytes(), csv_path.name)
        semantic_registry.set_model(sid, load_semantic_file(sem_path))
    elif sample_name == "ipl":
        ipl_dir = sample_dir / "ipl"
        sem_path = sample_dir / "semantic" / "ipl_auction.yaml"
        for csv_path in sorted(ipl_dir.glob("*.csv")):
            ingest_bytes_to_session(storage, sid, csv_path.read_bytes(), csv_path.name)
        semantic_registry.set_model(sid, load_semantic_file(sem_path))
    else:
        raise HTTPException(
            status_code=400,
            detail="Unknown sample dataset. Choose 'amazon_sales' or 'ipl'.",
        )

    return SessionDetailResponse(
        session_id=sid,
        schema_info=storage.get_dataset_schema(sid),
        semantic_model=semantic_registry.get_model(sid),
    )
