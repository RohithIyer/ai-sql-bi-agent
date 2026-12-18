from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.api.dependencies import get_storage, require_session
from app.engine.ingestion import (
    IngestionError,
    SSRFBlockedError,
    ingest_bytes_to_session,
    safe_download_url,
)
from app.engine.models import DatasetSchema, TableSchema
from app.engine.storage import SessionStorageManager

router = APIRouter(prefix="/api/sessions/{session_id}/datasets", tags=["datasets"])


class UrlIngestRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=10)


class IngestResponse(BaseModel):
    status: str = "success"
    tables_loaded: list[TableSchema]
    schema_info: DatasetSchema


@router.post("/upload", response_model=IngestResponse)
async def upload_datasets(
    session_id: str,
    files: list[UploadFile] = File(...),
    storage: SessionStorageManager = Depends(get_storage),
) -> IngestResponse:
    sid = require_session(storage, session_id)
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    loaded: list[TableSchema] = []
    for upload in files:
        if not upload.filename:
            continue
        raw = await upload.read()
        try:
            table_schema = ingest_bytes_to_session(
                storage=storage,
                session_id=sid,
                raw_bytes=raw,
                filename=upload.filename,
                content_type=upload.content_type or "",
            )
            loaded.append(table_schema)
        except IngestionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not loaded:
        raise HTTPException(status_code=400, detail="No valid files were processed.")

    return IngestResponse(
        tables_loaded=loaded,
        schema_info=storage.get_dataset_schema(sid),
    )


@router.post("/url", response_model=IngestResponse)
async def ingest_from_urls(
    session_id: str,
    payload: UrlIngestRequest,
    storage: SessionStorageManager = Depends(get_storage),
) -> IngestResponse:
    sid = require_session(storage, session_id)

    def _download(url: str) -> tuple[bytes, str, str]:
        return safe_download_url(url, settings=storage.settings)

    downloaded: list[tuple[bytes, str, str]] = []
    with ThreadPoolExecutor(max_workers=min(5, len(payload.urls))) as pool:
        futures = [pool.submit(_download, url) for url in payload.urls]
        for fut in futures:
            try:
                downloaded.append(fut.result())
            except SSRFBlockedError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except IngestionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    loaded: list[TableSchema] = []
    for raw_bytes, filename, content_type in downloaded:
        try:
            loaded.append(
                ingest_bytes_to_session(
                    storage=storage,
                    session_id=sid,
                    raw_bytes=raw_bytes,
                    filename=filename,
                    content_type=content_type,
                )
            )
        except IngestionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(
        tables_loaded=loaded,
        schema_info=storage.get_dataset_schema(sid),
    )


@router.delete("/{table_name}")
async def delete_table(
    session_id: str,
    table_name: str,
    storage: SessionStorageManager = Depends(get_storage),
) -> dict[str, object]:
    sid = require_session(storage, session_id)
    deleted = storage.delete_table(sid, table_name)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found.")
    return {"status": "deleted", "table_name": table_name}
