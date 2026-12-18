from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.ai.providers import LLMError, LLMProvider, strip_sql_fences
from app.ai.workflow import (
    SQLExplanationOutput,
    SQLOptimizationOutput,
    _render_schema_context,
    build_analytics_graph,
    recommend_visualization,
)
from app.api.dependencies import (
    get_app_settings,
    get_llm_provider,
    get_semantic_registry,
    get_storage,
    require_session,
)
from app.core.config import Settings
from app.engine.models import QueryResult
from app.engine.sql_runner import (
    SQLExecutionError,
    SQLSecurityError,
    SQLTimeoutError,
    execute_safe_query,
    validate_sql,
)
from app.engine.storage import SessionStorageManager
from app.semantic.loader import SemanticRegistry

router = APIRouter(prefix="/api/sessions/{session_id}", tags=["queries"])


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    model: str | None = None


class AskResponse(BaseModel):
    intent: str
    sql: str | None = None
    explanation: str = ""
    used_metrics: list[str] = Field(default_factory=list)
    repair_attempts: int = 0
    result: QueryResult | None = None
    visualization: dict[str, Any] | None = None
    error: str | None = None
    trace: list[str] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)


class ExecuteSqlRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=8000)
    question_context: str = "Manual SQL Query"


class ExecuteSqlResponse(BaseModel):
    result: QueryResult
    visualization: dict[str, Any]


class ExplainSqlRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=8000)
    model: str | None = None


class OptimizeSqlRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=8000)
    model: str | None = None


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    session_id: str,
    payload: AskRequest,
    storage: SessionStorageManager = Depends(get_storage),
    semantic_registry: SemanticRegistry = Depends(get_semantic_registry),
    llm: LLMProvider = Depends(get_llm_provider),
    settings: Settings = Depends(get_app_settings),
) -> AskResponse:
    sid = require_session(storage, session_id)
    chosen_model = payload.model or settings.default_llm_model
    if chosen_model not in settings.allowed_models_set:
        allowed = ", ".join(sorted(settings.allowed_models_set))
        raise HTTPException(
            status_code=400,
            detail=f"Model '{chosen_model}' is not allowed. Allowed models: {allowed}",
        )

    graph = build_analytics_graph(
        storage=storage,
        semantic_registry=semantic_registry,
        llm=llm,
        settings=settings,
    )
    try:
        final_state = graph.invoke(
            {
                "session_id": sid,
                "question": payload.question,
                "model": chosen_model,
                "trace": [],
            }
        )
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    raw_result = final_state.get("query_result")
    result_obj = QueryResult.model_validate(raw_result) if raw_result else None
    err = final_state.get("validation_error") or final_state.get("execution_error")

    return AskResponse(
        intent=final_state.get("intent", "analytical"),
        sql=final_state.get("validated_sql") or final_state.get("generated_sql") or None,
        explanation=final_state.get("explanation", ""),
        used_metrics=final_state.get("used_metrics", []),
        repair_attempts=final_state.get("repair_attempts", 0),
        result=result_obj,
        visualization=final_state.get("visualization"),
        error=err,
        trace=final_state.get("trace", []),
        usage={
            "prompt_tokens": final_state.get("total_prompt_tokens", 0),
            "completion_tokens": final_state.get("total_completion_tokens", 0),
            "estimated_cost_usd": final_state.get("total_cost_usd", 0.0),
            "cache_hits": final_state.get("cache_hits", 0),
        },
    )


@router.post("/execute", response_model=ExecuteSqlResponse)
async def execute_sql(
    session_id: str,
    payload: ExecuteSqlRequest,
    storage: SessionStorageManager = Depends(get_storage),
    settings: Settings = Depends(get_app_settings),
) -> ExecuteSqlResponse:
    sid = require_session(storage, session_id)
    try:
        result = execute_safe_query(
            storage=storage, session_id=sid, sql=payload.sql, settings=settings
        )
    except SQLSecurityError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except SQLTimeoutError as exc:
        raise HTTPException(status_code=408, detail=str(exc)) from exc
    except SQLExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    viz = recommend_visualization(result, payload.question_context)
    return ExecuteSqlResponse(result=result, visualization=viz.model_dump())


@router.post("/explain", response_model=SQLExplanationOutput)
async def explain_sql(
    session_id: str,
    payload: ExplainSqlRequest,
    storage: SessionStorageManager = Depends(get_storage),
    llm: LLMProvider = Depends(get_llm_provider),
    settings: Settings = Depends(get_app_settings),
) -> SQLExplanationOutput:
    require_session(storage, session_id)
    chosen_model = payload.model or settings.default_llm_model
    if chosen_model not in settings.allowed_models_set:
        raise HTTPException(status_code=400, detail=f"Model '{chosen_model}' is not allowed.")

    try:
        out, _ = llm.generate_structured(
            system_prompt=(
                "Explain the given DuckDB SQL query in clear, plain English for a business analyst."
            ),
            user_prompt=f"SQL Query:\n{payload.sql}",
            response_model=SQLExplanationOutput,
            model=chosen_model,
            cache_key=f"explain:{payload.sql.strip()}",
        )
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return out


@router.post("/optimize", response_model=SQLOptimizationOutput)
async def optimize_sql(
    session_id: str,
    payload: OptimizeSqlRequest,
    storage: SessionStorageManager = Depends(get_storage),
    llm: LLMProvider = Depends(get_llm_provider),
    settings: Settings = Depends(get_app_settings),
) -> SQLOptimizationOutput:
    sid = require_session(storage, session_id)
    chosen_model = payload.model or settings.default_llm_model
    if chosen_model not in settings.allowed_models_set:
        raise HTTPException(status_code=400, detail=f"Model '{chosen_model}' is not allowed.")

    dataset = storage.get_dataset_schema(sid)
    schema_ctx = _render_schema_context(dataset)
    allowed_tables = {t.name for t in dataset.tables}

    try:
        out, _ = llm.generate_structured(
            system_prompt=(
                "You are a DuckDB query optimization expert. Analyze the SQL query against the "
                "schema and return concise optimization suggestions plus an equivalent, "
                "single read-only SELECT query."
            ),
            user_prompt=f"Schema:\n{schema_ctx}\n\nSQL Query:\n{payload.sql}",
            response_model=SQLOptimizationOutput,
            model=chosen_model,
            cache_key=f"optimize:{schema_ctx}:{payload.sql.strip()}",
        )
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    cleaned_sql = strip_sql_fences(out.optimized_sql)
    try:
        validated = validate_sql(cleaned_sql, allowed_tables=allowed_tables)
        out.optimized_sql = validated
    except SQLSecurityError:
        # Keep original SQL if optimization output violates read-only policy
        out.optimized_sql = payload.sql

    return out
