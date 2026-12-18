from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ColumnSchema(BaseModel):
    name: str
    data_type: str
    nullable: bool = True
    null_count: int = 0
    unique_count: int = 0
    min_value: float | None = None
    max_value: float | None = None
    mean_value: float | None = None


class TableSchema(BaseModel):
    name: str
    row_count: int
    column_count: int
    source_name: str | None = None
    columns: list[ColumnSchema] = Field(default_factory=list)


class RelationshipHint(BaseModel):
    table1: str
    column1: str
    table2: str
    column2: str
    reason: str


class DatasetSchema(BaseModel):
    session_id: str
    tables: list[TableSchema] = Field(default_factory=list)
    relationships: list[RelationshipHint] = Field(default_factory=list)


class QueryResult(BaseModel):
    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool = False
    execution_time_ms: float


class SessionInfo(BaseModel):
    session_id: str
    created_at: datetime
    last_accessed_at: datetime
    tables: list[str] = Field(default_factory=list)
