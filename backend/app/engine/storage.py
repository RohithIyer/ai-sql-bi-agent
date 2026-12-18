import math
import re
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from app.core.config import Settings, get_settings
from app.core.logging import audit_log, get_logger
from app.engine.models import (
    ColumnSchema,
    DatasetSchema,
    RelationshipHint,
    SessionInfo,
    TableSchema,
)

logger = get_logger("engine.storage")

SESSION_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
NUMERIC_DUCKDB_TYPES = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "FLOAT",
    "DOUBLE",
    "DECIMAL",
)


IDENT_PATTERN = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,62}$")


def _quote_ident(name: str) -> str:
    """Validate and safely double-quote a DuckDB identifier."""
    if not IDENT_PATTERN.match(name):
        raise ValueError(f"Invalid SQL identifier: '{name}'.")
    return f'"{name}"'


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(fval) or math.isinf(fval):
        return None
    return fval


def detect_relationships(tables: list[TableSchema]) -> list[RelationshipHint]:
    """Detect domain-agnostic potential join relationships across tables."""
    relationships: list[RelationshipHint] = []
    for i, table1 in enumerate(tables):
        for table2 in tables[i + 1 :]:
            t1_name = table1.name.lower()
            t2_name = table2.name.lower()
            for col1 in table1.columns:
                c1 = col1.name.lower()
                for col2 in table2.columns:
                    c2 = col2.name.lower()
                    reason = None
                    if c1 == f"{t2_name}_id" or c2 == f"{t1_name}_id":
                        reason = "foreign_key_naming"
                    elif (c1.endswith("_id") and c2 == "id") or (c2.endswith("_id") and c1 == "id"):
                        reason = "id_suffix_match"
                    elif c1 == c2 and c1 not in {"id", "sr_no", "index", "status", "created_at"}:
                        reason = "matching_column_name"

                    if reason:
                        relationships.append(
                            RelationshipHint(
                                table1=table1.name,
                                column1=col1.name,
                                table2=table2.name,
                                column2=col2.name,
                                reason=reason,
                            )
                        )
    return relationships


class SessionStorageManager:
    """Manages isolated per-session DuckDB files with TTL cleanup and explicit deletion."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.base_dir = Path(self.settings.session_storage_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def validate_session_id(self, session_id: str) -> str:
        if not SESSION_ID_PATTERN.match(session_id):
            raise ValueError("Invalid session_id format.")
        return session_id

    def get_db_path(self, session_id: str) -> Path:
        self.validate_session_id(session_id)
        db_path = (self.base_dir / f"{session_id}.duckdb").resolve()
        if db_path.parent != self.base_dir:
            raise ValueError("Resolved database path escapes storage directory.")
        return db_path

    def create_session(self) -> SessionInfo:
        session_id = uuid.uuid4().hex
        now = datetime.now(UTC)
        db_path = self.get_db_path(session_id)
        with duckdb.connect(str(db_path)) as conn:
            conn.execute("SELECT 1")
        with self._lock:
            self._sessions[session_id] = {
                "created_at": now,
                "last_accessed_at": now,
                "sources": {},
            }
        audit_log("session_created", session_id=session_id)
        return SessionInfo(
            session_id=session_id,
            created_at=now,
            last_accessed_at=now,
            tables=[],
        )

    def session_exists(self, session_id: str) -> bool:
        try:
            db_path = self.get_db_path(session_id)
        except ValueError:
            return False
        return db_path.exists()

    def touch_session(self, session_id: str) -> None:
        self.validate_session_id(session_id)
        now = datetime.now(UTC)
        with self._lock:
            meta = self._sessions.setdefault(
                session_id,
                {"created_at": now, "last_accessed_at": now, "sources": {}},
            )
            meta["last_accessed_at"] = now

    def write_dataframe(
        self,
        session_id: str,
        table_name: str,
        df: pd.DataFrame,
        source_name: str | None = None,
    ) -> TableSchema:
        if not self.session_exists(session_id):
            raise KeyError(f"Session '{session_id}' does not exist.")
        db_path = self.get_db_path(session_id)
        quoted = _quote_ident(table_name)
        with self._lock:
            with duckdb.connect(str(db_path)) as conn:
                conn.register("_incoming_df", df)
                conn.execute(
                    f"CREATE OR REPLACE TABLE {quoted} AS SELECT * FROM _incoming_df"  # nosec B608
                )
                conn.unregister("_incoming_df")
            now = datetime.now(UTC)
            meta = self._sessions.setdefault(
                session_id,
                {"created_at": now, "last_accessed_at": now, "sources": {}},
            )
            meta["last_accessed_at"] = now
            if source_name:
                meta["sources"][table_name] = source_name

        audit_log(
            "table_ingested",
            session_id=session_id,
            table_name=table_name,
            row_count=len(df),
            column_count=len(df.columns),
        )
        return self.get_table_schema(session_id, table_name)

    def list_tables(self, session_id: str) -> list[str]:
        if not self.session_exists(session_id):
            raise KeyError(f"Session '{session_id}' does not exist.")
        self.touch_session(session_id)
        db_path = self.get_db_path(session_id)
        with duckdb.connect(str(db_path), read_only=True) as conn:
            rows = conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main' AND table_type = 'BASE TABLE' "
                "ORDER BY table_name"
            ).fetchall()
        return [row[0] for row in rows]

    def get_table_schema(self, session_id: str, table_name: str) -> TableSchema:
        if not self.session_exists(session_id):
            raise KeyError(f"Session '{session_id}' does not exist.")
        self.touch_session(session_id)
        db_path = self.get_db_path(session_id)
        quoted_table = _quote_ident(table_name)

        with duckdb.connect(str(db_path), read_only=True) as conn:
            row_count = int(
                conn.execute(f"SELECT COUNT(*) FROM {quoted_table}").fetchone()[0]  # nosec B608
            )
            col_rows = conn.execute(f"DESCRIBE {quoted_table}").fetchall()

            columns: list[ColumnSchema] = []
            for col_row in col_rows:
                col_name = str(col_row[0])
                col_type = str(col_row[1])
                quoted_col = _quote_ident(col_name)

                null_count, unique_count = conn.execute(
                    f"SELECT COUNT(*) - COUNT({quoted_col}), COUNT(DISTINCT {quoted_col}) "  # nosec B608
                    f"FROM {quoted_table}"
                ).fetchone()

                min_val = max_val = mean_val = None
                if any(col_type.upper().startswith(t) for t in NUMERIC_DUCKDB_TYPES):
                    stats = conn.execute(
                        f"SELECT MIN({quoted_col}), MAX({quoted_col}), AVG({quoted_col}) "  # nosec B608
                        f"FROM {quoted_table}"
                    ).fetchone()
                    min_val = _safe_float(stats[0])
                    max_val = _safe_float(stats[1])
                    mean_val = _safe_float(stats[2])

                columns.append(
                    ColumnSchema(
                        name=col_name,
                        data_type=col_type,
                        nullable=bool(null_count > 0),
                        null_count=int(null_count),
                        unique_count=int(unique_count),
                        min_value=min_val,
                        max_value=max_val,
                        mean_value=mean_val,
                    )
                )

        source_name = self._sessions.get(session_id, {}).get("sources", {}).get(table_name)
        return TableSchema(
            name=table_name,
            row_count=row_count,
            column_count=len(columns),
            source_name=source_name,
            columns=columns,
        )

    def get_dataset_schema(self, session_id: str) -> DatasetSchema:
        table_names = self.list_tables(session_id)
        tables = [self.get_table_schema(session_id, name) for name in table_names]
        relationships = detect_relationships(tables)
        return DatasetSchema(session_id=session_id, tables=tables, relationships=relationships)

    def delete_table(self, session_id: str, table_name: str) -> bool:
        if not self.session_exists(session_id):
            raise KeyError(f"Session '{session_id}' does not exist.")
        if table_name not in self.list_tables(session_id):
            return False
        db_path = self.get_db_path(session_id)
        with self._lock:
            with duckdb.connect(str(db_path)) as conn:
                conn.execute(f"DROP TABLE IF EXISTS {_quote_ident(table_name)}")
            self._sessions.get(session_id, {}).get("sources", {}).pop(table_name, None)
        audit_log("table_deleted", session_id=session_id, table_name=table_name)
        return True

    def delete_session(self, session_id: str) -> bool:
        db_path = self.get_db_path(session_id)
        existed = db_path.exists()
        with self._lock:
            self._sessions.pop(session_id, None)
            for candidate in (db_path, Path(f"{db_path}.wal")):
                if candidate.exists():
                    candidate.unlink()
        if existed:
            audit_log("session_deleted", session_id=session_id)
        return existed

    def cleanup_expired_sessions(self, ttl_minutes: int | None = None) -> int:
        """Delete idle session databases older than TTL."""
        ttl = ttl_minutes if ttl_minutes is not None else self.settings.session_ttl_minutes
        cutoff = datetime.now(UTC) - timedelta(minutes=ttl)
        removed = 0

        for db_file in list(self.base_dir.glob("*.duckdb")):
            session_id = db_file.stem
            if not SESSION_ID_PATTERN.match(session_id):
                continue
            with self._lock:
                meta = self._sessions.get(session_id)
                last_access = (
                    meta["last_accessed_at"]
                    if meta
                    else datetime.fromtimestamp(db_file.stat().st_mtime, tz=UTC)
                )
            if last_access < cutoff and self.delete_session(session_id):
                removed += 1

        if removed:
            logger.info("expired_sessions_cleaned", count=removed, ttl_minutes=ttl)
        return removed
