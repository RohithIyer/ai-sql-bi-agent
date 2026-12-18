import datetime as dt
import decimal
import math
import threading
import time
from typing import Any

import duckdb
import sqlglot
from sqlglot import exp

from app.core.config import Settings, get_settings
from app.core.logging import audit_log
from app.engine.models import QueryResult
from app.engine.storage import SessionStorageManager

MAX_JOINS = 10
MAX_SUBQUERIES = 10
MAX_SQL_LENGTH = 8000

DISALLOWED_AST_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Copy,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Use,
    exp.Set,
    exp.LoadData,
    exp.Merge,
    exp.Grant,
    exp.Revoke,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
)

BLOCKED_FUNCTIONS = {
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "parquet_scan",
    "read_json",
    "read_json_auto",
    "read_ndjson",
    "read_ndjson_auto",
    "read_text",
    "read_blob",
    "glob",
    "sqlite_scan",
    "sqlite_attach",
    "postgres_scan",
    "postgres_query",
    "mysql_scan",
    "mysql_query",
    "http_get",
    "duckdb_secrets",
    "duckdb_settings",
    "duckdb_extensions",
    "duckdb_databases",
    "duckdb_tables",
    "duckdb_columns",
    "current_setting",
    "getenv",
    "system",
    "shell",
    "copy_database",
    "export_database",
    "import_database",
}

BLOCKED_SCHEMAS = {"information_schema", "pg_catalog", "system", "temp"}


class SQLSecurityError(PermissionError):
    """Raised when SQL fails security, authorization, or complexity validation."""


class SQLTimeoutError(TimeoutError):
    """Raised when SQL execution exceeds the configured wall-clock timeout."""


class SQLExecutionError(RuntimeError):
    """Raised when validated SQL fails at runtime in DuckDB."""


def _sanitize_value(value: Any) -> Any:
    """Convert DuckDB result values into JSON-safe Python primitives."""
    if value is None:
        return None
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, decimal.Decimal):
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    return value


def validate_sql(sql: str, allowed_tables: set[str]) -> str:
    """
    Defense-in-depth SQL validator:
      1. Length & single-statement AST check (SELECT/UNION/INTERSECT/EXCEPT only)
      2. Disallowed AST node & dangerous function denylist
      3. Table & schema authorization against session's loaded tables
      4. Query complexity checks (no recursive CTEs, join/subquery caps)
    """
    cleaned = (sql or "").strip()
    if not cleaned:
        raise SQLSecurityError("SQL query cannot be empty.")
    if len(cleaned) > MAX_SQL_LENGTH:
        raise SQLSecurityError(f"SQL query exceeds maximum length of {MAX_SQL_LENGTH} characters.")

    try:
        statements = sqlglot.parse(cleaned, read="duckdb")
    except sqlglot.errors.ParseError as exc:
        raise SQLSecurityError(f"Invalid SQL syntax: {exc}") from exc

    statements = [stmt for stmt in statements if stmt is not None]
    if len(statements) != 1:
        raise SQLSecurityError("Only a single SQL statement is allowed.")

    ast = statements[0]
    if not isinstance(ast, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise SQLSecurityError(
            f"Only read-only SELECT queries are allowed (got {type(ast).__name__})."
        )

    # Layer 2: Disallowed nodes & dangerous functions
    for node in ast.walk():
        if isinstance(node, DISALLOWED_AST_NODES):
            raise SQLSecurityError(f"Disallowed SQL operation: {type(node).__name__}.")

        if isinstance(node, exp.With) and node.args.get("recursive"):
            raise SQLSecurityError("Recursive CTEs are not allowed.")

        if isinstance(node, exp.Anonymous):
            func_name = node.name.lower()
            if func_name in BLOCKED_FUNCTIONS or func_name.startswith(("pragma_", "duckdb_")):
                raise SQLSecurityError(f"Disallowed SQL function: {func_name}.")

        if isinstance(node, exp.Func):
            func_sql_name = node.sql_name().lower()
            if func_sql_name in BLOCKED_FUNCTIONS or func_sql_name.startswith(
                ("pragma_", "duckdb_")
            ):
                raise SQLSecurityError(f"Disallowed SQL function: {func_sql_name}.")

        # Block DuckDB direct file-path scans like SELECT * FROM 'secret.csv'
        if isinstance(node, exp.Table) and isinstance(node.this, exp.Literal):
            raise SQLSecurityError("Direct file or path queries are not allowed.")

    # Layer 3: Table & schema authorization
    cte_names = {cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE)}
    normalized_allowed = {t.lower() for t in allowed_tables}

    for table in ast.find_all(exp.Table):
        schema_name = (table.db or "").lower()
        catalog_name = (table.catalog or "").lower()
        table_name = table.name.lower()

        if catalog_name:
            raise SQLSecurityError(f"Cross-catalog access '{catalog_name}' is not allowed.")
        if schema_name in BLOCKED_SCHEMAS:
            raise SQLSecurityError(f"Access to system schema '{schema_name}' is not allowed.")
        if schema_name and schema_name != "main":
            raise SQLSecurityError(f"Access to schema '{schema_name}' is not allowed.")
        if not table_name or table_name in cte_names:
            continue
        if table_name.startswith(("sqlite_", "duckdb_", "pg_")):
            raise SQLSecurityError(f"Access to internal table '{table_name}' is not allowed.")
        if table_name not in normalized_allowed:
            raise SQLSecurityError(
                f"Table '{table.name}' is not authorized in this session."
            )

    # Layer 4: Complexity bounds
    join_count = sum(1 for _ in ast.find_all(exp.Join))
    if join_count > MAX_JOINS:
        raise SQLSecurityError(f"Query exceeds maximum of {MAX_JOINS} JOIN clauses.")

    subquery_count = sum(1 for _ in ast.find_all(exp.Subquery))
    if subquery_count > MAX_SUBQUERIES:
        raise SQLSecurityError(f"Query exceeds maximum of {MAX_SUBQUERIES} subqueries.")

    return ast.sql(dialect="duckdb")


def execute_safe_query(
    storage: SessionStorageManager,
    session_id: str,
    sql: str,
    *,
    max_rows: int | None = None,
    timeout_seconds: float | None = None,
    settings: Settings | None = None,
) -> QueryResult:
    """Validate and execute a read-only SQL query inside a locked-down DuckDB connection."""
    cfg = settings or storage.settings or get_settings()
    row_limit = max_rows if max_rows is not None else cfg.max_result_rows
    timeout = timeout_seconds if timeout_seconds is not None else cfg.query_timeout_seconds

    allowed_tables = set(storage.list_tables(session_id))
    if not allowed_tables:
        raise SQLSecurityError("No tables are loaded in this session.")

    try:
        validated_sql = validate_sql(sql, allowed_tables=allowed_tables)
    except SQLSecurityError as exc:
        audit_log(
            "sql_blocked",
            session_id=session_id,
            reason=str(exc),
            sql_preview=sql[:200],
        )
        raise

    db_path = storage.get_db_path(session_id)
    start = time.perf_counter()
    timed_out = False

    with duckdb.connect(str(db_path), read_only=True) as conn:
        # Lock down DuckDB runtime: no external file/network/extension access
        conn.execute("SET enable_external_access = false")
        conn.execute(f"SET memory_limit = '{cfg.duckdb_memory_limit}'")
        conn.execute(f"SET threads = {int(cfg.duckdb_threads)}")
        conn.execute("SET lock_configuration = true")

        def _interrupt() -> None:
            nonlocal timed_out
            timed_out = True
            conn.interrupt()

        timer = threading.Timer(timeout, _interrupt)
        timer.start()
        try:
            cursor = conn.execute(validated_sql)
            raw_rows = cursor.fetchmany(row_limit + 1)
            columns = [desc[0] for desc in (cursor.description or [])]
        except duckdb.InterruptException as exc:
            audit_log("sql_timeout", session_id=session_id, timeout_seconds=timeout)
            raise SQLTimeoutError(f"Query exceeded {timeout}s execution timeout.") from exc
        except duckdb.Error as exc:
            if timed_out:
                audit_log("sql_timeout", session_id=session_id, timeout_seconds=timeout)
                raise SQLTimeoutError(f"Query exceeded {timeout}s execution timeout.") from exc
            audit_log("sql_error", session_id=session_id, error=str(exc))
            raise SQLExecutionError(f"Query execution failed: {exc}") from exc
        finally:
            timer.cancel()

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    truncated = len(raw_rows) > row_limit
    trimmed_rows = raw_rows[:row_limit]
    sanitized_rows = [
        {col: _sanitize_value(val) for col, val in zip(columns, row, strict=False)}
        for row in trimmed_rows
    ]

    audit_log(
        "sql_executed",
        session_id=session_id,
        row_count=len(sanitized_rows),
        truncated=truncated,
        duration_ms=duration_ms,
    )

    return QueryResult(
        sql=validated_sql,
        columns=columns,
        rows=sanitized_rows,
        row_count=len(sanitized_rows),
        truncated=truncated,
        execution_time_ms=duration_ms,
    )
