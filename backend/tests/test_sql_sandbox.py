from pathlib import Path

import pandas as pd
import pytest

from app.core.config import Settings
from app.engine.sql_runner import (
    SQLExecutionError,
    SQLSecurityError,
    execute_safe_query,
    validate_sql,
)
from app.engine.storage import SessionStorageManager


@pytest.fixture
def session_with_sales(tmp_path: Path) -> tuple[SessionStorageManager, str]:
    settings = Settings(app_env="test", session_storage_dir=tmp_path)
    storage = SessionStorageManager(settings)
    session = storage.create_session()
    df = pd.DataFrame(
        {
            "order_id": ["ORD1", "ORD2", "ORD3", "ORD4"],
            "category": ["Electronics", "Footwear", "Electronics", "Footwear"],
            "total_sales": [400.0, 180.0, 250.0, 120.0],
            "status": ["Completed", "Cancelled", "Completed", "Pending"],
        }
    )
    storage.write_dataframe(session.session_id, "sales", df, source_name="sales.csv")
    return storage, session.session_id


def test_valid_select_cte_and_window_function(
    session_with_sales: tuple[SessionStorageManager, str],
) -> None:
    storage, sid = session_with_sales
    sql = """
    WITH completed AS (
        SELECT category, total_sales
        FROM sales
        WHERE status = 'Completed'
    )
    SELECT
        category,
        SUM(total_sales) AS revenue,
        RANK() OVER (ORDER BY SUM(total_sales) DESC) AS rnk
    FROM completed
    GROUP BY category
    """
    result = execute_safe_query(storage, sid, sql)
    assert result.row_count == 1
    assert result.truncated is False
    assert result.rows[0]["category"] == "Electronics"
    assert result.rows[0]["revenue"] == 650.0
    assert result.rows[0]["rnk"] == 1


def test_row_limit_truncation(session_with_sales: tuple[SessionStorageManager, str]) -> None:
    storage, sid = session_with_sales
    result = execute_safe_query(storage, sid, "SELECT * FROM sales", max_rows=2)
    assert result.row_count == 2
    assert result.truncated is True


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "DROP TABLE sales",
        "DELETE FROM sales WHERE order_id = 'ORD1'",
        "INSERT INTO sales VALUES ('ORD9', 'Books', 50, 'Completed')",
        "UPDATE sales SET total_sales = 0",
        "CREATE TABLE evil (x INT)",
        "SELECT * FROM sales; DROP TABLE sales",
        "ATTACH '/tmp/evil.db' AS evil",
        "COPY sales TO '/tmp/leak.csv' (FORMAT CSV)",
        "PRAGMA database_list",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_parquet('/tmp/secret.parquet')",
        "SELECT * FROM '/etc/passwd'",
        "SELECT * FROM glob('*')",
        "SELECT * FROM duckdb_secrets()",
        "SELECT * FROM duckdb_settings()",
        "SELECT current_setting('memory_limit')",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM unauthorized_other_table",
        "WITH RECURSIVE bomb(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM bomb) SELECT * FROM bomb",
    ],
)
def test_adversarial_sql_is_blocked(malicious_sql: str) -> None:
    with pytest.raises(SQLSecurityError):
        validate_sql(malicious_sql, allowed_tables={"sales"})


def test_excessive_joins_blocked() -> None:
    joins = " ".join(f"JOIN sales s{i} ON sales.order_id = s{i}.order_id" for i in range(12))
    sql = f"SELECT sales.order_id FROM sales {joins}"
    with pytest.raises(SQLSecurityError, match="JOIN"):
        validate_sql(sql, allowed_tables={"sales"})


def test_runtime_sql_error_raises_execution_error(
    session_with_sales: tuple[SessionStorageManager, str],
) -> None:
    storage, sid = session_with_sales
    with pytest.raises(SQLExecutionError):
        execute_safe_query(storage, sid, "SELECT nonexistent_column FROM sales")
