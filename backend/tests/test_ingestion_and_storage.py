from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.config import REPO_ROOT, Settings
from app.engine.ingestion import (
    IngestionError,
    SSRFBlockedError,
    ingest_bytes_to_session,
    parse_dataframe,
    sanitize_columns,
    sanitize_identifier,
    validate_public_url,
)
from app.engine.sql_runner import SQLSecurityError, execute_safe_query
from app.engine.storage import SessionStorageManager


def test_sanitize_identifier_and_columns() -> None:
    assert sanitize_identifier("Sr. No.") == "sr_no"
    assert sanitize_identifier("Capped/Uncapped") == "capped_uncapped"
    assert sanitize_identifier("2025 Sales (%)") == "col_2025_sales"
    assert sanitize_identifier("order") == "order_col"
    assert sanitize_identifier(123) == "col_123"
    assert sanitize_columns(["Name", "name ", "Total $", "Total ($)"]) == [
        "name",
        "name_2",
        "total",
        "total_2",
    ]


def test_ingest_bundled_amazon_and_ipl_csvs(tmp_path: Path) -> None:
    settings = Settings(app_env="test", session_storage_dir=tmp_path)
    storage = SessionStorageManager(settings)
    session = storage.create_session()

    amazon_path = REPO_ROOT / "sample_data" / "amazon_sales_2025.csv"
    csk_path = REPO_ROOT / "sample_data" / "ipl" / "CSK_Players_List.csv"
    mi_path = REPO_ROOT / "sample_data" / "ipl" / "MI_Players_List.csv"

    amazon_schema = ingest_bytes_to_session(
        storage, session.session_id, amazon_path.read_bytes(), amazon_path.name
    )
    assert amazon_schema.name == "amazon_sales_2025"
    assert amazon_schema.row_count > 0
    assert "total_sales" in {c.name for c in amazon_schema.columns}

    csk_schema = ingest_bytes_to_session(
        storage, session.session_id, csk_path.read_bytes(), csk_path.name
    )
    mi_schema = ingest_bytes_to_session(
        storage, session.session_id, mi_path.read_bytes(), mi_path.name
    )
    assert "sr_no" in {c.name for c in csk_schema.columns}
    assert "capped_uncapped" in {c.name for c in csk_schema.columns}
    assert csk_schema.row_count > 0 and mi_schema.row_count > 0

    dataset = storage.get_dataset_schema(session.session_id)
    assert len(dataset.tables) == 3
    assert any(
        r.column1 == "player" and r.column2 == "player" for r in dataset.relationships
    )


def test_parse_json_excel_and_parquet_formats() -> None:
    base_df = pd.DataFrame({"Order ID": [1, 2], "Amount": [10.5, np.nan]})

    json_bytes = base_df.to_json(orient="records").encode("utf-8")
    parsed_json = parse_dataframe(json_bytes, "orders.json")
    assert list(parsed_json.columns) == ["order_id", "amount"]

    excel_buf = BytesIO()
    base_df.to_excel(excel_buf, index=False)
    parsed_excel = parse_dataframe(excel_buf.getvalue(), "orders.xlsx")
    assert list(parsed_excel.columns) == ["order_id", "amount"]

    parquet_buf = BytesIO()
    base_df.to_parquet(parquet_buf, index=False)
    parsed_parquet = parse_dataframe(parquet_buf.getvalue(), "orders.parquet")
    assert list(parsed_parquet.columns) == ["order_id", "amount"]


def test_nan_and_inf_sanitized_in_results(tmp_path: Path) -> None:
    settings = Settings(app_env="test", session_storage_dir=tmp_path)
    storage = SessionStorageManager(settings)
    session = storage.create_session()
    df = pd.DataFrame({"val": [1.0, float("nan"), float("inf"), float("-inf")]})
    storage.write_dataframe(session.session_id, "nums", df)

    res = execute_safe_query(storage, session.session_id, "SELECT val FROM nums")
    assert [r["val"] for r in res.rows] == [1.0, None, None, None]


def test_session_isolation_and_deletion(tmp_path: Path) -> None:
    settings = Settings(app_env="test", session_storage_dir=tmp_path)
    storage = SessionStorageManager(settings)
    s1 = storage.create_session()
    s2 = storage.create_session()

    storage.write_dataframe(s1.session_id, "secret_a", pd.DataFrame({"x": [1]}))
    storage.write_dataframe(s2.session_id, "secret_b", pd.DataFrame({"x": [2]}))

    # Session 2 cannot see or query Session 1's table
    assert storage.list_tables(s2.session_id) == ["secret_b"]
    with pytest.raises(SQLSecurityError):
        execute_safe_query(storage, s2.session_id, "SELECT * FROM secret_a")

    # Explicit session deletion removes DuckDB file
    db_path = storage.get_db_path(s1.session_id)
    assert db_path.exists()
    assert storage.delete_session(s1.session_id) is True
    assert not db_path.exists()


def test_ttl_session_cleanup(tmp_path: Path) -> None:
    settings = Settings(app_env="test", session_storage_dir=tmp_path, session_ttl_minutes=30)
    storage = SessionStorageManager(settings)
    old_session = storage.create_session()
    fresh_session = storage.create_session()

    # Backdate old_session
    storage._sessions[old_session.session_id]["last_accessed_at"] = datetime.now(UTC) - timedelta(
        minutes=45
    )

    removed = storage.cleanup_expired_sessions()
    assert removed == 1
    assert not storage.session_exists(old_session.session_id)
    assert storage.session_exists(fresh_session.session_id)


def test_oversized_upload_rejected() -> None:
    with pytest.raises(IngestionError, match="exceeds maximum"):
        parse_dataframe(b"a,b\n1,2\n" * 100, "big.csv", max_bytes=100)


@pytest.mark.parametrize(
    "blocked_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/data.csv",
        "http://localhost:8000/secret",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal.csv",
        "http://192.168.1.1/config.json",
        "http://[::1]/secret",
    ],
)
def test_ssrf_urls_blocked(blocked_url: str) -> None:
    with pytest.raises(SSRFBlockedError):
        validate_public_url(blocked_url)
