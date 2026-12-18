from pathlib import Path

import pytest

from app.core.config import REPO_ROOT, Settings
from app.engine.ingestion import ingest_bytes_to_session
from app.engine.sql_runner import execute_safe_query
from app.engine.storage import SessionStorageManager
from app.semantic.loader import (
    SemanticRegistry,
    SemanticValidationError,
    get_sensitive_columns,
    load_semantic_file,
    parse_semantic_yaml,
    render_semantic_context,
)


def test_load_bundled_semantic_yaml_files() -> None:
    amazon_model = load_semantic_file(REPO_ROOT / "sample_data" / "semantic" / "amazon_sales.yaml")
    ipl_model = load_semantic_file(REPO_ROOT / "sample_data" / "semantic" / "ipl_auction.yaml")

    assert amazon_model.name == "amazon_sales_analytics"
    assert "realized_revenue" in amazon_model.metrics
    assert "cancellation_rate" in amazon_model.metrics
    assert get_sensitive_columns(amazon_model) == {"amazon_sales_2025": {"customer_name"}}

    assert ipl_model.name == "ipl_auction_analytics"
    assert "total_squad_spend" in ipl_model.metrics


def test_amazon_semantic_metrics_execute_cleanly_in_duckdb(tmp_path: Path) -> None:
    """Every metric SQL expression in amazon_sales.yaml must execute cleanly on real data."""
    settings = Settings(app_env="test", session_storage_dir=tmp_path)
    storage = SessionStorageManager(settings)
    session = storage.create_session()

    csv_path = REPO_ROOT / "sample_data" / "amazon_sales_2025.csv"
    ingest_bytes_to_session(storage, session.session_id, csv_path.read_bytes(), csv_path.name)

    model = load_semantic_file(REPO_ROOT / "sample_data" / "semantic" / "amazon_sales.yaml")
    for metric_name, metric in model.metrics.items():
        sql = f"SELECT {metric.expression} AS {metric_name} FROM amazon_sales_2025"
        res = execute_safe_query(storage, session.session_id, sql)
        assert res.row_count == 1
        assert res.rows[0][metric_name] is not None

    # Verify realized_revenue < gross_order_value (since cancelled/pending orders exist)
    rev_res = execute_safe_query(
        storage,
        session.session_id,
        f"SELECT {model.metrics['realized_revenue'].expression} AS realized, "
        f"{model.metrics['gross_order_value'].expression} AS gross "
        "FROM amazon_sales_2025",
    )
    assert rev_res.rows[0]["realized"] < rev_res.rows[0]["gross"]


def test_render_semantic_context_includes_metrics_and_pii() -> None:
    model = load_semantic_file(REPO_ROOT / "sample_data" / "semantic" / "amazon_sales.yaml")
    rendered = render_semantic_context(model, active_tables={"amazon_sales_2025"})
    assert "realized_revenue" in rendered
    assert "strptime(date, '%d-%m-%y')" in rendered
    assert "SENSITIVE/PII" in rendered


def test_semantic_registry_session_lifecycle() -> None:
    registry = SemanticRegistry()
    model = load_semantic_file(REPO_ROOT / "sample_data" / "semantic" / "amazon_sales.yaml")
    registry.set_model("sess1", model)
    assert registry.get_model("sess1") == model
    assert registry.get_model("sess2") is None
    assert registry.delete_model("sess1") is True
    assert registry.get_model("sess1") is None


@pytest.mark.parametrize(
    "bad_yaml",
    [
        "",
        "   ",
        "- just a list",
        "name: [unclosed",
        "description: missing_required_name_field",
    ],
)
def test_invalid_semantic_yaml_rejected(bad_yaml: str) -> None:
    with pytest.raises(SemanticValidationError):
        parse_semantic_yaml(bad_yaml)
