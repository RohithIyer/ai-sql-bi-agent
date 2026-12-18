import json
from pathlib import Path

from app.core.config import REPO_ROOT, Settings
from app.engine.ingestion import ingest_bytes_to_session
from app.engine.sql_runner import execute_safe_query
from app.engine.storage import SessionStorageManager


def test_all_golden_reference_sql_queries_execute_cleanly(tmp_path: Path) -> None:
    """Guarantee every analytical golden question's reference SQL is valid and non-empty."""
    cases = json.loads((REPO_ROOT / "evaluations" / "golden_questions.json").read_text("utf-8"))
    settings = Settings(app_env="test", session_storage_dir=tmp_path)
    storage = SessionStorageManager(settings)

    amz_sid = storage.create_session().session_id
    amz_csv = REPO_ROOT / "sample_data" / "amazon_sales_2025.csv"
    ingest_bytes_to_session(storage, amz_sid, amz_csv.read_bytes(), amz_csv.name)

    ipl_sid = storage.create_session().session_id
    for csv_path in sorted((REPO_ROOT / "sample_data" / "ipl").glob("*.csv")):
        ingest_bytes_to_session(storage, ipl_sid, csv_path.read_bytes(), csv_path.name)

    sessions = {"amazon_sales": amz_sid, "ipl": ipl_sid}
    analytical_cases = [c for c in cases if c["reference_sql"]]
    assert len(analytical_cases) >= 25

    for case in analytical_cases:
        res = execute_safe_query(storage, sessions[case["dataset"]], case["reference_sql"])
        assert res.row_count > 0, f"Reference SQL for {case['id']} returned 0 rows"
