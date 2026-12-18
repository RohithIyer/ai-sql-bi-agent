from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _make_test_client() -> TestClient:
    settings = Settings(app_env="test", openai_api_key="")
    return TestClient(create_app(settings), raise_server_exceptions=False)


def test_liveness_probe() -> None:
    client = _make_test_client()
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert "X-Request-ID" in response.headers


def test_readiness_probe_does_not_leak_session_state() -> None:
    client = _make_test_client()
    response = client.get("/health/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["version"] == "2.0.0"
    assert body["llm_configured"] is False
    assert "tables_loaded" not in body
    assert "database_active" not in body


def test_unhandled_error_hides_traceback() -> None:
    settings = Settings(app_env="test", openai_api_key="")
    app = create_app(settings)

    @app.get("/_boom")
    async def _boom() -> None:
        raise RuntimeError("secret internal failure")

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/_boom")
    assert response.status_code == 500
    body = response.json()
    assert body == {"detail": "An internal server error occurred."}
    assert "secret internal failure" not in response.text
    assert "Traceback" not in response.text


def test_frontend_served_and_free_of_innerhtml() -> None:
    from app.core.config import REPO_ROOT

    client = _make_test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    assert "AI SQL BI Agent" in resp.text

    js_source = (REPO_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js_source
    assert "outerHTML" not in js_source
    assert "document.write" not in js_source
