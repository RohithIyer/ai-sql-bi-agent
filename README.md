# AI SQL BI Agent — Intelligent Self-Service Analytics Platform (v2.0)

An AI-powered Business Intelligence and Text-to-SQL web application built with **FastAPI**, **DuckDB**, **SQLGlot**, a **YAML Semantic Layer**, and **LangGraph**.

Upload CSV, Excel, JSON, or Parquet datasets (or load bundled sample data), attach business metric definitions in YAML, ask questions in plain English, and inspect validated read-only DuckDB SQL, paginated tables, and Chart.js visualizations.

> **Version history:** The original V1.0 Flask/SQLite prototype is preserved on the `v1.0-legacy` Git tag (`main`). Version 2.0 (`v2-revamp`) is a ground-up architectural revamp focused on OLAP analytics, defense-in-depth SQL security, semantic metric grounding, deterministic LangGraph orchestration, and reproducible evaluation.

---

## Architecture

```mermaid
flowchart TD
    UI["XSS-Safe Web UI (frontend/index.html + app.js)"] --> API["FastAPI REST API (Pydantic v2, CORS, Rate Limiter, Audit Logs)"]
    API --> LG["LangGraph Deterministic StateGraph"]
    API --> ING["Multi-Format & SSRF-Safe Ingestion (CSV, Excel, JSON, Parquet, URLs)"]
    API --> SEM["Session-Scoped YAML Semantic Layer"]

    LG --> C1["classify_intent (Pre-LLM Injection Guard + Classifier)"]
    C1 -->|analytical| C2["build_context (DuckDB Schema + Semantic YAML)"]
    C1 -->|ambiguous / general / unsupported| END1["respond_non_analytical"]
    C2 --> C3["generate_sql (OpenAI v1 Structured JSON + TTL Cache)"]
    C3 --> C4["validate_sql (SQLGlot AST + Policy Allowlist)"]
    C4 -->|valid| C5["execute_sql (Locked-Down Read-Only DuckDB)"]
    C5 -->|success| C6["analyze_and_visualize"]
    C5 -->|runtime error, <= MAX_SQL_REPAIR_ATTEMPTS| C7["repair_sql"]
    C7 --> C4
```

### Security & Guardrails (Defense in Depth)
- **Session Isolation:** Each user session gets its own UUID-scoped DuckDB file (`SESSION_STORAGE_DIR/<session_id>.duckdb`) with automatic TTL expiry (`SESSION_TTL_MINUTES`) and explicit session/table deletion.
- **6-Layer SQL Sandbox:** SQLGlot AST parsing (`SELECT`/`UNION`/`INTERSECT`/`EXCEPT` only, single statement) → DDL/DML & dangerous DuckDB function denylist (`read_csv_auto`, `glob`, `duckdb_secrets`, `ATTACH`, `COPY`, `PRAGMA`, etc.) → session table authorization → complexity limits (no recursive CTEs, max 10 joins/subqueries) → read-only DuckDB connection with `enable_external_access = false`, `memory_limit`, `threads`, `lock_configuration = true`, wall-clock interrupt timeout, and row truncation cap.
- **SSRF & Upload Protection:** Remote URL ingestion validates `http`/`https` schemes, resolves DNS and blocks private/loopback/link-local IPs (e.g., `127.0.0.1`, `169.254.169.254`), disables HTTP redirects, and enforces a streaming byte cap.
- **Schema-Only LLM Context:** Only table/column metadata, summary statistics, and semantic definitions are sent to OpenAI—never raw dataset rows.
- **XSS-Safe UI & CSV Export:** Frontend renders exclusively via `document.createElement` and `textContent` (zero `innerHTML`) and neutralizes Excel formula prefixes (`=`, `+`, `-`, `@`) on CSV export.

---

## Prerequisites

- **Python 3.11+** (`requires-python = ">=3.11"`)
- **[`uv`](https://docs.astral.sh/uv/)** package manager
- **OpenAI API key** (`OPENAI_API_KEY`) for natural-language SQL generation, explanation, and optimization *(not required for manual SQL execution, dry-run evals, or running the test suite)*
- **Docker** *(optional, for containerized deployment)*

---

## Quick Start (Local Setup)

### 1. Clone the repository
```bash
git clone https://github.com/RohithIyer/ai-sql-bi-agent.git
cd ai-sql-bi-agent
```

### 2. Configure environment variables
```bash
cp .env.example .env
```
Open `.env` and add your OpenAI API key (no spaces or quotes around the value):
```env
OPENAI_API_KEY=sk-proj-your-key-here
```

### 3. Install dependencies
```bash
cd backend
uv sync --dev
```

### 4. Start the server
Run from inside the `backend/` directory so Python resolves the `app` package:
```bash
uv run uvicorn app.main:app --reload --port 8000
```

Open in your browser:
- **Web UI:** `http://localhost:8000`
- **Interactive API Docs (Swagger):** `http://localhost:8000/docs`
- **Liveness Probe:** `http://localhost:8000/health/live`

### Alternative: Run with Docker
```bash
docker compose up --build
```

---

## Configuration Reference

All settings are loaded from `.env` or environment variables via Pydantic Settings (`backend/app/core/config.py`):

| Variable | Default (`config.py`) | Description |
|---|---|---|
| `OPENAI_API_KEY` | `""` | OpenAI API key for LLM endpoints (required for `/ask`, `/explain`, `/optimize`) |
| `APP_ENV` | `development` | Environment (`development`, `staging`, `production`, `test`) |
| `LOG_LEVEL` | `INFO` | Structured JSON log level |
| `ALLOWED_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | Comma-separated CORS allowlist |
| `DEFAULT_LLM_MODEL` | `gpt-4.1-mini` | Default OpenAI model used when request omits `model` |
| `ALLOWED_LLM_MODELS` | `gpt-4.1-mini,gpt-5-mini,gpt-4.1,gpt-5` | Comma-separated allowlist of permitted models (`.env.example` sets `gpt-4.1-mini,gpt-5-mini`) |
| `LLM_TIMEOUT_SECONDS` | `30.0` | Timeout per OpenAI API request |
| `LLM_CACHE_TTL_SECONDS` | `600` | TTL (seconds) for schema-aware in-memory LLM cache |
| `SESSION_STORAGE_DIR` | `./data/sessions` | Directory storing per-session `.duckdb` files |
| `SESSION_TTL_MINUTES` | `60` | Idle minutes before expired session databases are cleaned up |
| `MAX_UPLOAD_MB` | `25` | Maximum uploaded file size (MB) |
| `MAX_DOWNLOAD_MB` | `25` | Maximum remote URL download size (MB) |
| `DUCKDB_MEMORY_LIMIT` | `256MB` | Per-query DuckDB memory ceiling |
| `DUCKDB_THREADS` | `2` | Per-query DuckDB thread limit |
| `QUERY_TIMEOUT_SECONDS` | `5.0` | Hard wall-clock timeout per SQL query |
| `MAX_RESULT_ROWS` | `1000` | Maximum rows returned per query before setting `truncated: true` |
| `MAX_SQL_REPAIR_ATTEMPTS` | `2` | Max LangGraph auto-repair retries on SQL execution/syntax errors |

---

## Usage

### Web UI Walkthrough
1. Open `http://localhost:8000`.
2. In the left sidebar, click **Amazon Sales 2025** (250 e-commerce orders + `amazon_sales.yaml` semantic layer) or **IPL Auction (10 Teams)** (10 team CSVs + `ipl_auction.yaml`), or upload your own CSV/Excel/JSON/Parquet files.
3. Ask a question in **Ask a Business Question** (e.g., *"What is our realized revenue and cancellation rate by product category?"*) and press `Ctrl+Enter`.
4. Review the LangGraph execution trace, token/cost telemetry, generated DuckDB SQL (editable), paginated results table, or switch to **Chart** / **Export CSV**.
5. Click **Reset Session** at any time to permanently delete your session's DuckDB file and semantic model.

### REST API Examples

#### 1. Health Check
```bash
curl http://localhost:8000/health/live
```
Response:
```json
{"status": "ok"}
```

#### 2. Create Session & Load Bundled Amazon Sales Dataset
```bash
SESSION_ID=$(curl -s -X POST http://localhost:8000/api/sessions | jq -r .session_id)
curl -s -X POST "http://localhost:8000/api/sessions/${SESSION_ID}/load-sample/amazon_sales"
```
Loads table `amazon_sales_2025` (250 rows, 11 columns) and attaches the `amazon_sales_analytics` semantic model (5 business metrics).

#### 3. Execute Read-Only DuckDB SQL
```bash
curl -s -X POST "http://localhost:8000/api/sessions/${SESSION_ID}/execute" \
  -H "Content-Type: application/json" \
  -d '{
    "sql": "SELECT category, SUM(CASE WHEN status = '\''Completed'\'' THEN total_sales ELSE 0 END) AS realized_revenue FROM amazon_sales_2025 GROUP BY category ORDER BY realized_revenue DESC LIMIT 3"
  }'
```
Response `result` payload:
```json
{
  "sql": "SELECT category, SUM(CASE WHEN status = 'Completed' THEN total_sales ELSE 0 END) AS realized_revenue FROM amazon_sales_2025 GROUP BY category ORDER BY realized_revenue DESC LIMIT 3",
  "columns": ["category", "realized_revenue"],
  "rows": [
    {"category": "Electronics", "realized_revenue": 55900},
    {"category": "Home Appliances", "realized_revenue": 29400},
    {"category": "Footwear", "realized_revenue": 1620}
  ],
  "row_count": 3,
  "truncated": false,
  "execution_time_ms": 8.87
}
```

#### 4. Ask a Natural-Language Question (LangGraph Workflow)
```bash
curl -s -X POST "http://localhost:8000/api/sessions/${SESSION_ID}/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is our realized revenue and cancellation rate by product category?",
    "model": "gpt-4.1-mini"
  }'
```

### API Endpoint Summary

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health/live`, `/health/ready` | Liveness and readiness probes |
| `POST` / `GET` / `DELETE` | `/api/sessions`, `/api/sessions/{id}` | Create, inspect, or permanently delete a session |
| `POST` | `/api/sessions/{id}/load-sample/{amazon_sales\|ipl}` | Load bundled dataset + semantic YAML |
| `POST` | `/api/sessions/{id}/datasets/upload` | Multi-file upload (CSV, Excel, JSON, Parquet) |
| `POST` | `/api/sessions/{id}/datasets/url` | Concurrent SSRF-safe remote URL ingestion |
| `DELETE` | `/api/sessions/{id}/datasets/{table_name}` | Drop a single table from the session |
| `PUT` / `GET` / `DELETE` | `/api/sessions/{id}/semantic` | Attach, inspect, or detach YAML semantic model |
| `POST` | `/api/sessions/{id}/ask` | Run full LangGraph NL-to-SQL + auto-repair + visualization workflow |
| `POST` | `/api/sessions/{id}/execute` | Execute manual read-only DuckDB SQL through the sandbox |
| `POST` | `/api/sessions/{id}/explain` | Plain-English explanation of a SQL query |
| `POST` | `/api/sessions/{id}/optimize` | Single-call structured optimization suggestions + validated SQL |

---

## Semantic Layer

Attach a YAML semantic model via the UI or `PUT /api/sessions/{id}/semantic` to ground the AI in your organization's business definitions (see `sample_data/semantic/amazon_sales.yaml`):

```yaml
name: amazon_sales_analytics
version: "1.0"
metrics:
  realized_revenue:
    description: Total sales value from completed orders only.
    expression: "SUM(CASE WHEN status = 'Completed' THEN total_sales ELSE 0 END)"
    synonyms: [revenue, net revenue, net sales]
    table: amazon_sales_2025
    format: currency
  cancellation_rate:
    description: Percentage of all orders that were cancelled.
    expression: "ROUND(100.0 * SUM(CASE WHEN status = 'Cancelled' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2)"
    format: percent
```

---

## Testing, Security Scans & Evaluation

Run all quality and security checks from `backend/`:

```bash
cd backend
uv run pytest --cov=app --cov-report=term-missing
uv run ruff check app tests ../evaluations/run_eval.py
uv run bandit -r app -q
```

Run the 34-case golden evaluation benchmark from the repository root:

```bash
# Dry-run: executes all golden reference SQLs against DuckDB ($0 API cost)
uv run --project backend python evaluations/run_eval.py --mode dry-run

# Live LLM benchmark: compares actual query results against ground-truth outputs
uv run --project backend python evaluations/run_eval.py --mode live --model gpt-4.1-mini
```

Reports are written to `evaluations/reports/latest_benchmark.md` with per-category result accuracy, first-pass vs. repaired rate, security pass rate, p50/p95 latency, and estimated USD cost.

---

## Repository Structure

```text
ai-sql-bi-agent/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI factory, middleware, static UI mount
│   │   ├── core/            # Pydantic Settings, structured JSON audit logging
│   │   ├── engine/          # Session-scoped DuckDB, ingestion, SQLGlot sandbox
│   │   ├── semantic/        # YAML semantic layer models & session registry
│   │   ├── ai/              # OpenAI v1 provider + LangGraph StateGraph
│   │   └── api/             # Typed routers (sessions, datasets, semantic, queries, health)
│   ├── tests/               # Unit, integration, adversarial security & eval tests
│   └── pyproject.toml
├── frontend/                # XSS-safe UI (index.html, styles.css, app.js)
├── evaluations/             # 34 golden Q&A cases, benchmark runner & reports
├── sample_data/             # Amazon Sales 2025, IPL Auction CSVs & semantic YAMLs
├── .github/workflows/ci.yml # Automated Ruff, Bandit, Pytest & eval dry-run CI
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

## Contributing & License

1. Fork the repository and create a feature branch.
2. Ensure `ruff check`, `bandit -r app -q`, `pytest`, and `evaluations/run_eval.py --mode dry-run` all pass before opening a pull request.

Licensed under the MIT License — see [LICENSE](LICENSE).
