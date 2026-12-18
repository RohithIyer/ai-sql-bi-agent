import threading
from pathlib import Path

import yaml
from pydantic import ValidationError

from app.core.logging import audit_log
from app.semantic.models import SemanticModel


class SemanticValidationError(ValueError):
    """Raised when a semantic layer YAML definition is invalid."""


def parse_semantic_yaml(yaml_text: str) -> SemanticModel:
    """Safely parse and validate a semantic layer YAML string."""
    if not yaml_text or not yaml_text.strip():
        raise SemanticValidationError("Semantic YAML cannot be empty.")
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise SemanticValidationError(f"Invalid YAML syntax: {exc}") from exc

    if not isinstance(raw, dict):
        raise SemanticValidationError("Semantic YAML root must be a mapping/object.")

    try:
        return SemanticModel.model_validate(raw)
    except ValidationError as exc:
        raise SemanticValidationError(f"Invalid semantic model schema: {exc}") from exc


def load_semantic_file(path: Path) -> SemanticModel:
    """Load and validate a semantic model from a YAML file on disk."""
    if not path.exists():
        raise SemanticValidationError(f"Semantic file not found: {path}")
    return parse_semantic_yaml(path.read_text(encoding="utf-8"))


def get_sensitive_columns(model: SemanticModel | None) -> dict[str, set[str]]:
    """Return mapping of table_name -> set of columns flagged as sensitive."""
    if model is None:
        return {}
    sensitive: dict[str, set[str]] = {}
    for table_name, table_ann in model.tables.items():
        cols = {col_name for col_name, col_ann in table_ann.columns.items() if col_ann.sensitive}
        if cols:
            sensitive[table_name] = cols
    return sensitive


def render_semantic_context(
    model: SemanticModel | None,
    active_tables: set[str] | None = None,
) -> str:
    """Render a compact, high-signal business context block for LLM prompts."""
    if model is None:
        return ""

    lines: list[str] = [f"Semantic Model: {model.name}"]
    if model.description:
        lines.append(f"Overview: {model.description}")

    if model.business_rules:
        lines.append("\nBusiness Rules:")
        for rule in model.business_rules:
            lines.append(f"- {rule}")

    if model.metrics:
        lines.append("\nDefined Business Metrics:")
        for metric_name, metric in model.metrics.items():
            if active_tables and metric.table and metric.table not in active_tables:
                continue
            syn = f" (synonyms: {', '.join(metric.synonyms)})" if metric.synonyms else ""
            lines.append(f"- {metric_name}{syn}: {metric.description}")
            lines.append(f"  SQL expression: {metric.expression}")

    if model.tables:
        table_lines: list[str] = []
        for table_name, table_ann in model.tables.items():
            if active_tables and table_name not in active_tables:
                continue
            if table_ann.description:
                table_lines.append(f"- Table {table_name}: {table_ann.description}")
            for col_name, col_ann in table_ann.columns.items():
                parts: list[str] = []
                if col_ann.description:
                    parts.append(col_ann.description)
                if col_ann.synonyms:
                    parts.append(f"synonyms: {', '.join(col_ann.synonyms)}")
                if col_ann.date_format:
                    parts.append(f"date format: {col_ann.date_format}")
                if col_ann.sensitive:
                    parts.append("SENSITIVE/PII - avoid exposing unless explicitly requested")
                if parts:
                    table_lines.append(f"  * {table_name}.{col_name}: {'; '.join(parts)}")
        if table_lines:
            lines.append("\nTable & Column Business Context:")
            lines.extend(table_lines)

    if model.joins:
        join_lines: list[str] = []
        for join in model.joins:
            if active_tables and (
                join.left_table not in active_tables or join.right_table not in active_tables
            ):
                continue
            desc = f" ({join.description})" if join.description else ""
            join_lines.append(
                f"- {join.left_table}.{join.left_column} {join.join_type} JOIN "
                f"{join.right_table}.{join.right_column}{desc}"
            )
        if join_lines:
            lines.append("\nConfigured Joins:")
            lines.extend(join_lines)

    return "\n".join(lines)


class SemanticRegistry:
    """In-memory session-scoped registry for attached semantic models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[str, SemanticModel] = {}

    def set_model(self, session_id: str, model: SemanticModel) -> SemanticModel:
        with self._lock:
            self._models[session_id] = model
        audit_log(
            "semantic_model_attached",
            session_id=session_id,
            model_name=model.name,
            metric_count=len(model.metrics),
        )
        return model

    def get_model(self, session_id: str) -> SemanticModel | None:
        with self._lock:
            return self._models.get(session_id)

    def delete_model(self, session_id: str) -> bool:
        with self._lock:
            removed = self._models.pop(session_id, None) is not None
        if removed:
            audit_log("semantic_model_deleted", session_id=session_id)
        return removed
