import ipaddress
import re
import socket
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import pandas as pd

from app.core.config import Settings, get_settings
from app.core.logging import audit_log
from app.engine.models import TableSchema
from app.engine.storage import SessionStorageManager

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".parquet"}

SQL_RESERVED_WORDS = {
    "select",
    "from",
    "where",
    "group",
    "order",
    "by",
    "table",
    "index",
    "join",
    "union",
    "limit",
    "offset",
    "insert",
    "update",
    "delete",
    "drop",
    "create",
    "alter",
    "as",
    "in",
    "on",
    "and",
    "or",
    "not",
    "null",
    "true",
    "false",
    "case",
    "when",
    "then",
    "else",
    "end",
    "having",
    "distinct",
    "all",
    "values",
    "set",
    "into",
    "user",
}


class IngestionError(ValueError):
    """Raised when uploaded or remote data fails validation or parsing."""


class SSRFBlockedError(PermissionError):
    """Raised when a remote URL targets a disallowed scheme or private/internal IP."""


def sanitize_identifier(raw_name: Any, fallback: str = "col") -> str:
    """Convert an arbitrary file or column name into a clean, safe SQL identifier."""
    text = str(raw_name).strip().lower()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", text).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"{fallback}_{cleaned}"
    if cleaned in SQL_RESERVED_WORDS:
        cleaned = f"{cleaned}_col"
    return cleaned[:63]


def sanitize_columns(columns: list[Any]) -> list[str]:
    """Sanitize and deduplicate a list of DataFrame column names."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for idx, col in enumerate(columns):
        base = sanitize_identifier(col, fallback=f"col_{idx + 1}")
        count = seen.get(base, 0) + 1
        seen[base] = count
        name = base if count == 1 else f"{base}_{count}"
        result.append(name)
    return result


def derive_table_name(filename: str, existing_tables: set[str] | None = None) -> str:
    """Derive a clean, unique table name from a filename."""
    stem = Path(filename).stem
    base = sanitize_identifier(stem, fallback="dataset")
    existing = existing_tables or set()
    if base not in existing:
        return base
    suffix = 2
    while f"{base}_{suffix}" in existing:
        suffix += 1
    return f"{base}_{suffix}"


def _infer_extension(filename: str, content_type: str = "") -> str:
    ext = Path(filename).suffix.lower()
    if ext in SUPPORTED_EXTENSIONS:
        return ext
    ct = content_type.lower()
    if "csv" in ct:
        return ".csv"
    if "excel" in ct or "spreadsheet" in ct:
        return ".xlsx"
    if "json" in ct:
        return ".json"
    if "parquet" in ct:
        return ".parquet"
    return ""


def parse_dataframe(
    raw_bytes: bytes,
    filename: str,
    content_type: str = "",
    max_bytes: int | None = None,
) -> pd.DataFrame:
    """Parse uploaded/downloaded bytes into a cleaned Pandas DataFrame."""
    settings = get_settings()
    limit = max_bytes if max_bytes is not None else settings.max_upload_bytes

    if not raw_bytes:
        raise IngestionError("File is empty.")
    if len(raw_bytes) > limit:
        raise IngestionError(f"File exceeds maximum allowed size of {limit // (1024 * 1024)} MB.")

    ext = _infer_extension(filename, content_type)
    if not ext:
        raise IngestionError(
            "Unsupported file type. Supported formats: CSV, Excel (.xlsx/.xls), JSON, Parquet."
        )

    buf = BytesIO(raw_bytes)
    try:
        if ext == ".csv":
            df = pd.read_csv(buf)
        elif ext in {".xlsx", ".xls"}:
            df = pd.read_excel(buf)
        elif ext == ".json":
            df = pd.read_json(buf)
        elif ext == ".parquet":
            df = pd.read_parquet(buf)
        else:
            raise IngestionError(f"Unsupported extension: {ext}")
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError(f"Failed to parse {ext} file '{filename}': {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise IngestionError(f"File '{filename}' contains no rows or columns.")

    df.columns = sanitize_columns(list(df.columns))
    return df


def validate_public_url(url: str) -> str:
    """Validate URL scheme and verify all resolved IPs are public (SSRF protection)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        audit_log("ssrf_blocked", reason="disallowed_scheme", scheme=parsed.scheme)
        raise SSRFBlockedError("Only http and https URLs are allowed.")
    if not parsed.hostname:
        audit_log("ssrf_blocked", reason="missing_hostname")
        raise SSRFBlockedError("URL must include a valid hostname.")

    hostname = parsed.hostname.lower()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        audit_log("ssrf_blocked", reason="local_hostname", hostname=hostname)
        raise SSRFBlockedError("Access to local hostnames is blocked.")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port)
    except socket.gaierror as exc:
        raise IngestionError(f"Could not resolve hostname '{hostname}'.") from exc

    for _, _, _, _, sockaddr in addr_infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            audit_log("ssrf_blocked", reason="non_public_ip", hostname=hostname, ip=str(ip))
            raise SSRFBlockedError("Access to private or internal network addresses is blocked.")

    return url.strip()


def safe_download_url(
    url: str,
    *,
    settings: Settings | None = None,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[bytes, str, str]:
    """Safely download remote content with SSRF checks, no redirects, and hard size cap."""
    cfg = settings or get_settings()
    validated_url = validate_public_url(url)
    max_bytes = cfg.max_download_bytes

    try:
        with (
            httpx.Client(timeout=timeout, follow_redirects=False) as client,
            client.stream(method.upper(), validated_url, headers=headers) as response,
        ):
            if 300 <= response.status_code < 400:
                audit_log(
                    "ssrf_blocked",
                    reason="redirect_blocked",
                    status_code=response.status_code,
                )
                raise SSRFBlockedError("HTTP redirects are disabled for security.")
            response.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes(chunk_size=65536):
                total += len(chunk)
                if total > max_bytes:
                    raise IngestionError(
                        f"Remote file exceeds maximum size of {cfg.max_download_mb} MB."
                    )
                chunks.append(chunk)
            content_type = response.headers.get("content-type", "")
    except (SSRFBlockedError, IngestionError):
        raise
    except httpx.HTTPError as exc:
        raise IngestionError(f"Failed to download URL: {exc}") from exc

    parsed = urlparse(validated_url)
    filename = Path(parsed.path).name or "remote_dataset.csv"
    return b"".join(chunks), filename, content_type


def ingest_bytes_to_session(
    storage: SessionStorageManager,
    session_id: str,
    raw_bytes: bytes,
    filename: str,
    content_type: str = "",
    table_name_override: str | None = None,
) -> TableSchema:
    """Parse bytes into a DataFrame and persist it into the session's DuckDB database."""
    df = parse_dataframe(
        raw_bytes=raw_bytes,
        filename=filename,
        content_type=content_type,
        max_bytes=storage.settings.max_upload_bytes,
    )
    existing = set(storage.list_tables(session_id))
    table_name = (
        sanitize_identifier(table_name_override, fallback="dataset")
        if table_name_override
        else derive_table_name(filename, existing_tables=existing)
    )
    return storage.write_dataframe(
        session_id=session_id,
        table_name=table_name,
        df=df,
        source_name=filename,
    )
