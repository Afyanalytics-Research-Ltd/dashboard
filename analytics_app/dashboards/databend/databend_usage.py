"""Databend query-history access and normalization for the usage dashboard."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env", override=False)

USAGE_SOURCES = ("system.query_log", "system_history.query_history")
EXPECTED_COLUMNS = (
    "event_time",
    "sql_user",
    "current_database",
    "databases",
    "tables",
    "query_kind",
    "query_text",
    "query_duration_ms",
    "scan_rows",
    "scan_bytes",
    "result_rows",
    "exception_code",
    "exception_text",
    "query_id",
    "log_type_name",
)


class DatabendUsageError(RuntimeError):
    """A Databend query-history request could not be completed."""


class DatabendHTTPClient:
    """Small read-only HTTP client for Databend query history."""

    def __init__(
        self,
        base_url: str,
        user: str,
        password: str,
        timeout: int = 60,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.auth = (user, password)
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "DatabendHTTPClient":
        base_url = os.getenv("DATABEND_HTTP_URL", "http://databend:8000").strip()
        if not base_url:
            raise DatabendUsageError("DATABEND_HTTP_URL is not configured.")
        return cls(
            base_url=base_url,
            user=os.getenv("DATABEND_USER", "databend").strip(),
            password=os.getenv("DATABEND_PASSWORD", "").strip(),
        )

    def query(self, sql: str, max_rows: int = 10_000) -> tuple[list[str], list[list]]:
        try:
            response = requests.post(
                f"{self.base_url}/v1/query/",
                json={"sql": sql},
                auth=self.auth,
                headers={"Content-Type": "application/json"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise DatabendUsageError(f"Databend request failed: {exc}") from exc
        except ValueError as exc:
            raise DatabendUsageError("Databend returned invalid JSON.") from exc

        if payload.get("error"):
            error = payload["error"]
            message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
            raise DatabendUsageError(message)

        columns = [column["name"] for column in payload.get("schema", [])]
        rows = list(payload.get("data", []))
        next_uri = payload.get("next_uri")

        while next_uri and len(rows) < max_rows:
            try:
                response = requests.get(
                    f"{self.base_url}{next_uri}",
                    auth=self.auth,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                page = response.json()
            except requests.RequestException as exc:
                raise DatabendUsageError(f"Databend pagination failed: {exc}") from exc
            except ValueError as exc:
                raise DatabendUsageError("Databend pagination returned invalid JSON.") from exc

            if page.get("error"):
                error = page["error"]
                message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
                raise DatabendUsageError(message)
            rows.extend(page.get("data", []))
            next_uri = page.get("next_uri")

        return columns, rows[:max_rows]


def usage_query(source: str) -> str:
    if source not in USAGE_SOURCES:
        raise ValueError(f"Unsupported query-history source: {source}")
    return (
        f"SELECT * FROM {source} "
        "ORDER BY event_time DESC LIMIT 10000"
    )


def discover_usage_source(
    client: DatabendHTTPClient,
) -> tuple[str | None, pd.DataFrame, list[str]]:
    """Try the query log, then durable history if it is available."""
    errors: list[str] = []
    for source in USAGE_SOURCES:
        try:
            columns, rows = client.query(usage_query(source))
            return source, normalize_usage_frame(columns, rows), errors
        except DatabendUsageError as exc:
            errors.append(f"{source}: {exc}")
    return None, pd.DataFrame(), errors


def normalize_usage_frame(columns: Iterable[str], rows: Iterable[Iterable]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows), columns=list(columns))
    frame.columns = [str(column).lower() for column in frame.columns]

    for column in EXPECTED_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA

    frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True, errors="coerce")
    for column in ("query_duration_ms", "scan_rows", "scan_bytes", "result_rows", "exception_code"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in ("sql_user", "current_database", "query_kind", "query_text", "exception_text"):
        frame[column] = frame[column].fillna("").astype(str)

    frame["log_type_name"] = frame["log_type_name"].fillna("").astype(str)
    frame["query_id"] = frame["query_id"].fillna("").astype(str)
    return frame


def parse_table_names(value) -> list[str]:
    """Parse Databend array/string table fields into a flat list."""
    if value is None or value is pd.NA:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]

    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            parsed = text

    if isinstance(parsed, (list, tuple, set)):
        return [str(item).strip() for item in parsed if str(item).strip()]
    if isinstance(parsed, str):
        return [item.strip() for item in parsed.split(",") if item.strip()]
    return []


def _clean_identifier(value: str) -> str:
    return value.strip().strip('"').strip("`")


def schemas_for_row(row: pd.Series) -> set[str]:
    """Return database names referenced by a query log row."""
    current_database = _clean_identifier(str(row.get("current_database", "")))
    tables = parse_table_names(row.get("tables"))
    schemas: set[str] = set()

    for table in tables:
        table = table.strip()
        if "." in table:
            schema = table.rsplit(".", 1)[0]
            schema = _clean_identifier(schema)
        else:
            schema = current_database
        if schema and schema.lower() not in {"system", "information_schema"}:
            schemas.add(schema)

    if not schemas and current_database and current_database.lower() not in {
        "system",
        "information_schema",
    }:
        schemas.add(current_database)
    return schemas


def schema_labels(frame: pd.DataFrame) -> list[str]:
    return [", ".join(sorted(schemas_for_row(row))) for _, row in frame.iterrows()]


def filter_by_schemas(frame: pd.DataFrame, selected: Iterable[str]) -> pd.DataFrame:
    selected_set = set(selected)
    if not selected_set:
        return frame.iloc[0:0].copy()
    mask = [bool(schemas_for_row(row) & selected_set) for _, row in frame.iterrows()]
    return frame.loc[mask].copy()


def schema_usage(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    for _, row in frame.iterrows():
        for schema in schemas_for_row(row):
            records.append({
                "schema": schema,
                "query_count": 1,
                "failed": int(is_failed(row)),
                "duration_ms": _safe_float(row.get("query_duration_ms")),
                "scan_bytes": _safe_float(row.get("scan_bytes")),
            })
    if not records:
        return pd.DataFrame(columns=[
            "schema", "query_count", "failed", "duration_ms", "scan_bytes"
        ])
    usage = pd.DataFrame(records).groupby("schema", as_index=False).agg(
        query_count=("query_count", "sum"),
        failed=("failed", "sum"),
        avg_duration_ms=("duration_ms", "mean"),
        scan_bytes=("scan_bytes", "sum"),
    )
    return usage.sort_values("query_count", ascending=False)


def table_usage(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    for _, row in frame.iterrows():
        current_database = _clean_identifier(str(row.get("current_database", "")))
        tables = parse_table_names(row.get("tables"))
        for table in tables:
            table = table.strip()
            if "." not in table and current_database:
                table = f"{current_database}.{table}"
            if table:
                records.append({"table": table, "query_count": 1})
    if not records:
        return pd.DataFrame(columns=["table", "query_count"])
    return (
        pd.DataFrame(records)
        .groupby("table", as_index=False)
        .sum()
        .sort_values("query_count", ascending=False)
    )


def is_failed(row: pd.Series) -> bool:
    code = pd.to_numeric(row.get("exception_code"), errors="coerce")
    if pd.isna(code):
        code = 0
    return bool(code != 0 or str(row.get("exception_text", "")).strip())


def _safe_float(value) -> float:
    number = pd.to_numeric(value, errors="coerce")
    return 0.0 if pd.isna(number) else float(number)


def filter_usage(frame: pd.DataFrame, hours: int) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)
    return frame.loc[frame["event_time"].ge(cutoff)].copy()
