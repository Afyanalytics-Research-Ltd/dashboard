from __future__ import annotations

import pandas as pd

from analytics_app.dashboards.databend.databend_usage import (
    DatabendUsageError,
    discover_usage_source,
    filter_by_schemas,
    normalize_usage_frame,
    parse_table_names,
    schema_usage,
)


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def query(self, sql: str, max_rows: int = 10_000):
        self.calls.append(sql)
        if "system.query_log" in sql:
            raise DatabendUsageError("missing")
        return (
            ["event_time", "sql_user", "current_database", "tables", "exception_code"],
            [["2026-12-18T10:00:00Z", "alice", "REPORTING", "['REPORTING.TOTALS']", 0]],
        )


def test_discover_usage_source_falls_back_to_history():
    client = FakeClient()

    source, frame, errors = discover_usage_source(client)

    assert source == "system_history.query_history"
    assert frame.loc[0, "sql_user"] == "alice"
    assert errors == ["system.query_log: missing"]


def test_normalize_usage_frame_adds_expected_columns():
    frame = normalize_usage_frame(
        ["EVENT_TIME", "SQL_USER", "QUERY_DURATION_MS"],
        [["2026-12-18T10:00:00Z", "alice", "12"]],
    )

    assert frame["event_time"].dt.tz is not None
    assert frame.loc[0, "query_duration_ms"] == 12
    assert "scan_bytes" in frame.columns


def test_schema_usage_and_filter_use_referenced_databases():
    frame = normalize_usage_frame(
        ["event_time", "sql_user", "current_database", "tables", "exception_code"],
        [
            ["2026-12-18T10:00:00Z", "alice", "REPORTING", "['REPORTING.TOTALS']", 0],
            ["2026-12-18T10:01:00Z", "bob", "PUBLIC", "['REPORTING.USERS']", 0],
        ],
    )

    usage = schema_usage(frame)
    filtered = filter_by_schemas(frame, ["REPORTING"])

    assert usage.loc[usage["schema"] == "REPORTING", "query_count"].iloc[0] == 2
    assert len(filtered) == 2
    assert parse_table_names("['REPORTING.TOTALS']") == ["REPORTING.TOTALS"]


def test_schema_usage_handles_missing_numeric_metrics():
    frame = normalize_usage_frame(
        ["event_time", "sql_user", "current_database", "tables"],
        [["2026-12-18T10:00:00Z", "alice", "REPORTING", "['REPORTING.TOTALS']"]],
    )

    usage = schema_usage(frame)

    assert usage.loc[0, "avg_duration_ms"] == 0
    assert usage.loc[0, "scan_bytes"] == 0
