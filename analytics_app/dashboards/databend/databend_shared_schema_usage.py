"""Monitor shared-schema usage from Databend query history."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from databend_usage import (  # noqa: E402
    DatabendHTTPClient,
    DatabendUsageError,
    discover_usage_source,
    filter_by_schemas,
    filter_usage,
    is_failed,
    schema_labels,
    schema_usage,
    table_usage,
)


try:
    st.set_page_config(
        page_title="Databend shared-schema usage",
        page_icon="🗄️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
except st.errors.StreamlitAPIException:
    pass


@st.cache_data(ttl=60, show_spinner=False)
def _load_usage_data() -> tuple[str | None, pd.DataFrame, list[str]]:
    try:
        client = DatabendHTTPClient.from_env()
        source, frame, errors = discover_usage_source(client)
        return source, frame, errors
    except DatabendUsageError as exc:
        return None, pd.DataFrame(), [str(exc)]


def _format_bytes(value: float) -> str:
    value = float(value or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} PB"


def _time_series(frame: pd.DataFrame, bucket: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["queries"])
    return (
        frame.set_index("event_time")
        .resample(bucket)
        .size()
        .rename("queries")
        .to_frame()
    )


st.title("Databend shared-schema usage")
st.caption(
    "Monitor query activity across shared Databend databases/schemas. "
    "Query history is read server-side; credentials are never sent to the browser."
)

source, frame, errors = _load_usage_data()

if source is None:
    st.error("Databend query history is unavailable.")
    for error in errors:
        st.caption(error)
    st.info(
        "Use Databend v1.2.957 or newer and enable `system.query_log`, or enable "
        "Enterprise `system_history.query_history`. The repository currently "
        "pins Databend v1.2.881."
    )
    st.stop()

source_description = {
    "system.query_log": "system.query_log (in-memory, current server)",
    "system_history.query_history": "system_history.query_history (durable)",
}
st.caption(f"Source: {source_description[source]}")

time_range = st.sidebar.selectbox(
    "Time range",
    ["1 hour", "24 hours", "7 days"],
    index=1,
)
hours = {"1 hour": 1, "24 hours": 24, "7 days": 168}[time_range]

if st.sidebar.button("Refresh now", use_container_width=True):
    _load_usage_data.clear()
    st.rerun()

filtered = filter_usage(frame, hours)

schema_options = sorted(
    schema_usage(filtered)["schema"].tolist()
) if not filtered.empty else []
selected_schemas = st.sidebar.multiselect(
    "Shared schemas",
    options=schema_options,
    default=schema_options,
)
if schema_options:
    filtered = filter_by_schemas(filtered, selected_schemas)

user_options = sorted(filtered["sql_user"].dropna().astype(str).unique().tolist())
selected_users = st.sidebar.multiselect(
    "Users",
    options=user_options,
    default=user_options,
)
if user_options:
    filtered = filtered.loc[filtered["sql_user"].isin(selected_users)].copy()

kind_options = sorted(filtered["query_kind"].dropna().astype(str).unique().tolist())
selected_kinds = st.sidebar.multiselect(
    "Query kind",
    options=kind_options,
    default=kind_options,
)
if kind_options:
    filtered = filtered.loc[filtered["query_kind"].isin(selected_kinds)].copy()

if filtered.empty:
    st.info("No query history matches the selected time range and filters.")
    st.stop()

failed_count = int(filtered.apply(is_failed, axis=1).sum())
avg_duration = float(filtered["query_duration_ms"].mean(skipna=True) or 0)
scan_bytes = float(filtered["scan_bytes"].sum(skipna=True) or 0)

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Queries", f"{len(filtered):,}")
kpi2.metric("Unique users", f"{filtered['sql_user'].nunique():,}")
kpi3.metric("Failed", f"{failed_count:,}")
kpi4.metric("Avg duration", f"{avg_duration:,.0f} ms")
kpi5.metric("Scan bytes", _format_bytes(scan_bytes))

st.divider()

chart1, chart2 = st.columns(2)
with chart1:
    st.subheader("Queries over time")
    bucket = "5min" if hours == 1 else ("1h" if hours == 24 else "1d")
    st.line_chart(_time_series(filtered, bucket), x_label="Time", y_label="Queries")

with chart2:
    st.subheader("Usage by shared schema")
    usage = schema_usage(filtered)
    if usage.empty:
        st.caption("No schema references found.")
    else:
        st.bar_chart(
            usage.set_index("schema")[["query_count"]],
            x_label="Schema",
            y_label="Queries",
        )

chart3, chart4 = st.columns(2)
with chart3:
    st.subheader("Top users")
    users = filtered.groupby("sql_user").size().sort_values(ascending=False).head(10)
    st.bar_chart(users, x_label="User", y_label="Queries")

with chart4:
    st.subheader("Top tables")
    tables = table_usage(filtered).head(10)
    if tables.empty:
        st.caption("No table references found.")
    else:
        st.bar_chart(
            tables.set_index("table")[["query_count"]],
            x_label="Table",
            y_label="Queries",
        )

st.subheader("Query details")
show_sql = st.checkbox("Show query text", value=False)
details = filtered.copy()
details["schema"] = schema_labels(details)
details["status"] = details.apply(
    lambda row: "Error" if is_failed(row) else "Success",
    axis=1,
)
detail_columns = [
    "event_time",
    "schema",
    "sql_user",
    "query_kind",
    "status",
    "query_duration_ms",
    "scan_rows",
    "scan_bytes",
    "result_rows",
]
if show_sql:
    detail_columns.append("query_text")

st.dataframe(
    details[detail_columns].sort_values("event_time", ascending=False),
    use_container_width=True,
    hide_index=True,
    column_config={
        "event_time": st.column_config.DatetimeColumn("Time", timezone="UTC"),
        "query_duration_ms": st.column_config.NumberColumn("Duration (ms)", format="%d"),
        "scan_rows": st.column_config.NumberColumn("Scan rows", format="%d"),
        "scan_bytes": st.column_config.NumberColumn("Scan bytes", format="%d"),
        "result_rows": st.column_config.NumberColumn("Result rows", format="%d"),
    },
)

st.caption(
    "schema usage counts a query once per referenced shared schema. "
    "`system.query_log` is server-local and in-memory; use durable "
    "`system_history.query_history` for longer-term monitoring."
)
