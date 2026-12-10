"""
Databend connection for KSH V3 Operations Dashboard (MySQL wire protocol).

Two ways in, chosen by the environment:
  - local development: DATABEND_SSH_HOST is set -> an SSH tunnel to the server (DATABEND_SSH_PORT/USER/KEY,
    DATABEND_REMOTE_HOST/PORT), opened on first query and kept for the process lifetime.
  - on the server (streamlit container): no DATABEND_SSH_HOST -> connect straight to Databend on the docker
    network, DATABEND_MYSQL_HOST (default "databend") : DATABEND_MYSQL_PORT (default 3307).
Login: DATABEND_USER / DATABEND_PASSWORD.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import pymysql
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[4] / ".env")


@st.cache_resource(show_spinner=False)
def _tunnel():
    from sshtunnel import SSHTunnelForwarder  # only needed for local development

    t = SSHTunnelForwarder(
        (os.environ["DATABEND_SSH_HOST"], int(os.environ["DATABEND_SSH_PORT"])),
        ssh_username=os.environ["DATABEND_SSH_USER"],
        ssh_pkey=os.environ["DATABEND_SSH_KEY"],
        remote_bind_address=(
            os.environ["DATABEND_REMOTE_HOST"],
            int(os.environ["DATABEND_REMOTE_PORT"]),
        ),
    )
    t.start()
    return t


def _address() -> tuple[str, int]:
    if os.environ.get("DATABEND_SSH_HOST"):
        return "127.0.0.1", _tunnel().local_bind_port
    return os.environ.get("DATABEND_MYSQL_HOST", "databend"), int(os.environ.get("DATABEND_MYSQL_PORT", "3307"))

# Databend MySQL wire lowercases all unquoted identifiers before resolving,
# but columns are stored UPPERCASE. Backtick-quote everything that isn't a
# SQL keyword or function so identifiers reach Databend case-preserved.
_KEYWORDS = frozenset({
    # DML / clause keywords
    "SELECT", "FROM", "WHERE", "AND", "OR", "NOT", "ON", "AS",
    "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "FULL", "CROSS", "NATURAL",
    "WITH", "BY", "GROUP", "ORDER", "HAVING", "DISTINCT",
    "CASE", "WHEN", "THEN", "ELSE", "END",
    "IN", "IS", "NULL", "TRUE", "FALSE", "LIKE", "BETWEEN", "EXISTS",
    "ALL", "ANY", "UNION", "EXCEPT", "INTERSECT",
    "LIMIT", "OFFSET", "ASC", "DESC", "NULLS", "FIRST", "LAST", "QUALIFY",
    "OVER", "PARTITION", "ROWS", "RANGE", "UNBOUNDED", "PRECEDING",
    "FOLLOWING", "CURRENT", "ROW", "WINDOW", "LATERAL", "USING",
    "WITHIN", "GROUP", "FILTER", "INTERVAL", "ILIKE", "SIMILAR", "TO",
    "RECURSIVE", "MATERIALIZED", "TABLESAMPLE", "PIVOT", "UNPIVOT",
    # Functions used in queries.py
    "ROUND", "SUM", "COUNT", "AVG", "MAX", "MIN", "COALESCE", "NULLIF",
    "IFF", "IF", "DATEADD", "DATEDIFF", "DATE_TRUNC", "CURRENT_DATE",
    "CURRENT_TIMESTAMP", "CURRENT_TIME", "ROW_NUMBER", "RANK",
    "DENSE_RANK", "MEDIAN", "BOOL_OR", "BOOLOR_AGG", "TRY_TO_NUMBER",
    "COUNT_IF", "GREATEST", "LEAST", "ABS", "FLOOR", "CEIL", "CEILING",
    "TO_DATE", "TO_TIMESTAMP", "CAST", "TRY_CAST", "LOWER", "UPPER",
    "TRIM", "LENGTH", "SUBSTRING", "REPLACE", "CONCAT", "SIGN",
    "EXTRACT", "DATE_ADD", "DATE_DIFF", "NOW", "LAG", "LEAD",
    "FIRST_VALUE", "LAST_VALUE", "NTILE", "PERCENT_RANK", "CUME_DIST",
    "STDDEV", "VARIANCE", "PERCENTILE_CONT", "PERCENTILE_DISC",
    # Data types (in CAST expressions)
    "INT", "INTEGER", "BIGINT", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC",
    "VARCHAR", "CHAR", "TEXT", "BOOLEAN", "BOOL",
    "DATE", "TIME", "DATETIME", "TIMESTAMP",
})

_RENAMES = {"MAX_BY": "ARG_MAX", "MIN_BY": "ARG_MIN", "DAYOFWEEKISO": "TO_DAY_OF_WEEK", "HOUR": "TO_HOUR"}

_IDENT_RE = re.compile(r"'[^']*'|`[^`]*`|[a-zA-Z_][a-zA-Z0-9_]*")


def _normalise(sql: str) -> str:
    """Backtick-quote non-keyword identifiers so Databend resolves them case-sensitively.
    Functions are detected by a trailing '(' and left unquoted automatically.
    """
    def _fix(m: re.Match) -> str:
        s = m.group(0)
        if s[0] in ("'", "`"):
            return s  # string literals and already-quoted names stay as-is
        upper = s.upper()
        if upper in _RENAMES:
            return _RENAMES[upper]  # Snowflake → Databend function renames
        if upper in _KEYWORDS:
            return upper  # structural keywords stay unquoted
        # Identifier followed by '(' is a function call — never quote function names
        if m.end() < len(sql) and sql[m.end()] == "(":
            return upper
        return f"`{upper}`"  # column names, aliases, CTEs — quote and uppercase
    return _IDENT_RE.sub(_fix, sql)


def _connect() -> pymysql.Connection:
    host, port = _address()
    return pymysql.connect(
        host=host,
        port=port,
        user=os.environ["DATABEND_USER"],
        password=os.environ["DATABEND_PASSWORD"],
        database="REPORTING",
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def run_query(sql: str) -> pd.DataFrame:
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(_normalise(sql))
            rows = cur.fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df.columns = [c.upper() for c in df.columns]
    return df
