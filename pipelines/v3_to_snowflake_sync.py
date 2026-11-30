#!/usr/bin/env python3
"""
v3_to_snowflake_sync.py — keep the warehouse up to date with V3, one gateway model at a time.

    V3 gateway (rows updated since the watermark)  →  MERGE in batches  →  the warehouse

WHICH WAREHOUSE
  The platform's (afya_backends.toggles: System Settings → Data warehouse, a DAG run's warehouse_backend, or
  AFYA_WAREHOUSE_BACKEND). The SQL below is Snowflake's; on Databend it runs through the translating driver
  (afya_backends.warehouse.dbapi) and needs no Snowflake credentials. "Snowflake" below means either.

WHAT LANDS IN SNOWFLAKE  ({database}.{schema}, default HOSPITALS.V3_SYNC)
  One table per model, named <SERVICE>__<ALIAS> (reception:patient → RECEPTION__PATIENT), shaped like the
  V3 table: every V3 column under its own name (first_name → FIRST_NAME), in V3's order, typed — then the
  pipeline's own columns, all starting with "_":
    _TENANT_ID, _KEY             the row's identity (V3 organisation + id; uuid / content hash when there's no id)
    _ROW_HASH                    hash of the row; an unchanged row is never rewritten
    _IS_DELETED, _DELETED_AT     the row stopped coming back from V3 (deleted there); never physically removed
    _SOURCE, _FIRST_LOADED_AT, _LAST_LOADED_AT
    _RAW                         the V3 row exactly as received (VARIANT)
  plus _SYNC_STATE: one row per (tenant, model) — its watermark and the last run's counts / status / error.

  Column types: the gateway doesn't expose V3's MySQL types, so a new column's type is inferred from the
  values in the batch that first carries it (column_types): integers → NUMBER(38,0), decimals ("1500.00")
  → NUMBER(38,6), other numbers → FLOAT, true/false → BOOLEAN, ISO timestamps → TIMESTAMP_NTZ (UTC),
  dates → DATE, objects / arrays → VARIANT, anything else or mixed → STRING. Digit strings such as phone
  numbers stay STRING (leading zeros). A column only ever seen as null starts as TIMESTAMP_NTZ if named
  *_at, else STRING — and is retyped when real values arrive while it's still empty in Snowflake. Otherwise
  a type is fixed once created; a later value that doesn't fit lands as NULL in its column and is still in
  _RAW. A column V3 adds later is added to the table (ALTER TABLE ADD COLUMN) the first time a row carries it.

HOW "INCREMENTAL" WORKS
  read_mode=auto (default): the gateway is asked for the rows updated since watermark − lookback
  (updated_since, paged by id with after_id — read_window), so a run reads only what changed. A full read
  (every page) still happens: on a model's first sync, on full_refresh / a canary limit, once a model's last
  full read is full_read_hours (24) old — the only time deletes can be noticed — for models whose last full read
  found rows without updated_at (a window can't see those), and whenever the gateway can't filter (it ignored
  updated_since until 2026-11; FilterUnsupported). _SYNC_STATE keeps LAST_FULL_READ / READ_MODE / NO_UPDATED_AT.
  read_mode=full reads every page every run. Either way the watermark decides what gets WRITTEN:
    * since     = watermark − lookback   (the overlap absorbs clock skew between V3 and us, and rows whose
                  transaction committed after our previous read) — but only as far back as that previous read
                  needs: since = max(watermark − lookback, min(watermark, previous read start − lookback)).
                  A row older than the watermark that we haven't seen would need a transaction open longer than
                  the lookback, so once the previous read started more than a lookback after the watermark the
                  overlap is dropped. (Without this, a watermark stuck on a bulk-import hour re-read and re-sent
                  every row of that hour every run: 139k / 249k rows an hour, 2026-11-25.)
    * a row is sent to Snowflake when updated_at >= since, or when it has no updated_at at all
    * MERGE inserts new keys and updates a matched row only if its hash changed, so the overlap is free
    * the new watermark = min(newest updated_at seen, time the read started) — a row edited while the
      read was running is picked up next run instead of being skipped
    * the watermark is saved only after every batch of the model is in; a failed run leaves it where it
      was, so the next run re-sends the same window (MERGE makes that harmless)
  full_refresh ignores the watermark and sends every row (still hash-guarded); use it after edits made
  straight in the V3 database, which don't move updated_at.
  A window read that changed nothing (no insert / update, same watermark, last status ok) doesn't rewrite its
  _SYNC_STATE row: on Databend every MERGE into that table takes a table lock, and ~2,300 no-op writes an hour
  from parallel tasks queued behind each other ("Table is locked"). So LAST_RUN_* / ROWS_* there describe the
  last run that changed something (or failed, or read in full).

DELETES
  Soft-deleted V3 rows stop coming back from the gateway. On a full read (the whole model), keys that are in
  Snowflake but weren't read are flagged _IS_DELETED (and un-flagged if they come back); window reads don't
  check deletes, so a delete shows within full_read_hours.
  Guard: if more than max_delete_fraction of a tenant's live rows would be flagged at once, nothing is
  flagged and the result says why — a half-empty read must not look like a mass delete.

USAGE
  python v3_to_snowflake_sync.py --source gyno                              # every readable model
  python v3_to_snowflake_sync.py --source gyno --models reception:patient,finance:invoice
  python v3_to_snowflake_sync.py --source gyno --services reception --dry-run
  python v3_to_snowflake_sync.py --source gyno --models reception:patient --full-refresh
  python v3_to_snowflake_sync.py --source gyno --models reception:patient --limit 3   # canary

  --source is a V3Client key: AFYA_<KEY>_USERNAME / _PASSWORD / _URL_TEMPLATE … in .env (v3_to_v3_client.py).
  Snowflake: SNOWFLAKE_USER / ACCOUNT / WAREHOUSE / ROLE + SNOWFLAKE_PRIVATE_KEY_PATH (or SNOWFLAKE_PASSWORD).
  Airflow: dags/v3_to_warehouse_sync_dag.py (DAG v3_to_warehouse_sync).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable

log = logging.getLogger("v3_to_snowflake_sync")

DEFAULT_DATABASE = os.getenv("V3_SYNC_DATABASE", "HOSPITALS")
DEFAULT_SCHEMA = os.getenv("V3_SYNC_SCHEMA", "V3_SYNC")
STATE_TABLE = "_SYNC_STATE"
DEFAULT_BATCH_SIZE = 5_000
DEFAULT_LOOKBACK = timedelta(minutes=60)
DEFAULT_MAX_DELETE_FRACTION = 0.2
TS_FORMAT = "%Y-%m-%d %H:%M:%S.%f"            # how timestamps travel to the staging table (naive UTC)


# ── models and tables ─────────────────────────────────────────────────────

@dataclass(frozen=True, order=True)
class Model:
    service: str
    alias: str

    @property
    def name(self) -> str:
        return f"{self.service}:{self.alias}"

    @property
    def table(self) -> str:
        return table_name(self.service, self.alias)


def _ident(part: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", part).strip("_").upper()


def table_name(service: str, alias: str) -> str:
    """reception:patient → RECEPTION__PATIENT (service first: core and dialysis both have `users`)."""
    return f"{_ident(service)}__{_ident(alias)}"


def parse_model(text: str) -> Model:
    service, sep, alias = text.strip().partition(":")
    if not sep or not service or not alias:
        raise ValueError(f"model {text!r} must look like service:alias, e.g. reception:patient")
    return Model(service.strip().lower(), alias.strip())


def parse_models(values: Iterable[str] | str | None) -> list[Model]:
    """Accepts a list, or one string of comma / whitespace separated service:alias pairs."""
    if not values:
        return []
    items = [values] if isinstance(values, str) else list(values)
    names = [s for item in items for s in re.split(r"[\s,\[\]\"']+", str(item)) if s]
    return sorted({parse_model(n) for n in names})


# ── rows ──────────────────────────────────────────────────────────────────

def parse_ts(value) -> datetime | None:
    """A V3 timestamp as naive UTC. V3 sends '2026-07-20T21:00:00.000000Z'; older rows may be
    '2026-07-20 21:00:00' (taken as UTC). Blank, zero and unparseable dates → None."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text or text.startswith("0000-00-00"):
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def row_hash(row: dict) -> str:
    """Content fingerprint, independent of key order."""
    canonical = json.dumps(row, sort_keys=True, default=str, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def row_key(row: dict, digest: str | None = None) -> str:
    """The row's identity within its tenant: id, else uuid, else its content hash."""
    if row.get("id") not in (None, ""):
        return str(row["id"])
    if row.get("uuid"):
        return f"uuid:{row['uuid']}"
    return f"hash:{digest or row_hash(row)}"


def is_changed(updated_at: datetime | None, since: datetime | None) -> bool:
    """Should this row be written? Everything on a first / full run; a row without updated_at always
    (we can't tell — the MERGE's hash check decides); otherwise only if edited since `since`."""
    return since is None or updated_at is None or updated_at >= since


def window_start(watermark: datetime | None, lookback: timedelta,
                 previous_read: datetime | None) -> datetime | None:
    """`since` for a run: the watermark minus the lookback, but no further back than the previous read of
    this model needs. Never later than the watermark (a failed run leaves the watermark, so everything after
    it is read again)."""
    if watermark is None:
        return None
    since = watermark - lookback
    if previous_read is not None:
        since = max(since, min(watermark, previous_read - lookback))
    return since


def next_watermark(previous: datetime | None, newest_seen: datetime | None,
                   read_started: datetime) -> datetime | None:
    """Never past the moment the read started (a row edited mid-read gets its turn next run) and never
    backwards."""
    if newest_seen is None:
        return previous
    candidate = min(newest_seen, read_started)
    return max(previous, candidate) if previous else candidate


def _fmt(ts: datetime | None) -> str | None:
    return ts.strftime(TS_FORMAT) if ts else None


@dataclass
class StagedRow:
    row: dict                      # the V3 row (its columns shape the table)
    key: str
    updated_at: str | None
    row_hash: str
    data: str                      # the row as JSON — what travels to Snowflake

    @classmethod
    def from_row(cls, row: dict, updated_at: datetime | None = None) -> "StagedRow":
        digest = row_hash(row)
        return cls(row=row, key=row_key(row, digest),
                   updated_at=_fmt(updated_at if updated_at is not None else parse_ts(row.get("updated_at"))),
                   row_hash=digest,
                   data=json.dumps(row, default=str, ensure_ascii=False))

    def as_tuple(self) -> tuple:
        return self.key, self.updated_at, self.row_hash, self.data


# staging names start with "_" so they can't meet a V3 column (column_name strips leading underscores)
STAGE_COLUMNS = ("_SKEY", "_SUPDATED", "_SHASH", "_SDATA")
STAGE_CHUNK_ROWS = 200_000             # rows per write_pandas call when staging (bounds memory on full reads)


# ── V3 columns → Snowflake columns ────────────────────────────────────────

INT, DECIMAL, FLOAT = "NUMBER(38,0)", "NUMBER(38,6)", "FLOAT"
BOOLEAN, TIMESTAMP, DATE = "BOOLEAN", "TIMESTAMP_NTZ", "DATE"
VARIANT, STRING = "VARIANT", "STRING"

_DECIMAL_RE = re.compile(r"^-?\d+\.\d+$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$")


def value_type(value) -> str | None:
    """The Snowflake type one V3 value suggests (None for null)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return BOOLEAN
    if isinstance(value, int):
        return INT
    if isinstance(value, float):
        return FLOAT
    if isinstance(value, (dict, list)):
        return VARIANT
    text = str(value)
    if _TS_RE.match(text) and parse_ts(text):
        return TIMESTAMP
    if _DATE_RE.match(text) and parse_ts(text):
        return DATE
    if _DECIMAL_RE.match(text):
        return DECIMAL
    return STRING


def _widen(types: set[str]) -> str:
    if not types:
        return STRING
    if len(types) == 1:
        return next(iter(types))
    if types <= {INT, DECIMAL, FLOAT}:
        return FLOAT if FLOAT in types else DECIMAL
    if types <= {DATE, TIMESTAMP}:
        return TIMESTAMP
    if VARIANT in types:
        return VARIANT
    return STRING


def column_types(rows: Iterable[dict]) -> dict[str, str]:
    """{V3 column: Snowflake type} for these rows, columns in the order V3 sends them. A column that is
    null in every row is a timestamp if it's named like one (Laravel's *_at), else STRING for now."""
    seen: dict[str, set[str]] = {}
    for row in rows:
        for name, value in row.items():
            t = value_type(value)
            seen.setdefault(name, set())
            if t:
                seen[name].add(t)
    return {name: _widen(types) if types else (TIMESTAMP if name.endswith("_at") else STRING)
            for name, types in seen.items()}


def column_name(v3_name: str) -> str:
    """V3 first_name → FIRST_NAME (quoted when used, so V3 names like `order` or `group` are fine)."""
    return _ident(v3_name) or "COL"


def _cast(v3_name: str, sf_type: str) -> str:
    """SQL that turns the staged JSON row's field into its column's type; NULL when it doesn't fit.
    (_J is the parsed row; % is doubled because the statement also carries %(name)s parameters.)"""
    field = "_J['" + v3_name.replace("'", "''").replace("%", "%%") + "']"
    text = f"TO_VARCHAR({field})"
    if sf_type == VARIANT:
        return f"STRIP_NULL_VALUE({field})"           # JSON null → SQL NULL, so IS NULL works
    if sf_type == BOOLEAN:
        return f"TRY_TO_BOOLEAN({text})"
    if sf_type.startswith("NUMBER"):
        precision, scale = re.findall(r"\d+", sf_type) or ("38", "0")
        return f"TRY_TO_NUMBER({text}, {precision}, {scale})"
    if sf_type == FLOAT:
        return f"TRY_TO_DOUBLE({text})"
    if sf_type == TIMESTAMP:
        return f"CONVERT_TIMEZONE('UTC', TRY_TO_TIMESTAMP_TZ({text}))::TIMESTAMP_NTZ"
    if sf_type == DATE:
        return f"TRY_TO_DATE({text})"
    return text


STATE_EXTRA_COLUMNS = {                # _SYNC_STATE columns added after its first version (window reads)
    "LAST_FULL_READ": "TIMESTAMP_NTZ",  # when the model was last read in full (deletes are checked then)
    "READ_MODE": "STRING",              # how the last run read it: full | window
    "NO_UPDATED_AT": "NUMBER",          # rows without updated_at in the last full read (> 0: always read in full)
}

META_COLUMNS = {                       # the pipeline's own columns, after V3's
    "_TENANT_ID": "NUMBER NOT NULL",
    "_KEY": "STRING NOT NULL",
    "_ROW_HASH": "STRING",
    "_IS_DELETED": "BOOLEAN DEFAULT FALSE",
    "_DELETED_AT": "TIMESTAMP_NTZ",
    "_SOURCE": "STRING",
    "_FIRST_LOADED_AT": "TIMESTAMP_NTZ",
    "_LAST_LOADED_AT": "TIMESTAMP_NTZ",
    "_RAW": "VARIANT",
}


# ── Snowflake ─────────────────────────────────────────────────────────────

def snowflake_connect(database: str = DEFAULT_DATABASE, schema: str = DEFAULT_SCHEMA):
    """A session on the active warehouse (afya_backends.toggles: System Settings, the run's warehouse_backend
    param, or AFYA_WAREHOUSE_BACKEND). On Databend the same Snowflake SQL runs through the translating driver
    (afya_backends.warehouse.dbapi), and no Snowflake credentials are needed."""
    from afya_backends import warehouse as afya_warehouse
    if afya_warehouse.is_databend():
        return afya_warehouse.connect(database=database, schema=schema, backend=afya_warehouse.DATABEND,
                                      session_parameters={"TIMEZONE": "UTC", "QUERY_TAG": "v3_to_snowflake_sync"})
    kwargs = dict(user=os.getenv("SNOWFLAKE_USER", "").strip(),
                  account=os.getenv("SNOWFLAKE_ACCOUNT", "").strip(),
                  warehouse=os.getenv("SNOWFLAKE_WAREHOUSE", "").strip(),
                  role=os.getenv("SNOWFLAKE_ROLE", "").strip() or None,
                  database=database,
                  # a big model is read from V3 for hours between two writes (eagle evaluation:activity_log,
                  # 4.3M rows): without the heartbeat the session's token expires (390114) before the merge
                  client_session_keep_alive=True,
                  session_parameters={"TIMEZONE": "UTC", "QUERY_TAG": "v3_to_snowflake_sync"})
    key_path = (os.getenv("SNOWFLAKE_PRIVATE_KEY_PATH") or "").strip()
    password = (os.getenv("SNOWFLAKE_PASSWORD") or "").strip()
    if key_path:
        kwargs["private_key_file"] = key_path
    elif password:
        kwargs["password"] = password
    else:
        raise RuntimeError("set SNOWFLAKE_PRIVATE_KEY_PATH or SNOWFLAKE_PASSWORD")
    return afya_warehouse.connect(**kwargs)


class SnowflakeSink:
    """Everything this pipeline does to Snowflake. Tables live in {database}.{schema}; staging tables are
    session TEMPORARY tables, so nothing is left behind."""

    def __init__(self, conn, database: str = DEFAULT_DATABASE, schema: str = DEFAULT_SCHEMA,
                 reconnect: Callable[[], object] | None = None):
        self.conn = conn
        self.reconnect = reconnect                     # opens a fresh session when this one's token expired
        self.database = _ident(database)
        self.schema = _ident(schema)
        self.fq = f"{self.database}.{self.schema}"
        self._columns: dict[str, dict[str, str]] = {}
        self._filled: dict[str, set[str]] = {}         # STRING columns known to hold data (never retyped)

    def _exec(self, sql: str, params=None) -> list[tuple]:
        try:
            return self._exec_once(sql, params)
        except Exception as e:
            if not (self.reconnect and session_expired(e)):
                raise
            log.warning("Snowflake session expired (%s) — reconnecting", str(e)[:120])
            try:
                self.conn.close()
            except Exception:  # noqa: BLE001
                pass
            self.conn = self.reconnect()               # session TEMPORARY staging tables are re-created on use
            return self._exec_once(sql, params)

    def _exec_once(self, sql: str, params=None) -> list[tuple]:
        cur = self.conn.cursor()
        try:
            cur.execute(sql, params)
            try:
                return cur.fetchall()
            except Exception:              # DDL / DML without a result set
                return []
        finally:
            cur.close()

    # set-up ----------------------------------------------------------------
    def ensure_schema(self) -> None:
        self._exec(f"CREATE SCHEMA IF NOT EXISTS {self.fq}")
        self._exec(f"""
            CREATE TABLE IF NOT EXISTS {self.fq}.{STATE_TABLE} (
                TENANT_ID          NUMBER        NOT NULL,
                MODEL              STRING        NOT NULL,
                TARGET_TABLE       STRING,
                SOURCE             STRING,
                WATERMARK          TIMESTAMP_NTZ,
                LAST_STATUS        STRING,
                LAST_ERROR         STRING,
                LAST_RUN_STARTED   TIMESTAMP_NTZ,
                LAST_RUN_FINISHED  TIMESTAMP_NTZ,
                ROWS_READ          NUMBER,
                ROWS_SENT          NUMBER,
                ROWS_INSERTED      NUMBER,
                ROWS_UPDATED       NUMBER,
                ROWS_DELETED       NUMBER,
                LAST_FULL_READ     TIMESTAMP_NTZ,
                READ_MODE          STRING,
                NO_UPDATED_AT      NUMBER,
                PRIMARY KEY (TENANT_ID, MODEL))""")
        # columns added after the table's first version (window reads): add them where they're missing
        have = self.table_columns(STATE_TABLE)
        missing = {c: t for c, t in STATE_EXTRA_COLUMNS.items() if c not in have}
        for c, t in missing.items():
            self._exec(f"ALTER TABLE {self.fq}.{STATE_TABLE} ADD COLUMN IF NOT EXISTS {c} {t}")
        if missing:
            self._columns.pop(STATE_TABLE, None)
            if self.is_databend:
                self._rewrite_blocks(STATE_TABLE)

    def table_columns(self, table: str) -> dict[str, str]:
        """{column: type} of an existing table, in table order ({} when it doesn't exist yet)."""
        if table not in self._columns:
            rows = self._exec(f"""
                SELECT COLUMN_NAME, DATA_TYPE, NUMERIC_PRECISION, NUMERIC_SCALE
                FROM {self.database}.INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = %(s)s AND TABLE_NAME = %(t)s ORDER BY ORDINAL_POSITION""",
                              {"s": self.schema, "t": table})
            self._columns[table] = {
                name: (f"NUMBER({p},{s})" if dtype == "NUMBER" else STRING if dtype == "TEXT" else dtype)
                for name, dtype, p, s in rows}
        return self._columns[table]

    def ensure_table(self, table: str, v3_columns: dict[str, str]) -> dict[str, str]:
        """Create the table shaped like the V3 one (its columns, then the pipeline's _ columns), or add the
        V3 columns it doesn't have yet. Returns the table's {column: type}."""
        known = self.table_columns(table)
        wanted: dict[str, str] = {}
        for v3_name, sf_type in v3_columns.items():
            wanted.setdefault(column_name(v3_name), sf_type)
        if not known:
            cols = [f'"{c}" {t}' for c, t in wanted.items()] + [f"{c} {t}" for c, t in META_COLUMNS.items()]
            self._exec(f"CREATE TABLE IF NOT EXISTS {self.fq}.{table} ({', '.join(cols)}, "
                       f"PRIMARY KEY (_TENANT_ID, _KEY))")
            self._columns.pop(table)
            return self.table_columns(table)
        # a column made STRING only because it was empty gets its real type once values show up — as long
        # as it is still empty in Snowflake (drop + add loses nothing; the column moves to the end)
        filled = self._filled.setdefault(table, set())
        changed = False
        for c, t in wanted.items():
            if known.get(c) == STRING and t != STRING and c not in filled:
                (non_null,), = self._exec(f'SELECT COUNT("{c}") FROM {self.fq}.{table}')
                if non_null:
                    filled.add(c)
                    continue
                self._exec(f'ALTER TABLE {self.fq}.{table} DROP COLUMN "{c}"')
                self._exec(f'ALTER TABLE {self.fq}.{table} ADD COLUMN "{c}" {t}')
                known.pop(c)
                known[c] = t
                changed = True
                log.info("%s: empty column %s retyped STRING → %s", table, c, t)
        added = {c: t for c, t in wanted.items() if c not in known}
        for c, t in added.items():
            self._exec(f'ALTER TABLE {self.fq}.{table} ADD COLUMN IF NOT EXISTS "{c}" {t}')
        if added:
            log.info("%s: new V3 column(s) added: %s", table, ", ".join(f"{c} {t}" for c, t in added.items()))
            known.update(added)
        if (added or changed) and self.is_databend:
            self._rewrite_blocks(table)
        return known

    @property
    def is_databend(self) -> bool:
        return getattr(self.conn, "backend", None) == "databend"

    def _rewrite_blocks(self, table: str) -> None:
        """Databend 1.2.881: blocks written before a column was added carry no statistics for it, and once a
        compaction merges them with newer blocks COUNT(column) comes back wrong (it wrapped to 2^64-2 in tests)
        - the values themselves stay right. Rewriting every block once gives each one real statistics for the
        new column, after which COUNT stays right through later compactions. Atomic; runs only when a column was
        added or retyped, which V3 rarely does."""
        self._exec(f"INSERT OVERWRITE INTO {self.fq}.{table} SELECT * FROM {self.fq}.{table}")
        log.info("%s: blocks rewritten after the column change (Databend column statistics)", table)

    # watermark / state ---------------------------------------------------------
    def get_state(self, tenant_id: int, model: str) -> dict:
        """{watermark, last_full_read, no_updated_at} of (tenant, model); all None when it was never synced."""
        none = {"watermark": None, "last_full_read": None, "no_updated_at": None, "last_run_started": None,
                "last_status": None}
        try:
            rows = self._exec(f"SELECT WATERMARK, LAST_FULL_READ, NO_UPDATED_AT, LAST_RUN_STARTED, LAST_STATUS "
                              f"FROM {self.fq}.{STATE_TABLE} "
                              f"WHERE TENANT_ID = %(t)s AND MODEL = %(m)s", {"t": tenant_id, "m": model})
        except Exception as e:                 # no state table yet (e.g. a dry run before the first real one)
            if "does not exist" in str(e) or "Unknown" in str(e):
                return none
            raise
        if not rows:
            return none
        wm, full, no_upd, last_started, last_status = rows[0]
        return {"watermark": wm, "last_full_read": full, "no_updated_at": None if no_upd is None else int(no_upd),
                "last_run_started": last_started, "last_status": last_status}

    def get_watermark(self, tenant_id: int, model: str) -> datetime | None:
        return self.get_state(tenant_id, model)["watermark"]

    def save_state(self, tenant_id: int, model: Model, source: str, *, watermark: datetime | None,
                   status: str, error: str | None, started: datetime, counts: dict,
                   last_full_read: datetime | None = None, read_mode: str | None = None,
                   no_updated_at: int | None = None) -> None:
        self._exec(f"""
            MERGE INTO {self.fq}.{STATE_TABLE} t
            USING (SELECT %(t)s TENANT_ID, %(m)s MODEL) s
               ON t.TENANT_ID = s.TENANT_ID AND t.MODEL = s.MODEL
            WHEN MATCHED THEN UPDATE SET
                TARGET_TABLE = %(tbl)s, SOURCE = %(src)s, WATERMARK = %(wm)s::TIMESTAMP_NTZ,
                LAST_STATUS = %(st)s, LAST_ERROR = %(err)s,
                LAST_RUN_STARTED = %(started)s::TIMESTAMP_NTZ, LAST_RUN_FINISHED = SYSDATE(),
                ROWS_READ = %(read)s, ROWS_SENT = %(sent)s, ROWS_INSERTED = %(ins)s,
                ROWS_UPDATED = %(upd)s, ROWS_DELETED = %(dele)s,
                LAST_FULL_READ = %(full)s::TIMESTAMP_NTZ, READ_MODE = %(mode)s, NO_UPDATED_AT = %(noupd)s
            WHEN NOT MATCHED THEN INSERT (TENANT_ID, MODEL, TARGET_TABLE, SOURCE, WATERMARK, LAST_STATUS, LAST_ERROR,
                LAST_RUN_STARTED, LAST_RUN_FINISHED, ROWS_READ, ROWS_SENT, ROWS_INSERTED, ROWS_UPDATED, ROWS_DELETED,
                LAST_FULL_READ, READ_MODE, NO_UPDATED_AT)
            VALUES (%(t)s, %(m)s, %(tbl)s, %(src)s, %(wm)s::TIMESTAMP_NTZ, %(st)s, %(err)s,
                %(started)s::TIMESTAMP_NTZ, SYSDATE(), %(read)s, %(sent)s, %(ins)s, %(upd)s, %(dele)s,
                %(full)s::TIMESTAMP_NTZ, %(mode)s, %(noupd)s)""",
                   {"t": tenant_id, "m": model.name, "tbl": model.table, "src": source, "wm": _fmt(watermark),
                    "st": status, "err": (error or None) and error[:4000], "started": _fmt(started),
                    "read": counts.get("read", 0), "sent": counts.get("sent", 0),
                    "ins": counts.get("inserted", 0), "upd": counts.get("updated", 0),
                    "dele": counts.get("deleted", 0), "full": _fmt(last_full_read), "mode": read_mode,
                    "noupd": no_updated_at})

    # loading -------------------------------------------------------------------
    def _stage(self, name: str, columns: tuple[str, ...], rows: Iterable[tuple],
               chunk_rows: int = STAGE_CHUNK_ROWS) -> str:
        """(Re)fill a session temp table with rows; returns its name. Rows are written chunk_rows at a time,
        so staging a full read's keys (eagle evaluation:activity_log: 4.3M) never builds them all into one
        DataFrame - memory stays at one chunk on top of the caller's list."""
        from afya_backends.warehouse import write_pandas
        import pandas as pd
        stage = f"{self.fq}._STG_{name}"
        cols = ", ".join(f"{c} STRING" for c in columns)
        self._exec(f"CREATE TEMPORARY TABLE IF NOT EXISTS {stage} ({cols})")
        self._exec(f"TRUNCATE TABLE {stage}")
        it = iter(rows)
        while part := list(itertools.islice(it, max(1, chunk_rows))):
            ok, _, n, _ = write_pandas(self.conn, pd.DataFrame(part, columns=list(columns)), f"_STG_{name}",
                                       database=self.database, schema=self.schema, quote_identifiers=False)
            if not ok or n != len(part):
                raise RuntimeError(f"staging {name}: wrote {n} of {len(part)} rows")
        return stage

    def merge(self, table: str, tenant_id: int, source: str, rows: list[StagedRow]) -> tuple[int, int]:
        """Upsert one batch. Returns (inserted, updated); an unchanged row counts as neither."""
        if not rows:
            return 0, 0
        columns = self.ensure_table(table, column_types(r.row for r in rows))
        v3_names = {}
        for r in rows:
            for name in r.row:
                v3_names.setdefault(column_name(name), name)
        v3_cols = [(c, t) for c, t in columns.items() if c not in META_COLUMNS]
        typed = "".join(f',\n                       {_cast(v3_names.get(c, c.lower()), t)} AS "{c}"'
                        for c, t in v3_cols)
        set_v3 = "".join(f'"{c}" = s."{c}", ' for c, _ in v3_cols)
        ins_cols = "".join(f'"{c}", ' for c, _ in v3_cols)
        ins_vals = "".join(f's."{c}", ' for c, _ in v3_cols)
        stage = self._stage(table, STAGE_COLUMNS, [r.as_tuple() for r in rows])
        result = self._exec(f"""
            MERGE INTO {self.fq}.{table} t
            USING (
                SELECT _SKEY, _SHASH, _J{typed}
                FROM (SELECT _SKEY, _SHASH, PARSE_JSON(_SDATA) _J FROM {stage}
                      QUALIFY ROW_NUMBER() OVER (PARTITION BY _SKEY ORDER BY _SUPDATED DESC NULLS LAST) = 1)
            ) s
               ON t._TENANT_ID = %(t)s AND t._KEY = s._SKEY
            WHEN MATCHED AND (t._ROW_HASH IS DISTINCT FROM s._SHASH OR t._IS_DELETED) THEN UPDATE SET
                {set_v3}_RAW = s._J, _ROW_HASH = s._SHASH, _IS_DELETED = FALSE, _DELETED_AT = NULL,
                _SOURCE = %(src)s, _LAST_LOADED_AT = SYSDATE()
            WHEN NOT MATCHED THEN INSERT ({ins_cols}_TENANT_ID, _KEY, _RAW, _ROW_HASH, _IS_DELETED, _SOURCE,
                _FIRST_LOADED_AT, _LAST_LOADED_AT)
            VALUES ({ins_vals}%(t)s, s._SKEY, s._J, s._SHASH, FALSE, %(src)s, SYSDATE(), SYSDATE())""",
                            {"t": tenant_id, "src": source})
        inserted, updated = (result[0][0], result[0][1]) if result else (0, 0)
        return int(inserted), int(updated)

    def flag_deleted(self, table: str, tenant_id: int, seen_keys: list[str],
                     max_fraction: float) -> tuple[int, int, str | None]:
        """Flag this tenant's rows whose key wasn't read as deleted, and un-flag ones that came back.
        Returns (flagged, restored, reason-if-skipped)."""
        stage = self._stage(f"{table}_SEEN", ("_SKEY",), ((k,) for k in seen_keys))
        missing = f"""
            FROM {self.fq}.{table} t
            WHERE t._TENANT_ID = %(t)s AND NOT t._IS_DELETED
              AND NOT EXISTS (SELECT 1 FROM {stage} s WHERE s._SKEY = t._KEY)"""
        (live, gone), = self._exec(f"""
            SELECT (SELECT COUNT(*) FROM {self.fq}.{table} WHERE _TENANT_ID = %(t)s AND NOT _IS_DELETED),
                   (SELECT COUNT(*) {missing})""", {"t": tenant_id})
        skipped = None
        flagged = 0
        if gone and live and gone / live > max_fraction:
            skipped = (f"{gone} of {live} live rows were not read back — over the {max_fraction:.0%} guard, "
                       f"so none were flagged deleted (check V3; rerun with a higher max_delete_fraction if real)")
        elif gone:
            self._exec(f"""
                UPDATE {self.fq}.{table} t SET _IS_DELETED = TRUE, _DELETED_AT = SYSDATE(), _LAST_LOADED_AT = SYSDATE()
                WHERE t._TENANT_ID = %(t)s AND NOT t._IS_DELETED
                  AND NOT EXISTS (SELECT 1 FROM {stage} s WHERE s._SKEY = t._KEY)""", {"t": tenant_id})
            flagged = int(gone)
        restored = self._exec(f"""
            UPDATE {self.fq}.{table} t SET _IS_DELETED = FALSE, _DELETED_AT = NULL, _LAST_LOADED_AT = SYSDATE()
            WHERE t._TENANT_ID = %(t)s AND t._IS_DELETED
              AND EXISTS (SELECT 1 FROM {stage} s WHERE s._SKEY = t._KEY)""", {"t": tenant_id})
        return flagged, int(restored[0][0]) if restored else 0, skipped


    # storage -------------------------------------------------------------------
    def compact(self, tables: Iterable[str]) -> dict[str, str]:
        """Databend only: keep each table at its live data. Every MERGE / UPDATE writes new blocks and a new
        snapshot, and open-source Databend keeps the old ones on disk until they are purged (V3_SYNC had grown
        to ~20x its live size). COMPACT merges the many small blocks a run's batches leave; PURGE with zero
        retention then drops every snapshot but the current one. Returns {table: "ok" | "failed: ..."}; a
        failure is reported, never raised (the data itself is already in)."""
        if not self.is_databend:
            return {}
        from afya_backends.warehouse.sql_translate import default_primary_database, map_database
        db = map_database(self.database, self.schema, default_primary_database())
        run = self.conn._t.run                       # native Databend SQL (OPTIMIZE / SETTINGS aren't Snowflake)
        out: dict[str, str] = {}
        for table in dict.fromkeys(tables):
            fq = f'"{db}"."{table}"'
            try:
                run(f"OPTIMIZE TABLE {fq} COMPACT")
                run(f"SETTINGS (data_retention_time_in_days = 0) OPTIMIZE TABLE {fq} PURGE")
                out[table] = "ok"
            except Exception as e:  # noqa: BLE001 - one table must not stop the rest
                out[table] = f"failed: {str(e)[:200]}"
                log.warning("compact %s failed: %s", fq, str(e)[:300])
        return out

    # duplicates ---------------------------------------------------------------
    def sync_tables(self) -> list[str]:
        """Every model table in the schema (not the state table, not staging)."""
        rows = self._exec(f"""
            SELECT TABLE_NAME FROM {self.database}.INFORMATION_SCHEMA.TABLES
            WHERE TABLE_SCHEMA = %(s)s AND TABLE_TYPE = 'BASE TABLE' AND LEFT(TABLE_NAME, 1) <> '_'
            ORDER BY 1""", {"s": self.schema})
        return [r[0] for r in rows]

    def duplicate_keys(self, table: str) -> int:
        """Rows beyond the first per (_TENANT_ID, _KEY). Snowflake doesn't enforce PRIMARY KEY, so this is
        the check that the MERGE contract held."""
        (extra,), = self._exec(f"SELECT COUNT(*) - COUNT(DISTINCT _TENANT_ID, _KEY) FROM {self.fq}.{table}")
        return int(extra or 0)

    def remove_duplicates(self, table: str) -> int:
        """Keep the most recently loaded row per key (a live one over a deleted one on ties). INSERT OVERWRITE
        rewrites the rows atomically and keeps the table's definition. Returns the rows removed."""
        before = self.duplicate_keys(table)
        if before:
            self._exec(f"""
                INSERT OVERWRITE INTO {self.fq}.{table}
                SELECT * FROM {self.fq}.{table}
                QUALIFY ROW_NUMBER() OVER (PARTITION BY _TENANT_ID, _KEY
                                           ORDER BY _LAST_LOADED_AT DESC NULLS LAST, _IS_DELETED, _ROW_HASH) = 1""")
        return before


def tables_to_compact(results: Iterable[dict], repaired: Iterable[str] = ()) -> list[str]:
    """Tables a run wrote to - rows inserted, updated, flagged or restored, or a duplicate repair - plus the
    state table, which every run updates. Untouched tables have no new snapshots to purge."""
    changed = {r["table"] for r in results
               if r.get("table") and any(r.get(k) for k in ("inserted", "updated", "deleted", "restored"))}
    return sorted(changed | set(repaired)) + [STATE_TABLE]


def check_duplicates(sink, tables: Iterable[str] | None = None, *, repair: bool = True) -> dict[str, int]:
    """{table: duplicate rows found} for every table that had any (repaired unless repair=False)."""
    found = {}
    for table in (list(tables) if tables is not None else sink.sync_tables()):
        n = sink.remove_duplicates(table) if repair else sink.duplicate_keys(table)
        if n:
            found[table] = n
            log.warning("%s: %d duplicate row(s) by (_TENANT_ID, _KEY)%s", table, n, " — removed" if repair else "")
    return found


# ── sources: which V3 logins to sync ──────────────────────────────────────

# the production gateways; migrate / staging logins in the same .env must never feed this warehouse
DEFAULT_SOURCE_URL_PATTERN = r"^https://\{service\}\.afyaanalytics\.ai/"


def _env_list(value) -> list[str]:
    items = value if isinstance(value, (list, tuple, set)) else re.split(r"[\s,;]+", str(value or ""))
    return [str(s).strip().lower() for s in items if str(s).strip()]


def discover_sources(env=None) -> list[str]:
    """Every AFYA_<KEY>_* login (username + password) whose URL template is a production gateway —
    so a facility added to the .env is synced without touching this DAG. V3_SYNC_EXCLUDE drops keys;
    V3_SYNC_URL_PATTERN overrides which gateways count."""
    env = os.environ if env is None else env
    pattern = re.compile(env.get("V3_SYNC_URL_PATTERN") or DEFAULT_SOURCE_URL_PATTERN)
    exclude = set(_env_list(env.get("V3_SYNC_EXCLUDE")))
    keys = sorted({m.group(1) for k in env if (m := re.match(r"^AFYA_([A-Z0-9_]+)_USERNAME$", k))})
    return [k.lower() for k in keys
            if env.get(f"AFYA_{k}_PASSWORD") and pattern.match((env.get(f"AFYA_{k}_URL_TEMPLATE") or "").strip())
            and k.lower() not in exclude]


def configured_sources(chosen=None, env=None) -> list[str]:
    """`chosen` (a param), else V3_SYNC_SOURCES; empty or "auto" (alone or in the list) means discover."""
    env = os.environ if env is None else env
    names = _env_list(chosen) or _env_list(env.get("V3_SYNC_SOURCES"))
    if not names or "auto" in names:
        names = [n for n in names if n != "auto"] + discover_sources(env)
    exclude = set(_env_list(env.get("V3_SYNC_EXCLUDE")))
    return list(dict.fromkeys(n for n in names if n not in exclude))


@dataclass
class Source:
    name: str
    tenant_id: int
    facility_id: int | None = None


_MISMATCH_RE = re.compile(r"belongs to organization (\d+), expected (\d+)")


def resolve_sources(names: Iterable[str], client_factory=None) -> tuple[list[Source], list[str], list[str]]:
    """Log every source in, alone: one bad login doesn't stop the others. Two logins that land in the same
    organisation would sync the same rows twice (and race each other's MERGEs), so the first one wins.
    Returns (sources to sync, problems — failed logins, notes — duplicates skipped)."""
    if client_factory is None:
        from v3_to_v3_client import V3Client as client_factory
    ok: list[Source] = []
    problems, notes, mismatched = [], [], []
    owner: dict[int, str] = {}
    prod = re.compile((os.getenv("V3_SYNC_URL_PATTERN") or DEFAULT_SOURCE_URL_PATTERN).replace(r"\{service\}", "core"))
    for name in names:
        try:
            client = client_factory(name)
            core = (getattr(client, "urls", None) or {}).get("core", "")
            if core and not prod.match(core):
                # a key without its own URL template falls back to the client's migrate default — this
                # warehouse is fed from production only, so refuse rather than silently mix in migrate data
                problems.append(f"{name}: not a production login ({core}) — set AFYA_{name.upper()}_URL_TEMPLATE "
                                f"to https://{{service}}.afyaanalytics.ai/api/ or drop it from the sources")
                continue
            client.token()
            tenant = int(client.organization_id)
        except Exception as e:
            m = _MISMATCH_RE.search(str(e))
            if m:                       # e.g. org250's account now lives in org 284 (facilities merged)
                mismatched.append((name, int(m.group(1)), str(e)))
            else:
                problems.append(f"{name}: {type(e).__name__}: {str(e)[:300]}")
            continue
        if tenant in owner:
            notes.append(f"{name}: organization {tenant} is already synced by {owner[tenant]} — skipped (duplicate)")
            continue
        owner[tenant] = name
        ok.append(Source(name, tenant, getattr(client, "facility_id", None)))
    for name, tenant, error in mismatched:
        if tenant in owner:
            notes.append(f"{name}: login now lands in organization {tenant}, already synced by {owner[tenant]} — "
                         f"skipped (stale AFYA_{name.upper()}_ORGANIZATION_ID; remove the key or exclude it)")
        else:
            problems.append(f"{name}: {error[:300]}")
    return ok, problems, notes


# ── one model ─────────────────────────────────────────────────────────────

_READ_STATUS_RE = re.compile(r" read p1: (\d{3}) ")
GLOBAL_TENANT = 0                  # _TENANT_ID of rows the gateway doesn't scope to an organisation


def model_scope(client, model: Model) -> str:
    """'tenant' or 'global'. Scoped models carry organization_id and the gateway's `total` (this org's rows) is
    below `table_total` (every org's). A model whose rows have no organization_id and whose total equals
    table_total is returned whole to every organisation — e.g. evaluation:investigation_result_details on prod."""
    probe = getattr(client, "read_page", None)
    if probe is None:
        return "tenant"
    try:
        rows, meta = probe(model.service, model.alias, 1, per_page=1)
    except Exception:
        return "tenant"                 # the full read reports the real error
    if not rows or "organization_id" in rows[0]:
        return "tenant"
    total, table_total = meta.get("total"), meta.get("table_total")
    return "global" if total is not None and table_total is not None and total == table_total else "tenant"


def unreadable(error: Exception | str, rows_read: int) -> bool:
    """V3 itself can't serve this model — on the very first page, a 4xx (e.g. 422 'Unknown column
    organization_id') or a 500 that is a schema error (the model's table doesn't exist in that service's
    database, SQLSTATE 42S02/42S22). A gateway / V3 deployment fault, not ours: retrying every run won't
    help, so it isn't a sync failure (it's still recorded, and picked up the day V3 is fixed)."""
    from v3_to_v3_client import schema_error
    m = _READ_STATUS_RE.search(str(error))
    if rows_read or not m:
        return False
    code = int(m.group(1))
    return (400 <= code < 500 and code not in (401, 408, 429)) or (code == 500 and schema_error(str(error)))


@dataclass
class SyncOptions:
    full_refresh: bool = False
    lookback: timedelta = DEFAULT_LOOKBACK
    batch_size: int = DEFAULT_BATCH_SIZE
    detect_deletes: bool = True
    max_delete_fraction: float = DEFAULT_MAX_DELETE_FRACTION
    page_workers: int = 4
    limit: int = 0                 # stop after N rows read (canary): no deletes, watermark not moved
    dry_run: bool = False          # read and count only; nothing written
    global_source: str | None = None   # the one source that keeps unscoped models (tenant 0); others skip them
    # auto: only rows changed since the watermark are read (gateway updated_since / after_id), with a full read
    # - and the delete check - once the model's last full read is full_read_hours old; full: always read every row
    read_mode: str = "auto"
    full_read_hours: float = 24.0


READ_MODES = ("auto", "full")


def read_plan(state: dict, opts: SyncOptions, now: datetime) -> tuple[str, str]:
    """('window' | 'full', why) for one model. A window read only sees rows whose updated_at moved, so it can
    neither notice deletes (a soft-deleted row just stops coming back) nor rows without updated_at: those need
    a full read, and the first sync, a full refresh, a canary limit and a model whose last full read found
    rows without updated_at always get one."""
    if opts.read_mode != "auto":
        return "full", "read_mode=full"
    if opts.full_refresh or opts.limit:
        return "full", "full refresh" if opts.full_refresh else "canary limit"
    if state.get("watermark") is None:
        return "full", "first sync"
    if state.get("no_updated_at"):
        return "full", f"{state['no_updated_at']} row(s) without updated_at"
    last = state.get("last_full_read")
    if last is None:
        return "full", "no full read recorded yet"
    if now - last >= timedelta(hours=opts.full_read_hours):
        return "full", f"last full read {now - last} ago (every {opts.full_read_hours:g} h)"
    return "window", f"changed rows only (full read {now - last} ago)"


def _window_rows(client, model: Model, since: datetime):
    """The rows the gateway reports updated since `since` (seconds floor - the window only gets wider).
    Raises before yielding anything if the gateway can't filter (FilterUnsupported) or refuses."""
    return client.read_window(model.service, model.alias, since.strftime("%Y-%m-%d %H:%M:%S"))


@dataclass
class ModelResult:
    model: str
    table: str
    tenant_id: int | None = None
    status: str = "ok"             # ok | dry_run | partial (limit) | failed
    read: int = 0
    sent: int = 0
    inserted: int = 0
    updated: int = 0
    deleted: int = 0
    restored: int = 0
    watermark_before: str | None = None
    watermark_after: str | None = None
    state_saved: bool = True                 # False: a no-op window read, _SYNC_STATE left as it was
    note: str | None = None
    error: str | None = None
    seconds: float = 0.0
    read_mode: str | None = None   # full | window (see read_plan)
    read_why: str | None = None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


RETRY_WAITS = (10, 30)             # seconds before the 2nd and 3rd attempt of a Snowflake write
# every service task writes its watermarks into the one _SYNC_STATE table: when more than 20 statements queue
# for its lock Snowflake aborts the newest (000625) — those wait longer, with jitter so they don't collide again
LOCK_WAITS = (5, 15, 30, 60, 120)


def session_expired(e: Exception) -> bool:
    s = str(e)
    return "390114" in s or "Authentication token has expired" in s


def lock_contention(e: Exception) -> bool:
    s = str(e)
    return "000625" in s or "number of waiters for this lock" in s


def _with_retries(what: str, fn, *args, **kwargs):
    """Run a Snowflake write, retrying transient failures (e.g. a 403 / dropped upload to the internal
    stage, a lock queue that is full). Safe because every write here is idempotent — a MERGE or a flag UPDATE."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            waits = LOCK_WAITS if lock_contention(e) else RETRY_WAITS
            if attempt > len(waits):
                raise
            wait = waits[attempt - 1] * (1 + random.random() * 0.5)
            log.warning("%s failed (attempt %d): %s — retrying in %.0fs", what, attempt, str(e)[:300], wait)
            time.sleep(wait)


def sync_model(client, sink, model: Model, *, source: str, opts: SyncOptions = SyncOptions(),
               clock: Callable[[], datetime] = _utcnow) -> ModelResult:
    """Read one model from V3 and bring its Snowflake table up to date. Never raises for the model's own
    errors: they come back as status 'failed' (and are recorded in _SYNC_STATE) with the watermark
    unchanged, so the next run retries the same window."""
    started = clock()
    res = ModelResult(model.name, model.table)
    state: dict = {}
    stored: datetime | None = None
    tenant: int | None = None
    batch: list[StagedRow] = []
    seen: list[str] = []
    newest: datetime | None = None
    complete = True

    def flush():
        if batch and not opts.dry_run:
            ins, upd = _with_retries(f"{model.name} merge", sink.merge, model.table, tenant, source, batch)
            res.inserted += ins
            res.updated += upd
        batch.clear()

    try:
        client.token()
        tenant = res.tenant_id = client.organization_id
        if model_scope(client, model) == "global":
            # the gateway returns this model's WHOLE table to every organisation (no organization_id on its rows,
            # total == table_total): storing it per tenant would copy every org's rows under each org's id. It is
            # kept once, under GLOBAL_TENANT, by one source per run.
            if opts.global_source and source != opts.global_source:
                res.status, res.tenant_id = "global", GLOBAL_TENANT
                res.note = f"not scoped to an organisation by the gateway — kept once under tenant {GLOBAL_TENANT} " \
                           f"by {opts.global_source}"
                res.seconds = round((clock() - started).total_seconds(), 1)
                log.info("%-40s %s", model.name, res.note)
                return res
            tenant = res.tenant_id = GLOBAL_TENANT
            res.note = f"not scoped to an organisation by the gateway — kept under tenant {GLOBAL_TENANT}"
        state = sink.get_state(tenant, model.name)
        stored = state["watermark"]
        since = None if opts.full_refresh else window_start(stored, opts.lookback, state.get("last_run_started"))
        res.watermark_before = _fmt(stored)
        mode, why = read_plan(state, opts, started)

        rows = None
        if mode == "window":
            try:
                rows = _window_rows(client, model, since)
                first = next(rows, None)            # the gateway's answer to the first page decides
                rows = iter(()) if first is None else itertools.chain([first], rows)
            except Exception as e:                  # can't filter here / refused: read everything instead
                mode, why, rows = "full", f"window read unavailable ({type(e).__name__}: {str(e)[:160]})", None
        if rows is None:
            rows = client.read_all(model.service, model.alias, workers=opts.page_workers)
        res.read_mode, res.read_why = mode, why
        no_updated_at = 0

        # the table is created by the first MERGE, from the columns its rows carry
        for row in rows:
            res.read += 1
            updated_at = parse_ts(row.get("updated_at"))
            if updated_at is None:
                no_updated_at += 1
            if updated_at and (newest is None or updated_at > newest):
                newest = updated_at
            if is_changed(updated_at, since):
                staged = StagedRow.from_row(row, updated_at)
                batch.append(staged)
                res.sent += 1
                key = staged.key
            else:
                key = row_key(row)
            if opts.detect_deletes and mode == "full":
                seen.append(key)
            if len(batch) >= opts.batch_size:
                flush()
            if opts.limit and res.read >= opts.limit:
                complete = False
                break
        flush()

        # what the state keeps for the next run's read_plan: a full read resets both; a window read can't see
        # rows without updated_at, so it keeps the last full read's count
        full_done = mode == "full" and complete
        last_full = started if full_done else state.get("last_full_read")
        no_upd = no_updated_at if full_done else state.get("no_updated_at")
        if opts.dry_run:
            res.status, res.watermark_after = "dry_run", res.watermark_before
        elif not complete:
            res.status, res.watermark_after = "partial", res.watermark_before
            res.note = f"stopped at limit {opts.limit}: deletes not checked, watermark not moved"
            _with_retries(f"{model.name} state", sink.save_state, tenant, model, source, watermark=stored,
                          status="partial", error=None, started=started, counts=res.as_dict(),
                          last_full_read=state.get("last_full_read"), read_mode=mode,
                          no_updated_at=state.get("no_updated_at"))
        else:
            sink.ensure_table(model.table, {})          # a model with no rows yet still gets its table
            if opts.detect_deletes and mode == "full":
                res.deleted, res.restored, res.note = _with_retries(
                    f"{model.name} delete check", sink.flag_deleted, model.table, tenant, seen,
                    opts.max_delete_fraction)
            wm = next_watermark(stored, newest, started)
            res.watermark_after = _fmt(wm)
            noop = (mode == "window" and wm == stored and not (res.inserted or res.updated or res.deleted
                                                                or res.restored)
                    and state.get("last_status") == "ok")
            if noop:
                res.state_saved = False          # nothing to record - see "A window read that changed nothing"
            else:
                _with_retries(f"{model.name} state", sink.save_state, tenant, model, source, watermark=wm,
                              status="ok", error=res.note, started=started, counts=res.as_dict(),
                              last_full_read=last_full, read_mode=mode, no_updated_at=no_upd)
    except Exception as e:
        res.watermark_after = res.watermark_before
        if unreadable(e, res.read):
            res.status, res.note = "unreadable", f"V3 refuses to read this model: {str(e)[:300]}"
            log.warning("%s: %s", model.name, res.note)
        else:
            res.status, res.error = "failed", f"{type(e).__name__}: {e}"
            log.error("%s failed after %d rows read: %s", model.name, res.read, res.error)
        if not opts.dry_run and tenant is not None:
            try:
                _with_retries(f"{model.name} state", sink.save_state, tenant, model, source, watermark=stored,
                              status=res.status, error=res.error or res.note, started=started,
                              counts=res.as_dict(), last_full_read=state.get("last_full_read"),
                              read_mode=res.read_mode, no_updated_at=state.get("no_updated_at"))
            except Exception:
                log.exception("%s: could not record the failure in %s", model.name, STATE_TABLE)
    res.seconds = round((clock() - started).total_seconds(), 1)
    log.info("%-40s read %7d  sent %7d  +%d ~%d -%d  wm %s → %s%s", model.name, res.read, res.sent,
             res.inserted, res.updated, res.deleted, res.watermark_before, res.watermark_after,
             f"  ({res.note})" if res.note else "")
    return res


# ── many models ───────────────────────────────────────────────────────────

def discover_models(client, services: Iterable[str]) -> list[Model]:
    """Every model the gateway will read on these services."""
    found = []
    for service in services:
        for entry in client.models(service):
            if "read" in (entry.get("operations") or ["read"]):
                found.append(Model(service, entry["alias"]))
    return sorted(found)


@contextmanager
def _sink(database: str, schema: str):
    sink = SnowflakeSink(snowflake_connect(database, schema), database, schema,
                         reconnect=lambda: snowflake_connect(database, schema))
    try:
        yield sink
    finally:
        sink.conn.close()               # the current session (a reconnect replaces the first one)


def sync(source: str, models: list[Model], *, opts: SyncOptions = SyncOptions(), workers: int = 4,
         database: str = DEFAULT_DATABASE, schema: str = DEFAULT_SCHEMA, client=None,
         sink_factory=None) -> list[ModelResult]:
    """Sync these models for one V3 source, `workers` models at a time, each on its own Snowflake session.
    A failing model doesn't stop the others; it comes back with status 'failed'."""
    from v3_to_v3_client import V3Client
    client = client or V3Client(source)
    client.token()
    sink_factory = sink_factory or (lambda: _sink(database, schema))
    if not opts.dry_run:
        with sink_factory() as sink:
            sink.ensure_schema()

    def one(model: Model) -> ModelResult:
        try:
            with sink_factory() as sink:
                return sync_model(client, sink, model, source=source, opts=opts)
        except Exception as e:            # couldn't even open a Snowflake session
            log.error("%s failed: %s", model.name, e)
            return ModelResult(model.name, model.table, client.organization_id, status="failed",
                               error=f"{type(e).__name__}: {e}")

    with ThreadPoolExecutor(max(1, workers), thread_name_prefix="v3sync") as pool:
        return list(pool.map(one, models))


def summarize(results: list[ModelResult | dict]) -> str:
    rows = [r.as_dict() if isinstance(r, ModelResult) else r for r in results]
    lines = [f"{'model':40} {'status':8} {'read':>6} {'read':>8} {'sent':>8} {'ins':>7} {'upd':>7} {'del':>6}  watermark"]
    for r in rows:
        lines.append(f"{r['model']:40} {r['status']:8} {r.get('read_mode') or '-':>6} {r['read']:>8} {r['sent']:>8} "
                     f"{r['inserted']:>7} {r['updated']:>7} {r['deleted']:>6}  {r.get('watermark_after') or '-'}"
                     + (f"  ERROR {r['error']}" if r.get("error") else "")
                     + (f"  NOTE {r['note']}" if r.get("note") else ""))
    failed = sum(r["status"] == "failed" for r in rows)
    refused = sum(r["status"] == "unreadable" for r in rows)
    shared = sum(r["status"] == "global" for r in rows)
    lines.append(f"{len(rows)} model(s), {failed} failed" + (f", {refused} unreadable on V3" if refused else "")
                 + (f", {shared} unscoped (kept once under tenant {GLOBAL_TENANT})" if shared else "") + "; "
                 f"{sum(r['inserted'] for r in rows)} inserted, {sum(r['updated'] for r in rows)} updated, "
                 f"{sum(r['deleted'] for r in rows)} flagged deleted; "
                 f"{sum(r.get('read_mode') == 'window' for r in rows)} read changed rows only, "
                 f"{sum(r.get('read_mode') == 'full' for r in rows)} in full")
    return "\n".join(lines)


def main(argv=None) -> int:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    from v3_to_v3_client import SERVICES, V3Client

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", required=True, help="V3Client key, e.g. gyno (AFYA_GYNO_* in .env)")
    p.add_argument("--models", default="", help="service:alias list; empty = every readable model")
    p.add_argument("--services", default=",".join(SERVICES), help="services to discover models on")
    p.add_argument("--full-refresh", action="store_true", help="ignore the watermark; send every row")
    p.add_argument("--read-mode", choices=READ_MODES, default="auto",
                   help="auto: rows changed since the watermark (+ a full read every --full-read-hours); full: all rows")
    p.add_argument("--full-read-hours", type=float, default=24.0)
    p.add_argument("--lookback-minutes", type=int, default=int(DEFAULT_LOOKBACK.total_seconds() // 60))
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--no-deletes", action="store_true", help="don't flag rows V3 no longer returns")
    p.add_argument("--max-delete-fraction", type=float, default=DEFAULT_MAX_DELETE_FRACTION)
    p.add_argument("--workers", type=int, default=4, help="models synced at once")
    p.add_argument("--page-workers", type=int, default=4, help="pages read ahead per model")
    p.add_argument("--limit", type=int, default=0, help="stop each model after N rows (canary)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--database", default=DEFAULT_DATABASE)
    p.add_argument("--schema", default=DEFAULT_SCHEMA)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(threadName)s %(message)s")

    client = V3Client(a.source)
    models = parse_models(a.models) or discover_models(client, [s.strip() for s in a.services.split(",") if s.strip()])
    opts = SyncOptions(full_refresh=a.full_refresh, lookback=timedelta(minutes=a.lookback_minutes),
                       batch_size=a.batch_size, detect_deletes=not a.no_deletes,
                       max_delete_fraction=a.max_delete_fraction, page_workers=a.page_workers,
                       limit=a.limit, dry_run=a.dry_run, read_mode=a.read_mode, full_read_hours=a.full_read_hours)
    log.info("%s → %s.%s: %d model(s)%s", a.source, a.database, a.schema, len(models),
             " (dry run)" if a.dry_run else "")
    results = sync(a.source, models, opts=opts, workers=a.workers, database=a.database, schema=a.schema,
                   client=client)
    print(summarize(results))
    return 1 if any(r.status == "failed" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
