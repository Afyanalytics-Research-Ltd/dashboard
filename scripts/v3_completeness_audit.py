#!/usr/bin/env python3
"""
Is every V3 row in the warehouse? For each V3 source (tenant) and gateway model, compare the gateway's own
row total (one page of 1 row: meta.total) with the live rows in HOSPITALS.V3_SYNC.<TABLE> for that tenant.

Run inside the Airflow worker (it has the V3 logins and the pipelines code):
    docker exec -i dashboard-airflow-airflow-worker-1 python - < scripts/v3_completeness_audit.py
Optional env: AUDIT_SOURCES=org284,gyno159  AUDIT_WORKERS=4  AUDIT_JSON=/tmp/v3_audit.json

Reading the result: run it right after a sync. "missing" > 0 on a model = rows V3 has that the warehouse
doesn't (rows created since the last sync show here too). "extra" = live warehouse rows V3 no longer returns;
deletes are only flagged on the weekly full read, so a few are expected between full reads.
"""
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/opt/airflow/dags")
os.environ.setdefault("AFYA_WAREHOUSE_BACKEND", "databend")

import pipelines_common  # noqa: E402
from pipelines_common import use_pipelines_dir  # noqa: E402


def _cli_connection(conn_id: str):
    """Airflow 3 serves BaseHook.get_connection only inside a task; this script runs outside one, so read the
    Connection through the CLI (as the DAG's connection_keys() lists them)."""
    import subprocess
    from types import SimpleNamespace
    out = subprocess.run(["airflow", "connections", "get", conn_id, "-o", "json"], capture_output=True, text=True,
                         timeout=120).stdout
    start = out.find("[")
    try:
        c = json.loads(out[start:])[0] if start >= 0 else None
    except (ValueError, IndexError):
        c = None
    if not c:
        return None
    extra = c.get("extra_dejson") or c.get("extra") or {}     # never print `c`: its get_uri embeds the password
    return SimpleNamespace(login=c.get("login"), password=c.get("password"), host=c.get("host"),
                           schema=c.get("schema"), extra_dejson=json.loads(extra) if isinstance(extra, str) else extra)


pipelines_common._connection = _cli_connection
use_pipelines_dir()
import v3_to_warehouse_sync_dag as D  # noqa: E402  (its helpers: .env re-read, Airflow Connection logins)

D.refresh_env_from_file()
in_env = {k[5:-9].lower() for k, v in os.environ.items() if k.startswith("AFYA_") and k.endswith("_USERNAME") and v}
conn_keys = [k for k in D.connection_keys() if k not in in_env]
if conn_keys:
    use_pipelines_dir(conn_keys)

import v3_to_snowflake_sync as S  # noqa: E402
from v3_to_v3_client import V3Client  # noqa: E402

chosen = [s for s in os.getenv("AUDIT_SOURCES", "").split(",") if s.strip()]
sources = S.configured_sources(chosen or None, dict(os.environ))
use_pipelines_dir(sources)
resolved, problems, notes = S.resolve_sources(sources)
for p in problems:
    print("SOURCE PROBLEM:", p)
database = os.getenv("V3_SYNC_DATABASE", "HOSPITALS")
schema = os.getenv("V3_SYNC_SCHEMA", "V3_SYNC")

# warehouse side: live rows per (table, tenant), one query per table
with S._sink(database, schema) as sink:
    tables = set(sink.sync_tables())
    live: dict[tuple[str, int], int] = {}
    for t in sorted(tables):
        for tenant, n in sink._exec(f"SELECT _TENANT_ID, SUM(IFF(_IS_DELETED, 0, 1)) FROM {sink.fq}.{t} GROUP BY 1"):
            live[(t, int(tenant))] = int(n or 0)


def v3_totals(src):
    client = V3Client(src.name)
    client.token()
    out = []
    for m in S.discover_models(client, S.SERVICES if hasattr(S, "SERVICES") else D.SERVICES):
        try:
            rows, meta = client.read_page(m.service, m.alias, 1, per_page=1)
            total, table_total = meta.get("total"), meta.get("table_total")
            scope = "global" if (rows and "organization_id" not in rows[0] and total is not None
                                 and total == table_total) else "tenant"
            out.append((src.name, src.tenant_id, m, int(total or 0), scope, None))
        except Exception as e:  # noqa: BLE001
            out.append((src.name, src.tenant_id, m, None, None, f"{type(e).__name__}: {str(e)[:120]}"))
    return out


with ThreadPoolExecutor(int(os.getenv("AUDIT_WORKERS", "4"))) as pool:
    results = [r for part in pool.map(v3_totals, resolved) for r in part]

report, per_tenant = [], defaultdict(lambda: {"models": 0, "complete": 0, "missing": 0, "extra": 0, "unreadable": 0})
seen_global = set()
for source, tenant, m, total, scope, err in results:
    agg = per_tenant[(source, tenant)]
    agg["models"] += 1
    if err is not None:
        agg["unreadable"] += 1
        report.append({"source": source, "tenant": tenant, "model": m.name, "status": "unreadable", "error": err})
        continue
    key_tenant = S.GLOBAL_TENANT if scope == "global" else tenant
    if scope == "global":
        if m.name in seen_global:
            agg["complete"] += 1
            continue
        seen_global.add(m.name)
    have = live.get((m.table, key_tenant), 0) if m.table in tables else 0
    status = "ok" if have == total else ("missing" if have < total else "extra")
    if status == "ok":
        agg["complete"] += 1
    else:
        agg[status] += 1
    report.append({"source": source, "tenant": key_tenant, "model": m.name, "table": m.table, "v3": total,
                   "warehouse": have, "diff": have - total, "status": status,
                   "table_exists": m.table in tables})

print(f"\n{'source':14} {'tenant':>6} {'models':>6} {'complete':>8} {'missing':>7} {'extra':>5} {'unread':>6}")
for (source, tenant), a in sorted(per_tenant.items(), key=lambda kv: kv[0][1]):
    print(f"{source:14} {tenant:>6} {a['models']:>6} {a['complete']:>8} {a['missing']:>7} {a['extra']:>5} {a['unreadable']:>6}")
gaps = sorted((r for r in report if r["status"] in ("missing", "extra")), key=lambda r: r["diff"])
v3_rows = sum(r.get("v3") or 0 for r in report)
wh_rows = sum(r.get("warehouse") or 0 for r in report)
print(f"\nV3 rows {v3_rows:,} | warehouse live rows {wh_rows:,} | models with a gap: {len(gaps)}")
for r in gaps[:40]:
    print(f"  {r['status']:7} {r['source']:12} t{r['tenant']:<5} {r['model']:45} v3 {r['v3']:>9,} wh {r['warehouse']:>9,} "
          f"diff {r['diff']:>+8,}{'' if r['table_exists'] else '  (no table)'}")
path = os.getenv("AUDIT_JSON", "/tmp/v3_audit.json")
with open(path, "w") as f:
    json.dump(report, f, default=str)
print(f"full report: {path}")
