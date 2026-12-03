# dags/v2_api_to_v3_dag.py
"""
One V2 facility → V3, API to API (Airflow driver for v2_to_v3_api_migration.py).

No Snowflake, no Databend, no S3: rows are read from the facility's live V2 API
(/api/finance/access/data/point) and posted straight to the facility's V3 org,
tier by tier (parents first). Re-runs are safe: jobs/records already done are
skipped from the script's state files.

  preflight  V2 login + the V2 data-access route answers (fails fast with a clear
             message if the V2 server lacks it), V3 login lands in the expected org
  migrate    every namespace (or the ones named), throttled for a live V3

Needs two Airflow Connections:
  <facility>            V2: host = base URL, schema = db name, login/password
  afya_v3_<facility>    V3 login/password; Extra organization_id, facility_id, url_template
  (or afya_v3_<facility>_prod)

Throttle: `workers` tables at once × `record_workers` POSTs each, `post_throttle`
seconds after every POST. Defaults (3 × 4, 0.1 s) are gentle on a V3 in live use.
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.exceptions import AirflowFailException
from airflow.sdk import Param, dag, get_current_context, task

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for pipelines_common
from pipelines_common import use_pipelines_dir

log = logging.getLogger(__name__)

DAG_ID = "v2_api_to_v3"


def _load(p: dict):
    """Fill config from Airflow, import the script, point it at this facility."""
    facility = p["facility"].strip().lower()
    os.environ["RECORD_WORKERS"] = str(int(p["record_workers"]))
    os.environ["V3_POST_THROTTLE"] = str(float(p["post_throttle"]))
    use_pipelines_dir([facility])
    import v2_to_v3_api_migration as m
    m.RECORD_WORKERS = int(p["record_workers"])
    m.V3_POST_THROTTLE = float(p["post_throttle"])
    # facilities not hard-coded in V2_FACILITIES come from the <facility> Connection
    m.V2_FACILITIES[facility] = m.v2_facility_config(facility)
    # V3 URLs + login for this facility's org (otherwise the script's defaults are used)
    m.set_v3_target_facility(facility)
    return m, facility


@dag(
    dag_id=DAG_ID,
    description="One V2 facility → V3 straight from the live V2 API (no Snowflake/Databend), throttled",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["migration", "v2", "v3", "api"],
    default_args={"owner": "data-eng", "retries": 0},
    params={
        "facility": Param("thistlehealth", type="string", minLength=1, title="Facility",
                          description="Key of the V2 Connection; V3 account in afya_v3_<facility>[_prod]."),
        "namespaces": Param([], type="array", items={"type": "string"}, title="Namespaces (optional)",
                            description="V2 namespaces to load, e.g. Ignite\\Reception\\Entities\\Patients. "
                                        "Empty = all."),
        "since": Param("", type="string", title="Since (optional)",
                       description="ISO time; only V2 rows updated since. Empty = the last successful run's "
                                   "watermark (everything on a first run)."),
        "workers": Param(3, type="integer", minimum=1, maximum=16, title="Tables in parallel"),
        "record_workers": Param(4, type="integer", minimum=1, maximum=32, title="Parallel POSTs per table",
                                description="Lower it if V3 slows down or returns 504s."),
        "post_throttle": Param(0.1, type="number", minimum=0, maximum=10, title="Pause after each POST (s)"),
        "dry_run": Param(False, type="boolean", title="Dry run", description="Read and transform; post nothing."),
    },
)
def v2_api_to_v3():

    @task(execution_timeout=timedelta(minutes=15))
    def preflight() -> dict:
        p = get_current_context()["params"]
        m, facility = _load(p)
        import requests
        base = m.V2_FACILITIES[facility]["base_url"].rstrip("/")
        user = os.getenv(f"FACILITY_{facility.upper()}_USERNAME")
        pwd = os.getenv(f"FACILITY_{facility.upper()}_PASSWORD")
        if not user or not pwd:
            raise AirflowFailException(f"No V2 login: create Connection {facility!r} (login/password).")
        r = requests.post(f"{base}/api/users/authenticate/user", json={"username": user, "password": pwd}, timeout=60)
        token = (r.json().get("success") or {}).get("token") if r.ok else None
        if not token:
            raise AirflowFailException(f"V2 login failed at {base}: {r.status_code} {r.text[:200]}")
        log.info("V2 login ok (%s)", base)
        # An empty body gets 400/422 where the route exists; a 404 means the V2 server has no data-access module.
        r = requests.post(f"{base}/api/finance/access/data/point", json={},
                          headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}, timeout=60)
        if r.status_code == 404:
            raise AirflowFailException(
                f"{base} has no /api/finance/access/data/point (404 even with no model named): the V2 "
                "data-access module isn't deployed there. Ask the V2 team to deploy it, then re-run.")
        log.info("V2 data route present (HTTP %s on an empty request)", r.status_code)
        models = m._fetch_available_models()
        if not models:
            raise AirflowFailException("V3 login failed or no gateway answered — check afya_v3_<facility> creds/Extra.")
        cfg = m.facility_v3_config(facility)
        log.info("V3 ok: org %s facility %s, %d insertable models", cfg.get("organization_id"),
                 cfg.get("facility_id"), len(models))
        return {"facility": facility, "organization_id": cfg.get("organization_id"),
                "facility_id": cfg.get("facility_id")}

    @task(execution_timeout=timedelta(hours=48))
    def migrate(_pre: dict) -> None:
        p = get_current_context()["params"]
        m, facility = _load(p)
        namespaces = [n.strip() for n in (p.get("namespaces") or []) if n and n.strip()] or None
        failures = m.run_migration([facility], namespaces, since=(p.get("since") or "").strip() or None,
                                   workers=int(p["workers"]), batch_size=m.DEFAULT_BATCH_SIZE,
                                   dry_run=bool(p["dry_run"]))
        if failures is None and not p["dry_run"]:
            raise AirflowFailException("V3 unreachable or login failed — nothing was migrated.")
        if failures:
            raise AirflowFailException(f"{len(failures)} job(s) failed (re-run retries them): {failures[:20]}")

    migrate(preflight())


v2_api_to_v3()
