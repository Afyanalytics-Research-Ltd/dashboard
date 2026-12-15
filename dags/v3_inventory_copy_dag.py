# dags/v3_inventory_copy_dag.py
"""
One organisation's PRODUCTS and STOCK → the same organisation on another V3 instance (ids differ between instances,
so every link is translated), through pipelines/v3_inventory_copy.py (same code as the command line).

  ksh_prod_to_migrate  KSH: prod org 284 / facility 283 → app migrate org 4 / facility 4 (Mbatia, 2026-12-15:
                       "products and stock only").

Logins: Airflow connections afya_v3_<source> / afya_v3_<target> (an account of that org itself — platform accounts
are refused). Task `copy` runs the selected steps lookups (categories, units, stores) → products → batches → stock
from one read of both sides; task `verify` re-reads both and fails on any difference.
Run dry_run first: it reads both sides and logs what would be inserted / updated, posts nothing. Re-running is safe: everything is matched first (uuid, then code / name keys).
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.exceptions import AirflowFailException
from airflow.sdk import Param, dag, get_current_context, task

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for pipelines_common
from pipelines_common import use_pipelines_dir

log = logging.getLogger(__name__)

TARGETS = ["ksh_prod_to_migrate"]
STEPS = ["lookups", "products", "batches", "stock", "verify", "dedupe"]
DEFAULT_STEPS = ["lookups", "products", "batches", "stock", "verify"]   # dedupe only when asked


def _run(steps: list[str]) -> dict:
    p = get_current_context()["params"]
    steps = [s for s in steps if s in p["steps"]]
    if not steps:
        log.info("no selected step here — skipped")
        return {"skipped": True}
    use_pipelines_dir()
    import v3_inventory_copy as M
    fresh = bool(p.get("fresh_source")) and "verify" not in steps   # verify compares with what copy used
    report = M.Run(p["target"], bool(p["dry_run"]), int(p["workers"]), steps, fresh).load()
    out = {"plan": report["plan"], "result": report["result"], "verify": report.get("verify"),
           "seconds": report.get("seconds")}
    log.info("result: %s", json.dumps(out, default=str))
    if report.get("failures"):
        f = report["failures"]
        log.error("%d failure(s):\n%s", len(f), "\n".join(json.dumps(x, default=str) for x in f[:200]))
        raise AirflowFailException(f"{len(f)} failed, e.g. {f[:5]}")
    return out


@dag(
    dag_id="v3_inventory_copy",
    description="Copy one org's products + stock to the same org on another V3 instance — dry_run first",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["v3", "migration", "stock"],
    default_args={"owner": "data-eng", "retries": 0},
    params={
        "target": Param("ksh_prod_to_migrate", type="string", enum=TARGETS, title="Target",
                        description="ksh_prod_to_migrate = KSH prod org 284 → app migrate org 4."),
        "dry_run": Param(True, type="boolean", title="Dry run", description="On: read and log the plan, post nothing."),
        "steps": Param(DEFAULT_STEPS, type="array", items={"type": "string", "enum": STEPS}, title="Steps"),
        "fresh_source": Param(False, type="boolean", title="Read the source again",
                               description="Off: reuse the source snapshot of the last run (< 6 h old) — the source "
                                           "(prod) is slow to read. On: read it again (e.g. a new day's stock)."),
        "workers": Param(16, type="integer", minimum=1, maximum=48, title="Parallel V3 posts"),
    },
)
def v3_inventory_copy():

    @task(execution_timeout=timedelta(hours=4))
    def copy() -> dict:
        """lookups → products → batches → stock, from ONE read of both sides (the big tables are slow to read)"""
        return _run(["lookups", "products", "batches", "stock"])

    @task(execution_timeout=timedelta(hours=2))
    def verify() -> dict:
        """read-only: fresh read of both sides — every product / batch / stock row and per-store totals"""
        if get_current_context()["params"]["dry_run"]:
            log.info("dry run — nothing was written, verify skipped")
            return {"skipped": True}
        return _run(["verify"])

    @task(execution_timeout=timedelta(hours=1))
    def dedupe() -> dict:
        """target only, when selected: duplicate active product names -> stocked copy kept, the rest is_active 0"""
        return _run(["dedupe"])

    copy() >> verify() >> dedupe()


v3_inventory_copy()
