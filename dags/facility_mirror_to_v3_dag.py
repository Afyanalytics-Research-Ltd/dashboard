# dags/facility_mirror_to_v3_dag.py
"""
One facility's products, store stock and store listings → another facility of the same organisation, through
pipelines/facility_mirror_to_v3.py (Airflow driver; same code as the command line).

  kerugoya_l5_mirror  Kerugoya org 357: level 3 Town Clinic (368) → level 5 Kerugoya Medical Centre (367), into
                      "Pharmacy / Dental / Optical Store - Level 5". First run 2026-12-04 (all 3,348 products).
                      never_recount: level 5 dispenses on its own, so re-runs add new products/batches only and
                      never change level 5 quantities.

The V3 logins come from Airflow connections afya_v3_<source> and afya_v3_<target> (or pipelines/.env).
Steps (each its own task, in order): stores → products → stock → listings → verify (read-only, per store:
products listed and units held, source vs target). Run dry_run first: it reads and logs the plan, posts nothing.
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

TARGETS = ["kerugoya_l5_mirror"]
STEPS = ["stores", "products", "stock", "listings", "verify"]


def _run(step: str) -> dict:
    p = get_current_context()["params"]
    if step not in p["steps"]:
        log.info("step %s not selected — skipped", step)
        return {"skipped": True}
    use_pipelines_dir()
    import facility_mirror_to_v3 as M
    steps = [step] if step == "verify" else ["stores", "products", step]   # stock/listings need the store + product maps
    report = M.Run(p["target"], bool(p["dry_run"]), int(p["workers"]), steps).load()
    out = {"plan": report["plan"], "result": report["result"]}
    log.info("result: %s", json.dumps(out, default=str))
    if report.get("failures"):
        raise AirflowFailException(f"{len(report['failures'])} failed, e.g. {report['failures'][:5]}")
    return out


@dag(
    dag_id="facility_mirror_to_v3",
    description="Copy one facility's products + store stock into another facility of the org — dry_run first",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["v3", "migration", "stock"],
    default_args={"owner": "data-eng", "retries": 1, "retry_delay": timedelta(minutes=2)},
    params={
        "target": Param("kerugoya_l5_mirror", type="string", enum=TARGETS, title="Target",
                        description="kerugoya_l5_mirror = Kerugoya level 3 (facility 368) → level 5 (facility 367)."),
        "dry_run": Param(True, type="boolean", title="Dry run", description="On: read and log the plan, post nothing."),
        "steps": Param(STEPS, type="array", items={"type": "string", "enum": STEPS}, title="Steps"),
        "workers": Param(10, type="integer", minimum=1, maximum=32, title="Parallel V3 posts"),
    },
)
def facility_mirror_to_v3():

    @task(execution_timeout=timedelta(hours=1))
    def stores() -> dict:
        return _run("stores")

    @task(execution_timeout=timedelta(hours=2))
    def products() -> dict:
        return _run("products")

    @task(execution_timeout=timedelta(hours=3))
    def stock() -> dict:
        return _run("stock")

    @task(execution_timeout=timedelta(hours=2))
    def listings() -> dict:
        return _run("listings")

    @task(execution_timeout=timedelta(hours=1))
    def verify() -> dict:
        """read-only: per store, products listed and units held, source vs target"""
        return _run("verify")

    stores() >> products() >> stock() >> listings() >> verify()


facility_mirror_to_v3()
