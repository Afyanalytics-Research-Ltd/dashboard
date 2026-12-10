# dags/eagle_fix_to_v3_dag.py
"""
Eagle Nursing Home (V3 production org 199) clean-up of 2026-12-10, through pipelines/eagle_fix_to_v3.py:
duplicate products off (stocked copy kept), rates = the client's item list (insurance = cash), batch costs = the
stock reports, Pharmacy-Kawangware products not on its report → 0 (stock take), inpatient numbers + branch suffix
(-KWG Kawangware / -KNG Kangemi / -KBR Kibra), and lab_rates: the client's cash lab rate files for Kibra and
Kawangware → those branches' service prices (services stay global). Run dry_run first; re-runs are safe (only differences are written).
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

STEPS = ["dedupe", "prices", "batch_costs", "kawangware_zero", "inpatient_suffix", "inpatient_unsuffix", "stores", "item_rates", "lab_rates", "deactivate", "verify"]
DEFAULT_STEPS = ["lab_rates"]   # the 12-10 inventory / inpatient steps are done; lab rates (12-10 files) is the open one


@dag(
    dag_id="eagle_fix_to_v3",
    description="Eagle (org 199): duplicates off, rates = item list, batch costs, Kawangware reset, inpatient suffix",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["v3", "inventory", "inpatient", "eagle"],
    default_args={"owner": "data-eng", "retries": 0},
    params={
        "dry_run": Param(True, type="boolean", title="Dry run", description="On: read and log the plan, post nothing."),
        "steps": Param(DEFAULT_STEPS, type="array", items={"type": "string", "enum": STEPS}, title="Steps"),
        "workers": Param(6, type="integer", minimum=1, maximum=16, title="Parallel V3 posts"),
    },
)
def eagle_fix_to_v3():

    @task(execution_timeout=timedelta(hours=3))
    def fix() -> dict:
        p = get_current_context()["params"]
        use_pipelines_dir(["eagle_prod"])
        import eagle_fix_to_v3 as E
        report = E.Fix(bool(p["dry_run"]), list(p["steps"]), int(p["workers"])).load()
        out = {k: report.get(k) for k in ("plan", "result", "verify", "verify_lab", "verify_stores", "verify_deactivate", "undo_counts")}
        log.info("dedupe sample: %s", json.dumps(report.get("detail_dedupe", [])[:50]))
        log.info("result: %s", json.dumps(out, default=str, indent=1))
        if report.get("failures"):
            raise AirflowFailException(f"{len(report['failures'])} refused, e.g. {report['failures'][:5]}")
        return out

    fix()


eagle_fix_to_v3()
