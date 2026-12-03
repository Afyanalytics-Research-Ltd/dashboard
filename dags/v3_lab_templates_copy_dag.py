# dags/v3_lab_templates_copy_dag.py
"""
One V3 org's lab + radiology catalogue and result templates → another V3 org (pipelines/v3_lab_templates_copy.py).

Copies the source's Lab / DENTAL LAB / Radiology / UltraSound / Diagnostics procedures (matched on the target by
name, else created — no prices), their subprocedures (result type, units, options, sample type…), panel lines
(template_labs, in the source's order) and reference ranges. On every test the source templates, the target's other
lines / ranges move onto one inactive retired test (undo from the report's retired_from).

Each side is a facility key with Connection afya_v3_<key>: login / password = a SUPERADMIN of that org, Extra
{"organization_id": …, "facility_id": …, "url_template": "https://{service}.afyaanalytics.ai/api/"}.

  org284 → stpauls_prod   Kisumu Specialist Hospital (org 284) → St. Vincent de Paul's Health Centre (org 328 / fac 326)

Run dry_run first: it reads and logs the plan, posts nothing. Re-running is safe (stable uuid5 per source row).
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

SOURCES = ["org284"]
TARGETS = ["stpauls_prod"]


@dag(
    dag_id="v3_lab_templates_copy",
    description="Copy a V3 org's lab + radiology catalogue and templates into another org — dry_run first",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["v3", "migration", "lab"],
    default_args={"owner": "data-eng", "retries": 0},
    params={
        "source": Param("org284", type="string", enum=SOURCES, title="Source",
                        description="org284 = Kisumu Specialist Hospital (org 284)."),
        "target": Param("stpauls_prod", type="string", enum=TARGETS, title="Target",
                        description="stpauls_prod = St. Vincent de Paul's Health Centre (org 328 / facility 326)."),
        "dry_run": Param(True, type="boolean", title="Dry run", description="On: read and log the plan, post nothing."),
        "limit": Param(0, type="integer", minimum=0, title="At most N rows of each kind (0 = all; 3 = canary)"),
        "workers": Param(16, type="integer", minimum=1, maximum=48, title="Parallel V3 posts"),
    },
)
def v3_lab_templates_copy():

    @task(execution_timeout=timedelta(hours=3))
    def copy() -> dict:
        p = get_current_context()["params"]
        use_pipelines_dir([p["source"], p["target"]])
        import v3_lab_templates_copy as C
        report = C.Run(p["source"], p["target"], bool(p["dry_run"]), int(p["workers"]), int(p["limit"])).load()
        log.info("plan: %s", json.dumps(report["plan"], default=str, indent=1))
        out = {k: v for k, v in report.items() if k not in ("procedure_map", "retired_from", "failures")}
        log.info("result: %s", json.dumps(out, default=str))
        if report["failures"]:
            raise AirflowFailException(f"{len(report['failures'])} refused, e.g. {report['failures'][:5]}")
        return out

    copy()


v3_lab_templates_copy()
