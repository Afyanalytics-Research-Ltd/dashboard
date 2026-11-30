"""Structure of dags/v3_to_warehouse_sync_dag.py: daily, memory-conservative, compacts after each run.

Checked statically (ast): the airflow stub can't build this DAG (mapped tasks via .expand)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

DAG_FILE = Path(__file__).resolve().parents[2] / "dags" / "v3_to_warehouse_sync_dag.py"


@pytest.fixture(scope="module")
def tree():
    return ast.parse(DAG_FILE.read_text())


def _dag_kwargs(tree) -> dict[str, ast.expr]:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "v3_to_warehouse_sync":
            deco = node.decorator_list[0]
            return {k.arg: k.value for k in deco.keywords}
    raise AssertionError("@dag v3_to_warehouse_sync not found")


def _param_default(kwargs, name):
    params = kwargs["params"]
    for k, v in zip(params.keys, params.values):
        if ast.literal_eval(k) == name:
            return ast.literal_eval(v.args[0])
    raise KeyError(name)


def test_daily_schedule_and_limits(tree):
    kw = _dag_kwargs(tree)
    assert ast.literal_eval(kw["schedule"]) == "0 18 * * *"
    assert ast.literal_eval(kw["max_active_runs"]) == 1
    assert ast.literal_eval(kw["max_active_tasks"]) == 3
    assert ast.literal_eval(kw["catchup"]) is False


def test_memory_conservative_defaults(tree):
    kw = _dag_kwargs(tree)
    assert _param_default(kw, "workers") == 2
    assert _param_default(kw, "page_workers") == 2
    assert _param_default(kw, "full_read_hours") == 168
    assert _param_default(kw, "batch_size") == 5000
    assert _param_default(kw, "compact") is True


def test_compact_storage_is_wired_between_duplicates_and_summary():
    src = DAG_FILE.read_text()
    assert "def compact_storage(done, duplicates)" in src
    assert "duplicates = check_duplicates(synced)" in src
    assert "summary(resolved, synced, duplicates, compact_storage(synced, duplicates))" in src
