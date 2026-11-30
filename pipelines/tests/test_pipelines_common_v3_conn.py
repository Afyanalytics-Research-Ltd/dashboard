"""pipelines_common: a facility's V3 account comes from afya_v3_<facility> or, failing that,
afya_v3_<facility>_prod (prod 2026-11-30: warehouse_to_v3_migration for "chacawest" found no login
although afya_v3_chacawest_prod existed)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.helpers import load_dag_module

pc = load_dag_module("pipelines_common")

KEYS = ("USERNAME", "PASSWORD", "ORGANIZATION_ID", "FACILITY_ID", "URL_TEMPLATE")


@pytest.fixture
def clean_env(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(f"AFYA_CHACAWEST_{k}", raising=False)
    monkeypatch.setattr(pc, "_variable", lambda key: None)
    return monkeypatch


def _conns(**by_id):
    calls = []

    def fake(conn_id):
        calls.append(conn_id)
        return by_id.get(conn_id)
    return fake, calls


def _conn(login):
    return SimpleNamespace(login=login, password="pw-" + login, extra_dejson={
        "organization_id": 131, "facility_id": 129, "url_template": "https://{service}.afyaanalytics.ai/api/"})


def test_ids_order():
    assert pc.v3_connection_ids("chacawest") == ["afya_v3_chacawest", "afya_v3_chacawest_prod"]
    assert pc.v3_connection_ids("kerugoya_prod") == ["afya_v3_kerugoya_prod"]


def test_falls_back_to_prod_connection(clean_env):
    fake, calls = _conns(afya_v3_chacawest_prod=_conn("chaca"))
    clean_env.setattr(pc, "_connection", fake)
    pc.load_airflow_config(["chacawest"])
    import os
    assert os.environ["AFYA_CHACAWEST_USERNAME"] == "chaca"
    assert os.environ["AFYA_CHACAWEST_PASSWORD"] == "pw-chaca"
    assert os.environ["AFYA_CHACAWEST_ORGANIZATION_ID"] == "131"
    assert os.environ["AFYA_CHACAWEST_FACILITY_ID"] == "129"
    assert os.environ["AFYA_CHACAWEST_URL_TEMPLATE"].startswith("https://{service}")
    assert calls.count("afya_v3_chacawest_prod") == 1          # looked up once, not per setting


def test_plain_name_wins_when_both_exist(clean_env):
    fake, _ = _conns(afya_v3_chacawest=_conn("plain"), afya_v3_chacawest_prod=_conn("prod"))
    clean_env.setattr(pc, "_connection", fake)
    pc.load_airflow_config(["chacawest"])
    import os
    assert os.environ["AFYA_CHACAWEST_USERNAME"] == "plain"


def test_neither_connection_leaves_env_unset(clean_env):
    fake, _ = _conns()
    clean_env.setattr(pc, "_connection", fake)
    pc.load_airflow_config(["chacawest"])
    import os
    assert "AFYA_CHACAWEST_USERNAME" not in os.environ
