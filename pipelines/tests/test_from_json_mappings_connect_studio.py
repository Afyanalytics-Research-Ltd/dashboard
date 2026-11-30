"""
from_json_mappings_to_snowflake reading Connect Studio exports: the generic "mappings/1" flavor is
understood, and a Connect Studio source that isn't an extraction connection (SQL dump, files …) is
read through the dashboard's /connect/api/sources/<id>/rows/ instead of the extraction API.
No network: requests is faked.
"""
from __future__ import annotations

import json

import pytest

from tests.test_from_json_mappings_inline import fj  # noqa: F401  (imports the module with its plumbing stubbed)


def generic_export(kind="sql_dump") -> dict:
    """Shaped like the export that failed on prod 2026-11-26 (Connect Studio, generic flavor)."""
    return {
        "format": "mappings/1",
        "connection": {"id": 58, "name": "sql test dump", "generated_by": "Connect Studio (dbatlas + Groq)",
                       "source": {"id": 58, "name": "sql test dump", "kind": kind},
                       "target": {"id": 18, "name": "QA V3 Wema structure", "kind": "afya_platform"}},
        "tables": [{"source table": "visit_details", "target table": "visits", "target model": "App\\Models\\Visit",
                    "target schema": "evaluation", "found by": "ai: shared columns", "rows": 1, "status": "done",
                    "confidence": 0.62}],
        "fields": [
            {"table": "visit_details", "column": "id", "target_table": "visits", "field": "id", "kind": "copied",
             "rule": "", "transform": "", "status": "approved"},
            {"table": "visit_details", "column": "patient_id", "target_table": "visits", "field": "patient",
             "kind": "copied", "rule": "", "transform": "", "status": "approved"},
            {"table": "visit_details", "column": "case_type", "target_table": "visits", "field": "visit_type",
             "kind": "codes converted", "rule": '{"map": {"opd": "outpatient"}}', "transform": "", "status": "approved"},
            {"table": "visit_details", "column": "", "target_table": "visits", "field": "source", "kind": "constant",
             "rule": '{"value": "dump"}', "transform": "", "status": "approved"},
        ],
        "special_actions": [], "not_mapped": {}, "unmapped_fields": [],
    }


def test_generic_export_loads_with_v3_keys():
    spec = fj.Mappings.load(generic_export())
    assert spec.source_tables == ["visit_details"]
    (m,) = spec.models
    assert (m.namespace, m.table, m.service) == ("App\\Models\\Visit", "visits", "evaluation")
    assert [f["field"] for f in m.fields] == ["id", "patient", "visit_type", "source"]
    assert (spec.studio_source_id, spec.studio_source_kind, spec.exported_name) == (58, "sql_dump", "sql test dump")


def test_generic_rows_map_including_codes_and_constant():
    (m,) = fj.Mappings.load(generic_export()).models
    assert m.to_v3({"id": 7, "patient_id": 3, "case_type": "OPD"}) == {
        "id": 7, "patient": 3, "visit_type": "outpatient", "source": "dump"}


def test_id_from_mapped_column_when_source_has_no_id():
    doc = generic_export()
    doc["fields"][0] = {"table": "visit_details", "column": "No.", "target_table": "visits", "field": "id",
                        "kind": "copied", "rule": "", "transform": "", "status": "approved"}
    (m,) = fj.Mappings.load(doc).models
    assert m.to_v3({"No.": 7, "patient_id": 3})["id"] == 7                 # spreadsheet: no "id" column
    assert m.to_v3({"id": 99, "No.": 7, "patient_id": 3})["id"] == 99      # a real source id still wins


def test_afya_flavor_and_old_exports_unchanged():
    doc = {"connection": {"id": 35, "name": "x"},
           "tables": [{"source table": "person", "v3 model": "App\\Models\\Reception\\Patient"}],
           "fields": [{"table": "person", "model": "App\\Models\\Reception\\Patient", "column": "a", "field": "b"}]}
    assert fj.from_generic(doc) is doc
    spec = fj.Mappings.load(doc)
    assert spec.studio_source_id is None


def test_client_choice(monkeypatch):
    monkeypatch.setenv("CONNECT_STUDIO_SERVICE_TOKEN", "x" * 40)
    monkeypatch.setenv("AFYA_EXTRACTION_USERNAME", "u")
    monkeypatch.setenv("AFYA_EXTRACTION_PASSWORD", "p")
    assert isinstance(fj.client_for(fj.Mappings.load(generic_export("sql_dump"))), fj.ConnectStudioClient)
    assert isinstance(fj.client_for(fj.Mappings.load(generic_export("files"))), fj.ConnectStudioClient)
    # a Connect Studio export of an extraction connection still goes to the extraction API
    assert isinstance(fj.client_for(fj.Mappings.load(generic_export("afya_extraction"))), fj.ExtractionClient)


def test_studio_client_needs_token(monkeypatch):
    monkeypatch.delenv("CONNECT_STUDIO_SERVICE_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="CONNECT_STUDIO_SERVICE_TOKEN"):
        fj.ConnectStudioClient(58)


class _Resp:
    def __init__(self, lines, status=200):
        self.status_code, self._lines = status, lines
        self.ok = status < 400
        self.text = "boom"

    def iter_lines(self):
        for x in self._lines:
            yield json.dumps(x).encode() if not isinstance(x, bytes) else x

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Session:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, **kw):
        self.calls.append((url, kw))
        return self.responses.pop(0)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CONNECT_STUDIO_SERVICE_TOKEN", "x" * 40)
    monkeypatch.setenv("CONNECT_STUDIO_URL", "http://web:8000/")
    monkeypatch.setattr(fj.time, "sleep", lambda s: None)
    return fj.ConnectStudioClient(58, name="sql test dump")


def test_fetch_all_reads_ndjson_until_end_marker(client):
    client._session = _Session(_Resp([{"id": 1}, {"id": 2}, {"__end__": True, "rows": 2}]))
    assert client.fetch_all("visit_details") == [{"id": 1}, {"id": 2}]
    url, kw = client._session.calls[0]
    assert url == "http://web:8000/connect/api/sources/58/rows/"
    assert kw["params"] == {"table": "visit_details"}
    assert kw["headers"]["Authorization"] == "Bearer " + "x" * 40
    assert client.connection() == {"name": "sql test dump"}


def test_cut_off_stream_is_retried(client):
    client._session = _Session(_Resp([{"id": 1}]), _Resp([{"id": 1}, {"__end__": True, "rows": 1}]))
    assert client.fetch_all("t") == [{"id": 1}]
    assert len(client._session.calls) == 2


def test_in_band_error_fails_without_retry(client):
    client._session = _Session(_Resp([{"__error__": "OperationalError: no such table: t"}]))
    with pytest.raises(RuntimeError, match="no such table"):
        client.fetch_all("t")


def test_server_errors_retry_then_fail(client):
    client._session = _Session(_Resp([], 502), _Resp([], 502), _Resp([], 502))
    with pytest.raises(RuntimeError, match="HTTP 502"):
        client.fetch_all("t")


class _FakeTransport:
    def __init__(self):
        self.uploads, self.ran = [], []

    def upload_to_stage(self, stage, path, filename, data):
        self.uploads.append((stage, filename, len(data.getvalue())))

    def run(self, sql):
        self.ran.append(sql)


class _FakeDatabend:
    def __init__(self):
        self._t, self.stages = _FakeTransport(), []

    def _ensure_stage(self, name):
        self.stages.append(name)


class _FakeSF:
    def __init__(self, conn):
        self._conn, self.sql = conn, []

    def execute(self, sql, label=None):
        self.sql.append(sql)
        return {}


def test_databend_load_uses_internal_stage_not_s3(monkeypatch):
    monkeypatch.setattr(fj, "_s3_client", lambda: (_ for _ in ()).throw(AssertionError("S3 must not be used")))
    db = _FakeDatabend()
    sf = _FakeSF(db)
    m = fj.V3Model("src", "App\\Models\\Procedure", "core__procedures", "core")
    fj.Warehouse("chaca").replace_table(sf, m, [{"id": 1}, {"id": 2}], "r1")
    (stage, filename, size), = db._t.uploads
    assert stage == db.stages[0] == fj.DATABEND_STAGE and "/" not in filename and size > 0
    copy = sf.sql[0]
    assert f"FROM @{fj.DATABEND_STAGE})" in copy and f"FILES = ('{filename}')" in copy
    assert db._t.ran == [f"REMOVE @{fj.DATABEND_STAGE}/{filename}"]     # file removed after the COPY


def test_snowflake_load_still_uses_s3(monkeypatch):
    puts = []
    monkeypatch.setattr(fj, "_s3_client", lambda: type("S3", (), {"put_object": lambda self, **kw: puts.append(kw)})())
    sf = _FakeSF(object())                                                 # a Snowflake connection: no _t
    fj.Warehouse("chaca").replace_table(sf, fj.V3Model("src", "App\\Models\\Procedure", "core__procedures"), [{"id": 1}], "r1")
    assert len(puts) == 1 and f"FROM @{fj.SF_STAGE})" in sf.sql[0]


def test_client_errors_fail_fast(client):
    client._session = _Session(_Resp([], 401))
    with pytest.raises(RuntimeError, match="HTTP 401"):
        client.fetch_all("t")
    assert len(client._session.calls) == 1
