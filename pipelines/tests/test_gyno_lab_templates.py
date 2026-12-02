import json
import uuid
from collections import Counter

import gyno_lab_templates as L


def test_sheet_loads_every_test_with_sections():
    tests = L.load_tests()
    assert len(tests) == 181 and sum(len(t["params"]) for t in tests) == 541
    assert [t["no"] for t in tests] == list(range(1, 182))
    tbc = tests[0]
    assert "3-Part" in tbc["name"] and [p["name"] for p in tbc["params"][:3]] == ["WBC", "LYM", "LYM%"]
    pt = next(t for t in tests if t["no"] == 67)            # 'Prothrombin Time' / 'APTT' are headings, not results
    assert [(p["group"], p["name"]) for p in pt["params"]][:2] == [("Prothrombin Time", "Prothrombin Time (PT)"),
                                                                  ("Prothrombin Time", "PT Control")]
    assert ("APTT", "APTT") in [(p["group"], p["name"]) for p in pt["params"]]
    ua = next(t for t in tests if t["no"] == 8)
    assert {p["group"] for p in ua["params"]} == {"Macroscopy / Chemistry", "Microscopy"} and len(ua["params"]) == 21


def test_mapping_is_one_template_per_v3_test_and_skips_only_uncovered_duplicates():
    nos = {t["no"] for t in L.load_tests()}
    assert set(L.TEST_PROCEDURES) <= nos and set(L.SKIP) <= nos
    codes = [c for cs in L.TEST_PROCEDURES.values() for c in cs]
    assert len(codes) == len(set(codes)), "a V3 test can carry one template only"
    assert not set(L.SKIP) & set(L.TEST_PROCEDURES)
    assert all(v in L.TEST_PROCEDURES or v not in L.SKIP for v in L.SKIP.values())
    assert L.TEST_PROCEDURES[1][0] == "GYN-LAB-5"            # FHG is the 3-part analyser (2026-11-24)
    assert "GYN-LAB-14" not in codes                          # HB (haemoglobin level) is not the Hb-variants study


def test_possible_results_become_a_select_only_when_they_are_the_result():
    assert L.options({"options": "Negative / Positive"}) == ["Negative", "Positive"]
    assert L.result_type({"options": "Negative / Positive"}) == "select"
    flag = {"options": "Normal / Low / High", "range": "1.7 – 8.3", "unit": "mmol/l"}
    assert L.options(flag) is None and L.result_type(flag) == "number"
    s = L.subprocedure_payload("u", 1, None, {"name": "Gonorrhea PCR", "options": "Negative / Positive"}, True)
    assert s["lab_result_type"] == "select" and json.loads(s["lab_result_options"]) == ["Negative", "Positive"]
    assert L.result_type({"name": "Colour"}) == "text"


# ── the step on a tiny catalogue ───────────────────────────────────────────────────────────────────────────
NS = uuid.UUID("3c6d0b6e-9a1f-4f57-8d2e-6b1f0a9c4e21")


def gid(t, k):
    return str(uuid.uuid5(NS, f"{t}:{k}"))


class FakeV3:
    organization_id = 159

    def __init__(self, data):
        self.data = data

    def read_all(self, svc, alias, workers=1):
        return self.data.get(alias, [])


class FakeRun:
    def __init__(self, data, dry_run=True):
        self.c, self.dry_run, self.only_missing = FakeV3(data), dry_run, True
        self.posted, self.updated = {}, {}

    def post(self, svc, alias, payloads):
        self.posted.setdefault(alias, []).extend(payloads)
        return Counter(would_post=len(payloads))

    def ids_by_uuid(self, svc, alias):
        return {str(r.get("uuid")).lower(): r["id"] for r in self.c.data.get(alias, []) if r.get("uuid")}

    def update(self, svc, alias, items):
        self.updated.setdefault(alias, []).extend(items)
        return Counter(ok=len(items))


def catalogue():
    procs = [{"id": 5, "code": "GYN-LAB-5", "name": "FHG", "category": 7, "uuid": "p5"},
             {"id": 50, "code": "LAB-0124", "name": "Wbc", "category": 7, "uuid": "p50"},
             {"id": 51, "code": "LAB-0101", "name": "Granulocytes #", "category": 7, "uuid": "p51"},
             {"id": 52, "code": "LAB-0115", "name": "Pct", "category": 7, "uuid": "p52"},
             {"id": 88, "code": "GYN-LAB-88", "name": "CRP", "category": 7, "uuid": "p88"}]
    lines = [{"id": 900 + i, "uuid": f"l{i}", "procedure_id": 5, "subtest_id": s} for i, s in enumerate((50, 51, 52))]
    ranges = [{"id": 700, "uuid": "r0", "procedure_id": 50, "parent_procedure_id": 5, "lower": 4.5, "upper": 17.5},
              {"id": 701, "uuid": "r1", "procedure_id": 88, "parent_procedure_id": 88, "lower": 0, "upper": 5}]
    return {"procedures": procs, "template_labs": lines, "bio_reference_ranges": ranges,
            "age_groups": [{"id": 11176, "group": "both", "lower_value": 0, "upper_value": 146000}]}


def only(tests_nos, monkeypatch):
    every = L.load_tests()
    monkeypatch.setattr(L, "load_tests", lambda path=None: [t for t in every if t["no"] in tests_nos])
    monkeypatch.setattr(L, "TEST_PROCEDURES", {1: ("GYN-LAB-5",), 3: ("GYN-LAB-88",)})


def test_existing_parameters_are_kept_and_the_rest_retired(monkeypatch):
    only({1, 3}, monkeypatch)
    run = FakeRun(catalogue(), dry_run=False)
    run.c.data["procedures"].append({"id": 999, "code": L.RETIRED_CODE, "name": "r", "category": 7,
                                     "uuid": gid("lab_tpl_retired", L.RETIRED_KEY)})
    res = L.lab_templates(run, gid)
    assert run.only_missing is False                       # re-runs update in place
    fhg = sorted((l for l in run.posted["template_labs"] if l["procedure_id"] == 5), key=lambda l: l["sort_order"])
    assert len(fhg) == 16 and fhg[0]["subtest_id"] == 50 and fhg[5]["subtest_id"] == 51   # WBC = Wbc, GRA = Granulocytes #
    assert fhg[0]["adult_minrange"] == 4.0 and fhg[0]["adult_maxrange"] == 10.0
    crp = [l for l in run.posted["template_labs"] if l["procedure_id"] == 88]
    assert len(crp) == 1 and crp[0]["subtest_id"] == 88  # one parameter: the test itself
    crp_range = next(r for r in run.posted["bio_reference_ranges"] if r["parent_procedure_id"] == 88)
    assert crp_range["type"] == "text" and "Normal" in crp_range["text_reference"]
    # Wbc / Granulocytes keep their own line rows (updated in place); Pct isn't on the sheet: its line goes to the
    # retired test; both old ranges too (the sheet sets new ones)
    assert fhg[0]["uuid"] == "l0" and fhg[5]["uuid"] == "l1" and fhg[0]["sort_order"] == 1
    assert [i for i, _ in run.updated["template_labs"]] == [902]
    assert sorted(i for i, _ in run.updated["bio_reference_ranges"]) == [700, 701]
    assert all(d == {"procedure_id": 999, "subtest_id": 999} for _, d in run.updated["template_labs"])
    assert res["parameters kept (already on the test)"] == 2 and res["retired_test"] == 999
    new_params = [p for p in run.posted["procedures"] if p["code"].startswith("GYN-LT001-")]
    assert "WBC" not in [p["name"] for p in new_params] and len(new_params) == 14


def test_dry_run_writes_nothing(monkeypatch):
    only({1, 3}, monkeypatch)
    run = FakeRun(catalogue(), dry_run=True)
    res = L.lab_templates(run, gid)
    assert run.updated == {} and res["template_labs_retired"] == {"would_update": 1}
