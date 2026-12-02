"""
gyno_lab_templates.py — Gyno Solutions' lab test templates → V3 production org 159, step `lab_templates` of
gyno_to_v3.py (opt-in: run it by name with target gyno159).

Source: dags/jsons/gyno_lab_templates.json, made from the lab's "GYNO_SOLUTIONS_LAB_TESTS.xlsx" (sheet "Lab tests",
2026-12-02) by `python gyno_lab_templates.py convert <xlsx>`: 181 tests, each with its parameters in display order —
section heading, units, reference range, possible results.

What V3 renders a lab template from (as in betacare_lab_templates.py, whose row builders this reuses):
  * the test is a Lab procedure; each parameter of a multi-parameter test is a Lab procedure too;
  * evaluation/template_labs: one line per parameter (procedure_id = test, subtest_id = parameter, sort_order,
    title = the section heading); a one-parameter test has one line pointing at itself;
  * evaluation/bio_reference_ranges: lower / upper for "a – b", else the range text as written, with the unit, for
    all ages and both sexes;
  * subprocedures: units and result type; "Negative / Positive", "Sensitive / Intermediate / Resistant" become a
    select list (V3's ["Negative","Positive"] shape). "Normal / Low / High" next to a numeric range is the flag, not
    the result: those stay numbers.

Which V3 tests get a template: TEST_PROCEDURES — every active GYN-LAB test that IS that sheet test (in-house,
partner / spouse / phlebotomy and the send-out versions: Nairobi Hospital, Aga Khan, Metropolis, Pathcare, AAR),
hand-reviewed against org 159's catalogue and order counts on 2026-12-02. A sheet test Gyno has no GYN-LAB test for
uses the platform test of that name that is already in org 159's catalogue (LAB-…), else gets its own procedure
(GYN-LT<no>, no price). SKIP: a second format of a test already covered and that Gyno has no own test for.

Where a test already has a template (FHG, LFTs, U/A, UECS, TFTs, OGTT), a sheet parameter that is one of its current
parameters keeps that parameter (WBC = Wbc, GRA = Granulocytes #, Specific Gravity = SG …), so past results and the new
template point at the same sub-test. Every other line / reference range on a templated test that this step didn't
write is moved onto one inactive test, GYN-RETIRED-LABTPL-20261202 (the gateway has no delete); the report's
retired_from keeps each row's original test, to undo it. This replaces the 2026-11-24 ranges (gyno_lab_ranges.py)
on the tests the sheet covers — the lab's own sheet is the newer word.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

from betacare_lab_templates import line_payload, parse_range, procedure_payload, range_payload, text_of

log = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_NAME = "gyno_lab_templates.json"
# dags/jsons is where the repo keeps tracked data (pipelines/ ignores *.json); in Airflow it is /opt/airflow/dags/jsons
DATA = next((p for p in (_HERE.parent / "dags" / "jsons" / _NAME, Path("/opt/airflow/dags/jsons") / _NAME,
                         _HERE / _NAME) if p.exists()), _HERE.parent / "dags" / "jsons" / _NAME)

G = "GYN-LAB-"
# sheet test no → the org 159 tests that ARE that test (by code; reviewed 2026-12-02 against the catalogue + orders)
TEST_PROCEDURES: dict[int, tuple[str, ...]] = {
    1: (G + "5", G + "78", G + "262"),                                   # TBC 3-part → FHG (3-part analyser), partner
    2: (G + "121", G + "126"),                                           # TBC 5-part → FHG Nairobi Hosp / Aga Khan
    3: (G + "88", G + "125", G + "147"),                                 # CRP
    4: (G + "61",),                                                      # ESR
    7: (G + "84",),                                                      # Anti-CCP
    8: (G + "13", G + "52", G + "130", G + "132"),                       # URINALYSIS → U/A, partner, baby, St Mary's
    10: (G + "148",),                                                    # C. difficile → stool Clostridium (Aga Khan)
    11: ("LAB-0158",),                                                   # Troponin I
    12: ("LAB-0383",),                                                   # Gonorrhea PCR → Gonorrhea NAAT
    13: (G + "206",),                                                    # Urea + creatinine (Aga Khan)
    14: (G + "6", G + "103", G + "112", G + "150", G + "192", G + "211", G + "304", G + "339"),  # urine m/c/s
    15: ("LAB-0384",),                                                   # Chlamydia PCR → Chlamydia NAAT
    16: (G + "29", G + "189", G + "146", G + "155", G + "361", G + "401", G + "405"),  # U/E/C → UECS (all)
    17: (G + "7", G + "154", G + "164", G + "283", G + "407"),           # LFTs
    18: (G + "106", G + "76", G + "92", G + "325", G + "392", G + "410", G + "77"),  # BILIRUBIN (send-outs)
    19: (G + "107", G + "228"),                                          # CREATININE
    20: (G + "398",),                                                    # ASOT
    21: (G + "167", G + "240"),                                          # TSH, spouse
    22: (G + "109",),                                                    # LIPID PROFILE
    23: (G + "133", G + "234"),                                          # TFTs
    24: (G + "331",),                                                    # ANA
    26: (G + "26", G + "287"),                                           # HBsAg rapid
    27: (G + "135", G + "136", G + "247"),                               # HCV rapid
    28: (G + "120", G + "131", G + "217"),                               # VITAMIN D
    29: (G + "129",),                                                    # FBS
    30: (G + "114",),                                                    # RF
    33: (G + "21",),                                                     # H. pylori antigen
    34: (G + "22",),                                                     # Salmonella antigen
    35: (G + "119",),                                                    # FOB
    36: (G + "56",),                                                     # Brucella antigen
    37: (G + "408",),                                                    # CEA
    38: (G + "318",),                                                    # CA 19-9
    39: (G + "15", G + "216"),                                           # VDRL, partner
    40: ("P24",),                                                        # P24
    41: (G + "70", G + "44", G + "170", G + "208", G + "396"),           # CALCIUM
    42: (G + "72", G + "209", G + "397"),                                # PHOSPHORUS
    43: (G + "16",),                                                     # B/S for MPS → MPS
    44: ("LAB-0108",),                                                   # MRDT → Malaria Rapid Test
    49: (G + "416",),                                                    # FERRITIN
    50: (G + "12", G + "42", G + "63", G + "151", G + "185"),            # RBS, inpatient, 2, baby, spouse
    51: (G + "102", G + "200", G + "417"),                               # VITAMIN B12
    52: (G + "124",),                                                    # MANTOUX
    58: (G + "60", G + "59", G + "205"),                                 # D-DIMER
    59: (G + "355",),                                                    # UACR
    60: (G + "100",),                                                    # URIC ACID
    61: (G + "9", G + "149", G + "190"),                                 # HbA1c, Aga Khan, spouse
    62: (G + "198",),                                                    # AMYLASE
    63: (G + "199",),                                                    # LIPASE
    67: (G + "81", G + "82", G + "47"),                                  # PT / INR / APTT → INR, phlebotomy, coag profile
    68: (G + "356", G + "418"),                                          # FOLATE
    71: (G + "378",),                                                    # cortisol (AM) → Cortisol Levels Metropolis
    72: ("LAB-0186",),                                                   # HBV viral load
    74: (G + "138", G + "137"),                                          # Hepatitis A IgM
    75: (G + "23", G + "127", G + "99"),                                 # BETA HCG
    76: (G + "183", G + "182"),                                          # TOXOPLASMA
    79: (G + "180", G + "371"),                                          # HSV-1
    80: (G + "181", G + "316"),                                          # HSV-2
    81: (G + "215", G + "239"),                                          # LDH
    83: (G + "389",),                                                    # ALDOLASE
    84: (G + "414",),                                                    # fasting insulin
    85: (G + "223", G + "395"),                                          # MAGNESIUM
    86: (G + "17", G + "335"),                                           # stool analysis → STOOL O/C
    88: (G + "360",),                                                    # blood culture & sensitivity
    90: (G + "39", G + "354", G + "28"),                                 # HVS m/c/s, Metropolis, HVS WET/GRAM STAIN
    92: (G + "388",),                                                    # ENA
    93: (G + "415",),                                                    # PCT
    94: ("LAB 0311",),                                                   # serum protein electrophoresis
    99: ("LAB-0356",),                                                   # PRO-BNP
    100: ("LAB-0187",),                                                  # sputum culture & sensitivity
    101: (G + "73", G + "274"),                                          # GENEXPERT
    102: ("LAB-0077",),                                                  # sputum Z-N → Sputum Examination, AFB
    103: (G + "301", G + "96"),                                          # GRAM STAIN → urethral swab, aspirate
    105: (G + "79", G + "123"),                                          # TESTOSTERONE
    107: (G + "214", G + "237"),                                         # AFP
    108: (G + "83", G + "419"),                                          # ESTRADIOL
    109: (G + "35",),                                                    # LH
    110: (G + "37", G + "36"),                                           # FSH (female), FSH (male)
    111: (G + "34", G + "104"),                                          # PROLACTIN
    112: (G + "341",),                                                   # SEMEN ANALYSIS → SEMENALYSIS GYNO
    115: ("LAB-0248",),                                                  # TIBC
    116: ("LAB-0014",),                                                  # SICKLING
    117: ("LAB-0203",),                                                  # anti-dsDNA
    119: ("LAB-0245",),                                                  # anticardiolipin
    120: ("LAB-0399",),                                                  # C4
    121: ("LAB-0398",),                                                  # C3
    122: (G + "259",),                                                   # GFR → eGFR
    123: (G + "111", G + "242"),                                         # PROGESTERONE
    125: (G + "364", G + "90"),                                          # urine toxicology → Toxicology, DRUG TEST
    128: (G + "110", G + "246", G + "128", G + "143", G + "179", G + "220", G + "222", G + "142", G + "101",
          G + "178", G + "221"),                                         # CA 125 (all labs)
    130: (G + "250",),                                                   # TPHA
    133: (G + "402",),                                                   # PBF → PBF Metropolis
    136: (G + "94", G + "394"),                                          # PSA
    137: (G + "168", G + "411"),                                         # AMH
    143: (G + "20", G + "115", G + "188", G + "62", G + "340", G + "157", G + "279", G + "327"),  # ABO & Rhesus
    153: (G + "230",),                                                   # DIRECT COOMBS (Nairobi Hosp)
    154: (G + "54", G + "235"),                                          # INDIRECT COOMBS → ICT Aga Khan / Metropolis
    157: (G + "210", G + "71", G + "169", G + "207"),                    # ALP
    158: (G + "531",),                                                   # OGTT
    163: ("LAB-0144",),                                                  # HIV viral load
    169: (G + "390",),                                                   # CSF cell count
    172: (G + "140", G + "233", G + "311", G + "373", G + "372"),        # pus / wound swab m/c/s
    178: (G + "358",),                                                   # COVID-19 PCR → Metropolis
    180: (G + "27",),                                                    # URINE PDT
}
# a second format of a test already in this list, that Gyno has no own test for: not made into another new test
SKIP = {89: 88, 95: 94, 96: 82, 98: 97, 113: 112, 114: 66, 118: 117, 132: 57, 138: 140, 155: 24, 159: 147, 165: 146,
        168: 167, 171: 170, 173: 73, 176: 142, 179: 148, 181: 67}

RETIRED_KEY, RETIRED_CODE = "lab-templates-2026-12-02", "GYN-RETIRED-LABTPL-20261202"
RETIRED_NAME = "Retired: lab template lines replaced 2026-12-02"
RETIRED_NOTE = "Holds the template lines / reference ranges replaced by the 2026-12-02 lab template sheet."
NEW_CODE = "GYN-LT"
LAB_CODE = G + "5"                     # FHG — its category is the lab category

# a sheet parameter that is a current parameter of the same test under another name (keys: skey of both)
SAME_PARAM = {
    "lym": "lymphocytes#", "lym%": "lymphocytes%", "mid": "monocytes#", "mid%": "monocytes%",
    "gra": "granulocytes#", "gra%": "granulocytes%", "plt": "platelets", "hgb": "hgb",
    "colour": "color", "specificgravity": "sg", "proteins": "protein", "nitrites": "nitrite", "yeastcells": "yeast",
    "renalepithelialcells": "epithelialcells", "creatinine": "serumcreatinine",
    "bloodsugar0hrfasting": "fbs", "bloodsugar1hr": "1hpostpradialglucose", "bloodsugar2hr": "2hpostpradialglucose",
}
SELECT = re.compile(r"^\s*(negative|positive|sensitive|intermediate|resistant|reactive|non-reactive)\b", re.I)


def skey(s) -> str:
    return re.sub(r"[^a-z0-9%#]", "", str(s or "").lower())


def load_tests(path: Path = DATA) -> list[dict]:
    tests = json.loads(path.read_text(encoding="utf-8"))["tests"]
    for t in tests:
        t["params"] = [p for p in t["params"] if p.get("name")]
    return [t for t in tests if t["params"]]


def options(param: dict) -> list[str] | None:
    """'Negative / Positive' → ['Negative', 'Positive'] when it is the result (no numeric range beside it)."""
    o = param.get("options")
    if not o or parse_range(param.get("range")).get("type") == "range" or not SELECT.match(o):
        return None
    return [x.strip() for x in o.split("/") if x.strip()]


def result_type(param: dict) -> str:
    if options(param):
        return "select"
    return "number" if parse_range(param.get("range")).get("type") == "range" or param.get("unit") else "text"


def subprocedure_payload(uid: str, procedure: int, parent: int | None, param: dict | None, independent: bool) -> dict:
    d = {"uuid": uid, "procedure": procedure, "parent": parent, "lab_result_options": "[]", "lab_default": "1",
         "lab_ordered_independently": 1 if independent else 0, "lab_multiple_orders_allowed": 0}
    if param:
        d["lab_result_type"] = result_type(param)
        if options(param):
            d["lab_result_options"] = json.dumps(options(param))
        if param.get("unit"):
            d["units"] = param["unit"]
    return d


# ── the step ────────────────────────────────────────────────────────────────────────────────────────────────────
def lab_templates(run, gid) -> dict:
    """Run on gyno_to_v3.Run (`run.c` = V3 client, `run.post`, `run.update`, `run.dry_run`); `gid` its uuid function."""
    run.only_missing = False            # template rows are upserted by uuid: a re-run must update, not skip
    c, res, why = run.c, {}, Counter()
    tests = load_tests()
    live = lambda rows: [r for r in rows if not r.get("deleted_at")]
    procs = live(c.read_all("evaluation", "procedures", workers=8))
    by_code, by_id = {}, {p["id"]: p for p in procs}
    for p in procs:
        by_code.setdefault(p.get("code"), p)
    lab_cat = (by_code.get(LAB_CODE) or {}).get("category")
    if not lab_cat:
        raise RuntimeError(f"{LAB_CODE} (FHG) not in V3: is this org 159?")

    # 1. which V3 test(s) each sheet test templates
    targets: dict[int, list[dict]] = {}
    new_panels, mapping = [], []
    for t in tests:
        if t["no"] in SKIP and t["no"] not in TEST_PROCEDURES:
            why["sheet test skipped (second format, no Gyno test)"] += 1
            mapping.append({"no": t["no"], "test": t["name"], "v3": [f"skipped: same test as sheet no {SKIP[t['no']]}"]})
            continue
        codes = TEST_PROCEDURES.get(t["no"], ())
        found = [by_code[cd] for cd in codes if cd in by_code]
        missing = [cd for cd in codes if cd not in by_code]
        if missing:
            why["mapped test not in V3"] += len(missing)
            log.warning("sheet test %s %s: %s not in V3", t["no"], t["name"], missing)
        why["sheet test → Gyno test(s)" if found else "sheet test → new test"] += 1
        if not found:
            new_panels.append(procedure_payload(gid("lab_tpl_test", t["no"]), f"{NEW_CODE}{t['no']:03d}", t["name"],
                                                lab_cat, text_of(t)))
        targets[t["no"]] = found
        mapping.append({"no": t["no"], "test": t["name"], "params": len(t["params"]),
                        "v3": [f"{p.get('code')} {p.get('name')}" for p in found] or [f"new {NEW_CODE}{t['no']:03d}"]})
    tests = [t for t in tests if t["no"] in targets]
    panel_ids = {p["id"] for ps in targets.values() for p in ps}

    # current lines of the tests being templated: a sheet parameter that is one of them keeps that sub-test
    lines_now = [r for r in live(c.read_all("evaluation", "template_labs", workers=4))]
    current = {}                                                   # (panel id, skey of sub-test name) → sub-test id
    line_of = {}                                                   # (panel id, sub-test id) → its line's uuid
    for r in lines_now:
        if r.get("procedure_id") in panel_ids and r.get("subtest_id") != r.get("procedure_id"):
            current[(r["procedure_id"], skey((by_id.get(r["subtest_id"]) or {}).get("name")))] = r["subtest_id"]
        if r.get("procedure_id") in panel_ids and r.get("uuid"):
            line_of.setdefault((r["procedure_id"], r.get("subtest_id")), str(r["uuid"]).lower())

    def kept_subtest(pid: int, param: dict) -> int | None:
        k = skey(param["name"])
        return current.get((pid, k)) or current.get((pid, SAME_PARAM.get(k, "\0")))

    # the parameters of multi-parameter tests are procedures of their own (unless every panel keeps its own)
    params = []
    for t in tests:
        if len(t["params"]) < 2:
            continue
        for k, p in enumerate(t["params"], 1):
            if targets[t["no"]] and all(kept_subtest(pn["id"], p) for pn in targets[t["no"]]):
                continue
            params.append(procedure_payload(gid("lab_tpl_param", f"{t['no']}:{k}"), f"{NEW_CODE}{t['no']:03d}-{k:02d}",
                                            p["name"], lab_cat))
    res["procedures"] = dict(run.post("evaluation", "procedures", new_panels + params))
    ids = run.ids_by_uuid("evaluation", "procedures")
    if run.dry_run:                     # nothing was created: stand-in ids so the rest can be counted
        fake = iter(range(-1, -10**6, -1))
        ids = {**{p["uuid"]: next(fake) for p in new_panels + params}, **ids}
    for t in tests:
        if not targets[t["no"]]:
            targets[t["no"]] = [{"id": ids[gid("lab_tpl_test", t["no"])], "code": f"{NEW_CODE}{t['no']:03d}",
                                 "name": t["name"]}]
    panel_ids = {p["id"] for ps in targets.values() for p in ps}

    # 2. sub-tests, template lines, reference ranges
    groups = [g for g in live(c.read_all("evaluation", "age_groups")) if g.get("is_active", True)]
    all_ages = next((g["id"] for g in sorted(groups, key=lambda g: g["id"])
                     if str(g.get("group")).lower() == "both" and float(g.get("lower_value") or 0) <= 0
                     and float(g.get("upper_value") or 0) >= 36500), None)
    param_ids = {ids.get(gid("lab_tpl_param", f"{t['no']}:{k}")) for t in tests for k in range(1, len(t["params"]) + 1)}
    subs_have = {}
    for s in c.read_all("evaluation", "subprocedures", workers=8):
        if s.get("procedure") in panel_ids | param_ids:
            subs_have.setdefault(s["procedure"], s)
    subs, lines, ranges, kept = [], [], [], Counter()
    sub_done = set()
    for t in tests:
        multi = len(t["params"]) > 1
        for panel in targets[t["no"]]:
            pid = panel["id"]
            if pid not in sub_done:
                subs.append(subprocedure_payload(gid("lab_tpl_sub", f"panel:{pid}"), pid, pid if multi else None,
                                                 None if multi else t["params"][0], True))
                sub_done.add(pid)
            for k, p in enumerate(t["params"], 1):
                st = pid
                if multi:
                    st = kept_subtest(pid, p)
                    if st:
                        kept["parameters kept (already on the test)"] += 1
                    else:
                        st = ids.get(gid("lab_tpl_param", f"{t['no']}:{k}"))
                        if st not in sub_done:
                            subs.append(subprocedure_payload(gid("lab_tpl_sub", f"param:{t['no']}:{k}"), st, pid, p,
                                                             False))
                            sub_done.add(st)
                # a parameter the test already has keeps its line row (updated in place: past results may point at it)
                own = line_of.pop((pid, st), None) if st else None
                lines.append(line_payload(own or gid("lab_tpl_line", f"{pid}:{k}"), pid, st, k, p))
                rp = range_payload(gid("lab_tpl_range", f"{pid}:{k}"), pid, st, p, all_ages)
                if rp:
                    ranges.append(rp)
    # a test / parameter that already has a subprocedures row keeps it, updated in place (one row per procedure)
    ours = {s["uuid"] for s in subs}
    subs_new = [s for s in subs if not (subs_have.get(s["procedure"])
                                        and str(subs_have[s["procedure"]].get("uuid")).lower() not in ours)]
    subs_upd = [(subs_have[s["procedure"]]["id"], {k: v for k, v in s.items() if k != "uuid" and v is not None})
                for s in subs if s not in subs_new]
    res["subprocedures"] = dict(run.post("evaluation", "subprocedures", subs_new))
    res["subprocedures_updated"] = _update(run, "evaluation", "subprocedures", subs_upd)
    res["template_labs"] = dict(run.post("evaluation", "template_labs", lines))
    res["bio_reference_ranges"] = dict(run.post("evaluation", "bio_reference_ranges", ranges))

    # 3. what this replaces: every other line / range on the templated tests, moved onto one inactive test
    run.post("evaluation", "procedures", [{**procedure_payload(gid("lab_tpl_retired", RETIRED_KEY), RETIRED_CODE,
                                                               RETIRED_NAME, lab_cat, RETIRED_NOTE), "active": 0}])
    retired = run.ids_by_uuid("evaluation", "procedures").get(gid("lab_tpl_retired", RETIRED_KEY))
    if retired is None and run.dry_run:
        retired = -1
    keep_lines, keep_ranges = {r["uuid"] for r in lines}, {r["uuid"] for r in ranges}
    old_lines = [r for r in lines_now if str(r.get("uuid")).lower() not in keep_lines
                 and r.get("procedure_id") in panel_ids and r.get("procedure_id") != retired]
    old_ranges = [r for r in live(c.read_all("evaluation", "bio_reference_ranges", workers=4))
                  if str(r.get("uuid")).lower() not in keep_ranges and r.get("parent_procedure_id") != retired
                  and (r.get("parent_procedure_id") in panel_ids or r.get("procedure_id") in panel_ids)]
    replaced = Counter(r["procedure_id"] for r in old_lines)
    res["replaced_templates"] = [{"code": (by_id.get(pid) or {}).get("code"), "name": (by_id.get(pid) or {}).get("name"),
                                  "old_lines": n} for pid, n in replaced.most_common()]
    res["retired_test"] = retired
    res["template_labs_retired"] = _update(run, "evaluation", "template_labs",
                                           [(r["id"], {"procedure_id": retired, "subtest_id": retired}) for r in old_lines])
    res["bio_reference_ranges_retired"] = _update(run, "evaluation", "bio_reference_ranges",
                                                  [(r["id"], {"procedure_id": retired, "parent_procedure_id": retired})
                                                   for r in old_ranges])
    res["retired_from"] = {"template_labs": {r["id"]: [r.get("procedure_id"), r.get("subtest_id")] for r in old_lines},
                           "bio_reference_ranges": {r["id"]: [r.get("procedure_id"), r.get("parent_procedure_id")]
                                                    for r in old_ranges}}
    res["mapping"] = mapping
    res["all_ages_group"] = all_ages
    return {**why, **kept, "sheet tests": len(load_tests()), "templated V3 tests": len(panel_ids),
            "template lines": len(lines), "reference ranges": len(ranges), **res}


def _update(run, svc: str, alias: str, items: list[tuple[int, dict]]) -> dict:
    if not items:
        return {}
    if run.dry_run:
        return {"would_update": len(items)}
    return dict(run.update(svc, alias, items))


# ── the sheet → JSON ────────────────────────────────────────────────────────────────────────────────────────────
TEST_ROW = re.compile(r"^(\d+)\.\s+(.+)$")
HEADING = re.compile(r"^(macroscopy|microscopy|chemistry|culture$|susceptibility|sensitivity|antibiotic|physical|"
                     r"biochemical|cytology|differential|serology|wet preparation|motility|count & morphology)", re.I)


def convert(xlsx: str, out: Path = DATA) -> dict:
    """The lab's sheet → tests: 'N. NAME' rows start a test, 'Sample: … | Method: …' describe it, then parameter
    rows (name, result, units, reference range, possible results). A bare row followed by the parameters it heads
    ('Microscopy', 'Prothrombin Time' → 'Prothrombin Time (PT)', 'APTT' → 'APTT' with values) is a section heading;
    long free-text rows (Grading: …) are the test's note."""
    import openpyxl
    ws = openpyxl.load_workbook(xlsx, data_only=True)["Lab tests"]
    rows = [[("" if v is None else str(v).strip()) for v in r][:5] for r in ws.iter_rows(values_only=True)]
    rows = [r + [""] * (5 - len(r)) for r in rows]
    tests, cur = [], None
    for i, (name, result, unit, rng, opts) in enumerate(rows):
        if not any((name, result, unit, rng, opts)):
            continue
        m = TEST_ROW.match(name)
        if m and not any((result, unit, rng, opts)):
            cur = {"no": int(m.group(1)), "name": m.group(2).strip(), "sample": None, "method": None, "params": [],
                   "note": None}
            tests.append(cur)
            group = None
            continue
        if cur is None or name.lower().startswith("subtest / parameter"):
            continue
        if re.match(r"^(sample|method)\s*:", name, re.I):
            for part in re.split(r"\s+\|\s+", name):
                k, _, v = part.partition(":")
                if k.strip().lower() in ("sample", "method"):
                    cur[k.strip().lower()] = v.strip() or None
            continue
        bare = not any((result, unit, rng, opts))
        nxt = next((r for r in rows[i + 1:] if any(r)), None)
        nxt_name = "" if nxt is None or TEST_ROW.match(nxt[0]) else nxt[0].lower()
        if bare and (len(name) > 70 or re.match(r"^(grading|note|interpretation|key)\b", name, re.I)):
            cur["note"] = ((cur["note"] + "\n") if cur["note"] else "") + name
            continue
        if bare and nxt_name and (HEADING.match(name) or (nxt_name.startswith(name.lower()) and nxt_name != name.lower())
                                  or (nxt_name == name.lower() and (any(nxt[1:]) or name.lower() == "gram stain"))):
            group = name
            continue
        cur["params"].append({"name": name, "group": group, "unit": unit or None, "range": rng or None,
                              "options": opts or None})
    data = {"source": f"{Path(xlsx).name}, sheet 'Lab tests' (Gyno Solutions)", "tests": tests}
    Path(out).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return data


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "convert":
        d = convert(sys.argv[2])
        print(len(d["tests"]), "tests,", sum(len(t["params"]) for t in d["tests"]), "parameters →", DATA)
    else:
        print("usage: python gyno_lab_templates.py convert <GYNO_SOLUTIONS_LAB_TESTS.xlsx>")
