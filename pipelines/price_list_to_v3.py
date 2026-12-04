"""
price_list_to_v3.py — a hospital's procedure & service price list (spreadsheet) → V3 procedures + facility prices,
through the model gateway.

First use: Trans Marigold Hospital, production org 87 / facility 85 (target transmarigold_prod), from
"TMH procedure & servive list.xlsx" (sheet MASTER: #, Other Service, Department, Bill TERM, INCOME CATEGORY, Cash,
INSURANCE), converted to dags/jsons/price_lists/transmarigold_prod.json.

The org already holds a template catalogue (~14k procedures) plus most of this list from an earlier import
(2026-09-29), mostly with the insurance price missing. So the sheet is reconciled, not bulk-loaded:
  * each sheet row is matched to an existing org procedure by name (case / punctuation / "&amp;" ignored). When
    several rows or procedures share a name (ELBOW at 200 and at 1500), a procedure already carrying the row's cash
    price wins, then any priced one, then an unpriced one; each procedure is used once.
  * matched → its facility price is set to the sheet's cash / insurance price (only those two columns are sent; the
    old values go in the run report). Nothing else on the procedure changes.
  * unmatched → a new procedure (code <PREFIX>-<row #>, the sheet's department → the org's own category; a name
    another row or procedure already has gets " (<department>)" appended) + its price.
  * a sheet price of 0 / 0 means "not fixed" (implants, surgeon's fee): an existing non-zero price is kept, otherwise
    the price is posted as 0 with variable_pricing on.
New rows carry stable uuid5s of target + row #, so a re-run finds and updates them instead of duplicating.

    python price_list_to_v3.py convert "TMH procedure & servive list.xlsx" --target transmarigold_prod
    python price_list_to_v3.py load --target transmarigold_prod --dry-run      # plan only, posts nothing
    python price_list_to_v3.py load --target transmarigold_prod --limit 3      # canary: 3 changes per kind
    python price_list_to_v3.py load --target transmarigold_prod
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import re
import sys
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

log = logging.getLogger("price_list_to_v3")

_HERE = Path(__file__).resolve().parent
# dags/jsons is where the repo keeps tracked data (pipelines/ ignores *.json); in Airflow it is /opt/airflow/dags/jsons
DATA_DIRS = (_HERE.parent / "dags" / "jsons" / "price_lists", Path("/opt/airflow/dags/jsons/price_lists"))
NS = uuid.UUID("5d3c1b0e-6a51-4f3e-9b8e-2f1f0b7c9a11")

# target → what its price list needs; the V3 login is AFYA_<TARGET>_* / Airflow connection afya_v3_<target>
TARGETS = {
    "transmarigold_prod": {"code_prefix": "TMH", "label": "Trans Marigold Hospital price list (2026-11)"},
    # Fairview Medical Centre & Maternity, production org 154 / facility 152 — "FAIRVIEW SERVICES.xlsx" (sheet Services:
    # Code, Name, Description, Rate, ItemCategory, Department, NHIF, Corporate), 2026-11-27. User: Rate = cash,
    # Corporate = insurance (every insurer without its own card), NHIF = the SHA company price; load the values as is.
    "fairview_prod": {"code_prefix": "FMC", "label": "Fairview Medical Centre services (2026-11-27)",
                      "format": "services", "sheet": "Services", "sha_company": r"\bsha\b|social health",
                      # sheet Department → org 154 procedure category (by name) for NEW procedures; the vote over
                      # matched procedures put Maternity under OCCUPATIONAL THERAPY (dry run 2026-11-27)
                      "department_category": {
                          "administration": "Administration", "barium examination": "Radiology", "clinical": "Clinic",
                          "consultation": "Consultation", "consultation inpatient": "Consultation",
                          "consultation outpatient": "Consultation", "dental": "Dental", "inpatient": "Inpatient",
                          "laboratory": "Lab", "maternity": "MATERNITY", "nursing procedures": "Nursing",
                          "outpatient department": "OPD", "radiology": "Radiology", "theatre": "Theatre",
                          "ultra sound": "UltraSound", "x ray services": "X-RAY"}},
    # Chacawest Healthcare, production org 131 / facility 129 — "Dental services Chaca.xlsx" (sheet Dental: Intervention
    # Name, Cash, Insuarance, note), 2026-11-30. Rows 2-50 dental, 55-68 ultrasound. "Not Covered" insurance → 0, as the
    # team had already entered rows 2-9 by hand (2026-11-28). The same name twice with the same prices = one procedure.
    # "Ultrasound (Dopplers)" is on 3 rows at different prices: only row 55 (note "Both Unilateral and bilateral") is
    # loaded; rows 56 / 57 wait for the client to say which Doppler they are.
    "chacawest_prod": {"code_prefix": "CHW", "label": "Chacawest dental & ultrasound services (2026-11-30)",
                       "format": "simple", "sheet": "Dental",
                       "columns": {"name": "intervention name", "cash": "cash", "insurance": "insuarance", "note": ""},
                       "departments": [(2, 50, "Dental"), (55, 68, "Ultrasound")],
                       "skip_rows": {56: "Ultrasound (Dopplers) 2000/2500 — which Doppler? (client)",
                                     57: "Ultrasound (Dopplers) 4000/no insurance — which Doppler? (client)"},
                       "department_category": {"dental": "Dental", "ultrasound": "UltraSound"}},
    # Inaya Afia Nursing and Maternity Home, production org 374 / facility 385 (connection afya_v3_inaya_prod) —
    # "Inaya_Afia_Services_and_Procedures_2025.xlsx" (2 letterhead rows; header row 4: Item | Type | Cost per Unit
    # (printed) | Insurance (handwritten) | Notes), 2026-11-30. Prices are text: a label before "KSH" names a variant
    # ("Insertion KSH 1000" → "Catheterization – Insertion"), "Day KSH 100 / Night KSH 200" → two services, a range
    # ("KSH 1200-1500") → the lower number (the range kept in the description). Rows without a cash price (Dental,
    # Accommodation Fee: handwritten insurance only) are listed, not loaded. Type → category (org's own, else Others).
    "inaya_prod": {"code_prefix": "INA", "label": "Inaya Afia services & procedures 2025 (loaded 2026-11-30)",
                   "format": "variants",
                   "columns": {"name": "item", "type": "type", "cash": "cost per unit printed",
                               "insurance": "insurance handwritten", "note": "notes"},
                   "rename": {"removal": "Removal of Foreign Object", "enquiry": "Enquiry (Customer Care)"}},
    # Alpha Hill Medical Centre, production org 165 / facility 163 (connection afya_v3_alphahill_prod) —
    # "ALPHA HILL MEDICAL CENTRE PROCEDURES - SHIF.xlsx" (sheet Tariffs: Service Name, Department/Category, Price (KES),
    # Notes; the SHA contract 2024-2026 annex tariffs), 2026-12-01. User: the one price = SHA company price AND the
    # facility cash and insurance price. A row without a price ("Chemotherapy") and the source line are not loaded.
    "alphahill_prod": {"code_prefix": "AHM", "label": "Alpha Hill SHIF procedures tariff (2026-12-01)",
                       "format": "tariff", "sheet": "Tariffs", "sha_company": r"\bsha\b|social health",
                       "columns": {"name": "service name", "department": "department category", "price": "price kes",
                                   "note": "notes"}},
    # Mungoma Hospital, production org 2 / facility 2 (connection afya_v3_mungoma_prod), 2026-12-03 —
    # "data-export MUNGOMA HOSPITAL(33).xls" (old system service export: Name, Category, insurance Prices, Selling
    # Price; supersedes data-export (33).xls, same 326 names + the insurance column) and "Proposed Radiology
    # pricelist (1).xlsx" (section header rows ULTRASOUND / X-RAY / … then name + one price). Selling Price = cash,
    # insurance Prices = insurance; radiology: the price = cash, insurance = 1.4 × cash (the hospital's ratio on every
    # export row). A name on both lists → the radiology (proposed) price; a name twice on one list → first row.
    # Rows ≥ 10000 are radiology rows (10000 + spreadsheet row). JSON built by ~/.cache/ws-qa/mungoma/build.sh.
    "mungoma_prod": {"code_prefix": "MGH", "label": "Mungoma Hospital services & radiology price list (2026-12-03)",
                     "format": "prebuilt", "sha_company": r"\bsha\b|social health"},
    # St Oswald Medical Center, production org 386 / facility 397 (connection afya_v3_oswald_prod), 2026-12-04 —
    # 7 sheets (Consultation, Dental, imaging, lab test, physiotherapy, services lists updated, beds master): first
    # price = cash, "Credit rate" = insurance (cash when blank). A name repeated within a sheet with another
    # Description gets " (<Description>)"; rows without a price are not loaded; beds master → per ward type the
    # Room / Caretaker / Doctor / Nurse charges as services. Row key = sheet # × 1000 + spreadsheet row.
    # JSON built by ~/.cache/ws-qa/oswald/build.sh.
    "oswald_prod": {"code_prefix": "SOM", "label": "St Oswald Medical Center services (2026-12-04)",
                    "format": "prebuilt"},
}
# sheet department → org category name, used only when no matched row of that department shows the org's own choice
DEPARTMENT_CATEGORY = {
    "theatre": "Theatre", "radiology": "Radiology", "general opd": "OPD", "general in patient": "Inpatient",
    "dental": "Dental", "maternity": "MATERNITY", "lab": "Lab", "pharmacy": "Pharmacy", "nbu": "NBU UNIT",
    "orthopaedic": "ORTHOPAEDIC", "nutrition": "NUTRITION", "physiotherapy": "PHYSIOTHERAPY",
    "nursing station": "Nursing", "administration": "Others", "obstetrics and gynecology": "OBS/GYN",
}
FALLBACK_CATEGORY = "Others"


def key(v) -> str:
    return re.sub(r"[^a-z0-9]+", " ", html.unescape(str(v or "")).lower()).strip()


def clean(v) -> str:
    return re.sub(r"\s+", " ", html.unescape(str(v or ""))).strip()


def money(v) -> float:
    try:
        return round(float(v), 2)
    except (TypeError, ValueError):
        return 0.0


def gid(target: str, kind: str, k) -> str:
    return str(uuid.uuid5(NS, f"{target}|{kind}|{k}"))


def data_path(target: str) -> Path:
    for d in DATA_DIRS:
        if (d / f"{target}.json").exists():
            return d / f"{target}.json"
    return DATA_DIRS[0] / f"{target}.json"


# ── convert ──────────────────────────────────────────────────────────────────
_VARIANT = re.compile(r"(?P<label>[A-Za-z][A-Za-z .&/-]*?)?\s*(?:KSH|KES|Ksh|Kshs)\.?\s*(?P<a>\d[\d,]*)(?:\s*-\s*(?P<b>\d[\d,]*))?",
                      re.I)


def price_variants(text) -> list[tuple[str, float, str]]:
    """'Insertion KSH 1000' → [('Insertion', 1000, '')]; 'Day KSH 100 / Night KSH 200' → two;
    'KSH 1200-1500' → [('', 1200, 'range 1200-1500')]; a plain number → [('', n, '')]; no price → []."""
    if text is None or str(text).strip() == "":
        return []
    if isinstance(text, (int, float)):
        return [("", float(text), "")]
    s = str(text)
    out = []
    for m in _VARIANT.finditer(s):
        a = float(m.group("a").replace(",", ""))
        rng = f"range {m.group('a')}-{m.group('b')}" if m.group("b") else ""
        out.append(((m.group("label") or "").strip(" -/"), a, rng))
    if not out:
        m = re.search(r"\d[\d,]*(?:\.\d+)?", s)
        if m:
            out.append(("", float(m.group(0).replace(",", "")), ""))
    return out


def convert_variants(xlsx: str, target: str) -> Path:
    """Header row found by column name below a letterhead; each price variant is its own row (see the inaya_prod
    target). Row keys are <sheet row> * 10 + <variant no.>, stable across runs."""
    import openpyxl
    cfg = TARGETS[target]
    cols = cfg["columns"]
    ws = openpyxl.load_workbook(xlsx, data_only=True).worksheets[0]
    rows_in = list(ws.iter_rows(values_only=True))
    head_at = next((i for i, r in enumerate(rows_in[:40]) if cols["name"] in {key(v) for v in r}), None)
    if head_at is None:
        raise SystemExit(f"{xlsx}: no header row with a {cols['name']!r} column")
    head = [key(v) for v in rows_in[head_at]]
    col = {k: head.index(v) for k, v in cols.items() if v in head}
    rows, skipped, seen = [], [], {}
    for n, r in enumerate(rows_in[head_at + 1:], start=head_at + 2):
        r = list(r) + [None] * len(head)
        item = clean(r[col["name"]])
        if not item:
            continue
        typ = clean(r[col["type"]]) if "type" in col else ""
        base = cfg.get("rename", {}).get(key(item), item)
        variants = price_variants(r[col["cash"]])
        ins_all = price_variants(r[col["insurance"]]) if "insurance" in col else []
        ins = ins_all[0][1] if ins_all else None
        if not variants:
            skipped.append(f"row {n} {item}: no cash price (sheet insurance {clean(r[col['insurance']])!r})")
            continue
        for v, (label, cash, rng) in enumerate(variants, start=1):
            name = f"{base} – {label}" if label and key(label) not in key(base) else base
            k = key(name)
            if k in seen:
                skipped.append(f"row {n} {name}: same name as row {seen[k]} — loaded once")
                continue
            seen[k] = n
            note = "; ".join(x for x in (rng, clean(r[col["note"]]) if "note" in col else "",
                                         f"sheet: {clean(r[col['cash']])}") if x)
            rows.append({"row": n * 10 + v, "name": name, "department": typ or "Others", "bill_term": "",
                         "income_category": "", "cash": cash, "insurance": ins, "note": note})
    for s in skipped:
        log.warning("not loaded: %s", s)
    out = DATA_DIRS[0] / f"{target}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": Path(xlsx).name, "sheet": ws.title, "rows": rows, "not_loaded": skipped},
                              indent=1), encoding="utf-8")
    log.info("%d services → %s (%d not loaded)", len(rows), out, len(skipped))
    return out


def convert(xlsx: str, target: str, sheet: str = "MASTER") -> Path:
    import openpyxl
    if TARGETS[target].get("format") == "variants":
        return convert_variants(xlsx, target)
    sheet = TARGETS[target].get("sheet", sheet)
    ws = openpyxl.load_workbook(xlsx, data_only=True, read_only=True)[sheet]
    it = ws.iter_rows(values_only=True)
    head = [key(h) for h in next(it)]
    if TARGETS[target].get("format") == "simple":
        return convert_simple(xlsx, target, sheet, head, it)
    if TARGETS[target].get("format") == "services":
        return convert_services(xlsx, target, sheet, head, it)
    if TARGETS[target].get("format") == "tariff":
        return convert_tariff(xlsx, target, sheet, head, it)
    col ={k: head.index(k) for k in ("other service", "department", "bill term", "income category", "cash", "insurance")}
    rows = []
    for n, r in enumerate(it, start=2):
        name = clean(r[col["other service"]])
        if not name:
            continue
        rows.append({"row": int(r[0]) if isinstance(r[0], (int, float)) else n - 1, "name": name,
                     "department": clean(r[col["department"]]), "bill_term": clean(r[col["bill term"]]),
                     "income_category": clean(r[col["income category"]]),
                     "cash": money(r[col["cash"]]), "insurance": money(r[col["insurance"]])})
    out = DATA_DIRS[0] / f"{target}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": Path(xlsx).name, "sheet": sheet, "rows": rows}, indent=1), encoding="utf-8")
    log.info("%d rows → %s", len(rows), out)
    return out


def convert_simple(xlsx: str, target: str, sheet: str, head: list[str], it) -> Path:
    """name / cash / insurance columns, department by spreadsheet row block (Chacawest); the spreadsheet row number is
    the row key. "Not covered" (any text) → 0. A name repeated with the same prices is loaded once; with other prices
    the run stops (the target must skip one)."""
    cfg = TARGETS[target]
    cols = cfg["columns"]
    col = {k: head.index(v) for k, v in cols.items() if v}
    rows, seen, skipped = [], {}, []
    for n, r in enumerate(it, start=2):
        name = clean(r[col["name"]]) if r and len(r) > col["name"] else ""
        if not name:
            continue
        if n in cfg.get("skip_rows", {}):
            skipped.append(f"row {n} {name}: {cfg['skip_rows'][n]}")
            continue
        dep = next((d for a, b, d in cfg["departments"] if a <= n <= b), None)
        if not dep:
            raise SystemExit(f"{xlsx} row {n} {name!r}: outside every department block")
        cash, ins = money(r[col["cash"]]), money(r[col["insurance"]])
        k = key(name)
        if k in seen:
            if (seen[k]["cash"], seen[k]["insurance"]) != (cash, ins):
                raise SystemExit(f"{xlsx} row {n} {name!r}: same name as row {seen[k]['row']} with other prices")
            log.info("row %s %r: same as row %s — loaded once", n, name, seen[k]["row"])
            continue
        row = {"row": n, "name": name, "department": dep, "bill_term": "", "income_category": "",
               "cash": cash, "insurance": ins, "insurance_sheet": clean(r[col["insurance"]])}
        seen[k] = row
        rows.append(row)
    for s in skipped:
        log.warning("not loaded: %s", s)
    out = DATA_DIRS[0] / f"{target}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": Path(xlsx).name, "sheet": sheet, "rows": rows, "not_loaded": skipped},
                              indent=1), encoding="utf-8")
    log.info("%d rows → %s", len(rows), out)
    return out


def convert_tariff(xlsx: str, target: str, sheet: str, head: list[str], it) -> Path:
    """name / department / one price / notes (Alpha Hill SHIF tariff): the price is cash, insurance and SHA price
    alike; the spreadsheet row number is the row key. Rows without a numeric price are listed, not loaded."""
    cols = TARGETS[target]["columns"]
    col = {k: head.index(v) for k, v in cols.items()}
    rows, skipped = [], []
    for n, r in enumerate(it, start=2):
        name = clean(r[col["name"]]) if r else ""
        if not name:
            continue
        price = r[col["price"]]
        if not isinstance(price, (int, float)):
            skipped.append(f"row {n} {name[:80]}: no price")
            continue
        note = clean(r[col["note"]])
        rows.append({"row": n, "name": name, "department": clean(r[col["department"]]) or "Others",
                     "bill_term": note[:120], "income_category": "SHIF tariff", "cash": money(price),
                     "insurance": money(price), "sha": money(price)})
    for s in skipped:
        log.warning("not loaded: %s", s)
    out = DATA_DIRS[0] / f"{target}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": Path(xlsx).name, "sheet": sheet, "rows": rows, "not_loaded": skipped},
                              indent=1), encoding="utf-8")
    log.info("%d rows → %s (%d not loaded)", len(rows), out, len(skipped))
    return out


def convert_services(xlsx: str, target: str, sheet: str, head: list[str], it) -> Path:
    """Code, Name, Description, Rate, ItemCategory, Department, NHIF, Corporate (Fairview): the sheet's own item
    code is the row key (stable uuids, procedure code <PREFIX>-<code>); a Name of "-" takes the Description."""
    col = {k: head.index(k) for k in ("code", "name", "description", "rate", "itemcategory", "department", "nhif", "corporate")}
    rows, seen = [], set()
    for r in it:
        if not r or all(v in (None, "") for v in r):
            continue
        code = r[col["code"]]
        if not isinstance(code, (int, float)):
            raise SystemExit(f"{xlsx}: code {code!r} is not a number")
        code = int(code)
        if code in seen:
            raise SystemExit(f"{xlsx}: code {code} repeated")
        seen.add(code)
        name = clean(r[col["name"]])
        if name in ("", "-"):
            name = clean(r[col["description"]])
            log.info("code %s: no Name on the sheet → Description %r", code, name)
        if name in ("", "-"):
            raise SystemExit(f"{xlsx}: code {code} has neither a name nor a description")
        rows.append({"row": code, "name": name, "department": clean(r[col["department"]]), "bill_term": "",
                     "income_category": clean(r[col["itemcategory"]]), "cash": money(r[col["rate"]]),
                     "insurance": money(r[col["corporate"]]), "sha": money(r[col["nhif"]])})
    out = DATA_DIRS[0] / f"{target}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": Path(xlsx).name, "sheet": sheet, "rows": rows}, indent=1), encoding="utf-8")
    log.info("%d rows → %s", len(rows), out)
    return out


# ── load ─────────────────────────────────────────────────────────────────────
class Run:
    def __init__(self, target: str, dry_run: bool = False, limit: int = 0, workers: int = 8):
        try:                                        # Airflow: settings from the afya_v3_<target> connection
            from pipelines_common import use_pipelines_dir
            use_pipelines_dir([target])
        except (ImportError, RuntimeError):         # command line: pipelines/.env
            from dotenv import load_dotenv
            load_dotenv(_HERE / ".env", override=False)
            sys.path.insert(0, str(_HERE))
        from v3_to_v3_client import V3Client
        if target not in TARGETS:
            raise SystemExit(f"unknown target {target}; known: {list(TARGETS)}")
        self.target, self.dry_run, self.limit, self.workers = target, dry_run, limit, workers
        self.cfg = TARGETS[target]
        self.c = V3Client(target)
        self.c.send_facility_header = True          # prices land in this facility
        self.c.token()
        self.org, self.fac = self.c.organization_id, self.c.facility_id
        if not self.org or not self.fac:
            raise SystemExit(f"{target}: organization_id / facility_id not set")
        self.rows = json.loads(data_path(target).read_text(encoding="utf-8"))["rows"]
        log.info("%r: %d sheet rows", self.c, len(self.rows))

    def read(self):
        self.cats = [c for c in self.c.read_all("evaluation", "procedure_categories") if not c.get("deleted_at")]
        self.procs = [p for p in self.c.read_all("evaluation", "procedures", workers=8) if not p.get("deleted_at")]
        self.prices = {}
        for p in self.c.read_all("evaluation", "procedure_prices", workers=8):
            if p.get("facility_id") == self.fac and not p.get("deleted_at"):
                self.prices.setdefault(p["evaluation_procedure_id"], p)
        self.facility_name = next((f.get("name") for f in self.c.read_all("core", "facilities") if f.get("id") == self.fac), None)
        log.info("org %s: %d categories, %d procedures, %d prices at facility %s (%s)", self.org, len(self.cats),
                 len(self.procs), len(self.prices), self.fac, self.facility_name)

    # which existing procedure each sheet row is
    def match(self) -> dict[int, dict]:
        by_uuid = {str(p.get("uuid")).lower(): p for p in self.procs if p.get("uuid")}
        by_name = defaultdict(list)
        for p in self.procs:
            by_name[key(p["name"])].append(p)
        got, used = {}, set()
        for r in self.rows:                                   # a procedure this loader made on an earlier run
            p = by_uuid.get(gid(self.target, "procedure", r["row"]))
            if p:
                got[r["row"]] = p
                used.add(p["id"])

        def cash(p):
            pr = self.prices.get(p["id"])
            return money(pr["cash_charge"]) if pr else None

        passes = (lambda r, p: cash(p) == r["cash"] and cash(p) is not None,
                  lambda r, p: cash(p) is not None,
                  lambda r, p: True)
        for ok in passes:
            for r in self.rows:
                if r["row"] in got:
                    continue
                p = next((p for p in by_name.get(key(r["name"]), []) if p["id"] not in used and ok(r, p)), None)
                if p:
                    got[r["row"]] = p
                    used.add(p["id"])
        return got

    def categories(self, matched: dict[int, dict]) -> dict[str, int]:
        """sheet department → org category id: the category the org's own matched procedures of that department
        mostly sit in, else DEPARTMENT_CATEGORY by name, else FALLBACK_CATEGORY."""
        by_name = {key(c["name"]): c["id"] for c in self.cats}
        votes = defaultdict(Counter)
        for r in self.rows:
            p = matched.get(r["row"])
            if p and p.get("category"):
                votes[key(r["department"])][p["category"]] += 1
        out = {}
        fixed = self.cfg.get("department_category") or {}
        for d in sorted({key(r["department"]) for r in self.rows}):
            if d in fixed:                               # the target's own mapping wins
                if not by_name.get(key(fixed[d])):
                    raise SystemExit(f"department {d!r} → category {fixed[d]!r}: no such category in org {self.org}")
                out[d] = by_name[key(fixed[d])]
            elif votes.get(d):
                out[d] = votes[d].most_common(1)[0][0]
            elif by_name.get(d):                         # a category named like the department (Fairview: Dental)
                out[d] = by_name[d]
            else:
                mapped = DEPARTMENT_CATEGORY.get(d) or ("MCH Services" if d.startswith("mch") else FALLBACK_CATEGORY)
                out[d] = by_name.get(key(mapped)) or by_name.get(key(FALLBACK_CATEGORY))
        return out

    def plan(self) -> dict:
        self.read()
        matched = self.match()
        cat = self.categories(matched)
        cat_name = {c["id"]: c["name"] for c in self.cats}
        taken = Counter(key(p["name"]) for p in self.procs)
        sheet_names = Counter(key(r["name"]) for r in self.rows)
        new_procs, price_new, price_upd, kept, same, inactive = [], [], [], [], 0, []
        self.row_proc = {}                                     # sheet row → its procedure (new ones: no id yet)
        for r in self.rows:
            p = matched.get(r["row"])
            cash, ins = r["cash"], r["insurance"]
            variable = cash == 0 and ins == 0
            if p is None:
                name = r["name"]
                if taken[key(name)] or sheet_names[key(name)] > 1:
                    name = f"{name} ({r['department']})"
                    if taken[key(name)]:
                        name = f"{name} #{r['row']}"
                taken[key(name)] += 1
                p = {"uuid": gid(self.target, "procedure", r["row"]), "code": f"{self.cfg['code_prefix']}-{r['row']:03d}",
                     "name": name[:255], "category": cat[key(r["department"])], "active": 1,
                     "description": f"{self.cfg['label']}: {r['department']} · {r['bill_term']} · {r['income_category']}",
                     "_row": r["row"]}
                new_procs.append(p)
            elif not p.get("active", True):
                inactive.append({"row": r["row"], "id": p["id"], "name": p["name"]})
            self.row_proc[r["row"]] = p
            pr = self.prices.get(p.get("id")) if p.get("id") else None
            want = {"cash_charge": cash, "insurance_charge": ins}
            if variable:
                want["variable_pricing"] = 1
            if pr is None:
                price_new.append({"_row": r["row"], "_procedure_uuid": p["uuid"], "evaluation_procedure_id": p.get("id"),
                                  "uuid": gid(self.target, "price", f"{r['row']}|{self.fac}"), "facility_id": self.fac,
                                  "facility_name": self.facility_name, "charge_insurance": 0, "precharge": 0, "status": 1,
                                  **want})
                continue
            before = {"cash_charge": money(pr["cash_charge"]), "insurance_charge": money(pr["insurance_charge"])}
            if variable and (before["cash_charge"] or before["insurance_charge"]):
                kept.append({"row": r["row"], "name": r["name"], "procedure_id": p["id"], "v3": before})
                continue
            if before == {k: want[k] for k in before} and (not variable or pr.get("variable_pricing")):
                same += 1
                continue
            price_upd.append({"_row": r["row"], "id": pr["id"], "procedure_id": p["id"], "name": p["name"], "code": p.get("code"),
                              "before": before, "data": want})
        sha = self.plan_sha()
        return {"matched": len(matched), "new_procedures": new_procs, "price_inserts": price_new,
                "price_updates": price_upd, "kept_v3_price_sheet_has_none": kept, "unchanged": same,
                "matched_but_inactive": inactive, **sha,
                "department_category": {d: f"{cid} {cat_name.get(cid)}" for d, cid in cat.items()}}

    # ── SHA column → core company_pricing on the org's SHA company (the "Company Price" the app shows for SHA) ──
    def plan_sha(self) -> dict:
        rows = [r for r in self.rows if r.get("sha") is not None]
        if not rows or not self.cfg.get("sha_company"):
            return {}
        cos = [c for c in self.c.read_all("core", "insurance_companies") if not c.get("deleted_at")]
        sha = [c for c in cos if re.search(self.cfg["sha_company"], c.get("name") or "", re.I)]
        if len(sha) != 1:
            raise SystemExit(f"SHA company: expected exactly one insurance company matching "
                             f"{self.cfg['sha_company']!r} in org {self.org}, found {[(c['id'], c['name']) for c in sha]} "
                             f"(all: {[(c['id'], c['name']) for c in cos][:40]})")
        self.sha_co = sha[0]["id"]
        existing = {}
        for x in sorted(self.c.read_all("core", "company_pricing"), key=lambda x: x["id"]):
            if x.get("company_id") == self.sha_co and x.get("priceable_type") == "procedure" and not x.get("deleted_at"):
                existing.setdefault(x.get("priceable_id"), x)
        new, upd, same, zero = [], [], 0, []
        for r in rows:
            p = self.row_proc[r["row"]]
            if not r["sha"]:                                   # 0 on the sheet = no SHA price: nothing posted
                zero.append({"row": r["row"], "name": r["name"]})
                continue
            ex = existing.get(p.get("id")) if p.get("id") else None
            if ex:
                if money(ex.get("price")) == r["sha"] and ex.get("status") in ("active", None):
                    same += 1
                else:
                    upd.append({"_row": r["row"], "id": ex["id"], "name": p["name"], "before": money(ex.get("price")),
                                "data": {"price": r["sha"], "status": "active"}})
                continue
            new.append({"_row": r["row"], "_procedure_uuid": p["uuid"], "uuid": gid(self.target, "sha_price", r["row"]),
                        "company_id": self.sha_co, "priceable_type": "procedure", "priceable_id": p.get("id"),
                        "priceable_code": p.get("code"), "price": r["sha"], "requires_preauth": 0, "status": "active"})
        log.info("SHA company %s %s: %d new, %d updates, %d unchanged, %d rows with SHA 0 (not posted)",
                 self.sha_co, sha[0]["name"], len(new), len(upd), same, len(zero))
        return {"sha_company": f"{self.sha_co} {sha[0]['name']}", "sha_inserts": new, "sha_updates": upd,
                "sha_unchanged": same, "sha_zero_not_posted": zero}

    # ── posting ──
    def _ok(self, r) -> tuple[bool, str | None]:
        ok = r.ok and (r.json() if r.content else {}).get("success", True)
        return ok, None if ok else f"{r.status_code} {r.text[:300]}"

    def _many(self, items: list, fn) -> tuple[Counter, list]:
        if self.limit:
            items = items[:self.limit]
        res, fails = Counter(), []

        def one(x):
            try:
                ok, err = fn(x)
            except Exception as e:
                ok, err = False, f"{type(e).__name__}: {str(e)[:200]}"
            return x, ok, err
        with ThreadPoolExecutor(self.workers) as ex:
            for x, ok, err in ex.map(one, items):
                res["ok" if ok else "failed"] += 1
                if not ok:
                    fails.append({"row": x.get("_row"), "error": err})
                    log.error("row %s: %s", x.get("_row"), err)
        return res, fails

    def insert(self, alias: str, data: dict):
        return self._ok(self.c.insert("evaluation", alias, {k: v for k, v in data.items()
                                                            if not k.startswith("_") and v is not None}, match_on="uuid"))

    def update(self, alias: str, rid: int, data: dict):
        return self._ok(self.c.post("evaluation", {"action": "update", "model": alias, "destination_tenant_id": self.org,
                                                   "ids": [rid], "data": data}, timeout=120))

    def load(self) -> dict:
        plan = self.plan()
        summary = {k: (len(v) if isinstance(v, list) else v) for k, v in plan.items() if k != "department_category"}
        log.info("plan: %s", summary)
        log.info("department → category: %s", plan["department_category"])
        out = {"target": self.target, "org": self.org, "facility": self.fac, "dry_run": self.dry_run, "limit": self.limit,
               "plan": summary, "detail": plan}
        if self.dry_run:
            for k in ("new_procedures", "price_inserts", "price_updates"):
                for x in plan[k][:3]:
                    log.info("  dry-run %s: %s", k, json.dumps(x, default=str)[:600])
            return out
        res, fails = self._many(plan["new_procedures"], lambda p: self.insert("procedures", p))
        out["procedures"] = dict(res)
        if plan["new_procedures"]:
            ids = {str(p.get("uuid")).lower(): p["id"] for p in self.c.read_all("evaluation", "procedures", workers=8)
                   if p.get("uuid")}
            for pr in plan["price_inserts"]:
                pr["evaluation_procedure_id"] = pr["evaluation_procedure_id"] or ids.get(pr["_procedure_uuid"])
        missing = [pr for pr in plan["price_inserts"] if not pr["evaluation_procedure_id"]]
        if missing and not self.limit:
            fails += [{"row": pr["_row"], "error": "procedure not created"} for pr in missing]
        ins = [pr for pr in plan["price_inserts"] if pr["evaluation_procedure_id"]]
        res, f2 = self._many(ins, lambda pr: self.insert("procedure_prices", pr))
        out["price_inserts"] = dict(res)
        res, f3 = self._many(plan["price_updates"], lambda u: self.update("procedure_prices", u["id"], u["data"]))
        out["price_updates"] = dict(res)
        f4 = []
        if "sha_inserts" in plan:
            if plan["new_procedures"]:
                for x in plan["sha_inserts"]:
                    x["priceable_id"] = x["priceable_id"] or ids.get(x["_procedure_uuid"])
            sha_new = [x for x in plan["sha_inserts"] if x["priceable_id"]]
            if len(sha_new) < len(plan["sha_inserts"]) and not self.limit:
                f4 += [{"row": x["_row"], "error": "SHA price: procedure not created"}
                       for x in plan["sha_inserts"] if not x["priceable_id"]]
            core = lambda d: self._ok(self.c.insert("core", "company_pricing",
                                                    {k: v for k, v in d.items() if not k.startswith("_") and v is not None},
                                                    match_on="uuid"))
            res, f = self._many(sha_new, core)
            out["sha_inserts"], f4 = dict(res), f4 + f
            res, f = self._many(plan["sha_updates"], lambda u: self._ok(self.c.post(
                "core", {"action": "update", "model": "company_pricing", "destination_tenant_id": self.org,
                         "ids": [u["id"]], "data": u["data"]}, timeout=120)))
            out["sha_updates"], f4 = dict(res), f4 + f
        out["failures"] = fails + f2 + f3 + f4
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="spreadsheet → dags/jsons/price_lists/<target>.json")
    c.add_argument("xlsx")
    c.add_argument("--target", required=True, choices=list(TARGETS))
    c.add_argument("--sheet", default="MASTER")
    lo = sub.add_parser("load", help="reconcile the price list into V3")
    lo.add_argument("--target", required=True, choices=list(TARGETS))
    lo.add_argument("--dry-run", action="store_true")
    lo.add_argument("--limit", type=int, default=0, help="at most N changes of each kind (canary)")
    lo.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.cmd == "convert":
        convert(a.xlsx, a.target, a.sheet)
        return
    report = Run(a.target, a.dry_run, a.limit, a.workers).load()
    out = _HERE / "output" / "price_list_to_v3"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.target}-{time.strftime('%Y%m%d_%H%M%S')}{'-dry' if a.dry_run else ''}.json"
    path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    log.info("result: %s", {k: report.get(k) for k in ("plan", "procedures", "price_inserts", "price_updates")})
    log.info("report: %s", path)
    sys.exit(1 if report.get("failures") else 0)


if __name__ == "__main__":
    main()
