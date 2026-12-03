"""
rate_cards_to_v3.py — a hospital's per-payer rate cards (Cash, SHA, each insurer) + its insurer/scheme list + item
cost prices → V3, through the model gateway.

First use: Kerugoya Medical Centre, production org 357 / facility 367 (target kerugoya_prod), from kerugoya.zip
(2026-11-24): "KMC - <payer> Rates.xls[x]" (sheets Lab / Radiology / Procedure Rates: Item Code, Category, Item Name,
Charges), "KMC_Insurance & Schemes.xlsx" (Insurance, Scheme, Code), "KMC - Pharmacy Rates.xls" (Item Name, Fixed
Price) and "KMC Item Cost Price.xlsx" (ItemName, CostPrice). `convert` turns them into
dags/jsons/rate_cards/<target>.json; Airflow only reads that file.

The org was seeded (2026-10/11) from the hospital's own catalogue, so this reconciles rather than bulk-loads:

  procedures      each sheet item → the org procedure with its item code (else same name; else a new procedure with
                  the sheet's code, in the V3 category the org's matched items of that sheet category mostly use).
                  Facility price: cash_charge = the Cash card, insurance_charge = the "Other Insurance" card (the
                  price every insurer without a card of its own pays). A missing card price never blanks a V3 price.
  schemes         each sheet scheme → core insurance_schemes under its insurer's existing V3 company (COMPANIES);
                  a scheme already in V3 (SCHEME_ALIAS, or same code / name under that company) is reused, not copied.
  scheme_pricing  each payer with its own card (PAYER_INSURERS) → core scheme_pricing on every scheme of that
                  insurer, for the items whose card price differs from the default insurance price.
  product_prices  facility products (matched by name) get the cost sheet's cost_price and the pharmacy sheet's
                  selling_price where they differ. Products are not created here.

Every new row carries a stable uuid5 (target + kind + sheet key), so a re-run finds and updates it instead of
duplicating. The V3 gateway has no delete: check the dry run before posting.

    python rate_cards_to_v3.py convert <folder of the xls files> --target kerugoya_prod
    python rate_cards_to_v3.py load --target kerugoya_prod --dry-run
    python rate_cards_to_v3.py load --target kerugoya_prod --limit 3          # canary: 3 changes per kind
    python rate_cards_to_v3.py load --target kerugoya_prod [--steps procedures schemes ...]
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

log = logging.getLogger("rate_cards_to_v3")

_HERE = Path(__file__).resolve().parent
DATA_DIRS = (_HERE.parent / "dags" / "jsons" / "rate_cards", Path("/opt/airflow/dags/jsons/rate_cards"))
NS = uuid.UUID("0c1f6f0e-3b0a-4d55-9a3e-7c2b8e5d4a21")
STEPS = ["procedures", "schemes", "scheme_pricing", "product_prices", "inpatient_charges", "company_pricing", "verify",
         "sha_move", "copy_facility_prices", "catalog", "level3_scope", "deactivate_non_kmc"]
SHA_COMPANY = 2817

# Company price rules (user / KMC, 2026-11-25, level 3 Town Clinic): pre-negotiated cards for AAR, APA, Jubilee,
# Britam, Kenya Alliance (all lab + radiology + procedure rates); Pacis and Liaison negotiated PROCEDURES only (lab /
# radiology from the Other card); SHA its own card; EVERY other insurer = "KMC - Other Insurance Rates".
# rule: ("own", payer) = payer's card, Other card where the payer's card lacks the item
#       ("own_procedures", payer) = payer's card for Procedure Rates rows, Other card for everything else
#       ("card", payer) = that card only;   default = ("card", "Other")
COMPANY_RULES = {2818: ("own", "AAR"), 2824: ("own", "APA"), 2819: ("own", "Jubilee"), 2821: ("own", "Britam"),
                 2971: ("own", "Kenya Alliance"), 2962: ("own_procedures", "Pacis"),
                 2969: ("own_procedures", "Liaison"), 2817: ("card", "SHA")}
PRICED_SHEETS = {"Lab Rates", "Radiology Rates", "Procedure Rates", "Ward Charges"}


def company_price(rule, item):
    kind, payer = rule
    r = item["rates"]
    if kind == "own":
        return r.get(payer, r.get("Other"))
    if kind == "own_procedures":
        return r.get(payer, r.get("Other")) if item.get("sheet") == "Procedure Rates" else r.get("Other")
    return r.get(payer)

# Ward charges ("<payer> Bed Charges" sheets: one row per bed — Ward no., Type, Bed Name, Non Pharms(Meals Included),
# Bed Charges, Nursing Care, Daily Review). Loaded as inpatient charges (user, 2026-11-24): one procedure per ward
# (tier) × charge holds the payer prices like every other rate; an inpatient `charge` names it (V2 convention:
# associated_procedure = the procedure's name, type = how often). The ward number is the stable key across sheets.
WARDS = {1: "Female Ward", 2: "ICU Ward", 3: "Male Ward", 4: "Maternity Ward", 5: "New Born Unit Ward",
         6: "Pediatric Ward", 7: "Private Ward", 8: "Renal Ward", 10: "HDU Ward"}
SPLIT_FROM = {1: 56, 3: 56}          # Female / Male beds 56-65 are a cheaper tier on every card
PER_BED = {2}                        # ICU: each of the 3 beds has its own prices (Other: 20,000 / 45,000 / 80,000)
WARD_PARTS = {"non pharms meals included": ("MEALS", "Non-Pharms (Meals Included)"), "bed charges": ("BED", "Bed Charges"),
              "nursing care": ("NURSING", "Nursing Care"), "daily review": ("REVIEW", "Daily Review"),
              "daily mo review": ("REVIEW", "Daily Review")}

# target → what its rate cards need; the V3 login is AFYA_<TARGET>_* / Airflow connection afya_v3_<target>
TARGETS = {
    "kerugoya_prod": {
        "label": "Kerugoya Medical Centre rate cards (2026-11)",
        "default_payer": "Other",          # the card insurance_charge holds
        # sheet insurer → existing V3 core insurance_companies id (org 357, checked 2026-11-24)
        "companies": {
            "AAR INSURANCE COMPANY LIMITED": 2818, "APA INSURANCE COMPANY LTD": 2824, "CYKA MANPOWER LTD": 2953,
            "FIRST ASSURANCE COMPANY LTD": 2954, "GA INSURANCE COMPANY LTD": 2957, "HERITAGE INSURANCE": 2959,
            "JUBILEE INSURANCE COMPANY LIMITED": 2819, "KENGEN": 2960, "KENYA POWER AND LIGHTING COMPANY": 2967,
            "KENYAN ALLIANCE": 2971, "LASER INSURANCE BROKERS": 2970, "LIAISON INSURANCE": 2969,
            "MADISON INSURANCE": 2822, "MINET INSURANCE LTD": 2966, "NIS RETIREES": 2965, "NSSF": 2964,
            "PACIS INSURANCE": 2962, "MUA KENYA": 2961, "SANLAM INSURANCE": 2958, "TAKAFUL INSURANCE": 2956,
            "OLD MUTUAL GENERAL INSURANCE": 2955, "CIC INSURANCE": 2820, "KMC CREDIT NOTE": 2976,
            "KENBRIGHT HEALTHCARE ADMINISTRATORS LTD": 2975, "ZHONGHAO OVERSEAS CONSTRUCTION ENG CO LTD": 2974,
            "CAREPAY": 2973, "SHA-SHIF": 2817, "SHA-PHC": 2817, "SHA-POMSF": 2817, "KCB BANCASSURANCE": 2972,
            "MTIBA-JUBILEE": 2968, "EQUITY GENERAL INSURANCE KENYA": 2963, "BRITAM INSURANCE": 2821,
        },
        # sheet scheme code → scheme already in V3 (SHA's SHIF and POMSF schemes are in use there)
        "scheme_alias": {"02-1100-451": 28938, "02-1100-468": 33078},
        # rate card → the sheet insurers whose schemes it prices (MTIBA-JUBILEE: own company, default card)
        "payer_insurers": {
            "AAR": ["AAR INSURANCE COMPANY LIMITED"], "APA": ["APA INSURANCE COMPANY LTD"],
            "Britam": ["BRITAM INSURANCE"], "Jubilee": ["JUBILEE INSURANCE COMPANY LIMITED"],
            "Kenya Alliance": ["KENYAN ALLIANCE"], "Liaison": ["LIAISON INSURANCE"], "Pacis": ["PACIS INSURANCE"],
            "SHA": ["SHA-SHIF", "SHA-PHC", "SHA-POMSF"],
        },
        # payers whose WHOLE card is written as scheme prices (not only where it differs from the default), on the sheet's
        # schemes AND every other V3 scheme of these companies (SHA's template schemes Standard / Enhanced / UHC too):
        # Dennis (2026-11-24) found SHA rates not matching where the system fell back to the default price
        "full_card_payers": {"SHA": [2817]},
        "fallback_category": "Others",
        # sheet category → V3 category name, where the vote of matched items is wrong (COVID PCR voted "MRI")
        "category_override": {"molecular biology": "Lab", "histo pathology": "Lab", "histopathology": "Lab",
                              "ward charges": "Inpatient"},
        "skip_names": {"test"},            # placeholder rows LAB001 / LAB002
    },
}
# Kerugoya Town Clinic (facility 368) mirrors Kerugoya Medical Centre (user, 2026-11-24): the same facility prices.
# Only the procedures step — schemes / scheme prices are org-wide and already loaded by kerugoya_prod (a run here
# would make duplicate schemes under this target's uuids).
TARGETS["kerugoya_town_prod"] = {**TARGETS["kerugoya_prod"], "data_target": "kerugoya_prod",
                                 "only_steps": ["procedures", "inpatient_charges", "company_pricing", "verify", "sha_move",
                                                "copy_facility_prices", "catalog"],
                                 # KMC team 2026-11-25: insurers (SHA included) are priced through their companies;
                                 # the facility's DEFAULT insurance column stays 0
                                 "no_default_insurance": True,
                                 # KMC team 2026-11-25: the procedures THEY created were priced under level 5 (367)
                                 # only → copy each 367 price the Town Clinic lacks (cash as-is; insurance → SHA)
                                 "copy_prices_from_facility": 367,
                                 # KMC 2026-12-02: level 3 has NO dialysis, radiology, oncology, theatre or inpatient
                                 # (patients are referred to level 5) → those prices are switched off at level 3
                                 "exclude_groups": ["dialysis", "radiology", "oncology", "theatre", "inpatient"],
                                 "label": "Kerugoya Town Clinic prices (mirror of Kerugoya Medical Centre, 2026-11)"}
TARGETS["kerugoya_town_prod"]["only_steps"] += ["level3_scope", "deactivate_non_kmc"]
# KMC 2026-12-02: level 5 rates must be the same as level 3's (all fixes since 11-24: split codes, lab cash from SHA,
# default insurance 0 with SHA under its company, team-entered prices) — and level 5 keeps every service group
TARGETS["kerugoya_prod"].update({"no_default_insurance": True, "copy_prices_from_facility": 368,
                                 "copy_overwrite_cash": True})

# service groups a facility may not offer — by the sheet line (category / name) or the V3 category
GROUP_RULES = {
    "radiology": {"sheets": {"Radiology Rates"}, "v3_cats": {"Radiology", "X-RAY", "CT-SCAN", "UltraSound", "MRI"}},
    "dialysis": {"words": ("DIALYSIS",), "cats": {"DIALYSIS"}, "v3_cats": {"Dialysis"}},
    "oncology": {"words": ("CHEMO", "ONCOLOG"), "v3_cats": {"CANCER CENTRE"}},
    "theatre": {"cats": {"GENERAL SURGERY", "ORTHOPEDIC SURGERY", "NEUROSURGERY", "OBSGYN SURGERY", "UROLOGY SURGERY",
                         "ENT SURGERY", "OPTHAMOLOGY SURGERY", "MAXILLOFACIAL SURGERY", "THEATRE CHARGES"},
                "v3_cats": {"Theatre", "MAIN THEATRE", "EYE THEATRE", "GENERAL SURGERY", "ORTHOPEDIC SURGERY",
                            "NEUROSURGERY"}},
    "inpatient": {"sheets": {"Ward Charges"}, "cats": {"ICU SERVICES"}, "words": ("INPATIENT", "IP SPECIALIST", "ICU "),
                  "v3_cats": {"Inpatient", "ICU", "BED GEN", "Admission"}},
}


def service_groups(item=None, v3_cat=None, name=""):
    out = set()
    for g, r in GROUP_RULES.items():
        if item and (item.get("sheet") in r.get("sheets", ()) or key(item.get("category")).upper() in
                     {key(c).upper() for c in r.get("cats", ())}):
            out.add(g)
        if v3_cat and v3_cat in r.get("v3_cats", ()):
            out.add(g)
        nm = (item or {}).get("name") or name or ""
        if any(w in nm.upper() for w in r.get("words", ())):
            out.add(g)
    return out


def key(v) -> str:
    return re.sub(r"[^a-z0-9]+", " ", html.unescape(str(v or "")).lower()).strip()


def clean(v) -> str:
    s = "" if v is None else str(v)
    return "" if s.lower() == "nan" else re.sub(r"\s+", " ", html.unescape(s)).strip()


def money(v) -> float | None:
    """sheet price → float; '800/HR' → 800; blanks, text and negatives (package credits) → None"""
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)", clean(v).replace(",", ""))
    if not m:
        return None
    x = round(float(m.group(1)), 2)
    return x if x >= 0 else None


def is_duplicate(err) -> bool:
    """a V3 refusal because the row already exists (unique key): a warning, not a failure — nothing was written"""
    e = str(err or "")
    return "Duplicate entry" in e or "UniqueConstraintViolation" in e or "1062" in e and "23000" in e


def num(v) -> float:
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
def _frames(path: Path):
    import pandas as pd
    for sheet, df in pd.read_excel(path, sheet_name=None, header=None, dtype=object).items():
        df = df.dropna(how="all")
        if df.empty:
            continue
        head = next((i for i in df.index if {"item name", "itemname", "item", "bed name", "insurance"}
                     & {clean(x).lower() for x in df.loc[i]}), None)
        if head is None:
            continue
        cols = [clean(c).lower() for c in df.loc[head]]
        body = df.loc[df.index > head]
        yield sheet, [dict(zip(cols, r)) for r in body.itertuples(index=False, name=None)]


def ward_items(beds: dict[str, list[dict]]) -> tuple[list[dict], list[dict]]:
    """bed rows per payer → one item per ward (tier) × charge, each payer's price = the one most of the tier's beds
    carry; beds priced otherwise are returned as outliers (reported, not loaded)."""
    by = defaultdict(lambda: defaultdict(Counter))          # (code) → payer → Counter(price)
    meta, beds_of, outliers = {}, defaultdict(lambda: defaultdict(dict)), []
    for payer, rows in beds.items():
        for r in rows:
            try:
                w = int(float(r.get("ward")))
            except (TypeError, ValueError):
                continue
            if w not in WARDS:
                continue
            bed = clean(r.get("bed name"))
            n = int(re.sub(r"\D", "", bed) or 0)
            tier = "B" if w in SPLIT_FROM and n >= SPLIT_FROM[w] else (f"-{bed.upper()}" if w in PER_BED else "")
            for col, v in r.items():
                part = WARD_PARTS.get(key(col))
                price = money(v)
                if not part or price is None:
                    continue
                code = f"WRD-{w:02d}{tier}-{part[0]}"
                label = WARDS[w] + (f" (Beds {SPLIT_FROM[w]}-65)" if tier == "B" else f" (Bed {bed.upper()})" if tier else "")
                meta[code] = {"code": code, "name": f"{label} - {part[1]} (per day)", "category": "WARD CHARGES",
                              "sheet": "Ward Charges", "ward": WARDS[w], "part": part[0]}
                by[code][payer][price] += 1
                beds_of[code][payer][bed] = price
    items = []
    for code, m in sorted(meta.items()):
        rates = {}
        for payer, cnt in by[code].items():
            rates[payer] = cnt.most_common(1)[0][0]
            odd = {b: p for b, p in beds_of[code][payer].items() if p != rates[payer]}
            if odd:
                outliers.append({"code": code, "payer": payer, "tier_price": rates[payer], "beds": odd})
        items.append({**m, "rates": rates})
    return items, outliers


def build_items(raw: list[dict]) -> tuple[dict, list]:
    """One item per (code, service). The payer files reuse codes for DIFFERENT services (SER013 = AMBULANCE - SAGANA
    in every file but CKMB in SHA's; LAB018 = CORTISOL in Cash, ESTRADIOL elsewhere), so a code's lines are grouped by
    service — same sheet kind + same first word of the name (spelling variants like TOTAL BILIRUBIN / BILIRUBIN LEVEL
    differ in the first word only when they are really different, see the collision report). The main group keeps
    the code (the one the SHA card names for lab, the Cash card for procedures — KMC 2026-11-25); every other group
    becomes its own item "<code>~<WORD>" that is matched to a V3 procedure by NAME only."""
    from difflib import SequenceMatcher
    kind = lambda s: "Lab" if "Lab" in s else "Radiology" if "Radiology" in s else "Procedure"
    squash = lambda n: key(n).replace(" ", "")

    # same kind of sheet = the same service under another name (CENTRAL LINE INSERTION / CENTRAL VENOUS CATHETER,
    # REPAIR OF TORN TENDONS / TENDON REPAIR, TOTAL BILIRUBIN / BILIRUBIN LEVEL) — except these, which are not
    SAME_KIND_DIFFERENT = {"LAB018"}                  # CORTISOL in the Cash file, ESTRADIOL in every other

    def same_service(a, b, code=None):
        if code not in SAME_KIND_DIFFERENT:
            return True
        a, b = squash(a), squash(b)
        return a == b or a in b or b in a or SequenceMatcher(None, a, b).ratio() >= 0.6

    by_code = defaultdict(list)
    for e in raw:
        by_code[e["code"]].append(e)
    items, collisions = {}, []
    for code, es in by_code.items():
        groups = {}                                  # (kind, representative name) -> lines
        for e in sorted(es, key=lambda e: e["payer"] not in ("Cash", "SHA")):
            g = next((g for g in groups if g[0] == kind(e["sheet"]) and same_service(g[1], e["name"], code)), None)
            if g is None:
                g = (kind(e["sheet"]), e["name"])
                groups[g] = []
            groups[g].append(e)

        def rank(g):
            payers = {e["payer"] for e in groups[g]}
            return (g[0] == "Lab" and "SHA" in payers, "Cash" in payers, "SHA" in payers, len(payers))
        order = sorted(groups, key=rank, reverse=True)
        if len(order) > 1:
            collisions.append({"code": code, "groups": [{"service": groups[g][0]["name"],
                                                         "payers": sorted({e["payer"] for e in groups[g]})} for g in order]})
        for n, g in enumerate(order):
            es_g = groups[g]
            best = "SHA" if g[0] == "Lab" else "Cash"
            head = (next((e for e in es_g if e["payer"] == best), None)
                    or next((e for e in es_g if e["payer"] in ("Cash", "SHA")), None) or es_g[0])
            ic = code if n == 0 else f"{code}~{squash(g[1]).upper()[:12] or n}"
            it = {"code": ic, "name": head["name"], "category": head["category"], "sheet": head["sheet"], "rates": {}}
            if n:
                it["match_by_name"] = True
                it["source_code"] = code
            for e in es_g:
                if e["price"] is not None:
                    it["rates"][e["payer"]] = e["price"]
            items[ic] = it
    return items, collisions


def convert(folder: str, target: str) -> Path:
    folder = Path(folder)
    raw: list[dict] = []
    pharmacy, costs, schemes, sources = [], [], [], []
    beds: dict[str, list[dict]] = defaultdict(list)
    for f in sorted(folder.iterdir()):
        n = f.name
        if not f.suffix.lower().startswith(".xls"):
            continue
        sources.append(n)
        if n.startswith("KMC - ") and "Rates" in n and "Pharmacy" not in n:
            payer = re.sub(r"^KMC - | (Insurance )?(Procedure )?Rates.*$", "", n)
            for sheet, rows in _frames(f):
                for r in rows:
                    if "bed name" in r:          # bed charges → ward_items()
                        beds[payer].append(r)
                        continue
                    code, name = clean(r.get("item code")).upper(), clean(r.get("item name"))
                    if not code or not name:
                        continue
                    raw.append({"code": code, "payer": payer, "sheet": re.sub(r"^\S+ ", "", sheet), "name": name,
                                "category": clean(r.get("category")),
                                "price": money(r.get("charges") if "charges" in r else r.get("unit charges"))})
        elif "Pharmacy Rates" in n:
            for _, rows in _frames(f):
                pharmacy += [{"code": clean(r.get("item code")), "name": clean(r.get("item name")),
                              "price": money(r.get("fixed price"))} for r in rows if clean(r.get("item name"))]
        elif "Cost Price" in n and "Dental" not in n:
            for sheet, rows in _frames(f):
                costs += [{"code": clean(r.get("itemcode")), "name": clean(r.get("itemname")), "sheet": sheet,
                           "cost": money(r.get("costprice"))} for r in rows if clean(r.get("itemname"))]
        elif "Insurance & Schemes" in n:
            insurer = None
            for _, rows in _frames(f):
                for r in rows:
                    insurer = clean(r.get("insurance")) or insurer
                    if clean(r.get("scheme")):
                        schemes.append({"insurer": insurer, "name": clean(r.get("scheme")), "code": clean(r.get("code"))})
    items, collisions = build_items(raw)
    wards, outliers = ward_items(beds)
    out = DATA_DIRS[0] / f"{target}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"sources": sources, "items": sorted(items.values(), key=lambda x: x["code"]) + wards,
                               "code_collisions": collisions,
                               "ward_outliers": outliers, "schemes": schemes, "pharmacy": pharmacy, "costs": costs},
                              indent=1), encoding="utf-8")
    log.info("%d item codes name different services in different payer files → split (see code_collisions)",
             len(collisions))
    log.info("%d ward charge items (%d beds priced off their tier — see ward_outliers)", len(wards), len(outliers))
    log.info("%d items, %d schemes, %d pharmacy prices, %d cost prices → %s", len(items), len(schemes), len(pharmacy),
             len(costs), out)
    return out


# ── load ─────────────────────────────────────────────────────────────────────
class Run:
    def __init__(self, target: str, dry_run: bool = False, limit: int = 0, workers: int = 8, steps=None):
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
        self.steps = [s for s in STEPS if s in (steps or STEPS) and s in self.cfg.get("only_steps", STEPS)]
        self.c = V3Client(target)
        self.c.send_facility_header = True          # prices land in this facility
        self.c.token()
        self.org, self.fac = self.c.organization_id, self.c.facility_id
        if not self.org or not self.fac:
            raise SystemExit(f"{target}: organization_id / facility_id not set")
        self.data = json.loads(data_path(self.cfg.get("data_target", target)).read_text(encoding="utf-8"))
        skip = {key(s) for s in self.cfg.get("skip_names", ())}
        self.items = [i for i in self.data["items"] if key(i["name"]) not in skip and i["rates"]]
        log.info("%r: %d items, %d schemes, steps %s", self.c, len(self.items), len(self.data["schemes"]), self.steps)
        self.report: dict = {"target": target, "org": self.org, "facility": self.fac, "dry_run": dry_run,
                             "limit": limit, "steps": self.steps, "plan": {}, "result": {}, "failures": [],
                             "detail": {}}

    # ── posting ──
    def _ok(self, r) -> tuple[bool, str | None]:
        ok = r.ok and (r.json() if r.content else {}).get("success", True)
        return ok, None if ok else f"{r.status_code} {r.text[:300]}"

    def _many(self, kind: str, items: list, fn) -> None:
        if self.limit:
            items = items[:self.limit]
        res, done = Counter(), 0
        if self.dry_run:
            for x in items[:3]:
                log.info("  dry-run %s: %s", kind, json.dumps(x, default=str)[:600])
            return

        def one(x):
            try:
                ok, err = fn(x)
            except Exception as e:
                ok, err = False, f"{type(e).__name__}: {str(e)[:200]}"
            return x, ok, err
        with ThreadPoolExecutor(self.workers) as ex:
            for x, ok, err in ex.map(one, items):
                done += 1
                if ok:
                    res["ok"] += 1
                elif is_duplicate(err):              # V3 refused it as a duplicate: nothing written, run goes on
                    res["duplicate (skipped)"] += 1
                    self.report.setdefault("duplicates", []).append({"kind": kind, "key": x.get("_key"), "error": err[:200]})
                    log.warning("%s %s: duplicate, not written — %s", kind, x.get("_key"), err[:200])
                else:
                    res["failed"] += 1
                    self.report["failures"].append({"kind": kind, "key": x.get("_key"), "error": err})
                    log.error("%s %s: %s", kind, x.get("_key"), err)
                if done % 1000 == 0:
                    log.info("  %s: %d / %d posted (%s)", kind, done, len(items), dict(res))
        self.report["result"][kind] = dict(res)
        log.info("%s: %s", kind, dict(res))

    def insert(self, svc: str, alias: str, data: dict):
        return self._ok(self.c.insert(svc, alias, {k: v for k, v in data.items()
                                                   if not k.startswith("_") and v is not None}, match_on="uuid"))

    def update(self, svc: str, alias: str, rid: int, data: dict):
        return self._ok(self.c.post(svc, {"action": "update", "model": alias, "destination_tenant_id": self.org,
                                          "ids": [rid], "data": data}, timeout=120))

    def live(self, svc: str, alias: str, workers: int = 8) -> list[dict]:
        return [r for r in self.c.read_all(svc, alias, workers=workers) if not r.get("deleted_at")]

    # ── procedures + facility prices ──
    def read_procedures(self):
        self.cats = self.live("evaluation", "procedure_categories", 1)
        self.procs = self.live("evaluation", "procedures")
        self.prices = {}
        for p in self.live("evaluation", "procedure_prices"):
            if p.get("facility_id") == self.fac:
                self.prices.setdefault(p["evaluation_procedure_id"], p)
        log.info("org %s: %d categories, %d procedures, %d prices at facility %s", self.org, len(self.cats),
                 len(self.procs), len(self.prices), self.fac)

    def match(self) -> dict[str, dict]:
        by_uuid = {str(p.get("uuid")).lower(): p for p in self.procs if p.get("uuid")}
        by_code, by_name = defaultdict(list), defaultdict(list)
        # stable across steps: a code or name on several procedures always resolves to the oldest active one (a
        # "has a price here" preference flipped between tasks once prices were added — 2026-11-25)
        for p in sorted(self.procs, key=lambda p: (not p.get("active", True), p["id"])):
            if p.get("code"):
                by_code[clean(p["code"]).upper()].append(p)
            by_name[key(p["name"])].append(p)
        got, used, how = {}, set(), Counter()
        # a code the sheets reuse for two services: the V3 procedure holding that code keeps ITS service (the sheet
        # item whose name is closest to the procedure's current name), the other service goes by name / is created
        from difflib import SequenceMatcher
        squash = lambda n: key(n).replace(" ", "")
        family = defaultdict(list)
        for i in self.items:
            family[i.get("source_code") or i["code"]].append(i)
        code_owner = {}
        for code, its in family.items():
            if len(its) > 1 and by_code.get(code):
                pn = squash(by_code[code][0]["name"])
                best = max(its, key=lambda i: SequenceMatcher(None, pn, squash(i["name"])).ratio())
                code_owner[code] = best["code"]
        code_of = lambda i: (i.get("source_code") or i["code"])

        def by_code_for(i):
            c = code_of(i)
            if c in code_owner:
                return by_code.get(c, []) if code_owner[c] == i["code"] else []
            return [] if i.get("match_by_name") else by_code.get(i["code"], [])
        # procedures made by any target that shares this data (level 3 and level 5 runs) are the same procedures
        twins = [t for t, c in TARGETS.items() if c.get("data_target", t) == self.cfg.get("data_target", self.target)]
        twins = [self.target] + [t for t in twins if t != self.target]
        for kind, find in (("uuid", lambda i: [by_uuid.get(gid(t, "procedure", i["code"])) for t in twins]),
                           ("code", by_code_for),
                           ("name", lambda i: by_name.get(key(i["name"]), []))):
            for i in self.items:
                if i["code"] in got:
                    continue
                p = next((p for p in find(i) if p and p["id"] not in used), None)
                if p:
                    got[i["code"]], how[kind] = p, how[kind] + 1
                    used.add(p["id"])
        self.report["plan"]["procedures_matched_by"] = dict(how)
        return got

    def categories(self, matched: dict[str, dict]) -> dict[str, int]:
        """sheet category → the V3 category the org's matched items of that sheet category mostly sit in, else the
        same-named V3 category, else the fallback."""
        by_name = {key(c["name"]): c["id"] for c in self.cats}
        votes = defaultdict(Counter)
        for i in self.items:
            p = matched.get(i["code"])
            if p and p.get("category"):
                votes[key(i["category"])][p["category"]] += 1
        override = {key(k): by_name.get(key(v)) for k, v in self.cfg.get("category_override", {}).items()}
        out = {}
        for d in sorted({key(i["category"]) for i in self.items}):
            out[d] = (override.get(d) or votes[d].most_common(1)[0][0] if override.get(d) or votes.get(d) else
                      by_name.get(d) or by_name.get(key(self.cfg["fallback_category"])))
        return out

    def plan_procedures(self) -> dict:
        self.read_procedures()
        self.matched = matched = self.match()
        cat = self.categories(matched)
        cat_name = {c["id"]: c["name"] for c in self.cats}
        taken = Counter(key(p["name"]) for p in self.procs)
        dp = self.cfg["default_payer"]
        new_procs, price_new, price_upd, same, inactive, split_unmatched = [], [], [], 0, [], []
        codes_taken = {clean(p.get("code")).upper() for p in self.procs if p.get("code")}
        for i in self.items:
            rates = i["rates"]
            p = matched.get(i["code"])
            if p is None and i.get("match_by_name") and taken[key(i["name"])]:
                split_unmatched.append(f"{i['source_code']} {i['name']} (same name already in V3 — not duplicated)")
                continue
            if p is None and i.get("match_by_name"):  # a reused code's other service, not in V3 by name: a real
                split_unmatched.append(f"{i['source_code']} {i['name']}")  # service on the sheet → create it once
                suffix = {"Lab Rates": "L", "Radiology Rates": "R"}.get(i.get("sheet"), "P")
                name = i["name"] if not taken[key(i["name"])] else f"{i['name']} ({i['source_code']}-{suffix})"
                taken[key(name)] += 1
                new_code = f"{i['source_code']}-{suffix}"
                if new_code in codes_taken:
                    new_code = f"{new_code}{len([c for c in codes_taken if c.startswith(new_code)]) + 1}"
                codes_taken.add(new_code)
                p = {"uuid": gid(self.target, "procedure", i["code"]), "code": new_code,
                     "name": name[:255], "category": cat[key(i["category"])], "active": 1,
                     "description": f"{self.cfg['label']}: {i['sheet']} · {i['category']} (code {i['source_code']} "
                                    f"is reused in the sheets for another service)", "_key": i["code"]}
                new_procs.append(p)
            elif p is None:
                name = i["name"] if not taken[key(i["name"])] else f"{i['name']} ({i['code']})"
                taken[key(name)] += 1
                new_code = i["code"]
                if new_code in codes_taken:          # code held by the other service of a reused code
                    new_code = f"{i['code']}-{ {'Lab Rates': 'L', 'Radiology Rates': 'R'}.get(i.get('sheet'), 'P') }"
                codes_taken.add(new_code)
                p = {"uuid": gid(self.target, "procedure", i["code"]), "code": new_code, "name": name[:255],
                     "category": cat[key(i["category"])], "active": 1,
                     "description": f"{self.cfg['label']}: {i['sheet']} · {i['category']}", "_key": i["code"]}
                new_procs.append(p)
            elif not p.get("active", True):
                inactive.append({"code": i["code"], "id": p["id"], "name": p["name"]})
            pr = self.prices.get(p.get("id")) if p.get("id") else None
            want = {}
            if rates.get("Cash") is not None:
                want["cash_charge"] = rates["Cash"]
            elif i.get("sheet") == "Lab Rates" and rates.get("SHA") is not None:
                want["cash_charge"] = rates["SHA"]    # lab test not on the Cash card: KMC's lab list is the SHA card
            if self.cfg.get("no_default_insurance"):
                want["insurance_charge"] = 0.0
            elif rates.get(dp) is not None:
                want["insurance_charge"] = rates[dp]
            if pr is None and service_groups(i) & set(self.cfg.get("exclude_groups") or []):
                continue                              # a group this facility doesn't offer: no price here
            if pr is None:
                fill = rates.get("Cash", rates.get(dp, max(rates.values())))
                price_new.append({"_key": i["code"], "_procedure_uuid": p["uuid"], "evaluation_procedure_id": p.get("id"),
                                  "uuid": gid(self.target, "price", f"{i['code']}|{self.fac}"), "facility_id": self.fac,
                                  "cash_charge": want.get("cash_charge", fill),
                                  "insurance_charge": want.get("insurance_charge", fill),
                                  "charge_insurance": 1, "precharge": 0, "status": 1})
                continue
            before = {k: num(pr.get(k)) for k in want}
            if before == want:
                same += 1
                continue
            price_upd.append({"_key": i["code"], "id": pr["id"], "procedure_id": p["id"], "name": p["name"],
                              "before": before, "data": want})
        self.report["detail"].update(new_procedures=new_procs, price_inserts=price_new, price_updates=price_upd,
                                     matched_but_inactive=inactive,
                                     category_map={d: f"{c} {cat_name.get(c)}" for d, c in cat.items()})
        self.report["plan"].update(items=len(self.items), new_procedures=len(new_procs), price_inserts=len(price_new),
                                   price_updates=len(price_upd), prices_unchanged=same,
                                   matched_but_inactive=len(inactive), split_services_not_in_v3=len(split_unmatched))
        self.report["detail"]["split_services_not_in_v3"] = split_unmatched
        log.info("reused codes: other services with no same-named V3 procedure (not loaded): %s", split_unmatched)
        return {"new": new_procs, "ins": price_new, "upd": price_upd}

    def run_procedures(self):
        plan = self.plan_procedures()
        self._many("new_procedures", plan["new"], lambda p: self.insert("evaluation", "procedures", p))
        if plan["new"] and not self.dry_run:
            ids = {str(p.get("uuid")).lower(): p for p in self.live("evaluation", "procedures") if p.get("uuid")}
            for pr in plan["ins"]:
                pr["evaluation_procedure_id"] = pr["evaluation_procedure_id"] or (ids.get(pr["_procedure_uuid"]) or {}).get("id")
            for p in plan["new"]:                   # scheme pricing needs the new procedures too
                if ids.get(p["uuid"]):
                    self.matched[p["_key"]] = ids[p["uuid"]]
        ins = [pr for pr in plan["ins"] if pr["evaluation_procedure_id"] or self.dry_run]
        if not self.dry_run and not self.limit and len(ins) < len(plan["ins"]):
            self.report["failures"] += [{"kind": "price_inserts", "key": pr["_key"], "error": "procedure not created"}
                                        for pr in plan["ins"] if not pr["evaluation_procedure_id"]]
        self._many("price_inserts", ins, lambda pr: self.insert("evaluation", "procedure_prices", pr))
        self._many("price_updates", plan["upd"],
                   lambda u: self.update("evaluation", "procedure_prices", u["id"], u["data"]))

    # ── insurance schemes ──
    def run_schemes(self):
        companies = self.cfg["companies"]
        missing = sorted({s["insurer"] for s in self.data["schemes"]} - set(companies))
        if missing:
            raise SystemExit(f"insurers with no V3 company in TARGETS['{self.target}']['companies']: {missing}")
        have = self.live("core", "insurance_schemes", 1)
        live_cos = {c["id"] for c in self.live("core", "insurance_companies", 1)}
        gone = sorted({v for v in companies.values()} - live_cos)
        if gone:
            raise SystemExit(f"V3 companies {gone} no longer exist in org {self.org}")
        by_uuid = {str(s.get("uuid")).lower(): s for s in have if s.get("uuid")}
        by_id = {s["id"]: s for s in have}
        by_code = {clean(s.get("code")): s for s in have if s.get("code")}
        by_name = {(s.get("company_id"), key(s["name"])): s for s in have}
        self.scheme_ids, new, reused = {}, [], Counter()
        for s in self.data["schemes"]:
            co = companies[s["insurer"]]
            hit = (by_uuid.get(gid(self.target, "scheme", s["code"])) or by_id.get(self.cfg["scheme_alias"].get(s["code"]))
                   or by_code.get(s["code"]) or by_name.get((co, key(s["name"]))))
            if hit:
                self.scheme_ids[s["code"]] = hit["id"]
                reused["ours" if str(hit.get("uuid")).lower() == gid(self.target, "scheme", s["code"]) else "existing"] += 1
                continue
            new.append({"_key": s["code"], "uuid": gid(self.target, "scheme", s["code"]), "company_id": co,
                        "name": s["name"][:255], "code": s["code"], "status": "active",
                        "description": f"{self.cfg['label']}: {s['insurer']}"})
        self.report["plan"].update(schemes=len(self.data["schemes"]), schemes_new=len(new),
                                   schemes_found=dict(reused))
        self.report["detail"]["new_schemes"] = new
        if "schemes" in self.steps:
            self._many("schemes", new, lambda s: self.insert("core", "insurance_schemes", s))
            if new and not self.dry_run:
                ids = {str(s.get("uuid")).lower(): s["id"] for s in self.live("core", "insurance_schemes", 1)}
                for s in new:
                    if ids.get(s["uuid"]):
                        self.scheme_ids[s["_key"]] = ids[s["uuid"]]

    # ── per-scheme prices ──
    def run_scheme_pricing(self):
        if not hasattr(self, "matched"):
            self.read_procedures()
            self.matched = self.match()
        if not hasattr(self, "scheme_ids"):
            self.run_schemes()
        dp = self.cfg["default_payer"]
        existing = {}
        for r in self.live("core", "scheme_pricing"):
            existing.setdefault((r.get("scheme_id"), r.get("priceable_type"), r.get("priceable_id")), r)
        rows, upd, same, held, per_payer = [], [], 0, Counter(), Counter()
        full = self.cfg.get("full_card_payers", {})
        all_schemes = [s for s in self.live("core", "insurance_schemes", 1)]
        for payer, insurers in self.cfg["payer_insurers"].items():
            schemes = [s for s in self.data["schemes"] if s["insurer"] in insurers]
            if payer in full:                        # + every other V3 scheme of the payer's companies
                have = {self.scheme_ids.get(s["code"]) for s in schemes}
                for v in all_schemes:
                    if v.get("company_id") in full[payer] and v["id"] not in have:
                        code = f"V3-{v['id']}"
                        self.scheme_ids[code] = v["id"]
                        schemes.append({"insurer": f"company {v['company_id']}", "name": v["name"], "code": code})
            for i in self.items:
                price = i["rates"].get(payer)
                if price is None or (price == i["rates"].get(dp) and payer not in full):
                    continue
                p = self.matched.get(i["code"])
                for s in schemes:
                    sid = self.scheme_ids.get(s["code"])
                    if not p or not sid:
                        held["procedure" if not p else "scheme"] += 1
                        if not self.dry_run:
                            continue
                    pid = p.get("id") if p else None
                    std = i["rates"].get("Cash", i["rates"].get(dp, price))
                    data = {"scheme_id": sid, "priceable_type": "procedure", "priceable_id": pid,
                            "priceable_code": i["code"], "standard_price": std, "scheme_price": price,
                            "is_covered": 1, "status": "active"}
                    ex = existing.get((sid, "procedure", pid)) if sid and pid else None
                    if ex:
                        if num(ex.get("scheme_price")) == price and ex.get("is_covered") in (1, True):
                            same += 1
                        else:
                            upd.append({"_key": f"{s['code']}|{i['code']}", "id": ex["id"],
                                        "before": num(ex.get("scheme_price")),
                                        "data": {"scheme_price": price, "standard_price": std, "is_covered": 1}})
                        continue
                    per_payer[payer] += 1
                    rows.append({"_key": f"{s['code']}|{i['code']}", "uuid": gid(self.target, "scheme_price",
                                                                                 f"{s['code']}|{i['code']}"), **data})
        self.report["plan"].update(scheme_prices_new=len(rows), scheme_prices_new_by_payer=dict(per_payer),
                                   scheme_prices_update=len(upd), scheme_prices_unchanged=same,
                                   scheme_prices_held=dict(held))
        self.report["detail"]["scheme_price_updates"] = upd
        self._many("scheme_prices", rows, lambda r: self.insert("core", "scheme_pricing", r))
        self._many("scheme_price_updates", upd, lambda u: self.update("core", "scheme_pricing", u["id"], u["data"]))

    # ── facility product cost / selling prices ──
    def run_product_prices(self):
        prods = [p for p in self.live("inventory", "product") if p.get("facility_id") == self.fac]
        by_name = defaultdict(list)
        for p in prods:
            by_name[key(p.get("generic_name"))].append(p)
        cost = {key(c["name"]): c["cost"] for c in self.data["costs"] if c["cost"] is not None and c["sheet"] == "All Products"}
        for c in self.data["costs"]:              # the optical store's own sheet only fills gaps
            if c["cost"] is not None:
                cost.setdefault(key(c["name"]), c["cost"])
        sell = {key(x["name"]): x["price"] for x in self.data["pharmacy"] if x["price"] is not None}
        upd, same, unmatched = [], 0, 0
        for k, ps in by_name.items():
            want = {}
            if k in cost:
                want["cost_price"] = cost[k]
            if k in sell:
                want["selling_price"] = sell[k]
            if not want:
                unmatched += len(ps)
                continue
            for p in ps:
                before = {f: num(p.get(f)) for f in want}
                if before == want:
                    same += 1
                    continue
                upd.append({"_key": p["id"], "id": p["id"], "name": p.get("generic_name"), "before": before, "data": want})
        self.report["plan"].update(facility_products=len(prods), product_price_updates=len(upd),
                                   product_prices_unchanged=same, products_not_on_sheets=unmatched)
        self.report["detail"]["product_price_updates"] = upd
        self._many("product_price_updates", upd, lambda u: self.update("inventory", "product", u["id"], u["data"]))

    # ── ward charges → inpatient charges ──
    def run_inpatient_charges(self):
        """one inpatient charge per ward-charge procedure: name, cost = the cash price, type 'daily',
        associated_procedure = the procedure's name (V2/V3 convention). Payer prices live on the procedure."""
        if not hasattr(self, "matched"):
            self.read_procedures()
            self.matched = self.match()
        wards = [i for i in self.items if i.get("sheet") == "Ward Charges"]
        have = [c for c in self.c.read_all("inpatient", "charge")
                if not c.get("deleted_at") and c.get("organization_id") == self.org
                and c.get("facility_id") in (None, self.fac)]
        by_uuid = {str(c.get("uuid")).lower(): c for c in have if c.get("uuid")}
        by_name = {key(c.get("name")): c for c in have}
        new, upd, same, held = [], [], 0, []
        for i in wards:
            p = self.matched.get(i["code"])
            if not p or not p.get("id"):
                held.append(i["code"])
                if not self.dry_run:
                    continue
            r = i["rates"]
            cost = r.get("Cash", r.get(self.cfg["default_payer"], max(r.values())))
            name = (p or {}).get("name") or i["name"]
            data = {"name": name[:200], "cost": cost, "type": "daily", "post_on_admission": 0,
                    "associated_procedure": name[:200]}
            ex = by_uuid.get(gid(self.target, "charge", i["code"])) or by_name.get(key(name))
            if ex:
                if num(ex.get("cost")) == cost and ex.get("associated_procedure") == data["associated_procedure"] \
                        and ex.get("type") == "daily":
                    same += 1
                else:
                    upd.append({"_key": i["code"], "id": ex["id"], "before": {"cost": ex.get("cost")}, "data": data})
                continue
            new.append({"_key": i["code"], "uuid": gid(self.target, "charge", i["code"]), **data})
        self.report["plan"].update(inpatient_charges_new=len(new), inpatient_charges_update=len(upd),
                                   inpatient_charges_unchanged=same, inpatient_charges_held_no_procedure=len(held),
                                   ward_outliers=len(self.data.get("ward_outliers", [])))
        self.report["detail"].update(inpatient_charges_new=new, ward_outliers=self.data.get("ward_outliers", []))
        self._many("inpatient_charges", new, lambda c: self.insert("inpatient", "charge", c))
        self._many("inpatient_charge_updates", upd, lambda u: self.update("inpatient", "charge", u["id"], u["data"]))

    # ── insurer card → company price (the "Company Price" column of Procedures Pricing — <insurer>) ──
    def run_company_pricing(self):
        """core company_pricing: each insurer's WHOLE card on its V3 company (2026-11-25: the app's per-insurer
        pricing page reads company prices, not scheme prices, so the cards did not show). Org-wide (no facility)."""
        if not hasattr(self, "matched"):
            self.read_procedures()
            self.matched = self.match()
        uid_target = self.cfg.get("data_target", self.target)
        all_cos = [c for c in self.live("core", "insurance_companies", 1)]
        cos_name = {c["id"]: c["name"] for c in all_cos}
        proc_name = {p["id"]: f"{p.get('code')} {p.get('name')}" for p in self.procs}
        rules = {c["id"]: COMPANY_RULES.get(c["id"], ("card", "Other")) for c in all_cos}
        existing, dups = {}, []
        for r in sorted(self.live("core", "company_pricing", 1), key=lambda r: r["id"]):
            if r.get("priceable_type") != "procedure":
                continue
            k = (r.get("company_id"), r.get("priceable_id"))
            if k in existing:                        # a second row for the same insurer + procedure: switch it off
                if r.get("status") != "inactive":
                    dups.append({"_key": f"dup|{r['id']}", "id": r["id"], "data": {"status": "inactive"}})
                continue
            existing[k] = r
        new, upd, same, held, expected = [], [], 0, Counter(), set()
        sheet_pids = {p["id"] for k, p in self.matched.items() if p and p.get("id")
                      and any(i["code"] == k and i.get("sheet") in PRICED_SHEETS for i in self.items)}
        for co, rule in rules.items():
            for i in self.items:
                if i.get("sheet") not in PRICED_SHEETS:
                    continue
                price = company_price(rule, i)
                if price is None:
                    continue
                p = self.matched.get(i["code"])
                pid = (p or {}).get("id")
                if pid:
                    expected.add((co, pid))
                if not pid:
                    held[co] += 1
                    if not self.dry_run:
                        continue
                if True:
                    ex = existing.get((co, pid)) if pid else None
                    if ex:
                        if num(ex.get("price")) == price and ex.get("status") in ("active", None):
                            same += 1
                        else:
                            upd.append({"_key": f"{co}|{i['code']}", "id": ex["id"], "before": num(ex.get("price")),
                                        "data": {"price": price, "status": "active"}})
                        continue
                    new.append({"_key": f"{co}|{i['code']}", "uuid": gid(uid_target, "company_price", f"{co}|{i['code']}"),
                                "company_id": co, "priceable_type": "procedure", "priceable_id": pid,
                                "priceable_code": (p or {}).get("code") if i.get("match_by_name") else i["code"],
                                "price": price, "requires_preauth": 0, "status": "active"})
        # a sheet procedure's company price that its insurer's card no longer gives (a reused code's OTHER service
        # had been priced on it) → off
        # (SHA prices the team entered — moved from the default insurance column by sha_move — always stay)
        team_sha = {gid(uid_target, "sha_move", f"procedure|{pid}") for pid in sheet_pids}
        stale = [{"_key": f"stale|{r['id']}", "id": r["id"], "data": {"status": "inactive"},
                  "before": f"{cos_name.get(k[0], k[0])}: {proc_name.get(k[1], k[1])} {num(r.get('price'))}"}
                 for k, r in existing.items() if k[1] in sheet_pids and k[0] in rules and k not in expected
                 and r.get("status") != "inactive" and str(r.get("uuid")).lower() not in team_sha]
        self.report["detail"]["company_prices_stale_off"] = [s["before"] for s in stale]
        log.info("company prices switched off (no longer on the insurer's card for that service): %s",
                 json.dumps([s["before"] for s in stale][:300]))
        self._many("company_prices_stale_off", stale,
                   lambda u: self.update("core", "company_pricing", u["id"], u["data"]))
        self.report["plan"]["company_prices_stale_off"] = len(stale)
        self.report["plan"].update(company_prices_new=len(new), company_prices_update=len(upd),
                                   company_prices_unchanged=same, company_prices_held=dict(held),
                                   company_prices_duplicates_off=len(dups), companies=len(rules),
                                   company_prices_by_company=dict(Counter(x["company_id"] for x in new)))
        self.report["detail"]["company_price_updates"] = upd
        self._many("company_prices", new, lambda r: self.insert("core", "company_pricing", r))
        self._many("company_price_updates", upd, lambda u: self.update("core", "company_pricing", u["id"], u["data"]))
        self._many("company_price_duplicates_off", dups,
                   lambda u: self.update("core", "company_pricing", u["id"], u["data"]))

    # ── default insurance columns → SHA company prices, then cleared (KMC team, 2026-11-25) ──
    def run_sha_move(self):
        """The team had used the DEFAULT insurance columns (procedure insurance_charge, product insurance_price) as
        SHA rates; SHA now lives under the SHA company. Each default value becomes an SHA company price where SHA has
        none (a sheet's SHA rate already loaded always wins), and the default is set to 0 ONLY once that SHA price is
        confirmed in V3."""
        co, uid_t = SHA_COMPANY, self.cfg.get("data_target", self.target)
        proc_code = {p["id"]: p.get("code") for p in self.live("evaluation", "procedures")}
        prices = [p for p in self.c.read_all("evaluation", "procedure_prices", workers=8)
                  if p.get("facility_id") == self.fac and not p.get("deleted_at")]
        prods = [p for p in self.live("inventory", "product") if p.get("facility_id") == self.fac and p.get("is_active", True)]

        def sha_rows():
            return {(r.get("priceable_type"), r.get("priceable_id")) for r in self.live("core", "company_pricing", 1)
                    if r.get("company_id") == co and r.get("status") != "inactive"}
        have = sha_rows()
        new = []
        for p in prices:
            v, pid = num(p.get("insurance_charge")), p["evaluation_procedure_id"]
            if v and ("procedure", pid) not in have:
                have.add(("procedure", pid))
                new.append({"_key": f"proc|{pid}", "uuid": gid(uid_t, "sha_move", f"procedure|{pid}"), "company_id": co,
                            "priceable_type": "procedure", "priceable_id": pid, "priceable_code": proc_code.get(pid),
                            "price": v, "requires_preauth": 0, "status": "active"})
        for p in prods:
            v = num(p.get("insurance_price"))
            if v and ("product", p["id"]) not in have:
                have.add(("product", p["id"]))
                new.append({"_key": f"prod|{p['id']}", "uuid": gid(uid_t, "sha_move", f"product|{p['id']}"),
                            "company_id": co, "priceable_type": "product", "priceable_id": p["id"],
                            "priceable_code": p.get("code") or p.get("item_no"), "price": v, "requires_preauth": 0,
                            "status": "active"})
        clear_pr = [p for p in prices if num(p.get("insurance_charge"))]
        clear_pd = [p for p in prods if num(p.get("insurance_price"))]
        self.report["plan"].update(sha_prices_new=len(new), sha_new_procedures=sum(1 for x in new if x["_key"].startswith("proc")),
                                   sha_new_products=sum(1 for x in new if x["_key"].startswith("prod")),
                                   default_insurance_to_clear={"procedure_prices": len(clear_pr), "products": len(clear_pd)})
        self._many("sha_prices_new", new, lambda r: self.insert("core", "company_pricing", r))
        if self.dry_run:
            return
        confirmed = sha_rows()                       # clear a default only where SHA now has the price
        pr_ok = [p for p in clear_pr if ("procedure", p["evaluation_procedure_id"]) in confirmed]
        pd_ok = [p for p in clear_pd if ("product", p["id"]) in confirmed]
        held = (len(clear_pr) - len(pr_ok)) + (len(clear_pd) - len(pd_ok))
        if held:
            self.report["failures"].append({"kind": "sha_move", "key": "held",
                                            "error": f"{held} defaults NOT cleared — no SHA price confirmed"})
        self._many("default_insurance_cleared_procedures",
                   [{"_key": p["id"], "id": p["id"]} for p in pr_ok],
                   lambda u: self.update("evaluation", "procedure_prices", u["id"], {"insurance_charge": 0}))
        self._many("default_insurance_cleared_products",
                   [{"_key": p["id"], "id": p["id"]} for p in pd_ok],
                   lambda u: self.update("inventory", "product", u["id"], {"insurance_price": 0}))

    # ── level 3 doesn't offer some service groups: their prices (and ward charges) off at this facility ──
    def run_level3_scope(self):
        groups = set(self.cfg.get("exclude_groups") or [])
        if not groups:
            log.info("no exclude_groups for %s", self.target)
            return
        self.read_procedures()
        self.matched = matched = self.match()
        item_of = {p["id"]: i for i in self.items for p in [matched.get(i["code"])] if p and p.get("id")}
        cat_name = {c["id"]: c["name"] for c in self.cats}
        procs = {p["id"]: p for p in self.procs}
        rows = [p for p in self.c.read_all("evaluation", "procedure_prices", workers=8)
                if p.get("facility_id") == self.fac and not p.get("deleted_at") and p.get("status") not in (0, False)]
        off, by_group = [], Counter()
        for r in rows:
            pid = r["evaluation_procedure_id"]
            pr = procs.get(pid, {})
            g = service_groups(item_of.get(pid), cat_name.get(pr.get("category")), pr.get("name") or "") & groups
            if g:
                by_group[sorted(g)[0]] += 1
                off.append({"_key": pid, "id": r["id"], "name": f"{pr.get('code')} {pr.get('name')}", "group": sorted(g)[0]})
        charges = [c for c in self.c.read_all("inpatient", "charge") if not c.get("deleted_at")
                   and c.get("organization_id") == self.org and c.get("facility_id") == self.fac] if "inpatient" in groups else []
        self.report["plan"].update(level3_prices_off=len(off), level3_prices_off_by_group=dict(by_group),
                                   level3_inpatient_charges_off=len(charges))
        self.report["detail"]["level3_prices_off"] = [f"{x['group']}: {x['name']}" for x in off]
        log.info("level 3 prices switched off: %s", json.dumps([f"{x['group']}: {x['name']}" for x in off]))
        self._many("level3_prices_off", off, lambda u: self.update("evaluation", "procedure_prices", u["id"], {"status": 0}))
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        self._many("level3_inpatient_charges_off", [{"_key": c["id"], "id": c["id"]} for c in charges],
                   lambda u: self.update("inpatient", "charge", u["id"], {"deleted_at": stamp}))
        if charges and not self.dry_run:
            left = [c["id"] for c in self.c.read_all("inpatient", "charge") if not c.get("deleted_at")
                    and c.get("organization_id") == self.org and c.get("facility_id") == self.fac]
            if left:
                self.report["failures"].append({"kind": "level3_scope", "key": "charges",
                                                "error": f"{len(left)} inpatient charges at {self.fac} could not be removed"})

    # ── services that are not KMC's (another hospital's catalogue, unknown doctors) → inactive ──
    def run_deactivate_non_kmc(self):
        """keep: priced at either Kerugoya facility, on KMC's sheets, or with a lab result template; everything
        else active → active 0 (reversible)."""
        self.read_procedures()
        self.matched = matched = self.match()
        keep = {p["id"] for p in matched.values() if p and p.get("id")}
        for x in self.c.read_all("evaluation", "procedure_prices", workers=8):
            if not x.get("deleted_at") and x.get("facility_id") in (367, 368):
                keep.add(x["evaluation_procedure_id"])
        templated = set()
        for alias in ("template_labs", "procedure_templates", "subprocedures"):
            try:
                for t in self.c.read_all("evaluation", alias, workers=4):
                    if t.get("deleted_at"):
                        continue
                    for k in ("procedure_id", "procedure", "evaluation_procedure_id", "parent_procedure_id"):
                        if isinstance(t.get(k), int):
                            templated.add(t[k])
            except Exception as e:
                log.warning("could not read %s: %s", alias, str(e)[:120])
        keep |= templated
        cat_name = {c["id"]: c["name"] for c in self.cats}
        off = [p for p in self.procs if p.get("active", True) and p["id"] not in keep]
        self.report["plan"].update(non_kmc_services_off=len(off), kept_priced_or_sheet=len(keep - templated),
                                   kept_lab_template=len(templated), non_kmc_by_category=dict(
                                       Counter(cat_name.get(p.get("category"), p.get("category")) for p in off).most_common(15)))
        self.report["detail"]["non_kmc_sample"] = [f"{p.get('code')} {p.get('name')}" for p in off[:200]]
        self._many("non_kmc_services_off", [{"_key": p["id"], "id": p["id"]} for p in off],
                   lambda u: self.update("evaluation", "procedures", u["id"], {"active": 0}))

    # ── service list = the sheets: code, category, name (Cash card for procedures, SHA card for lab) ──
    def run_catalog(self):
        self.read_procedures()
        self.matched = matched = self.match()
        cat = self.categories(matched)
        cat_name = {c["id"]: c["name"] for c in self.cats}
        upd, same = [], 0
        for i in self.items:
            if i.get("sheet") not in PRICED_SHEETS or i.get("sheet") == "Ward Charges":
                continue
            p = matched.get(i["code"])
            if not p or not p.get("id"):
                continue
            want = {}
            if clean(p.get("name")) != i["name"][:255]:
                want["name"] = i["name"][:255]
            c = cat.get(key(i["category"]))
            if c and p.get("category") != c:
                want["category"] = c
            if not want:
                same += 1
                continue
            upd.append({"_key": i["code"], "id": p["id"], "before": {"name": p.get("name"),
                        "category": cat_name.get(p.get("category"), p.get("category"))},
                        "after": {"name": want.get("name", p.get("name")),
                                  "category": cat_name.get(want.get("category", p.get("category")))}, "data": want})
        self.report["plan"].update(catalog_updates=len(upd), catalog_unchanged=same,
                                   catalog_renamed=sum(1 for u in upd if "name" in u["data"]),
                                   catalog_recategorised=sum(1 for u in upd if "category" in u["data"]))
        self.report["detail"]["catalog_updates"] = upd
        for u in upd[:400]:
            log.info("catalog %s: %s → %s", u["_key"], u["before"], u["after"])
        self._many("catalog_updates", upd, lambda u: self.update("evaluation", "procedures", u["id"], u["data"]))

    # ── procedures priced only at another facility (the team's own, at level 5) → this facility ──
    def run_copy_facility_prices(self):
        src = self.cfg.get("copy_prices_from_facility")
        if not src:
            log.info("no copy_prices_from_facility for %s", self.target)
            return
        uid_t = self.cfg.get("data_target", self.target)
        # a procedure on the hospital's sheets is priced by the sheets (procedures step), never overwritten from the
        # other facility — TFTS / RBS / NG tube were, 2026-12-02
        self.read_procedures()
        sheet_pids = {p["id"] for p in self.match().values() if p and p.get("id")}
        procs = {p["id"]: p for p in self.live("evaluation", "procedures")}
        rows = [p for p in self.c.read_all("evaluation", "procedure_prices", workers=8) if not p.get("deleted_at")]
        mine = {}
        for p in rows:
            if p.get("facility_id") == self.fac:
                mine.setdefault(p["evaluation_procedure_id"], p)
        theirs = {}
        for p in sorted(rows, key=lambda p: p["id"]):
            if p.get("facility_id") == src:
                theirs.setdefault(p["evaluation_procedure_id"], p)
        sha = {r.get("priceable_id") for r in self.live("core", "company_pricing", 1)
               if r.get("company_id") == SHA_COMPANY and r.get("priceable_type") == "procedure" and r.get("status") != "inactive"}
        new, sha_new, differ, inactive, overwrite = [], [], [], 0, []
        for pid, s in theirs.items():
            pr = procs.get(pid)
            if not pr:
                continue
            if not pr.get("active", True):
                inactive += 1
            if pid in mine:
                m = mine[pid]
                if num(m.get("cash_charge")) != num(s.get("cash_charge")):
                    differ.append(f"{pr.get('code')} {pr.get('name')}: {src} cash {num(s.get('cash_charge'))} | "
                                  f"{self.fac} cash {num(m.get('cash_charge'))}")
                    if self.cfg.get("copy_overwrite_cash") and pid not in sheet_pids:   # same rates at both levels
                        overwrite.append({"_key": f"ow|{pid}", "id": m["id"], "data": {"cash_charge": num(s.get("cash_charge"))}})
                continue
            ins = num(s.get("insurance_charge"))
            new.append({"_key": pid, "uuid": gid(uid_t, "copied_price", f"{pid}|{self.fac}"),
                        "evaluation_procedure_id": pid, "facility_id": self.fac,
                        "cash_charge": num(s.get("cash_charge")),
                        "insurance_charge": 0.0 if self.cfg.get("no_default_insurance") else ins,
                        "charge_insurance": int(bool(s.get("charge_insurance"))), "precharge": int(bool(s.get("precharge"))),
                        "status": int(bool(s.get("status", 1))), "variable_pricing": int(bool(s.get("variable_pricing")))})
            if ins and self.cfg.get("no_default_insurance") and pid not in sha:
                sha.add(pid)
                sha_new.append({"_key": f"sha|{pid}", "uuid": gid(uid_t, "sha_move", f"procedure|{pid}"),
                                "company_id": SHA_COMPANY, "priceable_type": "procedure", "priceable_id": pid,
                                "priceable_code": pr.get("code"), "price": ins, "requires_preauth": 0, "status": "active"})
        self.report["plan"].update(copy_prices_source_facility=src, copy_prices_new=len(new),
                                   copy_prices_sha_new=len(sha_new), copy_prices_already_here=len(theirs) - len(new),
                                   copy_prices_cash_differs=len(differ), copy_prices_of_inactive_procedures=inactive)
        self.report["detail"]["copy_prices_cash_differs"] = differ
        log.info("procedures priced at both facilities with a different cash price (left as they are): %s",
                 json.dumps(differ, default=str))
        for x in new[:5]:
            log.info("  copy: %s %s cash %s", x["evaluation_procedure_id"],
                     procs.get(x["evaluation_procedure_id"], {}).get("name"), x["cash_charge"])
        self.report["plan"]["copy_prices_cash_overwritten"] = len(overwrite)
        self._many("copied_prices", new, lambda r: self.insert("evaluation", "procedure_prices", r))
        self._many("copied_prices_cash_overwritten", overwrite,
                   lambda u: self.update("evaluation", "procedure_prices", u["id"], u["data"]))
        self._many("copied_prices_sha", sha_new, lambda r: self.insert("core", "company_pricing", r))

    # ── read-only, record by record: facility prices + company prices vs the sheets ──
    def run_verify(self):
        self.read_procedures()
        self.matched = self.match()
        dp = self.cfg["default_payer"]
        all_rows = [p for p in self.c.read_all("evaluation", "procedure_prices", workers=8)
                    if p.get("facility_id") == self.fac and not p.get("deleted_at")]
        rows_by_proc = defaultdict(list)
        for p in all_rows:
            rows_by_proc[p["evaluation_procedure_id"]].append(p)
        fac_bad, fac_dup, fac_missing, fac_ok = [], [], [], 0
        for i in self.items:
            if i.get("sheet") not in PRICED_SHEETS:
                continue
            p = self.matched.get(i["code"])
            if not p:
                if not i.get("match_by_name"):        # split services absent from V3 are reported, not required
                    fac_missing.append(f"{i['code']} {i['name']}: no procedure")
                continue
            rs = rows_by_proc.get(p["id"], [])
            want_c = i["rates"].get("Cash")
            if want_c is None and i.get("sheet") == "Lab Rates":
                want_c = i["rates"].get("SHA")
            if not rs:
                if want_c is not None:
                    fac_missing.append(f"{i['code']} {i['name']}: no facility price")
                continue
            if len(rs) > 1:
                fac_dup.append(f"{i['code']} {i['name']}: {len(rs)} price rows")
            r0 = rs[0]
            want_i = 0.0 if self.cfg.get("no_default_insurance") else i["rates"].get(dp)
            bad = []
            if want_c is not None and num(r0.get("cash_charge")) != want_c:
                bad.append(f"cash {num(r0.get('cash_charge'))}≠{want_c}")
            if want_i is not None and num(r0.get("insurance_charge")) != want_i:
                bad.append(f"insurance {num(r0.get('insurance_charge'))}≠{want_i}")
            if bad:
                fac_bad.append(f"{i['code']} {i['name']}: {', '.join(bad)}")
            else:
                fac_ok += 1
        cos = {c["id"]: c["name"] for c in self.live("core", "insurance_companies", 1)}
        cp = defaultdict(list)
        for r in self.live("core", "company_pricing", 1):
            if r.get("priceable_type") == "procedure" and r.get("status") != "inactive":
                cp[(r["company_id"], r["priceable_id"])].append(r)
        per_co = {}
        cp_bad, cp_missing, cp_dup = [], [], []
        for co, name in cos.items():
            rule = COMPANY_RULES.get(co, ("card", "Other"))
            ok = miss = bad = 0
            for i in self.items:
                if i.get("sheet") not in PRICED_SHEETS:
                    continue
                want = company_price(rule, i)
                p = self.matched.get(i["code"])
                if want is None or not p:
                    continue
                rs = cp.get((co, p["id"]), [])
                if not rs:
                    miss += 1
                    if len(cp_missing) < 60:
                        cp_missing.append(f"{name}: {i['code']} {i['name']}")
                    continue
                if len(rs) > 1:
                    cp_dup.append(f"{name}: {i['code']} ({len(rs)} rows)")
                if num(rs[0].get("price")) != want:
                    bad += 1
                    if len(cp_bad) < 60:
                        cp_bad.append(f"{name}: {i['code']} {num(rs[0].get('price'))}≠{want}")
                else:
                    ok += 1
            per_co[name] = {"rule": f"{rule[0]}:{rule[1]}", "ok": ok, "missing": miss, "wrong": bad}
        self.report["plan"].update(
            verify_facility_prices={"ok": fac_ok, "wrong": len(fac_bad), "missing": len(fac_missing),
                                    "duplicate_rows": len(fac_dup)},
            verify_company_prices={"companies": len(per_co), "ok": sum(v["ok"] for v in per_co.values()),
                                   "missing": sum(v["missing"] for v in per_co.values()),
                                   "wrong": sum(v["wrong"] for v in per_co.values()), "duplicate_rows": len(cp_dup)})
        self.report["detail"].update(verify_per_company=per_co, verify_facility_wrong=fac_bad[:100],
                                     verify_facility_missing=fac_missing[:100], verify_facility_dup=fac_dup[:100],
                                     verify_company_missing=cp_missing, verify_company_wrong=cp_bad,
                                     verify_company_dup=cp_dup[:100])
        for k in ("verify_per_company", "verify_facility_wrong", "verify_facility_missing", "verify_facility_dup",
                  "verify_company_missing", "verify_company_wrong", "verify_company_dup"):
            log.info("%s: %s", k, json.dumps(self.report["detail"][k], default=str))
        problems = len(fac_bad) + len(fac_missing) + len(fac_dup) + len(cp_dup) + \
            sum(v["missing"] + v["wrong"] for v in per_co.values())
        if problems:
            self.report["failures"].append({"kind": "verify", "key": "prices", "error": f"{problems} mismatches (see log)"})

    def load(self) -> dict:
        if "procedures" in self.steps:
            self.run_procedures()
        if "schemes" in self.steps:
            self.run_schemes()
        if "scheme_pricing" in self.steps:
            self.run_scheme_pricing()
        if "product_prices" in self.steps:
            self.run_product_prices()
        if "inpatient_charges" in self.steps:
            self.run_inpatient_charges()
        if "company_pricing" in self.steps:
            self.run_company_pricing()
        if "sha_move" in self.steps:
            self.run_sha_move()
        if "copy_facility_prices" in self.steps:
            self.run_copy_facility_prices()
        if "catalog" in self.steps:
            self.run_catalog()
        if "level3_scope" in self.steps:
            self.run_level3_scope()
        if "deactivate_non_kmc" in self.steps:
            self.run_deactivate_non_kmc()
        if "verify" in self.steps:
            self.run_verify()
        log.info("plan: %s", self.report["plan"])
        log.info("result: %s", self.report["result"])
        return self.report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="folder of rate-card spreadsheets → dags/jsons/rate_cards/<target>.json")
    c.add_argument("folder")
    c.add_argument("--target", required=True, choices=list(TARGETS))
    lo = sub.add_parser("load", help="reconcile the rate cards into V3")
    lo.add_argument("--target", required=True, choices=list(TARGETS))
    lo.add_argument("--dry-run", action="store_true")
    lo.add_argument("--limit", type=int, default=0, help="at most N changes of each kind (canary)")
    lo.add_argument("--workers", type=int, default=8)
    lo.add_argument("--steps", nargs="*", choices=STEPS, default=STEPS)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.cmd == "convert":
        convert(a.folder, a.target)
        return
    report = Run(a.target, a.dry_run, a.limit, a.workers, a.steps).load()
    out = _HERE / "output" / "rate_cards_to_v3"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.target}-{time.strftime('%Y%m%d_%H%M%S')}{'-dry' if a.dry_run else ''}.json"
    path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    log.info("report: %s", path)
    sys.exit(1 if report.get("failures") else 0)


if __name__ == "__main__":
    main()
