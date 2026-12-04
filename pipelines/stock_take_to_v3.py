"""
stock_take_to_v3.py — a hospital's filled-in V3 stock-take templates (one spreadsheet per store) → V3 products, batches,
stock, adjustment movements and a completed stock take per store, through the model gateway.

First use: Kerugoya Medical Centre, production org 357 / facility 367 (target kerugoya_prod), counts of 2026-11-23:
  "23.11.26- PHARMACY STOCK.xlsx" → Pharmacy (945, the org's pharmacy store that already holds facility-367 stock)
  "Dental Stock Take.xlsx"        → "Dental Store - Kerugoya Medical Centre"   (new, facility 367 — user's choice)
  "Optical Stock Take.xlsx"       → "Optical Store - Kerugoya Medical Centre"  (new, facility 367 — user's choice)
("Dental Store" / "Optical Store" already name facility 368's stores; store names are unique per org.)
Columns: product_code, product_name, counted_batch_no, counted_expiry_date, counted_qty (system_qty / product_id blank).

  products  every sheet row needs a facility-367 product (the user asked for missing ones to be added):
              our own (uuid) → facility-367 product of the same name ("(pcs)" ignored) → an org-level product that
              already holds stock in the target store (this morning's in-app "FieldMatch" count) → a NEW facility-367
              product: code = the sheet code (or <code>-F367 when another org product owns it; codes are unique per
              org), item_no = sheet code, unit PCS, category = what the sheet's matched products mostly use, prices
              from the hospital's pharmacy / cost price lists (dags/jsons/rate_cards/<target>.json).
              Org-level products without stock are not reused: stock on them did not show at the facility (Beta Care).
  stock     each counted row (qty > 0) → a batch (sheet batch no., else KMC-ST-<date>-<code>; sheet expiry) + a stock
            row + an adjustment-in movement. A batch already holding exactly that count is left as is; one holding a
            different count is set to the count (movement = the difference). A row counted 0 whose product holds
            stock in that store is set to 0 (the sheet is the newer count) — only those batches, nothing else.
  stock_take one completed stock take per store (reference <prefix>-<store code>-<date>) + an item per sheet row
            (expected = V3 quantity before, counted = sheet, variance).
New products without any sheet expiry are created with track_expiry off (cotton rolls, frames: no expiry); existing
products counted without an expiry get none (noted on the batch).

Stable uuid5s (target + kind + key) make a re-run update instead of duplicate. Inventory uuids are unindexed on prod
(match_on=uuid times out on 28k products), so rows are matched through a uuid → id map read up front.

    python stock_take_to_v3.py convert <folder> --target kerugoya_prod
    python stock_take_to_v3.py load --target kerugoya_prod --dry-run
    python stock_take_to_v3.py load --target kerugoya_prod
"""
from __future__ import annotations

import argparse
import datetime as dt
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

log = logging.getLogger("stock_take_to_v3")

_HERE = Path(__file__).resolve().parent
DATA_DIRS = (_HERE.parent / "dags" / "jsons" / "stock_takes", Path("/opt/airflow/dags/jsons/stock_takes"))
PRICE_DIRS = (_HERE.parent / "dags" / "jsons" / "rate_cards", Path("/opt/airflow/dags/jsons/rate_cards"))
NS = uuid.UUID("7a4e2c1d-9b3f-4e8a-b6d5-1f0c3e2a9d47")
STEPS = ["stores", "products", "stock", "tidy", "store_rows", "departments", "verify"]

TARGETS = {
    "kerugoya_prod": {
        "label": "Kerugoya Medical Centre stock take 2026-11-23",
        "count_date": "2026-11-23",
        "prefix": "KMC-ST",
        "facility": 367,
        "unit": "PCS",
        # sheet file → store: an existing store id, or a store to create in the facility
        "sheets": {
            "pharmacy": {"file": "23.11.26- PHARMACY STOCK.xlsx", "store_id": 945, "code": "PHARM"},
            "dental": {"file": "Dental Stock Take.xlsx", "code": "DENT",
                       "create": {"name": "Dental Store - Kerugoya Medical Centre", "code": "KMC-DENTAL",
                                  "type": "department", "is_consumable": 1, "parent_store_id": 944,
                                  "description": "Dental store, Kerugoya Medical Centre (facility 367)"}},
            "optical": {"file": "Optical Stock Take.xlsx", "code": "OPT",
                        "create": {"name": "Optical Store - Kerugoya Medical Centre", "code": "KMC-OPTICAL",
                                   "type": "department", "is_consumable": 1, "parent_store_id": 944,
                                   "description": "Optical store, Kerugoya Medical Centre (facility 367)"}},
        },
        "fallback_category": {"pharmacy": "PHARMACY", "dental": "Consumable", "optical": "STORES"},
        # (sheet, spreadsheet row) → counted quantity, confirmed with the user 2026-11-24:
        # ATORVASTATIN 20 MG batch AP15024 had counted_qty 0 and "166" typed in the notes column
        "qty_fixes": {("pharmacy", 205): 166},
        "dental_costs": "KMC Dental Items(+cost price).xlsx",
    },
    # Kerugoya Town Clinic (level 3) MIRRORS Kerugoya Medical Centre (367): same products, prices and — user's choice
    # 2026-11-24 — the same 23.11 stock counts. 368 has no pharmacy store of its own (945 is org-wide and holds 367's
    # count), so one is created; dental / optical go to 368's existing Dental Store 957 / Optical Store 958.
    "kerugoya_town_prod": {
        "label": "Kerugoya Town Clinic stock take 2026-11-23 (mirror of Kerugoya Medical Centre)",
        "count_date": "2026-11-23",
        "prefix": "KTC-ST",
        "facility": 368,
        "unit": "PCS",
        "data_target": "kerugoya_prod",            # same sheets + price lists
        "mirror_of": {"target": "kerugoya_prod", "facility": 367},
        "sheets": {
            # store 988, created 2026-11-24 as "Pharmacy - Kerugoya Town Clinic", renamed "Pharmacy Store" 2026-11-25
            "pharmacy": {"file": "23.11.26- PHARMACY STOCK.xlsx", "code": "PHARM", "store_id": 988},
            "dental": {"file": "Dental Stock Take.xlsx", "store_id": 957, "code": "DENT"},
            "optical": {"file": "Optical Stock Take.xlsx", "store_id": 958, "code": "OPT"},
        },
        "fallback_category": {"pharmacy": "PHARMACY", "dental": "Consumable", "optical": "STORES"},
        "qty_fixes": {("pharmacy", 205): 166},
        # 2026-11-25 (user): the Town Clinic is DISPENSING — a batch already in V3 keeps its quantity (no recount to
        # the 23.11 sheet); only missing batches are added. The check counts "below the sheet" as dispensed.
        "never_recount": True,
        # 2026-11-25 (user): the data belongs in 368; 367 is not in use. 368's stores must be exactly Main Store,
        # Pharmacy Store, Nursing Store, Laboratory Store, Optical Store, Dental Store; the org-wide Main / Pharmacy
        # (they carried 367's items = duplicates in 368), the wrongly-made 986 / 987 and the extra lab store go off.
        # Store names are unique per org, so 367's "Laboratory Store" is renamed first. All reversible (is_active).
        "tidy": {
            "renames": [(968, "Laboratory Store - KMC"), (960, "Laboratory Store"), (988, "Pharmacy Store")],
            "create": [{"name": "Main Store", "code": "KTC-MAIN", "type": "main", "is_main_store": 1,
                        "can_order_from_suppliers": 1, "can_update_product_prices": 1, "is_consumable": 0,
                        "description": "Main store, Kerugoya Town Clinic (facility 368)"}],
            # + 968 (367's lab store, renamed "Laboratory Store - KMC"): user, 2026-11-25 — no suffixed stores at all
            "deactivate_stores": [944, 945, 986, 987, 990, 968],
            # switched-off stores still show under "All Status"; the gateway IGNORES deleted_at on stores (tried
            # 2026-11-25, ok but still listed) → deleting 944/945/986/987/990/968 needs the V3 app / DB. Not attempted.
            "keep_stores": ["Main Store", "Pharmacy Store", "Nursing Store", "Laboratory Store", "Optical Store",
                            "Dental Store"],
            "deactivate_template_products": True,   # facility-NULL products still active (the 96 kept yesterday)
            "exact_names": True,                    # 368 product names = the sheet's spelling
            "deactivate_unlisted": True,            # 368 products on none of the sheets → off (user 2026-11-25)
            "dedupe_products": True,                # same product name twice in 368 → keep one (LOMOH 60MG INJ)
            # 2026-11-25: the 54 dental items held DOUBLE the sheet — stock moved in the app on 11-24 landed on top
            # of the loaded batches. Where a sheet store holds MORE than the count and the stock-take batch alone
            # holds exactly the count, the other batch rows go to 0 (adjustment-out recorded). Never touches
            # quantities at or below the count (dispensing).
            "dedupe_batches": True,
        },
        # 2026-11-25 (user): each store lists ONLY its own sheet (every store showed all 3,346 products after the
        # app-style "base row in every store"). Stock rows cannot be deleted through the gateway, so the extra base rows
        # (batch NULL, qty 0) are moved into the inactive store 990 ("Laboratory Store - Town Clinic"), out of sight.
        "store_scope": {"Pharmacy Store": "pharmacy", "Dental Store": "dental", "Optical Store": "optical",
                        "Main Store": None, "Nursing Store": None, "Laboratory Store": None},
        "parking_store": 990,
        # 2026-11-25 (user): each store's "Manage products" screen should show only its items → every product gets
        # its store's department; Pharmacy / Main Store had none, so departments are created for them (Main stays
        # empty). An item on two sheets takes the department of the store where it was counted (else the first).
        "store_departments": {
            "Dental Store": {"id": 483}, "Optical Store": {"id": 484}, "Nursing Store": {"id": 485},
            "Laboratory Store": {"id": 486},
            "Pharmacy Store": {"create": {"name": "Pharmacy Department", "code": "pharmacy-department-368",
                                          "type": "clinical", "status": "active", "description": "Pharmacy Department"}},
            "Main Store": {"create": {"name": "Main Store Department", "code": "main-store-department-368",
                                      "type": "administrative", "status": "active", "description": "Main Store"}},
        },
    },
    # Fairview Medical Centre & Maternity, production org 154 / facility 152 (the org's only facility), login gouma.
    # "FAIRVIEW STOCK LIST.xls" = the old system's Stock List Report as at 2026-11-27 13:14: No., Name, Unit Cost,
    # UnitPrice, Reorder Level, Quantity — no codes, batch numbers or expiries. User, 2026-11-27:
    #   * everything goes into the org's Pharmacy store (333; both stores 332 Main / 333 Pharmacy are org-wide)
    #   * counted lines → placeholder batch FMC-ST-20261127-<item No.>, no expiry (the sheet has none)
    #   * products carry the sheet's selling price, cost and reorder level
    #   * only the sheet's items: the 27k-product template catalogue (org-wide, 120 names in common) is switched off
    #     (is_active 0, reversible) except products holding stock
    #   * stock the team already entered in V3 is KEPT; the sheet's count is added on top (never_recount)
    "fairview_prod": {
        "label": "Fairview Medical Centre stock list 2026-11-27",
        "count_date": "2026-11-27",
        "prefix": "FMC-ST",
        "facility": 152,
        "unit": "PCS",
        "format": "stock_list",
        "sheets": {"pharmacy": {"file": "FAIRVIEW STOCK LIST.xls", "store_id": 333, "code": "PHARM"}},
        "drug_category": "Pharmaceuticals",
        "fallback_category": {"pharmacy": "Medical Supplies"},
        "sheet_prices": True,
        "insurance_factor": 2,                       # user 2026-11-27: insurance price = 2 × the cash (selling) price
        "single_facility_org": True,                # org-wide products / stores ARE the facility's
        "never_recount": True,
        "tidy": {"renames": [], "create": [], "deactivate_stores": [], "keep_stores": ["Main", "Pharmacy"],
                 "deactivate_template_products": True},
        "base_row_stores": [333],                    # uncounted sheet items still listed in Pharmacy
    },
    # Alpha Hill Medical Centre, production org 165 / facility 163 (the org's only facility; connection
    # afya_v3_alphahill_prod) — "Alpha hill medical centre Inventory_Items.xlsx" (sheet Items: Item Name, Unit, Buying
    # Price, Selling Price, Quantity, Standard / Limit Price (ref), Notes; OCR of the old system's Product Info grid),
    # 2026-12-01. Same shape and user choices as Fairview: every row → a product in Pharmacy 426 (drugs, lab tests and
    # charges alike, as the sheet lists them), Selling Price = cash, insurance = 2 × cash, no unit / cost on the sheet,
    # the 27,209-item template catalogue off, the 4 rows with a quantity → placeholder batch AHM-ST-20261201-<row>,
    # no expiry. A name twice on the sheet = one product (first row).
    "alphahill_prod": {
        "label": "Alpha Hill Medical Centre inventory items 2026-12-01",
        "count_date": "2026-12-01",
        "prefix": "AHM-ST",
        "facility": 163,
        "unit": "PCS",
        "format": "items_xlsx",
        "sheets": {"pharmacy": {"file": "alpha_inventory_items.xlsx", "store_id": 426, "code": "PHARM"}},
        "drug_category": "Pharmaceuticals",
        "fallback_category": {"pharmacy": "Medical Supplies"},
        "sheet_prices": True,
        "insurance_factor": 2,
        "single_facility_org": True,
        # client 2026-12-02: a uniform opening stock of 50 per product (every product, the 4 counted ones too) →
        # each item's batch AHM-ST-20261201-<row> is set to 50 (recount on, so the 4 counted batches go to 50)
        "uniform_qty": 50,
        "never_recount": False,
        "tidy": {"renames": [], "create": [], "deactivate_stores": [], "keep_stores": ["Main", "Pharmacy"],
                 "deactivate_template_products": True},
        "base_row_stores": [426],
    },
    # St. Margaret Medical Clinic, production org 181 / facility 179 (the org's only facility; login jnjugun,
    # connection afya_v3_stmargaret_prod). 2026-12-02 (user): copy the stock in hand at Plaza Medical Services
    # (org 249 / facility 246, connection afya_v3_plazameds_prod) — dags/jsons/stock_takes/stmargaret_prod.json is
    # Plaza's stock rows with quantity > 0 as read from V3 that day: product code + name, its batch no. and expiry,
    # quantity, cost, selling and insurance price (one row per product + batch; the same batch in Plaza's two pharmacy
    # stores summed). Plaza's Pharmacy (587) + "Phamacy" (575) → St. Margaret Pharmacy 417, Main (586) → Main 416.
    # Both orgs carry the same template catalogue: a row goes onto St. Margaret's product with the same code, else the
    # same name (match_org_code); Plaza's own products (PRD-…) are created. St. Margaret's own stock is kept.
    "stmargaret_prod": {
        "label": "St. Margaret Medical Clinic: copy of Plaza Medical Services stock 2026-12-02",
        "count_date": "2026-12-02",
        "prefix": "SMC-ST",
        "facility": 179,
        "unit": "PCS",
        "format": "v3_copy",
        "sheets": {"pharmacy": {"file": "Plaza Medical Services stock 2026-12-02", "store_id": 417, "code": "PHARM"},
                   "main": {"file": "Plaza Medical Services stock 2026-12-02", "store_id": 416, "code": "MAIN"}},
        "drug_category": "Pharmaceuticals",
        "fallback_category": {"pharmacy": "Medical Supplies", "main": "Medical Supplies"},
        "sheet_prices": True,
        "skip_zero_prices": True,
        "single_facility_org": True,
        "match_org_code": True,
        "never_recount": True,
        "tidy": {"renames": [], "create": [], "deactivate_stores": [], "keep_stores": ["Main", "Pharmacy"]},
    },
    # Mungoma Hospital, production org 2 / facility 2 (the org's only facility; connection afya_v3_mungoma_prod),
    # 2026-12-03 — "MUNGOMA PRODUCTS.xls" (Name, Receiving / Dispensing Unit, Selling Price, Available?, WAVCO,
    # Quantities) + "data-export (34).xls" (same export with Latest Buying Price, no quantity). Fairview / Alpha Hill
    # way: every product into Pharmacy 6, the 27,210-item template catalogue off, Selling Price = cash, insurance =
    # 1.4 × cash (= the sheet's WAVCO column on every row), cost = (34)'s Latest Buying Price, Quantities → a
    # placeholder batch MGH-ST-20261203-<row>, no expiry (none on the sheet). A name twice → first row; the 4 names
    # only on (34) → products without stock (rows ≥ 5000). JSON built by ~/.cache/ws-qa/mungoma/build.sh.
    "mungoma_prod": {
        "label": "Mungoma Hospital products & stock 2026-12-03",
        "count_date": "2026-12-03",
        "prefix": "MGH-ST",
        "facility": 2,
        "unit": "PCS",
        "format": "items_xlsx",
        "sheets": {"pharmacy": {"file": "MUNGOMA PRODUCTS.xls", "store_id": 6, "code": "PHARM"}},
        "drug_category": "Pharmaceuticals",
        "fallback_category": {"pharmacy": "Medical Supplies"},
        "sheet_prices": True,
        "insurance_factor": 1.4,
        "single_facility_org": True,
        "never_recount": True,
        "tidy": {"renames": [], "create": [], "deactivate_stores": [], "keep_stores": ["Main", "Pharmacy", "KITCHEN STORE"],
                 "deactivate_template_products": True},
        "base_row_stores": [6],
    },
    # Trans Marigold Hospital, production org 87 / facility 85 (connection afya_v3_transmarigold_prod), 2026-12-04 —
    # "transmarigold hospital.xlsx" (Sheet6: no, type, Product, Quantity, Cost Price, cash SELLING PRICE, insurance
    # SELLING PRICE; no batch / expiry). Fairview way: every product into Pharmacy 153 (org-wide), sheet cash / cost,
    # insurance = 1.4 × cash (the sheet's insurance column on every row), template catalogue off, counted lines →
    # placeholder batch TMH-ST-20261204-<no>, no expiry. A name twice → first row. JSON by ~/.cache/ws-qa/tmh/build.sh.
    "transmarigold_prod": {
        "label": "Trans Marigold Hospital products & stock 2026-12-04",
        "count_date": "2026-12-04",
        "prefix": "TMH-ST",
        "facility": 85,
        "unit": "PCS",
        "format": "items_xlsx",
        # + "Stock Report.csv" / "Pharmacutical Item List.csv" (old system, store Pharmacy-Kibra; really .xls): user
        # 2026-12-04 → a NEW store "Pharmacy-Kibra" with the report's own batch numbers and expiries; items on the
        # list without stock → products only. Price = the list's Selling Price ("false" → 0), cost = report / list.
        "sheets": {"pharmacy": {"file": "transmarigold hospital.xlsx", "store_id": 153, "code": "PHARM"},
                   "kibra": {"file": "Stock Report.csv", "code": "KIBRA",
                             "create": {"name": "Pharmacy-Kibra", "code": "TMH-KIBRA", "type": "department",
                                        "is_consumable": 0, "parent_store_id": 152,
                                        "description": "Pharmacy-Kibra store, Trans Marigold Hospital (facility 85)"}}},
        "drug_category": "Pharmaceuticals",
        "fallback_category": {"pharmacy": "Medical Supplies", "kibra": "Medical Supplies"},
        "sheet_prices": True,
        "insurance_factor": 1.4,
        "single_facility_org": True,
        "never_recount": True,
        "tidy": {"renames": [], "create": [], "deactivate_stores": [], "keep_stores": ["Main", "Pharmacy", "LAB", "Pharmacy-Kibra"],
                 "deactivate_template_products": True},
        "base_row_stores": [153],
    },
}


# a drug-like name (strength / dosage form); checked against the 1,329 hand-classified Kerugoya products: 96% of the
# names it flags sit in PHARMACY/Drug. Optical lens names ("22%tint", "DS", "DCX") are not drugs.
DRUG = re.compile(r"\b(\d+(\.\d+)?\s*(mg|mcg|g|iu|i\.u|ml|mls|%)|tabs?|tablets?|caps?|capsules?|inj|injection|syrup|syr|"
                  r"susp|suspension|cream|oint|ointment|drops?|gel|lotion|vial|amp|ampoule|inhaler|pessar\w*|suppos\w*|"
                  r"sachets?|elixir|solution|mixture)\b", re.I)
NOT_DRUG = re.compile(r"\b(ds|dcx|tint|lens|lenses|bifocal|frame|needle|syringes?|collector|catheters?|bags?)\b", re.I)


def local_date(v):
    """V3 returns a date as UTC midnight-of-Nairobi (2026-12-30T21:00:00Z = 2026-12-31 EAT): the Kenya date."""
    s = str(v or "")
    if not s:
        return None
    if "T" in s:
        try:
            d = dt.datetime.fromisoformat(s.replace("Z", "+00:00")) + dt.timedelta(hours=3)
            return d.date().isoformat()
        except ValueError:
            pass
    return s[:10]


def is_duplicate(err) -> bool:
    """a V3 refusal because the row already exists (unique key): a warning, not a failure — nothing was written"""
    e = str(err or "")
    return "Duplicate entry" in e or "UniqueConstraintViolation" in e or "1062" in e and "23000" in e


def is_drug(name: str) -> bool:
    return bool(DRUG.search(name or "")) and not NOT_DRUG.search(name or "")


def key(v) -> str:
    v = re.sub(r"\(\s*pcs\s*\)", " ", html.unescape(str(v or "")), flags=re.I)
    return re.sub(r"[^a-z0-9]+", " ", v.lower()).strip()


def clean(v) -> str:
    s = "" if v is None else (str(int(v)) if isinstance(v, float) and v == int(v) else str(v))
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def num(v) -> float:
    try:
        return round(float(v), 2)
    except (TypeError, ValueError):
        return 0.0


def gid(target: str, kind: str, k) -> str:
    return str(uuid.uuid5(NS, f"{target}|{kind}|{k}"))


def find(dirs, name: str) -> Path:
    for d in dirs:
        if (d / name).exists():
            return d / name
    return dirs[0] / name


# ── convert ──────────────────────────────────────────────────────────────────
def convert_stock_list(path: Path) -> list[dict]:
    """A "Stock List Report" .xls (Fairview): page headers + a numbered item every other line — No. (col B), Name (E),
    Unit Cost (H), UnitPrice (K), Reorder Level (P), Quantity (U). No codes, batches or expiries."""
    import xlrd
    sh = xlrd.open_workbook(str(path)).sheets()[0]
    head = None
    for i in range(min(sh.nrows, 40)):
        cells = [clean(v).lower() for v in sh.row_values(i)]
        if "name" in cells and "quantity" in cells:
            head = {k: cells.index(k) for k in ("no.", "name", "unit cost", "unitprice", "reorder level", "quantity")}
            start = i + 1
            break
    if not head:
        raise SystemExit(f"{path.name}: header row (No. / Name / … / Quantity) not found")
    rows = []
    for i in range(start, sh.nrows):
        v = sh.row_values(i)
        no, name = v[head["no."]], clean(v[head["name"]])
        if not isinstance(no, float) or not name:
            continue
        # the numbers sit one column right of their header cell on this report (Reorder Level P, Quantity U)
        pick = lambda k: next((x for x in v[head[k]:head[k] + 2] if isinstance(x, float)), None)
        qty = pick("quantity")
        if qty is None:
            raise SystemExit(f"{path.name} item {int(no)} {name}: no quantity")
        if qty != int(qty):
            raise SystemExit(f"{path.name} item {int(no)} {name}: quantity {qty} is fractional")
        notes = None
        if qty < 0:                                  # a negative stock balance is not a count: nothing loaded
            notes, qty = f"sheet quantity {int(qty)} (negative) — loaded as 0", 0
        rows.append({"row": int(no), "code": "", "name": name, "batch_no": None, "expiry": None, "qty": int(qty),
                     "notes": notes, "cost": num(pick("unit cost")), "price": num(pick("unitprice")),
                     "reorder": int(pick("reorder level") or 0)})
    if [r["row"] for r in rows] != list(range(1, len(rows) + 1)):
        raise SystemExit(f"{path.name}: item numbers are not 1..{len(rows)} — a line was missed")
    return rows


def convert_items_xlsx(path: Path) -> list[dict]:
    """An item list .xlsx (Alpha Hill): header Item Name / Unit / Buying Price / Selling Price / Quantity / … / Notes.
    Blank quantity (non-stocked services, lab tests) = 0; the spreadsheet row number is the row key."""
    import openpyxl
    ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
    it = ws.iter_rows(values_only=True)
    head = [clean(h).lower() for h in next(it)]
    col = {k: head.index(k) for k in ("item name", "buying price", "selling price", "quantity", "notes")}
    rows = []
    for n, v in enumerate(it, start=2):
        name = clean(v[col["item name"]])
        if not name:
            continue
        qty = v[col["quantity"]] or 0
        if qty != int(qty) or qty < 0:
            raise SystemExit(f"{path.name} row {n} {name}: quantity {qty} is not a whole count")
        cost = v[col["buying price"]]
        rows.append({"row": n, "code": "", "name": name, "batch_no": None, "expiry": None, "qty": int(qty),
                     "notes": clean(v[col["notes"]]) or None, "cost": num(cost),   # no cost on the sheet → 0
                     "price": num(v[col["selling price"]]), "reorder": 0})
    return rows


def apply_uniform_qty(rows: list[dict], qty: int) -> list[dict]:
    """every product gets the same opening quantity; a name repeated on the sheet is one product, so only its first
    row is kept (the product, keyed by name, already exists — a second row would add a second batch)."""
    out, seen = [], {}
    for r in rows:
        k = key(r["name"])
        if k in seen:
            log.info("row %s %r: same name as row %s — one product, one batch of %s", r["row"], r["name"], seen[k], qty)
            continue
        seen[k] = r["row"]
        if r["qty"] != qty:
            r["notes"] = "; ".join(x for x in (r["notes"], f"sheet quantity {r['qty']} → uniform {qty}") if x)
        r["qty"] = qty
        out.append(r)
    return out


def convert(folder: str, target: str, prices_folder: str | None = None) -> Path:
    import openpyxl
    cfg, folder = TARGETS[target], Path(folder)
    out = {"count_date": cfg["count_date"], "sheets": {}}
    if cfg.get("format") in ("stock_list", "items_xlsx"):
        for name, sc in cfg["sheets"].items():
            rows = (convert_items_xlsx if cfg["format"] == "items_xlsx" else convert_stock_list)(folder / sc["file"])
            if cfg.get("uniform_qty"):
                rows = apply_uniform_qty(rows, int(cfg["uniform_qty"]))
            out["sheets"][name] = {"file": sc["file"], "rows": rows}
            dup = [n for n, k in Counter(key(r["name"]) for r in rows).items() if k > 1]
            log.info("%s: %d rows, %d counted > 0, %d units; names twice: %s", sc["file"], len(rows),
                     sum(r["qty"] > 0 for r in rows), sum(r["qty"] for r in rows), dup)
        path = DATA_DIRS[0] / f"{target}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        log.info("→ %s", path)
        return path
    for name, sc in cfg["sheets"].items():
        ws = openpyxl.load_workbook(folder / sc["file"], data_only=True, read_only=True).worksheets[0]
        it = ws.iter_rows(values_only=True)
        head = [clean(h).lower() for h in next(it)]
        rows = []
        for n, r in enumerate(it, start=2):
            d = dict(zip(head, r))
            if not clean(d.get("product_name")) and not clean(d.get("product_code")):
                continue                            # (a code-only row gets its name from the price list at load)
            exp = d.get("counted_expiry_date")
            exp = exp.date().isoformat() if isinstance(exp, dt.datetime) else (exp.isoformat() if isinstance(exp, dt.date)
                                                                              else clean(exp)[:10] or None)
            qty = d.get("counted_qty")
            if qty not in (None, "") and not isinstance(qty, (int, float)):
                raise SystemExit(f"{sc['file']} row {n}: counted_qty {qty!r} is not a number")
            if isinstance(qty, float) and qty != int(qty):
                raise SystemExit(f"{sc['file']} row {n}: counted_qty {qty} is fractional (V3 stock is whole units)")
            rows.append({"row": n, "code": clean(d.get("product_code")).upper(), "name": clean(d.get("product_name")),
                         "batch_no": clean(d.get("counted_batch_no")) or None, "expiry": exp,
                         "qty": int(qty or 0), "notes": clean(d.get("notes")) or None})
        dup = [c for c, k in Counter(r["code"] for r in rows if r["code"]).items() if k > 1]
        if dup:
            raise SystemExit(f"{sc['file']}: product codes repeated: {dup[:10]}")
        out["sheets"][name] = {"file": sc["file"], "rows": rows}
        log.info("%s: %d rows, %d counted > 0, %d units", sc["file"], len(rows), sum(r["qty"] > 0 for r in rows),
                 sum(r["qty"] for r in rows))
    if cfg.get("dental_costs") and prices_folder:
        ws = openpyxl.load_workbook(Path(prices_folder) / cfg["dental_costs"], data_only=True, read_only=True).worksheets[0]
        it = ws.iter_rows(values_only=True)
        next(it)
        out["dental_costs"] = {clean(r[0]).upper(): num(r[2]) for r in it if r and clean(r[0])}
    path = DATA_DIRS[0] / f"{target}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    log.info("→ %s", path)
    return path


# ── load ─────────────────────────────────────────────────────────────────────
class Run:
    def __init__(self, target: str, dry_run: bool = False, workers: int = 8, steps=None):
        try:
            from pipelines_common import use_pipelines_dir
            use_pipelines_dir([target])
        except (ImportError, RuntimeError):
            from dotenv import load_dotenv
            load_dotenv(_HERE / ".env", override=False)
            sys.path.insert(0, str(_HERE))
        from v3_to_v3_client import V3Client
        if target not in TARGETS:
            raise SystemExit(f"unknown target {target}; known: {list(TARGETS)}")
        self.target, self.dry_run, self.workers = target, dry_run, workers
        self.steps = [s for s in STEPS if s in (steps or STEPS)]
        self.cfg = TARGETS[target]
        self.c = V3Client(target)
        self.c.send_facility_header = True          # new stores / products land in this facility
        self.c.token()
        self.org, self.fac = self.c.organization_id, self.c.facility_id
        if self.fac != self.cfg["facility"]:
            raise SystemExit(f"{target}: login facility {self.fac} ≠ {self.cfg['facility']}")
        dt_ = self.cfg.get("data_target", target)
        self.data = json.loads(find(DATA_DIRS, f"{dt_}.json").read_text(encoding="utf-8"))
        rc = find(PRICE_DIRS, f"{dt_}.json")
        self.prices = json.loads(rc.read_text(encoding="utf-8")) if rc.exists() else {"pharmacy": [], "costs": []}
        self.when = f"{self.data['count_date']} 12:00:00"
        names = {clean(x["code"]).upper(): clean(x["name"]) for x in self.prices.get("pharmacy", []) + self.prices.get("costs", [])}
        for sheet, sd in self.data["sheets"].items():
            for r in sd["rows"]:
                if not r["name"]:
                    r["name"] = names.get(r["code"]) or ""
                fix = self.cfg.get("qty_fixes", {}).get((sheet, r["row"]))
                if fix is not None:
                    log.info("%s row %s %s: counted %s → %s (confirmed fix)", sheet, r["row"], r["name"], r["qty"], fix)
                    r["notes"] = f"counted_qty was {r['qty']}, notes '{r['notes']}' — corrected to {fix}"
                    r["qty"] = fix
            missing = [r["code"] for r in sd["rows"] if not r["name"]]
            if missing:
                log.warning("%s: rows with neither a name nor a known code (skipped): %s", sd["file"], missing)
            sd["rows"] = [r for r in sd["rows"] if r["name"]]
        self.report: dict = {"target": target, "org": self.org, "facility": self.fac, "dry_run": dry_run,
                             "steps": self.steps, "plan": {}, "result": {}, "failures": [], "detail": {}}
        log.info("%r user %s: %s", self.c, self.c.user_id,
                 {k: len(v["rows"]) for k, v in self.data["sheets"].items()})

    # ── gateway helpers ──
    def live(self, svc, alias, workers=8):
        return [r for r in self.c.read_all(svc, alias, workers=workers) if not r.get("deleted_at")]

    def _ok(self, r):
        body = (r.json() if r.content else {}) if r.ok else {}
        ok = r.ok and (body.get("success", True) if isinstance(body, dict) else True)
        data = body.get("data") if isinstance(body, dict) else None
        rid = data.get("id") if isinstance(data, dict) else None      # update answers with a list of rows
        return ok, rid if ok else None, None if ok else f"{r.status_code} {r.text[:300]}"

    def insert(self, svc, alias, data, match_on=None):
        return self._ok(self.c.insert(svc, alias, {k: v for k, v in data.items() if not k.startswith("_") and v is not None},
                                      match_on=match_on))

    def update(self, svc, alias, rid, data):
        return self._ok(self.c.post(svc, {"action": "update", "model": alias, "destination_tenant_id": self.org,
                                          "ids": [rid], "data": data}, timeout=120))

    def many(self, kind, items, fn) -> dict:
        """fn(item) → (ok, id, err); returns {item _key: new id}"""
        if self.dry_run:
            for x in items[:3]:
                log.info("  dry-run %s: %s", kind, json.dumps(x, default=str)[:700])
            return {}
        res, ids = Counter(), {}

        def one(x):
            try:
                return x, *fn(x)
            except Exception as e:
                return x, False, None, f"{type(e).__name__}: {str(e)[:200]}"
        with ThreadPoolExecutor(self.workers) as ex:
            for n, (x, ok, rid, err) in enumerate(ex.map(one, items), 1):
                if ok:
                    res["ok"] += 1
                    ids[x.get("_key")] = rid
                elif is_duplicate(err):              # V3 refused it as a duplicate: nothing written, run goes on
                    res["duplicate (skipped)"] += 1
                    self.report.setdefault("duplicates", []).append({"kind": kind, "key": x.get("_key"), "error": err[:200]})
                    log.warning("%s %s: duplicate, not written — %s", kind, x.get("_key"), err[:200])
                else:
                    res["failed"] += 1
                    self.report["failures"].append({"kind": kind, "key": x.get("_key"), "error": err})
                    log.error("%s %s: %s", kind, x.get("_key"), err)
                if n % 500 == 0:
                    log.info("  %s: %d / %d (%s)", kind, n, len(items), dict(res))
        self.report["result"][kind] = dict(res)
        log.info("%s: %s", kind, dict(res))
        return ids

    # ── stores ──
    def stores(self) -> dict[str, int | None]:
        have = self.live("inventory", "store", 1)
        by_name = {s["name"].strip().lower(): s for s in have}
        out, new = {}, []
        for name, sc in self.cfg["sheets"].items():
            if sc.get("store_id"):
                s = next((s for s in have if s["id"] == sc["store_id"]), None)
                if not s:
                    raise SystemExit(f"store {sc['store_id']} for {name} not found in org {self.org}")
                out[name] = s["id"]
                continue
            s = by_name.get(sc["create"]["name"].lower())
            if s:
                if s.get("facility_id") != self.fac:
                    raise SystemExit(f"store '{s['name']}' exists but in facility {s.get('facility_id')}")
                out[name] = s["id"]
                continue
            out[name] = None
            new.append({"_key": name, "uuid": gid(self.target, "store", name), "is_active": 1, **sc["create"]})
        self.report["plan"]["stores_new"] = [s["name"] for s in new]
        if new and "stores" in self.steps:
            ids = self.many("stores", new, lambda s: self.insert("inventory", "store", s, match_on="uuid"))
            out.update({k: v for k, v in ids.items() if v})
            if not self.dry_run:
                fresh = {s["name"].strip().lower(): s for s in self.live("inventory", "store", 1)}
                for s in new:
                    got = fresh.get(s["name"].lower())
                    if got:
                        out[s["_key"]] = got["id"]
                        if got.get("facility_id") != self.fac:
                            raise SystemExit(f"new store '{s['name']}' landed in facility {got.get('facility_id')}")
        self.store_ids = out
        return out

    # ── products ──
    def read_inventory(self):
        self.products = self.live("inventory", "product")
        self.pid = {p["id"]: p for p in self.products}
        self.batches = self.live("inventory", "batch")
        self.stock = self.live("inventory", "stock")
        self.all_cats = self.live("inventory", "product_category", 1)
        self.cats = {c["name"]: c["id"] for c in self.all_cats if c.get("facility_id") in (None, self.fac)}
        # a facility's own category wins over an org-wide one of the same name
        self.cats.update({c["name"]: c["id"] for c in self.all_cats if c.get("facility_id") == self.fac})
        units = {u["name"].strip().upper(): u["id"] for u in self.live("inventory", "unit", 1)}
        self.unit = units.get(self.cfg["unit"].upper())
        if not self.unit:
            raise SystemExit(f"unit {self.cfg['unit']} not in org {self.org}")
        log.info("org %s: %d products (%d facility %s), %d batches, %d stock rows", self.org, len(self.products),
                 sum(p.get("facility_id") == self.fac for p in self.products), self.fac, len(self.batches), len(self.stock))

    # ── mirror: the source facility's products + its categories, recreated in this facility ──
    def ensure_mirror_categories(self):
        """category id of the source facility → this facility's category of the same name (created when missing);
        org-wide categories map to themselves."""
        mf = self.cfg["mirror_of"]["facility"]
        self.cat_map = {c["id"]: c["id"] for c in self.all_cats if c.get("facility_id") is None}
        own = {c["name"]: c for c in self.all_cats if c.get("facility_id") == self.fac}
        todo = []
        for c in self.all_cats:
            if c.get("facility_id") != mf:
                continue
            if c["name"] in own:
                self.cat_map[c["id"]] = own[c["name"]]["id"]
            elif any(o["name"].strip().lower() == c["name"].strip().lower() for o in self.all_cats):
                # category names are unique per ORG (inv_product_categories_org_name_unique): the source's own
                # category is the only one that can carry that name, so the mirror shares it (prod 2026-11-24)
                self.cat_map[c["id"]] = c["id"]
            else:
                todo.append({"_key": c["id"], "uuid": gid(self.target, "category", c["id"]), "name": c["name"],
                             "description": c.get("description"), "code": c.get("code"),
                             **{k: int(bool(c.get(k))) for k in ("is_consumable", "is_drug", "is_optical")},
                             "cash_markup": c.get("cash_markup"), "credit_markup": c.get("credit_markup")})
        self.report["plan"]["categories_new"] = [c["name"] for c in todo]
        ids = self.many("categories", todo, lambda c: self.insert("inventory", "product_category", c, match_on="uuid"))
        if todo and not self.dry_run:
            fresh = {c["name"]: c for c in self.live("inventory", "product_category", 1) if c.get("facility_id") == self.fac}
            for c in todo:
                got = fresh.get(c["name"]) or ({"id": ids.get(c["_key"])} if ids.get(c["_key"]) else None)
                if got:
                    self.cat_map[c["_key"]] = got["id"]
                    self.cats[c["name"]] = got["id"]
                else:                                # could not make one: keep the source category (still valid)
                    self.cat_map[c["_key"]] = c["_key"]

    def mirror_twins(self) -> dict[str, dict]:
        """sheet key → the source facility's product for it (the one its own run used)"""
        m = self.cfg["mirror_of"]
        by_uuid = {str(p.get("uuid")).lower(): p for p in self.products if p.get("uuid")}
        src_name, org_any = defaultdict(list), defaultdict(list)
        codes = {}
        stocked = {s["product_id"] for s in self.stock if (s.get("quantity") or 0) > 0}
        for p in sorted(self.products, key=lambda p: p["id"]):
            if p.get("facility_id") == m["facility"]:
                src_name[key(p.get("generic_name"))].append(p)
            elif p.get("facility_id") is None and p["id"] in stocked:
                org_any[key(p.get("generic_name"))].append(p)
            if p.get("code"):
                codes.setdefault(str(p["code"]).strip().upper(), p)
        twins = {}
        for sheet, sd in self.data["sheets"].items():
            for r in sd["rows"]:
                k = r["code"] or f"{sheet}:{key(r['name'])}"
                t = (by_uuid.get(gid(m["target"], "product", k)) or next(iter(src_name.get(key(r["name"]), [])), None)
                     or (codes.get(r["code"]) if codes.get(r["code"]) and codes[r["code"]]["id"] in stocked else None)
                     or next(iter(org_any.get(key(r["name"]), [])), None))
                if t:
                    twins[k] = t
        return twins

    def plan_products(self):
        fac_name, org_name = defaultdict(list), defaultdict(list)
        by_uuid = {str(p.get("uuid")).lower(): p for p in self.products if p.get("uuid")}
        codes = {str(p.get("code")).strip().upper(): p for p in self.products if p.get("code")}
        stocked = defaultdict(set)                   # store → product ids holding quantity there
        for s in self.stock:
            if (s.get("quantity") or 0) > 0:
                stocked[s["store_id"]].add(s["product_id"])
        for p in sorted(self.products, key=lambda p: (not p.get("is_active", True), p["id"])):
            if p.get("facility_id") == self.fac:
                fac_name[key(p.get("generic_name"))].append(p)
            elif p.get("facility_id") is None:
                org_name[key(p.get("generic_name"))].append(p)
        sell = {clean(x["code"]).upper(): x["price"] for x in self.prices.get("pharmacy", []) if x.get("price") is not None}
        cost = {}
        for x in self.prices.get("costs", []):
            if x.get("cost") is not None:
                cost.setdefault(clean(x["code"]).upper(), x["cost"])
        cost.update(self.data.get("dental_costs", {}))
        self.product_of, new, how, votes = {}, {}, Counter(), defaultdict(Counter)
        taken_codes = set(codes)
        twins = self.mirror_twins() if self.cfg.get("mirror_of") else {}
        self.report["plan"]["mirror_twins_found"] = len(twins) if twins else None
        for sheet, sd in self.data["sheets"].items():
            store = self.store_ids.get(sheet)
            for r in sd["rows"]:
                k = r["code"] or f"{sheet}:{key(r['name'])}"
                if k in self.product_of or k in new:  # same item on two sheets → one product
                    how["same item, other sheet"] += 1
                    continue
                p = by_uuid.get(gid(self.target, "product", k))
                kind = "ours (earlier run)"
                if not p:
                    p, kind = next(iter(fac_name.get(key(r["name"]), [])), None), "facility product, same name"
                if not p and r["code"] in codes and codes[r["code"]].get("facility_id") == self.fac:
                    p, kind = codes[r["code"]], "facility product, same code"
                if not p:
                    cand = [q for q in org_name.get(key(r["name"]), []) + ([codes[r["code"]]] if r["code"] in codes else [])
                            if q.get("facility_id") is None and q["id"] in stocked.get(store, set())]
                    p, kind = next(iter(cand), None), "org product already stocked in this store"
                if not p and self.cfg.get("match_org_code"):  # copy between orgs on the same template catalogue
                    q = codes.get(r["code"]) if r["code"] else None
                    if q and q.get("facility_id") is None:
                        p, kind = q, "org product, same code"
                    else:
                        p, kind = next(iter(org_name.get(key(r["name"]), [])), None), "org product, same name"
                if p:
                    self.product_of[k] = p
                    how[kind] += 1
                    if p.get("facility_id") == self.fac and not is_drug(p.get("generic_name")):
                        votes[sheet][p.get("category_id")] += 1
                    continue
                code = r["code"] or None
                if code and code in taken_codes:
                    code = f"{code}-F{self.fac}"
                if code:
                    taken_codes.add(code)
                s, c = sell.get(r["code"]), cost.get(r["code"])
                if "price" in r:                     # stock-list sheet: the row carries its own prices
                    s, c = r["price"], r["cost"]
                new[k] = {"_key": k, "_sheet": sheet, "uuid": gid(self.target, "product", k), "generic_name": r["name"][:255],
                          "code": code, "item_no": r["code"] or None, "unit_id": self.unit, "pack_size": 1,
                          "selling_price": s or 0, "insurance_price": r.get("insurance") or self.insurance_of(s or 0),
                          "cost_price": c or 0, "trade_price": c,
                          "reorder_level": r.get("reorder"),
                          "is_active": 1, "track_batch": 1, "track_expiry": 1,
                          "description": f"Added from {sd['file']} ({self.cfg['label']})"}
                t = twins.get(k)
                if t:                                # mirror: the source facility's product, field for field
                    base = (str(t.get("code") or "").strip().upper() or r["code"] or "").replace(f"-F{self.cfg['mirror_of']['facility']}", "")
                    code = f"{base}-F{self.fac}" if base else None
                    if code and code in taken_codes:
                        code = f"{code}-{r['row']}"
                    if code:
                        taken_codes.add(code)
                    new[k].update({
                        "generic_name": t["generic_name"][:255], "code": code, "item_no": t.get("item_no") or r["code"] or None,
                        "unit_id": t.get("unit_id") or self.unit, "pack_size": t.get("pack_size") or 1,
                        "selling_price": num(t.get("selling_price")), "insurance_price": num(t.get("insurance_price")),
                        "cost_price": num(t.get("cost_price")), "trade_price": t.get("trade_price"),
                        "track_batch": int(bool(t.get("track_batch", 1))), "track_expiry": int(bool(t.get("track_expiry", 1))),
                        "requires_prescription": int(bool(t.get("requires_prescription"))),
                        "reorder_level": t.get("reorder_level"), "strength": t.get("strength"), "formulation": t.get("formulation"),
                        "_category": self.cat_map.get(t.get("category_id"), t.get("category_id")), "_twin": t["id"],
                        "description": f"Mirror of facility {self.cfg['mirror_of']['facility']} product {t['id']} "
                                       f"({self.cfg['label']})"})
                    how["new facility product (mirror)"] += 1
                    continue
                how["new facility product"] += 1
        exp_keys = {r["code"] or f"{sheet}:{key(r['name'])}" for sheet, sd in self.data["sheets"].items()
                    for r in sd["rows"] if r["expiry"]}
        counted_keys = {r["code"] or f"{sheet}:{key(r['name'])}" for sheet, sd in self.data["sheets"].items()
                        for r in sd["rows"] if r["qty"] > 0}
        drug_cat = self.cats.get(self.cfg.get("drug_category", "PHARMACY"))
        for k, p in new.items():
            sheet = p.pop("_sheet")
            if "_category" in p:                     # mirror copy: category + flags come from the twin
                p["category_id"] = p.pop("_category")
                p.pop("_twin", None)
                continue
            fb = self.cats.get(self.cfg["fallback_category"][sheet])
            if sheet == "pharmacy" and is_drug(p["generic_name"]) and drug_cat:
                p["category_id"] = drug_cat
            else:                                    # the non-drug category the sheet's matched products mostly use
                p["category_id"] = (votes[sheet].most_common(1)[0][0] if votes[sheet] else None) or fb
            # optical goods never expire; drugs always track expiry; anything else counted without a date doesn't
            if sheet == "optical":
                p["track_expiry"] = 0
            elif is_drug(p["generic_name"]) or k in exp_keys:
                p["track_expiry"] = 1
            else:
                p["track_expiry"] = 0 if k in counted_keys else 1
        self.new_products = list(new.values())
        cat_name = {v: n for n, v in self.cats.items()}
        self.report["plan"].update(products_by=dict(how), products_new=len(new),
                                   products_new_by_category=dict(Counter(cat_name.get(p["category_id"], p["category_id"])
                                                                         for p in new.values())),
                                   products_new_without_price=sum(1 for p in new.values() if not p["selling_price"]),
                                   products_new_code_suffixed=sum(1 for p in new.values() if p["code"] and p["code"].endswith(f"-F{self.fac}")))
        self.report["detail"]["new_products"] = self.new_products

    def insurance_of(self, sell: float) -> float:
        """the insurance price for a cash (selling) price: cfg insurance_factor × it, else the same"""
        return round(num(sell) * self.cfg.get("insurance_factor", 1), 2)

    def run_sheet_prices(self):
        """stock-list sheet (cfg sheet_prices): a facility product the sheet matched gets the sheet's selling price,
        cost and reorder level where they differ (old values in the report). Org-wide products are never edited."""
        upd, seen, stock_upd = [], set(), []
        self.stock_by_pid = defaultdict(list)
        for s in self.stock:
            self.stock_by_pid[s["product_id"]].append(s)
        for sheet, sd in self.data["sheets"].items():
            for r in sd["rows"]:
                p = self.product_of.get(r["code"] or f"{sheet}:{key(r['name'])}")
                mine = p and (p.get("facility_id") == self.fac or self.cfg.get("single_facility_org"))
                if not mine or not p.get("id") or p["id"] in seen or "price" not in r:
                    continue
                seen.add(p["id"])
                want = {"selling_price": r["price"], "insurance_price": r.get("insurance") or self.insurance_of(r["price"]),
                        "cost_price": r["cost"], "reorder_level": r["reorder"]}
                if self.cfg.get("skip_zero_prices"):     # a 0 in the source is "no price", not a price to copy
                    want = {f: v for f, v in want.items() if v}
                    if not want:
                        continue
                have = {"selling_price": num(p.get("selling_price")), "insurance_price": num(p.get("insurance_price")),
                        "cost_price": num(p.get("cost_price")), "reorder_level": int(num(p.get("reorder_level")))}
                diff = {f: v for f, v in want.items() if have[f] != v}
                if "selling_price" not in want:      # no source price: the stock rows keep theirs
                    if diff:
                        upd.append({"_key": p["id"], "id": p["id"], "name": p.get("generic_name"), "row": r["row"],
                                    "before": {f: have[f] for f in diff}, "data": diff})
                    continue
                if diff:
                    upd.append({"_key": p["id"], "id": p["id"], "name": p.get("generic_name"), "row": r["row"],
                                "before": {f: have[f] for f in diff}, "data": diff})
                # the product's stock rows carry their own selling / insurance price (the stock this loader added)
                for s in getattr(self, "stock_by_pid", {}).get(p["id"], []):
                    sd_ = {}
                    if s.get("selling_price") is not None and num(s.get("selling_price")) != r["price"]:
                        sd_["selling_price"] = r["price"]
                    if s.get("insurance_price") is not None and num(s.get("insurance_price")) != want["insurance_price"]:
                        sd_["insurance_price"] = want["insurance_price"]
                    if sd_:
                        stock_upd.append({"_key": f"stock|{s['id']}", "id": s["id"], "name": p.get("generic_name"),
                                          "before": {f: num(s.get(f)) for f in sd_}, "data": sd_})
        self.report["plan"]["product_price_updates"] = len(upd)
        self.report["plan"]["product_price_updates_by_field"] = dict(Counter(f for u in upd for f in u["data"]))
        self.report["plan"]["stock_row_price_updates"] = len(stock_upd)
        self.report["detail"]["product_price_updates"] = upd
        for u in upd[:5] + stock_upd[:3]:
            log.info("  price update %s: %s → %s", u["name"], u["before"], u["data"])
        if "products" in self.steps:
            self.many("product_price_updates", upd, lambda u: self.update("inventory", "product", u["id"], u["data"]))
            self.many("stock_row_price_updates", stock_upd, lambda u: self.update("inventory", "stock", u["id"], u["data"]))

    def run_products(self):
        self.plan_products()
        if self.cfg.get("sheet_prices"):
            self.run_sheet_prices()
        if "products" not in self.steps or not self.new_products:
            return
        ids = self.many("products", self.new_products, lambda p: self.insert("inventory", "product", p))
        if not self.dry_run:
            fresh = {str(p.get("uuid")).lower(): p for p in self.live("inventory", "product") if p.get("uuid")}
            for p in self.new_products:
                got = fresh.get(p["uuid"])
                if got:
                    if got.get("facility_id") != self.fac:
                        self.report["failures"].append({"kind": "products", "key": p["_key"],
                                                        "error": f"landed in facility {got.get('facility_id')}"})
                    self.product_of[p["_key"]] = got
        else:
            for p in self.new_products:              # dry run: placeholders so the stock plan can be counted
                self.product_of[p["_key"]] = {"id": None, "uuid": p["uuid"], "cost_price": p["cost_price"],
                                              "track_expiry": p["track_expiry"],
                                              "selling_price": p["selling_price"], "insurance_price": p["insurance_price"],
                                              "generic_name": p["generic_name"]}

    # ── stock ──
    def run_stock(self):
        cfg, date = self.cfg, self.data["count_date"]
        user = self.c.user_id
        if not user:
            raise SystemExit("login user id unknown (stock movements need user_id)")
        batch_by = {(b["product_id"], b["store_id"], clean(b["batch_no"])): b for b in self.batches}
        stock_by_batch = {(s["product_id"], s["store_id"], s.get("batch_id")): s for s in self.stock}
        held = defaultdict(list)                     # (product, store) → batches with quantity
        for b in self.batches:
            if (b.get("quantity_available") or 0) > 0:
                held[(b["product_id"], b["store_id"])].append(b)
        # quantity before this count = V3 now minus what this loader's own batches added (a re-run keeps the
        # stock-take lines' expected / variance as first recorded)
        ours = {gid(self.target, "batch", f"{sheet}|{r['code'] or sheet + ':' + key(r['name'])}|"
                                          f"{r['batch_no'] or cfg['prefix'] + '-' + date.replace('-', '') + '-' + str(r['code'] or r['row'])}")
                for sheet, sd in self.data["sheets"].items() for r in sd["rows"]}
        own_batch = {b["id"]: int(b.get("quantity_available") or 0) for b in self.batches if str(b.get("uuid")).lower() in ours}
        qty_now = defaultdict(int)
        for s in self.stock:
            if s.get("batch_id") not in own_batch:
                qty_now[(s["product_id"], s["store_id"])] += int(s.get("quantity") or 0)
        self.report["plan"]["own_batches_already_in_v3"] = len(own_batch)
        new_b, upd_b, same, zeroed, take_items, no_exp, no_exp_off = [], [], 0, [], defaultdict(list), [], {}
        for sheet, sd in self.data["sheets"].items():
            store = self.store_ids.get(sheet)
            for r in sd["rows"]:
                k = r["code"] or f"{sheet}:{key(r['name'])}"
                p = self.product_of.get(k)
                if not p:
                    self.report["failures"].append({"kind": "stock", "key": k, "error": "no product"})
                    continue
                pid = p.get("id")
                before = qty_now.get((pid, store), 0) if pid else 0
                take_items[sheet].append({"k": k, "p": p, "r": r, "expected": before})
                cost, sell = num(p.get("cost_price")), num(p.get("selling_price")) or None
                if r["qty"] > 0:
                    bno = r["batch_no"] or f"{cfg['prefix']}-{date.replace('-', '')}-{r['code'] or r['row']}"
                    b = batch_by.get((pid, store, bno)) if pid else None
                    if b and int(b.get("quantity_available") or 0) == r["qty"]:
                        same += 1
                        continue
                    if r["expiry"] is None and p.get("track_expiry") in (1, True):
                        no_exp.append(f"{sheet}: {r['name']} x{r['qty']}")
                        if pid and p.get("facility_id") == self.fac and not is_drug(r["name"]):
                            no_exp_off[pid] = r["name"]     # frames, lenses, ejectors: stop tracking expiry
                    note = (f"{cfg['label']} ({sd['file']} row {r['row']})" +
                            ("" if r["batch_no"] else "; no batch no. on the sheet") +
                            ("" if r["expiry"] else "; no expiry on the sheet"))
                    if b and cfg.get("never_recount"):     # dispensing facility: V3's quantity is the truth now
                        same += 1
                        continue
                    if b:
                        upd_b.append({"_key": f"{sheet}|{k}|{bno}", "batch": b, "p": p, "store": store, "qty": r["qty"],
                                      "before": int(b.get("quantity_available") or 0), "note": note, "cost": cost})
                    else:
                        new_b.append({"_key": f"{sheet}|{k}|{bno}", "p": p, "store": store, "qty": r["qty"], "bno": bno,
                                      "expiry": r["expiry"], "cost": cost, "sell": sell, "note": note})
                elif pid and held.get((pid, store)) and not cfg.get("never_recount"):
                    for b in held[(pid, store)]:
                        zeroed.append({"_key": f"{sheet}|{k}|{b['batch_no']}|zero", "batch": b, "p": p, "store": store,
                                       "qty": 0, "before": int(b.get("quantity_available") or 0), "cost": cost,
                                       "note": f"{cfg['label']}: counted 0 ({sd['file']} row {r['row']})"})
        self.report["plan"].update(batches_new=len(new_b), units_new=sum(x["qty"] for x in new_b),
                                   batches_recount=len(upd_b), batches_zeroed=len(zeroed),
                                   units_zeroed=sum(x["before"] for x in zeroed), batches_unchanged=same,
                                   counted_without_expiry_on_expiry_tracked=len(no_exp),
                                   products_expiry_tracking_off=len(no_exp_off),
                                   stock_take_items={s: len(v) for s, v in take_items.items()})
        self.report["detail"].update(
            counted_without_expiry=no_exp,
            batches_recount=[{"key": x["_key"], "before": x["before"], "after": x["qty"]} for x in upd_b],
            batches_zeroed=[{"key": x["_key"], "product": x["p"].get("generic_name"), "before": x["before"]} for x in zeroed])
        if self.dry_run:
            for kind, xs in (("new batch", new_b), ("recount", upd_b), ("zero", zeroed)):
                for x in xs[:3]:
                    log.info("  dry-run %s: %s", kind, json.dumps({k: v for k, v in x.items() if k not in ("p", "batch")}, default=str))
            return

        self.many("expiry_tracking_off", [{"_key": pid, "id": pid} for pid in no_exp_off],
                  lambda x: self.update("inventory", "product", x["id"], {"track_expiry": 0}))

        # 1. one completed stock take per store (insert-only model: the uuid makes a re-run match it)
        take_ids = {}
        for sheet, items in take_items.items():
            store, sc = self.store_ids[sheet], cfg["sheets"][sheet]
            ref = f"{cfg['prefix']}-{sc['code']}-{date.replace('-', '')}"
            ok, rid, err = self.insert("inventory", "stock_take", {
                "uuid": gid(self.target, "stock_take", sheet), "reference_number": ref, "store_id": store,
                "initiated_by": user, "completed_by": user, "status": "completed", "started_at": self.when,
                "completed_at": self.when, "notes": f"{cfg['label']}: {self.data['sheets'][sheet]['file']} "
                                                   f"({len(items)} lines) loaded by stock_take_to_v3"}, match_on="uuid")
            if not ok or not rid:
                raise SystemExit(f"stock take {ref}: {err or 'no id returned'}")
            take_ids[sheet] = rid
            log.info("stock take %s → id %s", ref, rid)
        self.report["result"]["stock_takes"] = take_ids

        def mv(x, b_id, delta, opening, closing, sheet):
            p = x["p"]
            return {"uuid": gid(self.target, "movement", x["_key"]), "product_id": p["id"], "batch_id": b_id,
                    "batch_no": x.get("bno") or x["batch"]["batch_no"], "expiry_date": x.get("expiry") or (str((x.get("batch") or {}).get("expiry_date") or "")[:10] or None),
                    "type": "adjustment", "direction": "in" if delta >= 0 else "out", "to_store_id": x["store"] if delta >= 0 else None,
                    "from_store_id": None if delta >= 0 else x["store"], "quantity": abs(delta), "unit_cost": x["cost"],
                    "total_value": round(abs(delta) * x["cost"], 2), "opening_balance": opening, "closing_balance": closing,
                    "reference_type": "stock_take", "reference_id": take_ids.get(sheet),
                    "idempotency_key": f"stock_take_to_v3:{self.org}:{x['_key']}"[:191], "user_id": user, "done_by": user,
                    "reason": "Stock take", "notes": x["note"], "created_at": self.when, "updated_at": self.when}

        # 2. new batches → stock rows → movements
        def put_new(x):
            sheet = x["_key"].split("|")[0]
            ok, b_id, err = self.insert("inventory", "batch", {
                "uuid": gid(self.target, "batch", x["_key"]), "batch_no": x["bno"][:255], "product_id": x["p"]["id"],
                "store_id": x["store"], "expiry_date": x["expiry"], "cost_price": x["cost"], "selling_price": x["sell"],
                "quantity_received": x["qty"], "quantity_available": x["qty"], "status": "active", "notes": x["note"]})
            if not ok:
                return False, None, f"batch: {err}"
            if not b_id:
                return False, None, "batch: no id returned"
            ok, s_id, err = self.insert("inventory", "stock", {
                "uuid": gid(self.target, "stock", x["_key"]), "product_id": x["p"]["id"], "store_id": x["store"],
                "batch_id": b_id, "quantity": x["qty"], "available_quantity": x["qty"], "reserved_quantity": 0,
                "average_cost": x["cost"], "total_value": round(x["qty"] * x["cost"], 2), "selling_price": x["sell"],
                "insurance_price": num(x["p"].get("insurance_price")) or x["sell"]})
            if not ok:
                return False, None, f"stock (batch {b_id} made): {err}"
            ok, _, err = self.insert("inventory", "stock_movement", mv(x, b_id, x["qty"], 0, x["qty"], sheet))
            x["batch_id"] = b_id
            return ok, b_id, None if ok else f"movement (batch {b_id}, stock {s_id} made): {err}"
        self.many("new_batches", new_b, put_new)

        # 3. recounts and zeroes: batch + its stock row set to the count, movement = the difference
        def put_count(x):
            sheet, b = x["_key"].split("|")[0], x["batch"]
            ok, _, err = self.update("inventory", "batch", b["id"], {"quantity_available": x["qty"],
                                                                      "status": "active" if x["qty"] else "depleted"})
            if not ok:
                return False, None, f"batch: {err}"
            s = stock_by_batch.get((b["product_id"], b["store_id"], b["id"]))
            if s:
                ok, _, err = self.update("inventory", "stock", s["id"], {
                    "quantity": x["qty"], "available_quantity": max(x["qty"] - int(s.get("reserved_quantity") or 0), 0),
                    "total_value": round(x["qty"] * num(s.get("average_cost") or x["cost"]), 2)})
                if not ok:
                    return False, None, f"stock: {err}"
            x["batch_id"] = b["id"]
            ok, _, err = self.insert("inventory", "stock_movement", mv(x, b["id"], x["qty"] - x["before"], x["before"], x["qty"], sheet))
            return ok, b["id"], None if ok else f"movement: {err}"
        self.many("recounted_batches", upd_b, put_count)
        self.many("zeroed_batches", zeroed, put_count)

        # 4. stock take lines: one per sheet row
        by_key = {x["_key"].split("|")[1]: x for x in new_b + upd_b}
        own_batch_id = {(b["product_id"], b["store_id"], clean(b["batch_no"])): b["id"] for b in self.batches}
        lines = []
        for sheet, items in take_items.items():
            for it in items:
                x, r = by_key.get(it["k"]), it["r"]
                # counted line without a sheet batch no. → the generated one its batch carries (user: batch nos. matter)
                gen_bno = r["batch_no"] or (f"{cfg['prefix']}-{date.replace('-', '')}-{r['code'] or r['row']}"
                                            if r["qty"] > 0 else None)
                lines.append({"_key": f"{sheet}|{it['k']}", "uuid": gid(self.target, "stock_take_item", f"{sheet}|{it['k']}"),
                              "stock_take_id": take_ids[sheet], "product_id": it["p"]["id"],
                              "batch_id": (x or {}).get("batch_id") or own_batch_id.get((it["p"]["id"], self.store_ids[sheet], gen_bno)),
                              "counted_batch_no": gen_bno,
                              "counted_expiry_date": r["expiry"], "expected_quantity": it["expected"],
                              "counted_quantity": r["qty"], "variance": r["qty"] - it["expected"],
                              "is_reconciled": 1, "is_unexpected": 0, "notes": r["notes"]})
        self.many("stock_take_items", lines, lambda l: self.insert("inventory", "stock_take_item", l, match_on="uuid"))

    # ── per-store base rows ──
    def run_store_scope(self):
        """each scoped store lists exactly its sheet's products: missing base rows added, other base rows moved to the
        (inactive) parking store. Batch rows (counted stock) are never moved."""
        scope, park = self.cfg["store_scope"], self.cfg["parking_store"]
        stores = {s["name"]: s for s in self.live("inventory", "store", 1)
                  if s.get("is_active", True) and s.get("facility_id") == self.fac}
        missing_st = [n for n in scope if n not in stores]
        if missing_st:
            raise SystemExit(f"stores not found in facility {self.fac}: {missing_st}")
        live = [p for p in self.products if p.get("is_active", True)]
        by_uuid = {str(p.get("uuid")).lower(): p for p in live if p.get("uuid")}
        by_name, by_code = {}, {}
        for p in sorted(live, key=lambda p: p["id"]):
            if p.get("facility_id") == self.fac:
                by_name.setdefault(key(p.get("generic_name")), p)
                if p.get("code"):
                    by_code.setdefault(str(p["code"]).upper(), p)
        allowed, unmatched = defaultdict(set), []
        for sheet, sd in self.data["sheets"].items():
            for r in sd["rows"]:
                k = r["code"] or f"{sheet}:{key(r['name'])}"
                p = (by_uuid.get(gid(self.target, "product", k)) or by_name.get(key(r["name"]))
                     or by_code.get(r["code"]) or by_code.get(f"{r['code']}-F{self.fac}"))
                if p and p.get("facility_id") == self.fac:
                    allowed[sheet].add(p["id"])
                else:
                    unmatched.append(f"{sheet}: {r['name']}")
        moves, adds, keep = [], [], Counter()
        for name, sheet in scope.items():
            st = stores[name]["id"]
            ok_ids = allowed[sheet] if sheet else set()
            have = set()
            for s in self.stock:
                if s["store_id"] != st:
                    continue
                if s.get("batch_id") or (s.get("quantity") or 0):
                    have.add(s["product_id"])        # counted stock stays where it is
                    continue
                if s["product_id"] in ok_ids and s["product_id"] not in have:
                    have.add(s["product_id"])
                    keep[name] += 1
                else:                                # not this store's item (or a second base row): out of sight
                    moves.append({"_key": f"{name}|{s['id']}", "id": s["id"], "data": {"store_id": park}})
            for pid in sorted(ok_ids - have):
                adds.append({"_key": f"{pid}|{st}", "uuid": gid(self.target, "scope_row", f"{pid}|{st}"),
                             "product_id": pid, "store_id": st, "quantity": 0, "available_quantity": 0,
                             "reserved_quantity": 0, "average_cost": 0, "total_value": 0})
        self.report["plan"].update(scope_expected={n: len(allowed[s]) if s else 0 for n, s in scope.items()},
                                   scope_rows_kept=dict(keep), scope_rows_move_out=len(moves),
                                   scope_rows_move_out_by_store=dict(Counter(m["_key"].split("|")[0] for m in moves)),
                                   scope_rows_add=len(adds), scope_unmatched_sheet_rows=unmatched[:20])
        if self.dry_run:
            return
        # canary: move 3, confirm the gateway really changed store_id before moving the rest
        first, rest = moves[:3], moves[3:]
        self.many("scope_move_canary", first, lambda m: self.update("inventory", "stock", m["id"], m["data"]))
        if first:
            check = {s["id"]: s for s in self.live("inventory", "stock") if s["id"] in {m["id"] for m in first}}
            if any(check.get(m["id"], {}).get("store_id") != park for m in first):
                raise SystemExit(f"stock store_id update did not take: {[(i, c.get('store_id')) for i, c in check.items()]}")
        self.many("scope_move_out", rest, lambda m: self.update("inventory", "stock", m["id"], m["data"]))
        self.many("scope_add", adds, lambda r: self.insert("inventory", "stock", r))
        fresh = [s for s in self.live("inventory", "stock") if s["store_id"] in {stores[n]["id"] for n in scope}]
        listed = {n: len({s["product_id"] for s in fresh if s["store_id"] == stores[n]["id"]}) for n in scope}
        self.report["result"]["products_listed_per_store"] = listed
        exp = self.report["plan"]["scope_expected"]
        bad = {n: (listed[n], exp[n]) for n in scope if listed[n] != exp[n]}
        if bad:
            self.report["failures"].append({"kind": "store_scope", "key": "counts", "error": f"listed vs sheet: {bad}"})

    def dedupe_batches(self):
        """sheet store holds more than the count: keep the stock-take batch (sheet / generated batch no.) when it alone
        holds exactly the count; the other batch rows of that product in that store → 0, with an adjustment-out."""
        scope = {sheet: n for n, sheet in (self.cfg.get("store_scope") or {}).items() if sheet}
        stores = {s["name"]: s["id"] for s in self.live("inventory", "store", 1)
                  if s.get("is_active", True) and s.get("facility_id") == self.fac}
        live = [p for p in self.products if p.get("is_active", True) and p.get("facility_id") == self.fac]
        by_uuid = {str(p.get("uuid")).lower(): p for p in live if p.get("uuid")}
        by_name = {}
        for p in sorted(live, key=lambda p: p["id"]):
            by_name.setdefault(key(p.get("generic_name")), p)
        batches = {b["id"]: b for b in self.batches}
        rows = defaultdict(list)
        for s in self.stock:
            if (s.get("quantity") or 0) > 0 and s.get("batch_id"):
                rows[(s["store_id"], s["product_id"])].append(s)
        date, user = self.data["count_date"], self.c.user_id
        zero = []
        for sheet, sd in self.data["sheets"].items():
            st = stores.get(scope.get(sheet))
            for r in sd["rows"]:
                if r["qty"] <= 0:
                    continue
                k = r["code"] or f"{sheet}:{key(r['name'])}"
                p = by_uuid.get(gid(self.target, "product", k)) or by_name.get(key(r["name"]))
                if not p or not st:
                    continue
                rs = rows.get((st, p["id"]), [])
                total = sum(int(s["quantity"]) for s in rs)
                if total <= r["qty"] or len(rs) < 2:
                    continue
                want_b = r["batch_no"] or f"{self.cfg['prefix']}-{date.replace('-', '')}-{r['code'] or r['row']}"
                keep = [s for s in rs if clean(batches.get(s["batch_id"], {}).get("batch_no")) == want_b]
                if len(keep) != 1 or int(keep[0]["quantity"]) != r["qty"]:
                    continue                         # not the clear-cut duplicate: leave for a person to look at
                for s in rs:
                    if s["id"] != keep[0]["id"]:
                        zero.append({"_key": f"{sheet}|{k}|{s['id']}", "stock": s, "batch": batches.get(s["batch_id"]),
                                     "product": p, "store": st, "before": int(s["quantity"])})
        self.report["plan"]["duplicate_batches_to_zero"] = len(zero)
        self.report["detail"]["duplicate_batches_to_zero"] = [
            {"key": z["_key"], "product": z["product"].get("generic_name"), "batch_no": (z["batch"] or {}).get("batch_no"),
             "before": z["before"]} for z in zero]
        if self.dry_run:
            return

        def put(z):
            s, b = z["stock"], z["batch"]
            ok, _, err = self.update("inventory", "stock", s["id"], {"quantity": 0, "available_quantity": 0, "total_value": 0})
            if not ok:
                return False, None, f"stock: {err}"
            if b:
                ok, _, err = self.update("inventory", "batch", b["id"], {"quantity_available": 0, "status": "depleted"})
                if not ok:
                    return False, None, f"batch: {err}"
            return self.insert("inventory", "stock_movement", {
                "uuid": gid(self.target, "dedupe_movement", z["_key"]), "product_id": z["product"]["id"],
                "batch_id": (b or {}).get("id"), "batch_no": (b or {}).get("batch_no"), "type": "adjustment",
                "direction": "out", "from_store_id": z["store"], "quantity": z["before"],
                "opening_balance": z["before"], "closing_balance": 0, "reference_type": "stock_take",
                "idempotency_key": f"stock_take_to_v3:dedupe:{z['_key']}"[:191], "user_id": user, "done_by": user,
                "reason": "Duplicate of the 23.11 stock-take batch", "notes": "stock moved in the app on 2026-11-24 "
                "landed on top of the loaded stock-take batch; zeroed so the store matches the count"})
        self.many("duplicate_batches_zeroed", zero, put)

    def run_departments(self):
        cfg_sd, scope = self.cfg.get("store_departments"), self.cfg.get("store_scope") or {}
        if not cfg_sd:
            log.info("no store_departments for %s", self.target)
            return
        stores = {s["name"]: s for s in self.live("inventory", "store", 1)
                  if s.get("is_active", True) and s.get("facility_id") == self.fac}
        deps = {d["code"]: d for d in self.live("core", "departments", 1) if d.get("code")}
        dep_of_store, new_deps, store_upd = {}, [], []
        for name, spec in cfg_sd.items():
            st = stores.get(name)
            if not st:
                raise SystemExit(f"store {name} not found in facility {self.fac}")
            if "id" in spec:
                dep_of_store[name] = spec["id"]
            else:
                ex = deps.get(spec["create"]["code"])
                if ex:
                    dep_of_store[name] = ex["id"]
                else:
                    new_deps.append({"_key": name, "uuid": gid(self.target, "department", spec["create"]["code"]),
                                     **spec["create"]})
        ids = self.many("departments_new", new_deps, lambda d: self.insert("core", "departments", d, match_on="uuid"))
        if new_deps and not self.dry_run:
            deps = {d["code"]: d for d in self.live("core", "departments", 1) if d.get("code")}
            for d in new_deps:
                got = deps.get(d["code"])
                if got:
                    if got.get("facility_id") not in (self.fac, None):
                        raise SystemExit(f"department {d['name']} landed in facility {got.get('facility_id')}")
                    dep_of_store[d["_key"]] = got["id"]
        for name, dep in dep_of_store.items():
            if dep and stores[name].get("department_id") != dep:
                store_upd.append({"_key": name, "id": stores[name]["id"], "data": {"department_id": dep}})
        self.many("store_departments", store_upd, lambda u: self.update("inventory", "store", u["id"], u["data"]))
        # product → department of its store (counted store first)
        live = [p for p in self.products if p.get("is_active", True) and p.get("facility_id") == self.fac]
        by_uuid = {str(p.get("uuid")).lower(): p for p in live if p.get("uuid")}
        by_name, by_code = {}, {}
        for p in sorted(live, key=lambda p: p["id"]):
            by_name.setdefault(key(p.get("generic_name")), p)
            if p.get("code"):
                by_code.setdefault(str(p["code"]).upper(), p)
        store_of_sheet = {sheet: n for n, sheet in scope.items() if sheet}
        want, counted = {}, set()
        for sheet, sd in self.data["sheets"].items():
            dep = dep_of_store.get(store_of_sheet.get(sheet))
            for r in sd["rows"]:
                k = r["code"] or f"{sheet}:{key(r['name'])}"
                p = (by_uuid.get(gid(self.target, "product", k)) or by_name.get(key(r["name"]))
                     or by_code.get(r["code"]) or by_code.get(f"{r['code']}-F{self.fac}"))
                if not p or not dep:
                    continue
                if p["id"] not in want or (r["qty"] > 0 and p["id"] not in counted):
                    want[p["id"]] = dep
                if r["qty"] > 0:
                    counted.add(p["id"])
        cur = {p["id"]: p.get("department_id") for p in live}
        prod_upd = [{"_key": pid, "id": pid, "data": {"department_id": dep}} for pid, dep in want.items() if cur.get(pid) != dep]
        self.report["plan"].update(departments_new=[d["name"] for d in new_deps],
                                   store_departments=[f"{u['_key']} → {u['data']['department_id']}" for u in store_upd],
                                   products_department_update=len(prod_upd),
                                   products_by_department=dict(Counter(want.values())),
                                   products_without_department=len([p for p in live if p["id"] not in want]))
        self.many("product_departments", prod_upd, lambda u: self.update("inventory", "product", u["id"], u["data"]))

    def run_verify(self):
        """read-only, record by record: every sheet row vs the facility's stores (product once, quantity, batch no.,
        expiry, right store, nothing in the wrong store, no duplicate batch rows)."""
        if self.cfg.get("format") == "stock_list":
            return self.run_verify_stock_list()
        live = [p for p in self.products if p.get("is_active", True)]
        mine = [p for p in live if p.get("facility_id") == self.fac]
        dup_names = {n: k for n, k in Counter(key(p.get("generic_name")) for p in mine).items() if k > 1}
        visible_org = [p for p in live if p.get("facility_id") is None]
        by_uuid = {str(p.get("uuid")).lower(): p for p in mine if p.get("uuid")}
        by_name, by_code = defaultdict(list), {}
        for p in mine:
            by_name[key(p.get("generic_name"))].append(p)
            if p.get("code"):
                by_code.setdefault(str(p["code"]).upper(), p)
        stores = {s["name"]: s["id"] for s in self.live("inventory", "store", 1)
                  if s.get("is_active", True) and s.get("facility_id") == self.fac}
        where = {sheet: stores.get(n) for n, sheet in (self.cfg.get("store_scope") or {}).items() if sheet}
        batches = {b["id"]: b for b in self.batches}
        pos = defaultdict(list)                      # (store, product) → stock rows with quantity
        for s in self.stock:
            if (s.get("quantity") or 0) > 0:
                pos[(s["store_id"], s["product_id"])].append(s)
        res, issues, dispensed = Counter(), [], []
        expected_pos = set()
        for sheet, sd in self.data["sheets"].items():
            st = where.get(sheet)
            for r in sd["rows"]:
                k = r["code"] or f"{sheet}:{key(r['name'])}"
                p = (by_uuid.get(gid(self.target, "product", k)) or (by_name.get(key(r["name"])) or [None])[0]
                     or by_code.get(r["code"]) or by_code.get(f"{r['code']}-F{self.fac}"))
                if not p:
                    res["no product"] += 1; issues.append(f"{sheet} row {r['row']} {r['name']}: no product"); continue
                rows = pos.get((st, p["id"]), [])
                qty = sum(int(s.get("quantity") or 0) for s in rows)
                if r["qty"] > 0:
                    expected_pos.add((st, p["id"]))
                    want_b = r["batch_no"] or f"{self.cfg['prefix']}-{self.data['count_date'].replace('-', '')}-{r['code'] or r['row']}"
                    bs = [batches.get(s.get("batch_id")) or {} for s in rows]
                    bnos = [clean(b.get("batch_no")) for b in bs]
                    exps = [local_date(b.get("expiry_date")) for b in bs]
                    prob = []
                    if qty > r["qty"]:
                        prob.append(f"qty {qty} above the sheet's {r['qty']}")
                    elif qty < r["qty"]:
                        res["below sheet (dispensed)"] += 1
                        dispensed.append(f"{sheet} row {r['row']} {r['name']}: {qty} of {r['qty']}")
                    if want_b not in bnos:
                        prob.append(f"batch {bnos}≠{want_b}")
                    if len(bnos) != len(set(bnos)):
                        prob.append(f"duplicate batch rows {bnos}")
                    if r["expiry"] and r["expiry"] not in exps:
                        prob.append(f"expiry {exps}≠{r['expiry']}")
                    if prob:
                        res["mismatch"] += 1; issues.append(f"{sheet} row {r['row']} {r['name']}: {'; '.join(prob)}")
                    else:
                        res["ok"] += 1
                elif qty and not self.cfg.get("never_recount"):
                    res["mismatch"] += 1; issues.append(f"{sheet} row {r['row']} {r['name']}: counted 0 but store holds {qty}")
                elif qty:
                    res["counted 0, stock received since"] += 1
                else:
                    res["ok (0)"] += 1
        # stock in a SHEET store that its sheet doesn't count (stores without a sheet — e.g. the Laboratory Store the
        # team stocked directly — are not judged)
        stray = [(sid, pid) for (sid, pid) in pos if sid in set(where.values()) and (sid, pid) not in expected_pos]
        other = Counter(sname for (sid, pid) in pos for sname in [{v: k for k, v in stores.items()}.get(sid)]
                        if sid not in set(where.values()) and sname)
        log.info("stock in stores without a sheet (not judged): %s", dict(other))
        sname = {v: k for k, v in stores.items()}
        pname = {p["id"]: p.get("generic_name") for p in self.products}
        self.report["plan"].update(verify_rows=dict(res), verify_stock_not_on_sheet=len(stray),
                                   verify_duplicate_product_names=len(dup_names),
                                   verify_org_wide_products_visible=len(visible_org))
        self.report["detail"]["verify_dispensed"] = dispensed[:300]
        log.info("verify_dispensed (below the 23.11 count — dispensing): %s", json.dumps(dispensed[:300]))
        self.report["detail"].update(verify_issues=issues[:200],
                                     verify_stray=[f"{sname.get(s)}: {pname.get(p)}" for s, p in stray[:100]],
                                     verify_dup_names=list(dup_names.items())[:100])
        for k in ("verify_issues", "verify_stray", "verify_dup_names"):
            log.info("%s: %s", k, json.dumps(self.report["detail"][k], default=str))
        n = res["mismatch"] + res["no product"] + len(stray) + len(dup_names) + len(visible_org)
        if n:
            self.report["failures"].append({"kind": "verify", "key": "stock", "error": f"{n} issues (see log)"})

    def run_sheet_base_rows(self):
        """every sheet product gets a base stock row (batch NULL, qty 0) in each cfg base_row_stores store it has no
        row in, so items counted 0 are listed there too (the app shows a product in a store only through a row)."""
        by_uuid = {str(p.get("uuid")).lower(): p for p in self.products if p.get("uuid")}
        pids = set()
        for sheet, sd in self.data["sheets"].items():
            for r in sd["rows"]:
                k = r["code"] or f"{sheet}:{key(r['name'])}"
                p = by_uuid.get(gid(self.target, "product", k)) or getattr(self, "product_of", {}).get(k)
                if p and p.get("id"):
                    pids.add(p["id"])
        have = {(s["product_id"], s["store_id"]) for s in self.stock}
        rows = [{"_key": f"{pid}|{st}", "uuid": gid(self.target, "base_row", f"{pid}|{st}"), "product_id": pid,
                 "store_id": st, "quantity": 0, "available_quantity": 0, "reserved_quantity": 0, "average_cost": 0,
                 "total_value": 0}
                for pid in sorted(pids) for st in self.cfg["base_row_stores"] if (pid, st) not in have]
        self.report["plan"].update(base_row_products=len(pids), base_rows_missing=len(rows))
        self.many("base_rows", rows, lambda r: self.insert("inventory", "stock", r))

    def run_store_rows(self):
        if self.cfg.get("store_scope"):              # scoped facility: each store lists only its sheet
            return self.run_store_scope()
        if self.cfg.get("base_row_stores"):          # only the sheet's products, only in the listed stores
            return self.run_sheet_base_rows()
        """A product shows in a store only through a base stock row (batch NULL, quantity 0) — the app makes one in
        every store when a product is created; products made through the gateway had none, so Dennis could not find
        e.g. PARACETAMOL 500MG TABS (1,030 units in Pharmacy) — 2026-11-24. Adds the missing base rows for every active
        facility product, and every product holding stock, in every store of the facility (and the org-wide stores)."""
        stores = [s for s in self.live("inventory", "store", 1)
                  if s.get("is_active", True) and s.get("facility_id") in (None, self.fac)]
        stocked = {s["product_id"] for s in self.stock if (s.get("quantity") or 0) > 0}
        prods = [p for p in self.products if p.get("is_active", True)
                 and (p.get("facility_id") == self.fac or (p.get("facility_id") is None and p["id"] in stocked))]
        have = {(s["product_id"], s["store_id"]) for s in self.stock if not s.get("batch_id")}
        rows = [{"_key": f"{p['id']}|{st['id']}", "uuid": gid(self.target, "base_row", f"{p['id']}|{st['id']}"),
                 "product_id": p["id"], "store_id": st["id"], "quantity": 0, "available_quantity": 0,
                 "reserved_quantity": 0, "average_cost": 0, "total_value": 0}
                for p in prods for st in stores if (p["id"], st["id"]) not in have]
        self.report["plan"].update(base_row_stores=[f"{s['id']} {s['name']}" for s in stores], base_row_products=len(prods),
                                   base_rows_missing=len(rows),
                                   base_rows_missing_by_store=dict(Counter(r["store_id"] for r in rows)))
        self.many("base_rows", rows, lambda r: self.insert("inventory", "stock", r))

    # ── facility tidy-up: exact store list, no template / duplicate products, sheet names ──
    def run_tidy(self):
        t = self.cfg.get("tidy")
        if not t:
            log.info("no tidy plan for %s", self.target)
            return
        stores = {s["id"]: s for s in self.live("inventory", "store", 1)}
        by_name = {s["name"].strip().lower(): s for s in stores.values()}
        qty = defaultdict(int)
        for s in self.stock:
            qty[s["store_id"]] += int(s.get("quantity") or 0)
        plan = {"renames": [], "create": [], "deactivate_stores": [], "stock_in_deactivated": {}}
        for sid, name in t["renames"]:
            s = stores.get(sid)
            if s and s["name"] != name:
                plan["renames"].append({"_key": sid, "id": sid, "before": s["name"], "data": {"name": name}})
        for c in t["create"]:
            ex = by_name.get(c["name"].lower())
            if not ex:
                plan["create"].append({"_key": c["name"], "uuid": gid(self.target, "store", c["name"]), "is_active": 1, **c})
        for sid in t["deactivate_stores"]:
            s = stores.get(sid)
            if s and s.get("is_active", True):
                plan["deactivate_stores"].append({"_key": sid, "id": sid, "name": s["name"], "data": {"is_active": 0}})
                if qty.get(sid):
                    plan["stock_in_deactivated"][f"{sid} {s['name']}"] = qty[sid]
        tpl = [p for p in self.products if p.get("facility_id") is None and p.get("is_active", True)] \
            if t.get("deactivate_template_products") else []
        if tpl and self.cfg.get("single_facility_org"):
            # org-wide products ARE this facility's: keep every product holding stock (the team's own entries) and
            # every product a sheet row uses (ours by uuid, or reused because it held stock)
            held = {s["product_id"] for s in self.stock if (s.get("quantity") or 0) > 0}
            ours = {gid(self.target, "product", r["code"] or f"{sh}:{key(r['name'])}")
                    for sh, sd in self.data["sheets"].items() for r in sd["rows"]}
            used = {p["id"] for p in getattr(self, "product_of", {}).values() if p and p.get("id")}
            kept = [p for p in tpl if p["id"] in held or p["id"] in used or str(p.get("uuid")).lower() in ours]
            self.report["detail"]["template_products_kept"] = [(p["id"], p.get("generic_name")) for p in kept]
            tpl = [p for p in tpl if p not in kept]
            self.report["plan"]["tidy_template_products_kept_stocked_or_used"] = len(kept)
        if t.get("deactivate_unlisted"):             # facility products that are on none of the sheets
            names = {key(r["name"]) for sd in self.data["sheets"].values() for r in sd["rows"]}
            codes = {r["code"] for sd in self.data["sheets"].values() for r in sd["rows"] if r["code"]}
            unl = [p for p in self.products if p.get("facility_id") == self.fac and p.get("is_active", True)
                   and key(p.get("generic_name")) not in names
                   and str(p.get("code") or "").upper().replace(f"-F{self.fac}", "") not in codes
                   and str(p.get("item_no") or "").upper() not in codes]
            self.report["detail"]["unlisted_products_off"] = [(p["id"], p.get("generic_name")) for p in unl]
            tpl = tpl + unl
        if t.get("dedupe_products"):                 # same name twice in the facility: keep the stocked / our one
            stocked = {s["product_id"] for s in self.stock if (s.get("quantity") or 0) > 0}
            ours = {str(gid(self.target, "product", r["code"] or f"{sh}:{key(r['name'])}"))
                    for sh, sd in self.data["sheets"].items() for r in sd["rows"]}
            groups = defaultdict(list)
            for p in self.products:
                if p.get("facility_id") == self.fac and p.get("is_active", True):
                    groups[key(p.get("generic_name"))].append(p)
            drop = []
            for name, ps in groups.items():
                if len(ps) > 1:
                    ps = sorted(ps, key=lambda p: (p["id"] not in stocked, str(p.get("uuid")).lower() not in ours, p["id"]))
                    drop += ps[1:]
            self.report["detail"]["duplicate_products_off"] = [(p["id"], p.get("generic_name")) for p in drop]
            tpl = tpl + [p for p in drop if p["id"] not in {x["id"] for x in tpl}]
        renames_p = []
        if t.get("exact_names"):
            sheet_name = {}
            for sheet, sd in self.data["sheets"].items():
                for r in sd["rows"]:
                    sheet_name.setdefault(r["code"] or f"{sheet}:{key(r['name'])}", r["name"])
            uuid_of = {str(p.get("uuid")).lower(): p for p in self.products if p.get("uuid")}
            mine_by_name, mine_by_code = {}, {}
            for q in sorted(self.products, key=lambda q: q["id"]):
                if q.get("facility_id") == self.fac and q.get("is_active", True):
                    mine_by_name.setdefault(key(q.get("generic_name")), q)
                    if q.get("code"):
                        mine_by_code.setdefault(str(q["code"]).upper(), q)
            for sheet, sd in self.data["sheets"].items():
                for r in sd["rows"]:
                    k = r["code"] or f"{sheet}:{key(r['name'])}"
                    p = uuid_of.get(gid(self.target, "product", k))
                    if not p:                         # an existing 368 product the mirror reused (same name / code)
                        p = (mine_by_name.get(key(r["name"])) or mine_by_code.get(r["code"])
                             or mine_by_code.get(f"{r['code']}-F{self.fac}"))
                    want = sheet_name[k][:255]
                    if p and p.get("facility_id") == self.fac and p.get("generic_name") != want \
                            and not any(x["id"] == p["id"] for x in renames_p):
                        renames_p.append({"_key": p["id"], "id": p["id"], "before": p.get("generic_name"),
                                          "data": {"generic_name": want}})
        self.report["plan"].update(
            tidy_store_renames=[f"{x['before']} → {x['data']['name']}" for x in plan["renames"]],
            tidy_stores_new=[c["name"] for c in plan["create"]],
            tidy_stores_off=[f"{x['id']} {x['name']}" for x in plan["deactivate_stores"]],
            tidy_stock_in_stores_off=plan["stock_in_deactivated"],
            tidy_template_products_off=len(tpl), tidy_product_renames=len(renames_p))
        self.report["detail"]["tidy_product_renames"] = renames_p[:500]
        upd = lambda alias: (lambda x: self.update("inventory", alias, x["id"], x["data"]))
        w, self.workers = self.workers, 1            # renames strictly in order: 968 frees the name 960 takes
        self.many("store_renames", plan["renames"], upd("store"))
        self.workers = w
        self.many("stores_new", plan["create"], lambda s: self.insert("inventory", "store", s, match_on="uuid"))
        self.many("stores_off", plan["deactivate_stores"], upd("store"))
        dels = [{"_key": sid, "id": sid, "data": {"is_active": 0, "deleted_at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}}
                for sid in t.get("delete_stores", []) if sid in stores]
        self.report["plan"]["tidy_stores_deleted"] = [f"{x['id']} {stores[x['id']]['name']}" for x in dels]
        self.many("stores_deleted", dels, upd("store"))
        if dels and not self.dry_run:
            left = {s["id"] for s in self.live("inventory", "store", 1)} & {x["id"] for x in dels}
            if left:
                self.report["failures"].append({"kind": "tidy", "key": "delete_stores", "error": f"still listed: {sorted(left)}"})
        if len(tpl) > 1000:                          # 27k at Fairview: 100 ids per update call
            self.products_off_batched([p["id"] for p in tpl])
        else:
            self.many("template_products_off", [{"_key": p["id"], "id": p["id"], "data": {"is_active": 0}} for p in tpl],
                      upd("product"))
        self.many("product_renames", renames_p, upd("product"))
        if t.get("dedupe_batches"):
            self.dedupe_batches()
        if not self.dry_run:                         # the kept list must now be exactly the client's
            mine = sorted(s["name"] for s in self.live("inventory", "store", 1)
                          if s.get("is_active", True) and s.get("facility_id") in (self.fac, None))
            self.report["result"]["stores_now"] = mine
            if sorted(t["keep_stores"]) != mine:
                self.report["failures"].append({"kind": "tidy", "key": "stores", "error": f"store list is {mine}"})

    def products_off_batched(self, ids: list[int], size: int = 100):
        """is_active 0 on many products, `size` ids per gateway update. The first call carries 3 ids and must answer
        with those 3 rows switched off before the rest is sent."""
        if self.dry_run:
            log.info("  dry-run template_products_off: %d products in calls of %d", len(ids), size)
            return

        def call(chunk):
            r = self.c.post("inventory", {"action": "update", "model": "product", "destination_tenant_id": self.org,
                                          "ids": chunk, "data": {"is_active": 0}}, timeout=300)
            ok, _, err = self._ok(r)
            if not ok:
                return False, None, err
            rows = (r.json() or {}).get("data")
            rows = rows if isinstance(rows, list) else []
            off = {x.get("id") for x in rows if isinstance(x, dict) and not x.get("is_active")}
            missing = [i for i in chunk if i not in off]
            return (not missing), len(chunk), None if not missing else f"not switched off: {missing[:10]} ({len(missing)})"
        ok, _, err = call(ids[:3])
        if not ok:
            raise SystemExit(f"multi-id product update canary failed: {err}")
        log.info("template_products_off canary ok (3 ids in one call)")
        chunks = [{"_key": f"chunk {i}", "ids": ids[i:i + size]} for i in range(3, len(ids), size)]
        self.many("template_products_off", chunks, lambda x: call(x["ids"]))
        self.report["result"]["template_products_off_ids"] = len(ids)

    def run_verify_stock_list(self):
        """read-only, Fairview-style sheet: every row → one active product with the sheet's name, prices and reorder
        level; counted rows → batch FMC-ST-<date>-<No.> in the sheet store with exactly the counted quantity; the
        template catalogue off; the stock the team entered still there."""
        active = {p["id"]: p for p in self.products if p.get("is_active", True)}
        by_uuid = {str(p.get("uuid")).lower(): p for p in self.products if p.get("uuid")}
        by_name = defaultdict(list)
        for p in active.values():
            by_name[key(p.get("generic_name"))].append(p)
        bat = defaultdict(list)
        for b in self.batches:
            bat[(b["product_id"], b["store_id"], clean(b["batch_no"]))].append(b)
        res, issues, seen, sheet_pids = Counter(), [], set(), set()
        stock_pid = defaultdict(list)
        for s in self.stock:
            stock_pid[s["product_id"]].append(s)
        for sheet, sd in self.data["sheets"].items():
            store = self.cfg["sheets"][sheet]["store_id"]
            for r in sd["rows"]:
                k = r["code"] or f"{sheet}:{key(r['name'])}"
                p = by_uuid.get(gid(self.target, "product", k)) or next(iter(by_name.get(key(r["name"]), [])), None)
                prob = []
                if not p:
                    res["no product"] += 1; issues.append(f"row {r['row']} {r['name']}: no product"); continue
                sheet_pids.add(p["id"])
                if p["id"] not in active:
                    prob.append("product inactive")
                if k not in seen:                    # a name twice on the sheet: the first line sets the prices
                    seen.add(k)
                    ins = self.insurance_of(r["price"])
                    if (p.get("facility_id") == self.fac or self.cfg.get("single_facility_org")) and (
                            num(p.get("selling_price")), num(p.get("insurance_price")), num(p.get("cost_price")),
                            int(num(p.get("reorder_level")))) != (r["price"], ins, r["cost"], r["reorder"]):
                        prob.append(f"sell/ins/cost/reorder {num(p.get('selling_price'))}/{num(p.get('insurance_price'))}/"
                                    f"{num(p.get('cost_price'))}/{p.get('reorder_level')} ≠ sheet "
                                    f"{r['price']}/{ins}/{r['cost']}/{r['reorder']}")
                    for s in stock_pid.get(p["id"], []):
                        if s.get("insurance_price") is not None and num(s.get("insurance_price")) != ins:
                            prob.append(f"stock row {s['id']} insurance {num(s.get('insurance_price'))} ≠ {ins}")
                if r["qty"] > 0:
                    bno = f"{self.cfg['prefix']}-{self.data['count_date'].replace('-', '')}-{r['row']}"
                    bs = bat.get((p["id"], store, bno), [])
                    q = sum(int(b.get("quantity_available") or 0) for b in bs)
                    if len(bs) != 1:
                        prob.append(f"{len(bs)} batches {bno}")
                    elif q > r["qty"]:
                        prob.append(f"batch {bno} holds {q} > counted {r['qty']}")
                    elif q < r["qty"]:
                        res["below the count (dispensed since)"] += 1
                if prob:
                    res["mismatch"] += 1; issues.append(f"row {r['row']} {r['name']}: {'; '.join(prob)}")
                else:
                    res["ok"] += 1
        held = {s["product_id"] for s in self.stock if (s.get("quantity") or 0) > 0}
        tpl_on = [p for p in active.values() if p.get("facility_id") is None and p["id"] not in held
                  and p["id"] not in sheet_pids]
        listed = {sid: len({s["product_id"] for s in self.stock if s["store_id"] == sid and s["product_id"] in active})
                  for sid in {sc["store_id"] for sc in self.cfg["sheets"].values()}}
        self.report["plan"].update(verify_rows=dict(res), verify_template_products_still_active=len(tpl_on),
                                   verify_active_products_listed_per_store=listed, verify_active_products=len(active))
        self.report["detail"]["verify_issues"] = issues[:300]
        log.info("verify: %s; template products still active (not stocked, not on the sheet): %d; active products "
                 "listed per store: %s", dict(res), len(tpl_on), listed)
        for i in issues[:100]:
            log.warning("verify: %s", i)
        if issues or tpl_on:
            self.report["failures"].append({"kind": "verify", "key": "stock list",
                                            "error": f"{len(issues)} row issues, {len(tpl_on)} template products active"})

    def load(self) -> dict:
        if set(self.steps) <= {"tidy", "departments", "verify"}:  # follow-ups on loaded data + the read-only check
            self.read_inventory()
            for step, fn in (("tidy", self.run_tidy), ("departments", self.run_departments), ("verify", self.run_verify)):
                if step in self.steps:
                    fn()
                    if not self.dry_run and step != "verify":
                        self.read_inventory()
            log.info("plan: %s", json.dumps(self.report["plan"], default=str))
            return self.report
        if set(self.steps) <= {"tidy", "store_rows"}:  # tidy / base rows only: no stores / products / stock planning
            self.read_inventory()
            if "tidy" in self.steps:
                self.run_tidy()
                if not self.dry_run:
                    self.read_inventory()
            if "store_rows" not in self.steps:
                log.info("plan: %s", json.dumps(self.report["plan"], default=str))
                log.info("result: %s", json.dumps(self.report["result"], default=str))
                return self.report
            self.run_store_rows()
            log.info("plan: %s", json.dumps(self.report["plan"], default=str))
            log.info("result: %s", json.dumps(self.report["result"], default=str))
            return self.report
        self.stores()
        self.read_inventory()
        if self.cfg.get("mirror_of"):
            self.ensure_mirror_categories()
        self.run_products()
        if "stock" in self.steps:
            if not self.dry_run:
                self.read_inventory()                # new products' ids, fresh quantities
                self.product_of.update({k: self.pid.get(p["id"], p) for k, p in self.product_of.items() if p.get("id")})
            self.run_stock()
        if "tidy" in self.steps:
            if not self.dry_run:
                self.read_inventory()
            self.run_tidy()
        if "store_rows" in self.steps:
            if not self.dry_run:
                self.read_inventory()
            self.run_store_rows()
        log.info("plan: %s", json.dumps(self.report["plan"], default=str))
        log.info("result: %s", json.dumps(self.report["result"], default=str))
        return self.report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("folder")
    c.add_argument("--target", required=True, choices=list(TARGETS))
    c.add_argument("--prices-folder", help="folder with the dental cost sheet")
    lo = sub.add_parser("load")
    lo.add_argument("--target", required=True, choices=list(TARGETS))
    lo.add_argument("--dry-run", action="store_true")
    lo.add_argument("--workers", type=int, default=8)
    lo.add_argument("--steps", nargs="*", choices=STEPS, default=STEPS)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.cmd == "convert":
        convert(a.folder, a.target, a.prices_folder)
        return
    report = Run(a.target, a.dry_run, a.workers, a.steps).load()
    out = _HERE / "output" / "stock_take_to_v3"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.target}-{time.strftime('%Y%m%d_%H%M%S')}{'-dry' if a.dry_run else ''}.json"
    path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    log.info("report: %s", path)
    sys.exit(1 if report.get("failures") else 0)


if __name__ == "__main__":
    main()
