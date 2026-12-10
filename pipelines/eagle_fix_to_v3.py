"""
eagle_fix_to_v3.py — Eagle Nursing Home (V3 production org 199) clean-up of 2026-12-10, through the model gateway.

The client said the V3 rates differ from the files they gave us ("Pharmacutical Item List" + four HMIS stock
reports: Pharmacy-Kibra 847, Pharmacy-Kangemi 832, Pharmacy-Kawangware 833, Main store-Kangemi 830), that seeded /
duplicate items show in searches, and asked for a branch suffix on inpatient numbers. User decisions (2026-12-10):

  dedupe            an item name held by more than one ACTIVE product → keep the copy(ies) holding stock (any
                    store, or a batch on one of the four reports); none holds stock → keep the migrated
                    ENH-PHIC copy (the client's item code), else the oldest. The others are switched off
                    (is_active 0; nothing deleted — the report lists every id for undo).
  prices            insurance = cash. Item-list items with a price: product selling = insurance = list price,
                    cost = list cost; every stock row and batch of the product gets the same selling / insurance.
                    Items with no list price ("false"/0): current V3 product prices kept; only their stock rows
                    holding stock at 0 / no price take the product's price.
  batch_costs       each report batch's cost price → the V3 batch (cost_price) and its stock row (average_cost).
  kawangware_zero   Pharmacy-Kawangware rows holding stock for products NOT on the Kawangware report (the 12-05
                    reset only zeroed other batches of reported products) → 0, as a stock take with movements.
  inpatient_suffix  admission_number / inpatient_no + "-KWG" (Kawangware 328), "-KNG" (Kangemi 329),
                    "-KBR" (Kibra 330); numbers already carrying the suffix are left alone (re-runs are safe).
  inpatient_unsuffix  REVERTS inpatient_suffix (client 2026-12-10 afternoon: the branch suffix is for NEW admissions
                    only): a trailing "-KWG" / "-KNG" / "-KBR" matching the admission's facility is removed from
                    admission_number / inpatient_no. No number carried a suffix before the 12-10 run (it skipped 0),
                    so this restores the old numbers exactly (also in ~/eagle_fix_undo_20261210_081031.json).
  lab_rates         (client files 2026-12-10, "lab_rates_data_cash_kibra" / "-cash-kawangware") the cash lab rate of
                    each row → cash_charge of the service's price row at THAT branch only (Kibra 330 / Kawangware
                    328). Services stay global (client: a list with no suffix is for all branches). Each row names
                    its V3 services in the data file (client code ENH-LAB-…, active services with the same name,
                    one hand-checked alias); a service renamed since is skipped and reported. Insurance untouched.
                    Re-reads the prices afterwards and counts rows still ≠ file.
  verify            read everything back and count what still differs.

Data: dags/jsons/stock_takes/eagle_fix_20261210.json (the five files, parsed), eagle_lab_rates_20261210.json. V3 login: AFYA_EAGLE_PROD_* /
Airflow connection afya_v3_eagle_prod. DAG: eagle_fix_to_v3. Always dry_run first.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from stock_take_to_v3 import DATA_DIRS, find, gid  # noqa: E402

log = logging.getLogger("eagle_fix_to_v3")

TARGET = "eagle_prod"
ORG = 199
DATA = "eagle_fix_20261210.json"
LAB_DATA = "eagle_lab_rates_20261210.json"
STEPS = ["dedupe", "prices", "batch_costs", "kawangware_zero", "inpatient_suffix", "inpatient_unsuffix", "lab_rates",
         "verify"]
NO_INVENTORY = {"inpatient_suffix", "inpatient_unsuffix", "lab_rates"}   # steps that don't need the inventory read
SUFFIX = {328: "KWG", 329: "KNG", 330: "KBR"}
KAWANGWARE = {"store": 833, "facility": 328}
LOAD_DONE = "2026-12-06"          # the branch loads finished 2026-12-05 21:14 UTC: rows changed later are left alone
COUNT_DATE = "2026-12-10"
CHUNK = 100


def key(s) -> str:
    return " ".join(re.sub(r"[^a-z0-9.%/+]+", " ", str(s or "").lower()).split())


def bkey(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def i(v):
    return None if v in (None, "", "NULL") else int(float(v))


def f(v):
    return None if v in (None, "", "NULL") else round(float(v), 2)


def active(p) -> bool:
    return str(p.get("is_active")).lower() in ("1", "true")


class Fix:
    def __init__(self, dry_run: bool = True, steps=None, workers: int = 6):
        try:
            from pipelines_common import use_pipelines_dir
            use_pipelines_dir([TARGET])
        except (ImportError, RuntimeError):
            from dotenv import load_dotenv
            load_dotenv(_HERE / ".env", override=False)
        from v3_to_v3_client import V3Client
        self.V3Client = V3Client
        self.dry_run, self.workers = dry_run, workers
        self.steps = [s for s in STEPS if s in (steps or STEPS)]
        self.c = V3Client(TARGET)
        self.c.send_facility_header = True
        self.c.token()
        if self.c.organization_id != ORG:
            raise SystemExit(f"{TARGET}: login org {self.c.organization_id} ≠ {ORG}")
        self.fac_clients = {}
        self.data = json.loads(find(DATA_DIRS, DATA).read_text(encoding="utf-8"))
        self.sheet = {}
        for it in self.data["items"]:
            self.sheet.setdefault(key(it["name"]), it)
        self.report = {"dry_run": dry_run, "steps": self.steps, "plan": {}, "result": {}, "failures": [], "undo": {}}

    def fc(self, fac: int):
        """A client sending X-Facility-Id of the branch the row belongs to."""
        if fac not in self.fac_clients:
            c = self.V3Client(TARGET, facility_id=fac)
            c.send_facility_header = True
            c.token()
            self.fac_clients[fac] = c
        return self.fac_clients[fac]

    # ── reads ──
    def keyset(self, svc, alias, since=None):
        out, after = [], 0
        while True:
            body = {"action": "read", "model": alias, "source_tenant_id": ORG, "per_page": 500, "page": 1, "after_id": after}
            if since:
                body["updated_since"] = since
            r = self.c.post(svc, body, timeout=150, retry_500=True, retries=8)
            if not r.ok:
                raise SystemExit(f"{svc}/{alias} after id {after}: {r.status_code} {r.text[:200]}")
            j = r.json()
            rows = j.get("data") or []
            if isinstance(rows, dict):
                rows = rows.get("data") or list(rows.values())
            out += rows
            nxt = (j.get("meta") or {}).get("next_after_id")
            if not nxt or not rows:
                return out
            after = nxt

    def stock_rows(self):
        """Eagle stock (the gateway 504s on full page reads): the Databend copy + every row updated since it."""
        os.environ["AFYA_WAREHOUSE_BACKEND"] = "databend"
        from facility_to_snowflake_fast_resume import SnowflakeClient
        cols = ["id", "product_id", "store_id", "batch_id", "quantity", "reserved_quantity", "selling_price",
                "insurance_price", "average_cost", "facility_id", "updated_at"]
        with SnowflakeClient() as sf:
            t = sf._conn._t
            res = t.run(f'SELECT {", ".join(chr(34) + c.upper() + chr(34) for c in cols)} FROM "V3_SYNC"."INVENTORY__STOCK" '
                        f'WHERE "_TENANT_ID" = {ORG} AND NOT "_IS_DELETED"')
            newest = t.run(f'SELECT MAX("UPDATED_AT") FROM "V3_SYNC"."INVENTORY__STOCK" WHERE "_TENANT_ID" = {ORG}').rows[0][0]
        rows = {}
        for r in res.rows:
            d = dict(zip(cols, r))
            rows[i(d["id"])] = d
        base = len(rows)
        delta = self.keyset("inventory", "stock", since=str(newest)[:10] + " 00:00:00")
        for x in delta:
            if x.get("deleted_at"):
                rows.pop(x["id"], None)
            else:
                rows[x["id"]] = {c: x.get(c) for c in cols}
        out = []
        for d in rows.values():
            for c in ("id", "product_id", "store_id", "batch_id", "facility_id"):
                d[c] = i(d[c])
            d["quantity"] = float(d["quantity"] or 0)
            out.append(d)
        log.info("stock: %d rows from Databend (newest %s) + %d updated since → %d", base, newest, len(delta), len(out))
        return out

    def read(self):
        t0 = time.time()
        self.products = [p for p in self.keyset("inventory", "product") if not p.get("deleted_at")]
        self.P = {p["id"]: p for p in self.products}
        self.batches = [b for b in self.keyset("inventory", "batch") if not b.get("deleted_at")]
        self.B = {b["id"]: b for b in self.batches}
        self.stock = self.stock_rows()
        self.S = {s["id"]: s for s in self.stock}
        self.store_fac = {s["id"]: i(s.get("facility_id")) for s in self.keyset("inventory", "store")}
        log.info("org %s: %d products (%d active), %d batches, %d stock rows (%.0fs)", ORG, len(self.products),
                 sum(active(p) for p in self.products), len(self.batches), len(self.stock), time.time() - t0)

    def report_hits(self):
        """(store, product name, batch no.) of the four reports → V3 stock rows."""
        idx = defaultdict(list)
        for s in self.stock:
            b = self.B.get(s["batch_id"]) if s["batch_id"] else None
            if b:
                p = self.P.get(s["product_id"]) or {}
                idx[(s["store_id"], key(p.get("generic_name")), bkey(b.get("batch_no")))].append(s)
        hits = []
        for rep in self.data["reports"]:
            for r in rep["rows"]:
                rows = idx.get((rep["store_id"], key(r["name"]), bkey(r["batch"])), [])
                hits.append((rep, r, rows))
        return hits

    # ── the branch a row belongs to (X-Facility-Id); None = the login facility ──
    def fac_of_product(self, pid):
        return i((self.P.get(pid) or {}).get("facility_id"))

    def fac_of_stock(self, sid):
        s = self.S.get(sid) or {}
        return s.get("facility_id") or self.store_fac.get(s.get("store_id"))

    def fac_of_batch(self, bid):
        return self.store_fac.get(i((self.B.get(bid) or {}).get("store_id")))

    # ── writes ──
    def update_many(self, svc, alias, ids, data, kind, fac=None):
        """One update call per CHUNK ids (same data). Returns ids written."""
        ids = sorted(set(ids))
        if self.dry_run or not ids:
            return []
        c = self.fc(fac) if fac else self.c
        done = []
        for n in range(0, len(ids), CHUNK):
            part = ids[n:n + CHUNK]
            r = c.post(svc, {"action": "update", "model": alias, "destination_tenant_id": ORG, "ids": part, "data": data},
                       timeout=180, retries=5)
            body = r.json() if r.ok and r.content else {}
            got = body.get("data") if isinstance(body, dict) else None
            if r.ok and (not isinstance(body, dict) or body.get("success", True)) and (
                    not isinstance(got, list) or len(got) == len(part)):
                done += part
            else:
                self.report["failures"].append({"kind": kind, "ids": part[:5], "n": len(part), "error": f"{r.status_code} {r.text[:250]}"})
                log.error("%s %s… (%d ids): %s %s", kind, part[:3], len(part), r.status_code, r.text[:250])
        return done

    def grouped(self, kind, svc, alias, changes, fac_of=None):
        """changes: [(id, data)] → one call per distinct data (and facility), CHUNK ids at a time."""
        groups = defaultdict(list)
        for rid, data in changes:
            groups[(json.dumps(data, sort_keys=True), fac_of(rid) if fac_of else None)].append(rid)
        res = Counter()
        jobs = [(json.loads(d), fac, ids) for (d, fac), ids in groups.items()]
        self.report["plan"][kind] = {"rows": len(changes), "calls": sum((len(x[2]) + CHUNK - 1) // CHUNK for x in jobs)}
        if self.dry_run:
            for data, fac, ids in jobs[:4]:
                log.info("  dry-run %s: %d ids %s… ← %s", kind, len(ids), ids[:3], data)
            return
        # a canary first: one small group, then the rest in parallel
        jobs.sort(key=lambda x: len(x[2]))
        first = self.update_many(svc, alias, jobs[0][2][:3], jobs[0][0], kind, jobs[0][1])
        if len(first) < min(3, len(jobs[0][2])):
            raise SystemExit(f"{kind}: canary update refused — stopping ({self.report['failures'][-1:]})")
        jobs[0] = (jobs[0][0], jobs[0][1], jobs[0][2][3:])
        with ThreadPoolExecutor(self.workers) as ex:
            for n, ids in enumerate(ex.map(lambda j: self.update_many(svc, alias, j[2], j[0], kind, j[1]), jobs), 1):
                res["ok"] += len(ids)
                if n % 50 == 0:
                    log.info("  %s: %d / %d groups", kind, n, len(jobs))
        res["ok"] += len(first)
        res["failed"] = len(changes) - res["ok"]
        self.report["result"][kind] = dict(res)
        log.info("%s: %s", kind, dict(res))

    # ── steps ──
    def run_dedupe(self):
        held = Counter()
        for s in self.stock:
            if s["quantity"] > 0:
                held[s["product_id"]] += 1
        on_report = {s["product_id"] for _, _, rows in self.report_hits() for s in rows}
        groups = defaultdict(list)
        for p in self.products:
            if active(p) and key(p.get("generic_name")):
                groups[key(p.get("generic_name"))].append(p)
        off, kept_how = [], Counter()
        for k, ps in groups.items():
            if len(ps) < 2:
                continue
            keep = [p for p in ps if held[p["id"]] or p["id"] in on_report]
            if keep:
                kept_how[f"{len(keep)} stocked kept"] += 1
            else:
                keep = [sorted(ps, key=lambda p: (not str(p.get("code") or "").startswith("ENH-PHIC"), p["id"]))[0]]
                kept_how["none stocked → ENH-PHIC / oldest kept"] += 1
            ids = {p["id"] for p in keep}
            off += [p for p in ps if p["id"] not in ids]
        self.report["plan"]["dedupe_groups"] = dict(kept_how)
        self.report["undo"]["products_switched_off"] = [p["id"] for p in off]
        self.report["detail_dedupe"] = [f"{p['id']} {p.get('code')} {p.get('generic_name')}" for p in off[:50]]
        log.info("dedupe: %d duplicate names %s → %d products off", sum(kept_how.values()), dict(kept_how), len(off))
        self.grouped("products_off", "inventory", "product", [(p["id"], {"is_active": 0}) for p in off],
                     self.fac_of_product)
        offs = {p["id"] for p in off}
        for p in self.products:                         # the steps after this one see the new state
            if p["id"] in offs:
                p["is_active"] = False

    def run_prices(self):
        prod_ch, stock_ch, batch_ch, undo = [], [], [], []
        want = {}                                       # product id → (sell, ins) its rows must carry
        for p in self.products:
            if not active(p):
                continue
            it = self.sheet.get(key(p.get("generic_name")))
            if not it:
                continue
            if it["sell"]:
                sell = round(float(it["sell"]), 2)
                d = {}
                if f(p.get("selling_price")) != sell:
                    d["selling_price"] = sell
                if f(p.get("insurance_price")) != sell:
                    d["insurance_price"] = sell
                if it["cost"] is not None and f(p.get("cost_price")) != round(float(it["cost"]), 2):
                    d["cost_price"] = round(float(it["cost"]), 2)
                if d:
                    prod_ch.append((p["id"], d))
                    undo.append({"id": p["id"], **{k: p.get(k) for k in d}})
                want[p["id"]] = (sell, sell, True)
            elif f(p.get("selling_price")):
                want[p["id"]] = (f(p.get("selling_price")), f(p.get("insurance_price")) or f(p.get("selling_price")), False)
        for s in self.stock:
            w = want.get(s["product_id"])
            if not w:
                continue
            sell, ins, listed = w
            if listed:
                if f(s["selling_price"]) != sell or f(s["insurance_price"]) != ins:
                    stock_ch.append((s["id"], {"selling_price": sell, "insurance_price": ins}))
            elif s["quantity"] > 0 and not f(s["selling_price"]):
                stock_ch.append((s["id"], {"selling_price": sell, "insurance_price": ins}))
        for b in self.batches:
            w = want.get(b["product_id"])
            if w and w[2] and f(b.get("selling_price")) != w[0]:
                batch_ch.append((b["id"], {"selling_price": w[0]}))
        self.report["undo"]["product_prices_before"] = undo
        self.report["plan"]["prices"] = {"products": len(prod_ch), "stock_rows": len(stock_ch), "batches": len(batch_ch),
                                         "listed_products": sum(1 for w in want.values() if w[2])}
        self.grouped("product_prices", "inventory", "product", prod_ch, self.fac_of_product)
        self.grouped("stock_prices", "inventory", "stock", stock_ch, self.fac_of_stock)
        self.grouped("batch_prices", "inventory", "batch", batch_ch, self.fac_of_batch)

    def run_batch_costs(self):
        b_ch, s_ch, seen = [], [], set()
        for rep, r, rows in self.report_hits():
            if r["cost"] is None or not rows:
                continue
            cost = round(float(r["cost"]), 2)
            for s in rows:
                b = self.B.get(s["batch_id"])
                if b and b["id"] not in seen and f(b.get("cost_price")) != cost:
                    seen.add(b["id"])
                    b_ch.append((b["id"], {"cost_price": cost}))
                if f(s.get("average_cost")) != cost:
                    s_ch.append((s["id"], {"average_cost": cost, "total_value": round(s["quantity"] * cost, 2)}))
        self.grouped("batch_costs", "inventory", "batch", b_ch, self.fac_of_batch)
        self.grouped("stock_costs", "inventory", "stock", s_ch, self.fac_of_stock)

    def run_kawangware_zero(self):
        st, fac = KAWANGWARE["store"], KAWANGWARE["facility"]
        rep = next(r for r in self.data["reports"] if r["store_id"] == st)
        names = {key(r["name"]) for r in rep["rows"]}
        bnos = {bkey(r["batch"]) for r in rep["rows"] if bkey(r["batch"])}
        zero, recent = [], 0
        for s in self.stock:
            if s["store_id"] != st or s["quantity"] <= 0:
                continue
            p = self.P.get(s["product_id"]) or {}
            b = self.B.get(s["batch_id"]) if s["batch_id"] else None
            if key(p.get("generic_name")) in names or (b and bkey(b.get("batch_no")) in bnos):
                continue
            if str(s.get("updated_at") or "")[:10] >= LOAD_DONE:
                recent += 1                     # moved since the load (sale / receipt): not ours to reset
                continue
            zero.append({"s": s, "p": p, "b": b, "_key": f"zero|{s['id']}", "before": s["quantity"],
                         "cost": f(s.get("average_cost")) or f((b or {}).get("cost_price")) or 0})
        self.report["plan"]["kawangware_zero"] = {"rows": len(zero), "units": sum(z["before"] for z in zero),
                                                  "left_alone_changed_after_load": recent}
        self.report["undo"]["kawangware_zeroed"] = [{"stock_id": z["s"]["id"], "batch_id": (z["b"] or {}).get("id"),
                                                     "qty": z["before"]} for z in zero]
        log.info("kawangware_zero: %d rows / %d units → 0 (%d changed after the load left alone)", len(zero),
                 sum(z["before"] for z in zero), recent)
        if self.dry_run or not zero:
            for z in zero[:5]:
                log.info("  dry-run zero: %s %s qty %s", z["p"].get("generic_name"), (z["b"] or {}).get("batch_no"), z["before"])
            return
        c = self.fc(fac)
        user = c.user_id
        when = f"{COUNT_DATE} 12:00:00"

        def ins(alias, data):
            r = c.insert("inventory", alias, data, match_on="uuid")
            body = r.json() if r.ok and r.content else {}
            ok = r.ok and (body.get("success", True) if isinstance(body, dict) else True)
            rid = (body.get("data") or {}).get("id") if ok and isinstance(body.get("data"), dict) else None
            return ok, rid, None if ok else f"{r.status_code} {r.text[:250]}"

        ok, take, err = ins("stock_take", {
            "uuid": gid("eagle_fix", "stock_take", "kawangware-20261210"), "reference_number": "EGL-KWG-FIX-20261210",
            "store_id": st, "initiated_by": user, "completed_by": user, "status": "completed", "started_at": when,
            "completed_at": when, "notes": f"Pharmacy-Kawangware: {len(zero)} products not on the client's stock report "
                                           f"({rep['file']}) set to 0 — eagle_fix_to_v3 2026-12-10"})
        if not ok or not take:
            raise SystemExit(f"stock take: {err or 'no id'}")
        self.report["result"]["kawangware_stock_take"] = take
        note = f"Not on {rep['file']} (Pharmacy-Kawangware stock report) — set to 0, 2026-12-10"

        def one(z):
            s, b = z["s"], z["b"]
            r = c.post("inventory", {"action": "update", "model": "stock", "destination_tenant_id": ORG, "ids": [s["id"]],
                                     "data": {"quantity": 0, "available_quantity": 0, "total_value": 0}}, timeout=120)
            if not r.ok:
                return False, f"stock {s['id']}: {r.status_code} {r.text[:200]}"
            if b:
                left = sum(x["quantity"] for x in self.stock if x["batch_id"] == b["id"] and x["id"] != s["id"])
                r = c.post("inventory", {"action": "update", "model": "batch", "destination_tenant_id": ORG, "ids": [b["id"]],
                                         "data": {"quantity_available": left, "status": "active" if left else "depleted"}}, timeout=120)
                if not r.ok:
                    return False, f"batch {b['id']}: {r.status_code} {r.text[:200]}"
            q = z["before"]
            ok, _, err = ins("stock_movement", {
                "uuid": gid("eagle_fix", "movement", z["_key"]), "product_id": s["product_id"], "batch_id": (b or {}).get("id"),
                "batch_no": (b or {}).get("batch_no"), "type": "adjustment", "direction": "out", "from_store_id": st,
                "to_store_id": None, "quantity": q, "unit_cost": z["cost"], "total_value": round(q * z["cost"], 2),
                "opening_balance": q, "closing_balance": 0, "reference_type": "stock_take", "reference_id": take,
                "idempotency_key": f"eagle_fix_to_v3:{ORG}:{z['_key']}", "user_id": user, "done_by": user,
                "reason": "Stock take", "notes": note, "created_at": when, "updated_at": when})
            if not ok:
                return False, f"movement: {err}"
            ok, _, err = ins("stock_take_item", {
                "uuid": gid("eagle_fix", "stock_take_item", z["_key"]), "stock_take_id": take, "product_id": s["product_id"],
                "batch_id": (b or {}).get("id"), "counted_batch_no": ((b or {}).get("batch_no") or "")[:255] or None,
                "expected_quantity": q, "counted_quantity": 0, "variance": -q, "is_reconciled": 1, "is_unexpected": 0,
                "notes": note})
            return ok, None if ok else f"stock take item: {err}"
        res = Counter()
        first = one(zero[0])
        if not first[0]:
            raise SystemExit(f"kawangware_zero canary failed: {first[1]}")
        res["ok"] += 1
        with ThreadPoolExecutor(self.workers) as ex:
            for z, (ok, err) in zip(zero[1:], ex.map(one, zero[1:])):
                res["ok" if ok else "failed"] += 1
                if not ok:
                    self.report["failures"].append({"kind": "kawangware_zero", "key": z["s"]["id"], "error": err})
        self.report["result"]["kawangware_zero"] = dict(res)
        log.info("kawangware_zero: %s", dict(res))

    def run_inpatient_unsuffix(self):
        self.run_inpatient_suffix(remove=True)

    def run_inpatient_suffix(self, remove: bool = False):
        kind = "inpatient_unsuffix" if remove else "inpatient_suffix"
        adms = [a for a in self.keyset("inpatient", "admission") if not a.get("deleted_at")]
        ch, skip, undo = [], Counter(), []
        for a in adms:
            sfx = SUFFIX.get(i(a.get("facility_id")))
            if not sfx:
                skip[f"facility {a.get('facility_id')} (no suffix)"] += 1
                continue
            d = {}
            for fld in ("admission_number", "inpatient_no"):
                v = (a.get(fld) or "").strip()
                has = v.upper().endswith(f"-{sfx}")
                if v and remove and has:
                    d[fld] = v[:-len(sfx) - 1]
                elif v and not remove and not has:
                    d[fld] = f"{v}-{sfx}"
            if d:
                ch.append((a, d))
                undo.append({"id": a["id"], **{k: a.get(k) for k in d}})
            else:
                skip["nothing to change"] += 1
        self.report["plan"][kind] = {"admissions": len(adms), "to_update": len(ch), "skipped": dict(skip),
                                                   "by_facility": dict(Counter(i(a["facility_id"]) for a, _ in ch))}
        self.report["undo"]["admission_numbers_before"] = undo
        log.info("%s: %s", kind, self.report["plan"][kind])
        if self.dry_run:
            for a, d in ch[:6]:
                log.info("  dry-run admission %s (facility %s): %s → %s", a["id"], a.get("facility_id"),
                         {k: a.get(k) for k in d}, d)
            return

        def one(x):
            a, d = x
            r = self.fc(i(a["facility_id"])).post("inpatient", {"action": "update", "model": "admission",
                                                              "destination_tenant_id": ORG, "ids": [a["id"]], "data": d},
                                                 timeout=120)
            body = r.json() if r.ok and r.content else {}
            ok = r.ok and (body.get("success", True) if isinstance(body, dict) else True)
            return ok, None if ok else f"{r.status_code} {r.text[:200]}"
        ok, err = one(ch[0]) if ch else (True, None)
        if not ok:
            raise SystemExit(f"{kind} canary failed: {err}")
        res = Counter({"ok": 1 if ch else 0})
        with ThreadPoolExecutor(self.workers) as ex:
            for n, (x, (ok, err)) in enumerate(zip(ch[1:], ex.map(one, ch[1:])), 1):
                res["ok" if ok else "failed"] += 1
                if not ok:
                    self.report["failures"].append({"kind": kind, "key": x[0]["id"], "error": err})
                if n % 1000 == 0:
                    log.info("  %s: %d / %d (%s)", kind, n, len(ch), dict(res))
        self.report["result"][kind] = dict(res)
        log.info("%s: %s", kind, dict(res))

    def lab_only(self) -> bool:
        """steps touch no inventory (lab rates / inpatient numbers, with or without verify) → skip the ~10-min
        inventory read and the inventory verify."""
        return not (set(self.steps) - NO_INVENTORY - {"verify"})

    def lab_prices(self):
        live = defaultdict(list)
        for x in self.c.read_all("evaluation", "procedure_prices", workers=4):
            if not x.get("deleted_at"):
                live[(i(x["evaluation_procedure_id"]), i(x["facility_id"]))].append(x)
        return live

    def lab_targets(self, data, procs, live):
        """→ ({price_id: (facility, cash, label)}, issues)"""
        want, issues = {}, []
        for fl in data["files"]:
            fac = fl["facility_id"]
            for r in fl["rows"]:
                for t in r["targets"]:
                    p = procs.get(t["procedure_id"])
                    lbl = f"{fl['facility']} #{r['sn']} {r['code']} {r['name']} → {t['procedure_id']} {t['code']} {t['name']}"
                    if not p or p["name"] != t["name"]:
                        issues.append(f"{lbl}: service now {p and p['name']!r} — skipped")
                        continue
                    rows = live.get((t["procedure_id"], fac), [])
                    if len(rows) != 1:
                        issues.append(f"{lbl}: {len(rows)} price rows at facility {fac} — skipped")
                        continue
                    pid = rows[0]["id"]
                    if pid in want and want[pid][1] != r["cash"]:
                        raise SystemExit(f"lab_rates: price {pid} wanted at {want[pid][1]} and {r['cash']} ({lbl})")
                    want[pid] = (fac, r["cash"], lbl)
        return want, issues

    def run_lab_rates(self):
        data = json.loads(find(DATA_DIRS, LAB_DATA).read_text(encoding="utf-8"))
        procs = {i(p["id"]): p for p in self.c.read_all("evaluation", "procedures", workers=4) if not p.get("deleted_at")}
        live = self.lab_prices()
        want, issues = self.lab_targets(data, procs, live)
        by_id = {x["id"]: x for rows in live.values() for x in rows}
        ch, undo = [], []
        for pid, (fac, cash, lbl) in sorted(want.items()):
            x = by_id[pid]
            if f(x.get("cash_charge")) != round(cash, 2):
                ch.append((pid, {"cash_charge": cash}))
                undo.append({"id": pid, "facility_id": fac, "cash_charge": x.get("cash_charge")})
                log.info("  lab rate %s: cash %s → %g%s", lbl, x.get("cash_charge"), cash, "" if x.get("status") else " (price row off)")
        self.report["plan"]["lab_rates"] = {"file_rows": sum(len(fl["rows"]) for fl in data["files"]),
                                            "price_rows_targeted": len(want), "to_change": len(ch),
                                            "by_facility": dict(Counter(want[p][0] for p, _ in ch)), "issues": issues}
        self.report["undo"]["lab_cash_before"] = undo
        log.info("lab_rates: %s", self.report["plan"]["lab_rates"])
        if ch:
            self.grouped("lab_prices", "evaluation", "procedure_prices", ch, fac_of=lambda rid: want[rid][0])
        if not self.dry_run:
            live = self.lab_prices()
            after = {x["id"]: x for rows in live.values() for x in rows}
            self.report["verify_lab"] = {"price rows targeted": len(want), "cash ≠ file": sum(
                1 for pid, (_, cash, _) in want.items() if f(after.get(pid, {}).get("cash_charge")) != round(cash, 2))}
            log.info("lab_rates verify: %s", self.report["verify_lab"])

    def run_verify(self):
        """Fresh reads; counts what still differs from the files / decisions."""
        if self.lab_only():                           # no inventory read: lab_rates verifies itself
            if {"inpatient_suffix", "inpatient_unsuffix"} & set(self.steps):
                adms = [a for a in self.keyset("inpatient", "admission") if not a.get("deleted_at")]
                sfx = lambda a, fld: SUFFIX.get(i(a.get("facility_id"))) and str(a.get(fld) or "").upper().endswith(
                    "-" + SUFFIX[i(a["facility_id"])])
                self.report["verify"] = {"admissions": len(adms),
                                         "admission_number with branch suffix": sum(1 for a in adms if sfx(a, "admission_number")),
                                         "inpatient_no with branch suffix": sum(1 for a in adms if sfx(a, "inpatient_no"))}
                log.info("verify: %s", self.report["verify"])
            return
        if not self.dry_run:
            self.read()
        v = Counter()
        groups = defaultdict(list)
        for p in self.products:
            if active(p):
                groups[key(p.get("generic_name"))].append(p)
        held = Counter(s["product_id"] for s in self.stock if s["quantity"] > 0)
        v["names with >1 active product"] = sum(1 for ps in groups.values() if len(ps) > 1)
        v["  of which >1 holds stock"] = sum(1 for ps in groups.values() if sum(1 for p in ps if held[p["id"]]) > 1)
        for p in self.products:
            it = self.sheet.get(key(p.get("generic_name")))
            if active(p) and it and it["sell"]:
                v["listed products"] += 1
                if f(p.get("selling_price")) != round(it["sell"], 2) or f(p.get("insurance_price")) != round(it["sell"], 2):
                    v["listed products with price ≠ list"] += 1
        for rep, r, rows in self.report_hits():
            it = self.sheet.get(key(r["name"]))
            v[f"{rep['store']}: report rows"] += 1
            if not rows:
                v[f"{rep['store']}: report row not found"] += 1
                continue
            s = rows[0]
            b = self.B.get(s["batch_id"]) or {}
            if it and it["sell"] and (f(s["selling_price"]) != round(it["sell"], 2) or f(s["insurance_price"]) != round(it["sell"], 2)):
                v[f"{rep['store']}: row price ≠ list"] += 1
            if r["cost"] is not None and f(b.get("cost_price")) != round(r["cost"], 2):
                v[f"{rep['store']}: batch cost ≠ report"] += 1
        rep = next(r for r in self.data["reports"] if r["store_id"] == KAWANGWARE["store"])
        names = {key(r["name"]) for r in rep["rows"]}
        v["Pharmacy-Kawangware rows holding stock, product not on its report"] = sum(
            1 for s in self.stock if s["store_id"] == KAWANGWARE["store"] and s["quantity"] > 0
            and key((self.P.get(s["product_id"]) or {}).get("generic_name")) not in names)
        if "inpatient_suffix" in self.steps:
            adms = [a for a in self.keyset("inpatient", "admission") if not a.get("deleted_at")]
            v["admissions"] = len(adms)
            v["admissions without branch suffix"] = sum(
                1 for a in adms if SUFFIX.get(i(a.get("facility_id"))) and a.get("admission_number")
                and not str(a["admission_number"]).upper().endswith("-" + SUFFIX[i(a["facility_id"])]))
        self.report["verify"] = dict(v)
        log.info("verify: %s", json.dumps(dict(v), indent=1))

    def load(self) -> dict:
        if not self.lab_only():
            self.read()
        for s in self.steps:
            log.info("──── %s%s", s, " (dry run)" if self.dry_run else "")
            getattr(self, f"run_{s}")()
        undo_path = Path(os.getenv("EAGLE_FIX_UNDO_DIR", "/tmp")) / f"eagle_fix_undo_{time.strftime('%Y%m%d_%H%M%S')}.json"
        if not self.dry_run:
            undo_path.write_text(json.dumps(self.report["undo"], default=str))
            log.info("undo list: %s", undo_path)
        self.report["undo_counts"] = {k: len(v) for k, v in self.report["undo"].items()}
        return self.report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    ap.add_argument("--apply", action="store_true", help="write (default: dry run)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    rep = Fix(not a.apply, a.steps, a.workers).load()
    print(json.dumps({k: rep[k] for k in ("plan", "result", "verify", "undo_counts") if k in rep}, indent=1, default=str))
    if rep["failures"]:
        print("FAILURES", len(rep["failures"]), json.dumps(rep["failures"][:10], default=str))
        sys.exit(1)


if __name__ == "__main__":
    main()
