"""
facility_mirror_to_v3.py — copy one facility's products, store stock and store listings into another facility of the
same organisation, through the model gateway.

First use: Kerugoya (org 357), level 3 Town Clinic (368) → level 5 Kerugoya Medical Centre (367), 2026-12-04 (user):
"ensure data in level 3 stock and products are in level 5", with level 3's CURRENT quantities (after its dispensing).
Store names are unique per organisation, so level 5 gets "<store> - Level 5" stores (user's choice).

  stores    the target stores (created in the target facility when missing)
  products  each active source-facility product → a target-facility copy (same name, category, unit, prices, flags;
            code + "-F<target>" when the code is taken). Products carry their facility from insert only.
  stock     each source batch with quantity in a mapped store → the same batch (no., expiry, cost, quantity) in the
            target store on the copy, with a stock row and an adjustment-in movement; an existing copy batch is set to
            the source quantity unless the target has never_recount (it dispenses on its own).
  listings  the target store lists exactly the products the source store lists (base stock rows).
  verify    per store: products listed and units held, source vs target.
Stable uuid5s (target + source id) make re-runs update instead of duplicate.

    python facility_mirror_to_v3.py --target kerugoya_l5_mirror [--dry-run] [--steps stores products stock listings verify]
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

log = logging.getLogger("facility_mirror_to_v3")
_HERE = Path(__file__).resolve().parent
NS = uuid.UUID("3f1b8c2e-5d47-4a9e-8c31-7e2d6b9f0a55")
STEPS = ["stores", "products", "stock", "listings", "verify"]

TARGETS = {
    "kerugoya_l5_mirror": {
        "source": "kerugoya_town_prod", "target": "kerugoya_prod", "source_facility": 368, "target_facility": 367,
        "label": "Copy of Kerugoya Town Clinic (level 3) products and stock, 2026-12-04",
        "never_recount": True,   # level 5 dispenses on its own from 2026-12-04: re-runs add new batches only
        # source store id → target store (created in the target facility)
        "stores": {
            988: {"name": "Pharmacy Store - Level 5", "code": "KMC-L5-PHARMACY", "type": "pharmacy"},
            957: {"name": "Dental Store - Level 5", "code": "KMC-L5-DENTAL", "type": "department", "is_consumable": 1},
            958: {"name": "Optical Store - Level 5", "code": "KMC-L5-OPTICAL", "type": "department", "is_consumable": 1},
        },
    },
}
COPY_FIELDS = ["generic_name", "item_no", "description", "category_id", "unit_id", "pack_size", "strength", "formulation",
               "reorder_level", "selling_price", "insurance_price", "cost_price", "trade_price", "is_active",
               "requires_prescription", "track_expiry", "track_batch", "therapeutic_class"]


def gid(target, kind, k):
    return str(uuid.uuid5(NS, f"{target}|{kind}|{k}"))


def num(v):
    try:
        return round(float(v), 2)
    except (TypeError, ValueError):
        return 0.0


def key(v):
    return re.sub(r"[^a-z0-9]+", " ", str(v or "").lower()).strip()


class Run:
    def __init__(self, target, dry_run=False, workers=10, steps=None):
        try:
            from pipelines_common import use_pipelines_dir
            cfg0 = TARGETS[target]
            use_pipelines_dir([cfg0["source"], cfg0["target"]])
        except (ImportError, RuntimeError, KeyError):
            from dotenv import load_dotenv
            load_dotenv(_HERE / ".env", override=False)
            sys.path.insert(0, str(_HERE))
        from v3_to_v3_client import V3Client
        self.cfg = TARGETS[target]
        self.target, self.dry_run, self.workers = target, dry_run, workers
        self.steps = [s for s in STEPS if s in (steps or STEPS)]
        self.src = V3Client(self.cfg["source"]); self.src.send_facility_header = True; self.src.token()
        self.dst = V3Client(self.cfg["target"]); self.dst.send_facility_header = True; self.dst.token()
        assert self.src.facility_id == self.cfg["source_facility"] and self.dst.facility_id == self.cfg["target_facility"]
        self.org = self.dst.organization_id
        self.report = {"target": target, "dry_run": dry_run, "plan": {}, "result": {}, "failures": []}

    def live(self, svc, alias, workers=8):
        return [r for r in self.dst.read_all(svc, alias, workers=workers) if not r.get("deleted_at")]

    def _ok(self, r):
        body = (r.json() if r.content else {}) if r.ok else {}
        ok = r.ok and (body.get("success", True) if isinstance(body, dict) else True)
        data = body.get("data") if isinstance(body, dict) else None
        return ok, (data.get("id") if isinstance(data, dict) else None), (None if ok else f"{r.status_code} {r.text[:250]}")

    def insert(self, svc, alias, data):
        return self._ok(self.dst.insert(svc, alias, {k: v for k, v in data.items() if not k.startswith("_") and v is not None},
                                        match_on=None))

    def update(self, svc, alias, rid, data):
        return self._ok(self.dst.post(svc, {"action": "update", "model": alias, "destination_tenant_id": self.org,
                                            "ids": [rid], "data": data}, timeout=120))

    def many(self, kind, items, fn):
        if self.dry_run:
            for x in items[:3]:
                log.info("  dry-run %s: %s", kind, json.dumps({k: v for k, v in x.items() if not k.startswith("__")}, default=str)[:500])
            return {}
        res, ids = Counter(), {}

        def one(x):
            try:
                return (x, *fn(x))
            except Exception as e:
                return x, False, None, f"{type(e).__name__}: {str(e)[:200]}"
        with ThreadPoolExecutor(self.workers) as ex:
            for n, (x, ok, rid, err) in enumerate(ex.map(one, items), 1):
                if ok:
                    res["ok"] += 1
                    ids[x.get("_key")] = rid
                elif "Duplicate entry" in str(err):
                    res["duplicate (skipped)"] += 1
                else:
                    res["failed"] += 1
                    self.report["failures"].append({"kind": kind, "key": x.get("_key"), "error": err})
                    log.error("%s %s: %s", kind, x.get("_key"), err)
                if n % 500 == 0:
                    log.info("  %s: %d / %d (%s)", kind, n, len(items), dict(res))
        self.report["result"][kind] = dict(res)
        log.info("%s: %s", kind, dict(res))
        return ids

    def read(self):
        self.stores_all = self.live("inventory", "store", 1)
        self.products = self.live("inventory", "product")
        self.stock = self.live("inventory", "stock")
        self.batches = {b["id"]: b for b in self.live("inventory", "batch")}
        log.info("read: %d stores, %d products, %d stock rows, %d batches", len(self.stores_all), len(self.products),
                 len(self.stock), len(self.batches))

    # ── stores ──
    def run_stores(self):
        by_name = {s["name"].strip().lower(): s for s in self.stores_all}
        self.store_map, new = {}, []
        for sid, spec in self.cfg["stores"].items():
            s = by_name.get(spec["name"].lower())
            if s:
                self.store_map[sid] = s["id"]
            else:
                new.append({"_key": sid, "uuid": gid(self.target, "store", sid), "is_active": 1, "parent_store_id": None,
                            "description": f"{spec['name']} ({self.cfg['label']})", **spec})
        self.report["plan"]["stores_new"] = [s["name"] for s in new]
        self.many("stores", new, lambda s: self.insert("inventory", "store", s))
        if new and not self.dry_run:
            fresh = {s["name"].strip().lower(): s for s in self.live("inventory", "store", 1)}
            for s in new:
                got = fresh.get(s["name"].lower())
                if got:
                    if got.get("facility_id") != self.cfg["target_facility"]:
                        raise SystemExit(f"store {s['name']} landed in facility {got.get('facility_id')}")
                    self.store_map[s["_key"]] = got["id"]

    # ── products ──
    def run_products(self):
        sf, tf = self.cfg["source_facility"], self.cfg["target_facility"]
        src = [p for p in self.products if p.get("facility_id") == sf and p.get("is_active", True)]
        by_uuid = {str(p.get("uuid")).lower(): p for p in self.products if p.get("uuid")}
        mine_by_name = {}
        for p in sorted(self.products, key=lambda p: p["id"]):
            if p.get("facility_id") == tf and p.get("is_active", True):
                mine_by_name.setdefault(key(p.get("generic_name")), p)
        codes = {str(p.get("code")).upper() for p in self.products if p.get("code")}
        self.twin, new = {}, []
        for p in src:
            t = by_uuid.get(gid(self.target, "product", p["id"])) or mine_by_name.get(key(p.get("generic_name")))
            if t:
                self.twin[p["id"]] = t
                continue
            base = re.sub(rf"-F{sf}$", "", str(p.get("code") or "")) if p.get("code") else None
            code = f"{base}-F{tf}" if base else None
            if code and code.upper() in codes:
                code = f"{code}-{p['id']}"
            if code:
                codes.add(code.upper())
            new.append({"_key": p["id"], "uuid": gid(self.target, "product", p["id"]), "code": code,
                        **{k: p.get(k) for k in COPY_FIELDS}, "is_active": 1})
        self.report["plan"].update(source_products=len(src), products_already_copied=len(self.twin), products_new=len(new))
        self.many("products", new, lambda x: self.insert("inventory", "product", x))
        if new and not self.dry_run:
            fresh = {str(p.get("uuid")).lower(): p for p in self.live("inventory", "product") if p.get("uuid")}
            wrong = 0
            for x in new:
                got = fresh.get(x["uuid"])
                if got:
                    self.twin[x["_key"]] = got
                    wrong += got.get("facility_id") != tf
            if wrong:
                self.report["failures"].append({"kind": "products", "key": "facility", "error": f"{wrong} landed outside {tf}"})

    # ── stock ──
    def run_stock(self):
        user = self.dst.user_id
        tb = {(b["product_id"], b["store_id"], str(b.get("batch_no"))): b for b in self.batches.values()}
        tstock = {(s["product_id"], s["store_id"], s.get("batch_id")): s for s in self.stock}
        new, upd = [], []
        for s in self.stock:
            if s["store_id"] not in self.store_map or not s.get("batch_id") or (s.get("quantity") or 0) <= 0:
                continue
            b = self.batches.get(s["batch_id"]) or {}
            t = self.twin.get(s["product_id"])
            if not t:
                continue
            ts = self.store_map[s["store_id"]]
            q = int(s["quantity"])
            ex = tb.get((t.get("id"), ts, str(b.get("batch_no")))) if t.get("id") else None
            item = {"_key": f"{s['id']}", "src": s, "b": b, "t": t, "store": ts, "qty": q}
            if ex:
                # never_recount: the target dispenses on its own after the first copy — leave its quantities alone
                if not self.cfg.get("never_recount") and int(ex.get("quantity_available") or 0) != q:
                    item["ex"] = ex
                    upd.append(item)
            else:
                new.append(item)
        self.report["plan"].update(batches_new=len(new), units_new=sum(x["qty"] for x in new), batches_requantified=len(upd))
        if self.dry_run:
            return

        def put(x):
            b, t, q = x["b"], x["t"], x["qty"]
            cost = num(b.get("cost_price") or x["src"].get("average_cost"))
            ok, bid, err = self.insert("inventory", "batch", {
                "uuid": gid(self.target, "batch", x["_key"]), "batch_no": str(b.get("batch_no") or f"L5-{x['_key']}")[:255],
                "product_id": t["id"], "store_id": x["store"], "expiry_date": str(b.get("expiry_date") or "")[:10] or None,
                "cost_price": cost, "selling_price": b.get("selling_price"), "quantity_received": q,
                "quantity_available": q, "status": "active", "notes": f"{self.cfg['label']} (level 3 batch {b.get('id')})"})
            if not ok or not bid:
                return False, None, f"batch: {err or 'no id'}"
            ok, _, err = self.insert("inventory", "stock", {
                "uuid": gid(self.target, "stock", x["_key"]), "product_id": t["id"], "store_id": x["store"], "batch_id": bid,
                "quantity": q, "available_quantity": q, "reserved_quantity": 0, "average_cost": cost,
                "total_value": round(q * cost, 2), "selling_price": x["src"].get("selling_price"),
                "insurance_price": x["src"].get("insurance_price")})
            if not ok:
                return False, None, f"stock: {err}"
            return self.insert("inventory", "stock_movement", {
                "uuid": gid(self.target, "movement", x["_key"]), "product_id": t["id"], "batch_id": bid,
                "batch_no": b.get("batch_no"), "type": "adjustment", "direction": "in", "to_store_id": x["store"],
                "quantity": q, "unit_cost": cost, "total_value": round(q * cost, 2), "opening_balance": 0,
                "closing_balance": q, "reference_type": "stock_take", "idempotency_key": f"facility_mirror:{x['_key']}",
                "user_id": user, "done_by": user, "reason": "Copy of level 3 stock", "notes": self.cfg["label"]})
        self.many("batches_new", new, put)

        def requant(x):
            ex, q = x["ex"], x["qty"]
            ok, _, err = self.update("inventory", "batch", ex["id"], {"quantity_available": q})
            if not ok:
                return False, None, err
            st = tstock.get((ex["product_id"], ex["store_id"], ex["id"]))
            if st:
                return self.update("inventory", "stock", st["id"], {"quantity": q, "available_quantity": q})
            return True, None, None
        self.many("batches_requantified", upd, requant)

    # ── store listings (base rows) ──
    def run_listings(self):
        have = {(s["product_id"], s["store_id"]) for s in self.stock}
        listed = defaultdict(set)
        for s in self.stock:
            if s["store_id"] in self.store_map:
                listed[s["store_id"]].add(s["product_id"])
        rows = []
        for ss, pids in listed.items():
            ts = self.store_map[ss]
            for pid in pids:
                t = self.twin.get(pid)
                if t and t.get("id") and (t["id"], ts) not in have:
                    have.add((t["id"], ts))
                    rows.append({"_key": f"{t['id']}|{ts}", "uuid": gid(self.target, "listing", f"{t['id']}|{ts}"),
                                 "product_id": t["id"], "store_id": ts, "quantity": 0, "available_quantity": 0,
                                 "reserved_quantity": 0, "average_cost": 0, "total_value": 0})
        self.report["plan"]["listings_new"] = len(rows)
        self.many("listings", rows, lambda r: self.insert("inventory", "stock", r))

    def run_verify(self):
        self.read()
        tw = {}
        by_uuid = {str(p.get("uuid")).lower(): p for p in self.products if p.get("uuid")}
        out, bad = {}, []
        for ss, ts in self.store_map.items():
            sp = {s["product_id"] for s in self.stock if s["store_id"] == ss}
            tp = {s["product_id"] for s in self.stock if s["store_id"] == ts}
            su = sum(int(s.get("quantity") or 0) for s in self.stock if s["store_id"] == ss)
            tu = sum(int(s.get("quantity") or 0) for s in self.stock if s["store_id"] == ts)
            name = self.cfg["stores"][ss]["name"]
            out[name] = {"level3_products": len(sp), "level5_products": len(tp), "level3_units": su, "level5_units": tu}
            if len(sp) != len(tp) or su != tu:
                bad.append(name)
        self.report["result"]["verify"] = out
        log.info("verify: %s", json.dumps(out))
        if bad:
            self.report["failures"].append({"kind": "verify", "key": "stores", "error": f"differ: {bad}"})

    def load(self):
        self.read()
        self.run_stores()
        if not hasattr(self, "store_map"):
            self.store_map = {}
        if self.dry_run and len(self.store_map) < len(self.cfg["stores"]):
            for sid in self.cfg["stores"]:
                self.store_map.setdefault(sid, -sid)
        self.run_products()
        if "stock" in self.steps or "listings" in self.steps:
            if not self.dry_run:
                self.read()
                by_uuid = {str(p.get("uuid")).lower(): p for p in self.products if p.get("uuid")}
                for k, t in list(self.twin.items()):
                    self.twin[k] = by_uuid.get(str(t.get("uuid")).lower(), t)
            if "stock" in self.steps:
                self.run_stock()
                if not self.dry_run:
                    self.read()
            if "listings" in self.steps:
                self.run_listings()
        if "verify" in self.steps and not self.dry_run:
            self.run_verify()
        log.info("plan: %s", json.dumps(self.report["plan"], default=str))
        log.info("result: %s", json.dumps(self.report["result"], default=str))
        return self.report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=list(TARGETS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--steps", nargs="*", choices=STEPS, default=STEPS)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    r = Run(a.target, a.dry_run, a.workers, a.steps).load()
    out = _HERE / "output" / "facility_mirror_to_v3"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.target}-{time.strftime('%Y%m%d_%H%M%S')}{'-dry' if a.dry_run else ''}.json").write_text(json.dumps(r, indent=1, default=str))
    sys.exit(1 if r["failures"] else 0)


if __name__ == "__main__":
    main()
