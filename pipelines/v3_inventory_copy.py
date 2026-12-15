"""
v3_inventory_copy.py — make one organisation's PRODUCTS and STOCK on another V3 instance match the source, through the
model gateway on both sides. Nothing else is copied (no sales, movements history, orders, patients).

First use: KSH (2026-12-15, Mbatia): prod org 284 / facility 283 → app migrate org 4 / facility 4 ("products and stock
only"). The two instances have DIFFERENT ids for the same org, so every link is translated:

  lookups   product categories, units, stores: matched by uuid, then by name (case / spacing ignored); a source row
            with no match is created on the target with the SOURCE uuid.
  products  matched by uuid, then code, then name. New → inserted (source uuid, translated category / unit). Matched →
            the copied fields are set to the source values where they differ (prices, names, flags, deleted / active).
  batches   matched by uuid, then (product, store, batch no.). New → inserted; matched → quantities set to the source's.
  stock     matched by uuid, then (product, store, batch). New → inserted; matched → quantity / available / reserved /
            cost / value / prices set to the source's. Target stock rows of a mirrored store that the source does NOT
            have are set to 0 (never deleted) when zero_extra is on.
  verify    read both sides again: every source product / batch / stock row has its twin, every compared field equal,
            and per store the products listed and units held are the same. Any difference fails the step.

Safety: the target login must belong to the configured target org / facility (checked at login), every write names that
org (destination_tenant_id), and every row written is read back — a row outside the target facility stops the run.
Re-running is safe: rows are matched first, so nothing is posted twice.

    python v3_inventory_copy.py --target ksh_prod_to_migrate [--dry-run] [--steps lookups products batches stock verify]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

log = logging.getLogger("v3_inventory_copy")
_HERE = Path(__file__).resolve().parent
STEPS = ["lookups", "products", "batches", "stock", "verify", "dedupe"]
NS = uuid.UUID("6c2b9d0e-7a41-4f5e-9b3a-2e8d1c7f4a60")
READ_WORKERS = 6          # target pages at once
SOURCE_READERS = 3        # source pages at once (prod KSH: ~35 s a page; more readers overloaded it)
SNAPSHOT_MAX_AGE = 6 * 3600
os.environ.setdefault("V3V3_READ_TIMEOUT", "360")   # a prod stock page can take > 2 min under load

TARGETS = {
    "ksh_prod_to_migrate": {
        "label": "KSH products + stock, prod org 284 → migrate org 4 (2026-12-15)",
        "source": "prod284",          # Connection afya_v3_prod284 — prod, org 284 / facility 283 (developer)
        "target": "ksh_migrate",      # Connection afya_v3_ksh_migrate — app migrate, org 4 / facility 4
        "source_org": 284, "source_facility": 283,
        "target_org": 4, "target_facility": 4,
        "zero_extra": True,           # target stock rows the source doesn't have → quantity 0 (never deleted)
    },
}

CATEGORY_FIELDS = ["name", "description", "code", "is_consumable", "is_drug", "is_optical", "cash_markup", "credit_markup"]
UNIT_FIELDS = ["name", "symbol", "description"]
STORE_FIELDS = ["name", "code", "type", "is_consumable", "description", "location", "can_order_from_suppliers",
                "can_update_product_prices", "auto_save_drafts", "is_main_store", "is_active", "open_time", "close_time"]
# every product column that holds a value, not an id of another table (those are translated or left alone)
PRODUCT_FIELDS = ["generic_name", "code", "item_no", "description", "level_of_use", "product_group", "mah",
                  "authorised_distributor", "strength", "formulation", "dosage_form_raw", "dispensable_amount",
                  "instructions", "label_type", "reorder_level", "pack_size", "sold_as", "indications", "dosage",
                  "adverse_reactions", "interactions", "contraindications", "mechanism_of_action", "pregnancy_safety",
                  "therapeutic_class", "anatomical_main_group", "therapeutic_subgroup", "chemical_subgroup",
                  "keml_ref_no", "keml_medicine", "keml_category", "keml_sub_section", "aware_class", "selling_price",
                  "insurance_price", "cost_price", "trade_price", "retail_margin", "discount_price", "is_active",
                  "requires_prescription", "track_expiry", "track_batch", "has_variants", "track_serial_numbers"]
PRODUCT_LINKS = {"category_id": "category", "unit_id": "unit"}
BATCH_FIELDS = ["batch_no", "expiry_date", "manufacture_date", "cost_price", "selling_price", "quantity_received",
                "quantity_available", "status", "notes"]
STOCK_FIELDS = ["quantity", "reserved_quantity", "available_quantity", "average_cost", "total_value", "selling_price",
                "insurance_price", "discount_price"]


def norm(v):
    """Comparable form of a field value: numbers as rounded floats, booleans as 0/1, dates to the day / second,
    blank strings as None."""
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    s = str(v).strip()
    if s == "":
        return None
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return round(float(s), 4)
    if s.lower() in ("true", "false"):
        return int(s.lower() == "true")
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}:\d{2}))?.*", s)
    if m:
        return m.group(1) if not m.group(2) or m.group(2) == "00:00:00" else f"{m.group(1)} {m.group(2)}"
    return s


def key(v):
    return re.sub(r"[^a-z0-9]+", " ", str(v or "").lower()).strip()


def uid(r):
    return str(r.get("uuid") or "").strip().lower() or None


class Run:
    def __init__(self, target, dry_run=False, workers=16, steps=None, fresh_source=False):
        self.cfg = TARGETS[target]
        try:
            from pipelines_common import use_pipelines_dir
            use_pipelines_dir([self.cfg["source"], self.cfg["target"]])
        except (ImportError, RuntimeError):
            from dotenv import load_dotenv
            load_dotenv(_HERE / ".env", override=False)
            sys.path.insert(0, str(_HERE))
        from v3_to_v3_client import V3Client
        self.target, self.dry_run, self.workers, self.fresh_source = target, dry_run, workers, fresh_source
        self.steps = [s for s in STEPS if s in (steps or STEPS)]
        self.src = V3Client(self.cfg["source"], organization_id=self.cfg["source_org"],
                            facility_id=self.cfg["source_facility"])
        self.dst = V3Client(self.cfg["target"], organization_id=self.cfg["target_org"],
                            facility_id=self.cfg["target_facility"])
        for side, c, fac in (("source", self.src, "source_facility"), ("target", self.dst, "target_facility")):
            c.token()                     # V3Client refuses an account of another organisation
            if c.platform:
                raise SystemExit(f"{side}: platform accounts are not allowed here — use a login of the org itself")
            if c.facility_id != self.cfg[fac]:
                raise SystemExit(f"{side}: login is in facility {c.facility_id}, expected {self.cfg[fac]}")
        log.info("source %r → target %r", self.src, self.dst)
        self.report = {"target": target, "dry_run": dry_run, "plan": {}, "result": {}, "failures": [], "verify": {}}
        self.maps = {"category": {}, "unit": {}, "store": {}, "product": {}, "batch": {}}
        self._lock = threading.Lock()

    # ── reading ──────────────────────────────────────────────────────────
    def read(self, side, alias, live_only=False, workers=None):
        """Every row of the org. Pages are read READ_WORKERS at a time (one gateway page of a big table takes
        ~35 s on prod — 17k products one by one would be 20 min); read_all re-reads short pages and follows rows
        added past the last page while reading."""
        c = self.src if side == "source" else self.dst
        t0 = time.time()
        rows = list(c.read_all("inventory", alias, workers=workers or READ_WORKERS))
        seen, out = set(), []
        for x in rows:
            if x.get("id") in seen:
                continue
            seen.add(x.get("id"))
            if x.get("organization_id") not in (None, c.organization_id):
                raise SystemExit(f"{side} {alias} row {x.get('id')} belongs to org {x.get('organization_id')}")
            if live_only and x.get("deleted_at"):
                continue
            out.append(x)
        log.info("read %s %s: %d rows in %.0fs", side, alias, len(out), time.time() - t0)
        return out

    def snapshot_path(self):
        d = Path(os.getenv("V3INV_STATE_DIR") or "/tmp/v3_inventory_copy")
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{self.target}-source.json"

    def read_source(self, names, fresh=False):
        """The source tables, read ONCE and kept as a snapshot: a re-run (after a failure) and verify reuse it
        instead of loading the source again — prod's inventory gateway is slow and was overloaded (503) by
        repeated full reads. fresh=True (DAG param) reads the source again."""
        f = self.snapshot_path()
        if not fresh and f.exists() and time.time() - f.stat().st_mtime < SNAPSHOT_MAX_AGE:
            snap = json.loads(f.read_text())
            if all(n in snap for n in names):
                log.info("source: snapshot %s from %s (%s)", f, time.strftime("%H:%M:%S", time.gmtime(f.stat().st_mtime)),
                         {n: len(snap[n]) for n in names})
                return {n: snap[n] for n in names}
        out = {}
        for n in names:                 # one table at a time, SOURCE_READERS pages at once: light on the source
            out[n] = self.read("source", n, workers=SOURCE_READERS)
        f.write_text(json.dumps(out, default=str))
        log.info("source snapshot saved: %s", f)
        return out

    def read_all_sides(self, names=("product_category", "unit", "store", "product", "batch", "stock"),
                       fresh_source=False):
        with ThreadPoolExecutor(len(names)) as ex:
            tf = {n: ex.submit(self.read, "target", n) for n in names}
            self.S = self.read_source(names, fresh=fresh_source)
            self.T = {n: f.result() for n, f in tf.items()}

    # ── writing ──────────────────────────────────────────────────────────
    def _ok(self, r):
        try:
            body = r.json() if r.content else {}
        except ValueError:
            body = {}
        ok = r.ok and (body.get("success", True) if isinstance(body, dict) else True)
        data = body.get("data") if isinstance(body, dict) else None
        rid = data.get("id") if isinstance(data, dict) else None
        return ok, rid, data if isinstance(data, dict) else {}, (None if ok else f"{r.status_code} {r.text[:300]}")

    def insert(self, alias, data):
        data = {k: v for k, v in data.items() if v is not None}
        ok, rid, row, err = self._ok(self.dst.insert("inventory", alias, data, match_on=None))
        if ok and row and row.get("facility_id") not in (None, self.cfg["target_facility"]):
            raise SystemExit(f"STOP: {alias} {rid} was written to facility {row.get('facility_id')}, "
                             f"expected {self.cfg['target_facility']}")
        return ok, rid, err

    def update(self, alias, rid, data):
        ok, _, row, err = self._ok(self.dst.post("inventory", {
            "action": "update", "model": alias, "destination_tenant_id": self.cfg["target_org"], "ids": [rid],
            "data": data}, timeout=120))
        return ok, rid, err

    def many(self, kind, items, fn):
        """Run fn over items in parallel; count ok / failed; return {item _key: new id}."""
        self.report["plan"][kind] = len(items)
        if self.dry_run or not items:
            for x in items[:5]:
                log.info("  dry-run %s: %s", kind, json.dumps({k: v for k, v in x.items() if not k.startswith("__")},
                                                              default=str)[:600])
            return {}
        res, ids = Counter(), {}

        def one(x):
            try:
                return (x, *fn(x))
            except SystemExit:
                raise
            except Exception as e:
                return x, False, None, f"{type(e).__name__}: {str(e)[:200]}"
        with ThreadPoolExecutor(self.workers) as ex:
            for n, (x, ok, rid, err) in enumerate(ex.map(one, items), 1):
                if ok:
                    res["ok"] += 1
                    ids[x.get("_key")] = rid
                else:
                    res["failed"] += 1
                    self.report["failures"].append({"kind": kind, "key": x.get("_key"), "error": err})
                    log.error("%s %s: %s", kind, x.get("_key"), err)
                if n % 500 == 0:
                    log.info("  %s: %d / %d (%s)", kind, n, len(items), dict(res))
        self.report["result"][kind] = dict(res)
        log.info("%s: %s", kind, dict(res))
        return ids

    @staticmethod
    def diff(s, t, fields):
        return {f: s.get(f) for f in fields if f in s and norm(s.get(f)) != norm(t.get(f))}

    # ── matching ─────────────────────────────────────────────────────────
    def match(self, src_rows, tgt_rows, keys):
        """source id → target row: by uuid, then each key function in turn (first target row wins, live first)."""
        by_uuid = {uid(t): t for t in tgt_rows if uid(t)}
        idx = []
        for k in keys:
            d = {}
            for t in sorted(tgt_rows, key=lambda r: (bool(r.get("deleted_at")), r["id"])):
                kv = k(t)
                if kv:
                    d.setdefault(kv, t)
            idx.append(d)
        out, used = {}, set()
        for s in src_rows:
            t = by_uuid.get(uid(s))
            if not t:
                for k, d in zip(keys, idx):
                    kv = k(s)
                    c = d.get(kv) if kv else None
                    if c and c["id"] not in used:
                        t = c
                        break
            if t:
                out[s["id"]] = t
                used.add(t["id"])
        return out

    # ── lookups ──────────────────────────────────────────────────────────
    def run_lookups(self):
        for kind, alias, fields, keys in (
                ("category", "product_category", CATEGORY_FIELDS, [lambda r: key(r.get("name"))]),
                ("unit", "unit", UNIT_FIELDS, [lambda r: key(r.get("name")), lambda r: key(r.get("symbol"))]),
                ("store", "store", STORE_FIELDS, [lambda r: key(r.get("name")), lambda r: key(r.get("code"))])):
            src = [r for r in self.S[alias] if not r.get("deleted_at")]
            m = self.match(src, self.T[alias], keys)
            self.maps[kind] = {sid: t["id"] for sid, t in m.items()}
            new = [{"_key": s["id"], "uuid": s.get("uuid"), **{f: s.get(f) for f in fields}}
                   for s in src if s["id"] not in m]
            if kind == "category":   # parents first; parent link translated after
                new.sort(key=lambda x: x["_key"])
            self.report["plan"][f"{kind}_matched"] = len(m)
            ids = self.many(f"{kind}_new", new, lambda x: self.insert(alias, {k: v for k, v in x.items()
                                                                             if not k.startswith("_")}))
            self.maps[kind].update(ids)
            if kind == "store":
                self.report["plan"]["store_map"] = {
                    next(s["name"] for s in src if s["id"] == sid): tid for sid, tid in self.maps["store"].items()}

    # ── products ─────────────────────────────────────────────────────────
    def product_body(self, s):
        body = {f: s.get(f) for f in PRODUCT_FIELDS if f in s}
        for col, kind in PRODUCT_LINKS.items():
            v = s.get(col)
            body[col] = self.maps[kind].get(v) if v is not None else None
            if v is not None and body[col] is None:
                raise ValueError(f"{col} {v} has no twin on the target")
        return body

    def run_products(self):
        """The gateway never changes deleted_at, so on the target 'deleted' is is_active = 0: a product deleted on the
        source is set inactive on its twin; a live source product is only matched to a LIVE target row — a twin the
        target deleted can't be brought back, so a live copy is inserted instead."""
        src = self.S["product"]
        keys = [lambda r: key(r.get("code")), lambda r: key(r.get("generic_name"))]
        live_t = [t for t in self.T["product"] if not t.get("deleted_at")]
        m = self.match([s for s in src if not s.get("deleted_at")], live_t, keys)
        m.update(self.match([s for s in src if s.get("deleted_at")], self.T["product"], keys))
        taken = {uid(t) for t in self.T["product"] if uid(t)}
        new, upd = [], []
        for s in src:
            t = m.get(s["id"])
            try:
                body = self.product_body(s)
            except ValueError as e:
                self.report["failures"].append({"kind": "product", "key": s["id"], "error": str(e)})
                continue
            if s.get("deleted_at"):
                body["is_active"] = False          # deleted on the source = inactive on the target
            if not t:
                if s.get("deleted_at"):
                    continue                     # deleted on the source and never on the target: nothing to do
                u = uid(s)
                if not u or u in taken:          # the source uuid belongs to a row the target deleted
                    u = str(uuid.uuid5(NS, f"{self.target}|product|{s['id']}"))
                new.append({"_key": s["id"], "uuid": u, **body})
                continue
            self.maps["product"][s["id"]] = t["id"]
            d = self.diff(body, t, list(body))
            if d:
                upd.append({"_key": s["id"], "_id": t["id"], **d})
        self.report["plan"]["product_matched"] = len(m)
        ids = self.many("product_new", new, lambda x: self.insert("product", {k: v for k, v in x.items()
                                                                           if not k.startswith("_")}))
        self.maps["product"].update(ids)
        self.many("product_updated", upd, lambda x: self.update("product", x["_id"], {k: v for k, v in x.items()
                                                                                   if not k.startswith("_")}))

    # ── batches ──────────────────────────────────────────────────────────
    def run_batches(self):
        src = [b for b in self.S["batch"] if not b.get("deleted_at")]
        tp, ts = self.maps["product"], self.maps["store"]
        k3 = lambda r, tr=False: ((r.get("product_id"), r.get("store_id"), key(r.get("batch_no"))) if tr else
                                  (tp.get(r.get("product_id")), ts.get(r.get("store_id")), key(r.get("batch_no"))))
        tidx = {k3(t, True): t for t in self.T["batch"] if not t.get("deleted_at")}
        by_uuid = {uid(t): t for t in self.T["batch"] if uid(t)}
        new, upd = [], []
        for s in src:
            if s.get("product_id") not in tp or s.get("store_id") not in ts:
                self.report["failures"].append({"kind": "batch", "key": s["id"],
                                                "error": f"product {s.get('product_id')} / store {s.get('store_id')} "
                                                         "has no twin"})
                continue
            body = {f: s.get(f) for f in BATCH_FIELDS if f in s}
            body.update(product_id=tp[s["product_id"]], store_id=ts[s["store_id"]])
            t = by_uuid.get(uid(s)) or tidx.get(k3(s))
            if t:
                self.maps["batch"][s["id"]] = t["id"]
                d = self.diff(body, t, list(body))
                if d:
                    upd.append({"_key": s["id"], "_id": t["id"], **d})
            else:
                new.append({"_key": s["id"], "uuid": s.get("uuid"), **body})
        ids = self.many("batch_new", new, lambda x: self.insert("batch", {k: v for k, v in x.items()
                                                                       if not k.startswith("_")}))
        self.maps["batch"].update(ids)
        self.many("batch_updated", upd, lambda x: self.update("batch", x["_id"], {k: v for k, v in x.items()
                                                                               if not k.startswith("_")}))

    # ── stock ────────────────────────────────────────────────────────────
    def run_stock(self):
        tp, ts, tb = self.maps["product"], self.maps["store"], self.maps["batch"]
        src = self.S["stock"]
        tgt = self.T["stock"]
        by_uuid = {uid(t): t for t in tgt if uid(t)}
        tidx = defaultdict(list)
        for t in sorted(tgt, key=lambda r: r["id"]):
            tidx[(t.get("product_id"), t.get("store_id"), t.get("batch_id"))].append(t)
        used, new, upd = set(), [], []
        for s in src:
            pid, sid, bid = tp.get(s.get("product_id")), ts.get(s.get("store_id")), s.get("batch_id")
            tbid = tb.get(bid) if bid else None
            if pid is None or sid is None or (bid and tbid is None):
                if not (s.get("quantity") or 0) and not (s.get("available_quantity") or 0) and pid is None:
                    continue           # an empty listing of a product deleted on the source and absent on the target
                self.report["failures"].append({"kind": "stock", "key": s["id"],
                                                "error": f"product {s.get('product_id')}→{pid} store "
                                                         f"{s.get('store_id')}→{sid} batch {bid}→{tbid}"})
                continue
            body = {f: s.get(f) for f in STOCK_FIELDS if f in s}
            body.update(product_id=pid, store_id=sid, batch_id=tbid)
            t = by_uuid.get(uid(s))
            if not t or t["id"] in used:
                t = next((c for c in tidx.get((pid, sid, tbid), []) if c["id"] not in used), None)
            if t:
                used.add(t["id"])
                d = self.diff(body, t, list(body))   # links too: a stock row re-pointed to a new twin
                if d:
                    upd.append({"_key": s["id"], "_id": t["id"], **d})
            else:
                new.append({"_key": s["id"], "uuid": s.get("uuid"), **body})
        zero = []
        if self.cfg.get("zero_extra"):
            mirrored = set(ts.values())
            for t in tgt:
                if t["id"] not in used and t.get("store_id") in mirrored and (
                        norm(t.get("quantity")) or norm(t.get("available_quantity")) or norm(t.get("reserved_quantity"))):
                    zero.append({"_key": f"t{t['id']}", "_id": t["id"], "quantity": 0, "available_quantity": 0,
                                 "reserved_quantity": 0, "total_value": 0})
        self.report["plan"]["stock_units_source"] = sum(float(s.get("quantity") or 0) for s in src)
        self.many("stock_new", new, lambda x: self.insert("stock", {k: v for k, v in x.items() if not k.startswith("_")}))
        self.many("stock_updated", upd, lambda x: self.update("stock", x["_id"], {k: v for k, v in x.items()
                                                                               if not k.startswith("_")}))
        self.many("stock_zeroed (target-only rows)", zero,
                  lambda x: self.update("stock", x["_id"], {k: v for k, v in x.items() if not k.startswith("_")}))

    # ── dedupe (target only, on request) ─────────────────────────────────
    def run_dedupe(self):
        """Duplicate product names among the target org's ACTIVE products (Mbatia, 2026-12-15, after the KSH copy —
        prod's own 452 duplicate names came across 1:1): per name keep every copy that holds stock (none stocked →
        the one with a code, else the oldest) and switch the rest off (is_active = 0 — the gateway can't delete).
        Reversible: the switched-off ids are saved in the report (undo)."""
        prods = self.read("target", "product")
        stock = self.read("target", "stock")
        held = Counter()
        for x in stock:
            held[x["product_id"]] += float(x.get("quantity") or 0)
        act = lambda p: not p.get("deleted_at") and p.get("is_active") in (True, 1, "1")
        groups = defaultdict(list)
        for p in prods:
            if act(p) and key(p.get("generic_name")):
                groups[key(p.get("generic_name"))].append(p)
        off, how = [], Counter()
        for k, ps in groups.items():
            if len(ps) < 2:
                continue
            keep = [p for p in ps if held[p["id"]] > 0]
            if keep:
                how["stocked copies kept" if len(keep) == 1 else "2+ stocked copies all kept"] += 1
            else:
                keep = [sorted(ps, key=lambda p: (0 if p.get("code") else 1, p["id"]))[0]]
                how["none stocked: coded / oldest kept"] += 1
            ids = {p["id"] for p in keep}
            off += [p for p in ps if p["id"] not in ids]
        self.report["plan"]["dedupe_groups"] = dict(how)
        self.report["undo"] = {"products_switched_off": [p["id"] for p in off]}
        self.report["detail_dedupe"] = [f"{p['id']} {p.get('code')} {p.get('generic_name')}" for p in off[:100]]
        log.info("dedupe: %d duplicate names %s -> %d products off", sum(how.values()), dict(how), len(off))
        self.many("dedupe_switched_off", [{"_key": p["id"], "_id": p["id"]} for p in off],
                  lambda x: self.update("product", x["_id"], {"is_active": 0}))
        if not self.dry_run and off:
            f = self.snapshot_path().with_name(f"{self.target}-dedupe-undo-{time.strftime('%Y%m%d_%H%M%S')}.json")
            f.write_text(json.dumps(self.report["undo"]))
            log.info("undo list (ids switched off): %s", f)

    # ── verify ───────────────────────────────────────────────────────────
    def run_verify(self):
        """Fresh read of the target, compared with the source snapshot this run copied from (fresh_source re-reads
        the source too); rebuild the maps by matching only; compare everything."""
        self.read_all_sides(fresh_source=self.fresh_source)
        saved = self.dry_run
        self.dry_run = True                                  # matching passes only: plan counts = what still differs
        self.report["plan"] = {}
        self.run_lookups()
        self.run_products()
        self.run_batches()
        self.run_stock()
        self.dry_run = saved
        left = {k: v for k, v in self.report["plan"].items()
                if isinstance(v, int) and v and not k.endswith("_matched") and k != "stock_units_source"}
        tp, ts = self.maps["product"], self.maps["store"]
        sname = {s["id"]: s["name"] for s in self.S["store"]}
        per_store, bad = {}, []
        for s_id, t_id in ts.items():
            sp = {tp.get(x["product_id"]) for x in self.S["stock"] if x["store_id"] == s_id}
            tpp = {x["product_id"] for x in self.T["stock"] if x["store_id"] == t_id}
            su = round(sum(float(x.get("quantity") or 0) for x in self.S["stock"] if x["store_id"] == s_id), 2)
            tu = round(sum(float(x.get("quantity") or 0) for x in self.T["stock"] if x["store_id"] == t_id), 2)
            row = {"source_products": len(sp), "target_products": len(tpp), "missing_on_target": len(sp - tpp),
                   "source_units": su, "target_units": tu}
            per_store[sname.get(s_id, s_id)] = row
            if sp - tpp or su != tu:
                bad.append(sname.get(s_id, s_id))
        sprod = [p for p in self.S["product"] if not p.get("deleted_at")]
        tprod_live = {p["id"] for p in self.T["product"] if not p.get("deleted_at")}
        summary = {"source_live_products": len(sprod),
                   "twins_live_on_target": sum(1 for p in sprod if tp.get(p["id"]) in tprod_live),
                   "source_batches": len([b for b in self.S["batch"] if not b.get("deleted_at")]),
                   "source_stock_rows": len(self.S["stock"]),
                   "still_differs": left, "per_store": per_store}
        self.report["verify"] = summary
        log.info("verify: %s", json.dumps(summary, default=str, indent=1))
        if left or bad or summary["twins_live_on_target"] != len(sprod):
            self.report["failures"].append({"kind": "verify", "key": "all",
                                            "error": f"still differs: {left}; stores differ: {bad}; live product twins "
                                                     f"{summary['twins_live_on_target']}/{len(sprod)}"})

    def _stage(self, name, fn, reread):
        """Run one stage. A stage that wasn't selected only matches (builds its id map, writes nothing). After a
        stage that wrote, the target tables it wrote are read again and it is re-run as a match-only pass, so the
        maps include the new ids (the gateway's insert answer isn't trusted for that alone)."""
        saved = self.dry_run
        if name not in self.steps:
            self.dry_run = True
        plan_before = dict(self.report["plan"])
        wrote_before = sum(v.get("ok", 0) for v in self.report["result"].values() if isinstance(v, dict))
        try:
            fn()
        finally:
            self.dry_run = saved
        if name not in self.steps:
            self.report["plan"] = plan_before      # a match-only pass doesn't count as planned work
            return
        wrote = sum(v.get("ok", 0) for v in self.report["result"].values() if isinstance(v, dict)) - wrote_before
        if not self.dry_run and wrote and reread:
            for alias in reread:
                self.T[alias] = self.read("target", alias)
            self.dry_run = True
            plan = dict(self.report["plan"])
            try:
                fn()
            finally:
                self.dry_run = saved
                self.report["plan"] = plan

    def load(self):
        t0 = time.time()
        work = [s for s in self.steps if s not in ("verify", "dedupe")]
        if work:
            self.read_all_sides(fresh_source=self.fresh_source)
            last = max(STEPS.index(s) for s in work)
            self._stage("lookups", self.run_lookups, ["product_category", "unit", "store"])
            if last >= STEPS.index("products"):
                self._stage("products", self.run_products, ["product"])
            if last >= STEPS.index("batches"):
                self._stage("batches", self.run_batches, ["batch"])
            if last >= STEPS.index("stock"):
                self._stage("stock", self.run_stock, [])
        if "verify" in self.steps and not self.dry_run:
            self.run_verify()
        if "dedupe" in self.steps:
            self.run_dedupe()
        seen, uniq = set(), []
        for f in self.report["failures"]:
            k = json.dumps(f, sort_keys=True, default=str)
            if k not in seen:
                seen.add(k)
                uniq.append(f)
        self.report["failures"] = uniq
        self.report["seconds"] = round(time.time() - t0)
        log.info("plan: %s", json.dumps(self.report["plan"], default=str))
        log.info("result: %s", json.dumps(self.report["result"], default=str))
        return self.report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=list(TARGETS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--steps", nargs="*", choices=STEPS, default=STEPS)
    ap.add_argument("--fresh-source", action="store_true", help="read the source again, not the snapshot")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    r = Run(a.target, a.dry_run, a.workers, a.steps, a.fresh_source).load()
    out = _HERE / "output" / "v3_inventory_copy"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.target}-{time.strftime('%Y%m%d_%H%M%S')}{'-dry' if a.dry_run else ''}.json").write_text(
        json.dumps(r, indent=1, default=str))
    sys.exit(1 if r["failures"] else 0)


if __name__ == "__main__":
    main()
