"""
v3_lab_templates_copy.py — copy one V3 org's lab + radiology catalogue and its result templates into another org
(same or another V3 instance), through the gateways. First use: Kisumu Specialist (org284) → St. Vincent de Paul's
Health Centre (stpauls_prod, org 328 / facility 326), 2026-12-03.

What is copied (source categories CATEGORIES, plus every procedure a template line / range / parent points at):
  procedure_categories  by name; a missing one is created
  procedures            matched on the target by name (normalised); a missing one is created with the source's code
                        (suffix -K<n> when the target already uses that code) — never a price
  subprocedures         the test's result setup (result type, units, options, ranges, sample type, TAT, parent):
                        the target's own row for that procedure is updated, else one is inserted
  template_labs         panel lines (sub-tests, order, bold, ranges) exactly as the source has them
  bio_reference_ranges  reference ranges (age group mapped by name)
On a panel / test the source templates, the target's other template lines and ranges are moved onto one inactive
test, <RETIRED_CODE> (the gateway has no delete) so the test shows exactly the source's template; the report's
retired_from keeps each row's original links, to undo it.

Rows get uuid5(source uuid + target key): re-running upserts the same rows, nothing is posted twice.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import threading
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from v3_to_v3_client import V3Client

log = logging.getLogger(__name__)

CATEGORIES = ("Lab", "DENTAL LAB", "Radiology", "UltraSound", "Diagnostics")
NS = uuid.UUID("6f1c7b52-3d1e-4c55-9a43-1b2d2a7c0e11")
SKIP = {"id", "uuid", "created_at", "updated_at", "deleted_at", "organization_id", "created_by", "updated_by"}
PROC_DROP = SKIP | {"sub_category_id", "status_updated_by", "sha_intervention_matched_at", "sha_intervention_source",
                    "sha_intervention_suggested_code", "sha_intervention_suggested_score", "terminology_suggested_at",
                    "terminology_suggested_code", "terminology_suggested_name", "terminology_suggested_system"}
OUT = Path(__file__).resolve().parent / "output" / "v3_lab_templates_copy"
# target tests that aren't in the source but must carry a source panel's template too:
# "<source>><target>" → {source panel id: [target test ids]}
EXTRA_PANELS = {
    # St Paul's own "urinalysis" (URINAL) gets KSH's "Urine Examination, Routine" (LAB-0086) — user, 2026-12-04
    "org284>stpauls_prod": {477813: [4880155]},
}


def norm(x) -> str:
    # '#', '%' and '+' tell tests apart (Monocytes# ≠ Monocytes%, HIV 1+2) — keep them
    return re.sub(r"[^a-z0-9#%+]+", " ", str(x or "").lower()).strip()


def active(p) -> bool:
    return str(p.get("active")).lower() in ("1", "true")


def live(rows):
    return [r for r in rows if not r.get("deleted_at")]


class Run:
    def __init__(self, source: str, target: str, dry_run: bool = True, workers: int = 16, limit: int = 0,
                 use_cache: bool = False):
        self.use_cache = use_cache
        self.src, self.dst = V3Client(source), V3Client(target)
        self.dst.send_facility_header = True
        self.source, self.target = source, target
        self.dry_run, self.workers, self.limit = dry_run, workers, limit
        self.failures: list = []
        self.ignored: list = []
        self._lock = threading.Lock()

    def gid(self, kind: str, src_uuid) -> str:
        return str(uuid.uuid5(NS, f"{self.source}>{self.target}:{kind}:{str(src_uuid).lower()}"))

    # ── gateway writes ───────────────────────────────────────────────────────────────────────────────────────────
    def _many(self, label: str, items: list, fn) -> dict:
        if self.limit:
            items = items[: self.limit]
        if not items:
            return {}
        if self.dry_run:
            return {"would": len(items)}
        res = Counter()

        def one(it):
            try:
                ok, why = fn(it)
            except Exception as e:                    # network gone past the client's retries
                ok, why = False, str(e)[:250]
            with self._lock:
                res["ok" if ok else "failed"] += 1
                if not ok:
                    self.failures.append({"what": label, "item": str(it)[:300], "why": why})
                    if res["failed"] <= 3:
                        log.error("  %s: %s — %s", label, str(it)[:200], why)
                n = sum(res.values())
                if n % 500 == 0:
                    log.info("  %s: %d / %d (%d failed)", label, n, len(items), res["failed"])

        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(one, items))
        log.info("%s: %s", label, dict(res))
        return dict(res)

    def insert(self, svc: str, alias: str, rows: list[dict]) -> dict:
        def fn(row):
            r = self.dst.insert(svc, alias, row, match_on="uuid")
            body = r.json() if r.ok else {}
            bad = any((x or {}).get("ignored") for x in (body.get("data") or []) if isinstance(x, dict))
            return r.ok and not bad, f"{r.status_code} {r.text[:250]}"
        return self._many(f"insert {alias}", rows, fn)

    def update(self, svc: str, alias: str, items: list[tuple[int, dict]]) -> dict:
        def fn(item):
            vid, data = item
            r = self.dst.post(svc, {"action": "update", "model": alias, "source_tenant_id": self.dst.organization_id,
                                    "destination_tenant_id": self.dst.organization_id, "ids": [vid], "data": data})
            body = r.json() if r.ok else {}
            # success with changed:false = the row already holds these values; "ignored" lists columns the model
            # doesn't take (logged, not a failure)
            ign = sorted({str(f) for x in (body.get("data") or []) if isinstance(x, dict)
                          for f in (x.get("ignored") if isinstance(x.get("ignored"), list) else [])})
            if ign:
                with self._lock:
                    if ign not in self.ignored:
                        self.ignored.append(ign)
                        log.info("  %s update: V3 ignores columns %s", alias, ign)
            return r.ok and body.get("success", True) is not False, f"{r.status_code} {r.text[:250]}"
        return self._many(f"update {alias}", items, fn)

    def read(self, c: V3Client, alias: str) -> list[dict]:
        rows = live(c.read_all("evaluation", alias, workers=8))
        log.info("%s %s: %d", c.key, alias, len(rows))
        return rows

    # ── the copy ─────────────────────────────────────────────────────────────────────────────────────────────────
    def load(self) -> dict:
        models = ("procedure_categories", "procedures", "subprocedures", "template_labs", "bio_reference_ranges",
                  "age_groups", "sample_types", "lab_test_additives", "lab_test_categories")
        cache = OUT / f"cache_{self.source}_to_{self.target}.json"
        if self.use_cache and cache.exists():                    # the reads of a dry run just made (subprocedures: 200k+)
            S, T = json.loads(cache.read_text())
            log.info("using cached reads %s", cache)
        else:
            S = {a: self.read(self.src, a) for a in models}
            T = {a: self.read(self.dst, a) for a in models}
            OUT.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps([S, T], default=str))
        org = self.src.organization_id
        sprocs = {p["id"]: p for p in S["procedures"] if p.get("organization_id") in (None, org)}
        scats = {c["id"]: c for c in S["procedure_categories"]}
        tprocs = {p["id"]: p for p in T["procedures"] if p.get("organization_id") in (None, self.dst.organization_id)}
        ssubs = [s for s in S["subprocedures"] if s.get("procedure") in sprocs]
        tl = [r for r in S["template_labs"] if r.get("organization_id") in (None, org)]
        br = [r for r in S["bio_reference_ranges"] if r.get("organization_id") in (None, org)]

        # scope: the categories, plus every procedure a template points at
        scope = {i for i, p in sprocs.items() if (scats.get(p.get("category")) or {}).get("name") in CATEGORIES}
        for s in ssubs:
            if s["procedure"] in scope and s.get("parent") in sprocs:
                scope.add(s["parent"])
        for r in tl:
            scope |= {x for x in (r.get("procedure_id"), r.get("subtest_id")) if x in sprocs}
        for r in br:
            scope |= {x for x in (r.get("procedure_id"), r.get("parent_procedure_id")) if x in sprocs}
        plan = {"source procedures": len(scope),
                "by category": dict(Counter((scats.get(sprocs[i].get("category")) or {}).get("name") for i in scope))}

        # categories
        tcat_by = {norm(c["name"]): c["id"] for c in T["procedure_categories"]}
        new_cats = []
        for cid in {sprocs[i].get("category") for i in scope}:
            c = scats.get(cid)
            if c and norm(c["name"]) not in tcat_by:
                new_cats.append({**{k: v for k, v in c.items() if k not in SKIP | {"parent_category_id"}},
                                 "uuid": self.gid("cat", c["uuid"])})
        res = {"categories": self.insert("evaluation", "procedure_categories", new_cats)}
        if new_cats and not self.dry_run:
            T["procedure_categories"] = self.read(self.dst, "procedure_categories")
            tcat_by = {norm(c["name"]): c["id"] for c in T["procedure_categories"]}
        cat_map = {cid: tcat_by.get(norm((scats.get(cid) or {}).get("name"))) for cid in {sprocs[i].get("category") for i in scope}}

        # procedures: match by name (prefer a test in the same category, active, then lowest id)
        by_name = defaultdict(list)
        for p in tprocs.values():
            by_name[norm(p["name"])].append(p)
        ours = {self.gid("proc", sprocs[i]["uuid"]): i for i in scope}
        pmap, matched, new_procs = {}, 0, []
        tcodes = {str(p.get("code")) for p in tprocs.values()}
        for i in sorted(scope):
            p = sprocs[i]
            gu = self.gid("proc", p["uuid"])
            own = next((t for t in tprocs.values() if str(t.get("uuid")).lower() == gu), None)
            cands = by_name.get(norm(p["name"]), [])
            if own:
                pmap[i] = own["id"]
            elif cands:
                best = sorted(cands, key=lambda t: (str(t.get("code")) != str(p.get("code")),
                                                    t.get("category") != cat_map.get(p.get("category")),
                                                    not active(t), t["id"]))[0]
                pmap[i] = best["id"]
                matched += 1
            else:
                code, n = str(p.get("code") or f"KSH-{i}"), 1
                while code in tcodes:
                    code, n = f"{p.get('code')}-K{n}", n + 1
                tcodes.add(code)
                new_procs.append({**{k: v for k, v in p.items() if k not in PROC_DROP}, "code": code,
                                  "category": cat_map.get(p.get("category")), "uuid": gu})
        plan.update({"procedures matched by name": matched, "procedures to create": len(new_procs)})
        res["procedures"] = self.insert("evaluation", "procedures", new_procs)
        if new_procs and not self.dry_run:
            T["procedures"] = self.read(self.dst, "procedures")
            for t in T["procedures"]:
                i = ours.get(str(t.get("uuid")).lower())
                if i is not None:
                    pmap[i] = t["id"]
        unmapped = [sprocs[i]["name"] for i in scope if i not in pmap]
        if unmapped and not self.dry_run:
            log.warning("%d procedures not on the target: %s", len(unmapped), unmapped[:10])

        def lookup(alias, key="name"):
            sname = {r["id"]: norm(r.get(key)) for r in S[alias]}
            tid = {norm(r.get(key)): r["id"] for r in T[alias]}
            return lambda v: tid.get(sname.get(v)) if v not in (None, "") else None
        sample, additive, labcat = lookup("sample_types"), lookup("lab_test_additives"), lookup("lab_test_categories")

        # age groups: names repeat ('child' ×n) — match on every field but ids / org / timestamps
        def sig(r):
            return tuple(sorted((k, norm(v)) for k, v in r.items() if k not in SKIP))
        t_age = defaultdict(list)
        for r in T["age_groups"]:
            t_age[sig(r)].append(r["id"])
        s_age = {r["id"]: sig(r) for r in S["age_groups"]}
        new_ages = [{**{k: v for k, v in r.items() if k not in SKIP}, "uuid": self.gid("age", r["uuid"])}
                    for r in S["age_groups"] if not t_age.get(s_age[r["id"]])
                    and any(x.get("age_group_id") == r["id"] for x in br)]
        res_age = self.insert("evaluation", "age_groups", new_ages)
        if new_ages and not self.dry_run:
            for r in self.read(self.dst, "age_groups"):
                t_age[sig(r)].append(r["id"])

        def age(v):
            ids = t_age.get(s_age.get(v)) if v not in (None, "") else None
            return min(ids) if ids else None

        # subprocedures — one row per procedure: update the target's, else insert ours
        tsub = {}
        for s in T["subprocedures"]:
            if s.get("procedure") in tprocs:
                tsub.setdefault(s["procedure"], s)
        sub_new, sub_upd, seen = [], [], set()
        for s in ssubs:
            if s["procedure"] not in scope or (s["procedure"] not in pmap and not self.dry_run):
                continue
            tp = pmap.get(s["procedure"]) or ("new", s["procedure"])     # dry run: a test still to create
            if tp in seen:
                continue
            seen.add(tp)
            d = {k: v for k, v in s.items() if k not in SKIP}
            d.update({"procedure": tp, "parent": pmap.get(s.get("parent")) if s.get("parent") else None,
                      "lab_sample_type": sample(s.get("lab_sample_type")), "additive": additive(s.get("additive")),
                      "category": labcat(s.get("category"))})
            if tp in tsub:
                sub_upd.append((tsub[tp]["id"], d))
            else:
                sub_new.append({**d, "uuid": self.gid("sub", s["uuid"])})
        extra = EXTRA_PANELS.get(f"{self.source}>{self.target}", {})
        ssub_by = {}
        for s in ssubs:
            ssub_by.setdefault(s["procedure"], s)
        for sp_id, tids in extra.items():                     # the extra test's own result setup = the panel's
            s = ssub_by.get(sp_id)
            for tid in tids:
                if not s or tid not in tprocs:
                    continue
                d = {k: v for k, v in s.items() if k not in SKIP}
                d.update({"procedure": tid, "parent": None, "lab_sample_type": sample(s.get("lab_sample_type")),
                          "additive": additive(s.get("additive")), "category": labcat(s.get("category"))})
                if tid in tsub:
                    sub_upd.append((tsub[tid]["id"], d))
                else:
                    sub_new.append({**d, "uuid": self.gid("sub", f"{s['uuid']}@{tid}")})
        res["subprocedures"] = self.insert("evaluation", "subprocedures", sub_new)
        res["subprocedures updated"] = self.update("evaluation", "subprocedures", sub_upd)

        # template lines + reference ranges, exactly the source's
        lines = [{**{k: v for k, v in r.items() if k not in SKIP}, "procedure_id": pmap.get(r["procedure_id"]),
                  "subtest_id": pmap.get(r["subtest_id"]), "uuid": self.gid("tl", r["uuid"])}
                 for r in tl if r.get("procedure_id") in scope]
        ranges = [{**{k: v for k, v in r.items() if k not in SKIP}, "procedure_id": pmap.get(r.get("procedure_id")),
                   "parent_procedure_id": pmap.get(r.get("parent_procedure_id")) if r.get("parent_procedure_id") else None,
                   "age_group_id": age(r.get("age_group_id")), "uuid": self.gid("br", r["uuid"])}
                  for r in br if (r.get("parent_procedure_id") or r.get("procedure_id")) in scope]
        for sp_id, tids in extra.items():                     # the same lines / panel ranges on the extra tests
            for tid in [t for t in tids if t in tprocs]:
                lines += [{**{k: v for k, v in r.items() if k not in SKIP}, "procedure_id": tid,
                           "subtest_id": tid if r["subtest_id"] == sp_id else pmap.get(r["subtest_id"]),
                           "uuid": self.gid("tl", f"{r['uuid']}@{tid}")} for r in tl if r.get("procedure_id") == sp_id]
                ranges += [{**{k: v for k, v in r.items() if k not in SKIP},
                            "procedure_id": tid if r.get("procedure_id") == sp_id else pmap.get(r.get("procedure_id")),
                            "parent_procedure_id": tid, "age_group_id": age(r.get("age_group_id")),
                            "uuid": self.gid("br", f"{r['uuid']}@{tid}")}
                           for r in br if r.get("parent_procedure_id") == sp_id
                           or (not r.get("parent_procedure_id") and r.get("procedure_id") == sp_id)]
        no_age = sum(1 for r, s in zip(ranges, [x for x in br if (x.get("parent_procedure_id") or x.get("procedure_id")) in scope])
                     if s.get("age_group_id") and not r["age_group_id"])
        plan.update({"subprocedures to insert": len(sub_new), "subprocedures to update": len(sub_upd),
                     "template lines": len(lines), "reference ranges": len(ranges),
                     "ranges whose age group isn't on the target (sent without)": no_age})
        res["age_groups"] = res_age
        # a target line already on the same panel + sub-test is updated in place (results keep their links)
        t_line = {}
        for r in T["template_labs"]:
            t_line.setdefault((r.get("procedure_id"), r.get("subtest_id")), r)
        line_upd, line_new, keep = [], [], set()
        own_line = {x["uuid"] for x in lines}                 # rows that are (or will be) another source line's own
        for x in lines:
            have = t_line.get((x["procedure_id"], x["subtest_id"]))
            hu = str((have or {}).get("uuid")).lower()
            if have and hu not in keep and (hu not in own_line or hu == x["uuid"]) and x["procedure_id"] is not None:
                keep.add(str(have.get("uuid")).lower())
                line_upd.append((have["id"], {k: v for k, v in x.items() if k != "uuid"}))
            else:
                line_new.append(x)
        plan.update({"template lines updated in place": len(line_upd), "template lines inserted": len(line_new)})
        res["template_labs"] = self.insert("evaluation", "template_labs", line_new)
        res["template_labs updated"] = self.update("evaluation", "template_labs", line_upd)
        res["bio_reference_ranges"] = self.insert("evaluation", "bio_reference_ranges", ranges)

        # the target's other lines / ranges on the tests we templated → one inactive retired test
        keep |= {x["uuid"] for x in line_new + ranges}
        panels = {x["procedure_id"] for x in lines} | {x["parent_procedure_id"] or x["procedure_id"] for x in ranges}
        old_lines = [r for r in T["template_labs"] if r.get("procedure_id") in panels and str(r.get("uuid")).lower() not in keep]
        old_ranges = [r for r in T["bio_reference_ranges"] if (r.get("parent_procedure_id") or r.get("procedure_id")) in panels
                      and str(r.get("uuid")).lower() not in keep]
        plan.update({"target lines retired": len(old_lines), "target ranges retired": len(old_ranges)})
        res["retired_from"] = {"template_labs": {r["id"]: [r.get("procedure_id"), r.get("subtest_id")] for r in old_lines},
                               "bio_reference_ranges": {r["id"]: [r.get("procedure_id"), r.get("parent_procedure_id")]
                                                        for r in old_ranges}}
        if (old_lines or old_ranges) and not self.dry_run:
            code = f"{self.target.upper()}-RETIRED-LABTPL"
            self.insert("evaluation", "procedures", [{"uuid": self.gid("retired", code), "code": code, "name": code,
                                                       "active": 0, "category": cat_map.get(next(iter(cat_map)))}])
            rid = next((t["id"] for t in self.read(self.dst, "procedures")
                        if str(t.get("uuid")).lower() == self.gid("retired", code)), None)
            if rid:
                res["template_labs retired"] = self.update("evaluation", "template_labs",
                                                           [(r["id"], {"procedure_id": rid, "subtest_id": rid}) for r in old_lines])
                res["ranges retired"] = self.update("evaluation", "bio_reference_ranges",
                                                    [(r["id"], {"procedure_id": rid, "parent_procedure_id": rid}) for r in old_ranges])
            else:
                self.failures.append({"what": "retired test", "why": "not created"})
        report = {"source": self.source, "target": self.target, "target_org": self.dst.organization_id,
                  "dry_run": self.dry_run, "plan": plan, **res, "failures": self.failures,
                  "procedure_map": {str(k): v for k, v in pmap.items()}}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{self.source}_to_{self.target}{'_dry' if self.dry_run else ''}.json").write_text(json.dumps(report, default=str, indent=1))
        return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="org284")
    ap.add_argument("--target", default="stpauls_prod")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cache", action="store_true", help="reuse the last run's reads")
    a = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
    rep = Run(a.source, a.target, not a.apply, a.workers, a.limit, a.cache).load()
    print(json.dumps({k: rep[k] for k in rep if k not in ("procedure_map", "retired_from")}, default=str, indent=1)[:6000])
