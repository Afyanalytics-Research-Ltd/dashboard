#!/usr/bin/env python3
"""
Databend storage garbage collector (open-source edition).

Why: Databend OSS never deletes the files of dropped / replaced tables
(VACUUM DROP TABLE is Enterprise-only and our licence has expired). Every
bisync full copy (staging table + swap + drop) therefore leaks one full copy
of the table on disk. This script reclaims that space safely, and also trims
old live-table snapshots, stale query-spill files and old Databend logs.

Safety rules for deleting a table directory  <data>/<db_id>/<table_id>/:
  * table_id is NOT a live table (system.tables), and
  * it is not a recently dropped table that can still be UNDROPped
    (system.tables_with_history, dropped_on newer than --keep-dropped-days), and
  * no file in it was modified in the last --min-age-hours (covers tables a
    running job is creating right now, before they are committed to meta).
Directories of databases that no longer exist are only reported, never deleted.

Run on the Docker host as root (it reads the volume directly):
    sudo python3 databend_gc.py                # dry run: report only
    sudo python3 databend_gc.py --apply        # delete
Options: --no-purge (skip OPTIMIZE ... PURGE), --no-spill, --no-logs
"""
import argparse
import base64
import json
import os
import shutil
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone

DATA = os.getenv("DATABEND_DATA_DIR", "/var/lib/docker/volumes/dashboard-databend_databend-data/_data")
LOGS = os.getenv("DATABEND_LOG_DIR", "/var/lib/docker/volumes/dashboard-databend_databend-logs/_data")
SYSTEM_DIRS = {"_query_spill", "_cache", "_result_cache", "_tmp"}


def env(path):
    out = {}
    try:
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return out


class Bend:
    def __init__(self, url, user, password):
        self.url = url.rstrip("/") + "/v1/query"
        self.auth = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()

    def q(self, sql, timeout=1800):
        body = json.dumps({"sql": sql, "pagination": {"max_rows_per_page": 100000, "wait_time_secs": 60}}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json", "Authorization": self.auth})
        d = json.load(urllib.request.urlopen(req, timeout=timeout))
        rows = list(d.get("data") or [])
        while d.get("next_uri") and not d.get("error"):
            nxt = self.url.rsplit("/v1/query", 1)[0] + d["next_uri"]
            d = json.load(urllib.request.urlopen(urllib.request.Request(nxt, headers={"Authorization": self.auth}), timeout=timeout))
            rows += d.get("data") or []
        if d.get("error"):
            raise RuntimeError(f"{sql[:80]}: {d['error']}")
        return rows


def du(path):
    total, newest = 0, 0.0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                st = os.lstat(os.path.join(root, f))
            except FileNotFoundError:
                continue
            total += st.st_size
            newest = max(newest, st.st_mtime)
    return total, newest


def gb(n):
    return f"{n / 1e9:.2f} GB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--env", default="/home/ubuntu/dashboard/.env")
    ap.add_argument("--url", default=None)
    ap.add_argument("--keep-dropped-days", type=float, default=2)
    ap.add_argument("--min-age-hours", type=float, default=6)
    ap.add_argument("--spill-age-hours", type=float, default=6)
    ap.add_argument("--log-days", type=int, default=7)
    ap.add_argument("--no-purge", action="store_true")
    ap.add_argument("--no-spill", action="store_true")
    ap.add_argument("--no-logs", action="store_true")
    a = ap.parse_args()

    if not os.path.isdir(DATA):
        print(f"databend data dir {DATA} not found; set DATABEND_DATA_DIR. Nothing to do.")
        return 0
    e = env(a.env)
    url = a.url or os.getenv("DATABEND_GC_URL") or "http://localhost:8008"
    bend = Bend(url, e.get("DATABEND_USER", "root"), e.get("DATABEND_PASSWORD", ""))
    now = time.time()
    mode = "APPLY" if a.apply else "DRY RUN"
    print(f"== databend_gc {mode} {datetime.now(timezone.utc).isoformat(timespec='seconds')}")

    dbs = {str(r[1]): r[0] for r in bend.q("SELECT name, database_id FROM system.databases")}
    live = {str(r[0]) for r in bend.q("SELECT table_id FROM system.tables")}
    cutoff = datetime.now(timezone.utc) - timedelta(days=a.keep_dropped_days)
    undroppable = set()
    for tid, dropped_on in bend.q("SELECT table_id, dropped_on FROM system.tables_with_history WHERE dropped_on IS NOT NULL"):
        ts = datetime.fromisoformat(str(dropped_on)[:26]).replace(tzinfo=timezone.utc)
        if ts > cutoff:
            undroppable.add(str(tid))
    print(f"live databases={len(dbs)} live tables={len(live)} recently-dropped (kept)={len(undroppable)}")

    freed = 0
    # 1. orphaned table directories
    orphan_bytes, kept_young, kept_undrop, unknown_db = 0, 0, 0, []
    for db_dir in sorted(os.listdir(DATA)):
        p = os.path.join(DATA, db_dir)
        if db_dir in SYSTEM_DIRS or not os.path.isdir(p) or not db_dir.isdigit():
            continue
        if db_dir not in dbs:
            size, _ = du(p)
            unknown_db.append((db_dir, size))
            continue
        for t in os.listdir(p):
            tp = os.path.join(p, t)
            if not t.isdigit() or not os.path.isdir(tp) or t in live:
                continue
            if t in undroppable:
                kept_undrop += 1
                continue
            size, newest = du(tp)
            if now - newest < a.min_age_hours * 3600:
                kept_young += 1
                continue
            orphan_bytes += size
            if a.apply:
                shutil.rmtree(tp, ignore_errors=True)
    freed += orphan_bytes
    print(f"[orphans] {'deleted' if a.apply else 'would delete'} {gb(orphan_bytes)} "
          f"(kept: {kept_undrop} undroppable, {kept_young} modified < {a.min_age_hours}h)")
    for d, s in unknown_db:
        print(f"[orphans] report only: dir {d} has no live database ({gb(s)})")

    # 2. old snapshots of live tables (OSS: OPTIMIZE TABLE ... PURGE)
    if not a.no_purge:
        tables = bend.q("SELECT database, name FROM system.tables WHERE engine = 'FUSE' "
                        "AND database NOT IN ('system', 'information_schema')")
        before = sum(du(os.path.join(DATA, d))[0] for d in os.listdir(DATA) if d.isdigit() and d in dbs) if a.apply else 0
        failed = 0
        for db, name in tables:
            if not a.apply:
                continue
            try:
                bend.q(f'OPTIMIZE TABLE "{db}"."{name}" PURGE')
            except Exception as exc:  # one bad table must not stop the run
                failed += 1
                print(f"[purge] {db}.{name}: {str(exc)[:160]}")
        if a.apply:
            after = sum(du(os.path.join(DATA, d))[0] for d in os.listdir(DATA) if d.isdigit() and d in dbs)
            freed += max(before - after, 0)
            print(f"[purge] {len(tables)} tables purged ({failed} failed), freed {gb(max(before - after, 0))}")
        else:
            print(f"[purge] would run OPTIMIZE TABLE ... PURGE on {len(tables)} tables")

    # 3. stale query-spill files (from finished or interrupted queries)
    if not a.no_spill:
        sp, sb = os.path.join(DATA, "_query_spill"), 0
        running = {str(r[0]) for r in bend.q("SELECT id FROM system.processes")}
        for root, dirs, files in os.walk(sp, topdown=False):
            for f in files:
                fp = os.path.join(root, f)
                try:
                    st = os.lstat(fp)
                except FileNotFoundError:
                    continue
                if now - st.st_mtime < a.spill_age_hours * 3600 or any(q in fp for q in running):
                    continue
                sb += st.st_size
                if a.apply:
                    os.remove(fp)
            if a.apply and root != sp:
                try:
                    os.rmdir(root)  # only succeeds when empty
                except OSError:
                    pass
        freed += sb
        print(f"[spill] {'deleted' if a.apply else 'would delete'} {gb(sb)} older than {a.spill_age_hours}h")

    # 4. old Databend logs
    if not a.no_logs and os.path.isdir(LOGS):
        lb = 0
        for root, _d, files in os.walk(LOGS):
            for f in files:
                fp = os.path.join(root, f)
                st = os.lstat(fp)
                if now - st.st_mtime > a.log_days * 86400:
                    lb += st.st_size
                    if a.apply:
                        os.remove(fp)
        freed += lb
        print(f"[logs] {'deleted' if a.apply else 'would delete'} {gb(lb)} older than {a.log_days}d")

    total, used, free = shutil.disk_usage("/")
    print(f"== total {'freed' if a.apply else 'reclaimable'}: {gb(freed)} | disk now {gb(used)} used, {gb(free)} free")


if __name__ == "__main__":
    sys.exit(main())
