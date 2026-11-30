#!/usr/bin/env bash
# Nightly disk housekeeping for the dashboard Docker host (prod and staging).
#
# Installed by scripts/install_housekeeping.sh as /etc/cron.d/afya-housekeeping:
#   30 1 * * *  root  /home/ubuntu/dashboard/scripts/server_housekeeping.sh
# (01:30 UTC = 04:30 EAT, after the 22:00 UTC platform backup.)
#
# Run by hand at any time:
#   sudo scripts/server_housekeeping.sh            # do it
#   sudo DRY_RUN=1 scripts/server_housekeeping.sh  # report only
#
# What it does
#   1. Databend: delete files of dropped/replaced tables, stale query spill and
#      old logs (scripts/databend_gc.py). Weekly (Sunday) it also purges old
#      snapshots of live tables (OPTIMIZE TABLE ... PURGE), which is CPU-heavy.
#   2. Airflow: delete task logs older than AIRFLOW_LOG_DAYS and dag-processor
#      logs older than DAG_PROCESSOR_LOG_DAYS, then empty directories.
#   3. Docker: prune build cache and dangling images older than a week.
#      Images used by any container (running or stopped) are never removed.
#   4. Report disk usage; warn loudly above DISK_WARN_PCT.
set -uo pipefail

REPO=${REPO:-/home/ubuntu/dashboard}
AIRFLOW_LOGS=${AIRFLOW_LOGS:-$REPO/logs}
AIRFLOW_LOG_DAYS=${AIRFLOW_LOG_DAYS:-7}
DAG_PROCESSOR_LOG_DAYS=${DAG_PROCESSOR_LOG_DAYS:-3}
DISK_WARN_PCT=${DISK_WARN_PCT:-80}
DRY_RUN=${DRY_RUN:-}
LOCK=/var/lock/afya-housekeeping.lock

exec 9>"$LOCK"
flock -n 9 || { echo "another housekeeping run is active; exiting"; exit 0; }

log() { echo "[$(date -u +%FT%TZ)] $*"; }
used() { df --output=used -B1 / | tail -1; }
start_used=$(used)
log "housekeeping start ${DRY_RUN:+(DRY RUN)} - $(df -h / | tail -1)"

# 1. Databend ---------------------------------------------------------------
if docker ps --format '{{.Names}}' | grep -qx databend; then
  gc_args=()
  [ -z "$DRY_RUN" ] && gc_args+=(--apply)
  [ "$(date -u +%u)" != 7 ] && gc_args+=(--no-purge)
  python3 "$(dirname "$(readlink -f "$0")")/databend_gc.py" --env "$REPO/.env" "${gc_args[@]}" || log "WARN databend_gc failed (exit $?)"
else
  log "databend container not running; skipping Databend GC"
fi

# 2. Airflow logs -------------------------------------------------------------
if [ -d "$AIRFLOW_LOGS" ]; then
  act=(-delete); [ -n "$DRY_RUN" ] && act=(-print)
  task_bytes=$(find "$AIRFLOW_LOGS" -path "$AIRFLOW_LOGS/dag_processor" -prune -o -type f -name '*.log*' -mtime +"$AIRFLOW_LOG_DAYS" -printf '%s\n' | awk '{s+=$1} END {print s+0}')
  dp_bytes=$(find "$AIRFLOW_LOGS/dag_processor" -type f -mtime +"$DAG_PROCESSOR_LOG_DAYS" -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
  find "$AIRFLOW_LOGS" -path "$AIRFLOW_LOGS/dag_processor" -prune -o -type f -name '*.log*' -mtime +"$AIRFLOW_LOG_DAYS" "${act[@]}" >/dev/null
  find "$AIRFLOW_LOGS/dag_processor" -type f -mtime +"$DAG_PROCESSOR_LOG_DAYS" "${act[@]}" >/dev/null 2>&1
  [ -z "$DRY_RUN" ] && find "$AIRFLOW_LOGS" -mindepth 1 -type d -empty -delete
  verb=freed; [ -n "$DRY_RUN" ] && verb="would free"
  log "airflow logs: $verb $(( (task_bytes + dp_bytes) / 1000000 )) MB (task >${AIRFLOW_LOG_DAYS}d, dag_processor >${DAG_PROCESSOR_LOG_DAYS}d)"
fi

# 3. Docker build cache and dangling images ------------------------------------
if [ -z "$DRY_RUN" ]; then
  docker builder prune -f --filter until=168h 2>&1 | tail -1 | sed 's/^/docker builder: /'
  docker image prune -f --filter until=168h 2>&1 | tail -1 | sed 's/^/docker images: /'
else
  docker system df 2>&1 | sed 's/^/docker: /'
fi

# 4. Report ---------------------------------------------------------------------
pct=$(df --output=pcent / | tail -1 | tr -dc 0-9)
log "housekeeping done - freed $(( (start_used - $(used)) / 1000000000 )) GB - $(df -h / | tail -1)"
if [ "$pct" -ge "$DISK_WARN_PCT" ]; then
  log "WARNING: root disk at ${pct}% (threshold ${DISK_WARN_PCT}%). Biggest Docker volumes:"
  du -sh /var/lib/docker/volumes/*/_data 2>/dev/null | sort -h | tail -5
fi
