#!/usr/bin/env bash
# Install (or refresh) the nightly housekeeping job on this host. Idempotent.
#   sudo scripts/install_housekeeping.sh [/path/to/dashboard]
# Copies the scripts to /usr/local/lib/afya-housekeeping (outside the git
# checkout, so deploys never conflict) and writes /etc/cron.d/afya-housekeeping.
set -euo pipefail
SRC=$(cd "$(dirname "$0")" && pwd)
REPO=${1:-/home/ubuntu/dashboard}
DEST=/usr/local/lib/afya-housekeeping

install -d "$DEST"
install -m 755 "$SRC/server_housekeeping.sh" "$SRC/databend_gc.py" "$DEST/"

cat > /etc/cron.d/afya-housekeeping <<EOF
# Nightly disk housekeeping - source: dashboard repo scripts/server_housekeeping.sh
SHELL=/bin/bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
30 1 * * * root REPO=$REPO $DEST/server_housekeeping.sh >> /var/log/afya-housekeeping.log 2>&1
EOF
chmod 644 /etc/cron.d/afya-housekeeping

cat > /etc/logrotate.d/afya-housekeeping <<'EOF'
/var/log/afya-housekeeping.log {
    weekly
    rotate 8
    compress
    missingok
    notifempty
}
EOF
echo "installed $DEST + /etc/cron.d/afya-housekeeping (01:30 UTC daily) -> /var/log/afya-housekeeping.log"
