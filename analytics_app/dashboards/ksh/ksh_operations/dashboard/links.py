"""
Page links for the KSH V3 Operations Dashboard.

On the server every dashboard runs inside analytics_app/dashboards/dynamic_file_loader.py, which picks the
dashboard and sub-page from the query string (?dashboard=...&page=...) - Streamlit's own page paths such as
"/1_OPD_Flow" are never routed there and answer 404. Every link goes through nav_url(), which turns the
"/N_Name" form used in the page code into the loader's form (same approach as SPH facility_operations).
"""
from __future__ import annotations

import re

DASHBOARD_ID = "Capacity_and_Operations_Dashboard"


def nav_url(target: str | None) -> str:
    """"/" or "overview" -> the dashboard home; "/1_OPD_Flow" or "OPD_Flow" -> that page (loader matches
    pages/*_OPD_Flow.py). A link already in loader form (starting with "?") or an external URL is kept."""
    if target and (target.startswith("?") or "://" in target):
        return target
    name = (target or "").strip().strip("/")
    if not name or name == "overview":
        return f"?dashboard={DASHBOARD_ID}"
    return f"?dashboard={DASHBOARD_ID}&page={re.sub(r'^[0-9]+_', '', name)}"
