"""Conversion-rate change statistics for the OPD to IPD tab.

Pure functions: no Streamlit, no Snowflake. Input is the output of
queries.load_opd_ipd_monthly_counts (one row per visit month).
"""
from __future__ import annotations

import math

import pandas as pd

# Analyst choices, not derived values. Change here and nowhere else.
BASELINE_MONTHS = 3      # compare the latest complete month with this many months before it
ALPHA = 0.05             # significance level for the rate change
VISITS_MIN_CHANGE = 0.05 # visits per day must move by at least 5% (beyond count noise) to count as a real change


def _two_prop_p(x1: float, n1: float, x0: float, n0: float):
    """Two-sided p-value for H0: same admission rate in both periods (pooled two-proportion z-test)."""
    if min(n1, n0) <= 0:
        return None
    p = (x1 + x0) / (n1 + n0)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n0))
    if se == 0:
        return None
    z = (x1 / n1 - x0 / n0) / se
    return math.erfc(abs(z) / math.sqrt(2))


def wilson_interval(x: float, n: float, z: float = 1.96):
    """Wilson score interval for a proportion, as fractions (lo, hi). (0, 0) when n is 0."""
    if n <= 0:
        return 0.0, 0.0
    p = x / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denom = 1 + z * z / n
    return (centre - spread) / denom, (centre + spread) / denom


def _per_day_change(cur: float, cur_days: int, base: float, base_days: int) -> float:
    """Relative change in a per-day count, so 28-day and 31-day months are comparable."""
    return (cur / cur_days) / (base / base_days) - 1


def conversion_change(monthly: pd.DataFrame, baseline_months: int = BASELINE_MONTHS,
                      alpha: float = ALPHA):
    """Latest complete month vs the baseline_months complete months before it.

    monthly needs: visit_month, visits, admitted_visits, is_complete_month.
    Returns a dict, or None when there are not enough consecutive complete months.
    """
    df = monthly.copy()
    df.columns = [c.lower() for c in df.columns]
    df["visit_month"] = pd.to_datetime(df["visit_month"])
    df["is_complete_month"] = df["is_complete_month"].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
    df = df[df["is_complete_month"]].sort_values("visit_month")
    if len(df) < baseline_months + 1:
        return None

    cur = df.iloc[-1]
    base = df.iloc[-(baseline_months + 1):-1]

    # the baseline must be the calendar months immediately before the current one
    expected = [cur["visit_month"] - pd.DateOffset(months=i) for i in range(baseline_months, 0, -1)]
    if list(base["visit_month"]) != expected:
        return None

    v1, a1 = float(cur["visits"]), float(cur["admitted_visits"])
    v0, a0 = float(base["visits"].sum()), float(base["admitted_visits"].sum())
    d1 = cur["visit_month"].days_in_month
    d0 = int(sum(m.days_in_month for m in base["visit_month"]))

    r1, r0 = a1 / v1, a0 / v0
    p_value = _two_prop_p(a1, v1, a0, v0)
    significant = p_value is not None and p_value < alpha
    min_detectable_pp = 1.96 * math.sqrt(r0 * (1 - r0) * (1 / v1 + 1 / v0)) * 100

    visits_chg = _per_day_change(v1, d1, v0, d0)
    adm_chg = _per_day_change(a1, d1, a0, d0)
    # count noise on a ratio of two Poisson counts: sqrt(1/a_now + 1/a_baseline_total)
    adm_noise = math.sqrt(1 / a1 + 1 / a0) if a1 > 0 and a0 > 0 else float("inf")
    visits_noise = math.sqrt(1 / v1 + 1 / v0)
    adm_flat = abs(adm_chg) < adm_noise
    visits_flat = abs(visits_chg) < max(visits_noise, VISITS_MIN_CHANGE)

    month_label = cur["visit_month"].strftime("%b %Y")
    diff_pp = (r1 - r0) * 100
    head = (f"{month_label}: {r1 * 100:.1f}% of visits were admitted, against {r0 * 100:.1f}% "
            f"over the previous {baseline_months} months")

    if not significant:
        text = (f"{head}. A difference of {abs(diff_pp):.1f} points is within normal month-to-month "
                f"noise; it would take about {min_detectable_pp:.1f} points to be sure it is real.")
        driver = "none"
    else:
        direction = "rose" if diff_pp > 0 else "fell"
        text = f"{head}. The rate {direction} by {abs(diff_pp):.1f} points, which is larger than chance."
        v_txt = f"visits {'up' if visits_chg > 0 else 'down'} {abs(visits_chg) * 100:.0f}%"
        a_txt = f"admissions {'up' if adm_chg > 0 else 'down'} {abs(adm_chg) * 100:.0f}%"
        if diff_pp > 0 and visits_chg < 0 and adm_flat:
            driver = "visits"
            text += f" Admissions held steady ({a_txt}, within noise) while {v_txt}: the rate rose because there were fewer visits."
        elif diff_pp < 0 and visits_chg > 0 and adm_flat:
            driver = "visits"
            text += f" Admissions held steady ({a_txt}, within noise) while {v_txt}: the rate fell because there were more visits."
        elif visits_flat and not adm_flat:
            driver = "admissions"
            text += f" Visits were flat ({v_txt}, within noise) but {a_txt}: a different share of the same traffic was admitted."
        elif not visits_flat and not adm_flat:
            driver = "both"
            text += f" Both moved: {v_txt} and {a_txt}."
        else:
            driver = "unclear"
            text += f" Neither visits ({v_txt}) nor admissions ({a_txt}) moved by more than noise, so the cause cannot be pinned on one."

    return {
        "month": cur["visit_month"], "baseline_months": baseline_months,
        "rate_current": r1, "rate_baseline": r0, "diff_pp": diff_pp,
        "p_value": p_value, "significant": significant, "min_detectable_pp": min_detectable_pp,
        "visits_current": v1, "visits_baseline_total": v0, "admitted_current": a1, "admitted_baseline_total": a0,
        "visits_change_per_day": visits_chg, "admissions_change_per_day": adm_chg,
        "admissions_noise": adm_noise, "driver": driver, "insight": text,
    }
