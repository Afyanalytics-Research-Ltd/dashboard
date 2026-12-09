"""OPD to IPD Conversion tab: KPI strip and Section A (conversion rate overview).

Called from views.render_tab_opd_ipd with the output of queries.load_opd_ipd_monthly_counts.
Kept out of views.py so it can be tested on its own with sample data.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ksh.clinical_module.conversion_stats import conversion_change, wilson_interval
from ksh.clinical_module.ui_template import (
    kpi_row, section_header, chart_card, chart_card_close, insight_bar,
    CHART_LAYOUT, _ax as _ax_t, AFYA_BLUE, ACCENT_INFO, ACCENT_MONITOR,
)

_AMBER = "#D97706"
_GREY = "#9CA3AF"


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.columns = [c.lower() for c in d.columns]
    d["visit_month"] = pd.to_datetime(d["visit_month"], errors="coerce")
    for c in ("visits", "admitted_visits"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    d["is_complete_month"] = d["is_complete_month"].map(
        lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
    d = d.dropna(subset=["visit_month"]).sort_values("visit_month").reset_index(drop=True)
    d["rate"] = d["admitted_visits"] / d["visits"].where(d["visits"] > 0)
    ci = [wilson_interval(a, n) for a, n in zip(d["admitted_visits"], d["visits"])]
    d["ci_lo"] = [c[0] for c in ci]
    d["ci_hi"] = [c[1] for c in ci]
    return d


def _fmt_p(p) -> str:
    if p is None:
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _action_line(chg) -> str:
    if chg is None:
        return "<strong>Action:</strong> not enough consecutive complete months yet to judge a change."
    if not chg["significant"]:
        return "<strong>Action:</strong> no change to chase. Keep monitoring monthly."
    return {
        "visits": "<strong>Action:</strong> check whether outpatient volume changed (campaigns, outreach, walk-ins) before reading this as a change in admission practice.",
        "admissions": "<strong>Action:</strong> see Section B for which diagnoses supplied the extra or missing admissions.",
        "both": "<strong>Action:</strong> see Section B for the diagnosis mix and Section E for clinician workload.",
    }.get(chg["driver"], "<strong>Action:</strong> see Section B for the diagnosis mix before drawing a conclusion.")


def render_conversion_overview(df_counts: pd.DataFrame, pc, gap):
    """Render the KPI strip and Section A. Returns the conversion_change dict, or None."""
    if df_counts is None or df_counts.empty:
        st.info("No visit data for the selected filters.")
        return None

    d = _prepare(df_counts)
    done = d[d["is_complete_month"]]
    open_ = d[~d["is_complete_month"]]
    if done.empty:
        st.info("No complete month in the selected range yet.")
        return None

    chg = conversion_change(d)
    vis_tot = int(done["visits"].sum())
    adm_tot = int(done["admitted_visits"].sum())
    in_pct = adm_tot / vis_tot * 100 if vis_tot else 0.0
    window = f"{done['visit_month'].iloc[0]:%b %Y} – {done['visit_month'].iloc[-1]:%b %Y}"

    # ── KPI strip (no insight bar here: each section carries its own) ─────
    last = done.iloc[-1]
    cur_label = f"{last['visit_month']:%b %Y}"
    t1 = {"label": f"Conversion · {cur_label}",
          "value": f"{last['rate'] * 100:.1f}%",
          "delta": f"Latest complete month · {int(last['admitted_visits']):,} of {int(last['visits']):,} visits",
          "accent_color": ACCENT_INFO}
    if chg:
        b0 = chg["month"] - pd.DateOffset(months=chg["baseline_months"])
        b1 = chg["month"] - pd.DateOffset(months=1)
        sig = chg["significant"]
        t2 = {"label": f"Change vs prior {chg['baseline_months']} months",
              "value": f"{chg['diff_pp']:+.1f} pp",
              "delta": (("Real change · " if sig else "Within noise · ") + _fmt_p(chg["p_value"])
                        + f"<br>vs {chg['rate_baseline'] * 100:.1f}% over {b0:%b}–{b1:%b %Y}"
                        + ("" if sig else f" · needs about {chg['min_detectable_pp']:.1f} pp")),
              "accent_color": ACCENT_MONITOR if sig else ACCENT_INFO}
    else:
        t2 = {"label": "Change vs prior 3 months", "value": "n/a",
              "delta": "Needs 4 consecutive complete months", "accent_color": ACCENT_INFO}
    t3 = {"label": "Mix gap · outpatient : inpatient",
          "value": f"{100 - in_pct:.1f}% : {in_pct:.1f}%",
          "delta": "Visits seen as outpatient only vs admitted",
          "accent_color": ACCENT_INFO}
    t4 = {"label": "Admitted / total visits",
          "value": f"{adm_tot:,} / {vis_tot:,}",
          "delta": window,
          "accent_color": ACCENT_INFO}
    kpi_row([t1, t2, t3, t4])
    gap(16)

    # ── Section A ─────────────────────────────────────────────────────────
    section_header("A — Conversion rate overview")
    col_l, col_r = st.columns(2)

    with col_l:
        chart_card("Monthly conversion rate",
                   "Share of visits admitted, with a 95% range. The shaded band is the prior 3 months the latest month is compared against.")
        fig = go.Figure()
        overall = adm_tot / vis_tot * 100 if vis_tot else 0
        fig.add_hline(y=overall, line_dash="dot", line_color="rgba(128,128,128,0.35)", line_width=1)
        if chg:
            b0 = chg["month"] - pd.DateOffset(months=chg["baseline_months"])
            fig.add_vrect(x0=b0, x1=chg["month"], fillcolor="rgba(217,119,6,0.08)", line_width=0)
        fig.add_trace(go.Scatter(x=done["visit_month"], y=done["ci_hi"] * 100, mode="lines",
                                 line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=done["visit_month"], y=done["ci_lo"] * 100, mode="lines",
                                 line=dict(width=0), fill="tonexty", fillcolor="rgba(0,114,206,0.10)",
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=done["visit_month"], y=done["rate"] * 100, mode="lines+markers",
            line=dict(color=AFYA_BLUE, width=2), marker=dict(size=5),
            customdata=done[["admitted_visits", "visits"]].values,
            hovertemplate="%{x|%b %Y}<br>%{y:.1f}% · %{customdata[0]:,.0f} of %{customdata[1]:,.0f} visits<extra></extra>",
            showlegend=False))
        fig.add_trace(go.Scatter(x=[last["visit_month"]], y=[last["rate"] * 100], mode="markers",
                                 marker=dict(size=11, color=_AMBER, line=dict(color="white", width=1.5)),
                                 hoverinfo="skip", showlegend=False))
        if not open_.empty:
            o = open_.iloc[-1]
            fig.add_trace(go.Scatter(
                x=[last["visit_month"], o["visit_month"]], y=[last["rate"] * 100, o["rate"] * 100],
                mode="lines+markers", line=dict(color=_GREY, width=1.5, dash="dot"),
                marker=dict(size=[0, 8], color="white", line=dict(color=_GREY, width=1.5)),
                customdata=[[0, 0], [o["admitted_visits"], o["visits"]]],
                hovertemplate="%{x|%b %Y} (in progress, not compared)<br>%{y:.1f}% · %{customdata[0]:,.0f} of %{customdata[1]:,.0f} visits<extra></extra>",
                showlegend=False))
        ymax = max(float(done["ci_hi"].max()) * 100, overall) * 1.15
        fig.update_layout(**{**CHART_LAYOUT, "height": 260,
                             "xaxis": _ax_t(), "yaxis": {**_ax_t(), "ticksuffix": "%", "range": [0, ymax]},
                             "showlegend": False})
        pc(fig)
        chart_card_close()

    with col_r:
        chart_card("Visits vs admitted visits",
                   "Each line is indexed to its own monthly average (100) so they share one axis. If the lines move apart, conversion changed; hover for the real counts.")
        fig2 = go.Figure()
        fig2.add_hline(y=100, line_dash="dot", line_color="rgba(128,128,128,0.35)", line_width=1)
        for col, name, colour in (("visits", "Visits", AFYA_BLUE), ("admitted_visits", "Admitted visits", _AMBER)):
            base = float(done[col].mean())
            fig2.add_trace(go.Scatter(
                x=done["visit_month"], y=done[col] / base * 100 if base else done[col],
                name=name, mode="lines+markers", line=dict(color=colour, width=2), marker=dict(size=4),
                customdata=done[col].values,
                hovertemplate=name + ": %{customdata:,.0f}<br>index %{y:.0f}<extra></extra>"))
        fig2.update_layout(**{**CHART_LAYOUT, "height": 260,
                              "xaxis": _ax_t(), "yaxis": {**_ax_t(), "title": "Index (100 = average)"},
                              "legend": dict(orientation="h", y=1.14, x=0)})
        pc(fig2)
        chart_card_close()

    bullets = [chg["insight"] if chg else "Not enough consecutive complete months to compare the latest month with its baseline."]
    if not open_.empty:
        bullets.append(f"{open_.iloc[-1]['visit_month']:%b %Y} is still in progress and is left out of every comparison on this tab.")
    bullets.append(_action_line(chg))
    insight_bar(bullets, variant="amber" if (chg and chg["significant"]) else "blue")
    gap(16)
    return chg
