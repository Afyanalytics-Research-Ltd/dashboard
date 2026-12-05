"""
queries.py — Afya Clinical Analytics
======================================
All SQL query functions. One function per query.
Each function accepts filters: dict and run_query callable,
returns pd.DataFrame.

Naming convention: load_<query_name>

Tab 1 — Operations:
  load_tab1_kpis               KPI row (visits, discharges, active admissions, costs)
  load_service_growth          Q1A: monthly inpatient/outpatient line chart
  load_ward_breakdown          Q1B: ward summary table
  load_ward_admission_trend    Q1B2: ward admission growth over time
  load_ward_discharge_latency  Q1B3: discharge latency vs patient count per ward
  load_ward_active_vs_hours    Q1B4: active admissions vs avg hours monthly
  load_ward_cost_volume        Q1B5: cost per ward vs patient volumes
  load_ward_segment_why        Q1B6: top diagnoses + new/returning per ward category
  load_avg_admission_cost_full Q1B7: avg admission cost from invoice line items
  load_volume_spike_context    Q1B8: diagnosis breakdown for anomalous spike/dip months
  load_peak_demand_monthly     Q1B9: monthly volume by type with z-score peak flags
  load_volume_new_vs_returning B1:  new vs returning patients monthly
  load_volume_top_diagnoses    B2:  top diagnoses by month
  load_journey_times           Q3:  patient journey times (in hours)
  load_investigation_columns   discover available columns in STG_EVALUATION_INVESTIGATIONS
  load_lab_turnaround_by_discipline Q3B: lab turnaround by clinical discipline (Haematology, Chemistry…)
  load_lab_turnaround_by_test  Q3B-fallback: lab turnaround by investigation_type only
  load_inpatient_funnel        Q3C: inpatient conversion funnel
  load_lab_bottleneck_kpis     C2a: active admissions + avg LOS with vs without lab
  load_lab_bottleneck_by_discipline C2b: per-discipline turnaround + LOS on IP visits
  load_same_day_escalation_kpis    C3a: total same-day OP→IP escalations + rate + top condition
  load_same_day_escalation_by_condition C3b: per-condition escalation count + rate
  load_encounter_forecast      Q4:  forecast with confidence intervals, split by type
  load_peak_demand_heatmap     Q6A: hour × day heatmap with visit type split

Tab 3 — Retention:
  load_retention_kpis          KPI row
  load_lifecycle               Q1:  lifecycle active/lapsing/LTFU
  load_retention_by_payer      Q3:  90-day retention by payer
  load_dropout_causes          Q6:  dropout cause attribution
  load_revenue_at_risk         Q7:  revenue at risk from LTFU
  load_lapsing_by_payer             lapsing chronic patients by payer (same population as load_lifecycle)
  load_outreach_list           Q11: re-engagement outreach list
  load_ltfu_priority2_patients R10: one row per chronic LTFU patient — profile dimensions for P2 section

Tab 4 — Disease Burden:
  load_burden_kpis             A1:  burden KPI snapshot
  load_burden_trend            A2:  burden group monthly trend
  load_top_diagnoses           A3:  top 10 diagnoses
  load_undetected_ncd          A6:  elevated vitals without NCD code
  load_ncd_kpis                B1:  NCD KPI snapshot
  load_ncd_by_age              B2:  NCD by age group
  load_htn_controlled          B5:  HTN controlled vs uncontrolled
  load_anc_funnel              C2:  ANC funnel
  load_deliveries_by_age       C3:  deliveries by maternal age
  load_communicable_trend      D2:  communicable disease trend
  load_hiv_profile             D4:  HIV patient profile
  load_mh_kpis                 E1:  mental health KPI snapshot
  load_mh_by_age_sex           E2:  MH by age and sex
  load_revenue_by_burden_group F1:  revenue by burden group

OPD to IPD Conversion Tab:
  load_opd_ipd_segments        header KPIs + 4 segment rows (Chronic/Maternal/Oncology/MH)
  load_opd_ipd_monthly         monthly overall + retention-universe dual trend
  load_opd_ipd_by_diagnosis    Section B: diagnosis-level benchmark
  load_comorbidity_conversion  Section C: single / comorbid / chronic-comorbid monthly
  load_opd_ipd_chronic_by_age  Section C right: chronic conversion by age group
  load_escalation_by_age       Section D: 72h OP→IP escalations by age group
  load_operational_triangle    Section E: monthly clinician strain + wait gap + signal

Clinician View:
  load_todays_patients         CL1: today's patient list + priority score
  load_patient_vitals_trend    CL2: last 6 vitals + trend direction
  load_medication_continuity   CL3: expected drugs vs active prescriptions
"""


import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))  # → dashboards/

import os
from contextlib import nullcontext

# Which warehouse this dashboard reads from. Default Databend; set
# KSH_CLINICALS_WAREHOUSE=snowflake to roll back without a code change.
WAREHOUSE = os.environ.get("KSH_CLINICALS_WAREHOUSE", "databend").strip().lower()


def _warehouse():
    """Pin the connector to this dashboard's warehouse (not the platform-wide toggle)."""
    from afya_backends import toggles
    choice = toggles.normalize(toggles.WAREHOUSE, WAREHOUSE)
    return toggles.override(toggles.WAREHOUSE, choice) if choice else nullcontext()


try:
    from snowflake_service.snowflake_client import SnowflakeClient as _SnowflakeClient

    # warehouse is an argument so the cache key changes with the setting;
    # deploys do not restart the Streamlit container.
    @st.cache_resource(show_spinner=False)
    def _get_client(warehouse: str):
        with _warehouse():
            return _SnowflakeClient()

    def _normalise(df: pd.DataFrame) -> pd.DataFrame:
        df.columns = [c.lower() for c in df.columns]
        return df

    @st.cache_data(ttl=3600, show_spinner=False)
    def run_query(sql: str, warehouse: str = WAREHOUSE) -> pd.DataFrame:
        # warehouse is part of the cache key so Snowflake and Databend results never mix
        try:
            return _normalise(_get_client(warehouse).query(sql))
        except Exception as e:
            if any(k in str(e).lower() for k in ("expired", "authentication", "390114")):
                _get_client.clear()
                run_query.clear()
                return _normalise(_get_client(warehouse).query(sql))
            raise

except ImportError:
    def run_query(sql: str) -> pd.DataFrame:
        raise RuntimeError("SnowflakeClient not available — check snowflake_service path")


# ─── FILTER HELPERS ───────────────────────────────────────────────────────────

def _fmt_date(val) -> str:
    """Normalise any date value to YYYY-MM-DD so Snowflake can parse it reliably."""
    return str(val).replace("/", "-")


def _w(filters: dict, alias: str = "v") -> str:
    """Build optional WHERE additions for visit-based tables (have source_schema + clinic)."""
    parts = []
    schemas = filters.get("source_schemas") or (
        [filters["schema"]] if filters.get("schema") else []
    )
    if schemas:
        quoted = ", ".join(f"'{s}'" for s in schemas)
        parts.append(f"AND {alias}.source_schema IN ({quoted})")
    facilities = filters.get("facilities") or (
        [filters["facility"]] if filters.get("facility") else []
    )
    if facilities:
        quoted = ", ".join(f"'{f}'" for f in facilities)
        parts.append(f"AND {alias}.clinic IN ({quoted})")
    if filters.get("date_from"):
        parts.append(f"AND {alias}.created_at >= '{_fmt_date(filters['date_from'])}'")
    if filters.get("date_to"):
        parts.append(f"AND {alias}.created_at <= '{_fmt_date(filters['date_to'])}'")
    return "\n    ".join(parts)


def _w_adm(filters: dict, alias: str = "a") -> str:
    """Build optional WHERE additions for STG_INPATIENT_ADMISSIONS.
    Admissions source_schema is stored with '_clean' suffix; no clinic column."""
    parts = []
    schemas = filters.get("source_schemas") or (
        [filters["schema"]] if filters.get("schema") else []
    )
    if schemas:
        quoted = ", ".join(f"'{s}'" for s in schemas)
        parts.append(
            f"AND REPLACE(LOWER({alias}.source_schema), '_clean', '') IN ({quoted})"
        )
    if filters.get("date_from"):
        parts.append(f"AND {alias}.admitted_at >= '{_fmt_date(filters['date_from'])}'")
    if filters.get("date_to"):
        parts.append(f"AND {alias}.admitted_at <= '{_fmt_date(filters['date_to'])}'")
    return "\n    ".join(parts)


def _wsa(filters: dict) -> str:
    """Schema-only filter for schema_anchor CTEs.
    Restricts MAX(created_at) to selected schemas so the date anchor is correct
    and the INNER JOIN naturally excludes every other schema from all downstream CTEs."""
    parts = []
    schemas = filters.get("source_schemas") or (
        [filters["schema"]] if filters.get("schema") else []
    )
    if schemas:
        quoted = ", ".join(f"'{s}'" for s in schemas)
        parts.append(f"source_schema IN ({quoted})")
    if parts:
        return "WHERE " + "\n    AND ".join(parts)
    return ""


def _mo(filters: dict) -> int:
    if filters.get("months_back"):
        return int(filters["months_back"])
    # Custom date range: use a large window — _w() applies the exact date_from/date_to
    if filters.get("date_range") == "Custom" or filters.get("date_from"):
        return 999
    mapping = {
        "Last 24 months": 24,
        "Last 12 months": 12,
        "Last 6 months":  6,
        "Last 90 days":   3,
    }
    return mapping.get(filters.get("date_range", "Last 24 months"), 24)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OPERATIONS
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — PATIENT FLOW & RETENTION
# ══════════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 EXTENDED — RETENTION DEEP DIVES
# ─────────────────────────────────────────────────────────────────────────────


import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — DISEASE BURDEN
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# PATIENT CONVERSION & VALUE TAB
# ══════════════════════════════════════════════════════════════════════════════

def _visit_base_cte(filters: dict, start_date: str = None) -> str:
    """
    Returns the visit_base CTE block (no leading WITH) for composing queries.

    Includes doctor_note_groups CTE that parses the diagnosis JSON array and
    calls MAP_DIAGNOSIS_TO_BURDEN_GROUP() UDF for fallback mapping when ICD-10
    structured labels are absent or generic ('Other%').

    start_date: optional ISO date string (e.g. '2024-09-01') used as a hard
    floor on v.created_at, overriding the rolling mo window.
    """
    wh  = _w(filters)
    wsa = _wsa(filters)
    mo  = _mo(filters)
    date_floor = ("'" + start_date + "'") if start_date else ("DATEADD('month', -" + str(mo) + ", sa.max_date)")
    return f"""schema_anchor AS (
    SELECT source_schema, MAX(created_at) AS max_date
    FROM HOSPITALS.STAGING.STG_EVALUATION_VISITS {wsa}
    GROUP BY source_schema
),
doctor_note_groups AS (
    SELECT
        visit_id,
        source_schema,
        TRIM(REPLACE(
            SPLIT_PART(REGEXP_REPLACE(diagnosis, '^\\\\["?|"?\\\\]$', ''), '", "', 1),
        '"', ''))                                               AS note_condition_1,
        NULLIF(TRIM(REPLACE(
            SPLIT_PART(REGEXP_REPLACE(diagnosis, '^\\\\["?|"?\\\\]$', ''), '", "', 2),
        '"', '')), '')                                          AS note_condition_2,
        NULLIF(TRIM(REPLACE(
            SPLIT_PART(REGEXP_REPLACE(diagnosis, '^\\\\["?|"?\\\\]$', ''), '", "', 3),
        '"', '')), '')                                          AS note_condition_3
    FROM (
        SELECT visit_id, source_schema, diagnosis,
               ROW_NUMBER() OVER (
                   PARTITION BY visit_id, source_schema
                   ORDER BY created_at ASC NULLS LAST)          AS rn
        FROM HOSPITALS.STAGING.STG_EVALUATION_DOCTOR_NOTES
    ) dn
    WHERE rn = 1
),
chronic_note_visits AS (
    SELECT DISTINCT visit_id, source_schema
    FROM HOSPITALS.STAGING.STG_EVALUATION_DOCTOR_NOTES
    WHERE diagnosis ILIKE '%hypertension%'
       OR diagnosis ILIKE '%diabetes%'
       OR diagnosis ILIKE '%hiv%'
),
visit_base AS (
    SELECT
        v.source_schema,
        v.id                                                    AS visit_id,
        v.patient                                               AS patient_id,
        DATE(v.created_at)                                      AS visit_date,
        DATE_TRUNC('month', v.created_at)                       AS visit_month,
        CASE WHEN a.visit_id IS NOT NULL THEN 'Inpatient'
             ELSE 'Outpatient' END                              AS visit_type,
        CASE
            WHEN LOWER(v.payment_mode) IN ('nhif','shif','sha','national scheme')
                THEN 'NHIF / SHA'
            WHEN LOWER(v.payment_mode) IN ('cash','self-pay','out-of-pocket','copay')
                THEN 'Cash'
            WHEN v.payment_mode IS NULL OR TRIM(v.payment_mode) = ''
                THEN 'Unknown'
            ELSE 'Insurance'
        END                                                     AS payer_type,
        CASE
            WHEN DATEDIFF('year', rp.dob, CURRENT_DATE) < 5  THEN 'Toddler (0-4)'
            WHEN DATEDIFF('year', rp.dob, CURRENT_DATE) < 13 THEN 'Child (5-12)'
            WHEN DATEDIFF('year', rp.dob, CURRENT_DATE) < 18 THEN 'Adolescent (13-17)'
            WHEN DATEDIFF('year', rp.dob, CURRENT_DATE) < 25 THEN 'Youth (18-24)'
            WHEN DATEDIFF('year', rp.dob, CURRENT_DATE) < 35 THEN 'Young Adult (25-34)'
            WHEN DATEDIFF('year', rp.dob, CURRENT_DATE) < 45 THEN 'Adult (35-44)'
            WHEN DATEDIFF('year', rp.dob, CURRENT_DATE) < 55 THEN 'Middle Age (45-54)'
            WHEN DATEDIFF('year', rp.dob, CURRENT_DATE) < 65 THEN 'Older Adult (55-64)'
            ELSE 'Senior (65+)'
        END                                                     AS age_group,
        COALESCE(rp.sex, 'Unknown')                             AS gender,
        CASE
            WHEN d.disease_burden_group_1 IS NOT NULL
             AND d.disease_burden_group_1 NOT ILIKE 'Other%'
             AND d.disease_burden_group_1 NOT ILIKE 'Communicable - Other%'
            THEN d.disease_burden_group_1
            WHEN d.disease_burden_group_2 IS NOT NULL
             AND d.disease_burden_group_2 NOT ILIKE 'Other%'
             AND d.disease_burden_group_2 NOT ILIKE 'Communicable - Other%'
            THEN d.disease_burden_group_2
            WHEN d.disease_burden_group_3 IS NOT NULL
             AND d.disease_burden_group_3 NOT ILIKE 'Other%'
             AND d.disease_burden_group_3 NOT ILIKE 'Communicable - Other%'
            THEN d.disease_burden_group_3
            WHEN HOSPITALS.STAGING.MAP_DIAGNOSIS_TO_BURDEN_GROUP(dn.note_condition_1) IS NOT NULL
            THEN HOSPITALS.STAGING.MAP_DIAGNOSIS_TO_BURDEN_GROUP(dn.note_condition_1)
            WHEN HOSPITALS.STAGING.MAP_DIAGNOSIS_TO_BURDEN_GROUP(dn.note_condition_2) IS NOT NULL
            THEN HOSPITALS.STAGING.MAP_DIAGNOSIS_TO_BURDEN_GROUP(dn.note_condition_2)
            WHEN HOSPITALS.STAGING.MAP_DIAGNOSIS_TO_BURDEN_GROUP(dn.note_condition_3) IS NOT NULL
            THEN HOSPITALS.STAGING.MAP_DIAGNOSIS_TO_BURDEN_GROUP(dn.note_condition_3)
            ELSE 'Unclassified'
        END                                                     AS disease_burden_group,
        dn.note_condition_1                                     AS raw_note_condition_1,
        dn.note_condition_2                                     AS raw_note_condition_2,
        dn.note_condition_3                                     AS raw_note_condition_3,
        CASE
            WHEN d.disease_burden_group_1 IS NOT NULL
             AND d.disease_burden_group_1 NOT ILIKE 'Other%'
             AND d.disease_burden_group_1 NOT ILIKE 'Communicable - Other%'
            THEN 'ICD-10'
            WHEN d.disease_burden_group_2 IS NOT NULL
             AND d.disease_burden_group_2 NOT ILIKE 'Other%'
             AND d.disease_burden_group_2 NOT ILIKE 'Communicable - Other%'
            THEN 'ICD-10'
            WHEN d.disease_burden_group_3 IS NOT NULL
             AND d.disease_burden_group_3 NOT ILIKE 'Other%'
             AND d.disease_burden_group_3 NOT ILIKE 'Communicable - Other%'
            THEN 'ICD-10'
            WHEN HOSPITALS.STAGING.MAP_DIAGNOSIS_TO_BURDEN_GROUP(dn.note_condition_1) IS NOT NULL
            THEN 'Doctor Note - Mapped'
            WHEN HOSPITALS.STAGING.MAP_DIAGNOSIS_TO_BURDEN_GROUP(dn.note_condition_2) IS NOT NULL
            THEN 'Doctor Note - Mapped'
            WHEN HOSPITALS.STAGING.MAP_DIAGNOSIS_TO_BURDEN_GROUP(dn.note_condition_3) IS NOT NULL
            THEN 'Doctor Note - Mapped'
            WHEN dn.note_condition_1 IS NOT NULL
            THEN 'Unclassified - Note Exists, No ICD-10'
            WHEN d.visit_id IS NOT NULL
             AND COALESCE(d.disease_burden_group_1,
                          d.disease_burden_group_2,
                          d.disease_burden_group_3) IS NULL
            THEN 'Unclassified - ICD-10 Record Exists But No Group'
            WHEN d.visit_id IS NULL AND dn.visit_id IS NULL
            THEN 'Unclassified - No ICD-10 And No Doctor Note'
            WHEN d.visit_id IS NULL AND dn.note_condition_1 IS NULL
            THEN 'Unclassified - No ICD-10, Empty Doctor Note'
            ELSE 'Unclassified - Other'
        END                                                     AS classification_source,
        CASE
            WHEN COALESCE(d.is_chronic_1, 0) = 1
              OR COALESCE(d.is_chronic_2, 0) = 1
              OR cnv.visit_id IS NOT NULL
            THEN 1 ELSE 0
        END                                                     AS is_chronic,
        COALESCE(inv.total_revenue, 0)                          AS visit_revenue,
        CASE
            WHEN v.created_at = MIN(v.created_at) OVER (
                PARTITION BY v.patient, v.source_schema)
            THEN 'New' ELSE 'Returning'
        END                                                     AS patient_type,
        COUNT(v.id) OVER (
            PARTITION BY v.patient, v.source_schema)            AS total_visit_count
    FROM HOSPITALS.STAGING.STG_EVALUATION_VISITS v
    INNER JOIN schema_anchor sa
        ON v.source_schema = sa.source_schema
    LEFT JOIN HOSPITALS.STAGING.STG_INPATIENT_ADMISSIONS a
        ON v.id = a.visit_id
       AND v.source_schema = REPLACE(LOWER(a.source_schema), '_clean', '')
    LEFT JOIN HOSPITALS.STAGING.STG_RECEPTION_PATIENTS rp
        ON v.patient = rp.patient_id AND v.source_schema = rp.source_schema
    LEFT JOIN HOSPITALS.STAGING.STG_EVALUATION_ICD10_DIAGNOSIS_PIVOTED d
        ON v.id = d.visit_id AND v.source_schema = d.source_schema
    LEFT JOIN doctor_note_groups dn
        ON v.id = dn.visit_id AND v.source_schema = dn.source_schema
    LEFT JOIN chronic_note_visits cnv
        ON v.id = cnv.visit_id AND v.source_schema = cnv.source_schema
    LEFT JOIN (
        SELECT visit_id, source_schema, SUM(item_amount) AS total_revenue
        FROM HOSPITALS.STAGING.STG_INVOICE_LINE_ITEMS
        WHERE invoice_deleted_at IS NULL
          AND (auto_cancelled IS NULL OR auto_cancelled = 0)
        GROUP BY visit_id, source_schema
    ) inv ON v.id = inv.visit_id AND v.source_schema = inv.source_schema
    WHERE v.created_at >= {date_floor}
    {wh}
)"""


# ── Patient Card + Patient Profile + Priority list: canonical rewrite ─────────────────────────
def _pc_where(patient_id, source_schema: str, alias: str) -> str:
    """One patient in one source schema (schema compared the same way as every other loader)."""
    pid = str(patient_id).replace("'", "''")
    return f"{alias}.patient_id = '{pid}' " + _cw({"source_schemas": [source_schema]}, alias, branch_col=None)


def load_patient_profile(filters: dict, run_query) -> pd.DataFrame:
    """Patient profile: one row per visit in a retention segment (oncology, maternal,
    mental health, chronic), with gender, age group, new/returning and in/outpatient."""
    sql = f"""
-- GRAIN: one row per visit in scope that belongs to a retention segment
WITH {_vb(filters)},
dx1 AS (   -- primary coded diagnosis label per visit
    SELECT visit_key, COALESCE(condition, disease_group) AS clean_diagnosis
    FROM {_DX}
    WHERE COALESCE(condition, disease_group) IS NOT NULL
    QUALIFY ROW_NUMBER() OVER (PARTITION BY visit_key ORDER BY recorded_order) = 1
)
SELECT {_ss('p')}                                              AS source_schema,
       v.visit_id,
       v.patient_id,
       vb.visit_at                                             AS visit_date,
       vb.gender,
       {_AGE5.format(c='vb.age_years_at_visit')}               AS age_group,
       UPPER(REPLACE(vb.segment, ' ', '_'))                    AS acquisition_segment,
       vb.condition                                            AS clean_disease_burden_group,
       d.clean_diagnosis,
       vb.has_comorbidity                                      AS is_comorbidity,
       vb.is_chronic                                           AS has_chronic_diagnosis,
       IFF(vb.is_first, 'new', 'returning')                    AS patient_type,
       LOWER(vb.visit_type)                                    AS visit_type
FROM vb
JOIN {_V2}.visits   v ON v.visit_key   = vb.visit_key
JOIN {_V2}.patients p ON p.patient_key = vb.patient_key
JOIN dx1            d ON d.visit_key   = vb.visit_key
WHERE vb.segment IS NOT NULL
"""
    return run_query(sql)


def load_priority_patients(filters: dict, run_query) -> pd.DataFrame:
    """Priority patient list for Clinician View: one row per patient with the flags that
    drive HIGH / MEDIUM / MONITOR (undetected NCD, worsening BP, medication change,
    long gap, OP to IP escalation)."""
    sql = f"""
-- GRAIN: one row per patient with a visit in scope
WITH {_vb(filters)},
{_VT},
anchor AS (SELECT MAX(visit_at) AS max_date FROM vb),
last_v AS (
    SELECT patient_key,
           MAX(visit_at)                              AS last_visit_at,
           MAX_BY(clinician, visit_at)                AS current_clinician,
           COUNT(DISTINCT clinician)                  AS unique_clinicians,
           MAX_BY(gender, visit_at)                   AS gender,
           MAX_BY(age_years_at_visit, visit_at)       AS age_at_last_visit
    FROM vb GROUP BY patient_key
),
chronic AS (
    SELECT vb.patient_key, MAX(d.burden_group) AS primary_condition
    FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
    WHERE d.is_chronic
    GROUP BY vb.patient_key
),
elev AS (   -- two or more visits with elevated BP or sugar
    SELECT vb.patient_key
    FROM vb JOIN vt ON vt.visit_key = vb.visit_key
    WHERE {_ELEV}
    GROUP BY vb.patient_key
    HAVING COUNT(DISTINCT vb.visit_key) >= 2
),
ncd AS (    -- ever coded with a cardiovascular, diabetes or endocrine condition
    SELECT patient_key
    FROM {_DX}
    WHERE ARRAY_CONTAINS(TO_VARIANT('priority_ncd'), reporting_groups)
    GROUP BY patient_key
),
undetected AS (
    SELECT e.patient_key FROM elev e
    LEFT JOIN ncd n ON n.patient_key = e.patient_key
    WHERE n.patient_key IS NULL
),
vr AS (
    SELECT vb.patient_key, vt.sys,
           ROW_NUMBER() OVER (PARTITION BY vb.patient_key ORDER BY vb.visit_at DESC) AS rn
    FROM vb JOIN vt ON vt.visit_key = vb.visit_key
    WHERE vt.sys IS NOT NULL
),
worsening AS (   -- latest systolic above the average of the two before it
    SELECT patient_key FROM vr
    WHERE rn <= 3
    GROUP BY patient_key
    HAVING COUNT(*) >= 3
       AND MAX(IFF(rn = 1, sys, NULL)) > AVG(IFF(rn IN (2, 3), sys, NULL))
),
rx AS (
    SELECT vb.patient_key, r.drug_name,
           LAG(r.drug_name) OVER (PARTITION BY vb.patient_key ORDER BY r.prescribed_at)      AS prev_drug,
           ROW_NUMBER()     OVER (PARTITION BY vb.patient_key ORDER BY r.prescribed_at DESC) AS rn
    FROM vb JOIN {_V2}.prescriptions r ON r.visit_key = vb.visit_key
    WHERE NOT COALESCE(r.is_stopped, FALSE) AND NOT COALESCE(r.is_cancelled, FALSE)
      AND NOT COALESCE(r.is_removed_from_report, FALSE)
),
medchg AS (
    SELECT patient_key FROM rx
    WHERE rn = 1 AND prev_drug IS NOT NULL AND drug_name <> prev_drug
),
op2ip AS (   -- outpatient visit followed within 14 days by an admission for the same condition
    SELECT op.patient_key
    FROM vb op
    JOIN vb ip ON ip.patient_key = op.patient_key
              AND ip.visit_at > op.visit_at
              AND DATEDIFF('day', op.visit_at, ip.visit_at) <= 14
              AND ip.condition = op.condition
    WHERE op.is_ipd = 0 AND ip.is_ipd = 1
    GROUP BY op.patient_key
)
SELECT p.patient_id                                         AS patient,
       {_ss('p')}                                           AS source_schema,
       COALESCE(UPPER(l.gender), 'Unknown')                 AS gender,
       CASE WHEN l.age_at_last_visit IS NULL THEN 'Unknown'
            WHEN l.age_at_last_visit < 18 THEN 'Child'
            WHEN l.age_at_last_visit < 35 THEN 'Young Adult (18-34)'
            WHEN l.age_at_last_visit < 55 THEN 'Adult (35-54)'
            WHEN l.age_at_last_visit < 65 THEN 'Older Adult (55-64)'
            ELSE 'Senior (65+)' END                         AS age_group,
       COALESCE(ch.primary_condition, 'Not recorded')       AS primary_condition,
       IFF(ch.patient_key IS NOT NULL, 1, 0)                AS is_chronic,
       DATEDIFF('day', l.last_visit_at, a.max_date)         AS days_since_last_visit,
       IFF(un.patient_key IS NOT NULL, 1, 0)                AS has_undetected_ncd,
       IFF(wv.patient_key IS NOT NULL, 1, 0)                AS has_worsening_vitals,
       IFF(mc.patient_key IS NOT NULL, 1, 0)                AS has_medication_change,
       IFF(oi.patient_key IS NOT NULL, 1, 0)                AS had_op_to_ip,
       COALESCE(l.unique_clinicians, 1)                     AS unique_clinicians,
       COALESCE(l.current_clinician, 'Unknown')             AS current_clinician,
       CASE WHEN un.patient_key IS NOT NULL OR wv.patient_key IS NOT NULL THEN 'HIGH'
            WHEN mc.patient_key IS NOT NULL OR DATEDIFF('day', l.last_visit_at, a.max_date) >= 90 THEN 'MEDIUM'
            ELSE 'MONITOR' END                              AS priority_flag
FROM last_v l
JOIN {_V2}.patients p ON p.patient_key = l.patient_key
CROSS JOIN anchor a
LEFT JOIN chronic   ch ON ch.patient_key = l.patient_key
LEFT JOIN undetected un ON un.patient_key = l.patient_key
LEFT JOIN worsening wv ON wv.patient_key = l.patient_key
LEFT JOIN medchg    mc ON mc.patient_key = l.patient_key
LEFT JOIN op2ip     oi ON oi.patient_key = l.patient_key
"""
    return run_query(sql)


def load_patient_visit_cadence(patient_id: str, source_schema: str, run_query) -> pd.DataFrame:
    """Per-patient visit cadence: each visit with the gap from the previous one and visit type."""
    sql = f"""
-- GRAIN: one row per visit of one patient
SELECT CONVERT_TIMEZONE('UTC', 'Africa/Nairobi', v.visit_at)             AS visit_date,
       IFF(a.visit_key IS NOT NULL, 'Inpatient', 'Outpatient')           AS visit_type,
       v.days_since_previous_visit                                       AS gap_days,
       v.days_to_next_visit                                              AS days_to_next
FROM {_V2}.visits v
LEFT JOIN (SELECT visit_key FROM {_V2}.admissions
           WHERE patient_id = '{str(patient_id).replace("'", "''")}' GROUP BY visit_key) a
       ON a.visit_key = v.visit_key
WHERE {_pc_where(patient_id, source_schema, 'v')}
  AND NOT COALESCE(v.is_deleted, FALSE)
ORDER BY visit_date
"""
    return run_query(sql)


def load_patient_illness_history(patient_id: str, source_schema: str, run_query) -> pd.DataFrame:
    """Illness timeline for one patient: visits with primary diagnosis, admission and payer."""
    pid = str(patient_id).replace("'", "''")
    sql = f"""
-- GRAIN: one row per visit of one patient (latest 50)
WITH adm AS (
    SELECT visit_key, MAX(los_days) AS los_days
    FROM {_V2}.admissions WHERE patient_id = '{pid}' GROUP BY visit_key
),
dx1 AS (
    SELECT visit_key, disease_group, burden_group
    FROM {_DX} WHERE patient_id = '{pid}'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY visit_key ORDER BY recorded_order) = 1
)
SELECT v.visit_at                                                  AS visit_date,
       d.disease_group                                             AS disease_group,
       d.burden_group                                              AS disease_burden_group_1,
       IFF(a.visit_key IS NOT NULL, 'Inpatient', 'Outpatient')     AS visit_type,
       a.los_days,
       {_pay('v')}                                                 AS payer
FROM {_V2}.visits v
LEFT JOIN dx1 d ON d.visit_key = v.visit_key
LEFT JOIN adm a ON a.visit_key = v.visit_key
WHERE {_pc_where(patient_id, source_schema, 'v')}
  AND NOT COALESCE(v.is_deleted, FALSE)
ORDER BY v.visit_at DESC
LIMIT 50
"""
    return run_query(sql)


def load_patient_vitals_trend(patient_id: str, source_schema: str, run_query) -> pd.DataFrame:
    """CL2: last 6 vitals readings with trend direction per metric (sugar in mg/dL)."""
    sql = f"""
-- GRAIN: one row per vitals reading (latest 6) of one patient
WITH vitals_ordered AS (
    SELECT vt.recorded_at AS reading_date,
           vt.bp_systolic, vt.bp_diastolic, vt.blood_sugar, vt.blood_sugar_unit,
           vt.bp_systolic_status, vt.bp_diastolic_status, vt.blood_sugar_status,
           IFF(COALESCE(vt.blood_sugar_unit, '') ILIKE '%mmol%', vt.blood_sugar * 18.0, vt.blood_sugar) AS sugar_mgdl,
           ROW_NUMBER() OVER (ORDER BY vt.recorded_at DESC) AS reading_rank
    FROM {_V2}.vitals vt
    JOIN {_V2}.visits v ON v.visit_key = vt.visit_key
    WHERE {_pc_where(patient_id, source_schema, 'v')}
      AND NOT COALESCE(v.is_deleted, FALSE)
      AND (vt.bp_systolic IS NOT NULL OR vt.blood_sugar IS NOT NULL)
    QUALIFY ROW_NUMBER() OVER (ORDER BY vt.recorded_at DESC) <= 6
),
recent AS (
    SELECT AVG(bp_systolic) AS avg_sys, AVG(bp_diastolic) AS avg_dia, AVG(sugar_mgdl) AS avg_sugar
    FROM vitals_ordered WHERE reading_rank <= 2
),
prior AS (
    SELECT AVG(bp_systolic) AS avg_sys, AVG(bp_diastolic) AS avg_dia, AVG(sugar_mgdl) AS avg_sugar
    FROM vitals_ordered WHERE reading_rank BETWEEN 3 AND 6
),
trend AS (
    SELECT r.avg_sys AS recent_sys, r.avg_dia AS recent_dia, r.avg_sugar AS recent_sugar,
           p.avg_sys AS prior_sys,  p.avg_dia AS prior_dia,  p.avg_sugar AS prior_sugar,
           CASE WHEN p.avg_sys IS NULL          THEN 'Insufficient data'
                WHEN r.avg_sys - p.avg_sys > 14 THEN 'Worsening'
                WHEN p.avg_sys - r.avg_sys > 14 THEN 'Improving'
                ELSE 'Stable' END AS systolic_trend,
           CASE WHEN p.avg_dia IS NULL          THEN 'Insufficient data'
                WHEN r.avg_dia - p.avg_dia > 9  THEN 'Worsening'
                WHEN p.avg_dia - r.avg_dia > 9  THEN 'Improving'
                ELSE 'Stable' END AS diastolic_trend,
           CASE WHEN p.avg_sugar IS NULL            THEN 'Insufficient data'
                WHEN r.avg_sugar - p.avg_sugar > 20 THEN 'Worsening'
                WHEN p.avg_sugar - r.avg_sugar > 20 THEN 'Improving'
                ELSE 'Stable' END AS sugar_trend,
           CASE WHEN (r.avg_sys > 140 OR r.avg_dia > 90)
                 AND (r.avg_sys - COALESCE(p.avg_sys, r.avg_sys)) > 14
                    THEN 'BP elevated and rising — review medication'
                WHEN r.avg_sys > 140 OR r.avg_dia > 90 THEN 'BP elevated — monitor'
                WHEN COALESCE(r.avg_sugar, 0) > 200    THEN 'Blood sugar elevated — review'
                ELSE 'Within expected range' END AS clinical_signal
    FROM recent r CROSS JOIN prior p
)
SELECT t.recent_sys, t.recent_dia, t.recent_sugar,
       t.systolic_trend, t.diastolic_trend, t.sugar_trend, t.clinical_signal,
       vo.reading_date, vo.reading_rank,
       vo.bp_systolic, vo.bp_diastolic, vo.blood_sugar,
       vo.bp_systolic_status, vo.bp_diastolic_status
FROM vitals_ordered vo CROSS JOIN trend t
ORDER BY vo.reading_rank
"""
    return run_query(sql)


def load_patient_medication_change_timeline(patient_id: str, source_schema: str, run_query) -> pd.DataFrame:
    """One patient: prescription history with drug-change flags."""
    sql = f"""
-- GRAIN: one row per active prescription line of one patient
WITH rx_ordered AS (
    SELECT r.prescribed_at AS prescription_date,
           r.drug_name,
           LAG(r.drug_name)    OVER (ORDER BY r.prescribed_at) AS prev_drug,
           LAG(r.prescribed_at) OVER (ORDER BY r.prescribed_at) AS prev_prescription_date
    FROM {_V2}.prescriptions r
    WHERE {_pc_where(patient_id, source_schema, 'r')}
      AND NOT COALESCE(r.is_stopped, FALSE)
      AND NOT COALESCE(r.is_cancelled, FALSE)
      AND NOT COALESCE(r.is_removed_from_report, FALSE)
)
SELECT prescription_date, drug_name,
       IFF(prev_drug IS NULL OR drug_name <> prev_drug, 1, 0) AS is_new_drug,
       prev_drug,
       DATEDIFF('day', prev_prescription_date, prescription_date) AS days_since_last_prescription
FROM rx_ordered
ORDER BY prescription_date DESC
"""
    return run_query(sql)


def load_tenri_benchmark(run_query) -> dict:
    """Return Tenri hospital new vs returning patient split as benchmark percentages.

    Queries the tenri source_schema directly (no filters applied) so the
    benchmark reflects Tenri's all-time patient mix, independent of the
    current dashboard filter window.
    Returns {"New": float, "Returning": float} in percentage points.
    """
    sql = """
-- GRAIN: one row per patient_type benchmark metric (Tenri reference)
-- COST: reads the compat view over old STG tables (kept on purpose for the Tenri benchmark); retire when STAGING_V2 has it.
WITH first_visits AS (
    SELECT
        patient,
        source_schema,
        MIN(created_at) AS first_visit_at
    FROM HOSPITALS.STAGING_V2.STG_EVALUATION_VISITS
    WHERE source_schema = 'tenri'
    GROUP BY patient, source_schema
),
classified AS (
    SELECT
        v.id AS visit_id,
        CASE WHEN v.created_at = fv.first_visit_at THEN 'New' ELSE 'Returning' END AS patient_type
    FROM HOSPITALS.STAGING_V2.STG_EVALUATION_VISITS v
    JOIN first_visits fv
        ON v.patient = fv.patient AND v.source_schema = fv.source_schema
    WHERE v.source_schema = 'tenri'
),
totals AS (
    SELECT
        COUNT(DISTINCT CASE WHEN patient_type = 'New'       THEN visit_id END) AS new_count,
        COUNT(DISTINCT CASE WHEN patient_type = 'Returning' THEN visit_id END) AS ret_count
    FROM classified
)
SELECT
    new_count,
    ret_count,
    ROUND(new_count * 100.0 / NULLIF(new_count + ret_count, 0), 1) AS new_pct,
    ROUND(ret_count * 100.0 / NULLIF(new_count + ret_count, 0), 1) AS ret_pct
FROM totals
"""
    df = run_query(sql)
    if df.empty:
        return {"New": 40.0, "Returning": 60.0}
    row = df.iloc[0]
    return {
        "New":       float(row.get("new_pct") or 40.0),
        "Returning": float(row.get("ret_pct") or 60.0),
    }


# ══════════════════════════════════════════════════════════════════════════════
# WARD DEEP-DIVE
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# CLINICIAN VIEW
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 EXTENDED — DISEASE BURDEN DEEP DIVES
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# OPD TO IPD CONVERSION TAB
# ══════════════════════════════════════════════════════════════════════════════

_OPD_IPD_FLOOR = "'2024-09-01'"

_SEGMENT_CASE = """
        CASE
            WHEN COALESCE(nf.oncology_flag,0)=1
              OR COALESCE(dx.disease_burden_group_1,'') ILIKE '%oncol%'
              OR COALESCE(dx.disease_burden_group_1,'') ILIKE '%cancer%'
              OR COALESCE(dx.disease_burden_group_2,'') ILIKE '%oncol%'
              OR COALESCE(dx.disease_burden_group_2,'') ILIKE '%cancer%'
                THEN 'Oncology'
            WHEN COALESCE(nf.maternal_flag,0)=1
              OR COALESCE(dx.disease_burden_group_1,'') ILIKE '%maternal%'
              OR COALESCE(dx.disease_burden_group_1,'') ILIKE '%obstet%'
              OR COALESCE(dx.disease_burden_group_2,'') ILIKE '%maternal%'
              OR COALESCE(dx.disease_burden_group_2,'') ILIKE '%obstet%'
                THEN 'Maternal'
            WHEN COALESCE(nf.mental_flag,0)=1
              OR COALESCE(dx.disease_burden_group_1,'') ILIKE '%mental%'
              OR COALESCE(dx.disease_burden_group_1,'') ILIKE '%psychiatr%'
              OR COALESCE(dx.disease_burden_group_2,'') ILIKE '%mental%'
                THEN 'Mental Health'
            WHEN COALESCE(dx.is_chronic_1,0)=1
              OR COALESCE(dx.is_chronic_2,0)=1
              OR COALESCE(nf.chronic_flag,0)=1
                THEN 'Chronic'
            ELSE NULL
        END"""

_NOTE_FLAGS_CTE = """
note_flags AS (
    SELECT source_schema, visit_id,
        MAX(CASE WHEN diagnosis ILIKE '%oncol%' OR diagnosis ILIKE '%cancer%'
                   OR diagnosis ILIKE '%chemo%' THEN 1 ELSE 0 END)            AS oncology_flag,
        MAX(CASE WHEN diagnosis ILIKE '%maternal%' OR diagnosis ILIKE '%obstet%'
                   OR diagnosis ILIKE '%antenatal%' OR diagnosis ILIKE '%anc%'
                   OR diagnosis ILIKE '%pregnant%' OR diagnosis ILIKE '%labour%'
                   OR diagnosis ILIKE '%delivery%' THEN 1 ELSE 0 END)          AS maternal_flag,
        MAX(CASE WHEN diagnosis ILIKE '%mental%' OR diagnosis ILIKE '%psychiatr%'
                   OR diagnosis ILIKE '%depress%' OR diagnosis ILIKE '%anxiety%'
                   THEN 1 ELSE 0 END)                                          AS mental_flag,
        MAX(CASE WHEN diagnosis ILIKE '%hypertension%' OR diagnosis ILIKE '%diabetes%'
                   OR diagnosis ILIKE '%hiv%' OR diagnosis ILIKE '%chronic%'
                   OR diagnosis ILIKE '%ckd%' THEN 1 ELSE 0 END)               AS chronic_flag
    FROM HOSPITALS.STAGING.STG_EVALUATION_DOCTOR_NOTES
    GROUP BY 1, 2
)"""


# ── OPD → IPD v2 functions (column contract matches render_tab_opd_ipd) ──────


# ══════════════════════════════════════════════════════════════════════════════
# CLINICAL ACTIVITY TAB
# ══════════════════════════════════════════════════════════════════════════════


def _ltfu_cohort_ctes(wh_a: str = "") -> str:
    """Shared CTEs for the four care-pathway signal queries."""
    return f"""
WITH schema_anchor AS (
    SELECT source_schema, MAX(created_at) AS max_date
    FROM HOSPITALS.STAGING.STG_EVALUATION_VISITS
    WHERE source_schema = 'kisumu'
    GROUP BY source_schema
),
patient_visits AS (
    SELECT
        v.source_schema,
        v.patient                                         AS patient_id,
        DATEDIFF('day', MAX(v.created_at), sa.max_date)   AS days_since_last_visit
    FROM HOSPITALS.STAGING.STG_EVALUATION_VISITS v
    INNER JOIN schema_anchor sa ON v.source_schema = sa.source_schema
    WHERE v.created_at >= DATEADD('year', -1, sa.max_date)
    GROUP BY v.source_schema, v.patient, sa.max_date
),
last_visit_ids AS (
    SELECT
        v.source_schema,
        v.patient    AS patient_id,
        v.id         AS last_visit_id,
        v.created_at AS last_visit_date
    FROM HOSPITALS.STAGING.STG_EVALUATION_VISITS v
    INNER JOIN schema_anchor sa ON v.source_schema = sa.source_schema
    WHERE v.created_at >= DATEADD('year', -1, sa.max_date)
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY v.source_schema, v.patient
        ORDER BY v.created_at DESC
    ) = 1
),
chronic_patients AS (
    SELECT DISTINCT v.source_schema, v.patient AS patient_id
    FROM HOSPITALS.STAGING.STG_EVALUATION_VISITS v
    INNER JOIN schema_anchor sa ON v.source_schema = sa.source_schema
    LEFT JOIN HOSPITALS.STAGING.STG_EVALUATION_ICD10_DIAGNOSIS_PIVOTED dx
        ON v.id = dx.visit_id AND v.source_schema = dx.source_schema
    LEFT JOIN HOSPITALS.STAGING.STG_EVALUATION_DOCTOR_NOTES n
        ON v.id = n.visit_id AND v.source_schema = n.source_schema
    WHERE v.created_at >= DATEADD('year', -1, sa.max_date)
      AND (
            COALESCE(dx.is_chronic_1, 0) = 1
         OR COALESCE(dx.is_chronic_2, 0) = 1
         OR n.diagnosis ILIKE '%cardiovascular%'
         OR n.diagnosis ILIKE '%diabetes%'
         OR n.diagnosis ILIKE '%hiv%'
         OR n.diagnosis ILIKE '%neurolog%'
         OR n.diagnosis ILIKE '%chronic%'
         OR n.diagnosis ILIKE '%renal%'
         OR n.diagnosis ILIKE '%respiratory%'
         OR n.diagnosis ILIKE '%oncolog%'
         OR n.diagnosis ILIKE '%mental%'
      )
),
ltfu_cohort AS (
    SELECT pv.source_schema, pv.patient_id, lvi.last_visit_id, lvi.last_visit_date
    FROM patient_visits pv
    INNER JOIN chronic_patients cp
        ON pv.patient_id = cp.patient_id AND pv.source_schema = cp.source_schema
    INNER JOIN last_visit_ids lvi
        ON pv.patient_id = lvi.patient_id AND pv.source_schema = lvi.source_schema
    WHERE pv.days_since_last_visit > 180
)"""


# ══════════════════════════════════════════════════════════════════════════════
# TAB 0 — OPD TO IPD CONVERSION
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# PATIENT ACQUISITION TAB
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# NATIVE CANONICAL QUERIES (HOSPITALS.STAGING_V2) — written for the canonical
# tables, not repointed from the old staging SQL. Chronic status and lifecycle
# come from the list-driven definition (chronic_condition_list), coded
# diagnoses only. Lifecycle = HOSPITALS.REPORTING.rpt_chronic_patient_lifecycle
# (Active <=90d, Lapsing 91-180d, LTFU >180d, measured to the source data cutoff).
# ══════════════════════════════════════════════════════════════════════════════

_V2 = "HOSPITALS.STAGING_V2"
# Diagnoses table the loaders read. TEMPORARY: "diagnoses_v3" is our own copy that carries reporting_groups
# (the Databend `diagnoses` lacks it and we cannot alter it). Once the grants land and 20_seed/05 are run on the
# real table, set KSH_DIAGNOSES_TABLE=diagnoses (or change the default) and drop the _v3 copy.
_DX = f"{_V2}." + os.environ.get("KSH_DIAGNOSES_TABLE", "diagnoses_v3").strip()
_LC = "HOSPITALS.REPORTING.rpt_chronic_patient_lifecycle"


def _q(vals) -> str:
    return ", ".join("'" + str(v).replace("'", "''") + "'" for v in vals)


def _canon_schemas(schemas) -> list:
    """Dashboard schema names ('kisumu') -> canonical STAGING_V2 names ('kisumu_v3_clean')."""
    out = []
    for s in schemas:
        s = str(s).lower().replace("_clean", "")
        out.append("kisumu_v3_clean" if s == "kisumu" else f"{s}_clean")
    return out


def _cw(filters: dict, alias: str, branch_col: str = "branch_id", date_col: str = None) -> str:
    """Canonical filter: source_schema, branch, and (optionally) a date column."""
    parts = []
    schemas = filters.get("source_schemas") or (
        [filters["schema"]] if filters.get("schema") else [])
    if schemas:
        likes = " OR ".join(
            f"LOWER({alias}.source_schema) LIKE '{str(s).lower().replace(chr(39), '').replace('_clean', '')}%'"
            for s in schemas)
        parts.append(f"AND ({likes})")
    facilities = filters.get("facilities") or (
        [filters["facility"]] if filters.get("facility") else [])
    if facilities and branch_col:
        parts.append(f"AND ({alias}.{branch_col} IN ({_q(facilities)}) OR {alias}.{branch_col} IS NULL)")
    if date_col:
        if filters.get("date_from"):
            parts.append(f"AND {alias}.{date_col} >= '{_fmt_date(filters['date_from'])}'")
        if filters.get("date_to"):
            parts.append(f"AND {alias}.{date_col} <= '{_fmt_date(filters['date_to'])}'")
    return "\n      ".join(parts)


def load_retention_overview(filters: dict, run_query) -> pd.DataFrame:
    """Flow & Retention header: chronic patients by lifecycle status (canonical lifecycle table)."""
    lcf = _cw(filters, "l")
    sql = f"""
-- GRAIN: one row per source_schema (retention KPIs)
-- COST: scope on the lifecycle table by source_schema/date; named columns only; no text matching.
SELECT
    COUNT(*)                                                          AS chronic_patients,
    COALESCE(COUNT_IF(l.lifecycle_status = 'Active'), 0)               AS active_count,
    COUNT_IF(l.lifecycle_status = 'Lapsing')                          AS lapsing_count,
    COUNT_IF(l.lifecycle_status = 'LTFU')                             AS ltfu_count,
    ROUND(DIV0(COUNT_IF(l.lifecycle_status = 'Active'),  COUNT(*)) * 100, 1) AS active_pct,
    ROUND(DIV0(COUNT_IF(l.lifecycle_status = 'Lapsing'), COUNT(*)) * 100, 1) AS lapsing_pct,
    ROUND(DIV0(COUNT_IF(l.lifecycle_status = 'LTFU'),    COUNT(*)) * 100, 1) AS ltfu_pct
FROM {_LC} l
WHERE 1=1
      {lcf}
"""
    return run_query(sql)


def load_retention_trend(filters: dict, run_query) -> pd.DataFrame:
    """Monthly visits by chronic patients (last 12 months to data cutoff), split by their current lifecycle."""
    sf = _cw(filters, "s")
    sql = f"""
-- GRAIN: one row per visit month (retention rate)
-- COST: scope via _cw on clinical_visit_summary, joined to the lifecycle table by patient_key; named columns only.
SELECT
    DATE_TRUNC('month', s.visit_at)                                            AS visit_month,
    COUNT(DISTINCT CASE WHEN l.lifecycle_status = 'Active'  THEN s.patient_key END) AS active_count,
    COUNT(DISTINCT CASE WHEN l.lifecycle_status = 'Lapsing' THEN s.patient_key END) AS lapsing_count,
    COUNT(DISTINCT CASE WHEN l.lifecycle_status = 'LTFU'    THEN s.patient_key END) AS ltfu_count
FROM {_V2}.clinical_visit_summary s
JOIN {_LC} l                     ON l.patient_key   = s.patient_key
JOIN {_V2}.source_freshness f    ON f.source_schema = s.source_schema
WHERE s.visit_at >= DATEADD('year', -1, f.data_cutoff_at)
      {sf}
GROUP BY 1
ORDER BY 1
"""
    return run_query(sql)


def load_lapsing_cohort(filters: dict, run_query) -> pd.DataFrame:
    """Lapsing (91–180d) chronic patients: count, recoverable revenue (patients x avg billed per visit x 4), payer split.
    Avg revenue is per VISIT (sum of billed lines per visit, cancelled/deleted/suspect lines excluded)."""
    lcf = _cw(filters, "l")
    ilf = _cw(filters, "il", branch_col=None)
    sql = f"""
-- GRAIN: one row per lapsing patient
-- COST: scope on the lifecycle table by source_schema/date; named columns only; no text matching.
WITH lapsing AS (
    SELECT l.patient_key, v.payment_mode
    FROM {_LC} l
    JOIN {_V2}.visits v ON v.visit_key = l.last_visit_key
    WHERE l.lifecycle_status = 'Lapsing'
      {lcf}
),
visit_rev AS (
    SELECT il.visit_key, SUM(il.amount_billed) AS visit_total
    FROM {_V2}.invoice_lines il
    JOIN {_V2}.source_freshness f ON f.source_schema = il.source_schema
    WHERE il.deleted_at IS NULL
      AND NOT COALESCE(il.is_cancelled, FALSE)
      AND NOT COALESCE(il.is_suspect_amount, FALSE)
      AND il.created_at >= DATEADD('year', -1, f.data_cutoff_at)
      {ilf}
    GROUP BY il.visit_key
),
avg_rev AS (SELECT AVG(visit_total) AS avg_rev_per_visit FROM visit_rev)
SELECT
    COUNT(*)                                                                AS total_lapsing,
    ROUND(COUNT(*) * COALESCE(MAX(ar.avg_rev_per_visit), 0) * 4, 0)         AS recoverable_revenue_kes,
    ROUND(DIV0(COUNT_IF(lp.payment_mode = 'cash'), COUNT(*)) * 100, 1)      AS cash_pct,
    ROUND(DIV0(COUNT_IF(lp.payment_mode <> 'cash' OR lp.payment_mode IS NULL), COUNT(*)) * 100, 1) AS insurance_pct
FROM lapsing lp
CROSS JOIN avg_rev ar
"""
    return run_query(sql)


def load_visit_tier(filters: dict, run_query) -> pd.DataFrame:
    """LTFU chronic patients bucketed by total visits."""
    lcf = _cw(filters, "l")
    sql = f"""
-- GRAIN: one row per visit-count tier
-- COST: scope on the lifecycle table by source_schema/date; named columns only; no text matching.
WITH ltfu AS (
    SELECT l.patient_key
    FROM {_LC} l
    WHERE l.lifecycle_status = 'LTFU'
      {lcf}
),
counts AS (
    SELECT lt.patient_key, COUNT(DISTINCT s.visit_key) AS visit_count
    FROM ltfu lt
    JOIN {_V2}.clinical_visit_summary s ON s.patient_key = lt.patient_key
    GROUP BY lt.patient_key
)
SELECT
    CASE WHEN visit_count <= 2 THEN '1-2 visits'
         WHEN visit_count <= 5 THEN '3-5 visits'
         ELSE '5+ visits' END                                              AS visit_tier,
    COUNT(*)                                                               AS patient_count,
    ROUND(DIV0(COUNT(*), SUM(COUNT(*)) OVER ()) * 100, 1)                  AS share_pct
FROM counts
GROUP BY 1
ORDER BY CASE visit_tier WHEN '1-2 visits' THEN 1 WHEN '3-5 visits' THEN 2 ELSE 3 END
"""
    return run_query(sql)


def load_dropout_profile(filters: dict, run_query) -> pd.DataFrame:
    """LTFU chronic patients with only 1–2 visits: by age group and by coded burden group."""
    lcf = _cw(filters, "l")
    sql = f"""
-- GRAIN: one row per dropout dimension x category (age, diagnosis)
-- COST: scope on the lifecycle table by source_schema/date; named columns only; no text matching.
WITH early AS (
    SELECT l.patient_key, l.last_visit_key
    FROM {_LC} l
    JOIN (SELECT patient_key, COUNT(DISTINCT visit_key) AS n
          FROM {_V2}.clinical_visit_summary GROUP BY patient_key) c
      ON c.patient_key = l.patient_key
    WHERE l.lifecycle_status = 'LTFU' AND c.n <= 2
      {lcf}
),
by_age AS (
    SELECT 'Age group' AS dimension,
           v.age_group_at_visit AS category,
           COUNT(DISTINCT e.patient_key) AS patient_count
    FROM early e
    JOIN {_V2}.visits v ON v.visit_key = e.last_visit_key
    WHERE v.age_group_at_visit IS NOT NULL
    GROUP BY 2
),
by_dx AS (
    SELECT 'Diagnosis' AS dimension,
           d.burden_group AS category,
           COUNT(DISTINCT e.patient_key) AS patient_count
    FROM early e
    JOIN {_DX} d ON d.patient_key = e.patient_key
    WHERE d.burden_group IS NOT NULL
    GROUP BY 2
)
SELECT * FROM by_age
UNION ALL
SELECT * FROM by_dx
ORDER BY dimension, patient_count DESC
"""
    return run_query(sql)


def load_care_pathway(filters: dict, run_query) -> pd.DataFrame:
    """What happened at the LAST visit of each chronic LTFU patient: follow-up date, prescription, lab, radiology."""
    lcf = _cw(filters, "l")
    vcf = _cw(filters, "vv", branch_col=None)
    sql = f"""
-- GRAIN: one row per care-pathway step (rx, lab, radiology) for last visit
-- COST: scope on the lifecycle table by source_schema/date; named columns only; no text matching.
WITH c AS (
    SELECT l.patient_key, l.last_visit_key
    FROM {_LC} l
    WHERE l.lifecycle_status = 'LTFU'
      {lcf}
),
total AS (SELECT COUNT(*) AS n FROM c),
cov AS (
    SELECT 100.0 * COUNT_IF(vv.planned_next_visit_date IS NOT NULL) / NULLIF(COUNT(*), 0) AS pct
    FROM {_V2}.visits vv
    WHERE NOT COALESCE(vv.is_deleted, FALSE)
      {vcf}
),
rx AS (
    SELECT DISTINCT visit_key FROM {_V2}.prescriptions
    WHERE NOT COALESCE(is_stopped, FALSE) AND NOT COALESCE(is_cancelled, FALSE)
      AND NOT COALESCE(is_removed_from_report, FALSE)
),
lab AS (
    SELECT DISTINCT visit_key FROM {_V2}.investigations
    WHERE clinical_division = 'Pathology / Laboratory Medicine'
      AND NOT COALESCE(is_cancelled, FALSE) AND NOT COALESCE(is_removed_from_report, FALSE)
      AND deleted_at IS NULL
),
rad AS (
    SELECT DISTINCT visit_key FROM {_V2}.investigations
    WHERE (clinical_division ILIKE 'Radiology%' OR discipline ILIKE 'Radiology%')
      AND NOT COALESCE(is_cancelled, FALSE) AND NOT COALESCE(is_removed_from_report, FALSE)
      AND deleted_at IS NULL
)
SELECT signal, patient_count, total.n AS total_patients,
       ROUND(100.0 * patient_count / NULLIF(total.n, 0), 1) AS pct,
       ROUND(cov.pct, 1) AS followup_date_coverage_pct
FROM (
    SELECT 'No follow-up date' AS signal, COUNT(*) AS patient_count
    FROM c JOIN {_V2}.visits v ON v.visit_key = c.last_visit_key
    WHERE v.planned_next_visit_date IS NULL
    UNION ALL
    SELECT 'Prescription received', COUNT(*) FROM c JOIN rx  ON rx.visit_key  = c.last_visit_key
    UNION ALL
    SELECT 'Lab tests ordered',     COUNT(*) FROM c JOIN lab ON lab.visit_key = c.last_visit_key
    UNION ALL
    SELECT 'Radiology ordered',     COUNT(*) FROM c JOIN rad ON rad.visit_key = c.last_visit_key
) signals
CROSS JOIN total
CROSS JOIN cov
ORDER BY CASE signal
    WHEN 'No follow-up date' THEN 1 WHEN 'Prescription received' THEN 2
    WHEN 'Lab tests ordered' THEN 3 ELSE 4 END
"""
    return run_query(sql)


def load_wait_times(filters: dict, run_query) -> pd.DataFrame:
    """Avg wait (hours) from visit to first investigation order, by lifecycle stage of chronic patients."""
    lcf = _cw(filters, "l")
    sql = f"""
-- GRAIN: one row per wait-time band
-- COST: scope on the lifecycle table by source_schema/date; named columns only; no text matching.
SELECT
    l.lifecycle_status                                                       AS lifecycle_stage,
    ROUND(AVG(NULLIF(DATEDIFF('minute', v.visit_at, i.ordered_at), 0)) / 60.0, 1) AS avg_wait_hours
FROM {_LC} l
JOIN {_V2}.visits v          ON v.patient_key = l.patient_key AND NOT COALESCE(v.is_deleted, FALSE)
JOIN {_V2}.investigations i  ON i.visit_key   = v.visit_key
WHERE i.deleted_at IS NULL
  AND NOT COALESCE(i.is_cancelled, FALSE)
  AND i.ordered_at > v.visit_at
  AND DATEDIFF('hour', v.visit_at, i.ordered_at) < 24
  {lcf}
GROUP BY 1
ORDER BY CASE l.lifecycle_status WHEN 'Active' THEN 1 WHEN 'Lapsing' THEN 2 ELSE 3 END
"""
    return run_query(sql)


def load_clinician_ltfu(filters: dict, run_query) -> pd.DataFrame:
    """Per clinician: chronic patients seen in the last 12 months and the share now LTFU. Min 5 patients."""
    vf = _cw(filters, "v")
    sql = f"""
-- GRAIN: one row per clinician
-- COST: scope on the lifecycle table by source_schema/date; named columns only; no text matching.
SELECT
    v.clinician                                                              AS clinician_id,
    COUNT(DISTINCT v.patient_key)                                            AS chronic_seen,
    COUNT(DISTINCT CASE WHEN l.lifecycle_status = 'LTFU' THEN v.patient_key END) AS ltfu_count,
    ROUND(DIV0(
        COUNT(DISTINCT CASE WHEN l.lifecycle_status = 'LTFU' THEN v.patient_key END),
        COUNT(DISTINCT v.patient_key)
    ) * 100, 1)                                                              AS ltfu_rate_pct
FROM {_V2}.visits v
JOIN {_LC} l                  ON l.patient_key   = v.patient_key
JOIN {_V2}.source_freshness f ON f.source_schema = v.source_schema
WHERE v.clinician IS NOT NULL AND TRIM(v.clinician) <> ''
  AND NOT COALESCE(v.is_deleted, FALSE)
  AND v.visit_at >= DATEADD('year', -1, f.data_cutoff_at)
  {vf}
GROUP BY 1
HAVING COUNT(DISTINCT v.patient_key) >= 5
ORDER BY ltfu_rate_pct DESC
"""
    return run_query(sql)


def load_ltfu_demographics(filters: dict, run_query) -> pd.DataFrame:
    """LTFU rate (LTFU / all chronic patients) by age group, gender and payer of the last visit."""
    lcf = _cw(filters, "l")
    sql = f"""
-- GRAIN: one row per dimension x category
-- COST: scope on the lifecycle table by source_schema/date; named columns only; no text matching.
WITH base AS (
    SELECT l.patient_key,
           l.lifecycle_status = 'LTFU'               AS is_ltfu,
           v.age_group_at_visit                      AS age_group,
           CASE UPPER(p.sex) WHEN 'F' THEN 'Female' WHEN 'M' THEN 'Male' END AS gender,
           CASE v.payment_mode
                WHEN 'cash'      THEN 'Cash'
                WHEN 'insurance' THEN 'Insurance'
                WHEN 'split'     THEN 'Split (cash + insurance)'
                ELSE NULL END                        AS payer
    FROM {_LC} l
    JOIN {_V2}.visits   v ON v.visit_key   = l.last_visit_key
    JOIN {_V2}.patients p ON p.patient_key = l.patient_key
    WHERE 1=1
      {lcf}
),
long AS (
    SELECT 'Age group' AS dimension, age_group AS category, patient_key, is_ltfu FROM base WHERE age_group IS NOT NULL
    UNION ALL
    SELECT 'Gender',    gender, patient_key, is_ltfu FROM base WHERE gender IS NOT NULL
    UNION ALL
    SELECT 'Payer',     payer,  patient_key, is_ltfu FROM base WHERE payer  IS NOT NULL
)
SELECT dimension, category,
       ROUND(DIV0(COUNT_IF(is_ltfu), COUNT(*)) * 100, 1) AS ltfu_rate_pct
FROM long
GROUP BY 1, 2
HAVING COUNT(*) >= 10
ORDER BY dimension, ltfu_rate_pct DESC
"""
    return run_query(sql)


# ══════════════════════════════════════════════════════════════════════════════
# NATIVE CANONICAL — PATIENT ACQUISITION + OPD→IPD CONVERSION
# One shared visit base (_vb) built from clinical_visit_summary + visits +
# patients + admissions + coded diagnoses. No doctor-notes parsing, no UDF.
# Segments: Oncology > Maternal > Mental Health > Chronic (list-driven).
# ══════════════════════════════════════════════════════════════════════════════

_AGE5 = """CASE WHEN {c} IS NULL THEN 'Unknown'
         WHEN {c} < 5  THEN 'Toddler (0-4)'   WHEN {c} < 13 THEN 'Child (5-12)'
         WHEN {c} < 18 THEN 'Adolescent (13-17)' WHEN {c} < 25 THEN 'Youth (18-24)'
         WHEN {c} < 35 THEN 'Young Adult (25-34)' WHEN {c} < 45 THEN 'Adult (35-44)'
         WHEN {c} < 55 THEN 'Middle Age (45-54)' WHEN {c} < 65 THEN 'Older Adult (55-64)'
         ELSE 'Senior (65+)' END"""

_AGE_OI = """CASE WHEN {c} IS NULL THEN 'Unknown'
         WHEN {c} < 5  THEN 'Child Under 5'  WHEN {c} < 13 THEN 'Child 5–12'
         WHEN {c} < 18 THEN 'Adolescent 13–17' WHEN {c} < 25 THEN 'Young Adult 18–24'
         WHEN {c} < 35 THEN 'Adult 25–34'    WHEN {c} < 45 THEN 'Adult 35–44'
         WHEN {c} < 55 THEN 'Adult 45–54'    WHEN {c} < 65 THEN 'Adult 55–64'
         ELSE 'Senior 65+' END"""


# FLAG SOURCE (2026-12-05): the Databend copy of clinical_visit_summary does not yet carry the 3.4
# columns is_admitted / is_complex_visit / has_by_design_dx. Until it does, _vb derives the same
# flags at query time from tables that exist on Databend: admitted from `admissions`, complex from
# `diagnoses` joined to the frozen `complex_diagnosis_list` (03_derived_tables.sql 3.3c).
# The Databend summary table was rebuilt on 2026-12-05 (stored flags verified equal to the derived ones
# on all 53,250 visits), so the default is now the stored columns. KSH_SUMMARY_FLAGS=0 falls back to
# the derive branch; delete that branch once nothing needs it.
_SUMMARY_HAS_FLAGS = os.environ.get("KSH_SUMMARY_FLAGS", "1").strip() == "1"


def _vb(filters: dict) -> str:
    """CTE list (no leading WITH) defining `vb`: one row per non-deleted visit in scope."""
    sf = _cw(filters, "s", date_col="visit_at")
    if _SUMMARY_HAS_FLAGS:
        adm_cte, adm_join = "", ""
        is_adm = "COALESCE(s.is_admitted, FALSE)"
        complex_cols = ("COALESCE(s.is_complex_visit, FALSE)             AS is_complex,\n"
                        "           COALESCE(s.has_by_design_dx, FALSE)             AS has_by_design_dx,")
    else:
        adm_cte = (f"adm AS (SELECT DISTINCT visit_key FROM {_V2}.admissions),\n"
                   f"cx AS (\n"
                   f"    SELECT d.visit_key,\n"
                   f"           COUNT_IF(l.list_role = 'complex')            > 0 AS is_complex_visit,\n"
                   f"           COUNT_IF(l.list_role = 'admitted_by_design') > 0 AS has_by_design_dx\n"
                   f"    FROM {_DX} d\n"
                   f"    JOIN {_V2}.complex_diagnosis_list l ON l.burden_group = d.burden_group\n"
                   f"    GROUP BY d.visit_key\n"
                   f"),\n")
        adm_join = ("LEFT JOIN adm a ON a.visit_key = s.visit_key\n"
                    "    LEFT JOIN cx  x ON x.visit_key = s.visit_key")
        is_adm = "(a.visit_key IS NOT NULL)"
        complex_cols = ("COALESCE(x.is_complex_visit, FALSE)             AS is_complex,\n"
                        "           COALESCE(x.has_by_design_dx, FALSE)             AS has_by_design_dx,")
    return f"""{adm_cte}dxf AS (
    SELECT visit_key,
        MAX(IFF(burden_group ILIKE '%oncol%' OR burden_group ILIKE '%cancer%', 1, 0))   AS onc,
        MAX(IFF(burden_group ILIKE '%maternal%' OR burden_group ILIKE '%obstet%'
             OR burden_group ILIKE '%mnch%' OR burden_group ILIKE '%perinatal%', 1, 0)) AS mat,
        MAX(IFF(burden_group ILIKE '%mental%' OR burden_group ILIKE '%psychiat%', 1, 0)) AS mh
    FROM {_DX} GROUP BY visit_key
),
cond AS (
    SELECT visit_key, burden_group AS condition
    FROM {_DX}
    WHERE burden_group IS NOT NULL
    QUALIFY ROW_NUMBER() OVER (PARTITION BY visit_key ORDER BY recorded_order) = 1
),
vb AS (
    SELECT s.visit_key, s.patient_key, s.source_schema, s.visit_at,
           DATE_TRUNC('month', s.visit_at)                 AS visit_month,
           DATE(s.visit_at)                                AS visit_date,
           COALESCE(s.diagnosis_count, 0)                  AS diagnosis_count,
           COALESCE(s.has_chronic_diagnosis, FALSE)        AS is_chronic,
           COALESCE(s.has_comorbidity, FALSE)              AS has_comorbidity,
           {complex_cols}
           v.age_years_at_visit, v.payment_mode, v.clinician,
           COALESCE(v.is_first_visit, FALSE)               AS is_first,
           p.sex                                           AS gender,
           IFF({is_adm}, 'Inpatient', 'Outpatient')        AS visit_type,
           IFF({is_adm}, 1, 0)                             AS is_ipd,
           CASE WHEN f.onc = 1 THEN 'Oncology'
                WHEN f.mat = 1 THEN 'Maternal'
                WHEN f.mh  = 1 THEN 'Mental Health'
                WHEN s.has_chronic_diagnosis THEN 'Chronic' END AS segment,
           c.condition
    FROM {_V2}.clinical_visit_summary s
    JOIN {_V2}.visits   v ON v.visit_key   = s.visit_key
    JOIN {_V2}.patients p ON p.patient_key = s.patient_key
    LEFT JOIN dxf  f ON f.visit_key = s.visit_key
    LEFT JOIN cond c ON c.visit_key = s.visit_key
    {adm_join}
    WHERE 1=1
      {sf}
)"""


_REV = f"""rev AS (
    SELECT visit_key, SUM(amount_billed) AS visit_revenue
    FROM {_V2}.invoice_lines
    WHERE deleted_at IS NULL AND NOT COALESCE(is_cancelled, FALSE)
      AND NOT COALESCE(is_suspect_amount, FALSE)
    GROUP BY visit_key
)"""


# ── Patient Acquisition ───────────────────────────────────────────────────────

def load_acquisition_overview(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema (acquisition KPIs)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
pv AS (SELECT patient_key, COUNT(*) AS n FROM vb GROUP BY patient_key)
SELECT
    COUNT(DISTINCT vb.patient_key)                                             AS total_patients,
    COUNT(DISTINCT IFF(vb.is_first,     vb.patient_key, NULL))                 AS new_patients,
    COUNT(DISTINCT IFF(NOT vb.is_first, vb.patient_key, NULL))                 AS returning_patients,
    COUNT(DISTINCT IFF(vb.is_chronic,   vb.patient_key, NULL))                 AS chronic_patients,
    COUNT(DISTINCT IFF(pv.n >= 2,       vb.patient_key, NULL))                 AS repeat_patients,
    ROUND(COUNT(vb.visit_key) * 1.0 / NULLIF(COUNT(DISTINCT vb.patient_key), 0), 1) AS avg_visits_per_patient,
    ROUND(COUNT(DISTINCT IFF(NOT vb.is_first, vb.patient_key, NULL)) * 100.0
          / NULLIF(COUNT(DISTINCT vb.patient_key), 0), 1)                      AS return_rate_pct
FROM vb JOIN pv ON pv.patient_key = vb.patient_key
"""
    return run_query(sql)


def load_age_gender(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per age_group x gender
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}
SELECT {_AGE5.format(c='age_years_at_visit')} AS age_group, gender,
       COUNT(DISTINCT patient_key) AS patient_count
FROM vb
WHERE age_years_at_visit IS NOT NULL AND UPPER(gender) IN ('F', 'M')
GROUP BY 1, 2
ORDER BY 1, 2
"""
    return run_query(sql)


def load_age_growth_index(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per age_group x visit month (growth index)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
monthly AS (
    SELECT {_AGE5.format(c='age_years_at_visit')} AS age_group, visit_month,
           COUNT(DISTINCT patient_key) AS patients
    FROM vb WHERE age_years_at_visit IS NOT NULL
    GROUP BY 1, 2
),
indexed AS (
    SELECT age_group, visit_month, patients,
           LAG(patients) OVER (PARTITION BY age_group ORDER BY visit_month) AS prior_patients
    FROM monthly
)
SELECT age_group, visit_month,
       ROUND(DIV0(patients * 100.0, NULLIF(prior_patients, 0)), 1) AS growth_index
FROM indexed
WHERE prior_patients IS NOT NULL
ORDER BY age_group, visit_month
"""
    return run_query(sql)


def load_condition_profile(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per condition x segment attributes
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}
SELECT condition,
       IFF(is_first, 'New', 'Returning')                AS visit_type,
       gender,
       visit_type                                       AS ip_op_flag,
       {_AGE5.format(c='age_years_at_visit')}           AS age_group,
       COUNT(DISTINCT patient_key)                      AS patient_count
FROM vb
WHERE condition IS NOT NULL AND age_years_at_visit IS NOT NULL
GROUP BY 1, 2, 3, 4, 5
ORDER BY condition, visit_type
"""
    return run_query(sql)


def load_rn_ratios(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per visit month x segment (new vs returning)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
filt AS (SELECT * FROM vb WHERE segment IS NOT NULL),
monthly_agg AS (
    SELECT visit_month, segment,
        COUNT(DISTINCT IFF(is_first,     patient_key, NULL)) AS new_patients,
        COUNT(DISTINCT IFF(NOT is_first, patient_key, NULL)) AS returning_patients
    FROM filt GROUP BY 1, 2
),
overall_agg AS (
    SELECT NULL::DATE AS visit_month, segment,
        COUNT(DISTINCT IFF(is_first,     patient_key, NULL)) AS new_patients,
        COUNT(DISTINCT IFF(NOT is_first, patient_key, NULL)) AS returning_patients
    FROM filt GROUP BY segment
)
SELECT visit_month, segment, new_patients, returning_patients,
       ROUND(DIV0(returning_patients, NULLIF(new_patients, 0)), 2) AS rn_ratio
FROM (SELECT * FROM overall_agg UNION ALL SELECT * FROM monthly_agg)
ORDER BY visit_month NULLS FIRST, segment
"""
    return run_query(sql)


def load_new_returning_trend(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per visit month
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}
SELECT visit_month,
       COUNT(DISTINCT IFF(is_first,     patient_key, NULL)) AS new_patients,
       COUNT(DISTINCT IFF(NOT is_first, patient_key, NULL)) AS returning_patients
FROM vb GROUP BY 1 ORDER BY 1
"""
    return run_query(sql)


def load_level4_benchmark(filters: dict, run_query) -> pd.DataFrame:
    """Facility new/returning patient mix vs Tenri (Level 4 proxy). Tenri is not loaded
    canonically yet, so the benchmark side reads the compat view."""
    sql = f"""
-- GRAIN: one row per patient_type (facility vs Tenri)
-- COST: reads the compat view over old STG tables (kept on purpose for the Tenri benchmark); retire when STAGING_V2 has it.
WITH {_vb(filters)},
facility AS (
    SELECT IFF(is_first, 'New', 'Returning') AS patient_type, COUNT(DISTINCT patient_key) AS patients
    FROM vb GROUP BY 1
),
facility_pct AS (
    SELECT patient_type, ROUND(patients * 100.0 / NULLIF(SUM(patients) OVER (), 0), 1) AS facility_pct
    FROM facility
),
tenri AS (
    SELECT v.patient,
           IFF(v.created_at = MIN(v.created_at) OVER (PARTITION BY v.patient), 'New', 'Returning') AS patient_type
    FROM {_V2}.STG_EVALUATION_VISITS v
    WHERE v.source_schema = 'tenri'
),
tenri_pct AS (
    SELECT patient_type,
           ROUND(COUNT(DISTINCT patient) * 100.0 / NULLIF(SUM(COUNT(DISTINCT patient)) OVER (), 0), 1) AS benchmark_pct
    FROM tenri GROUP BY patient_type
)
SELECT f.patient_type, f.facility_pct,
       COALESCE(t.benchmark_pct, 0) AS benchmark_pct,
       ROUND(f.facility_pct - COALESCE(t.benchmark_pct, 0), 1) AS gap_pp
FROM facility_pct f LEFT JOIN tenri_pct t ON f.patient_type = t.patient_type
ORDER BY f.patient_type
"""
    return run_query(sql)


def load_acquisition_segments(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x acquisition_segment x age_group
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
agg AS (
    SELECT source_schema, segment AS acquisition_segment,
           {_AGE5.format(c='age_years_at_visit')} AS age_group,
           COUNT(visit_key) AS total_visits,
           COUNT(DISTINCT IFF(is_first,     patient_key, NULL)) AS new_patients,
           COUNT(DISTINCT IFF(NOT is_first, patient_key, NULL)) AS returning_patients
    FROM vb WHERE segment IS NOT NULL
    GROUP BY 1, 2, 3
)
SELECT source_schema, acquisition_segment, age_group,
    1 AS is_retention_universe, total_visits, new_patients, returning_patients,
    ROUND(new_patients       * 100.0 / NULLIF(new_patients + returning_patients, 0), 1) AS new_pct,
    ROUND(returning_patients * 100.0 / NULLIF(new_patients + returning_patients, 0), 1) AS returning_pct,
    ROUND(DIV0(returning_patients, NULLIF(new_patients, 0)), 2) AS returning_per_new_ratio,
    CASE WHEN acquisition_segment IN ('Chronic','Oncology','Mental Health') THEN '>1.0'
         WHEN acquisition_segment = 'Maternal' THEN '>=1.0' END AS expected_ratio_direction,
    CASE WHEN DIV0(returning_patients, NULLIF(new_patients, 0)) >= 1.0 THEN 'AS_EXPECTED'
         ELSE 'CONCERN' END AS ratio_signal,
    ROUND(DIV0(returning_patients, NULLIF(new_patients, 0)) - 1.0, 2) AS divergence_from_threshold
FROM agg
ORDER BY acquisition_segment, age_group
"""
    return run_query(sql)


# ── Patient value (cv_*) ──────────────────────────────────────────────────────

def load_cv_overview(filters: dict, run_query) -> pd.DataFrame:
    return load_acquisition_overview(filters, run_query)


def load_cv_demographics(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per age_group x gender x payer attributes
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_REV}
SELECT {_AGE5.format(c='vb.age_years_at_visit')} AS age_group, vb.gender,
       CASE vb.payment_mode WHEN 'cash' THEN 'Cash' WHEN 'insurance' THEN 'Insurance'
            WHEN 'split' THEN 'Split' ELSE 'Unknown' END AS payer_type,
       IFF(vb.is_chronic, 1, 0) AS is_chronic,
       COUNT(DISTINCT vb.patient_key) AS patients,
       SUM(COALESCE(r.visit_revenue, 0)) AS revenue
FROM vb LEFT JOIN rev r ON r.visit_key = vb.visit_key
WHERE vb.age_years_at_visit IS NOT NULL AND UPPER(vb.gender) IN ('F','M')
GROUP BY 1, 2, 3, 4
ORDER BY 1, 2, 3
"""
    return run_query(sql)


def load_cv_cohort_growth(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per visit month x age_group
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}
SELECT visit_month, {_AGE5.format(c='age_years_at_visit')} AS age_group,
       COUNT(DISTINCT patient_key) AS patients
FROM vb WHERE age_years_at_visit IS NOT NULL
GROUP BY 1, 2 ORDER BY 1, 2
"""
    return run_query(sql)


def load_cv_new_returning_trend(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per visit month x patient_type
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_REV}
SELECT vb.visit_month, IFF(vb.is_first, 'New', 'Returning') AS patient_type,
       COUNT(DISTINCT vb.patient_key) AS patients,
       SUM(COALESCE(r.visit_revenue, 0)) AS revenue
FROM vb LEFT JOIN rev r ON r.visit_key = vb.visit_key
GROUP BY 1, 2 ORDER BY 1, 2
"""
    return run_query(sql)


# ── OPD → IPD conversion ──────────────────────────────────────────────────────

def load_opd_ipd_overall(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row (overall OPD to IPD rate)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
monthly AS (
    SELECT visit_month,
           COUNT(DISTINCT visit_key)                    AS total_visits,
           SUM(is_ipd)                                  AS ipd_visits,
           COUNT(DISTINCT clinician)                    AS clinician_count,
           ROUND(DIV0(SUM(is_ipd), COUNT(DISTINCT visit_key)) * 100, 2) AS conv_rate
    FROM vb GROUP BY 1
),
overall_stats AS (
    SELECT ROUND(DIV0(SUM(ipd_visits), SUM(total_visits)) * 100, 2) AS overall_rate,
           SUM(ipd_visits) AS total_ipd, COUNT(*) AS total_months,
           AVG(conv_rate) AS avg_conv,
           AVG(total_visits / NULLIF(clinician_count, 0)) AS avg_load
    FROM monthly
),
strain AS (
    SELECT COUNT(*) AS strain_months
    FROM monthly m CROSS JOIN overall_stats o
    WHERE m.total_visits / NULLIF(m.clinician_count, 0) > o.avg_load * 1.3
      AND m.conv_rate < o.avg_conv
),
universe AS (
    SELECT ROUND(DIV0(SUM(is_ipd), COUNT(DISTINCT visit_key)) * 100, 1) AS universe_rate
    FROM vb WHERE segment IS NOT NULL
)
SELECT o.overall_rate AS overall_rate_pct,
       u.universe_rate AS retention_universe_rate_pct,
       ROUND(u.universe_rate - o.overall_rate, 1) AS mix_gap_pp,
       o.total_ipd AS total_ipd_admissions,
       s.strain_months, o.total_months
FROM overall_stats o CROSS JOIN universe u CROSS JOIN strain s
"""
    return run_query(sql)


def load_opd_ipd_segments(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per segment
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}
SELECT segment,
       COUNT(DISTINCT visit_key) AS total_opd_visits,
       SUM(is_ipd)               AS ipd_admissions,
       ROUND(DIV0(SUM(is_ipd), COUNT(DISTINCT visit_key)) * 100, 2) AS conversion_rate_pct,
       CASE segment WHEN 'Chronic' THEN 8 WHEN 'Maternal' THEN 15 WHEN 'Oncology' THEN 15 ELSE 8 END  AS ref_lower,
       CASE segment WHEN 'Chronic' THEN 15 WHEN 'Maternal' THEN 25 WHEN 'Oncology' THEN 25 ELSE 15 END AS ref_upper
FROM vb WHERE segment IS NOT NULL
GROUP BY segment
ORDER BY CASE segment WHEN 'Chronic' THEN 1 WHEN 'Maternal' THEN 2 WHEN 'Oncology' THEN 3 ELSE 4 END
"""
    return run_query(sql)


def load_opd_ipd_monthly(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per visit month
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}
SELECT visit_month,
       ROUND(DIV0(SUM(is_ipd), COUNT(DISTINCT visit_key)) * 100, 2) AS overall_rate_pct,
       ROUND(DIV0(SUM(IFF(segment IS NOT NULL, is_ipd, 0)),
                  COUNT(DISTINCT IFF(segment IS NOT NULL, visit_key, NULL))) * 100, 2) AS retention_universe_rate_pct
FROM vb GROUP BY 1 ORDER BY 1
"""
    return run_query(sql)


def load_opd_ipd_monthly_counts(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per visit month (visits and admitted visits; complete-month flag from the data cutoff)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
-- A month is complete when its last day is on or before the latest visit date in scope.
WITH {_vb(filters)},
cut AS (SELECT MAX(visit_date) AS last_date FROM vb)
SELECT vb.visit_month,
       COUNT(DISTINCT vb.visit_key)                                  AS visits,
       SUM(vb.is_ipd)                                                AS admitted_visits,
       COUNT(DISTINCT IFF(vb.is_complex, vb.visit_key, NULL))        AS complex_visits,
       SUM(IFF(vb.is_complex, vb.is_ipd, 0))                         AS complex_admitted_visits,
       COUNT(DISTINCT IFF(vb.diagnosis_count > 0, vb.visit_key, NULL)) AS diagnosed_visits,
       LAST_DAY(vb.visit_month) <= c.last_date                       AS is_complete_month
FROM vb CROSS JOIN cut c
GROUP BY vb.visit_month, c.last_date
ORDER BY vb.visit_month
"""
    return run_query(sql)


def load_opd_ipd_benchmark(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per condition
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}
SELECT condition AS cleaned_diagnosis_name,
       COUNT(DISTINCT visit_key) AS total_opd_visits,
       SUM(is_ipd)               AS ipd_admissions,
       ROUND(DIV0(SUM(is_ipd), COUNT(DISTINCT visit_key)) * 100, 1) AS actual_rate_pct,
       8.0 AS ref_lower, 15.0 AS ref_upper
FROM vb WHERE condition IS NOT NULL
GROUP BY condition
HAVING COUNT(DISTINCT visit_key) >= 50
ORDER BY actual_rate_pct DESC
"""
    return run_query(sql)


def load_opd_ipd_comorbidity(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per patient_group (and overall)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
g AS (
    SELECT visit_key, visit_month, is_ipd,
           CASE WHEN has_comorbidity THEN 'Chronic comorbid'
                WHEN diagnosis_count >= 2 THEN 'Comorbid'
                ELSE 'Single diagnosis' END AS patient_group
    FROM vb
)
SELECT visit_month, patient_group,
       COUNT(DISTINCT visit_key) AS total_opd_visits, SUM(is_ipd) AS ipd_admissions,
       ROUND(DIV0(SUM(is_ipd), COUNT(DISTINCT visit_key)) * 100, 2) AS conversion_rate_pct
FROM g GROUP BY 1, 2
UNION ALL
SELECT NULL::DATE, patient_group,
       COUNT(DISTINCT visit_key), SUM(is_ipd),
       ROUND(DIV0(SUM(is_ipd), COUNT(DISTINCT visit_key)) * 100, 2)
FROM g GROUP BY patient_group
ORDER BY visit_month NULLS FIRST, patient_group
"""
    return run_query(sql)


def load_opd_ipd_age_conversion(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per age_group
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}
SELECT {_AGE_OI.format(c='age_years_at_visit')} AS age_group,
       COUNT(DISTINCT visit_key) AS total_chronic_visits,
       SUM(is_ipd)               AS ipd_admissions,
       ROUND(DIV0(SUM(is_ipd), COUNT(DISTINCT visit_key)) * 100, 1) AS conversion_rate_pct
FROM vb
WHERE is_chronic AND age_years_at_visit IS NOT NULL
GROUP BY 1
HAVING COUNT(DISTINCT visit_key) >= 10
ORDER BY conversion_rate_pct ASC
"""
    return run_query(sql)


def load_opd_ipd_escalation(filters: dict, run_query) -> pd.DataFrame:
    """OPD visit (not admitted) followed by an admission of the same patient within 72h."""
    sf = _cw(filters, "s", date_col="visit_at")
    sql = f"""
-- GRAIN: one row per age_group (72h escalation OPD to IPD)
-- COST: canonical (clinical_visit_summary + admissions). Self-join on patient_key within 72h; strict admitted_at > visit_at is intentional (excludes earlier admissions).
WITH opd AS (
    SELECT s.visit_key, s.patient_key, s.source_schema, s.visit_at, v.age_years_at_visit
    FROM {_V2}.clinical_visit_summary s
    JOIN {_V2}.visits v ON v.visit_key = s.visit_key
    WHERE s.visit_key NOT IN (SELECT visit_key FROM {_V2}.admissions)
      {sf}
),
esc AS (
    SELECT DISTINCT o.visit_key AS opd_visit_key, a.visit_key AS adm_visit_key,
           {_AGE_OI.format(c='o.age_years_at_visit')} AS age_group
    FROM opd o
    JOIN {_V2}.admissions a
      ON a.patient_key = o.patient_key AND a.source_schema = o.source_schema
     AND a.admitted_at > o.visit_at
     AND DATEDIFF('hour', o.visit_at, a.admitted_at) <= 72
),
adm_dx AS (
    SELECT visit_key, COALESCE(icd10_name, burden_group) AS classified_dx, burden_group
    FROM {_DX}
    QUALIFY ROW_NUMBER() OVER (PARTITION BY visit_key ORDER BY recorded_order) = 1
),
tagged AS (
    SELECT e.*, d.classified_dx, d.burden_group AS disease_burden_group
    FROM esc e LEFT JOIN adm_dx d ON d.visit_key = e.adm_visit_key
),
top_dx AS (SELECT classified_dx FROM tagged WHERE classified_dx IS NOT NULL GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1),
top_bg AS (SELECT disease_burden_group FROM tagged WHERE disease_burden_group IS NOT NULL GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1),
totals AS (SELECT COUNT(DISTINCT opd_visit_key) AS total_72h FROM tagged),
all_opd AS (SELECT COUNT(*) AS n FROM opd)
SELECT t.age_group,
       COUNT(DISTINCT t.opd_visit_key)                    AS total_escalations,
       tt.total_72h                                       AS total_72h_escalations,
       ROUND(DIV0(tt.total_72h, ao.n) * 100, 2)           AS escalation_rate_pct,
       (SELECT classified_dx FROM top_dx)                 AS top_classified_diagnosis,
       (SELECT disease_burden_group FROM top_bg)          AS top_disease_burden_group
FROM tagged t CROSS JOIN totals tt CROSS JOIN all_opd ao
GROUP BY t.age_group, tt.total_72h, ao.n
ORDER BY total_escalations DESC
"""
    return run_query(sql)


def load_opd_ipd_workload_triangle(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per visit month
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
monthly AS (
    SELECT visit_month,
           COUNT(DISTINCT visit_key) AS total_visits,
           COUNT(DISTINCT clinician) AS clinician_count,
           ROUND(DIV0(SUM(is_ipd), COUNT(DISTINCT visit_key)) * 100, 2) AS conversion_rate_pct
    FROM vb WHERE clinician IS NOT NULL AND TRIM(clinician) <> ''
    GROUP BY 1
),
stats AS (
    SELECT AVG(conversion_rate_pct) AS avg_conv,
           AVG(total_visits / NULLIF(clinician_count, 0)) AS avg_load
    FROM monthly
)
SELECT m.visit_month, m.conversion_rate_pct,
       ROUND(m.total_visits / NULLIF(m.clinician_count, 0), 1) AS avg_visits_per_clinician,
       CASE WHEN m.total_visits / NULLIF(m.clinician_count, 0) > s.avg_load * 1.3
                 AND m.conversion_rate_pct < s.avg_conv THEN 'HIGH_STRAIN'
            WHEN m.total_visits / NULLIF(m.clinician_count, 0) > s.avg_load * 1.3 THEN 'CAPACITY_GAP'
            ELSE 'AS_EXPECTED' END AS strain_signal
FROM monthly m CROSS JOIN stats s
ORDER BY m.visit_month
"""
    return run_query(sql)


# ══════════════════════════════════════════════════════════════════════════════
# NATIVE CANONICAL — DISEASE BURDEN
# Built on coded diagnoses (diagnoses.burden_group / disease_group / is_chronic /
# icd10_code). Chronic and NCD = list-driven is_chronic. Blood sugar is converted
# to mg/dL using blood_sugar_unit before comparing (elevated >= 200 mg/dL).
# ══════════════════════════════════════════════════════════════════════════════

_AGE5D = _AGE5.replace("-", "–")

_VT = f"""vt AS (
    SELECT visit_key, MAX(bp_systolic) AS sys, MAX(bp_diastolic) AS dia,
           MAX(IFF(COALESCE(blood_sugar_unit, '') ILIKE '%mmol%', blood_sugar * 18, blood_sugar)) AS sugar,
           MAX(temperature) AS temp
    FROM {_V2}.vitals GROUP BY visit_key
)"""

_ELEV = "(vt.sys >= 140 OR vt.dia >= 90 OR vt.sugar >= 200)"

_HTN = "ARRAY_CONTAINS(TO_VARIANT('htn'), d.reporting_groups)"


def _pay(a: str = "vb") -> str:
    return (f"CASE {a}.payment_mode WHEN 'cash' THEN 'Cash' WHEN 'insurance' THEN 'Insurance' "
            f"WHEN 'split' THEN 'Split' ELSE 'Unknown' END")


def _nodate(filters: dict) -> dict:
    return {k: v for k, v in filters.items() if k not in ("date_from", "date_to")}


def _dlbl(a: str = "d") -> str:
    return f"""CASE
        WHEN ARRAY_CONTAINS(TO_VARIANT('tb'), {a}.reporting_groups) THEN 'TB'
        WHEN ARRAY_CONTAINS(TO_VARIANT('malaria_dl'), {a}.reporting_groups) THEN 'Malaria'
        WHEN ARRAY_CONTAINS(TO_VARIANT('urti_dl'), {a}.reporting_groups) THEN 'URTI'
        WHEN ARRAY_CONTAINS(TO_VARIANT('typhoid_dl'), {a}.reporting_groups) THEN 'Typhoid'
        WHEN ARRAY_CONTAINS(TO_VARIANT('enteric_gi'), {a}.reporting_groups) THEN 'Enteric / GI'
        WHEN ARRAY_CONTAINS(TO_VARIANT('hiv'), {a}.reporting_groups) THEN 'HIV'
    END"""


# `dl`: one row per visit that carries a tracked communicable disease (needs `vb` defined first)
_DL = f"""dl0 AS (
    SELECT visit_key, lbl FROM (SELECT d.visit_key, {_dlbl('d')} AS lbl, d.recorded_order FROM {_DX} d)
    WHERE lbl IS NOT NULL
    QUALIFY ROW_NUMBER() OVER (PARTITION BY visit_key ORDER BY recorded_order) = 1
),
dl AS (
    SELECT vb.*, dl0.lbl AS disease_label FROM vb JOIN dl0 ON dl0.visit_key = vb.visit_key
)"""


def load_ncd_kpis(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row (NCD patient KPIs)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_VT},
ncd AS (SELECT DISTINCT vb.patient_key FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key WHERE d.is_chronic),
multi AS (
    SELECT vb.patient_key, COUNT(DISTINCT d.burden_group) AS n
    FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
    WHERE d.is_chronic AND d.burden_group IS NOT NULL GROUP BY vb.patient_key
),
htn_bp AS (
    SELECT vb.patient_key, AVG(vt.sys) AS s, AVG(vt.dia) AS dd
    FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
    JOIN vt ON vt.visit_key = vb.visit_key
    WHERE {_HTN} AND vt.sys IS NOT NULL GROUP BY vb.patient_key
),
und AS (
    SELECT vb.patient_key FROM vb JOIN vt ON vt.visit_key = vb.visit_key
    WHERE {_ELEV}
      AND vb.patient_key NOT IN (SELECT patient_key FROM ncd WHERE patient_key IS NOT NULL)
    GROUP BY vb.patient_key HAVING COUNT(DISTINCT vb.visit_key) >= 2
)
SELECT (SELECT COUNT(*) FROM ncd) AS ncd_patients,
       ROUND(DIV0((SELECT COUNT(*) FROM multi WHERE n >= 2), (SELECT COUNT(*) FROM ncd)) * 100, 1) AS comorbidity_rate_pct,
       ROUND(DIV0((SELECT COUNT(*) FROM htn_bp WHERE s < 140 AND dd < 90),
                  NULLIF((SELECT COUNT(*) FROM htn_bp), 0)) * 100, 1) AS controlled_htn_pct,
       (SELECT COUNT(*) FROM und) AS undetected_ncd_patients
"""
    return run_query(sql)


def load_ncd_followup_patients(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per NCD patient with >=2 visits
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_VT},
ev AS (
    SELECT vb.*, vt.sys, vt.sugar
    FROM vb JOIN vt ON vt.visit_key = vb.visit_key
    WHERE {_ELEV} AND vb.diagnosis_count > 0
      AND vb.visit_key NOT IN (SELECT visit_key FROM {_DX}
                               WHERE ARRAY_CONTAINS(TO_VARIANT('non_ncd_dx'), reporting_groups))
),
pat AS (
    SELECT patient_key, MAX(source_schema) AS ss,
           COUNT(DISTINCT visit_key) AS flagged_visits,
           MIN(visit_date) AS first_flagged_visit, MAX(visit_date) AS last_flagged_visit,
           MAX(sys) AS max_bp_systolic, MAX(sugar) AS max_blood_sugar,
           MAX_BY(age_years_at_visit, visit_at) AS age, MAX_BY(gender, visit_at) AS gender,
           MAX_BY(payment_mode, visit_at) AS payment_mode
    FROM ev GROUP BY patient_key HAVING COUNT(DISTINCT visit_key) >= 2
),
ncd AS (SELECT DISTINCT patient_key FROM {_DX} WHERE is_chronic AND patient_key IS NOT NULL)
SELECT p.patient_key AS patient, COALESCE(p.gender, 'Unknown') AS gender,
       {_AGE5.format(c='p.age')} AS age_group,
       {_pay('p')} AS payment_mode,
       p.flagged_visits, p.first_flagged_visit, p.last_flagged_visit,
       p.max_bp_systolic, p.max_blood_sugar,
       DATEDIFF('day', p.last_flagged_visit, f.data_cutoff_at) AS days_since_last_flagged
FROM pat p JOIN {_V2}.source_freshness f ON f.source_schema = p.ss
WHERE p.patient_key NOT IN (SELECT patient_key FROM ncd)
ORDER BY p.flagged_visits DESC, p.max_bp_systolic DESC
"""
    return run_query(sql)


def load_ncd_no_action_signals(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per age_group x gender x signal
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_VT},
inv AS (SELECT DISTINCT visit_key FROM {_V2}.investigations WHERE visit_key IS NOT NULL),
na AS (
    SELECT vb.*, vt.sys, COALESCE(s.note_count, 0) > 0 AS seen
    FROM vb JOIN vt ON vt.visit_key = vb.visit_key
    JOIN {_V2}.clinical_visit_summary s ON s.visit_key = vb.visit_key
    WHERE {_ELEV} AND vb.diagnosis_count = 0
      AND vb.visit_key NOT IN (SELECT visit_key FROM inv)
      AND vb.gender IS NOT NULL AND vb.age_years_at_visit IS NOT NULL
),
ps AS (
    SELECT patient_key, MAX_BY(gender, visit_at) AS gender, MAX_BY(age_years_at_visit, visit_at) AS age,
           MAX_BY(payment_mode, visit_at) AS payment_mode,
           COUNT(DISTINCT visit_key) AS n_visits, MAX(sys) AS max_bp, MIN(sys) AS min_bp,
           BOOLOR_AGG(seen) AS ever_seen
    FROM na GROUP BY patient_key
)
SELECT {_AGE5.format(c='age')} AS age_group, gender,
       {_pay('ps')} AS payment_mode,
       COUNT(*) AS patients, SUM(n_visits) AS total_no_action_visits,
       COUNT_IF(n_visits > 1) AS repeat_no_action_patients,
       COUNT_IF(max_bp > min_bp) AS escalating_bp_patients,
       COUNT_IF(NOT ever_seen) AS never_seen_doctor
FROM ps GROUP BY 1, 2, 3 ORDER BY patients DESC
"""
    return run_query(sql)


def load_ncd_complexity_distribution(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per NCD-count bucket
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
pn AS (
    SELECT vb.patient_key, COUNT(DISTINCT d.burden_group) AS distinct_ncds
    FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
    WHERE d.is_chronic AND d.burden_group IS NOT NULL GROUP BY vb.patient_key
)
SELECT CASE WHEN distinct_ncds = 1 THEN '1 NCD' WHEN distinct_ncds = 2 THEN '2 NCDs'
            WHEN distinct_ncds = 3 THEN '3 NCDs' ELSE '4+ NCDs (Complex)' END AS ncd_complexity,
       distinct_ncds,
       COUNT(*) AS patient_count,
       ROUND(DIV0(COUNT(*) * 100, SUM(COUNT(*)) OVER ()), 1) AS pct_of_ncd_patients
FROM pn GROUP BY 1, 2 ORDER BY distinct_ncds
"""
    return run_query(sql)


def load_chronic_comorbidity_pairs(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per consecutive condition pair
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
pc AS (
    SELECT vb.patient_key, d.burden_group AS condition, MIN(vb.visit_at) AS first_seen
    FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
    WHERE d.is_chronic AND d.burden_group IS NOT NULL
    GROUP BY 1, 2
),
rc AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY patient_key ORDER BY first_seen, condition) AS rk FROM pc),
pairs AS (
    SELECT a.patient_key, a.condition AS c1, b.condition AS c2,
           DATEDIFF('day', a.first_seen, b.first_seen) AS days_between
    FROM rc a JOIN rc b ON a.patient_key = b.patient_key AND b.rk = a.rk + 1
    WHERE a.condition <> b.condition
)
SELECT c1 || ' → ' || c2 AS condition_pair, COUNT(DISTINCT patient_key) AS patient_count,
       ROUND(AVG(days_between), 0) AS avg_days_between_diagnoses
FROM pairs GROUP BY 1 HAVING COUNT(DISTINCT patient_key) >= 3
ORDER BY patient_count DESC LIMIT 10
"""
    return run_query(sql)


def load_htn_uncontrolled_profile(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per BP status x demographic attributes
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_VT},
htn AS (SELECT DISTINCT vb.patient_key FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key WHERE {_HTN}),
bp AS (
    SELECT vb.patient_key, AVG(vt.sys) AS avg_sys, AVG(vt.dia) AS avg_dia
    FROM vb JOIN vt ON vt.visit_key = vb.visit_key
    WHERE vb.patient_key IN (SELECT patient_key FROM htn) GROUP BY vb.patient_key
),
demo AS (
    SELECT vb.patient_key, MAX_BY(vb.age_years_at_visit, vb.visit_at) AS age,
           MAX_BY(vb.gender, vb.visit_at) AS gender, MAX_BY(vb.payment_mode, vb.visit_at) AS payment_mode,
           COUNT(DISTINCT vb.visit_key) AS visit_count
    FROM vb WHERE vb.patient_key IN (SELECT patient_key FROM htn) GROUP BY vb.patient_key
),
cc AS (
    SELECT vb.patient_key, GREATEST(COUNT(DISTINCT d.burden_group) - 1, 0) AS other_ncd_count
    FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
    WHERE d.is_chronic AND d.burden_group IS NOT NULL
      AND vb.patient_key IN (SELECT patient_key FROM htn) GROUP BY vb.patient_key
),
rxp AS (
    SELECT DISTINCT vb.patient_key, 1 AS on_rx
    FROM vb JOIN {_V2}.prescriptions p ON p.visit_key = vb.visit_key
    WHERE NOT COALESCE(p.is_stopped, FALSE) AND NOT COALESCE(p.is_cancelled, FALSE)
      AND p.drug_name ILIKE ANY ('%amlodipine%','%nifedipine%','%atenolol%','%metoprolol%','%lisinopril%',
          '%enalapril%','%losartan%','%valsartan%','%hydrochlorothiazide%','%furosemide%','%spironolactone%',
          '%bisoprolol%','%carvedilol%','%ramipril%','%captopril%')
      AND vb.patient_key IN (SELECT patient_key FROM htn)
),
invc AS (
    SELECT vb.patient_key, COUNT(*) AS n
    FROM vb JOIN {_V2}.investigations i ON i.visit_key = vb.visit_key
    WHERE NOT COALESCE(i.is_cancelled, FALSE) AND vb.patient_key IN (SELECT patient_key FROM htn)
    GROUP BY vb.patient_key
)
SELECT CASE WHEN bp.avg_sys IS NULL THEN 'No BP Recorded'
            WHEN bp.avg_sys < 140 AND bp.avg_dia < 90 THEN 'Controlled' ELSE 'Uncontrolled' END AS htn_status,
       CASE WHEN dm.age IS NULL THEN 'Unknown' WHEN dm.age < 35 THEN 'Under 35' WHEN dm.age < 50 THEN '35-49'
            WHEN dm.age < 65 THEN '50-64' ELSE '65+' END AS age_group,
       COALESCE(UPPER(dm.gender), 'Unknown') AS gender,
       CASE dm.payment_mode WHEN 'cash' THEN 'Cash' WHEN 'insurance' THEN 'Insurance'
            WHEN 'split' THEN 'Split' ELSE 'Unknown' END AS payer,
       CASE WHEN COALESCE(cc.other_ncd_count, 0) = 0 THEN 'HTN Only'
            WHEN cc.other_ncd_count = 1 THEN '1 Other NCD' ELSE '2+ Other NCDs' END AS comorbidity_group,
       COALESCE(rxp.on_rx, 0) AS on_antihypertensive,
       COUNT(DISTINCT htn.patient_key) AS patient_count,
       ROUND(AVG(COALESCE(invc.n, 0)), 1) AS avg_investigations,
       ROUND(AVG(dm.visit_count), 1) AS avg_visits,
       ROUND(AVG(bp.avg_sys), 0) AS avg_systolic
FROM htn
LEFT JOIN bp   ON bp.patient_key   = htn.patient_key
LEFT JOIN demo dm ON dm.patient_key = htn.patient_key
LEFT JOIN cc   ON cc.patient_key   = htn.patient_key
LEFT JOIN rxp  ON rxp.patient_key  = htn.patient_key
LEFT JOIN invc ON invc.patient_key = htn.patient_key
GROUP BY 1, 2, 3, 4, 5, 6
ORDER BY patient_count DESC
"""
    return run_query(sql)


def load_htn_visit_gap(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per bp_status
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_VT},
htn AS (SELECT DISTINCT vb.patient_key FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key WHERE {_HTN}),
vbp AS (
    SELECT vb.patient_key, vb.visit_at, vb.clinician AS doctor_id,
           IFF(AVG(vt.sys) OVER (PARTITION BY vb.patient_key) < 140, 'Controlled', 'Uncontrolled') AS bp_status
    FROM vb JOIN vt ON vt.visit_key = vb.visit_key
    WHERE vt.sys IS NOT NULL AND vb.patient_key IN (SELECT patient_key FROM htn)
),
gaps AS (
    SELECT patient_key, bp_status, doctor_id, visit_at,
           DATEDIFF('day', visit_at, LEAD(visit_at) OVER (PARTITION BY patient_key ORDER BY visit_at)) AS gap_days
    FROM vbp
),
ps AS (
    SELECT patient_key, bp_status, COUNT(DISTINCT visit_at) AS total_visits,
           COUNT(DISTINCT doctor_id) AS unique_doctors, AVG(gap_days) AS avg_gap_days
    FROM gaps WHERE gap_days IS NOT NULL GROUP BY patient_key, bp_status
)
SELECT bp_status, COUNT(DISTINCT patient_key) AS patient_count,
       ROUND(MEDIAN(total_visits), 1) AS median_visits,
       ROUND(MEDIAN(unique_doctors), 1) AS median_unique_doctors,
       ROUND(MEDIAN(avg_gap_days), 0) AS median_gap_days
FROM ps GROUP BY bp_status ORDER BY bp_status
"""
    return run_query(sql)


_MAT_AGE = """CASE WHEN {c} IS NULL THEN 'Unknown' WHEN {c} < 18 THEN 'Adolescent (<18)'
         WHEN {c} < 25 THEN 'Youth (18-24)' WHEN {c} < 35 THEN 'Young Adult (25-34)'
         WHEN {c} < 45 THEN 'Adult (35-44)' ELSE 'Senior (45+)' END"""


def load_maternal_caseload(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per maternal_care_type x age_group
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
cls AS (
    SELECT d.visit_key,
        CASE
            WHEN d.icd10_code LIKE ANY ('O8%','JB2%') THEN 1
            WHEN d.icd10_code LIKE ANY ('O6%','O7%','JB0%','JB1%') THEN 2
            WHEN d.icd10_code LIKE ANY ('O00%','O01%','O02%','O03%','O04%','O08%','JA04') THEN 3
            WHEN d.icd10_code LIKE ANY ('O10%','O11%','O12%','O13%','O14%','O15%','O16%','O30%','O32%','O34%','O36%',
                                        'O44%','O45%','O46%','O47%','O48%','JA2%','JA4%') THEN 4
            WHEN d.icd10_code LIKE ANY ('O09%','Z35%') THEN 5
            WHEN d.icd10_code LIKE ANY ('O20%','O21%','O22%','O23%','O24%','O25%','O26%','O27%','O28%','O29%','O31%',
                                        'O33%','O35%','O37%','O40%','O41%','O42%','O43%','JA6%') THEN 6
            WHEN d.icd10_code LIKE ANY ('Z34%','Z36%') THEN 7
            WHEN d.icd10_code LIKE ANY ('Z39%','JB3%') THEN 8
            WHEN ARRAY_CONTAINS(TO_VARIANT('mnch_maternal'), d.reporting_groups) THEN 9
        END AS pr
    FROM {_DX} d
),
vc AS (SELECT visit_key, MIN(pr) AS pr FROM cls WHERE pr IS NOT NULL GROUP BY visit_key),
mv AS (
    SELECT vb.patient_key, vb.visit_key,
           {_MAT_AGE.format(c='vb.age_years_at_visit')} AS age_group,
           DECODE(vc.pr, 1,'Delivery', 2,'Intrapartum', 3,'Pregnancy Loss / Ectopic', 4,'High Risk Condition',
                  5,'ANC - High Risk', 6,'Obstetric Complication', 7,'ANC - Routine', 8,'Postnatal',
                  9,'Maternal - Other') AS maternal_care_type
    FROM vb JOIN vc ON vc.visit_key = vb.visit_key
),
summary AS (
    SELECT maternal_care_type, age_group, COUNT(DISTINCT patient_key) AS unique_patients,
           COUNT(DISTINCT visit_key) AS total_visits
    FROM mv GROUP BY 1, 2
),
totals AS (SELECT maternal_care_type, SUM(unique_patients) AS care_type_total FROM summary GROUP BY 1)
SELECT s.maternal_care_type, s.age_group, s.unique_patients, s.total_visits, t.care_type_total
FROM summary s JOIN totals t ON s.maternal_care_type = t.maternal_care_type
ORDER BY t.care_type_total DESC, s.maternal_care_type, s.unique_patients DESC
"""
    return run_query(sql)


def load_pregnancy_loss_detail(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per diagnosis name x attribute
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}
SELECT COALESCE(d.icd10_name, 'Unspecified pregnancy loss') AS diagnosis_name,
       {_MAT_AGE.format(c='vb.age_years_at_visit')} AS age_group,
       COUNT(DISTINCT vb.patient_key) AS unique_patients,
       COUNT(DISTINCT vb.visit_key)   AS total_visits
FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
WHERE d.icd10_code LIKE ANY ('O00%','O01%','O02%','O03%','O04%','O08%')
GROUP BY 1, 2 ORDER BY unique_patients DESC
"""
    return run_query(sql)


def load_pregnancy_comorbidities(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per comorbidity condition_group
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
preg AS (
    SELECT DISTINCT vb.patient_key FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
    WHERE d.icd10_code LIKE ANY ('Z34%','Z35%')
)
SELECT COALESCE(NULLIF(TRIM(d.disease_group), ''), 'Unclassified') AS condition_group,
       COUNT(DISTINCT vb.patient_key) AS patient_count, COUNT(*) AS occurrence_count
FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
WHERE vb.patient_key IN (SELECT patient_key FROM preg)
  AND d.icd10_code NOT LIKE ALL ('Z34%','Z35%','Z36%','Z39%')
  AND d.disease_group IS NOT NULL AND TRIM(d.disease_group) <> ''
GROUP BY 1 HAVING COUNT(DISTINCT vb.patient_key) >= 2
ORDER BY patient_count DESC LIMIT 20
"""
    return run_query(sql)


def load_anc_funnel(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row (ANC visit funnel counts)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
av AS (
    SELECT DISTINCT vb.patient_key, vb.visit_key, vb.visit_at
    FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key WHERE d.icd10_code LIKE 'Z34%'
),
anc AS (SELECT patient_key, ROW_NUMBER() OVER (PARTITION BY patient_key ORDER BY visit_at) AS anc_seq FROM av)
SELECT COUNT(DISTINCT IFF(anc_seq >= 1, patient_key, NULL)) AS anc1,
       COUNT(DISTINCT IFF(anc_seq >= 2, patient_key, NULL)) AS anc2,
       COUNT(DISTINCT IFF(anc_seq >= 3, patient_key, NULL)) AS anc3,
       COUNT(DISTINCT IFF(anc_seq >= 4, patient_key, NULL)) AS anc4,
       ROUND(DIV0(COUNT(DISTINCT IFF(anc_seq >= 4, patient_key, NULL)),
                  COUNT(DISTINCT IFF(anc_seq >= 1, patient_key, NULL))) * 100, 1) AS anc4_completion_pct
FROM anc
"""
    return run_query(sql)


def load_high_risk_anc_dropout(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per dropout quarter
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
av AS (
    SELECT DISTINCT vb.patient_key, vb.visit_key, vb.visit_at, vb.age_years_at_visit
    FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
    WHERE d.icd10_code LIKE ANY ('Z34%','Z35%','Z36%','O09%')
),
hr AS (SELECT DISTINCT patient_key FROM av WHERE age_years_at_visit >= 35),
pj AS (
    SELECT av.patient_key, COUNT(DISTINCT av.visit_key) AS anc_visits_completed,
           DATE_TRUNC('quarter', MAX(av.visit_at)) AS dropout_quarter
    FROM av WHERE av.patient_key IN (SELECT patient_key FROM hr)
    GROUP BY av.patient_key HAVING COUNT(DISTINCT av.visit_key) < 4
)
SELECT YEAR(dropout_quarter)::VARCHAR || ' Q' || QUARTER(dropout_quarter)::VARCHAR AS quarter,
       COUNT(DISTINCT patient_key) AS patients_dropped_out,
       ROUND(AVG(anc_visits_completed), 1) AS avg_visits_before_dropout
FROM pj GROUP BY dropout_quarter ORDER BY dropout_quarter
"""
    return run_query(sql)


def load_paediatric_urti_transition(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per age_group
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
pv AS (
    SELECT DISTINCT vb.patient_key, vb.visit_key, vb.visit_date,
           CASE WHEN vb.age_years_at_visit < 5 THEN 'Under 5' WHEN vb.age_years_at_visit < 12 THEN '5-11'
                ELSE '12-17' END AS age_group
    FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
    WHERE vb.age_years_at_visit < 18 AND ARRAY_CONTAINS(TO_VARIANT('urti_acute'), d.reporting_groups)
),
tc AS (
    SELECT patient_key, age_group, COUNT(DISTINCT visit_key) AS n,
           DATEDIFF('day', MIN(visit_date), MAX(visit_date)) AS days_span
    FROM pv GROUP BY patient_key, age_group HAVING COUNT(DISTINCT visit_key) >= 3
)
SELECT age_group, COUNT(DISTINCT patient_key) AS patients, ROUND(AVG(n), 1) AS avg_visits,
       ROUND(AVG(days_span), 0) AS avg_days_span
FROM tc GROUP BY age_group ORDER BY patients DESC
"""
    return run_query(sql)


def load_paediatric_resp_first_presentation(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per quarter x visit_type
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
pr AS (
    SELECT vb.patient_key, vb.visit_key, vb.visit_at, DATE_TRUNC('quarter', vb.visit_at) AS quarter,
           IFF(MAX(IFF(ARRAY_CONTAINS(TO_VARIANT('resp_chronic'), d.reporting_groups), 1, 0)) = 1,
               'Chronic Respiratory', 'Acute URTI') AS visit_type
    FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
    WHERE vb.age_years_at_visit < 18
      AND (ARRAY_CONTAINS(TO_VARIANT('urti'), d.reporting_groups) OR ARRAY_CONTAINS(TO_VARIANT('resp_chronic'), d.reporting_groups))
    GROUP BY vb.patient_key, vb.visit_key, vb.visit_at
),
rk AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY patient_key ORDER BY visit_at) AS visit_rank FROM pr)
SELECT quarter, visit_type, COUNT(DISTINCT patient_key) AS patients, COUNT(DISTINCT visit_key) AS visits
FROM rk WHERE visit_rank = 1 GROUP BY 1, 2 ORDER BY 1, 2
"""
    return run_query(sql)


def load_disease_kpi_snapshot(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per disease_label
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_DL}
SELECT disease_label, COUNT(DISTINCT patient_key) AS patient_count, COUNT(DISTINCT visit_key) AS visit_count,
       SUM(is_ipd) AS admitted_count,
       ROUND(DIV0(SUM(is_ipd), COUNT(DISTINCT visit_key)) * 100, 1) AS admission_rate_pct
FROM dl GROUP BY 1 ORDER BY visit_count DESC
"""
    return run_query(sql)


def load_disease_monthly_trend(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per visit month x disease_label
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_DL}
SELECT visit_month, disease_label, COUNT(DISTINCT visit_key) AS visit_count,
       COUNT(DISTINCT patient_key) AS patient_count
FROM dl GROUP BY 1, 2 ORDER BY 1, 2
"""
    return run_query(sql)


def load_tb_hiv_coinfection(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row (TB / HIV co-infection counts)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_VT},
tb  AS (SELECT DISTINCT vb.patient_key FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
        WHERE ARRAY_CONTAINS(TO_VARIANT('tb'), d.reporting_groups)),
hiv AS (SELECT DISTINCT vb.patient_key FROM vb JOIN {_DX} d ON d.visit_key = vb.visit_key
        WHERE ARRAY_CONTAINS(TO_VARIANT('hiv'), d.reporting_groups)),
hivtest AS (
    SELECT DISTINCT vb.patient_key FROM vb JOIN {_V2}.investigations i ON i.visit_key = vb.visit_key
    WHERE vb.patient_key IN (SELECT patient_key FROM tb)
      AND (i.investigation_type ILIKE ANY ('%HIV%','%retrovir%','%CD4%','%viral load%')
           OR i.procedure_name ILIKE ANY ('%HIV%','%retrovir%','%CD4%','%viral load%'))
),
fever AS (
    SELECT DISTINCT vb.patient_key FROM vb JOIN vt ON vt.visit_key = vb.visit_key
    WHERE vb.patient_key IN (SELECT patient_key FROM tb) AND vt.temp > 37.5
)
SELECT (SELECT COUNT(*) FROM tb) AS tb_patients, (SELECT COUNT(*) FROM hiv) AS hiv_patients,
       (SELECT COUNT(*) FROM tb WHERE patient_key IN (SELECT patient_key FROM hiv)) AS tb_hiv_coinfected,
       (SELECT COUNT(*) FROM hivtest) AS tb_with_hiv_test, (SELECT COUNT(*) FROM fever) AS tb_with_fever,
       ROUND(DIV0((SELECT COUNT(*) FROM tb WHERE patient_key IN (SELECT patient_key FROM hiv)), (SELECT COUNT(*) FROM tb)) * 100, 1) AS coinfection_rate_pct,
       ROUND(DIV0((SELECT COUNT(*) FROM hivtest), (SELECT COUNT(*) FROM tb)) * 100, 1) AS hiv_test_coverage_pct
"""
    return run_query(sql)


def load_malaria_lab_accuracy(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row (malaria visits vs lab confirmation)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_DL},
mv AS (SELECT visit_key FROM dl WHERE disease_label = 'Malaria'),
mt AS (
    SELECT i.visit_key, IFF(MAX(IFF(i.resulted_at IS NOT NULL, 1, 0)) = 1, 'Resulted', 'Ordered Only') AS test_status
    FROM {_V2}.investigations i JOIN mv ON mv.visit_key = i.visit_key
    WHERE NOT COALESCE(i.is_cancelled, FALSE)
      AND (i.investigation_type ILIKE ANY ('%malaria%','%RDT%','%parasit%','%blood film%','%microscopy%','%lab%')
           OR i.procedure_name ILIKE ANY ('%malaria%','%RDT%','%parasit%','%blood film%','%microscopy%'))
    GROUP BY i.visit_key
)
SELECT (SELECT COUNT(*) FROM mv) AS total_malaria_visits,
       (SELECT COUNT(*) FROM mt) AS visits_with_test,
       (SELECT COUNT(*) FROM mt WHERE test_status = 'Resulted') AS test_resulted,
       (SELECT COUNT(*) FROM mt WHERE test_status = 'Ordered Only') AS test_ordered_only,
       (SELECT COUNT(*) FROM mv WHERE visit_key NOT IN (SELECT visit_key FROM mt)) AS no_test_done,
       ROUND(DIV0((SELECT COUNT(*) FROM mt), (SELECT COUNT(*) FROM mv)) * 100, 1) AS test_rate_pct,
       ROUND(DIV0((SELECT COUNT(*) FROM mt WHERE test_status = 'Resulted'), NULLIF((SELECT COUNT(*) FROM mt), 0)) * 100, 1) AS result_rate_pct
"""
    return run_query(sql)


def load_communicable_comorbidities(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per disease_label x comorbidity (top 5 each)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_DL},
cp AS (SELECT DISTINCT patient_key, disease_label FROM dl WHERE disease_label <> 'HIV'),
oc AS (
    SELECT cp.disease_label, COALESCE(NULLIF(TRIM(d.disease_group), ''), 'Unclassified') AS comorbidity, cp.patient_key
    FROM cp JOIN vb ON vb.patient_key = cp.patient_key
    JOIN {_DX} d ON d.visit_key = vb.visit_key
    WHERE d.disease_group IS NOT NULL
      AND NOT ARRAY_CONTAINS(TO_VARIANT('comm_excl_group'), d.reporting_groups)
)
SELECT disease_label, comorbidity, patient_count
FROM (SELECT disease_label, comorbidity, COUNT(DISTINCT patient_key) AS patient_count FROM oc GROUP BY 1, 2)
QUALIFY ROW_NUMBER() OVER (PARTITION BY disease_label ORDER BY patient_count DESC, comorbidity) <= 5
ORDER BY disease_label, patient_count DESC
"""
    return run_query(sql)


def load_communicable_pipeline_matrix(filters: dict, run_query) -> pd.DataFrame:
    f2 = _nodate(filters)
    sql = f"""
-- GRAIN: one row per disease_label with primary age/sex, payer, comorbidity
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(f2)}, {_DL},
recent AS (
    SELECT dl.*, CASE WHEN dl.age_years_at_visit < 18 THEN 'Paediatric (<18)'
                      WHEN UPPER(dl.gender) = 'F' THEN 'Adult Female' ELSE 'Adult Male' END AS age_sex_cat,
           {_pay('dl')} AS payer
    FROM dl JOIN {_V2}.source_freshness f ON f.source_schema = dl.source_schema
    WHERE dl.visit_at >= DATEADD('day', -90, f.data_cutoff_at)
),
top10 AS (SELECT disease_label FROM recent GROUP BY 1 ORDER BY COUNT(DISTINCT visit_key) DESC LIMIT 10),
lab AS (SELECT DISTINCT visit_key FROM {_V2}.investigations
        WHERE NOT COALESCE(is_cancelled, FALSE) AND investigation_type IS NOT NULL),
anyinv AS (SELECT DISTINCT visit_key FROM {_V2}.investigations WHERE NOT COALESCE(is_cancelled, FALSE)),
am AS (SELECT disease_label, primary_age_sex
       FROM (SELECT disease_label, age_sex_cat AS primary_age_sex, COUNT(*) AS n FROM recent GROUP BY disease_label, age_sex_cat)
       QUALIFY ROW_NUMBER() OVER (PARTITION BY disease_label ORDER BY n DESC, primary_age_sex) = 1),
pm AS (SELECT disease_label, primary_payer
       FROM (SELECT disease_label, payer AS primary_payer, COUNT(*) AS n FROM recent GROUP BY disease_label, payer)
       QUALIFY ROW_NUMBER() OVER (PARTITION BY disease_label ORDER BY n DESC, primary_payer) = 1),
cm AS (
    SELECT disease_label, primary_comorbidity
    FROM (
        SELECT r.disease_label, d.burden_group AS primary_comorbidity, COUNT(*) AS n
        FROM recent r JOIN {_DX} d ON d.visit_key = r.visit_key
        WHERE d.burden_group IS NOT NULL
          AND NOT ARRAY_CONTAINS(TO_VARIANT('pipeline_excl'), d.reporting_groups)
        GROUP BY r.disease_label, d.burden_group
    )
    QUALIFY ROW_NUMBER() OVER (PARTITION BY disease_label ORDER BY n DESC, primary_comorbidity) = 1
)
SELECT r.disease_label AS disease_group,
       COUNT(DISTINCT r.visit_key) AS quarterly_visits,
       am.primary_age_sex,
       ROUND(DIV0(COUNT(DISTINCT IFF(l.visit_key IS NOT NULL, r.visit_key, NULL)), COUNT(DISTINCT r.visit_key)) * 100, 1) AS lab_confirmation_pct,
       ROUND(DIV0(COUNT(DISTINCT IFF(a.visit_key IS NOT NULL, r.visit_key, NULL)), COUNT(DISTINCT r.visit_key)) * 100, 1) AS data_completeness_pct,
       ROUND(DIV0(SUM(r.is_ipd), COUNT(DISTINCT r.visit_key)) * 100, 1) AS inpatient_admission_pct,
       COALESCE(cm.primary_comorbidity, '—') AS primary_comorbidity,
       pm.primary_payer
FROM recent r
JOIN top10 t ON t.disease_label = r.disease_label
LEFT JOIN lab l ON l.visit_key = r.visit_key
LEFT JOIN anyinv a ON a.visit_key = r.visit_key
LEFT JOIN am ON am.disease_label = r.disease_label
LEFT JOIN pm ON pm.disease_label = r.disease_label
LEFT JOIN cm ON cm.disease_label = r.disease_label
GROUP BY r.disease_label, am.primary_age_sex, pm.primary_payer, cm.primary_comorbidity
ORDER BY quarterly_visits DESC LIMIT 10
"""
    return run_query(sql)


# ══════════════════════════════════════════════════════════════════════════════
# NATIVE CANONICAL — INPATIENT / CLINICAL ACTIVITY / OPERATIONS (briefing)
# Admissions come from STAGING_V2.admissions + wards + visits. Readmission is
# computed here: an admission within 0–30 days of the patient's previous
# discharge. Diagnoses are coded only; the old doctor-notes text columns are
# replaced by the note-inferred reason for visit (clinical_visit_summary).
# ══════════════════════════════════════════════════════════════════════════════

def _ss(a: str = "x") -> str:
    return f"REPLACE(REPLACE(LOWER({a}.source_schema), '_v3_clean', ''), '_clean', '')"


def _AB(filters: dict) -> str:
    """CTEs `abx` (all admissions, windows computed) and `ab` (filtered by schema + admitted_at)."""
    af = _cw(filters, "x", branch_col=None, date_col="admitted_at")
    return f"""abx AS (
    SELECT ad.admission_key, ad.visit_key, ad.patient_key, ad.source_schema, ad.visit_id, ad.patient_id,
           ad.ward_id, ad.admitted_at, ad.discharged_at, ad.los_days,
           ad.discharge_status AS discharge_type,
           ad.discharge_processing_minutes / 60.0 AS discharge_latency_hours,
           COALESCE(ad.is_open_admission, FALSE) AS is_open,
           COALESCE(w.ward_name, 'Unknown') AS ward_name, COALESCE(w.ward_category, 'Unknown') AS ward_category,
           p.sex, p.dob, v.visit_at, v.clinician, v.payment_mode,
           cost.admission_cost,
           ROW_NUMBER() OVER (PARTITION BY ad.patient_key ORDER BY ad.admitted_at, ad.admission_key) AS admission_number,
           DATEDIFF('day', LAG(ad.discharged_at) OVER (PARTITION BY ad.patient_key ORDER BY ad.admitted_at, ad.admission_key),
                    ad.admitted_at) AS ds
    FROM {_V2}.admissions ad
    JOIN {_V2}.visits v ON v.visit_key = ad.visit_key AND NOT COALESCE(v.is_deleted, FALSE)
    LEFT JOIN {_V2}.wards w ON w.ward_key = ad.ward_key
    LEFT JOIN {_V2}.patients p ON p.patient_key = ad.patient_key
    LEFT JOIN (SELECT visit_key, SUM(amount_billed) AS admission_cost FROM {_V2}.invoice_lines
               WHERE deleted_at IS NULL AND NOT COALESCE(is_cancelled, FALSE) AND NOT COALESCE(is_suspect_amount, FALSE)
               GROUP BY visit_key) cost ON cost.visit_key = ad.visit_key
    -- admissions whose discharge DATE is before the admission DATE are corrupt (see 15_adapter_inpatient.sql): excluded once here,
    -- so they cannot distort counts, LOS or the LAG-based readmission chain below
    WHERE NOT COALESCE(ad.is_invalid_dates, FALSE)
),
ab AS (
    SELECT x.*, IFF(x.ds >= 0, x.ds, NULL) AS days_since_last_admission,
           COALESCE(x.ds BETWEEN 0 AND 30, FALSE) AS is_30day_readmission
    FROM abx x WHERE 1=1
      {af}
)"""


def _ABD(filters: dict) -> str:
    """`abd` = ab + coded diagnosis strings + chronic/comorbidity flags."""
    return f"""{_AB(filters)},
dxa AS (
    SELECT visit_key,
           ARRAY_TO_STRING(ARRAY_SORT(ARRAY_DISTINCT(ARRAY_AGG(icd10_code))), '+') AS icd10_code,
           ARRAY_TO_STRING(ARRAY_SORT(ARRAY_DISTINCT(ARRAY_AGG(icd10_name))), '+') AS icd10_name,
           ARRAY_TO_STRING(ARRAY_SORT(ARRAY_DISTINCT(ARRAY_AGG(burden_group))), '+') AS burden_all,
           MIN_BY(burden_group, IFF(burden_group IS NULL, 999, recorded_order)) AS burden_primary,
           ARRAY_UNION_AGG(reporting_groups) AS groups_all,
           MIN_BY(reporting_groups, IFF(burden_group IS NULL, 999, recorded_order)) AS groups_primary
    FROM {_DX} GROUP BY visit_key
),
abd AS (
    SELECT ab.*, dxa.icd10_code, dxa.icd10_name, dxa.burden_all, dxa.burden_primary, dxa.groups_all, dxa.groups_primary,
           COALESCE(s.has_chronic_diagnosis, FALSE) AS has_chronic_diagnosis,
           COALESCE(s.has_comorbidity, FALSE) AS has_comorbidity,
           s.inferred_reason_for_visit
    FROM ab
    LEFT JOIN dxa ON dxa.visit_key = ab.visit_key
    LEFT JOIN {_V2}.clinical_visit_summary s ON s.visit_key = ab.visit_key
)"""


_SEPSIS = "ARRAY_CONTAINS(TO_VARIANT('sepsis_case'), abd.groups_all)"


# ── Clinical Activity ─────────────────────────────────────────────────────────

def load_ca_ward_summary(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x ward
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)}
SELECT {_ss('ab')} AS source_schema, ward_name,
    COUNT(*) AS total_admissions,
    COUNT_IF(discharged_at IS NOT NULL) AS total_discharges,
    COUNT_IF(discharged_at IS NULL) AS still_admitted,
    ROUND(MEDIAN(los_days), 1) AS median_los, ROUND(AVG(los_days), 1) AS avg_los,
    COUNT_IF(is_30day_readmission) AS day_readmission_30,
    ROUND(DIV0(COUNT_IF(is_30day_readmission), COUNT_IF(discharged_at IS NOT NULL)) * 100.0, 2) AS readmission_rate,
    COUNT_IF(discharge_type ILIKE '%request%') AS patient_request_discharge,
    ROUND(DIV0(COUNT_IF(discharge_type ILIKE '%request%'), COUNT_IF(discharged_at IS NOT NULL)) * 100.0, 2) AS patient_request_discharge_pct
FROM ab GROUP BY 1, 2 ORDER BY total_admissions DESC
"""
    return run_query(sql)


def load_ca_admission_growth(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per admission
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_ABD(filters)}
SELECT {_ss('abd')} AS source_schema, visit_id, patient_id, admitted_at,
       DATE_TRUNC('month', admitted_at) AS month, ward_name, ward_category, los_days,
       is_30day_readmission, discharge_type, icd10_code, icd10_name,
       burden_all AS disease_burden_group, has_chronic_diagnosis, has_comorbidity,
       inferred_reason_for_visit AS notes_diagnosis, NULL::VARCHAR AS notes_disease_burden_group
FROM abd ORDER BY admitted_at DESC
"""
    return run_query(sql)


def load_ca_los_boxplot(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x month x ward
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)},
st AS (
    SELECT {_ss('ab')} AS source_schema, DATE_TRUNC('month', admitted_at) AS month, ward_name, los_days,
           MIN(los_days) OVER (PARTITION BY DATE_TRUNC('month', admitted_at), ward_name) AS min_los,
           PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY los_days) OVER (PARTITION BY DATE_TRUNC('month', admitted_at), ward_name) AS q1_los,
           PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY los_days) OVER (PARTITION BY DATE_TRUNC('month', admitted_at), ward_name) AS median_los,
           PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY los_days) OVER (PARTITION BY DATE_TRUNC('month', admitted_at), ward_name) AS q3_los,
           MAX(los_days) OVER (PARTITION BY DATE_TRUNC('month', admitted_at), ward_name) AS max_los
    FROM ab WHERE los_days IS NOT NULL
),
fences AS (
    SELECT source_schema, month, ward_name, los_days, min_los, q1_los, median_los, q3_los, max_los,
           (q3_los - q1_los) AS iqr, (q1_los - 1.5 * (q3_los - q1_los)) AS lower_fence,
           (q3_los + 1.5 * (q3_los - q1_los)) AS upper_fence FROM st
)
SELECT source_schema, month, ward_name, min_los, q1_los, median_los, q3_los, max_los, iqr, lower_fence, upper_fence,
       MIN(IFF(los_days >= lower_fence, los_days, NULL)) AS lower_whisker,
       MAX(IFF(los_days <= upper_fence, los_days, NULL)) AS upper_whisker
FROM fences
GROUP BY source_schema, month, ward_name, min_los, q1_los, median_los, q3_los, max_los, iqr, lower_fence, upper_fence
"""
    return run_query(sql)


def load_ca_los_outliers(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per outlier admission (LOS above ward fence)
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_ABD(filters)},
wf AS (
    SELECT ward_name, PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY los_days) AS q1,
           PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY los_days) AS q3
    FROM abd WHERE los_days IS NOT NULL GROUP BY ward_name
)
SELECT {_ss('abd')} AS source_schema, DATE_TRUNC('month', abd.admitted_at) AS month, abd.ward_name,
       abd.patient_id, abd.admitted_at, abd.discharged_at, abd.los_days,
       ROUND(wf.q3 + 1.5 * (wf.q3 - wf.q1), 1) AS ward_upper_fence,
       ROUND(abd.los_days - (wf.q3 + 1.5 * (wf.q3 - wf.q1)), 1) AS days_above_fence,
       abd.discharge_type, abd.is_30day_readmission, abd.icd10_name,
       COALESCE(abd.burden_primary, 'Unclassified') AS primary_burden_group,
       abd.inferred_reason_for_visit AS notes_diagnosis
FROM abd JOIN wf ON wf.ward_name = abd.ward_name
WHERE abd.los_days > wf.q3 + 1.5 * (wf.q3 - wf.q1)
ORDER BY abd.los_days DESC
"""
    return run_query(sql)


def load_ca_readmission_layer2(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x discharge_type
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)}
SELECT {_ss('ab')} AS source_schema, discharge_type,
       COUNT(DISTINCT IFF(is_30day_readmission, patient_key, NULL)) AS total_readmitted_unique_patients
FROM ab GROUP BY 1, 2
"""
    return run_query(sql)


def load_ca_readmission_layer3(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x ward x readmission flag
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)}
SELECT {_ss('ab')} AS source_schema, ward_name, is_30day_readmission,
       COUNT(*) AS total_admissions, ROUND(MEDIAN(los_days), 1) AS median_los, ROUND(AVG(los_days), 1) AS avg_los,
       COUNT_IF(los_days BETWEEN 0 AND 1) AS los_0_1_days, COUNT_IF(los_days BETWEEN 2 AND 3) AS los_2_3_days,
       COUNT_IF(los_days BETWEEN 4 AND 7) AS los_4_7_days, COUNT_IF(los_days > 7) AS los_over_7_days
FROM ab WHERE los_days IS NOT NULL GROUP BY 1, 2, 3 ORDER BY ward_name, is_30day_readmission
"""
    return run_query(sql)


def load_ca_readmission_layer4_detail(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x ward x discharge_type x return band
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)}
SELECT {_ss('ab')} AS source_schema, ward_name, discharge_type,
       CASE WHEN days_since_last_admission BETWEEN 0 AND 7 THEN '0-7 days (early)'
            WHEN days_since_last_admission BETWEEN 8 AND 14 THEN '8-14 days'
            WHEN days_since_last_admission BETWEEN 15 AND 30 THEN '15-30 days (late)' END AS return_band,
       COUNT(*) AS readmissions, ROUND(MEDIAN(days_since_last_admission), 1) AS median_days_to_return,
       ROUND(MEDIAN(los_days), 1) AS median_los_at_index
FROM ab WHERE is_30day_readmission AND days_since_last_admission BETWEEN 0 AND 30
GROUP BY 1, 2, 3, 4 ORDER BY ward_name, return_band, readmissions DESC
"""
    return run_query(sql)


def load_ca_readmission_layer5(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x ward x category x readmission flag x discharge_type
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)},
ldr AS (
    SELECT visit_key, follow_up_appointment FROM {_V2}.discharge_requests
    QUALIFY ROW_NUMBER() OVER (PARTITION BY visit_key ORDER BY requested_at DESC) = 1
),
db AS (
    SELECT {_ss('ab')} AS source_schema, ab.visit_key, ab.patient_key, ab.ward_name, ab.ward_category,
           ab.is_30day_readmission, ab.discharge_type,
           (ldr.follow_up_appointment IS NOT NULL
            AND UPPER(TRIM(ldr.follow_up_appointment)) NOT IN ('NOT NEEDED','NOT REQUIRED','N/A','')) AS tca_documented
    FROM ab LEFT JOIN ldr ON ldr.visit_key = ab.visit_key
    WHERE ab.discharged_at IS NOT NULL
),
fo AS (
    SELECT DISTINCT a.patient_key
    FROM ab a JOIN {_V2}.visits v ON v.patient_key = a.patient_key AND NOT COALESCE(v.is_deleted, FALSE)
     AND v.visit_key <> a.visit_key AND v.visit_at > DATEADD('day', -30, a.admitted_at) AND v.visit_at < a.admitted_at
    WHERE a.is_30day_readmission
)
SELECT db.source_schema, db.ward_name, db.ward_category, db.is_30day_readmission, db.discharge_type,
       COUNT(*) AS total_admissions,
       COUNT_IF(db.tca_documented) AS tca_documented_count,
       ROUND(DIV0(COUNT_IF(db.tca_documented), COUNT(*)) * 100.0, 2) AS tca_documented_pct,
       COUNT_IF(fo.patient_key IS NOT NULL) AS had_followup_opd_count,
       ROUND(DIV0(COUNT_IF(fo.patient_key IS NOT NULL),
                  NULLIF(COUNT_IF(db.is_30day_readmission), 0)) * 100.0, 2) AS followup_opd_before_readmission_pct
FROM db LEFT JOIN fo ON fo.patient_key = db.patient_key
GROUP BY db.source_schema, db.ward_name, db.ward_category, db.is_30day_readmission, db.discharge_type
ORDER BY db.ward_name, db.is_30day_readmission
"""
    return run_query(sql)


def load_ca_section_d(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x month x ward x diagnosis x burden group
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_ABD(filters)},
base AS (
    SELECT {_ss('abd')} AS source_schema, DATE_TRUNC('month', admitted_at) AS month, ward_name, patient_id,
           is_30day_readmission, discharged_at, los_days, icd10_code, icd10_name,
           COALESCE(burden_primary, 'Unclassified') AS final_disease_burden_group,
           has_chronic_diagnosis, has_comorbidity,
           CASE WHEN ARRAY_CONTAINS(TO_VARIANT('cardiovascular'), groups_primary) THEN 'Priority - Cardiac'
                WHEN ARRAY_CONTAINS(TO_VARIANT('respiratory'), groups_primary) THEN 'Priority - Respiratory'
                WHEN ARRAY_CONTAINS(TO_VARIANT('diabetes'), groups_primary) THEN 'Priority - Diabetes'
                WHEN ARRAY_CONTAINS(TO_VARIANT('renal'), groups_primary) THEN 'Priority - Renal'
                WHEN ARRAY_CONTAINS(TO_VARIANT('sepsis'), groups_primary) THEN 'Priority - Sepsis'
                WHEN ARRAY_CONTAINS(TO_VARIANT('lrti_pneumonia'), groups_primary) THEN 'Priority - Pneumonia'
                ELSE 'Standard' END AS international_priority_flag
    FROM abd WHERE los_days IS NOT NULL
)
SELECT source_schema, month, ward_name, icd10_code, icd10_name, has_chronic_diagnosis, has_comorbidity,
       final_disease_burden_group,
       COUNT(DISTINCT patient_id) AS total_unique_patients, COUNT(*) AS total_admissions,
       COUNT_IF(is_30day_readmission) AS readmissions_30d, COUNT_IF(discharged_at IS NOT NULL) AS total_discharges,
       ROUND(DIV0(COUNT_IF(is_30day_readmission), COUNT_IF(discharged_at IS NOT NULL)) * 100.0, 2) AS readmission_rate_pct,
       ROUND(MEDIAN(los_days), 1) AS median_los, ROUND(AVG(los_days), 1) AS avg_los,
       international_priority_flag
FROM base
GROUP BY source_schema, month, ward_name, icd10_code, icd10_name, has_chronic_diagnosis, has_comorbidity, final_disease_burden_group,
         international_priority_flag
ORDER BY readmission_rate_pct DESC
"""
    return run_query(sql)


def load_ca_section_e(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x month x ward
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_ABD(filters)}
SELECT {_ss('abd')} AS source_schema, DATE_TRUNC('month', admitted_at) AS month, ward_name, ward_category,
       COUNT(*) AS total_admissions,
       COUNT_IF(ARRAY_CONTAINS(TO_VARIANT('communicable'), groups_primary)) AS communicable_admissions,
       ROUND(DIV0(COUNT_IF(ARRAY_CONTAINS(TO_VARIANT('communicable'), groups_primary)), COUNT(*)) * 100.0, 2) AS communicable_pct,
       COUNT_IF(ARRAY_CONTAINS(TO_VARIANT('typhoid'), groups_primary)) AS typhoid_admissions,
       COUNT_IF(ARRAY_CONTAINS(TO_VARIANT('malaria'), groups_primary)) AS malaria_admissions,
       COUNT_IF(ARRAY_CONTAINS(TO_VARIANT('sepsis_other'), groups_primary)) AS sepsis_other_admissions,
       COUNT_IF(ARRAY_CONTAINS(TO_VARIANT('resp_infection'), groups_primary)) AS respiratory_infection_admissions
FROM abd GROUP BY 1, 2, 3, 4 ORDER BY month DESC, communicable_admissions DESC
"""
    return run_query(sql)


def load_ca_typhoid(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x month x ward
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_ABD(filters)},
mt AS (
    SELECT {_ss('abd')} AS source_schema, DATE_TRUNC('month', admitted_at) AS month, ward_name, COUNT(*) AS typhoid_admissions
    FROM abd WHERE ARRAY_CONTAINS(TO_VARIANT('typhoid'), groups_all) GROUP BY 1, 2, 3
)
SELECT source_schema, month, ward_name, typhoid_admissions,
       ROUND(AVG(typhoid_admissions) OVER (PARTITION BY source_schema, ward_name ORDER BY month
             ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS rolling_3m_avg,
       typhoid_admissions > (AVG(typhoid_admissions) OVER (PARTITION BY source_schema, ward_name ORDER BY month
             ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
           + 1.5 * STDDEV(typhoid_admissions) OVER (PARTITION BY source_schema, ward_name ORDER BY month
             ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)) AS is_spike_month
FROM mt ORDER BY ward_name, month
"""
    return run_query(sql)


def load_ca_los_diagnosis(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x ward x burden group (>=3 admissions)
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_ABD(filters)}
SELECT {_ss('abd')} AS source_schema, ward_name, COALESCE(burden_primary, 'Unclassified') AS final_disease_burden_group,
       ROUND(AVG(los_days), 1) AS average_los_days, ROUND(MEDIAN(los_days), 1) AS median_los_days
FROM abd WHERE los_days IS NOT NULL
GROUP BY 1, 2, 3 HAVING COUNT(*) >= 3 ORDER BY ward_name, median_los_days DESC
"""
    return run_query(sql)


def load_ca_general_male(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per 30-day readmission admission in General Male
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_ABD(filters)}
SELECT {_ss('abd')} AS source_schema, patient_id, sex, dob, ward_name, admitted_at, discharged_at, discharge_type,
       los_days, days_since_last_admission, admission_number, is_30day_readmission,
       {_AGE5.format(c="DATEDIFF('year', dob, admitted_at)")} AS age_band,
       COALESCE(burden_primary, 'Unclassified') AS final_disease_burden_group,
       has_chronic_diagnosis, has_comorbidity
FROM abd WHERE LOWER(ward_name) = 'general male' AND is_30day_readmission
ORDER BY admitted_at DESC
"""
    return run_query(sql)


def load_ca_layer4_conditions(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per 30-day readmission admission in general wards
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_ABD(filters)}
SELECT {_ss('abd')} AS source_schema, patient_id, sex, dob, ward_name, admitted_at, discharged_at, discharge_type,
       los_days, days_since_last_admission, admission_number, is_30day_readmission,
       CASE WHEN days_since_last_admission BETWEEN 0 AND 7 THEN '0–7d (early)'
            WHEN days_since_last_admission BETWEEN 8 AND 14 THEN '8–14d'
            WHEN days_since_last_admission BETWEEN 15 AND 30 THEN '15–30d (late)' END AS return_band,
       {_AGE5.format(c="DATEDIFF('year', dob, admitted_at)")} AS age_band,
       icd10_code, icd10_name, burden_all AS clean_disease_burden_group,
       inferred_reason_for_visit AS notes_diagnosis, NULL::VARCHAR AS notes_disease_burden_group,
       COALESCE(burden_all, '') AS final_disease_burden_group, has_chronic_diagnosis, has_comorbidity
FROM abd
WHERE ward_name IN ('General Male', 'General Female', 'Pediatric General')
  AND is_30day_readmission AND days_since_last_admission >= 0
ORDER BY ward_name, days_since_last_admission ASC
"""
    return run_query(sql)


def load_ca_sepsis_ward_profile(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x ward x month (sepsis)
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_ABD(filters)},
sb AS (SELECT {_ss('abd')} AS source_schema, ward_name, DATE_TRUNC('month', admitted_at) AS month, visit_key
       FROM abd WHERE {_SEPSIS} AND ward_name IS NOT NULL),
cm AS (
    SELECT sb.visit_key,
           MAX(IFF(ARRAY_CONTAINS(TO_VARIANT('diabet'), d.reporting_groups), 1, 0)) AS dm,
           MAX(IFF(ARRAY_CONTAINS(TO_VARIANT('malaria'), d.reporting_groups), 1, 0)) AS mal,
           MAX(IFF(ARRAY_CONTAINS(TO_VARIANT('resp_or_urti'), d.reporting_groups), 1, 0)) AS resp,
           MAX(IFF(ARRAY_CONTAINS(TO_VARIANT('gyn'), d.reporting_groups), 1, 0)) AS gyn,
           MAX(IFF(ARRAY_CONTAINS(TO_VARIANT('nutrition'), d.reporting_groups), 1, 0)) AS nut,
           MAX(IFF(ARRAY_CONTAINS(TO_VARIANT('non_infectious_dx'), d.reporting_groups), 1, 0)) AS anyc
    FROM sb JOIN {_DX} d ON d.visit_key = sb.visit_key GROUP BY sb.visit_key
),
wt AS (SELECT {_ss('abd')} AS source_schema, ward_name, DATE_TRUNC('month', admitted_at) AS month, COUNT(*) AS n
       FROM abd WHERE ward_name IS NOT NULL GROUP BY 1, 2, 3)
SELECT sb.source_schema, sb.ward_name, sb.month, COUNT(*) AS sepsis_admissions,
       SUM(COALESCE(cm.dm, 0)) AS with_diabetes, SUM(COALESCE(cm.mal, 0)) AS with_malaria,
       SUM(COALESCE(cm.resp, 0)) AS with_respiratory, SUM(COALESCE(cm.gyn, 0)) AS with_gynaecological,
       SUM(COALESCE(cm.nut, 0)) AS with_malnutrition, SUM(COALESCE(cm.anyc, 0)) AS with_any_comorbidity,
       wt.n AS ward_total_admissions, ROUND(DIV0(COUNT(*), wt.n) * 100.0, 1) AS sepsis_share_pct
FROM sb LEFT JOIN cm ON cm.visit_key = sb.visit_key
LEFT JOIN wt ON wt.source_schema = sb.source_schema AND wt.ward_name = sb.ward_name AND wt.month = sb.month
GROUP BY sb.source_schema, sb.ward_name, sb.month, wt.n ORDER BY sb.ward_name, sb.month
"""
    return run_query(sql)


def load_ca_sepsis_enriched(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per long-stay sepsis admission
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_ABD(filters)},
wf AS (
    SELECT ward_name,
           PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY los_days)
           + 1.5 * (PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY los_days)
                  - PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY los_days)) AS upper_fence
    FROM abd WHERE los_days IS NOT NULL GROUP BY ward_name
),
so AS (
    SELECT abd.* FROM abd JOIN wf ON wf.ward_name = abd.ward_name AND abd.los_days > wf.upper_fence
    WHERE {_SEPSIS}
),
po AS (
    SELECT so.admission_key, DATEDIFF('day', v.visit_at, so.admitted_at) AS last_opd_days_before, dn.icd10_name AS last_opd_diagnosis
    FROM so JOIN {_V2}.visits v ON v.patient_key = so.patient_key AND DATEDIFF('day', v.visit_at, so.admitted_at) >= 0
         AND NOT COALESCE(v.is_deleted, FALSE) AND v.visit_key <> so.visit_key
    LEFT JOIN (SELECT visit_key, MIN_BY(icd10_name, recorded_order) AS icd10_name FROM {_DX} GROUP BY visit_key) dn
      ON dn.visit_key = v.visit_key
    QUALIFY ROW_NUMBER() OVER (PARTITION BY so.admission_key ORDER BY v.visit_at DESC) = 1
),
pi AS (
    SELECT so.admission_key, dn.icd10_name AS prior_condition_display, a.admitted_at AS prior_admitted_at,
           a.discharged_at AS prior_discharged_at,
           DATEDIFF('day', a.admitted_at, so.admitted_at) AS prior_condition_days,
           DATEDIFF('hour', a.discharged_at, so.admitted_at) AS hours_since_prior_discharge
    FROM so JOIN {_V2}.admissions a ON a.patient_key = so.patient_key AND a.admitted_at < so.admitted_at
    LEFT JOIN (SELECT visit_key, MIN_BY(icd10_name, recorded_order) AS icd10_name FROM {_DX} GROUP BY visit_key) dn
      ON dn.visit_key = a.visit_key
    QUALIFY ROW_NUMBER() OVER (PARTITION BY so.admission_key ORDER BY a.admitted_at DESC) = 1
)
SELECT so.ward_name, so.los_days, so.admitted_at AS sepsis_admitted_at,
       COALESCE(SPLIT_PART(so.icd10_name, '+', 1), 'Other sepsis') AS sepsis_condition,
       so.discharge_type, so.is_30day_readmission, so.inferred_reason_for_visit AS notes_diagnosis,
       pi.prior_condition_display, pi.prior_admitted_at, pi.prior_discharged_at, pi.prior_condition_days,
       pi.hours_since_prior_discharge, po.last_opd_days_before, po.last_opd_diagnosis,
       CASE WHEN pi.prior_condition_display IS NOT NULL AND pi.prior_condition_days = 0 THEN 'comorbid'
            WHEN pi.prior_condition_display IS NOT NULL AND pi.hours_since_prior_discharge > 0
                 AND pi.hours_since_prior_discharge <= 72 THEN 'hospital_acquired'
            WHEN po.last_opd_days_before = 0 THEN 'same_day_escalation'
            WHEN po.last_opd_days_before BETWEEN 1 AND 7 THEN 'opd_progression'
            ELSE 'community_acquired' END AS pathway_classification
FROM so LEFT JOIN pi ON pi.admission_key = so.admission_key LEFT JOIN po ON po.admission_key = so.admission_key
ORDER BY so.los_days DESC
"""
    return run_query(sql)


def load_ca_section_f(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per source_schema x month x ward (OPD to admission delay)
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)},
-- same-calendar-day admissions can carry an admitted_at earlier than visit_at (date-only / ward clock entry): keep them, clamp hours at 0
h AS (
    SELECT {_ss('ab')} AS source_schema, DATE_TRUNC('month', admitted_at) AS month, ward_name, ward_category, visit_key,
           GREATEST(DATEDIFF('hour', visit_at, admitted_at), 0) AS hrs
    FROM ab WHERE DATEDIFF('day', visit_at, admitted_at) >= 0
)
SELECT source_schema, month, ward_name, ward_category,
       COUNT(DISTINCT visit_key) AS total_admissions_with_prior_opd,
       ROUND(MEDIAN(hrs), 1) AS median_hours_opd_to_admission,
       ROUND(AVG(hrs), 1) AS avg_hours_opd_to_admission,
       COUNT_IF(hrs <= 4) AS admitted_within_4h,
       COUNT_IF(hrs BETWEEN 5 AND 24) AS admitted_5_24h,
       COUNT_IF(hrs BETWEEN 25 AND 72) AS admitted_25_72h,
       ROUND(DIV0(COUNT_IF(hrs <= 4), COUNT(DISTINCT visit_key)) * 100.0, 2) AS pct_admitted_within_4h
FROM h WHERE hrs <= 72
GROUP BY 1, 2, 3, 4 ORDER BY month DESC, median_hours_opd_to_admission DESC
"""
    return run_query(sql)


def load_ca_opd_revisits(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per index OPD visit with a return in 5-7 days
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
dn AS (SELECT visit_key, MIN_BY(icd10_name, recorded_order) AS icd10_name FROM {_DX} GROUP BY visit_key),
rv AS (
    SELECT i.visit_key AS index_visit_key, {_ss('i')} AS source_schema, COALESCE(dn.icd10_name, 'Unclassified') AS index_diagnosis,
           IFF(i.condition IS NOT NULL AND r.condition IS NOT NULL AND i.condition = r.condition, 'SAME_GROUP', 'DIFFERENT_GROUP') AS match_type,
           DATEDIFF('day', i.visit_at, r.visit_at) AS days_to_return, (r.is_ipd = 1) AS resulted_in_admission,
           {_AGE5.format(c='i.age_years_at_visit')} AS age_group
    FROM vb i JOIN vb r ON r.patient_key = i.patient_key AND r.source_schema = i.source_schema
         AND DATEDIFF('day', i.visit_at, r.visit_at) BETWEEN 5 AND 7
    LEFT JOIN dn ON dn.visit_key = i.visit_key
    QUALIFY ROW_NUMBER() OVER (PARTITION BY i.visit_key ORDER BY r.visit_at) = 1
)
SELECT index_visit_key AS index_visit_id, source_schema, index_diagnosis, match_type, days_to_return,
       resulted_in_admission, age_group
FROM rv ORDER BY days_to_return
"""
    return run_query(sql)


def load_ca_total_opd_visits(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row (total OPD visits)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}
SELECT COUNT(DISTINCT visit_key) AS total_opd_visits FROM vb
"""
    return run_query(sql)


# ── Today's Briefing: ward + operations ───────────────────────────────────────

def load_tab1_kpis(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row (briefing KPIs)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_AB(filters)}, {_REV},
vc AS (SELECT vb.visit_key, vb.is_ipd, r.visit_revenue FROM vb LEFT JOIN rev r ON r.visit_key = vb.visit_key)
SELECT (SELECT COUNT(DISTINCT visit_key) FROM vb) AS total_visits,
       (SELECT COUNT(DISTINCT visit_key) FROM vb WHERE is_ipd = 1) AS inpatient_visits,
       (SELECT COUNT(DISTINCT visit_key) FROM vb WHERE is_ipd = 0) AS outpatient_visits,
       ROUND(DIV0((SELECT COUNT(DISTINCT visit_key) FROM vb WHERE is_ipd = 1),
                  (SELECT COUNT(DISTINCT visit_key) FROM vb)) * 100, 1) AS inpatient_pct,
       (SELECT COUNT(DISTINCT visit_key) FROM ab WHERE NOT is_open) AS total_discharges,
       (SELECT COUNT(DISTINCT visit_key) FROM ab WHERE is_open) AS active_admissions,
       (SELECT ROUND(AVG(admission_cost), 0) FROM ab) AS avg_admission_cost,
       (SELECT ROUND(AVG(visit_revenue), 0) FROM vc WHERE is_ipd = 0) AS avg_op_cost
"""
    return run_query(sql)


def load_service_growth(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per visit month
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
inv AS (SELECT DISTINCT visit_key FROM {_V2}.investigations
        WHERE NOT COALESCE(is_cancelled, FALSE) AND NOT COALESCE(is_removed_from_report, FALSE)
          AND (clinical_division IN ('Pathology / Laboratory Medicine', 'Radiology & Imaging')
               OR LOWER(TRIM(investigation_type)) IN ('laboratory', 'lab', 'radiology', 'ultrasound'))),
rx AS (SELECT DISTINCT visit_key FROM {_V2}.prescriptions WHERE NOT COALESCE(is_removed_from_report, FALSE)),
vf AS (SELECT vb.visit_month, vb.is_ipd, IFF(inv.visit_key IS NOT NULL, 1, 0) AS has_inv, IFF(rx.visit_key IS NOT NULL, 1, 0) AS has_rx
       FROM vb LEFT JOIN inv ON inv.visit_key = vb.visit_key LEFT JOIN rx ON rx.visit_key = vb.visit_key)
SELECT visit_month, SUM(is_ipd) AS inpatient,
       SUM(IFF(is_ipd = 0 AND has_inv = 1, 1, 0)) AS outpatient_with_lab,
       SUM(IFF(is_ipd = 0 AND has_inv = 0 AND has_rx = 1, 1, 0)) AS outpatient_rx_only,
       SUM(IFF(is_ipd = 0 AND has_inv = 0 AND has_rx = 0, 1, 0)) AS consult_only,
       COUNT(*) AS total_visits
FROM vf GROUP BY 1 ORDER BY 1
"""
    return run_query(sql)


def load_ward_breakdown(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per ward
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)},
bed_counts AS (SELECT source_schema, ward_id, COUNT(DISTINCT composite_bed_id) AS num_beds FROM {_V2}.beds GROUP BY 1, 2)
SELECT ab.ward_name AS ward, ab.ward_category, COALESCE(MAX(b.num_beds), 0) AS num_beds,
       COUNT(DISTINCT ab.visit_key) AS admissions,
       COUNT(DISTINCT IFF(ab.is_open, ab.visit_key, NULL)) AS active_admissions,
       ROUND(AVG(NULLIF(ab.los_days, 0)), 1) AS avg_los_days,
       ROUND(AVG(NULLIF(ab.discharge_latency_hours, 0)), 1) AS avg_discharge_latency_hrs,
       COUNT(DISTINCT IFF(ab.is_30day_readmission, ab.visit_key, NULL)) AS readmissions_30day,
       ROUND(DIV0(COUNT(DISTINCT IFF(ab.is_30day_readmission, ab.visit_key, NULL)), COUNT(DISTINCT ab.visit_key)) * 100, 1) AS readmission_rate_pct,
       ROUND(AVG(ab.admission_cost), 0) AS avg_admission_cost,
       ROUND(SUM(ab.admission_cost), 0) AS total_admission_revenue
FROM ab LEFT JOIN bed_counts b ON b.source_schema = ab.source_schema AND b.ward_id = ab.ward_id
GROUP BY 1, 2 ORDER BY admissions DESC
"""
    return run_query(sql)


def load_ward_admission_trend(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per month x top-6 ward
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)},
monthly AS (SELECT DATE_TRUNC('month', admitted_at) AS visit_month, ward_name AS ward, COUNT(DISTINCT visit_key) AS admissions
            FROM ab GROUP BY 1, 2),
top_wards AS (SELECT ward FROM monthly GROUP BY ward ORDER BY SUM(admissions) DESC LIMIT 6),
f AS (SELECT m.* FROM monthly m WHERE m.ward IN (SELECT ward FROM top_wards))
SELECT visit_month, ward, admissions,
       CASE WHEN ROW_NUMBER() OVER (PARTITION BY ward ORDER BY visit_month) < 3 THEN NULL
            ELSE ROUND(AVG(admissions) OVER (PARTITION BY ward ORDER BY visit_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 1) END AS admissions_3mo_avg
FROM f ORDER BY ward, visit_month
"""
    return run_query(sql)


def load_ward_discharge_latency(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per ward (>=5 discharges)
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)}
SELECT ward_name AS ward, COUNT(DISTINCT visit_key) AS patient_count,
       ROUND(AVG(NULLIF(discharge_latency_hours, 0)), 1) AS avg_discharge_latency_hrs,
       ROUND(MEDIAN(NULLIF(discharge_latency_hours, 0)), 1) AS median_discharge_latency_hrs
FROM ab WHERE NOT is_open AND discharge_latency_hours IS NOT NULL
GROUP BY 1 HAVING COUNT(DISTINCT visit_key) >= 5 ORDER BY avg_discharge_latency_hrs DESC
"""
    return run_query(sql)


def load_ward_active_vs_hours(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per admission month
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)}
SELECT DATE_TRUNC('month', admitted_at) AS visit_month,
       COUNT(DISTINCT IFF(is_open, visit_key, NULL)) AS active_admissions,
       ROUND(AVG(IFF(admitted_at > visit_at, DATEDIFF('hour', visit_at, admitted_at), NULL)), 1) AS avg_admission_hours,
       COUNT(DISTINCT visit_key) AS total_admissions
FROM ab GROUP BY 1 ORDER BY 1
"""
    return run_query(sql)


def load_avg_admission_cost_full(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row (average cost IP vs OP)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)}, {_REV}
SELECT ROUND(AVG(IFF(vb.is_ipd = 1, r.visit_revenue, NULL)), 0) AS avg_ip_cost_full,
       ROUND(AVG(IFF(vb.is_ipd = 0, r.visit_revenue, NULL)), 0) AS avg_op_cost_full,
       COUNT_IF(vb.is_ipd = 1 AND r.visit_revenue IS NOT NULL) AS ip_visits_with_cost,
       COUNT_IF(vb.is_ipd = 0 AND r.visit_revenue IS NOT NULL) AS op_visits_with_cost
FROM vb LEFT JOIN rev r ON r.visit_key = vb.visit_key
"""
    return run_query(sql)


def load_same_day_escalation_kpis(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row (escalation KPIs)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
tc AS (SELECT COALESCE(condition, 'Not recorded') AS condition, COUNT(DISTINCT visit_key) AS n
       FROM vb WHERE is_ipd = 1 GROUP BY 1 ORDER BY n DESC LIMIT 1)
SELECT COUNT(DISTINCT IFF(is_ipd = 1, visit_key, NULL)) AS total_escalations,
       COUNT(DISTINCT visit_key) AS total_op_visits,
       ROUND(100.0 * COUNT(DISTINCT IFF(is_ipd = 1, visit_key, NULL)) / NULLIF(COUNT(DISTINCT visit_key), 0), 2) AS escalation_rate_pct,
       (SELECT condition FROM tc) AS top_condition
FROM vb
"""
    return run_query(sql)


def load_same_day_escalation_by_condition(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per condition (top 12 by escalations)
-- COST: scope filters (date, source_schema, deleted_at) sit once in the vb CTE and drive pruning on visits; named columns only.
WITH {_vb(filters)},
esc AS (
    SELECT vb.condition, COUNT(DISTINCT vb.visit_key) AS esc_count
    FROM vb JOIN {_V2}.admissions a ON a.visit_key = vb.visit_key
    WHERE DATEDIFF('day', vb.visit_at, a.admitted_at) >= 0 AND DATEDIFF('hour', vb.visit_at, a.admitted_at) <= 72
      AND vb.condition IS NOT NULL
    GROUP BY 1
),
tot AS (SELECT condition, COUNT(DISTINCT visit_key) AS total_count FROM vb WHERE condition IS NOT NULL GROUP BY 1)
SELECT e.condition, e.esc_count, t.total_count, ROUND(100.0 * e.esc_count / NULLIF(t.total_count, 0), 1) AS escalation_rate_pct
FROM esc e JOIN tot t ON t.condition = e.condition ORDER BY e.esc_count DESC LIMIT 12
"""
    return run_query(sql)


def load_top_ward_summary(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per top-3 ward
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)},
a2 AS (SELECT ward_name AS ward, visit_key, patient_key, DATE_TRUNC('month', admitted_at) AS admit_month, los_days,
              clinician, payment_mode FROM ab),
top_wards AS (SELECT ward FROM a2 GROUP BY 1 ORDER BY COUNT(DISTINCT visit_key) DESC LIMIT 3),
abt AS (SELECT ward, visit_key, patient_key, admit_month, los_days, clinician, payment_mode FROM a2 WHERE ward IN (SELECT ward FROM top_wards)),
pb AS (SELECT MAX(admit_month) AS last_month FROM abt),
mv AS (SELECT ward, admit_month, COUNT(DISTINCT visit_key) AS month_adm FROM abt GROUP BY 1, 2),
pressure AS (
    SELECT mv.ward,
           ROUND(AVG(IFF(mv.admit_month > DATEADD('month', -3, pb.last_month), mv.month_adm, NULL)), 1) AS recent_avg,
           ROUND(AVG(IFF(mv.admit_month <= DATEADD('month', -3, pb.last_month)
                         AND mv.admit_month > DATEADD('month', -6, pb.last_month), mv.month_adm, NULL)), 1) AS prior_avg,
           ROUND(STDDEV(mv.month_adm), 1) AS monthly_stddev, ROUND(AVG(mv.month_adm), 1) AS monthly_mean
    FROM mv CROSS JOIN pb GROUP BY mv.ward
),
fd AS (SELECT visit_key, MIN_BY(COALESCE(NULLIF(TRIM(disease_group), ''), 'Other / Unspecified'), recorded_order) AS cg
       FROM {_DX} GROUP BY visit_key),
dx_raw AS (SELECT abt.ward, COALESCE(fd.cg, 'Other / Unspecified') AS cg, COUNT(DISTINCT abt.visit_key) AS cnt
           FROM abt LEFT JOIN fd ON fd.visit_key = abt.visit_key GROUP BY 1, 2),
dx_tot AS (SELECT ward, SUM(cnt) AS total_dx FROM dx_raw GROUP BY 1),
tc AS (SELECT r.ward, r.cg, r.cnt, t.total_dx, ROW_NUMBER() OVER (PARTITION BY r.ward ORDER BY r.cnt DESC) AS rk
       FROM dx_raw r JOIN dx_tot t ON t.ward = r.ward),
t3 AS (SELECT ward, LISTAGG(cg || ' (' || ROUND(DIV0(cnt, total_dx) * 100, 0)::INT || '%)', ' · ') WITHIN GROUP (ORDER BY rk) AS top_conditions
       FROM tc WHERE rk <= 3 GROUP BY 1),
pf AS (SELECT pv.patient_key, DATE_TRUNC('month', MIN(pv.visit_at)) AS fm FROM {_V2}.visits pv GROUP BY 1),
pt AS (SELECT abt.ward, COUNT(DISTINCT abt.visit_key) AS total_adm,
              COUNT(DISTINCT IFF(pf.fm = abt.admit_month, abt.visit_key, NULL)) AS new_adm
       FROM abt LEFT JOIN pf ON pf.patient_key = abt.patient_key GROUP BY 1),
pr AS (SELECT ward, CASE payment_mode WHEN 'cash' THEN 'Cash' WHEN 'insurance' THEN 'Insurance' WHEN 'split' THEN 'Split' ELSE 'Unknown' END AS payer,
              COUNT(DISTINCT visit_key) AS payer_cnt FROM abt GROUP BY 1, 2),
ptot AS (SELECT ward, SUM(payer_cnt) AS total FROM pr GROUP BY 1),
tp AS (SELECT pr.ward, pr.payer, pr.payer_cnt, ptot.total, ROW_NUMBER() OVER (PARTITION BY pr.ward ORDER BY pr.payer_cnt DESC) AS rk
       FROM pr JOIN ptot ON ptot.ward = pr.ward WHERE pr.payer <> 'Unknown'),
los AS (SELECT ward, ROUND(AVG(NULLIF(los_days, 0)), 1) AS avg_los_days FROM abt GROUP BY 1),
inv AS (SELECT abt.ward, COUNT(DISTINCT abt.visit_key) AS total_adm,
               COUNT(DISTINCT IFF(i.visit_key IS NOT NULL, abt.visit_key, NULL)) AS with_inv
        FROM abt LEFT JOIN {_V2}.investigations i ON i.visit_key = abt.visit_key AND NOT COALESCE(i.is_cancelled, FALSE)
        GROUP BY 1),
cl AS (SELECT ward, COUNT(DISTINCT clinician) AS n_clinicians, COUNT(DISTINCT patient_key) AS n_patients
       FROM abt WHERE clinician IS NOT NULL AND TRIM(clinician) <> '' GROUP BY 1)
SELECT tw.ward, pt.total_adm AS admissions, pressure.recent_avg, pressure.prior_avg,
       ROUND(DIV0(pressure.recent_avg - pressure.prior_avg, NULLIF(pressure.prior_avg, 0)) * 100, 0) AS pressure_pct,
       CASE WHEN DIV0(pressure.recent_avg - pressure.prior_avg, NULLIF(pressure.prior_avg, 0)) > 0.10 THEN 'Rising'
            WHEN DIV0(pressure.recent_avg - pressure.prior_avg, NULLIF(pressure.prior_avg, 0)) < -0.10 THEN 'Easing'
            ELSE 'Stable' END AS pressure_signal,
       ROUND(DIV0(pressure.monthly_stddev, NULLIF(pressure.monthly_mean, 0)), 2) AS cv_seasonality,
       t3.top_conditions,
       ROUND(DIV0(pt.new_adm, pt.total_adm) * 100, 0) AS new_pct,
       ROUND(DIV0(pt.total_adm - pt.new_adm, pt.total_adm) * 100, 0) AS returning_pct,
       tp.payer AS top_payer, ROUND(DIV0(tp.payer_cnt, tp.total) * 100, 0) AS top_payer_pct,
       los.avg_los_days, ROUND(DIV0(inv.with_inv, inv.total_adm) * 100, 0) AS investigation_rate_pct,
       cl.n_clinicians AS clinicians, ROUND(DIV0(cl.n_patients, NULLIF(cl.n_clinicians, 0)), 1) AS patients_per_clinician
FROM top_wards tw
LEFT JOIN pt ON pt.ward = tw.ward LEFT JOIN pressure ON pressure.ward = tw.ward LEFT JOIN t3 ON t3.ward = tw.ward
LEFT JOIN tp ON tp.ward = tw.ward AND tp.rk = 1 LEFT JOIN los ON los.ward = tw.ward
LEFT JOIN inv ON inv.ward = tw.ward LEFT JOIN cl ON cl.ward = tw.ward
ORDER BY admissions DESC
"""
    return run_query(sql)


def load_deepdive_ward_list(filters: dict, run_query) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per ward
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)}
SELECT ward_name AS ward, COUNT(DISTINCT visit_key) AS total_admissions FROM ab GROUP BY 1 ORDER BY 2 DESC
"""
    return run_query(sql)


def load_deepdive_monthly(filters: dict, run_query, ward_name: str) -> pd.DataFrame:
    w = ward_name.replace("'", "''")
    sql = f"""
-- GRAIN: one row per admission month for the selected ward
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)}
SELECT DATE_TRUNC('month', admitted_at) AS admit_month, COUNT(DISTINCT visit_key) AS total_admissions
FROM ab WHERE ward_name = '{w}' GROUP BY 1 ORDER BY 1
"""
    return run_query(sql)


def load_deepdive_ward_id(filters: dict, run_query, ward_name: str) -> "int | None":
    w = ward_name.replace("'", "''")
    sql = f"""
-- GRAIN: one row (ward_id of selected ward)
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)}
SELECT ward_id FROM ab WHERE ward_name = '{w}' AND ward_id IS NOT NULL LIMIT 1
"""
    df = run_query(sql)
    if df.empty or df.iloc[0, 0] is None:
        return None
    try:
        return int(df.iloc[0, 0])
    except (TypeError, ValueError):
        return None


def load_h3_diagnosis_trends(filters: dict, run_query, ward_id: int) -> pd.DataFrame:
    sql = f"""
-- GRAIN: one row per month x top-5 diagnosis for the selected ward
-- COST: scope filters sit once in the ab/abd CTE on admitted_at + source_schema (pruning); named columns only.
WITH {_AB(filters)},
u AS (
    SELECT DATE_TRUNC('month', ab.admitted_at) AS visit_month, ab.visit_key,
           COALESCE(d.burden_group, d.icd10_name) AS diagnosis_name
    FROM ab JOIN {_DX} d ON d.visit_key = ab.visit_key
    WHERE ab.ward_id = '{int(ward_id)}'
),
top5 AS (SELECT diagnosis_name FROM u WHERE diagnosis_name IS NOT NULL GROUP BY 1 ORDER BY COUNT(DISTINCT visit_key) DESC LIMIT 5)
SELECT u.visit_month, u.diagnosis_name, COUNT(DISTINCT u.visit_key) AS monthly_visit_count
FROM u JOIN top5 t ON t.diagnosis_name = u.diagnosis_name
GROUP BY 1, 2 ORDER BY visit_month ASC, monthly_visit_count DESC
"""
    return run_query(sql)
