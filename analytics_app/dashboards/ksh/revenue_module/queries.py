"""
queries.py
----------
Snowflake-dialect SQL queries for the KSH Revenue dashboard (run on Databend via the platform translator).

NOTE on numbers: in KISUMU_CLEAN several money columns (AMOUNT, DISCOUNT, BALANCE, CREDIT_AMOUNT,
EXEMPTION_AMOUNT, consumables PRICE) are stored as text. Databend will not SUM or compare text, so they are
wrapped in TRY_CAST(... AS DECIMAL(18, 2)) - a value that is not a number becomes NULL instead of failing.

NOTE on date types
~~~~~~~~~~~~~~~~~~
The source MySQL columns (INVOICE_DATE, RECEIPT_DATE, CREATED_AT, ...) often
arrive in Snowflake as VARCHAR rather than as proper DATE / TIMESTAMP types.
Snowflake's DATE_TRUNC / DATEDIFF / "date - date" arithmetic refuse to operate
on VARCHAR — they raise:

    SQL compilation error: Function DATE_TRUNC does not support VARCHAR(...)
    argument type

To stay robust regardless of how the warehouse models a column, every query
below wraps date/timestamp references in TRY_TO_DATE / TRY_TO_TIMESTAMP. These
casts are no-ops if the column is already DATE/TIMESTAMP and parse leniently
when the column is VARCHAR.

Each query is parameterised with two date placeholders:
    {start}   inclusive (e.g. '2024-05-01')
    {end}     exclusive (e.g. '2026-05-01')
and (where relevant) {clinic_filter} which is either '' (no filter) or a
fragment such as "AND v.CLINIC IN (1,2,3)".

All amount columns are returned as KSh (Kenyan Shillings).
"""

from textwrap import dedent

# ──────────────────────────────────────────────────────────────────────────────
# 1. DAILY REVENUE TREND
# ──────────────────────────────────────────────────────────────────────────────
DAILY_REVENUE = dedent("""
    WITH paid AS (
        SELECT
            p.created_at::DATE                                          AS revenue_date,
            v.CLINIC                                                    AS clinic_id,
            'mixed'                                                     AS payment_mode,
            CASE WHEN v.SCHEME IS NULL THEN 'cash' ELSE 'insurance' END AS payer_type,
            SUM(COALESCE(p.AMOUNT, 0))                                  AS gross_amount,
            SUM(COALESCE(p.DISCOUNT, 0))                                AS discount_amount,
            0                                                           AS waiver_amount,
            0                                                           AS vat_amount,
            COUNT(DISTINCT p.PATIENT)                                   AS unique_patients,
            COUNT(*)                                                    AS receipt_count
        FROM FINANCE_EVALUATION_PAYMENTS p
        LEFT JOIN (
            SELECT PAYMENT, MIN(VISIT) AS VISIT
            FROM FINANCE_EVALUATION_PAYMENT_DETAILS
            WHERE VISIT IS NOT NULL
            GROUP BY PAYMENT
        ) pd ON pd.PAYMENT = p.ID
        LEFT JOIN EVALUATION_VISITS v
               ON v.ID = COALESCE(p.VISIT, pd.VISIT)
        WHERE p.created_at >= '{start}'
          AND p.created_at <  '{end}'
          {clinic_filter}
        GROUP BY 1, 2, 3, 4
    )
    SELECT
        revenue_date,
        clinic_id,
        payment_mode,
        payer_type,
        gross_amount,
        discount_amount,
        waiver_amount,
        vat_amount,
        gross_amount - discount_amount - waiver_amount AS net_amount,
        unique_patients,
        receipt_count,
        gross_amount / NULLIF(receipt_count, 0)        AS avg_receipt_value
    FROM paid
    ORDER BY revenue_date, clinic_id
""")

# ──────────────────────────────────────────────────────────────────────────────
# 2. REVENUE BY SERVICE LINE
# ──────────────────────────────────────────────────────────────────────────────
REVENUE_BY_SERVICE_LINE = dedent("""
    SELECT
        DATE_TRUNC('MONTH', TRY_TO_TIMESTAMP(i.CREATED_AT))::DATE   AS revenue_month,
        v.CLINIC                                             AS clinic_id,
        COALESCE(INITCAP(ii.ITEM_TYPE), 'other')             AS service_line,
        COALESCE(INITCAP(ii.item_name), 'other')             AS item_name,
        COUNT(DISTINCT i.ID)                                 AS invoices,
        COUNT(DISTINCT i.PATIENT_ID)                         AS patients,
        SUM(ii.AMOUNT)                                       AS gross_revenue,
        SUM(ii.UNITS)                                        AS units_sold,
        AVG(ii.PRICE)                                        AS avg_unit_price,
        SUM(ii.AMOUNT)
            / NULLIF(COUNT(DISTINCT i.PATIENT_ID), 0)        AS arpu
    FROM FINANCE_INVOICES      i
    JOIN FINANCE_INVOICE_ITEMS ii ON ii.INVOICE_ID = i.ID
    LEFT JOIN EVALUATION_VISITS v  ON v.ID = i.VISIT
    WHERE i.CREATED_AT >= '{start}'
      AND i.CREATED_AT <  '{end}'
      {clinic_filter}
    GROUP BY 1, 2, 3, 4
    HAVING revenue_month IS NOT NULL
    ORDER BY 1, gross_revenue DESC
""")

# ──────────────────────────────────────────────────────────────────────────────
# 4. PAYMENT MODE MIX
# ──────────────────────────────────────────────────────────────────────────────
PAYMENT_MODE_MIX = dedent("""
    SELECT
        DATE_TRUNC('MONTH', TRY_TO_TIMESTAMP(CREATED_AT))::DATE   AS revenue_month,
        SUM(CASH_AMOUNT)                                      AS cash,
        SUM(MPESA_AMOUNT)                    AS mpesa,
        SUM(CARD_AMOUNT)                        AS card,
        SUM(CHEQUE_AMOUNT)                                    AS cheque,
        SUM(JAMBOPAY_AMOUNT)                                  AS jambopay,
        SUM(PATIENTACCOUNT_AMOUNT)                            AS account,
        SUM(0)                                    AS waiver,
        SUM(0)                                  AS giftcard,
        SUM(0) + SUM(0)              AS loyalty
    FROM FINANCE_EVALUATION_PAYMENTS
    GROUP BY 1
    HAVING revenue_month IS NOT NULL
    ORDER BY 1
""")

# ──────────────────────────────────────────────────────────────────────────────
# 5. PAYER PERFORMANCE
# ──────────────────────────────────────────────────────────────────────────────
PAYER_PERFORMANCE = dedent("""
    WITH inv AS (
        SELECT
            COALESCE(s.NAME, 'Cash / Out-of-pocket')   AS payer_name,
            i.ID                                       AS invoice_id,
            i.INVOICE_DATE               AS invoice_date,
            TRY_CAST(i.AMOUNT AS DECIMAL(18, 2))                                   AS invoice_amount,
            i.PAID                                     AS paid_amount,
            TRY_CAST(i.BALANCE AS DECIMAL(18, 2))                                  AS outstanding_amount,
            DATEDIFF('day', TRY_TO_DATE(i.INVOICE_DATE), CURRENT_DATE) AS age_days
        FROM FINANCE_INVOICES   i
        LEFT JOIN SETTINGS_INSURANCE s ON s.ID = i.SCHEME_ID
    )
    SELECT
        payer_name,
        COUNT(*)                                                   AS invoices,
        SUM(invoice_amount)                                        AS billed,
        SUM(paid_amount)                                           AS collected,
        SUM(outstanding_amount)                                    AS outstanding,
        100 * SUM(paid_amount) / NULLIF(SUM(invoice_amount), 0)    AS collection_rate_pct,
        AVG(age_days)                                              AS avg_dso,
        SUM(CASE WHEN age_days BETWEEN  0 AND 30  THEN outstanding_amount END) AS bucket_0_30,
        SUM(CASE WHEN age_days BETWEEN 31 AND 60  THEN outstanding_amount END) AS bucket_31_60,
        SUM(CASE WHEN age_days BETWEEN 61 AND 90  THEN outstanding_amount END) AS bucket_61_90,
        SUM(CASE WHEN age_days >  90              THEN outstanding_amount END) AS bucket_over_90
    FROM inv
    GROUP BY payer_name
    ORDER BY billed DESC
""")

# ──────────────────────────────────────────────────────────────────────────────
# 6. PATIENT RFM
# ──────────────────────────────────────────────────────────────────────────────
PATIENT_RFM = dedent("""
    SELECT
        p.PATIENT                                                              AS patient_id,
        MAX(TRY_TO_TIMESTAMP(p.CREATED_AT))::DATE                              AS last_receipt,
        DATEDIFF('day', MAX(TRY_TO_TIMESTAMP(p.CREATED_AT)), CURRENT_DATE)     AS recency_days,
        COUNT(DISTINCT p.RECEIPT)                                              AS frequency,
        SUM(TRY_CAST(p.AMOUNT AS DECIMAL(18, 2)))                                                          AS monetary,
        AVG(TRY_CAST(p.AMOUNT AS DECIMAL(18, 2)))                                                          AS avg_ticket,
        MIN(TRY_TO_TIMESTAMP(p.CREATED_AT))                                    AS first_receipt,
        DATEDIFF('day',
                 MIN(TRY_TO_TIMESTAMP(p.CREATED_AT)),
                 MAX(TRY_TO_TIMESTAMP(p.CREATED_AT)))                          AS lifetime_days
    FROM FINANCE_EVALUATION_PAYMENTS p
    WHERE p.PATIENT IS NOT NULL
    GROUP BY p.PATIENT
""")

# 7. TOP_ITEMS — no date columns, unchanged.

HOURLY_HEATMAP = dedent("""
    SELECT
        DAYNAME(TRY_TO_TIMESTAMP(p.CREATED_AT))     AS day_name,
        DAYOFWEEK(TRY_TO_TIMESTAMP(p.CREATED_AT))   AS day_idx,
        HOUR(TRY_TO_TIMESTAMP(p.CREATED_AT))        AS hour_of_day,
        COUNT(*)                                    AS receipts,
        SUM(TRY_CAST(p.AMOUNT AS DECIMAL(18, 2)))                               AS revenue
    FROM FINANCE_EVALUATION_PAYMENTS p
    GROUP BY 1, 2, 3
    HAVING day_idx IS NOT NULL AND hour_of_day IS NOT NULL
    ORDER BY day_idx, hour_of_day
""")

COHORT_RETENTION = dedent("""
    WITH first_visit AS (
        SELECT
            PATIENT,
            MIN(DATE_TRUNC('MONTH', TRY_TO_TIMESTAMP(CREATED_AT))) AS cohort_month
        FROM FINANCE_EVALUATION_PAYMENTS
        GROUP BY PATIENT
    ),
    monthly AS (
        SELECT
            f.cohort_month,
            DATE_TRUNC('MONTH', TRY_TO_TIMESTAMP(p.CREATED_AT))                AS active_month,
            DATEDIFF('month',
                     f.cohort_month,
                     DATE_TRUNC('MONTH', TRY_TO_TIMESTAMP(p.CREATED_AT)))      AS month_offset,
            COUNT(DISTINCT p.PATIENT)                                          AS active_patients,
            SUM(TRY_CAST(p.AMOUNT AS DECIMAL(18, 2)))                                                      AS revenue
        FROM FINANCE_EVALUATION_PAYMENTS p
        JOIN first_visit f ON f.PATIENT = p.PATIENT
        GROUP BY 1, 2, 3
    )
    SELECT * FROM monthly
    WHERE active_month IS NOT NULL
    ORDER BY cohort_month, month_offset
""")

DOCTOR_PRODUCTIVITY = dedent("""
    SELECT
        u.ID                                                              AS user_id,
        u.USERNAME                                                        AS doctor_name,
        COUNT(DISTINCT v.ID)                                              AS visits,
        COUNT(DISTINCT v.PATIENT)                                         AS unique_patients,
        SUM(TRY_CAST(p.AMOUNT AS DECIMAL(18, 2)))                                                     AS revenue_attributed,
        SUM(TRY_CAST(p.AMOUNT AS DECIMAL(18, 2))) / NULLIF(COUNT(DISTINCT v.ID), 0)                   AS arpv,
        COUNT(DISTINCT v.ID)
          / NULLIF(COUNT(DISTINCT TRY_TO_TIMESTAMP(v.CREATED_AT)::DATE), 0) AS visits_per_active_day
    FROM EVALUATION_VISITS                v
    JOIN USERS                            u ON u.ID = v.USER
    LEFT JOIN FINANCE_EVALUATION_PAYMENTS p
        ON p.VISIT = v.ID AND p.DELETED_AT IS NULL
    GROUP BY 1, 2
    HAVING visits >= 5
    ORDER BY revenue_attributed DESC NULLS LAST
    LIMIT 25
""")

LEAKAGE = dedent("""
    SELECT
        DATE_TRUNC('MONTH', TRY_TO_TIMESTAMP(CREATED_AT))::DATE   AS revenue_month,
        SUM(TRY_CAST(AMOUNT AS DECIMAL(18, 2)))                                               AS net_received,
        SUM(TRY_CAST(DISCOUNT AS DECIMAL(18, 2)))                                             AS discount,
        0                                                         AS waiver,
        SUM(TRY_CAST(DISCOUNT AS DECIMAL(18, 2)))                                             AS leakage_total,
        100.0 * SUM(TRY_CAST(DISCOUNT AS DECIMAL(18, 2)))
              / NULLIF(SUM(TRY_CAST(AMOUNT AS DECIMAL(18, 2))) + SUM(TRY_CAST(DISCOUNT AS DECIMAL(18, 2))), 0)            AS leakage_pct
    FROM FINANCE_EVALUATION_PAYMENTS
    GROUP BY 1
    HAVING revenue_month IS NOT NULL
    ORDER BY 1
""")

CLAIM_REJECTION = dedent("""
    SELECT
        DATE_TRUNC('MONTH', TRY_TO_TIMESTAMP(i.CREATED_AT))::DATE  AS revenue_month,
        s.NAME                                                     AS payer_name,
        COUNT(*)                                                   AS claims,
        SUM(TRY_CAST(i.AMOUNT AS DECIMAL(18, 2)))                                              AS billed,
        SUM(i.PAID)                                                AS collected,
        SUM(TRY_CAST(i.BALANCE AS DECIMAL(18, 2)))                                             AS outstanding,
        SUM(CASE WHEN TRY_CAST(i.BALANCE AS DECIMAL(18, 2)) > 0 THEN 1 ELSE 0 END)             AS rejected,
        SUM(CASE WHEN TRY_CAST(i.BALANCE AS DECIMAL(18, 2)) > 0 THEN TRY_CAST(i.BALANCE AS DECIMAL(18, 2)) ELSE 0 END)     AS rejected_value,
        100.0 * SUM(CASE WHEN TRY_CAST(i.BALANCE AS DECIMAL(18, 2)) > 0 THEN 1 ELSE 0 END)
              / NULLIF(COUNT(*), 0)                                AS rejection_rate_pct
    FROM FINANCE_INVOICES   i
    JOIN SETTINGS_INSURANCE s ON s.ID = i.SCHEME_ID
    GROUP BY 1, 2
    HAVING revenue_month IS NOT NULL
    ORDER BY 1, claims DESC
""")

# 14. REVENUE_CONCENTRATION — no date columns, unchanged.

ARPV_TREND = dedent("""
    WITH daily AS (
        SELECT
            TRY_TO_TIMESTAMP(p.CREATED_AT)::DATE   AS d,
            SUM(TRY_CAST(p.AMOUNT AS DECIMAL(18, 2)))                          AS revenue,
            COUNT(DISTINCT p.PATIENT)              AS visits
        FROM FINANCE_EVALUATION_PAYMENTS p
        WHERE p.PATIENT IS NOT NULL
        GROUP BY 1
    )
    SELECT
        d                                                                   AS revenue_date,
        revenue / NULLIF(visits, 0)                                         AS arpv,
        AVG(revenue / NULLIF(visits, 0))
            OVER (ORDER BY d ROWS BETWEEN  6 PRECEDING AND CURRENT ROW)     AS arpv_7d,
        AVG(revenue / NULLIF(visits, 0))
            OVER (ORDER BY d ROWS BETWEEN 27 PRECEDING AND CURRENT ROW)     AS arpv_28d
    FROM daily
    WHERE d IS NOT NULL
    ORDER BY d
""")

REVENUE_AT_RISK = dedent("""
    WITH ageing AS (
        SELECT
            TRY_CAST(i.BALANCE AS DECIMAL(18, 2)) AS BALANCE,
            DATEDIFF('day',
                     TRY_TO_TIMESTAMP(i.CREATED_AT)::DATE,
                     CURRENT_DATE)                              AS age_days
        FROM FINANCE_INVOICES i
        WHERE TRY_CAST(i.BALANCE AS DECIMAL(18, 2)) > 0
          AND i.DELETED_AT IS NULL
          AND i.STATUS NOT IN (3, 4)
          AND TRY_TO_TIMESTAMP(i.CREATED_AT) IS NOT NULL
    )
    SELECT
        CASE
            WHEN age_days <= 30  THEN '0-30 days'
            WHEN age_days <= 60  THEN '31-60 days'
            WHEN age_days <= 90  THEN '61-90 days'
            WHEN age_days <= 180 THEN '91-180 days'
            ELSE '180+ days'
        END                                              AS age_bucket,
        COUNT(*)                                         AS invoices,
        SUM(BALANCE)                                     AS at_risk,
        AVG(age_days)                                    AS avg_age_days,
        SUM(BALANCE *
            POWER(0.97,
                  GREATEST(0, (age_days - 30) / 30.0)))  AS expected_collection
    FROM ageing
    GROUP BY age_bucket
    ORDER BY MIN(age_days)
""")


TOP_ITEMS = dedent("""
    SELECT
        ii.ITEM_NAME                         AS item_name,
        ii.ITEM_TYPE                         AS category,
        COUNT(DISTINCT ii.INVOICE_ID)        AS invoices,
        SUM(ii.UNITS)                        AS units,
        SUM(ii.AMOUNT)                       AS gross_revenue,
        AVG(ii.PRICE)                        AS avg_price
    FROM FINANCE_INVOICE_ITEMS ii
    WHERE ii.item_type = 'prescription'
    GROUP BY 1, 2
    ORDER BY gross_revenue DESC
    LIMIT 50
""")



REVENUE_CONCENTRATION = dedent("""
    WITH per_payer AS (
        SELECT
            COALESCE(s.NAME, 'Cash')           AS payer,
            SUM(TRY_CAST(i.AMOUNT AS DECIMAL(18, 2)))                      AS amt,
            SUM(TRY_CAST(i.AMOUNT AS DECIMAL(18, 2))) /
              SUM(SUM(TRY_CAST(i.AMOUNT AS DECIMAL(18, 2)))) OVER ()       AS share
        FROM FINANCE_INVOICES        i
        LEFT JOIN SETTINGS_INSURANCE s ON s.ID = i.SCHEME_ID
        WHERE TRY_TO_TIMESTAMP(i.CREATED_AT) >= DATEADD('month', -12, CURRENT_DATE)
        GROUP BY 1
    )
    SELECT
        payer,
        amt,
        100 * share                                                   AS share_pct,
        100 * SUM(share)
              OVER (ORDER BY share DESC
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cumulative_pct,
        SUM(POWER(share * 100, 2)) OVER ()                            AS hhi_index
    FROM per_payer
    ORDER BY share DESC
""")

# ──────────────────────────────────────────────────────────────────────────────
# REVENUE LEAKAGE QUERIES
# Static queries (no date parameters) — they return current open balances for
# six operational leakage vectors: dispensed-but-unpaid pharmacy items,
# unbilled consumables without approved waivers, ward charges not yet invoiced,
# uncollected co-payments, credit notes / exemptions, and insurance tariff gaps.
# ──────────────────────────────────────────────────────────────────────────────

DISPENSED_UNPAID = dedent("""
    WITH dispensed_unpaid AS (
        SELECT
            ied.visit                         AS visit_id,
            v.created_at::DATE                AS visit_date,
            v.payment_mode,
            COUNT(ied.id)                     AS dispensing_records,
            SUM(ied.amount)                   AS dispensed_value
        FROM INVENTORY_EVALUATION_DISPENSING ied
        JOIN EVALUATION_VISITS v ON v.id = ied.visit
        WHERE ied.payment_status = 0
          AND v.deleted_at IS NULL
        GROUP BY 1, 2, 3
        HAVING SUM(ied.amount) IS NOT NULL
    )
    SELECT SUM(dispensed_value) AS total_dispensed_unpaid
    FROM dispensed_unpaid
""")

UNBILLED_CONSUMABLES = dedent("""
    WITH unbilled AS (
        SELECT
            ec.visit_id,
            v.created_at::DATE                AS visit_date,
            v.payment_mode,
            ip.name                           AS product,
            ec.quantity,
            TRY_CAST(ec.price AS DECIMAL(18, 2)) AS price,
            TRY_CAST(ec.amount AS DECIMAL(18, 2)) AS amount,
            u.username                        AS added_by
        FROM EVALUATION_CONSUMABLES ec
        JOIN EVALUATION_VISITS v      ON v.id   = ec.visit_id
        JOIN INVENTORY_PRODUCTS ip    ON ip.id  = ec.product_id
        LEFT JOIN USERS u             ON u.id   = ec.user_id
        LEFT JOIN FINANCE_WAIVERS fw
            ON fw.patient_id = v.patient
           AND fw.invoice_id = ec.invoice_id
           AND fw.status = 1
        WHERE ec.bill      = 0
          AND ec.cancelled = 0
          AND ec.deleted_at IS NULL
          AND fw.id IS NULL
    )
    SELECT SUM(amount) AS total_unbilled_consumables
    FROM unbilled
""")

WARD_CHARGES_UNINVOICED = dedent("""
    WITH ward_gap AS (
        SELECT
            ivr.visit_id,
            SUM(ivr.amount)                                          AS total_ward_charges,
            SUM(COALESCE(fii.amount, 0))                             AS total_invoiced_ward,
            SUM(ivr.amount) - SUM(COALESCE(fii.amount, 0))          AS gap
        FROM INPATIENT_VISIT_REBATES ivr
        LEFT JOIN FINANCE_INVOICE_ITEMS fii
            ON fii.invoice_id = ivr.invoice_id
           AND fii.category IN ('Nursing', 'MEDSURG', 'MATERNITY', 'Dialysis')
        WHERE ivr.cancelled  = 0
          AND ivr.deleted_at IS NULL
        GROUP BY 1
        HAVING (SUM(ivr.amount) - SUM(COALESCE(fii.amount, 0))) > 0
    )
    SELECT SUM(gap) AS total_ward_uninvoiced
    FROM ward_gap
""")

UNPAID_COPAY = dedent("""
    SELECT
        si.name                       AS insurer,
        COUNT(fc.id)                  AS uncollected_count,
        SUM(fc.amount)                AS total_uncollected_copay,
        AVG(fc.amount)                AS avg_copay_due
    FROM FINANCE_COPAY fc
    JOIN SETTINGS_INSURANCE si ON si.id = fc.company_id
    WHERE fc.payment_id IS NULL
      AND fc.deleted_at IS NULL
    GROUP BY 1
    ORDER BY total_uncollected_copay DESC
""")

INVOICE_EXEMPTIONS = dedent("""
    SELECT
        COALESCE(u.username, 'Unknown') AS user_name,
        COUNT(fi.id)                    AS invoice_count,
        SUM(TRY_CAST(fi.exemption_amount AS DECIMAL(18, 2)))        AS total_exemptions,
        SUM(TRY_CAST(fi.credit_amount AS DECIMAL(18, 2)))           AS total_credits,
        MIN(fi.invoice_date)            AS earliest,
        MAX(fi.invoice_date)            AS latest
    FROM FINANCE_INVOICES fi
    LEFT JOIN USERS u ON u.id = fi.user_id
    WHERE fi.deleted_at IS NULL
      AND (TRY_CAST(fi.exemption_amount AS DECIMAL(18, 2)) > 0 OR TRY_CAST(fi.credit_amount AS DECIMAL(18, 2)) > 0)
    GROUP BY 1
    ORDER BY total_credits DESC
    LIMIT 20
""")

CREDIT_NOTES_DETAIL = dedent("""
    SELECT
        fi.invoice_date,
        fi.invoice_no,
        fi.patient_name,
        fi.patient_no,
        fi.exemption_amount,
        fi.credit_amount,
        fi.credit_note_number,
        fi.credit_note_reason
    FROM FINANCE_INVOICES fi
    WHERE fi.deleted_at IS NULL
      AND (TRY_CAST(fi.exemption_amount AS DECIMAL(18, 2)) > 0 OR TRY_CAST(fi.credit_amount AS DECIMAL(18, 2)) > 0)
    ORDER BY TRY_CAST(fi.credit_amount AS DECIMAL(18, 2)) DESC
    LIMIT 200
""")

PRICE_DISCREPANCY = dedent("""
    SELECT
        SUM(CASE WHEN (epp.insurance_charge - fepd.price) > 0
                 THEN (epp.insurance_charge - fepd.price) END)       AS total_undercharged,
        SUM(CASE WHEN (epp.insurance_charge - fepd.price) < 0
                 THEN ABS(epp.insurance_charge - fepd.price) END)    AS total_overcharged,
        COUNT(CASE WHEN (epp.insurance_charge - fepd.price) > 0
                   THEN 1 END)                                       AS undercharged_lines,
        COUNT(CASE WHEN (epp.insurance_charge - fepd.price) < 0
                   THEN 1 END)                                       AS overcharged_lines,
        COUNT(CASE WHEN (epp.insurance_charge - fepd.price) = 0
                   THEN 1 END)                                       AS correctly_billed_lines
    FROM FINANCE_EVALUATION_PAYMENT_DETAILS fepd
    JOIN EVALUATION_INVESTIGATIONS  ei  ON ei.id  = fepd.investigation
    JOIN EVALUATION_PROCEDURES      ep  ON ep.id  = ei.procedure
    JOIN EVALUATION_PROCEDURE_PRICES epp
        ON epp.evaluation_procedure_id = ep.id
    WHERE fepd.deleted_at IS NULL
      AND CAST(epp.status AS VARCHAR) IN ('1', 'true')
""")

# Map used by the data layer's _run_static helper.
REVENUE_LEAK_QUERIES = {
    "dispensed_unpaid":        DISPENSED_UNPAID,
    "unbilled_consumables":    UNBILLED_CONSUMABLES,
    "ward_charges_uninvoiced": WARD_CHARGES_UNINVOICED,
    "unpaid_copay":            UNPAID_COPAY,
    "invoice_exemptions":      INVOICE_EXEMPTIONS,
    "credit_notes_detail":     CREDIT_NOTES_DETAIL,
    "price_discrepancy":       PRICE_DISCREPANCY,
}

# ──────────────────────────────────────────────────────────────────────────────
# 17. WEEKLY GROSS PROFIT
# ──────────────────────────────────────────────────────────────────────────────
# Convenience map for the data layer.
ALL_QUERIES = {
    "daily_revenue":           DAILY_REVENUE,
    "revenue_by_service_line": REVENUE_BY_SERVICE_LINE,
    "payment_mode_mix":        PAYMENT_MODE_MIX,
    "payer_performance":       PAYER_PERFORMANCE,
    "patient_rfm":             PATIENT_RFM,
    "top_items":               TOP_ITEMS,
    "hourly_heatmap":          HOURLY_HEATMAP,
    "cohort_retention":        COHORT_RETENTION,
    "doctor_productivity":     DOCTOR_PRODUCTIVITY,
    "leakage":                 LEAKAGE,
    "claim_rejection":         CLAIM_REJECTION,
    "revenue_concentration":   REVENUE_CONCENTRATION,
    "arpv_trend":              ARPV_TREND,
    "revenue_at_risk":         REVENUE_AT_RISK,
}


def render(query_name: str, *, start: str, end: str, clinic_filter: str = "") -> str:
    """Return a fully-formatted SQL string ready to execute on Snowflake."""
    template = ALL_QUERIES[query_name]
    return template.format(start=start, end=end, clinic_filter=clinic_filter)