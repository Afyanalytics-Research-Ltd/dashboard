# Internal metrics dashboard on Databend

Audit of `afya_internal_metrics.py` (Overview, Patient counts, Discovery) for the move from Snowflake to Databend,
30 Nov 2026. Objects and data were verified against the live Databend workspace with the DBA's read-only login.

## How the dashboard reaches Databend

The dashboard keeps writing Snowflake SQL. It connects through the platform's hybrid connector
(`afya_backends.warehouse`, via `snowflake_service.SnowflakeClient`), which on Databend maps
`HOSPITALS.<schema>.<table>` to `<schema>.<table>` and rewrites Snowflake-only SQL before running it over Databend's
HTTP handler.

`afya_metrics/data.py` pins the connector to one warehouse for this dashboard with `AFYA_METRICS_WAREHOUSE`:

| Value | Reads and writes go to |
| --- | --- |
| `databend` (default) | Databend, whatever the platform switch says |
| `snowflake` | Snowflake |
| `platform` | whichever System Settings -> Data warehouse names |

It connects with its own schema (`ANALYTICS`), so the connector never switches to or creates another database.
The deployment needs `DATABEND_HTTP_URL`, `DATABEND_USER` and `DATABEND_PASSWORD` in the Streamlit container's
environment, and a network path from that container to Databend's HTTP port.

## Objects used

| Snowflake object | Used by | Access | Databend object | Verified |
| --- | --- | --- | --- | --- |
| `HOSPITALS.ANALYTICS.AFYA_WEEKLY_METRICS` | Overview, Update dialog | read, write | `ANALYTICS.AFYA_WEEKLY_METRICS` | 2 rows, columns match |
| `HOSPITALS.ANALYTICS.AFYA_PATIENT_COUNTS` | Patient counts, Overview UPDs | read | `ANALYTICS.AFYA_PATIENT_COUNTS` | 15 rows, counted 9 Nov |
| `HOSPITALS.ANALYTICS.AFYA_PATIENT_RECORD_RECEIPTS` | Patient counts (periods, chart) | read | `ANALYTICS.AFYA_PATIENT_RECORD_RECEIPTS` | 17 rows |
| `HOSPITALS.ANALYTICS.AFYA_HMIS_PATIENT_COUNTS` | Patient counts (HMIS rows, flags, arrivals) | read | `ANALYTICS.AFYA_HMIS_PATIENT_COUNTS` | live; 18 Nov run identical to Snowflake |
| `HOSPITALS.ANALYTICS.AFYA_PATIENT_DISCOVERY_QUESTIONS` | Discovery | read | `ANALYTICS.AFYA_PATIENT_DISCOVERY_QUESTIONS` | 19 rows |
| `HOSPITALS.ANALYTICS.AFYA_PATIENT_DISCOVERY_STATEMENTS` | Discovery | read, write | `ANALYTICS.AFYA_PATIENT_DISCOVERY_STATEMENTS` | 37 rows |
| `HOSPITALS.ANALYTICS.AFYA_PATIENT_COUNT_SOURCES` | Discovery (registration) | read, write | `ANALYTICS.AFYA_PATIENT_COUNT_SOURCES` | 26 rows |

All seven exist on Databend with every column the dashboard uses. No views are used.

## SQL compatibility

The connector's translator (`afya_backends.warehouse.sql_translate`) was run on all 11 reads and 3 writes the
dashboard issues; every one translates correctly:

| Snowflake | Translated for Databend |
| --- | --- |
| `HOSPITALS.ANALYTICS.X`, unquoted uppercase names | `"ANALYTICS"."X"`, names quoted to keep their case |
| `MAX_BY(a, b)` | `ARG_MAX(a, b)` |
| `CONVERT_TIMEZONE('UTC', tz, x)` | `CONVERT_TIMEZONE(tz, x)` (sessions run in UTC) |
| `::TIMESTAMP_NTZ` | `CAST(… AS TIMESTAMP)` |
| `ALTER SESSION SET …` | skipped |
| `QUALIFY`, `IFF`, `DATEADD`, `LAG`, `PARSE_JSON`, `NOT EXISTS`, parameters | unchanged |

The Patient counts tab was then run through the dashboard's own code with every query translated by the connector
and executed on Databend (HMIS run of 30 Nov 2026, 15:53 EAT). Every figure equals the same total computed directly
in SQL:

| Check | Patient Records / UPDs |
| --- | --- |
| All time (Warehouse + Production) | 2,152,288 / 907,095, 368 sources |
| This quarter, Last 30 days | 615,492 / 288,282 |
| Custom 1–30 Jun | 353,608 / 71,038 (also equal to the Snowflake dashboard) |
| Warehouse only | 1,536,796 / 618,813, 10 sources |
| + Migrate | UPDs 1,125,558, with the overlap warning |
| Search, masked codes, flags | F-0069 found; one bulk-load flag (a new facility) |

The Overview and Discovery tabs read with the same queries and were checked earlier the same way.

## Open issues

1. **Saving is out of scope for now.** The Update dialog, Discovery answers and dataset registration write to three
   `ANALYTICS` tables and will show "Couldn't save" until the app's Databend login may write there. They were
   translated but not run.
2. **Warehouse patient counts are frozen at 9 Nov.** `AFYA_PATIENT_COUNTS` and `AFYA_PATIENT_RECORD_RECEIPTS` are
   filled by the Snowflake procedure `AFYA_REFRESH_PATIENT_COUNTS`, which has no Databend version.
3. **Discovery questions are frozen at 9 Nov.** The discovery job still runs on Snowflake.
4. **HMIS feed gap:** no production runs between 18 Nov 20:15 and 27 Nov 11:48 EAT.
5. **The connector's HTTP transport was not exercised locally.** The DBA's SSH user may not forward to Databend's HTTP
   port ("administratively prohibited"), so the test ran the connector's translated SQL over the MySQL port, whose
   session settings match the connector's (PostgreSQL dialect, UTC, case-sensitive quoted names).
6. **Speed.** The two HMIS reads take several seconds on Databend (833k rows, about 94k more a day); results are
   cached for 10 minutes.
