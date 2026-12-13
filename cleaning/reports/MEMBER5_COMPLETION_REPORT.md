# Member 5 completion report — REAL

All mandatory Member 5 requirements passed execution and verification. Completion: YES.

| Requirement | Implementation evidence | Execution evidence | Output file | Validation result | Status | Remaining issue |
| --- | --- | --- | --- | --- | --- | --- |
| Inspect specifications and delivered sources | Archived code, dictionary, PDF and provenance | Git blob/SHA-256 verified; actual merge rules inspected | cleaning/reports/real_delivery_provenance.json | Verified | PASS |  |
| Evaluate all seven quality dimensions | part_a_cleaning.py | 7 dimensions with metrics and limits | data/processed/part_a_seven_dimensions.csv | Verified | PASS |  |
| StateHoliday and source column names | part_a_cleaning.py | A01: affected=1060527; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A01.png | Verified | PASS |  |
| Date parsing | part_a_cleaning.py | A02: affected=1058297; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A02.png | Verified | PASS |  |
| Closed days with zero sales | part_a_cleaning.py | A03: affected=172817; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A03.png | Verified | PASS |  |
| Open days with zero sales | part_a_cleaning.py | A04: affected=54; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A04.png | Verified | PASS |  |
| Missing dates: two independent scopes | part_a_cleaning.py | A05: affected=33121; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A05.png | Verified | PASS |  |
| Missing competition distance (stores) | part_a_cleaning.py | A06: affected=3; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A06.png | Verified | PASS |  |
| Unknown competition opening dates (stores) | part_a_cleaning.py | A07: affected=354; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A07.png | Verified | PASS |  |
| Suspicious competition years (stores) | part_a_cleaning.py | A08: affected=2; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A08.png | Verified | PASS |  |
| Promo2 structural missingness (stores) | part_a_cleaning.py | A09: affected=544; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A09.png | Verified | PASS |  |
| PromoInterval spelling (stores) | part_a_cleaning.py | A10: affected=106; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A10.png | Verified | PASS |  |
| Missing test Open | part_a_cleaning.py | A11: affected=11; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A11.png | Verified | PASS |  |
| Duplicate, domain and integrity checks | part_a_cleaning.py | A12: affected=0; full run | data/processed/cleaning_log.csv; cleaning/figures/part_a/A12.png | Verified | PASS |  |
| Full Part A rerun and read-back | run_all; parquet_roundtrip | {'train': 1017209, 'test': 41088, 'store': 1115} | data/processed/rossmann_clean.parquet | Verified | PASS |  |
| Part B duplicate_row | Independent cleaner | expected=1000; detected=1000; repaired=1000; partial=0; unresolved=0 | data/processed/error_reconciliation.csv | Verified | PASS |  |
| Part B category_label | Independent cleaner | expected=2000; detected=2000; repaired=2000; partial=0; unresolved=0 | data/processed/error_reconciliation.csv | Verified | PASS |  |
| Part B missing_day | Independent cleaner | expected=500; detected=500; repaired=500; partial=0; unresolved=0 | data/processed/error_reconciliation.csv | Verified | PASS |  |
| Part B missing_discount | Independent cleaner | expected=1000; detected=1000; repaired=1000; partial=0; unresolved=0 | data/processed/error_reconciliation.csv | Verified | PASS |  |
| Part B negative_units | Independent cleaner | expected=200; detected=200; repaired=200; partial=0; unresolved=0 | data/processed/error_reconciliation.csv | Verified | PASS |  |
| Full REAL execution and required schema | Partitioned run + source comparison | 6103754 raw -> 6103254 clean; 32 columns | data/processed/sales_clean.parquet | Verified | PASS |  |
| Natural/injected gap distinction and complete recovery | Authoritative-key anti-join | {'error_type': 'missing_day', 'expected_count': 500, 'detected_count': 500, 'repaired_count': 500, 'partially_repaired_count': 0, 'quarantined_count': 0, 'unresolved_count': 0, 'difference': 0, 'detection_rate': 1.0, 'repair_rate': 1.0, 'status': 'PASS', 'explanation': 'Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit.'} | data/processed/sales_missing_days_audit.csv | Verified | PASS |  |
| Stockout preservation and target-specific flags | handle_stockout_days | 112889 stockouts retained | data/processed/sales_clean.parquet | Verified | PASS |  |
| Weather integration with original lineage | align_authoritative_weather | 6084083 rows refreshed; final source equality | data/processed/weather_lineage_audit.csv | Verified | PASS |  |
| No silent unresolved invalid records | Strict staging + quarantine | [] | data/processed/part_b_final_validation.json | Verified | PASS |  |
| Every step logged in exact official schema | Audit; overwrite not append | 21 unique steps; no MOCK entries | data/processed/cleaning_log.csv | Verified | PASS |  |
| Every step has before/after visual evidence | visualization.py | 27 official PNGs | cleaning/figures | Verified | PASS |  |
| Unit/integration tests | cleaning/tests | {'passed': 55, 'failed': 0, 'errors': 0, 'skipped': 0, 'duration_seconds': 2.689003299921751} | cleaning/reports/pytest_results.xml | Verified | PASS |  |
| Fresh-kernel REAL notebook | notebook.py; hash-verified context | {'status': 'PASS', 'executed_code_cells': 16, 'duration_seconds': 5.3300408001523465, 'working_directory': 'C:\\Users\\Admin\\OneDrive\\Desktop\\Project BA\\retail-demand'} | cleaning/Cleaning.ipynb | Verified | PASS |  |
| README with actual results, decisions and feature ideas | real_reporting.py | Generated from current execution | cleaning/README.md | Verified | PASS |  |
| Original raw/upstream/other members unchanged | SHA-256 and Git review | Current-run before/after hashes agree | cleaning/reports/run_input_hashes_before.json; run_input_hashes_after.json | Verified | PASS |  |
| All mandatory artifacts readable and official | Final artifact checks | PASS | cleaning/reports/deliverable_inventory.json | Verified | PASS |  |
| Measured full-data runtime and memory | MemoryMonitor | 179.243s; peak RSS 1366269952 bytes | cleaning/reports/execution_manifest.json | Verified | PASS |  |
| Portable pandas handoff | README load example | PASS | cleaning/README.md | Verified | PASS |  |

External accuracy/freshness limitations, natural gaps and unknown dates are documented; their required evaluation is complete. No commit or push is performed. Historical MOCK artifacts are excluded from official counts.
