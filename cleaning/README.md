# Member 5: Data Quality and Cleaning

Pham Trung Hieu — Business Analytics, Module 3, Checkpoint 1.

## Scope and current status

Part A executes on the full original Kaggle files. Part B uses shared cleaning functions for MOCK and REAL data. Latest execution mode: **MOCK**. Official Part B execution is BLOCKED — UPSTREAM DATA: Member 3 sales_synthetic_raw.parquet and injected_errors.csv are absent. MOCK outputs are development evidence only.

No commit or push is performed. All changes belong to Member 5. Original files are checked using SHA-256 before and after execution.

## Inputs and authoritative specifications

- `docs/WORK_SPLIT.md`, `docs/DATA_DICTIONARY.md`, project announcement PDF and `data_generation/products.py` govern this implementation.
- Full raw `train.csv`, `test.csv`, `store.csv`, `store_states.csv`, `sample_submission.csv`.
- `data/synthetic/category_master.csv` and `sales_category_daily.parquet` (full streaming profile in `reports/upstream_profile.json`).
- REAL requires `sales_synthetic_raw.parquet` and aggregate `injected_errors.csv`. Optional verified inventory and weather sources support missing-record recovery. Supplier metadata is not required for cleaning.
- MOCK public sources, raw fixture, reference and injection manifest reside only in `data/synthetic/mock_member5/`.

The original repository README contains only its title. DATA_DICTIONARY currently describes Member 2 columns only; inventory and weather rules come from WORK_SPLIT. Upstream dates are strings; cleaned dates are midnight timestamps with YYYY-MM-DD semantics. The requested StateHoliday reference count 131,072 depends on mixed CSV chunk inference: explicit full-column string normalization is applied to all records; it is not claimed as a detected corruption count.

## Structure

`config.py` defines relative paths and schemas; `quality_checks.py` implements shared contracts; `part_a_cleaning.py` and `part_b_cleaning.py` hold cleaning functions; `mock_generator.py` builds development inputs; `audit.py` and `visualization.py` create evidence; `run_part_a.py`, `run_part_b.py`, `run_all.py` are entry points. `notebook.py` builds and executes `Cleaning.ipynb`. Tests, figures and reports are under this folder.

## Environment and commands (PowerShell, repository root)

```powershell
python -m venv cleaning/.venv
./cleaning/.venv/Scripts/python.exe -m pip install -r cleaning/requirements.txt
./cleaning/.venv/Scripts/Activate.ps1
python -m cleaning.run_part_a
python -m cleaning.run_part_b --mode mock
python -m cleaning.run_part_b --mode real
python -m cleaning.run_all --mode auto --execute-notebook
python -m pytest cleaning/tests -v
```

Activation is optional: prefix commands with `./cleaning/.venv/Scripts/python.exe`. On this machine the dedicated environment uses `--system-site-packages` to reuse installed compatible packages; pypdf was installed into it. Tested Python: 3.13.1. Exact package versions are recorded in `reports/environment.json` and `requirements.lock.txt`. Parquet write/read checks run automatically. Matplotlib uses Agg and figures are 220 DPI.

Select `cleaning/.venv/Scripts/python.exe` as the VS Code notebook interpreter. The runner creates a repository-local Jupyter kernel specification; no global kernel registration is needed. Restart/Run All invokes the production functions directly, never the recursive notebook runner. Root and cleaning working directories are supported. Tests use fresh repository-local temporary directories because this Windows account has restricted TEMP permissions.

## Part A: actual results

| input | rows |
| --- | --- |
| train | 1017209 |
| test | 41088 |
| store | 1115 |
| store_states | 1115 |
| sample_submission | 41088 |

Clean output rows: training **1,017,209**, test **41,088**, store **1,115**. No observed sales rows were removed. Training covers ['2013-01-01', '2015-07-31']; test covers ['2015-08-01', '2015-09-17']. Store coverage: {'train': 1115, 'test': 856, 'states': 12}.

- Closed-day zero-sales rows retained and excluded from demand training: **172,817**.
- Open-day zero-sales rows retained: **54**.
- Competition-distance median: **2325 metres**, from unique stores; imputed stores: [291, 622, 879].
- Suspicious years at stores [146, 815] became unknown; original year/month retained. Unknown opening dates after treatment: **356 stores**.
- Test Open inferred: **11 rows**, with original IDs and row count preserved. Method and support are in `rossmann_test_open_audit.csv`. Majority ties resolve to closed; insufficient store history falls back to closed Sundays/state holidays, open otherwise. This is inference, not verified ground truth.
- Potential high-sales IQR outliers retained: **26694**. Store heterogeneity and promotions make global IQR extremes insufficient evidence for deletion.

Separate missing-date scopes (no zero filling):

| scope | stores | days |
| --- | --- | --- |
| full_history | 181 | 33121 |
| specified_2014_h2 | 180 | 33120 |

The additional full-history gap is store 988 on 2013-01-01. It is outside the specified July–December 2014 interval, so the two scope totals must not be combined.

## Seven dimensions

| dimension | definition | checks | before | after | status | limitations |
| --- | --- | --- | --- | --- | --- | --- |
| accuracy | Agreement with reality | Closed positive sales; weekday proxy | 0 | 0 | not-verifiable | Internal checks pass; no external ground truth. |
| completeness | Required information is present | Distance missing stores + Open missing test rows | 14 | 0 | partial | Unknown competition dates and 33121 missing store-days remain. |
| consistency | Representations and rules agree | Sept labels + suspicious opening years | 108 | 0 | pass | Structural Promo2 absence is intentionally preserved. |
| timeliness | Coverage and availability fit purpose | Full historical missing store-days | 33121 | 33121 | partial | Historical window 2013-01-01 to 2015-07-31; ingestion latency/freshness not verifiable. |
| validity | Values satisfy declared domains | Missing required test Open | 11 | 0 | pass | Historical training/test windows checked; unknown metadata remains nullable. |
| uniqueness | One record per business key | Input duplicate keys | 0 | 0 | pass | No observations removed. |
| integrity | Relationships preserve keys and grain | Orphan stores and join row inflation | 0 | 0 | pass | Store/state joins validated many-to-one. |

Accuracy is not externally proven. Completeness remains partial because unknown metadata and historical gaps remain. Historical coverage is measured, but source delivery latency/freshness is not verifiable. Nullable structural fields are not counted as invalid observations. All final implemented domain/key/join checks report zero violations.

## Part A decision and before/after table

| step | problem | rule | rows_affected | value_before | value_after | reason |
| --- | --- | --- | --- | --- | --- | --- |
| A01 | StateHoliday and source column names | Validate string holiday labels 0/a/b/c; convert CamelCase to snake_case in train/test/store/state tables | 1060527 | {'holiday_dtype': 'object', 'non_snake_source_columns': 29} | {'holiday_dtype': 'string', 'non_snake_source_columns': 0} | Affected count is source-row occurrences across four tables. CSV type inference is parser-dependent; 131072 is not a reproducible corruption count. |
| A02 | Date parsing | Parse exact ISO dates; reject invalid dates | 1058297 | text | datetime64 | Date semantics and weekday validation |
| A03 | Closed days with zero sales | Preserve rows; mark demand unobserved and training ineligible | 172817 | 172817 | 172817 | Sales during closure do not measure demand |
| A04 | Open days with zero sales | Preserve as potentially valid zero sales | 54 | 54 | 54 | No evidence supports replacing or deleting observations |
| A05 | Missing dates: two independent scopes | Audit intervals; do not fill sales | 33121 | {'full_history': 33121, 'specified_2014_h2': 33120} | {'full_history': 33121, 'specified_2014_h2': 33120} | Natural gaps remain unobserved |
| A06 | Missing competition distance (stores) | Median across unique stores; add flag | 3 | 3 | 0 | Median=2325.0 metres; avoids sales-row weighting |
| A07 | Unknown competition opening dates (stores) | Keep nullable month/year and unknown flag | 354 | 354 | 354 | Missing knowledge cannot be inferred reliably |
| A08 | Suspicious competition years (stores) | 1900/1961 -> unknown month and year; preserve originals | 2 | 2 | 0 | WORK_SPLIT marks these suspicious; no reliable correction available |
| A09 | Promo2 structural missingness (stores) | Preserve not-applicable values and applicability flag | 544 | 544 | 544 | Non-participants do not have a promotion start date |
| A10 | PromoInterval spelling (stores) | Sept -> Sep; validate month tokens | 106 | 106 | 0 | Equivalent month abbreviation; same schedule |
| A11 | Missing test Open | Historical store weekday/holiday majority; deterministic fallback | 11 | 11 | 0 | Uses training opening patterns, never future Sales |
| A12 | Duplicate, domain and integrity checks | Unique keys and validated many-to-one joins; fail on invalid values | 0 | 0 | 0 | Joins preserve row count; no duplicate or invalid observations found |

## Part B schema and rules

Business key: `store, category_id, date`. Required sales fields: `store, date, open, category_id, promo, discount_pct, demand_eur, units_demand`. Required inventory fields: `stock_start, units_delivered, units_sold, stock_end, is_stockout`. Required location/weather fields: `state, temp_c, rain_mm, is_rainy`. Additional upstream columns are preserved; fields unavailable for a restored record remain null.

Canonical categories come from category_master. Only formatting changes are mapped; no fuzzy matching. Discounts are percentage points: high sensitivity 20–30, medium 10–20, low 5–10; no promo means zero. Missing promo discounts use valid promo-only category medians, then the sensitivity midpoint if no usable observations exist. This is statistical repair, not recovery of the exact original random discount. Refit imputation statistics inside training folds for model evaluation.

AUTO uses REAL only when both official input files exist. If neither exists, it generates MOCK. A partial official delivery raises an error. Invalid REAL data never triggers a MOCK fallback. REAL uses all stores in 25-store partitions, one global discount-median scan, vectorized joins and one Parquet writer; it does not sample or construct a Cartesian calendar. Full-scale REAL performance is **NOT VERIFIED**.

## MOCK methodology

The fixture uses real Member 2 observations for stores 1–20 throughout 2014, all six categories and actual store-state mappings. Natural source gaps remain. Seed 42 controls lead-time variation, late orders, weather and disjoint error targets. Category corruptions change only formatting. Missing discounts target promo rows; negative units target positive units_sold.

Initial stock is 14 times the first 28 observed days' mean demand (a fixture initialization assumption, not a predictive feature). Each Monday, order up to past-28-observation demand over lead+7 days plus 1.65 times past standard deviation times sqrt(lead), subtracting inventory position including outstanding orders. Lead times use category master ±1 day with a 5% three-day delay. Deliveries arrive before sales; stock_start is before deliveries. Sales are min(available, demand). At natural observation gaps, outstanding deliveries are received on the next observed date. There is no expiry or supplier-table simulation. Weather is a temporary seasonal/noise fixture, not Member 1 output.

Public `inventory_daily_MOCK.parquet`, `weather_daily_MOCK.parquet` and `sales_upstream_MOCK.parquet` emulate legitimate upstream sources. These support missing-row recovery using exactly the REAL cleaning API. `sales_reference_MOCK.parquet` and `injection_manifest_MOCK.csv` are read only by post-cleaning evaluation, never by cleaning functions.

## Part B actual MOCK results

Input rows **41,642**; authoritative expected rows **41,592**; output rows **41,592**. Quarantined: **0**; incomplete: **0**.

| error_type | expected_count | detected_count | repaired_count | quarantined_count | unresolved_count | difference | detection_rate | status | explanation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| duplicate_row | 100 | 100 | 100 | 0 | 0 | 0 | 1.0 | PASS | Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit. |
| category_label | 200 | 200 | 200 | 0 | 0 | 0 | 1.0 | PASS | Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit. |
| missing_day | 50 | 50 | 50 | 0 | 0 | 0 | 1.0 | PASS | Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit. |
| missing_discount | 100 | 100 | 100 | 0 | 0 | 0 | 1.0 | PASS | Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit. |
| negative_units | 20 | 20 | 20 | 0 | 0 | 0 | 1.0 | PASS | Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit. |

| error_type | true_positives | false_positives | false_negatives | exact_value_recoveries | mean_absolute_discount_error_percentage_points | note |
| --- | --- | --- | --- | --- | --- | --- |
| category_label | 200 | 0 | 0 | 200 | nan | Median discount imputation is valid repair, not exact random-value recovery. |
| duplicate_row | 100 | 0 | 0 | 100 | nan | Median discount imputation is valid repair, not exact random-value recovery. |
| missing_day | 50 | 0 | 0 | 50 | nan | Median discount imputation is valid repair, not exact random-value recovery. |
| missing_discount | 100 | 0 | 0 | 0 | 2.2470000000000003 | Median discount imputation is valid repair, not exact random-value recovery. |
| negative_units | 20 | 0 | 0 | 20 | nan | Median discount imputation is valid repair, not exact random-value recovery. |

Counts are measured, not forced to match the error log. MOCK has exact record-level truth. REAL aggregate logs cannot establish precision/recall. Overlapping errors can change observed counts; all differences are retained as REVIEW. Exact duplicates are checked before and after category normalization. Unsupported conflicting keys and unknown categories are quarantined. All missing records are detected against legitimate upstream keys, never a full calendar; natural gaps are excluded from injected-gap counts.

## Part B decisions and before/after results

| step | problem | rule | rows_affected | value_before | value_after | reason |
| --- | --- | --- | --- | --- | --- | --- |
| B01 | duplicate_row | Remove redundant exact copies, repeat after normalization | 100 | 100 | 0 | Preserve legitimate observations; quarantine conflicting keys |
| B02 | category_label | Canonicalize case, whitespace and separators | 200 | 200 | 0 | No fuzzy category changes; unknown labels quarantined |
| B03 | missing_day | Anti-join authoritative upstream keys and restore verified fields | 50 | 50 | 0 | Natural historical gaps are not injection errors; absent sources remain incomplete |
| B04 | missing_discount | Use category valid promo-only median; sensitivity midpoint fallback | 100 | 100 | 0 | Percentage points; no-promo missing values become zero |
| B05 | negative_units | Cross-check stock balance and min(available, demand) | 20 | 20 | 0 | Unreliable repairs quarantined; never clip negative targets |
| B06 | Stockout sales training eligibility | Preserve stockouts; exclude censored observed sales targets | 2808 | 2808 | 2808 | Synthetic units_demand is not censored; use separate target eligibility |
| B07 | Business-key conflicts and unknown categories | Quarantine unsupported records | 0 | 100 | 0 | Exact duplicate removal and canonical-key validation; all quarantine rows remain auditable |
| B08 | Final validation | Check all domains, balances, foreign keys and training flags | 0 | 0 | 0 | No invalid records accepted in clean main data; incomplete restored rows explicitly excluded |

## Stockouts and model handoff

Retained stockout rows: **2,808**. Closed rows: **7,116**. Excluded from observed-sales demand training: **9,924**.

- For Part A, filter `eligible_for_demand_training`.
- For a units_sold target, filter `exclude_from_demand_training == False`; stockout sales underestimate unconstrained demand.
- For synthetic units_demand, use `eligible_for_units_demand_training`; units_demand is not censored just because units_sold is censored.
- `record_restored`, `record_incomplete`, `demand_not_observed`, `observed_sales_censored`, `invalid_target`, and `genuine_zero_demand` distinguish missing observations, closures, censored sales and valid zeros.
- If upstream recovery sources are absent, restore verified sales fields, keep unknown inventory/weather null, flag incomplete, exclude from training and report unresolved. Never invent inventory or clip negative sales. Invalid records are quarantined with reasons, not silently accepted.

## Validation and execution evidence

Unit/integration tests: **46 passed, 0 failed, 0 errors, 0 skipped**. Evidence: `reports/pytest_results.xml`, `reports/pytest_output.txt`. The suite covers mode failures, schema errors, unknown categories, key conflicts, natural gaps, incomplete recovery, discount units, negative recovery, stock balance, eligibility, reproducibility and Parquet round trips.

Notebook: **PASS**, 16 executed code cells. Figures: **25**. Latest whole-run duration: **30.935 seconds**, including upstream scan, pipelines, tests, requested notebook execution and hash verification; notebook reruns the production pipelines. Stage durations: Part A 7.103s; Part B 2.872s; tests 2.368s; notebook 14.085s. These are measured runtimes, not total development time or a full REAL benchmark.

Part B checks:

| check | violations |
| --- | --- |
| null_required | 0 |
| invalid_dates | 0 |
| unknown_category | 0 |
| unknown_store | 0 |
| duplicate_keys | 0 |
| exact_duplicates | 0 |
| binary_open | 0 |
| binary_promo | 0 |
| binary_is_stockout | 0 |
| binary_is_rainy | 0 |
| negative_demand_eur | 0 |
| negative_units_demand | 0 |
| fractional_units_demand | 0 |
| negative_stock_start | 0 |
| fractional_stock_start | 0 |
| negative_units_delivered | 0 |
| fractional_units_delivered | 0 |
| negative_units_sold | 0 |
| fractional_units_sold | 0 |
| negative_stock_end | 0 |
| fractional_stock_end | 0 |
| negative_rain_mm | 0 |
| invalid_discount | 0 |
| inventory_balance | 0 |
| sales_above_available | 0 |
| sales_demand_rule | 0 |
| stockout_semantics | 0 |
| closed_demand | 0 |
| rain_semantics | 0 |
| training_eligibility | 0 |
| demand_eligibility | 0 |

## Output files

- `data/processed/rossmann_clean.parquet`: full cleaned train joined to store/state metadata.
- `rossmann_test_clean.parquet`, `rossmann_store_clean.parquet`: test with ID/open lineage and unique store metadata.
- `rossmann_missing_date_gaps.csv`, `rossmann_test_open_audit.csv`, `rossmann_store_audit.csv`, `rossmann_potential_anomalies.json`: row/interval evidence.
- `part_a_initial_profile.csv`, `part_a_quality_summary.csv/json`, `part_a_seven_dimensions.csv`.
- `cleaning_log.csv`: official Part A only in MOCK mode; combined A+REAL B when REAL runs. `cleaning_log_part_a.csv` retains standalone A log.
- `data/processed/mock_member5/sales_clean_MOCK.parquet`, `cleaning_log_part_b_MOCK.csv`, `cleaning_log_A_and_B_MOCK.csv`, `error_reconciliation_MOCK.csv`, `sales_missing_days_audit_MOCK.csv`, `part_b_quality_summary_MOCK.json`, `manifest_evaluation_MOCK.csv`: isolated development outputs.
- `quarantine_MOCK.parquet`, `quarantine_audit_MOCK.csv`, `unresolved_errors_MOCK.csv`, `error_detection_audit_MOCK.csv`: explicit exception and detection audits, even when empty.
- REAL writes `data/processed/sales_clean.parquet` and equivalent unsuffixed audits. MOCK never writes that official filename.
- `cleaning/figures/part_a/`, `part_b_mock/`, and `part_b_real/` when available: one automated before/after figure per log step plus summary charts.
- `cleaning/Cleaning.ipynb`: executed explanatory notebook. `reports/execution_manifest.json`: environment, inputs/outputs/counts, validation, times, unresolved issues and hashes. `reports/MEMBER5_COMPLETION_REPORT.md`: acceptance checklist.

## Module 4 feature ideas and leakage

Consider weekday, month/season, holidays, promotion flags, discount depth, nullable competition age, demand lags, rolling means/std, weather, inventory/stockout history, missingness flags and store/category encoding. Compute lags by calendar dates so gaps do not silently become adjacent days. Shift rolling windows and use only past observations. Fit encoders/imputers inside chronological folds. Same-day realized inventory, units_sold or stockout flags can leak demand targets; only use what is known at the forecast origin. Future weather must be a forecast/scenario, not realized observations. No forecasting or complete feature module is implemented here.

## Remaining limitations and REAL handoff

Deliver official Member 3 raw sales and aggregate error log, plus inventory/weather for reliable missing-row recovery, then run the command below. Full official Member 5 completion remains blocked until REAL output validation passes. Suspicious historical competition years are treated as unknown per WORK_SPLIT, not claimed incorrect by external evidence. Median discounts are estimates. Historical gaps stay absent. Accuracy and ingestion freshness remain unverified. Current schemas are enforced; incompatible future upstream changes fail clearly.

```powershell
./cleaning/.venv/Scripts/python.exe -m cleaning.run_all --mode real --execute-notebook
```
