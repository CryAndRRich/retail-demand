# Member 5 — Data Quality and Cleaning

Pham Trung Hieu — Business Analytics, Module 3, Checkpoint 1.

## Scope and official status

Part A was rerun on all **1,017,209** original Kaggle training rows. Part B processed all **6,103,754 REAL** Member 3 rows, without sampling or generating replacement data. Clean synthetic output: **6,103,254 rows**. Historical MOCK artifacts remain isolated and are not official results.

Execution: **PASS**. Final artifact verification: **PASS**. See `reports/MEMBER5_COMPLETION_REPORT.md` for requirement-level evidence. No commit or push is performed by the pipeline.

## Authoritative specifications and delivery

Read `docs/WORK_SPLIT.md`, `docs/DATA_DICTIONARY.md`, the official project announcement PDF, and `data_generation/products.py`, `supply_chain.py`, `merge.py`, `weather.py` and README. The original delivery was found in the nested clone's origin/curr at commit `5f0790b6baca2fb64a045d1e78378ac3b7353b44`, matching GitHub at inspection. Absent official inputs were exported verbatim with Git blob and SHA-256 checks, without overwrites. `reports/real_delivery_provenance.json` records this operation; `reports/upstream_sources/` preserves the inspected source revision. The repository was subsequently updated to include the delivery; this run compares checksums against its current pre-execution baseline.

| path | rows | columns | bytes |
| --- | --- | --- | --- |
| data\synthetic\weather_daily.parquet | 11304 | 5 | 39376 |
| data\synthetic\supplier.csv | 6 | 5 | 282 |
| data\synthetic\category_master.csv | 6 | 8 | 395 |
| data\synthetic\injected_errors.csv | 5 | 3 | 451 |
| data\synthetic\sales_synthetic_raw.parquet | 6103754 | 17 | 57893416 |
| data\synthetic\inventory_daily.parquet | 6103254 | 9 | 41010359 |
| data\synthetic\sales_category_daily.parquet | 6103254 | 8 | 21422049 |

Synthetic business key: `(store, category_id, date)`; weather key: `(state, date)`; supplier key: category_id. Date coverage is 2013-01-01 to 2015-07-31. Source dates are YYYY-MM-DD text; clean dates are midnight timestamps. Inventory/sales retain natural Rossmann gaps. Weather covers 12 states x 942 days. Full profiles are in `reports/real_input_inventory.json`, `reports/upstream_profile.json`, `data/processed/part_a_initial_profile.csv`, and `data/processed/part_b_initial_profile.json`.

## Environment and reproduction

Python **3.13.1**. Package versions: `requirements.lock.txt` and `reports/environment.json`. The dedicated environment reuses compatible installed packages. Parquet support and notebook dependencies are verified. Matplotlib uses Agg; PNGs use 220 DPI. Paths use pathlib and repository-root detection.

```powershell
python -m venv cleaning/.venv
./cleaning/.venv/Scripts/python.exe -m pip install -r cleaning/requirements.txt
./cleaning/.venv/Scripts/python.exe -m cleaning.run_all --mode real --execute-notebook
./cleaning/.venv/Scripts/python.exe -m pytest cleaning/tests -v
```

Individual entry points: `python -m cleaning.run_part_a` and `python -m cleaning.run_part_b --mode real`. Do not repeat them when run_all already runs both. AUTO selects REAL only with both official raw/error-log files; partial delivery or invalid REAL data fails without a MOCK fallback. MOCK remains a separate development mode using the same production functions.

Main files: `part_a_cleaning.py`, `part_b_cleaning.py`, `run_part_b.py`, `real_validation.py`, `audit.py`, `visualization.py`, `notebook.py`, `run_all.py`, `real_reporting.py`, and `tests/`. `real_validation.py` performs memory-bounded source profiling and independent persisted-output checks. The runner processes batches of 25 stores, calculates exact fallback discount medians through streaming histograms, writes a staging Parquet and publishes it only after full validation.

## Part A actual results

| dataset | input_rows | output_rows |
| --- | --- | --- |
| train | 1017209 | 1017209 |
| test | 41088 | 41088 |
| store | 1115 | 1115 |
| store_states | 1115 | reference input |
| sample_submission | 41088 | reference input |

Training coverage: ['2013-01-01', '2015-07-31']; test: ['2015-08-01', '2015-09-17']; store coverage: {'train': 1115, 'test': 856, 'states': 12}.

- **172,817** closed-day zero-sales observations retained; demand unobserved and excluded from training.
- **54** open-day zero-sales observations retained as potentially legitimate zeros.
- CompetitionDistance: 3 stores [291, 622, 879] filled with unique-store median **2325 metres**, with flags.
- Competition opening dates: 354 initially unknown stores remain unknown; suspicious 1900/1961 at stores [146, 815] become unknown, with originals retained. Final unknown: **356 stores**.
- 544 Promo2 non-participants retain not-applicable fields; 106 Sept spellings become Sep.
- **11** missing test Open values use historical store/weekday/holiday majority. Ties resolve closed; insufficient history uses Sunday/state-holiday closure fallback. This is transparent estimation, not ground truth. Test IDs and row count are preserved.
- Holiday labels are strings; output names are true snake_case. The reference 131,072 StateHoliday count depends on CSV chunk inference and is not reported as measured corruption.
- **26,694** high-sales IQR candidates remain: global extremes alone do not establish corruption across heterogeneous stores and promotions.

| scope | stores | days |
| --- | --- | --- |
| full_history | 181 | 33121 |
| specified_2014_h2 | 180 | 33120 |

Store 988 additionally lacks 2013-01-01, outside the specified 2014-H2 interval. These scopes are independent; missing sales are never filled with zero.

## Seven dimensions of quality

| dimension | definition | checks | before | after | status | limitations |
| --- | --- | --- | --- | --- | --- | --- |
| accuracy | Agreement with reality | Closed positive sales; weekday proxy | 0 | 0 | not-verifiable | Internal checks pass; no external ground truth. |
| completeness | Required information is present | Distance missing stores + Open missing test rows | 14 | 0 | partial | Unknown competition dates and 33121 missing store-days remain. |
| consistency | Representations and rules agree | Sept labels + suspicious opening years | 108 | 0 | pass | Structural Promo2 absence is intentionally preserved. |
| timeliness | Coverage and availability fit purpose | Full historical missing store-days | 33121 | 33121 | partial | Historical window 2013-01-01 to 2015-07-31; ingestion latency/freshness not verifiable. |
| validity | Values satisfy declared domains | Missing required test Open | 11 | 0 | pass | Historical training/test windows checked; unknown metadata remains nullable. |
| uniqueness | One record per business key | Input duplicate keys | 0 | 0 | pass | No observations removed. |
| integrity | Relationships preserve keys and grain | Orphan stores and join row inflation | 0 | 0 | pass | Store/state joins validated many-to-one. |

Evaluating all dimensions does not establish perfect quality. Accuracy uses internal proxies without external ground truth. Completeness remains partial because unknown metadata and natural gaps persist. Timeliness measures historical coverage, not unverifiable ingestion latency. Structural Promo2 missingness is valid.

## Actual upstream stock and error-injection rules

Member 3 initializes stock from 14 times the mean demand of the first 28 calendar days. Each day: morning stock_start + units_delivered -> units_sold = min(available, units_demand) -> stock_end. Monday orders occur **after sales**, using the last 28 calendar days including Monday, excluding unobserved dates. Target stock is mean x (lead+7) + 1.65 x std x sqrt(lead), less current and outstanding stock. Lead jitter is +/-1 day, with 5% three-day delays. Deliveries due on closed or missing days move to the next open day. Official cleaning uses delivered inventory and does not regenerate it. The historical MOCK simulation's ordering/window simplifications are not used as REAL recovery evidence.

Injection targets are disjoint through a shared used mask. Selection order: missing_day, missing_discount, negative_units, category_label, duplicate_row. Missing days are open-day rows; discounts are removed from open promo rows; negative units are sign flips of positive units_sold. Labels change only formatting: title-cased words, lower-case words with trailing space, uppercase underscores. Copies are adjacent to their originals. The delivered log is aggregate only; record-level precision/recall cannot be inferred from count agreement.

## Part B REAL reconciliation and recovery

| error_type | expected_count | detected_count | repaired_count | partially_repaired_count | quarantined_count | unresolved_count | difference | detection_rate | repair_rate | status | explanation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| duplicate_row | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 | 1.0 | 1.0 | PASS | Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit. |
| category_label | 2000 | 2000 | 2000 | 0 | 0 | 0 | 0 | 1.0 | 1.0 | PASS | Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit. |
| missing_day | 500 | 500 | 500 | 0 | 0 | 0 | 0 | 1.0 | 1.0 | PASS | Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit. |
| missing_discount | 1000 | 1000 | 1000 | 0 | 0 | 0 | 0 | 1.0 | 1.0 | PASS | Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit. |
| negative_units | 200 | 200 | 200 | 0 | 0 | 0 | 0 | 1.0 | 1.0 | PASS | Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit. |

Raw **6,103,754** -> cleaned **6,103,254**; quarantine **0**; incomplete **0**. Duplicate removal and missing-key restoration explain the row-count change. Missing-day detail: {'error_type': 'missing_day', 'expected_count': 500, 'detected_count': 500, 'repaired_count': 500, 'partially_repaired_count': 0, 'quarantined_count': 0, 'unresolved_count': 0, 'difference': 0, 'detection_rate': 1.0, 'repair_rate': 1.0, 'status': 'PASS', 'explanation': 'Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit.'}.

Expected keys come from Member 2 observations and Member 3's validated left-join semantics, never a Cartesian calendar. Original sales, inventory, state and weather reconstruct removed rows. Natural gaps are not injected errors. Category normalization never fuzzy-maps one category to another. Unsupported conflicts are quarantined.

All **1000** missing discounts were restored from original Member 2 values after matching open/promo/demand context. No full-period statistical imputation was needed for these REAL repairs. Fallback remains a valid promo-only category median, then sensitivity midpoint; non-promo missing values become zero. Discount units are percentage points: high 20–30, medium 10–20, low 5–10. Fit statistical fallbacks inside temporal training folds.

Negative sales use authoritative inventory and both balance and demand equations. A contradictory inventory source blocks recovery; negative values are never clipped to zero.

## Weather integration discrepancy and lineage

The delivered raw merge still contained placeholder weather although Member 1's official weather had arrived. Updating only restored rows would mix versions. All clean rows therefore use verified official weather keyed by state/date. **6,084,083 existing observations** changed weather; **11,087 state-days** differed. This integration correction is separate from the five injected-error counts.

`temp_c_upstream_original`, `rain_mm_upstream_original`, `is_rainy_upstream_original` retain delivered values; `weather_refreshed` identifies changed observed rows. Restored records have null original-weather fields because their delivered row was absent; this is intentional lineage missingness. `weather_lineage_audit.csv` stores original/official state-date values. Raw inputs remain byte-for-byte unchanged.

## All cleaning decisions and before/after counts

The combined official log uses exactly `step, problem, rule, rows_affected, value_before, value_after, reason`. It is overwritten, not appended. Store-level changes are identified in the text. No MOCK results enter it.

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
| B01 | duplicate_row | Remove redundant exact copies, repeat after normalization | 1000 | 1000 | 0 | Preserve legitimate observations; quarantine conflicting keys |
| B02 | category_label | Canonicalize case, whitespace and separators | 2000 | 2000 | 0 | No fuzzy category changes; unknown labels quarantined |
| B03 | missing_day | Anti-join authoritative upstream keys and restore verified fields | 500 | 500 | 0 | Natural historical gaps are not injection errors; absent sources remain incomplete |
| B04 | missing_discount | Restore verified original upstream discount; promo-only median then sensitivity midpoint fallback | 1000 | 1000 | 0 | Percentage points; source context checked; no temporal aggregate is needed for exact recovery |
| B05 | negative_units | Verify authoritative inventory and cross-check stock balance and min(available, demand) | 200 | 200 | 0 | Contradictory inventory blocks recovery; never clip negative targets |
| B06 | Stockout sales training eligibility | Preserve stockouts; exclude censored observed sales targets | 112889 | 112889 | 112889 | Synthetic units_demand is not censored; use separate target eligibility |
| B07 | Business-key conflicts and unknown categories | Quarantine unsupported records | 0 | 1000 | 0 | Exact duplicate removal and canonical-key validation; all quarantine rows remain auditable |
| B08 | Final validation | Check all domains, balances, foreign keys and training flags | 0 | 0 | 0 | No invalid records accepted in clean main data; incomplete restored rows explicitly excluded |
| B09 | Delivered weather differs from authoritative weather | Join verified Member 1 weather on state/date; retain original weather columns | 6084083 | 6084083 | 0 | Delivered merge used a placeholder; source input unchanged; original values retained with weather_refreshed flag |

## Stockouts and downstream training

Stockouts retained: **112,889**; zero-sales stockouts **33,199**; partial positive fulfillment **79,690**. Closed rows **1,036,902**; genuine open zero-demand rows **324**. Excluded for observed-sales training **1,149,791**; eligible for unconstrained units_demand **5,066,352**.

- Part A: use `eligible_for_demand_training`.
- Part B units_sold target: use `exclude_from_demand_training == False`.
- Part B units_demand target: use `eligible_for_units_demand_training`; synthetic demand is not censored by stockouts.
- Original `is_stockout` and `observed_sales_censored` remain for inventory analysis. `demand_not_observed` means closure; `genuine_zero_demand` distinguishes observed open zeros.
- `record_restored`, `record_incomplete` and `invalid_target` describe recovery and unavailable targets.
- `discount_imputed` marks repaired missing values; `discount_recovery_method` identifies source recovery or statistical fallback. `negative_units_repaired` marks recovered corruption.
- Weather-original fields and all repair flags are lineage, not recommended predictors.

## Final schema and full-data validation

| column | Parquet type |
| --- | --- |
| store | int64 |
| date | timestamp[ns] |
| state | string |
| category_id | string |
| open | int64 |
| promo | int64 |
| discount_pct | double |
| demand_eur | int64 |
| units_demand | int64 |
| stock_start | int64 |
| units_delivered | int64 |
| units_sold | int64 |
| stock_end | int64 |
| is_stockout | int64 |
| temp_c | double |
| rain_mm | double |
| is_rainy | int64 |
| record_restored | bool |
| record_incomplete | bool |
| discount_recovery_method | string |
| discount_imputed | bool |
| negative_units_repaired | bool |
| temp_c_upstream_original | double |
| rain_mm_upstream_original | double |
| is_rainy_upstream_original | double |
| weather_refreshed | bool |
| demand_not_observed | bool |
| observed_sales_censored | bool |
| invalid_target | bool |
| exclude_from_demand_training | bool |
| eligible_for_units_demand_training | bool |
| genuine_zero_demand | bool |

All 17 source columns are retained. Quantities are integer Parquet fields; binary domains are 0/1; cleaning flags are boolean. Output size: **65,372,856 bytes**; stores **1115**; categories ['baby_care', 'food_drinks', 'hair_body_care', 'health_vitamins', 'household_cleaning', 'skin_care_cosmetics']; coverage 2013-01-01 00:00:00 to 2015-07-31 00:00:00.

| full_data_check | violations |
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
| invalid_temperature | 0 |
| training_eligibility | 0 |
| demand_eligibility | 0 |
| missing_required_values | 0 |
| state_foreign_key | 0 |
| missing_expected_keys | 0 |
| unexpected_keys | 0 |
| source_sales_open | 0 |
| source_sales_promo | 0 |
| source_sales_discount_pct | 0 |
| source_sales_demand_eur | 0 |
| source_sales_units_demand | 0 |
| source_inventory_stock_start | 0 |
| source_inventory_units_delivered | 0 |
| source_inventory_units_sold | 0 |
| source_inventory_stock_end | 0 |
| source_inventory_is_stockout | 0 |
| stock_continuity | 0 |
| delivery_on_closed_day | 0 |
| source_weather_temp_c | 0 |
| source_weather_rain_mm | 0 |
| source_weather_is_rainy | 0 |

Every persisted row was checked against authoritative sales/inventory/weather and expected keys, with complete-store partitions ensuring global uniqueness. Checks include inventory continuity and no deliveries on closed days. Only successful staging validation publishes the official Parquet.

## Tests, notebook, figures and performance

**55 passed; 0 failed; 0 errors; 0 skipped.** Evidence: `reports/pytest_results.xml` and `pytest_output.txt`. Notebook **PASS**, **16 executed code cells**. Official figures: **27**, excluding historical MOCK figures.

run_all performs cleaning once and supplies checksums to a fresh notebook kernel, avoiding duplicate six-million-row processing. Standalone Restart/Run All calls the production pipelines. The executed notebook displays actual REAL tables, figures and combined log.

End-to-end run: **179.243s**; Part A **8.077s**; Part B **157.105s**; pipeline tests **2.956s**; notebook **5.330s**. Latest test verification took **2.689s**. Verified final orchestration and closed-day delivery compatibility for development fixtures; official REAL outputs unchanged. Peak sampled process-tree RSS: **1.272 GiB**. Sampled summed RSS of runner and child processes every 0.1 seconds; shared pages may be counted twice. Resource snapshot: {'memory_total_bytes': 16378048512, 'memory_available_bytes': 1922277376, 'disk_free_bytes': 38817828864}. These are measured full-data runtimes, not total development time.

## Deliverables and load example

Module 4 should use `data/processed/rossmann_clean.parquet` and `data/processed/sales_clean.parquet`. Supporting outputs include test/store Parquets, profiles, seven dimensions, gap audit, combined log, REAL reconciliation, missing-day recovery audit, quality CSV/JSON, weather lineage, quarantine and unresolved-error reports. `reports/deliverable_inventory.json/csv` records required file paths, bytes, readability, provenance, dataset row/column counts and schemas. The manifest and completion report provide execution evidence.

```python
from pathlib import Path
import pandas as pd
root = Path.cwd()  # repository root
sales = pd.read_parquet(root / 'data/processed/sales_clean.parquet',
                        filters=[('store', '=', 1)])
print(sales.shape)
print(sales.dtypes)
observed_sales_training = sales.loc[~sales.exclude_from_demand_training]
demand_training = sales.loc[sales.eligible_for_units_demand_training]
```

The filter is a downstream load example, not pipeline sampling. Omit filters for the complete data, or select columns to conserve RAM. VS Code should use `cleaning/.venv/Scripts/python.exe` as its notebook interpreter.

## Module 4 feature ideas and leakage

Consider weekday, month/season, holidays, promotions, discount depth, nullable competition age, calendar demand lags, shifted rolling means/std, forecast weather, inventory history, past stockouts, missingness and store/category encodings. Calendar lags must respect historical gaps. Rolling features must use past observations only. Fit encoders and statistical imputers within chronological folds. Same-day units_sold, realized stockout, closing inventory, future realized weather and repair flags can leak targets; use only information available at the forecast origin. No complete feature-engineering or forecasting module is implemented here.

## Remaining analytical limits

Rossmann external accuracy and ingestion freshness cannot be proved. Historical gaps and unknown competition dates remain. Open inference is deterministic estimation. Category demand was generated before official weather, so causal weather-demand realism is an upstream modeling limitation. The simulator's first-28-day stock initialization is not a predictive feature. These are documented limits, not hidden cleaning failures. Remaining execution issues: **[]**.
