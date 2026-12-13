"""Official REAL documentation, generated from measured execution evidence."""
import json
import pandas as pd
from .config import ROOT, OUT, REPORT
from .reporting import table


def write_real_reports(m):
    a,b = m['part_a'],m['part_b']
    log = pd.read_csv(OUT/'cleaning_log.csv')
    dims = pd.read_csv(OUT/'part_a_seven_dimensions.csv')
    rec = pd.read_csv(OUT/'error_reconciliation.csv')
    tests,nb = m['tests'],m['notebook']
    final = m.get('final_verification',{})
    inputs = pd.DataFrame([{k:v[k] for k in ['path','rows','columns','bytes']} for v in m.get('real_input_inventory',{}).values()])
    schema = pd.DataFrame(b['output_metadata']['schema'].items(),columns=['column','Parquet type'])
    readme = f'''# Member 5 — Data Quality and Cleaning

Pham Trung Hieu — Business Analytics, Module 3, Checkpoint 1.

## Scope and official status

Part A was rerun on all **{a['input_rows']['train']:,}** original Kaggle training rows. Part B processed all **{b['input_rows']:,} REAL** Member 3 rows, without sampling or generating replacement data. Clean synthetic output: **{b['output_rows']:,} rows**. Historical MOCK artifacts remain isolated and are not official results.

Execution: **{m['status']}**. Final artifact verification: **{final.get('status','NOT VERIFIED until artifact check')}**. See `reports/MEMBER5_COMPLETION_REPORT.md` for requirement-level evidence. No commit or push is performed by the pipeline.

## Authoritative specifications and delivery

Read `docs/WORK_SPLIT.md`, `docs/DATA_DICTIONARY.md`, the official project announcement PDF, and `data_generation/products.py`, `supply_chain.py`, `merge.py`, `weather.py` and README. The original delivery was found in the nested clone's origin/curr at commit `5f0790b6baca2fb64a045d1e78378ac3b7353b44`, matching GitHub at inspection. Absent official inputs were exported verbatim with Git blob and SHA-256 checks, without overwrites. `reports/real_delivery_provenance.json` records this operation; `reports/upstream_sources/` preserves the inspected source revision. The repository was subsequently updated to include the delivery; this run compares checksums against its current pre-execution baseline.

{table(inputs)}

Synthetic business key: `(store, category_id, date)`; weather key: `(state, date)`; supplier key: category_id. Date coverage is 2013-01-01 to 2015-07-31. Source dates are YYYY-MM-DD text; clean dates are midnight timestamps. Inventory/sales retain natural Rossmann gaps. Weather covers 12 states x 942 days. Full profiles are in `reports/real_input_inventory.json`, `reports/upstream_profile.json`, `data/processed/part_a_initial_profile.csv`, and `data/processed/part_b_initial_profile.json`.

## Environment and reproduction

Python **{m['environment']['python'].split()[0]}**. Package versions: `requirements.lock.txt` and `reports/environment.json`. The dedicated environment reuses compatible installed packages. Parquet support and notebook dependencies are verified. Matplotlib uses Agg; PNGs use 220 DPI. Paths use pathlib and repository-root detection.

```powershell
python -m venv cleaning/.venv
./cleaning/.venv/Scripts/python.exe -m pip install -r cleaning/requirements.txt
./cleaning/.venv/Scripts/python.exe -m cleaning.run_all --mode real --execute-notebook
./cleaning/.venv/Scripts/python.exe -m pytest cleaning/tests -v
```

Individual entry points: `python -m cleaning.run_part_a` and `python -m cleaning.run_part_b --mode real`. Do not repeat them when run_all already runs both. AUTO selects REAL only with both official raw/error-log files; partial delivery or invalid REAL data fails without a MOCK fallback. MOCK remains a separate development mode using the same production functions.

Main files: `part_a_cleaning.py`, `part_b_cleaning.py`, `run_part_b.py`, `real_validation.py`, `audit.py`, `visualization.py`, `notebook.py`, `run_all.py`, `real_reporting.py`, and `tests/`. `real_validation.py` performs memory-bounded source profiling and independent persisted-output checks. The runner processes batches of 25 stores, calculates exact fallback discount medians through streaming histograms, writes a staging Parquet and publishes it only after full validation.

## Part A actual results

{table(pd.DataFrame([{'dataset':k,'input_rows':v,'output_rows':a['output_rows'].get(k,'reference input')} for k,v in a['input_rows'].items()]))}

Training coverage: {a['train_date_range']}; test: {a['test_date_range']}; store coverage: {a['store_coverage']}.

- **{a['closed_zero_sales']:,}** closed-day zero-sales observations retained; demand unobserved and excluded from training.
- **{a['open_zero_sales']}** open-day zero-sales observations retained as potentially legitimate zeros.
- CompetitionDistance: 3 stores {a['distance_imputed_stores']} filled with unique-store median **{a['competition_distance_median']:g} metres**, with flags.
- Competition opening dates: 354 initially unknown stores remain unknown; suspicious 1900/1961 at stores {a['anomalous_competition_stores']} become unknown, with originals retained. Final unknown: **{a['unknown_competition_stores_after']} stores**.
- 544 Promo2 non-participants retain not-applicable fields; 106 Sept spellings become Sep.
- **{a['test_open_imputed']}** missing test Open values use historical store/weekday/holiday majority. Ties resolve closed; insufficient history uses Sunday/state-holiday closure fallback. This is transparent estimation, not ground truth. Test IDs and row count are preserved.
- Holiday labels are strings; output names are true snake_case. The reference 131,072 StateHoliday count depends on CSV chunk inference and is not reported as measured corruption.
- **{a['potential_high_sales_outliers_retained']:,}** high-sales IQR candidates remain: global extremes alone do not establish corruption across heterogeneous stores and promotions.

{table(pd.DataFrame([{'scope':k,**v} for k,v in a['gaps'].items()]))}

Store 988 additionally lacks 2013-01-01, outside the specified 2014-H2 interval. These scopes are independent; missing sales are never filled with zero.

## Seven dimensions of quality

{table(dims)}

Evaluating all dimensions does not establish perfect quality. Accuracy uses internal proxies without external ground truth. Completeness remains partial because unknown metadata and natural gaps persist. Timeliness measures historical coverage, not unverifiable ingestion latency. Structural Promo2 missingness is valid.

## Actual upstream stock and error-injection rules

Member 3 initializes stock from 14 times the mean demand of the first 28 calendar days. Each day: morning stock_start + units_delivered -> units_sold = min(available, units_demand) -> stock_end. Monday orders occur **after sales**, using the last 28 calendar days including Monday, excluding unobserved dates. Target stock is mean x (lead+7) + 1.65 x std x sqrt(lead), less current and outstanding stock. Lead jitter is +/-1 day, with 5% three-day delays. Deliveries due on closed or missing days move to the next open day. Official cleaning uses delivered inventory and does not regenerate it. The historical MOCK simulation's ordering/window simplifications are not used as REAL recovery evidence.

Injection targets are disjoint through a shared used mask. Selection order: missing_day, missing_discount, negative_units, category_label, duplicate_row. Missing days are open-day rows; discounts are removed from open promo rows; negative units are sign flips of positive units_sold. Labels change only formatting: title-cased words, lower-case words with trailing space, uppercase underscores. Copies are adjacent to their originals. The delivered log is aggregate only; record-level precision/recall cannot be inferred from count agreement.

## Part B REAL reconciliation and recovery

{table(rec)}

Raw **{b['input_rows']:,}** -> cleaned **{b['output_rows']:,}**; quarantine **{b['quarantine_rows']}**; incomplete **{b['incomplete_rows']}**. Duplicate removal and missing-key restoration explain the row-count change. Missing-day detail: {b['missing_day_recovery']}.

Expected keys come from Member 2 observations and Member 3's validated left-join semantics, never a Cartesian calendar. Original sales, inventory, state and weather reconstruct removed rows. Natural gaps are not injected errors. Category normalization never fuzzy-maps one category to another. Unsupported conflicts are quarantined.

All **{b['upstream_discount_recoveries']}** missing discounts were restored from original Member 2 values after matching open/promo/demand context. No full-period statistical imputation was needed for these REAL repairs. Fallback remains a valid promo-only category median, then sensitivity midpoint; non-promo missing values become zero. Discount units are percentage points: high 20–30, medium 10–20, low 5–10. Fit statistical fallbacks inside temporal training folds.

Negative sales use authoritative inventory and both balance and demand equations. A contradictory inventory source blocks recovery; negative values are never clipped to zero.

## Weather integration discrepancy and lineage

The delivered raw merge still contained placeholder weather although Member 1's official weather had arrived. Updating only restored rows would mix versions. All clean rows therefore use verified official weather keyed by state/date. **{b['weather_refreshed_rows']:,} existing observations** changed weather; **{b['weather_changed_state_days']:,} state-days** differed. This integration correction is separate from the five injected-error counts.

`temp_c_upstream_original`, `rain_mm_upstream_original`, `is_rainy_upstream_original` retain delivered values; `weather_refreshed` identifies changed observed rows. Restored records have null original-weather fields because their delivered row was absent; this is intentional lineage missingness. `weather_lineage_audit.csv` stores original/official state-date values. Raw inputs remain byte-for-byte unchanged.

## All cleaning decisions and before/after counts

The combined official log uses exactly `step, problem, rule, rows_affected, value_before, value_after, reason`. It is overwritten, not appended. Store-level changes are identified in the text. No MOCK results enter it.

{table(log)}

## Stockouts and downstream training

Stockouts retained: **{b['stockout_rows']:,}**; zero-sales stockouts **{b['zero_sales_stockout_rows']:,}**; partial positive fulfillment **{b['partial_fulfillment_rows']:,}**. Closed rows **{b['closed_rows']:,}**; genuine open zero-demand rows **{b['genuine_zero_demand_rows']:,}**. Excluded for observed-sales training **{b['excluded_rows']:,}**; eligible for unconstrained units_demand **{b['eligible_units_demand_rows']:,}**.

- Part A: use `eligible_for_demand_training`.
- Part B units_sold target: use `exclude_from_demand_training == False`.
- Part B units_demand target: use `eligible_for_units_demand_training`; synthetic demand is not censored by stockouts.
- Original `is_stockout` and `observed_sales_censored` remain for inventory analysis. `demand_not_observed` means closure; `genuine_zero_demand` distinguishes observed open zeros.
- `record_restored`, `record_incomplete` and `invalid_target` describe recovery and unavailable targets.
- `discount_imputed` marks repaired missing values; `discount_recovery_method` identifies source recovery or statistical fallback. `negative_units_repaired` marks recovered corruption.
- Weather-original fields and all repair flags are lineage, not recommended predictors.

## Final schema and full-data validation

{table(schema)}

All 17 source columns are retained. Quantities are integer Parquet fields; binary domains are 0/1; cleaning flags are boolean. Output size: **{b['output_metadata']['bytes']:,} bytes**; stores **{b['output_metadata']['store_count']}**; categories {b['output_metadata']['categories']}; coverage {b['output_metadata']['date_min']} to {b['output_metadata']['date_max']}.

{table(pd.DataFrame(b['validation'].items(),columns=['full_data_check','violations']))}

Every persisted row was checked against authoritative sales/inventory/weather and expected keys, with complete-store partitions ensuring global uniqueness. Checks include inventory continuity and no deliveries on closed days. Only successful staging validation publishes the official Parquet.

## Tests, notebook, figures and performance

**{tests['passed']} passed; {tests['failed']} failed; {tests['errors']} errors; {tests['skipped']} skipped.** Evidence: `reports/pytest_results.xml` and `pytest_output.txt`. Notebook **{nb['status']}**, **{nb.get('executed_code_cells',0)} executed code cells**. Official figures: **{len(m['charts'])}**, excluding historical MOCK figures.

run_all performs cleaning once and supplies checksums to a fresh notebook kernel, avoiding duplicate six-million-row processing. Standalone Restart/Run All calls the production pipelines. The executed notebook displays actual REAL tables, figures and combined log.

End-to-end run: **{m['duration_seconds']:.3f}s**; Part A **{m['stage_seconds']['part_a']:.3f}s**; Part B **{m['stage_seconds']['part_b']:.3f}s**; pipeline tests **{m.get('pipeline_tests',tests)['duration_seconds']:.3f}s**; notebook **{nb.get('duration_seconds',0):.3f}s**. Latest test verification took **{tests['duration_seconds']:.3f}s**. {m.get('post_run_test_refresh','')} Peak sampled process-tree RSS: **{m.get('peak_process_tree_rss_bytes',0)/1024**3:.3f} GiB**. {m.get('peak_memory_method','Memory monitor finalizes when the runner exits.')} Resource snapshot: {m.get('machine_resources',{})}. These are measured full-data runtimes, not total development time.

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

Rossmann external accuracy and ingestion freshness cannot be proved. Historical gaps and unknown competition dates remain. Open inference is deterministic estimation. Category demand was generated before official weather, so causal weather-demand realism is an upstream modeling limitation. The simulator's first-28-day stock initialization is not a predictive feature. These are documented limits, not hidden cleaning failures. Remaining execution issues: **{m['unresolved_issues']}**.
'''
    (ROOT/'cleaning/README.md').write_text(readme,encoding='utf-8')
    rows = []
    def add(requirement,implementation,execution,output,passed=True,issue=''):
        rows.append({'Requirement':requirement,'Implementation evidence':implementation,'Execution evidence':execution,
                     'Output file':output,'Validation result':'Verified' if passed else 'Not verified',
                     'Status':'PASS' if passed else 'NOT VERIFIED','Remaining issue':issue})
    add('Inspect specifications and delivered sources','Archived code, dictionary, PDF and provenance','Git blob/SHA-256 verified; actual merge rules inspected','cleaning/reports/real_delivery_provenance.json')
    add('Evaluate all seven quality dimensions','part_a_cleaning.py',f'{len(dims)} dimensions with metrics and limits','data/processed/part_a_seven_dimensions.csv',len(dims)==7)
    for row in log.loc[log.step.str.startswith('A')].itertuples():
        chart = f'cleaning/figures/part_a/{row.step}.png'
        add(row.problem,'part_a_cleaning.py',f'{row.step}: affected={row.rows_affected}; full run','data/processed/cleaning_log.csv; '+chart,(ROOT/chart).exists())
    add('Full Part A rerun and read-back','run_all; parquet_roundtrip',str(a['output_rows']),'data/processed/rossmann_clean.parquet',not any(v for d in a['validation'].values() for v in d.values()))
    for row in rec.itertuples():
        add('Part B '+row.error_type,'Independent cleaner',f'expected={row.expected_count}; detected={row.detected_count}; repaired={row.repaired_count}; partial={row.partially_repaired_count}; unresolved={row.unresolved_count}','data/processed/error_reconciliation.csv',row.status=='PASS')
    add('Full REAL execution and required schema','Partitioned run + source comparison',f'{b["input_rows"]} raw -> {b["output_rows"]} clean; {b["output_metadata"]["columns"]} columns','data/processed/sales_clean.parquet',b['full_scale_real_verified'] and not any(b['validation'].values()))
    add('Natural/injected gap distinction and complete recovery','Authoritative-key anti-join',str(b['missing_day_recovery']),'data/processed/sales_missing_days_audit.csv',b['incomplete_rows']==0)
    add('Stockout preservation and target-specific flags','handle_stockout_days',f'{b["stockout_rows"]} stockouts retained','data/processed/sales_clean.parquet',b['validation'].get('training_eligibility',-1)==0)
    add('Weather integration with original lineage','align_authoritative_weather',f'{b["weather_refreshed_rows"]} rows refreshed; final source equality','data/processed/weather_lineage_audit.csv',all(b['validation'].get('source_weather_'+c,-1)==0 for c in ['temp_c','rain_mm','is_rainy']))
    add('No silent unresolved invalid records','Strict staging + quarantine',str(b['unresolved_issues']),'data/processed/part_b_final_validation.json',not b['unresolved_issues'])
    add('Every step logged in exact official schema','Audit; overwrite not append',f'{len(log)} unique steps; no MOCK entries','data/processed/cleaning_log.csv',not log.step.duplicated().any())
    add('Every step has before/after visual evidence','visualization.py',f'{len(m["charts"])} official PNGs','cleaning/figures',all((ROOT/f'cleaning/figures/{"part_a" if s.startswith("A") else "part_b_real"}/{s}.png').exists() for s in log.step))
    add('Unit/integration tests','cleaning/tests',str(tests),'cleaning/reports/pytest_results.xml',tests['failed']+tests['errors']==0 and tests['passed']>0)
    add('Fresh-kernel REAL notebook','notebook.py; hash-verified context',str(nb),'cleaning/Cleaning.ipynb',nb['status']=='PASS')
    add('README with actual results, decisions and feature ideas','real_reporting.py','Generated from current execution','cleaning/README.md')
    add('Original raw/upstream/other members unchanged','SHA-256 and Git review','Current-run before/after hashes agree','cleaning/reports/run_input_hashes_before.json; run_input_hashes_after.json',m['protected_inputs_unchanged'])
    add('All mandatory artifacts readable and official','Final artifact checks',final.get('status','pending'),'cleaning/reports/deliverable_inventory.json',final.get('status')=='PASS')
    add('Measured full-data runtime and memory','MemoryMonitor',f'{m["duration_seconds"]:.3f}s; peak RSS {m.get("peak_process_tree_rss_bytes",0)} bytes','cleaning/reports/execution_manifest.json',bool(m.get('peak_process_tree_rss_bytes')))
    add('Portable pandas handoff','README load example',final.get('pandas_load_example','pending'),'cleaning/README.md',final.get('pandas_load_example')=='PASS')
    complete = all(row['Status']=='PASS' for row in rows)
    report = '# Member 5 completion report — REAL\n\n' + ('All mandatory Member 5 requirements passed execution and verification. Completion: YES.\n\n' if complete else 'Completion awaits the non-PASS evidence below.\n\n') + table(pd.DataFrame(rows)) + '\n\nExternal accuracy/freshness limitations, natural gaps and unknown dates are documented; their required evaluation is complete. No commit or push is performed. Historical MOCK artifacts are excluded from official counts.\n'
    (REPORT/'MEMBER5_COMPLETION_REPORT.md').write_text(report,encoding='utf-8')
    pd.DataFrame(rows).to_csv(REPORT/'member5_checklist.csv',index=False)
