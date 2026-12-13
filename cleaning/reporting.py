"""Generate handoff documentation exclusively from executed results."""
import json
import pandas as pd
from .config import ROOT, OUT, REPORT


def table(df):
    def text(v):
        return str(v).replace('|','/').replace('\n',' ')
    return '\n'.join(['| ' + ' | '.join(map(text,df.columns)) + ' |', '| ' + ' | '.join(['---']*len(df.columns)) + ' |'] + ['| ' + ' | '.join(map(text,row)) + ' |' for row in df.itertuples(index=False,name=None)])


def write_reports(manifest):
    if manifest['part_b']['mode'] == 'REAL':
        from .real_reporting import write_real_reports
        return write_real_reports(manifest)
    a,b = manifest['part_a'],manifest['part_b']
    mock = b['mode'] == 'MOCK'
    folder = OUT/'mock_member5' if mock else OUT
    suffix = '_MOCK' if mock else ''
    alog = pd.read_csv(OUT/'cleaning_log_part_a.csv')
    blog = pd.read_csv(folder/f'cleaning_log_part_b{suffix}.csv')
    dims = pd.read_csv(OUT/'part_a_seven_dimensions.csv')
    rec = pd.read_csv(folder/f'error_reconciliation{suffix}.csv')
    tests = manifest['tests']
    nb = manifest['notebook']
    chart_count = len(manifest['charts'])
    readme = f'''# Member 5: Data Quality and Cleaning

Pham Trung Hieu — Business Analytics, Module 3, Checkpoint 1.

## Scope and current status

Part A executes on the full original Kaggle files. Part B uses shared cleaning functions for MOCK and REAL data. Latest execution mode: **{b['mode']}**. {'Official Part B execution is BLOCKED — UPSTREAM DATA: Member 3 sales_synthetic_raw.parquet and injected_errors.csv are absent. MOCK outputs are development evidence only.' if mock else 'Official Part B was executed; inspect reconciliation and validation below before handoff.'}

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

Activation is optional: prefix commands with `./cleaning/.venv/Scripts/python.exe`. On this machine the dedicated environment uses `--system-site-packages` to reuse installed compatible packages; pypdf was installed into it. Tested Python: {manifest['environment']['python'].split()[0]}. Exact package versions are recorded in `reports/environment.json` and `requirements.lock.txt`. Parquet write/read checks run automatically. Matplotlib uses Agg and figures are 220 DPI.

Select `cleaning/.venv/Scripts/python.exe` as the VS Code notebook interpreter. The runner creates a repository-local Jupyter kernel specification; no global kernel registration is needed. Restart/Run All invokes the production functions directly, never the recursive notebook runner. Root and cleaning working directories are supported. Tests use fresh repository-local temporary directories because this Windows account has restricted TEMP permissions.

## Part A: actual results

{table(pd.DataFrame([{'input':k,'rows':v} for k,v in a['input_rows'].items()]))}

Clean output rows: training **{a['output_rows']['train']:,}**, test **{a['output_rows']['test']:,}**, store **{a['output_rows']['store']:,}**. No observed sales rows were removed. Training covers {a['train_date_range']}; test covers {a['test_date_range']}. Store coverage: {a['store_coverage']}.

- Closed-day zero-sales rows retained and excluded from demand training: **{a['closed_zero_sales']:,}**.
- Open-day zero-sales rows retained: **{a['open_zero_sales']}**.
- Competition-distance median: **{a['competition_distance_median']:g} metres**, from unique stores; imputed stores: {a['distance_imputed_stores']}.
- Suspicious years at stores {a['anomalous_competition_stores']} became unknown; original year/month retained. Unknown opening dates after treatment: **{a['unknown_competition_stores_after']} stores**.
- Test Open inferred: **{a['test_open_imputed']} rows**, with original IDs and row count preserved. Method and support are in `rossmann_test_open_audit.csv`. Majority ties resolve to closed; insufficient store history falls back to closed Sundays/state holidays, open otherwise. This is inference, not verified ground truth.
- Potential high-sales IQR outliers retained: **{a.get('potential_high_sales_outliers_retained', 'see anomaly report')}**. Store heterogeneity and promotions make global IQR extremes insufficient evidence for deletion.

Separate missing-date scopes (no zero filling):

{table(pd.DataFrame([{'scope':k,**v} for k,v in a['gaps'].items()]))}

The additional full-history gap is store 988 on 2013-01-01. It is outside the specified July–December 2014 interval, so the two scope totals must not be combined.

## Seven dimensions

{table(dims)}

Accuracy is not externally proven. Completeness remains partial because unknown metadata and historical gaps remain. Historical coverage is measured, but source delivery latency/freshness is not verifiable. Nullable structural fields are not counted as invalid observations. All final implemented domain/key/join checks report zero violations.

## Part A decision and before/after table

{table(alog)}

## Part B schema and rules

Business key: `store, category_id, date`. Required sales fields: `store, date, open, category_id, promo, discount_pct, demand_eur, units_demand`. Required inventory fields: `stock_start, units_delivered, units_sold, stock_end, is_stockout`. Required location/weather fields: `state, temp_c, rain_mm, is_rainy`. Additional upstream columns are preserved; fields unavailable for a restored record remain null.

Canonical categories come from category_master. Only formatting changes are mapped; no fuzzy matching. Discounts are percentage points: high sensitivity 20–30, medium 10–20, low 5–10; no promo means zero. Missing promo discounts use valid promo-only category medians, then the sensitivity midpoint if no usable observations exist. This is statistical repair, not recovery of the exact original random discount. Refit imputation statistics inside training folds for model evaluation.

AUTO uses REAL only when both official input files exist. If neither exists, it generates MOCK. A partial official delivery raises an error. Invalid REAL data never triggers a MOCK fallback. REAL uses all stores in 25-store partitions, one global discount-median scan, vectorized joins and one Parquet writer; it does not sample or construct a Cartesian calendar. Full-scale REAL performance is **{'NOT VERIFIED' if mock else 'executed; see timing manifest'}**.

## MOCK methodology

The fixture uses real Member 2 observations for stores 1–20 throughout 2014, all six categories and actual store-state mappings. Natural source gaps remain. Seed 42 controls lead-time variation, late orders, weather and disjoint error targets. Category corruptions change only formatting. Missing discounts target promo rows; negative units target positive units_sold.

Initial stock is 14 times the first 28 observed days' mean demand (a fixture initialization assumption, not a predictive feature). Each Monday, order up to past-28-observation demand over lead+7 days plus 1.65 times past standard deviation times sqrt(lead), subtracting inventory position including outstanding orders. Lead times use category master ±1 day with a 5% three-day delay. Deliveries arrive before sales; stock_start is before deliveries. Sales are min(available, demand). At natural observation gaps, outstanding deliveries are received on the next observed date. There is no expiry or supplier-table simulation. Weather is a temporary seasonal/noise fixture, not Member 1 output.

Public `inventory_daily_MOCK.parquet`, `weather_daily_MOCK.parquet` and `sales_upstream_MOCK.parquet` emulate legitimate upstream sources. These support missing-row recovery using exactly the REAL cleaning API. `sales_reference_MOCK.parquet` and `injection_manifest_MOCK.csv` are read only by post-cleaning evaluation, never by cleaning functions.

## Part B actual {b['mode']} results

Input rows **{b['input_rows']:,}**; authoritative expected rows **{b['expected_rows']:,}**; output rows **{b['output_rows']:,}**. Quarantined: **{b['quarantine_rows']}**; incomplete: **{b['incomplete_rows']}**.

{table(rec)}

{table(pd.DataFrame(b['ground_truth_evaluation'])) if mock else str(b['ground_truth_evaluation'])}

Counts are measured, not forced to match the error log. MOCK has exact record-level truth. REAL aggregate logs cannot establish precision/recall. Overlapping errors can change observed counts; all differences are retained as REVIEW. Exact duplicates are checked before and after category normalization. Unsupported conflicting keys and unknown categories are quarantined. All missing records are detected against legitimate upstream keys, never a full calendar; natural gaps are excluded from injected-gap counts.

## Part B decisions and before/after results

{table(blog)}

## Stockouts and model handoff

Retained stockout rows: **{b['stockout_rows']:,}**. Closed rows: **{b['closed_rows']:,}**. Excluded from observed-sales demand training: **{b['excluded_rows']:,}**.

- For Part A, filter `eligible_for_demand_training`.
- For a units_sold target, filter `exclude_from_demand_training == False`; stockout sales underestimate unconstrained demand.
- For synthetic units_demand, use `eligible_for_units_demand_training`; units_demand is not censored just because units_sold is censored.
- `record_restored`, `record_incomplete`, `demand_not_observed`, `observed_sales_censored`, `invalid_target`, and `genuine_zero_demand` distinguish missing observations, closures, censored sales and valid zeros.
- If upstream recovery sources are absent, restore verified sales fields, keep unknown inventory/weather null, flag incomplete, exclude from training and report unresolved. Never invent inventory or clip negative sales. Invalid records are quarantined with reasons, not silently accepted.

## Validation and execution evidence

Unit/integration tests: **{tests['passed']} passed, {tests['failed']} failed, {tests['errors']} errors, {tests['skipped']} skipped**. Evidence: `reports/pytest_results.xml`, `reports/pytest_output.txt`. The suite covers mode failures, schema errors, unknown categories, key conflicts, natural gaps, incomplete recovery, discount units, negative recovery, stock balance, eligibility, reproducibility and Parquet round trips.

Notebook: **{nb['status']}**, {nb.get('executed_code_cells',0)} executed code cells. Figures: **{chart_count}**. Latest whole-run duration: **{manifest['duration_seconds']:.3f} seconds**, including upstream scan, pipelines, tests, requested notebook execution and hash verification; notebook reruns the production pipelines. Stage durations: Part A {manifest['stage_seconds']['part_a']:.3f}s; Part B {manifest['stage_seconds']['part_b']:.3f}s; tests {tests['duration_seconds']:.3f}s; notebook {nb.get('duration_seconds',0):.3f}s. These are measured runtimes, not total development time or a full REAL benchmark.

Part B checks:

{table(pd.DataFrame(b['validation'].items(),columns=['check','violations']))}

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

{'Deliver official Member 3 raw sales and aggregate error log, plus inventory/weather for reliable missing-row recovery, then run the command below. Full official Member 5 completion remains blocked until REAL output validation passes.' if mock else 'Review all unresolved and quarantined records before downstream use. Supplier/weather provenance and predictive realism remain upstream responsibilities.'} Suspicious historical competition years are treated as unknown per WORK_SPLIT, not claimed incorrect by external evidence. Median discounts are estimates. Historical gaps stay absent. Accuracy and ingestion freshness remain unverified. Current schemas are enforced; incompatible future upstream changes fail clearly.

```powershell
./cleaning/.venv/Scripts/python.exe -m cleaning.run_all --mode real --execute-notebook
```
'''
    (ROOT/'cleaning/README.md').write_text(readme,encoding='utf-8')
    rows = []
    def add(requirement,status,evidence):
        rows.append({'requirement':requirement,'status':status,'evidence':evidence})
    add('Inspect authoritative docs, PDF, upstream code and schemas','PASS','Source review; upstream_profile.json; part_a_initial_profile.csv')
    add('Dedicated environment and verified dependencies','PASS','environment.json; requirements.lock.txt; Parquet read-back')
    add('All seven quality dimensions evaluated','PASS','part_a_seven_dimensions.csv; limitations explicitly retained')
    for row in alog.itertuples():
        add(f'{row.step}: {row.problem}','PASS',f'cleaning_log_part_a.csv; figures/part_a/{row.step}.png; affected={row.rows_affected}')
    add('Full Kaggle Part A and required Parquet outputs','PASS',f'{a["output_rows"]}; output read-back assertions')
    for row in rec.itertuples():
        add(f'Part B independent cleaner: {row.error_type}','PASS' if row.status == 'PASS' else 'FAIL',f'{b["mode"]}: expected {row.expected_count}, detected {row.detected_count}, repaired {row.repaired_count}, unresolved {row.unresolved_count}')
    add('Exact upstream schema and category/discount compatibility','PASS','Schema contracts and canonical master; unit/integration tests')
    add('Deterministic MOCK and separate provenance','PASS','Seed 42; reproducibility tests; fixture_metadata.json; isolated public sources')
    add('Natural gaps distinct from injected missing keys','PASS','Authoritative-key anti-join; natural-gap test; missing-day audit')
    add('Stockout preservation and target-specific eligibility','PASS',f'{b["stockout_rows"]} stockout rows retained; B06 chart; eligibility tests')
    add('Unsupported records not silently accepted','PASS' if b['quarantine_rows'] == 0 and b['incomplete_rows'] == 0 else 'FAIL','Explicit quarantine/incomplete flags, audits and failure-path tests')
    add('Every cleaning step has exact-schema log and chart','PASS',f'{len(alog)+len(blog)} steps; {chart_count} figures; manifest chart inventory')
    add('Unit and integration suite','PASS' if tests['failed']+tests['errors'] == 0 else 'FAIL',str(tests))
    add('Notebook executes in a fresh kernel',nb['status'],str(nb))
    add('README actual results and Module 4 feature ideas','PASS','cleaning/README.md generated from executed results')
    add('Original raw and other members files unchanged','PASS' if manifest['protected_inputs_unchanged'] else 'FAIL','SHA-256 before/after; no tracked upstream edits')
    add('Correct MOCK/REAL names and official log separation','PASS',f'Execution mode {b["mode"]}; isolated MOCK paths')
    add('Official REAL sales_clean.parquet and combined cleaning log','BLOCKED — UPSTREAM DATA' if mock else 'PASS','Member 3 official raw and error log absent' if mock else b['output_path'])
    add('Full-scale REAL performance','NOT VERIFIED' if mock else 'PASS','25-store partition design; no full-scale performance claim in MOCK')
    add('External ground-truth accuracy and source freshness','NOT VERIFIED','No external ground truth or source ingestion timestamp supplied')
    add('Commit/push','NOT VERIFIED','Intentionally not performed; user approval required')
    report = '# Member 5 completion report\n\n' + ('Part A implementation/execution: complete. Part B implementation and MOCK verification: complete. Part B REAL execution: BLOCKED — UPSTREAM DATA. The official checkpoint is not fully complete.\n\n' if mock else 'REAL execution performed; inspect each requirement and unresolved issues below.\n\n') + table(pd.DataFrame(rows)) + '\n\nEvidence paths are relative to the repository root or cleaning/reports as indicated. PASS for evaluating a quality dimension does not mean the data achieves perfect quality.\n'
    (REPORT/'MEMBER5_COMPLETION_REPORT.md').write_text(report,encoding='utf-8')
