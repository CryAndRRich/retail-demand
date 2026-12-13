"""Generate and execute a small, reproducible presentation notebook."""
import os
import sys
import time
import nbformat as nbf
from nbclient import NotebookClient
from .config import ROOT
from .audit import dump


def create_notebook():
    nb = nbf.v4.new_notebook()
    cells = []
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text))
    def code(text):
        cells.append(nbf.v4.new_code_cell(text))
    md('# Cleaning: Rossmann and REAL synthetic data\nPham Trung Hieu — Member 5, Module 3, Checkpoint 1.\n\nRequirements: evaluate seven dimensions, treat every listed Part A issue, repair five injected Part B errors, preserve stockouts, and document each decision with logs and figures. Official results use the complete delivered REAL data. Historical MOCK fixtures remain isolated tests.')
    md('## 1. Environment and configuration\nRoot detection supports execution from the repository root or cleaning folder. Seed 42; noninteractive charts.')
    code("from pathlib import Path\nimport sys, os, json\nroot = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'docs/WORK_SPLIT.md').exists())\nif str(root) not in sys.path: sys.path.insert(0, str(root))\nimport pandas as pd\nfrom IPython.display import display, Image\nfrom cleaning.config import OUT, ROOT\nfrom cleaning.audit import environment\nfrom cleaning.part_a_cleaning import run as run_a\nfrom cleaning.run_part_b import run as run_b, select_mode\ndisplay(environment())")
    md('## 2. Inputs and schema\nRossmann and upstream inputs remain read-only. Synthetic business key: store, category_id, date. Discounts use percentage points. The delivered dictionary, inventory simulator, injection code and weather implementation are captured verbatim in reports/upstream_sources, with commit and SHA-256 provenance. Original project documents were not overwritten.')
    code("display(pd.read_csv(root / 'data/synthetic/category_master.csv'))\nimport pyarrow.parquet as pq\nprint(pq.ParquetFile(root / 'data/synthetic/sales_category_daily.parquet').schema_arrow)")
    md('## 3. Part A execution and initial profile\nThe production pipeline reads every training and test observation, validates joins, and reads back all Parquet outputs.')
    code("from cleaning.notebook import pipeline_result\npart_a = pipeline_result('a')\ndisplay(pd.read_csv(OUT / 'part_a_initial_profile.csv').head(15))\ndisplay(part_a)")
    md('## 4. Seven quality dimensions\nAccuracy uses internal proxies and is not externally verifiable. Historical coverage is distinct from freshness. Unknown competition dates and structural Promo2 missingness are preserved.')
    code("display(pd.read_csv(OUT / 'part_a_seven_dimensions.csv'))")
    md('## 5. Part A cleaning decisions\nClosed days remain operational records but are excluded from demand training. Open-day zero sales remain valid candidates. Every decision includes actual affected counts.')
    code("display(pd.read_csv(OUT / 'cleaning_log_part_a.csv'))")
    md('## 6. Missing-date scopes and opening inference\nThe specified second half of 2014 and full historical coverage are independent audits. No missing sales are replaced with zero. Test Open uses historical store/weekday/holiday majority, with ties closed and a deterministic Sunday/holiday fallback.')
    code("display(pd.read_csv(OUT / 'rossmann_missing_date_gaps.csv').groupby('scope').agg(stores=('store','nunique'), missing_days=('missing_days','sum')))\ndisplay(pd.read_csv(OUT / 'rossmann_test_open_audit.csv'))")
    md('## 7. Part A before/after figures')
    code("for path in sorted((ROOT / 'cleaning/figures/part_a').glob('*.png')):\n    display(Image(filename=str(path), width=850))")
    md('## 8. Part A final validation')
    code("display(pd.read_csv(OUT / 'part_a_quality_summary.csv'))\nprint('Training Parquet rows:', pq.ParquetFile(OUT / 'rossmann_clean.parquet').metadata.num_rows)")
    md('## 9. Part B mode selection\nAUTO requires both official inputs for REAL. Neither input selects MOCK. One input or invalid REAL data fails clearly; there is no silent fallback.')
    code("requested_mode = os.environ.get('MEMBER5_MODE', 'real')\nmode = select_mode(requested_mode)\nprint('EXECUTION MODE:', mode.upper())\nprint(pq.ParquetFile(root / 'data/synthetic/sales_synthetic_raw.parquet').schema_arrow)")
    md('## 10. REAL simulation and injection rules\nMember 3 records morning stock, receives deliveries, sells min(available stock, demand), then records closing stock. Monday orders are placed at end of day using the last 28 calendar days including Monday; gaps are excluded. Deliveries due on closed or unobserved days move to the next open day. Injection targets are disjoint, selected in this order: missing day, missing discount, negative units, category formatting, duplicates. The error log is aggregate only; no record-level precision/recall is claimed.')
    md('## 11. Shared Part B cleaning functions and execution\nSeparate functions handle duplicates, category formatting, authoritative-key gaps, missing discounts and negative units. Invalid conflicting records are quarantined. Missing source fields remain incomplete and excluded.')
    code("part_b = pipeline_result('b', requested_mode)\nsuffix = '_MOCK' if mode == 'mock' else ''\nbout = OUT / 'mock_member5' if mode == 'mock' else OUT\ninitial = json.loads((bout / f'part_b_initial_profile{suffix}.json').read_text())\ndisplay(pd.DataFrame([{'dataset':k,'rows':v['rows'],'columns':v['columns'],'duplicates':v['exact_duplicates'],'missing':v['missing_counts']} for k,v in initial.items()]))\ndisplay({k:v for k,v in part_b.items() if k not in ['reconciliation','output_metadata','validation']})")
    md('## 12. Stockout treatment and target choice\nOperational stockouts are retained. For units_sold models, filter exclude_from_demand_training == False. Synthetic units_demand is unconstrained: use eligible_for_units_demand_training instead. Closed days, missing observations and invalid targets are distinct.')
    code("display({k: part_b[k] for k in ['stockout_rows','closed_rows','excluded_rows','incomplete_rows','quarantine_rows']})")
    md('## 13. Error reconciliation and upstream differences\nAggregate count agreement alone is not record-level accuracy. Missing discounts use original Member 2 values when context matches, with promo-only median fallback. Negative sales use Member 3 inventory cross-checked against balance equations. Delivered weather was a placeholder: the clean dataset joins the official Member 1 weather while retaining original weather columns and an explicit refresh flag. This is audited separately from the five injected errors.')
    code("display(pd.read_csv(bout / f'error_reconciliation{suffix}.csv'))\nif mode == 'mock': display(pd.read_csv(bout / 'manifest_evaluation_MOCK.csv'))")
    md('## 14. Part B before/after figures')
    code("for path in sorted((ROOT / 'cleaning/figures' / ('part_b_mock' if mode == 'mock' else 'part_b_real')).glob('*.png')):\n    display(Image(filename=str(path), width=850))")
    md('## 15. Final synthetic validation')
    code("display(pd.DataFrame(part_b['validation'].items(), columns=['check','violations']))\nprint('Saved rows:', pq.ParquetFile(bout / f'sales_clean{suffix}.parquet').metadata.num_rows)")
    md('## 16. Cleaning logs')
    code("display(pd.read_csv(OUT / 'cleaning_log.csv' if mode == 'real' else bout / 'cleaning_log_A_and_B_MOCK.csv'))")
    md('## 17. Output files')
    code("display(pd.DataFrame([{'path':str(p.relative_to(ROOT)), 'bytes':p.stat().st_size} for p in bout.glob('*') if p.is_file() and not p.name.startswith('.')]))")
    md('## 18. Module 4 feature ideas\nDay of week, month/season, holiday flags, promotion indicators, discount depth, competition age (nullable), demand lags, rolling means/std, weather, inventory and stockout indicators, missingness flags and store/category encodings. Shift rolling windows by at least one observation and respect calendar gaps. Fit imputers/encoders within chronological training folds. Use only weather forecasts and inventory information available at prediction time; same-day realized stockout or units_sold can leak the target.')
    md('## 19. Limitations and handoff\nNo external ground-truth claim for Rossmann accuracy or ingestion freshness. Historical missing dates and unknown competition dates remain explicit. The official cleaned dataset preserves all delivered observations after redundant duplicates are removed and injected missing keys restored. Use canonical weather fields; original weather columns are lineage only. Review quarantine and reconciliation before downstream use. This checkpoint does not implement forecasting.\n\nWhen run_all executes this notebook, it reuses that same run’s hash-verified pipeline results to avoid cleaning six million rows twice. Standalone Restart and Run All executes the production pipelines.')
    md('## 20. Completion evidence\nThe runner independently saves pytest XML, notebook execution status, input hashes and an execution manifest under cleaning/reports. See MEMBER5_COMPLETION_REPORT.md for requirement-by-requirement status.')
    nb.cells = cells
    nb.metadata.kernelspec = {'display_name':'Python 3 (Member 5)', 'language':'python', 'name':'member5'}
    nb.metadata.language_info = {'name':'python', 'version':sys.version.split()[0]}
    path = ROOT / 'cleaning/Cleaning.ipynb'
    nbf.write(nb,path)
    return path


def execute_notebook(mode='real', cwd=None, reuse_results=False):
    start = time.perf_counter()
    path = create_notebook()
    kernel_root = ROOT / 'cleaning/.jupyter'
    dump(kernel_root / 'kernels/member5/kernel.json', {'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'], 'display_name':'Python 3 (Member 5)', 'language':'python'})
    env = {'JUPYTER_PATH':str(kernel_root) + os.pathsep + os.environ.get('JUPYTER_PATH',''),
           'JUPYTER_RUNTIME_DIR':str(kernel_root / 'runtime'), 'IPYTHONDIR':str(ROOT / 'cleaning/.ipython'), 'MEMBER5_MODE':mode,
           'MEMBER5_REUSE_RESULTS':'1' if reuse_results else '0'}
    old = {k:os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        nb = nbf.read(path,as_version=4)
        client = NotebookClient(nb,timeout=1800,kernel_name='member5',resources={'metadata':{'path':str(cwd or ROOT)}})
        client.execute()
        nbf.write(nb,path)
        code_cells = [cell for cell in nb.cells if cell.cell_type == 'code']
        if any(cell.execution_count is None or any(o.output_type == 'error' for o in cell.outputs) for cell in code_cells):
            raise RuntimeError('Notebook contains unexecuted cells or errors')
        return {'status':'PASS','executed_code_cells':len(code_cells),'duration_seconds':time.perf_counter()-start,'working_directory':str(cwd or ROOT)}
    finally:
        for k,v in old.items():
            if v is None:
                os.environ.pop(k,None)
            else:
                os.environ[k] = v


def pipeline_result(part,mode=None):
    """Only reuse results when the runner supplies matching input/output checksums."""
    import json
    import hashlib
    from .config import REPORT,OUT
    from .audit import fingerprints
    mode = mode or os.environ.get('MEMBER5_MODE','real')
    if os.environ.get('MEMBER5_REUSE_RESULTS') != '1':
        if part == 'a':
            from .part_a_cleaning import run
            return run()
        from .run_part_b import run
        return run(mode)
    context = json.loads((REPORT/'notebook_execution_context.json').read_text(encoding='utf-8'))
    if context['mode'] != mode or context['input_hashes'] != fingerprints(ROOT):
        raise ValueError('Notebook execution context is stale or belongs to another mode')
    for name,expected in context['output_hashes'].items():
        path = ROOT/name
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f'Notebook output checksum mismatch: {name}')
    return context['part_a' if part == 'a' else 'part_b']
