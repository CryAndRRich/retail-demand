"""Verify official artifacts without rerunning the full cleaning pipelines."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import nbformat
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from .config import ROOT, OUT, REPORT, SYN
from .audit import dump, fingerprints, LOG_COLUMNS
from .reporting import write_reports


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def run():
    started = time.perf_counter()
    m = json.loads((REPORT/'execution_manifest.json').read_text(encoding='utf-8'))
    if m['mode'] != 'REAL' or m['part_b']['mode'] != 'REAL' or m['status'] != 'PASS':
        raise ValueError('Finalization requires a successful official REAL run')
    before = json.loads((REPORT/'run_input_hashes_before.json').read_text(encoding='utf-8'))
    if fingerprints(ROOT) != before:
        raise ValueError('Protected input checksum changed since the official run')
    context = json.loads((REPORT/'notebook_execution_context.json').read_text(encoding='utf-8'))
    for name,expected_hash in context['output_hashes'].items():
        if file_hash(ROOT/name) != expected_hash:
            raise ValueError(f'Official output checksum changed: {name}')
    mandatory = ['cleaning/Cleaning.ipynb','cleaning/README.md','cleaning/reports/MEMBER5_COMPLETION_REPORT.md',
                 'data/processed/rossmann_clean.parquet','data/processed/rossmann_test_clean.parquet',
                 'data/processed/rossmann_store_clean.parquet','data/processed/sales_clean.parquet',
                 'data/processed/cleaning_log.csv','data/processed/part_a_initial_profile.csv',
                 'data/processed/part_a_quality_summary.csv','data/processed/part_a_quality_summary.json',
                 'data/processed/part_a_seven_dimensions.csv','data/processed/rossmann_missing_date_gaps.csv',
                 'data/processed/error_reconciliation.csv','data/processed/sales_missing_days_audit.csv',
                 'data/processed/part_b_initial_profile.json','data/processed/part_b_quality_summary.csv',
                 'data/processed/part_b_quality_summary.json','data/processed/part_b_final_validation.json',
                 'data/processed/weather_lineage_audit.csv','data/processed/quarantine.parquet',
                 'data/processed/quarantine_audit.csv','data/processed/unresolved_errors.csv',
                 'cleaning/reports/pytest_results.xml','cleaning/reports/pytest_output.txt',
                 'cleaning/reports/execution_manifest.json'] + m['charts']
    artifacts = []
    for name in mandatory:
        path = ROOT/name
        if not path.is_file():
            raise FileNotFoundError(f'Mandatory artifact missing: {name}')
        item = {'path':name,'exists':True,'bytes':path.stat().st_size,'readable':True,
                'provenance':'KAGGLE' if 'rossmann' in name or 'part_a' in name else 'REAL or combined KAGGLE+REAL',
                'validation_status':'PASS'}
        if path.suffix == '.parquet':
            p = pq.ParquetFile(path)
            item.update(rows=p.metadata.num_rows,columns=len(p.schema_arrow.names),schema={f.name:str(f.type) for f in p.schema_arrow})
            # Standard pandas loader is verified with the complete schema on one store.
            frame = pd.read_parquet(path,filters=[('store','=',1)])
            assert list(frame.columns) == p.schema_arrow.names
            if name.endswith('/sales_clean.parquet'):
                assert item['rows'] == m['part_b']['output_rows']
                assert set(pq.ParquetFile(SYN/'sales_synthetic_raw.parquet').schema_arrow.names).issubset(frame.columns)
                assert 'units_demand' in frame and 'exclude_from_demand_training' in frame
            item['pandas_load_verified'] = True
        elif path.suffix == '.csv':
            df = pd.read_csv(path)
            item.update(rows=len(df),columns=len(df.columns))
            if path.name == 'cleaning_log.csv':
                assert list(df) == LOG_COLUMNS
                assert not df.step.duplicated().any()
                assert df.step.str.startswith('A').any() and df.step.str.startswith('B').any()
                assert not df.astype(str).apply(lambda s:s.str.contains('MOCK')).any().any()
            if path.name == 'error_reconciliation.csv':
                expected = {'error_type','expected_count','detected_count','repaired_count','partially_repaired_count',
                            'quarantined_count','unresolved_count','difference','detection_rate','repair_rate','status','explanation'}
                assert set(df) == expected and df.status.eq('PASS').all()
            if path.name == 'part_b_quality_summary.csv':
                assert df.violations.eq(0).all()
        elif path.suffix == '.json':
            json.loads(path.read_text(encoding='utf-8'))
        elif path.suffix == '.ipynb':
            nb = nbformat.read(path,as_version=4)
            nbformat.validate(nb)
            code = [c for c in nb.cells if c.cell_type == 'code']
            assert len(code) == m['notebook']['executed_code_cells']
            assert all(c.execution_count is not None for c in code)
            assert not any(o.output_type == 'error' for c in code for o in c.outputs)
            text = '\n'.join(str(o.get('text',o.get('data',{}))) for c in code for o in c.outputs)
            assert 'EXECUTION MODE: REAL' in text
            assert 'EXECUTION MODE: MOCK' not in text
            item['executed_code_cells'] = len(code)
        elif path.suffix == '.png':
            with Image.open(path) as img:
                assert min(img.info.get('dpi',(0,0))) >= 200
                item['pixels'] = list(img.size)
                img.verify()
        else:
            path.read_text(encoding='utf-8')
        artifacts.append(item)
    log = pd.read_csv(OUT/'cleaning_log.csv')
    for step in log.step:
        folder = 'part_a' if step.startswith('A') else 'part_b_real'
        assert (ROOT/f'cleaning/figures/{folder}/{step}.png').is_file()
    changed = subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).splitlines()
    allowed = ('cleaning/','data/processed/')
    if any(not p.startswith(allowed) for p in changed):
        raise ValueError(f'Unexpected tracked changes: {changed}')
    subprocess.run(['git','diff','--check'],cwd=ROOT,check=True)
    status = subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)
    (REPORT/'git_status_final.txt').write_text(status,encoding='utf-8')
    result = {'status':'PASS','pandas_load_example':'PASS','notebook_output_mode':'REAL',
              'verified_artifacts':len(artifacts),'official_figure_count':len(m['charts']),
              'protected_inputs_unchanged':True,'output_checksums_verified':True,
              'git_tracked_changes':changed,'head_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
              'duration_seconds':time.perf_counter()-started}
    m['final_verification'] = result
    dump(REPORT/'execution_manifest.json',m)
    dump(REPORT/'final_verification.json',result)
    write_reports(m)
    # Documentation is generated from verified evidence; refresh its inventory after writing.
    for item in artifacts:
        path = ROOT/item['path']
        item['bytes'] = path.stat().st_size
        if path.suffix in ['.md','.json']:
            path.read_text(encoding='utf-8')
    dump(REPORT/'deliverable_inventory.json',artifacts)
    pd.DataFrame([{k:v for k,v in r.items() if k not in ['schema','pixels']} for r in artifacts]).to_csv(REPORT/'deliverable_inventory.csv',index=False)
    checklist = pd.read_csv(REPORT/'member5_checklist.csv')
    if not checklist.Status.eq('PASS').all():
        raise AssertionError('Completion checklist still has non-PASS mandatory requirements')
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__ == '__main__':
    run()
