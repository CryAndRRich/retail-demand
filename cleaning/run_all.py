import argparse
import json
import os
import subprocess
import sys
import time
import hashlib
import shutil
import psutil
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from .config import ROOT, REPORT, OUT, SEED
from .audit import dump, environment, fingerprints
from .part_a_cleaning import run as run_a
from .run_part_b import run as run_b, select_mode
from .inspect_inputs import inspect_upstream, inspect_real_inputs
from .notebook import execute_notebook, create_notebook
from .reporting import write_reports
from .real_validation import MemoryMonitor


def run_tests():
    start = time.perf_counter()
    env = os.environ.copy()
    env['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
    command = [sys.executable,'-m','pytest','cleaning/tests','-v','--junitxml=cleaning/reports/pytest_results.xml','-o','cache_dir=cleaning/.pytest_cache']
    proc = subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True)
    (REPORT/'pytest_output.txt').write_text(proc.stdout + proc.stderr,encoding='utf-8')
    tree = ET.parse(REPORT/'pytest_results.xml')
    suites = list(tree.getroot().iter('testsuite'))
    totals = {k:sum(int(s.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']}
    result = {'passed':totals['tests']-totals['failures']-totals['errors']-totals['skipped'], 'failed':totals['failures'], 'errors':totals['errors'], 'skipped':totals['skipped'], 'duration_seconds':time.perf_counter()-start}
    if proc.returncode:
        raise RuntimeError(f'Tests failed: {result}; see cleaning/reports/pytest_output.txt')
    print(f'Tests: {result}',flush=True)
    return result


def run(mode='auto', execute=False):
    start = time.perf_counter()
    REPORT.mkdir(parents=True,exist_ok=True)
    initial = fingerprints(ROOT)
    dump(REPORT/'run_input_hashes_before.json',initial)
    resources = {'memory_total_bytes':psutil.virtual_memory().total,'memory_available_bytes':psutil.virtual_memory().available,
                 'disk_free_bytes':shutil.disk_usage(ROOT).free}
    if not (REPORT/'input_hashes_before.json').exists():
        dump(REPORT/'input_hashes_before.json',initial)
    selected = select_mode(mode)
    real_inputs = inspect_real_inputs() if selected == 'real' else {}
    env = environment()
    dump(REPORT/'environment.json',env)
    (ROOT/'cleaning/requirements.lock.txt').write_text('\n'.join(f'{k}=={v}' for k,v in env['dependencies'].items())+'\n',encoding='utf-8')
    print('Inspecting all upstream category rows',flush=True)
    upstream = inspect_upstream()
    stage = time.perf_counter()
    a = run_a()
    a_time = time.perf_counter()-stage
    stage = time.perf_counter()
    b = run_b(selected)
    b_time = time.perf_counter()-stage
    tests = run_tests()
    # The notebook verifies checksums and renders this run, avoiding duplicate full-data cleaning.
    output_hashes = {}
    for path in [OUT/'rossmann_clean.parquet',OUT/'rossmann_test_clean.parquet',OUT/'rossmann_store_clean.parquet',ROOT/b['output_path'],OUT/'cleaning_log.csv']:
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                h.update(block)
        output_hashes[str(path.relative_to(ROOT))] = h.hexdigest()
    dump(REPORT/'notebook_execution_context.json',{'mode':selected,'input_hashes':initial,'output_hashes':output_hashes,'part_a':a,'part_b':b})
    nb = execute_notebook(selected,reuse_results=True) if execute else {'status':'NOT VERIFIED','reason':'Notebook execution not requested'}
    if not execute and not (ROOT/'cleaning/Cleaning.ipynb').exists():
        create_notebook()
    after = fingerprints(ROOT)
    dump(REPORT/'input_hashes_after.json',after)
    dump(REPORT/'run_input_hashes_after.json',after)
    if initial != after:
        raise RuntimeError('Protected inputs changed during execution')
    # Compare this run's baseline: upstream updates between tasks are legitimate.
    preserved = initial == after
    manifest = {'status':'PASS' if not b['unresolved_issues'] else 'REVIEW', 'mode':selected.upper(), 'completed_utc':datetime.now(timezone.utc).isoformat(),
                'random_seed':SEED,'environment':env,'part_a':a,'part_b':b,'upstream_profile_rows':upstream['rows'],
                'real_input_inventory':real_inputs,'machine_resources':resources,
                'input_paths':[f'data/raw/{name}.csv' for name in a['input_rows']] + ['data/synthetic/category_master.csv','data/synthetic/sales_category_daily.parquet'] + b['input_paths'],
                'tests':tests,'notebook':nb,'stage_seconds':{'part_a':a_time,'part_b':b_time},
                'protected_inputs_unchanged':preserved and initial == after,'charts':[str(p.relative_to(ROOT)) for folder in ['part_a','part_b_real' if selected == 'real' else 'part_b_mock'] for p in (ROOT/'cleaning/figures'/folder).glob('*.png')],
                'outputs':[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size} for p in OUT.glob('*') if p.is_file() and not p.name.startswith('.')],
                'duration_seconds':time.perf_counter()-start,
                'unresolved_issues':b['unresolved_issues'] + (['Official Part B REAL execution blocked: upstream raw sales and error log absent.'] if selected == 'mock' else [])}
    dump(REPORT/'execution_manifest.json',manifest)
    write_reports(manifest)
    print(f'Completed {selected.upper()} run in {manifest["duration_seconds"]:.3f}s. Notebook: {nb["status"]}. See completion report.',flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['auto','mock','real'],default='auto')
    parser.add_argument('--execute-notebook',action='store_true')
    args = parser.parse_args()
    try:
        with MemoryMonitor() as memory:
            manifest = run(args.mode,args.execute_notebook)
        manifest['peak_process_tree_rss_bytes'] = memory.peak
        manifest['peak_memory_method'] = 'Sampled summed RSS of runner and child processes every 0.1 seconds; shared pages may be counted twice.'
        dump(REPORT/'execution_manifest.json',manifest)
        write_reports(manifest)
        if manifest['mode'] == 'REAL' and args.execute_notebook:
            from .finalize_real import run as finalize
            finalize()
    except Exception as exc:
        dump(REPORT/'execution_failure.json',{'status':'FAIL','exception':type(exc).__name__,'message':str(exc)})
        raise
