"""Final artifact checks and fresh-kernel execution from the cleaning directory."""
import hashlib
import json
import subprocess
import time

import nbformat
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from .config import ROOT, OUT, REPORT, SYN
from .audit import dump, fingerprints, LOG_COLUMNS
from .notebook import execute_notebook
from .reporting import write_reports


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    start = time.perf_counter()
    manifest = json.loads((REPORT/'execution_manifest.json').read_text(encoding='utf-8'))
    mode = manifest['mode'].lower()
    protected = fingerprints(ROOT)
    data_paths = list(OUT.rglob('*.parquet'))
    if mode == 'mock':
        data_paths += list((SYN/'mock_member5').glob('*.parquet')) + list((SYN/'mock_member5').glob('*.csv'))
    before = {str(p.relative_to(ROOT)):digest(p) for p in data_paths}
    alternate = execute_notebook(mode,cwd=ROOT/'cleaning')
    after = {str(p.relative_to(ROOT)):digest(p) for p in data_paths}
    if before != after:
        raise AssertionError('Deterministic data outputs changed between repeated runs')
    if protected != fingerprints(ROOT):
        raise AssertionError('Protected input changed')
    verified = []
    for path in OUT.rglob('*'):
        if not path.is_file():
            continue
        if path.suffix == '.parquet':
            pfile = pq.ParquetFile(path)
            rows = sum(len(batch) for batch in pfile.iter_batches())
            assert rows == pfile.metadata.num_rows
        elif path.suffix == '.csv':
            frame = pd.read_csv(path)
            if path.name.startswith('cleaning_log'):
                assert list(frame) == LOG_COLUMNS
        elif path.suffix == '.json':
            json.loads(path.read_text(encoding='utf-8'))
        verified.append(str(path.relative_to(ROOT)))
    for path in (ROOT/'cleaning/figures').rglob('*.png'):
        with Image.open(path) as img:
            assert min(img.size) >= 1000
            assert min(img.info.get('dpi',(0,0))) >= 200
            img.verify()
    nb = nbformat.read(ROOT/'cleaning/Cleaning.ipynb',as_version=4)
    nbformat.validate(nb)
    assert all(cell.execution_count is not None for cell in nb.cells if cell.cell_type == 'code')
    assert not any(output.output_type == 'error' for cell in nb.cells if cell.cell_type == 'code' for output in cell.outputs)
    changed = subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).splitlines()
    if any(not name.startswith(('cleaning/','data/processed/','data/synthetic/mock_member5/')) for name in changed):
        raise AssertionError(f'Unrelated tracked changes: {changed}')
    subprocess.run(['git','diff','--check'],cwd=ROOT,check=True)
    status = subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)
    (REPORT/'git_status_final.txt').write_text(status,encoding='utf-8')
    result = {'status':'PASS','verified_processed_files':verified,'protected_inputs_unchanged':True,
              'deterministic_data_artifacts':len(before),'data_hashes':after,'alternate_working_directory_notebook':alternate,
              'figure_count':len(list((ROOT/'cleaning/figures').rglob('*.png'))),'git_tracked_changes':changed,
              'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
              'duration_seconds':time.perf_counter()-start}
    dump(REPORT/'final_verification.json',result)
    manifest['final_verification'] = result
    manifest['notebook']['alternate_working_directory'] = alternate
    dump(REPORT/'execution_manifest.json',manifest)
    write_reports(manifest)
    print({k:v for k,v in result.items() if k not in ['verified_processed_files','data_hashes']},flush=True)


if __name__ == '__main__':
    run()
