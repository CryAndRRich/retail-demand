"""Import absent official inputs verbatim from a local Git delivery; never overwrite."""
import argparse
import hashlib
import subprocess
from pathlib import Path
from .config import ROOT, REPORT
from .audit import dump, fingerprints


def run(repository, revision):
    repository = Path(repository).resolve()
    commit = subprocess.check_output(['git','-C',str(repository),'rev-parse',revision],text=True).strip()
    before = fingerprints(ROOT)
    names = ['data/synthetic/' + n for n in ['sales_synthetic_raw.parquet','injected_errors.csv','inventory_daily.parquet','supplier.csv','weather_daily.parquet']]
    sources = ['README.md','requirements.txt','docs/WORK_SPLIT.md','docs/DATA_DICTIONARY.md',
               'docs/Retail_FMCG_Demand_Forecasting_Project_Announcement.pdf',
               'data_generation/README.md','data_generation/products.py','data_generation/supply_chain.py',
               'data_generation/merge.py','data_generation/weather.py']
    records = []
    for name in names + sources:
        target = ROOT/name if name in names else REPORT/'upstream_sources'/commit/name
        blob = subprocess.check_output(['git','-C',str(repository),'rev-parse',f'{commit}:{name}'],text=True).strip()
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            with target.open('xb') as stream:
                subprocess.run(['git','-C',str(repository),'cat-file','blob',blob],stdout=stream,check=True)
        actual = subprocess.check_output(['git','hash-object',str(target)],text=True).strip()
        if actual != blob:
            raise ValueError(f'Existing file differs from delivery; not overwritten: {target}')
        records.append({'source_path':name,'local_path':str(target.relative_to(ROOT)),
                        'git_blob':blob,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'bytes':target.stat().st_size})
    assert all(fingerprints(ROOT).get(k) == v for k,v in before.items())
    dump(REPORT/'real_delivery_provenance.json',{'repository':str(repository.relative_to(ROOT)),
         'remote':'https://github.com/CryAndRRich/retail-demand.git','commit':commit,'files':records,'preexisting_inputs_unchanged':True})
    dump(REPORT/'real_input_hashes_before.json',fingerprints(ROOT))
    print(f'Verified {len(records)} delivered files at {commit}; existing inputs unchanged.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repository',required=True)
    parser.add_argument('--revision',default='origin/curr')
    args = parser.parse_args()
    run(args.repository,args.revision)
