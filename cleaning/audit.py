import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import pandas as pd
import numpy as np

LOG_COLUMNS = ['step', 'problem', 'rule', 'rows_affected', 'value_before', 'value_after', 'reason']


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=lambda x:x.item() if isinstance(x,np.generic) else str(x)), encoding='utf-8')


def environment():
    names = ['pandas', 'numpy', 'pyarrow', 'matplotlib', 'seaborn', 'pytest', 'jupyter', 'nbformat', 'nbclient', 'ipykernel', 'pypdf', 'psutil']
    return {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'dependencies': {n: importlib.metadata.version(n) for n in names}}


def fingerprints(root):
    paths = [p for folder in ['data/raw', 'data_generation', 'docs', 'eda'] for p in (root / folder).rglob('*') if p.is_file()]
    paths += [p for p in (root / 'data/synthetic').glob('*') if p.is_file()] + [root / 'README.md']
    result = {}
    for p in paths:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        result[str(p.relative_to(root))] = h.hexdigest()
    return result


class Audit:
    def __init__(self):
        self.rows = []
        self.charts = []

    def add(self, step, problem, rule, affected, before, after, reason, chart=None):
        self.rows.append(dict(zip(LOG_COLUMNS, [step, problem, rule, int(affected), before, after, reason])))
        self.charts.append((step, problem, chart if chart is not None else (before, after)))

    def frame(self):
        return pd.DataFrame(self.rows, columns=LOG_COLUMNS)


def parquet_roundtrip(df, path, keys):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    read = pd.read_parquet(path)
    pd.testing.assert_frame_equal(df.reset_index(drop=True), read.reset_index(drop=True), check_categorical=False)
    if read.duplicated(keys).any():
        raise ValueError(f'Duplicate keys in {path}')
    return len(read)
