import re
import json
import numpy as np
import pandas as pd


def snake_case(name):
    name = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', name)
    return re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', name).lower()


def normalize_columns(df):
    return df.rename(columns=snake_case)


def dates(values):
    return pd.to_datetime(values, format='%Y-%m-%d', errors='raise').dt.normalize()


def unique(df, keys):
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError(f'Null or duplicate business key: {keys}')


def join_metadata(df, metadata):
    unique(metadata, ['store'])
    out = df.merge(metadata, on='store', how='left', validate='many_to_one', indicator=True)
    if out['_merge'].ne('both').any():
        raise ValueError('Unknown store foreign key')
    return out.drop(columns='_merge')


def profile(df, name, keys):
    records = []
    for col in df:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s)
        records.append({'dataset': name, 'rows': len(df), 'columns': len(df.columns), 'column': col,
                        'dtype': str(s.dtype), 'missing_count': int(s.isna().sum()), 'missing_pct': float(s.isna().mean() * 100),
                        'unique_count': int(s.nunique()), 'values': json.dumps(s.dropna().unique().tolist(), default=str) if s.nunique() <= 40 else '',
                        'summary': json.dumps(s.describe().to_dict(), default=str),
                        'negative_count': int(s.lt(0).sum()) if numeric else 0,
                        'exact_duplicates': int(df.duplicated().sum()) if col == df.columns[0] else None,
                        'duplicate_keys': int(df.duplicated(keys).sum()) if col == df.columns[0] else None})
    return records
