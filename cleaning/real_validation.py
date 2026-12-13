"""Memory-bounded profiling and independent persisted-output verification."""
from collections import Counter
import threading
import time
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq

from .config import KEY, SALES, INVENTORY, WEATHER, RANGES
from .quality_checks import dates, unique
from .part_b_cleaning import validate_synthetic_data


class MemoryMonitor:
    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample,daemon=True)

    def _sample(self):
        process = psutil.Process()
        while not self.stop.is_set():
            processes = [process] + process.children(recursive=True)
            total = 0
            for proc in processes:
                try:
                    total += proc.memory_info().rss
                except psutil.Error:
                    pass
            self.peak = max(self.peak,total)
            self.stop.wait(.1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()


class ProfileAccumulator:
    def __init__(self):
        self.rows = 0
        self.nulls, self.negative, self.sums, self.counts = Counter(),Counter(),Counter(),Counter()
        self.minimum, self.maximum, self.types, self.values = {},{},{},{}
        self.exact_duplicates = self.duplicate_keys = 0

    def update(self,df,keys):
        self.rows += len(df)
        self.exact_duplicates += int(df.duplicated().sum())
        self.duplicate_keys += int(df.duplicated(keys).sum())
        self.nulls.update({k:int(v) for k,v in df.isna().sum().items()})
        for col in df:
            s = df[col]
            self.types[col] = str(s.dtype)
            if pd.api.types.is_numeric_dtype(s):
                self.negative[col] += int(s.lt(0).sum())
                self.sums[col] += float(s.sum())
                self.counts[col] += int(s.count())
            if s.notna().any():
                low,high = s.min(),s.max()
                self.minimum[col] = min(self.minimum.get(col,low),low)
                self.maximum[col] = max(self.maximum.get(col,high),high)
            if col in ['store','category_id','state','open','promo','is_stockout','is_rainy','supplier_id','error_type']:
                self.values.setdefault(col,set()).update(s.dropna().unique())

    def result(self):
        return {'rows':self.rows,'columns':len(self.types),'schema':self.types,'missing_counts':dict(self.nulls),
                'missing_percent':{k:100*v/self.rows if self.rows else 0 for k,v in self.nulls.items()},
                'negative_counts':dict(self.negative),'minimum':self.minimum,'maximum':self.maximum,
                'numeric_mean':{k:self.sums[k]/self.counts[k] for k in self.sums if self.counts[k]},
                'categorical_values':{k:sorted(map(str,v)) for k,v in self.values.items()},
                'exact_duplicates':self.exact_duplicates,'duplicate_business_keys':self.duplicate_keys}


def streaming_discount_medians(path,master):
    hist = {r.category_id:Counter() for r in master.itertuples()}
    sensitivity = master.set_index('category_id').promo_sensitivity.to_dict()
    for batch in pq.ParquetFile(path).iter_batches(columns=['category_id','promo','discount_pct'],batch_size=100000):
        df = batch.to_pandas()
        df.category_id = df.category_id.astype('string').str.strip().str.lower().str.replace(r'[\s\-]+','_',regex=True).str.replace(r'_+','_',regex=True)
        for category, group in df.loc[df.promo.eq(1)].groupby('category_id'):
            if category in hist:
                lo,hi = RANGES[sensitivity[category]]
                hist[category].update(group.loc[group.discount_pct.between(lo,hi),'discount_pct'].value_counts().to_dict())
    medians = {}
    for category, counts in hist.items():
        if not counts:
            medians[category] = sum(RANGES[sensitivity[category]])/2
            continue
        values = sorted(counts)
        cumulative = np.cumsum([counts[x] for x in values])
        n = int(cumulative[-1])
        medians[category] = float(np.mean([values[np.searchsorted(cumulative,rank+1)] for rank in [(n-1)//2,n//2]]))
    return medians


def validate_persisted(path,master,states,base_path,inventory_path=None,weather=None):
    """Read every row back; check keys and authoritative lineage across complete stores."""
    pfile = pq.ParquetFile(path)
    violations = Counter()
    seen_stores, categories = set(),set()
    rows, date_min, date_max = 0,None,None
    original_weather_nulls = 0
    for number in range(pfile.num_row_groups):
        df = pfile.read_row_group(number).to_pandas()
        stores = set(df.store.dropna().astype(int))
        if seen_stores & stores:
            raise ValueError('Output row groups split a store; global key verification requires full-store groups')
        seen_stores.update(stores)
        categories.update(df.category_id.dropna().tolist())
        rows += len(df)
        if not len(df):
            continue
        date_min = df.date.min() if date_min is None else min(date_min,df.date.min())
        date_max = df.date.max() if date_max is None else max(date_max,df.date.max())
        violations.update(validate_synthetic_data(df,master,states.store))
        violations['missing_required_values'] += int(df[SALES+INVENTORY+WEATHER].isna().any(axis=1).sum())
        violations['state_foreign_key'] += int(df.state.ne(df.store.map(states.set_index('store').state)).sum())
        base = pd.read_parquet(base_path,filters=[('store','in',sorted(stores))])
        base['date'] = dates(base.date)
        unique(base,KEY)
        target_index = pd.MultiIndex.from_frame(df[KEY])
        source_index = pd.MultiIndex.from_frame(base[KEY])
        violations['missing_expected_keys'] += len(source_index.difference(target_index))
        violations['unexpected_keys'] += len(target_index.difference(source_index))
        aligned = base.set_index(KEY).reindex(target_index)
        aligned.index = df.index
        for col in [c for c in SALES if c not in KEY]:
            violations['source_sales_' + col] += int(df[col].ne(aligned[col]).sum())
        if inventory_path is not None and inventory_path.exists():
            inv = pd.read_parquet(inventory_path,filters=[('store','in',sorted(stores))])
            inv['date'] = dates(inv.date)
            unique(inv,KEY)
            inv = inv.set_index(KEY).reindex(target_index)
            inv.index = df.index
            for col in INVENTORY:
                violations['source_inventory_' + col] += int(df[col].ne(inv[col]).sum())
            ordered = df.sort_values(['store','category_id','date'])
            previous = ordered.groupby(['store','category_id'],observed=True).stock_end.shift()
            violations['stock_continuity'] += int((previous.notna() & ordered.stock_start.ne(previous)).sum())
            violations['delivery_on_closed_day'] += int((df.open.eq(0) & df.units_delivered.ne(0)).sum())
        if weather is not None:
            w = weather.set_index(['state','date']).reindex(pd.MultiIndex.from_frame(df[['state','date']]))
            w.index = df.index
            for col in ['temp_c','rain_mm','is_rainy']:
                violations['source_weather_' + col] += int(df[col].ne(w[col]).sum())
        original_weather_nulls += int(df.filter(like='_upstream_original').isna().any(axis=1).sum())
    return {'rows':rows,'columns':len(pfile.schema_arrow.names),'schema':{f.name:str(f.type) for f in pfile.schema_arrow},
            'bytes':path.stat().st_size,'store_count':len(seen_stores),'categories':sorted(categories),
            'date_min':str(date_min),'date_max':str(date_max),'violations':dict(violations),
            'structural_original_weather_missing_rows':original_weather_nulls,
            'status':'PASS' if not any(violations.values()) else 'FAIL'}
