"""Streaming profile of full Member 2 data, without modifying upstream files."""
from collections import Counter
import pandas as pd
import pyarrow.parquet as pq
from .config import SYN, REPORT, RANGES, RAW
from .audit import dump


def inspect_upstream():
    path = SYN / 'sales_category_daily.parquet'
    parquet = pq.ParquetFile(path)
    master = pd.read_csv(SYN / 'category_master.csv').set_index('category_id')
    count, missing, categories, stores = 0, Counter(), Counter(), set()
    minimum, maximum, sums, squares, nonmissing = {}, {}, Counter(), Counter(), Counter()
    violations = Counter()
    for batch in parquet.iter_batches(batch_size=150000):
        df = batch.to_pandas()
        count += len(df)
        missing.update(df.isna().sum().to_dict())
        categories.update(df.category_id.value_counts().to_dict())
        stores.update(df.store.unique())
        for col in df.select_dtypes('number'):
            s = df[col].astype(float)
            minimum[col] = min(minimum.get(col, float('inf')), s.min())
            maximum[col] = max(maximum.get(col, float('-inf')), s.max())
            sums[col] += s.sum()
            squares[col] += (s*s).sum()
            nonmissing[col] += s.count()
            violations['negative_' + col] += int(s.lt(0).sum())
        minimum['date'] = min(minimum.get('date', '9999'), df.date.min())
        maximum['date'] = max(maximum.get('date', ''), df.date.max())
        sensitivity = df.category_id.map(master.promo_sensitivity)
        low = sensitivity.map(lambda x: RANGES[x][0])
        high = sensitivity.map(lambda x: RANGES[x][1])
        violations['invalid_discount'] += int(((df.promo.eq(1) & ~df.discount_pct.between(low,high)) | (df.promo.eq(0) & df.discount_pct.ne(0))).sum())
        violations['closed_positive_demand'] += int((df.open.eq(0) & (df.units_demand.ne(0) | df.demand_eur.ne(0))).sum())
    result = {'rows':count,'schema':str(parquet.schema_arrow),'missing':{k:int(v) for k,v in missing.items()},'category_counts':{k:int(v) for k,v in categories.items()},
              'stores':len(stores),'min':minimum,'max':maximum,'mean':{k:sums[k]/nonmissing[k] for k in sums},
              'std_population':{k:max(0,squares[k]/nonmissing[k]-(sums[k]/nonmissing[k])**2)**.5 for k in sums},
              'violations':dict(violations),'upstream_availability':{n:(SYN/n).exists() for n in ['sales_synthetic_raw.parquet','injected_errors.csv','inventory_daily.parquet','supplier.csv','weather_daily.parquet']},
              'schema_discrepancies':['Date is text YYYY-MM-DD upstream, converted to timestamp in cleaned outputs.', 'Latest delivered dictionary and upstream code are preserved verbatim in reports/upstream_sources; original root documents were not overwritten.']}
    dump(REPORT / 'upstream_profile.json',result)
    return result


def inspect_real_inputs():
    from .real_validation import ProfileAccumulator
    from .quality_checks import unique, dates
    required = ['sales_synthetic_raw.parquet','injected_errors.csv','inventory_daily.parquet','supplier.csv','weather_daily.parquet','sales_category_daily.parquet','category_master.csv']
    missing = [str(SYN/n) for n in required if not (SYN/n).exists()]
    if missing:
        raise FileNotFoundError(f'Missing REAL inputs: {missing}')
    result = {}
    for name,keys in [('weather_daily.parquet',['state','date']),('supplier.csv',['category_id']),('category_master.csv',['category_id']),('injected_errors.csv',['error_type'])]:
        path = SYN/name
        df = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)
        unique(df,keys)
        p = ProfileAccumulator()
        p.update(df,keys)
        result[name] = {'path':str(path.relative_to(SYN.parent.parent)),'bytes':path.stat().st_size,**p.result()}
    weather = pd.read_parquet(SYN/'weather_daily.parquet')
    weather['date'] = dates(weather.date)
    states = pd.read_csv(RAW/'store_states.csv')
    if set(weather.state) != set(states.State) or not weather.groupby('state').date.nunique().eq(942).all():
        raise ValueError('Weather state/date coverage differs from project contract')
    supplier = pd.read_csv(SYN/'supplier.csv').set_index('category_id')
    master = pd.read_csv(SYN/'category_master.csv').set_index('category_id')
    if set(supplier.index) != set(master.index) or not supplier.lead_time_mean_days.eq(master.lead_time_mean_days).all():
        raise ValueError('Supplier category or lead-time mismatch')
    if not supplier.late_delivery_prob.eq(.05).all() or not supplier.lead_time_std_days.eq(.82).all():
        raise ValueError('Supplier settings differ from actual Member 3 simulation')
    for name in ['sales_synthetic_raw.parquet','inventory_daily.parquet','sales_category_daily.parquet']:
        path = SYN/name
        p = pq.ParquetFile(path)
        result[name] = {'path':str(path.relative_to(SYN.parent.parent)),'bytes':path.stat().st_size,'rows':p.metadata.num_rows,'columns':len(p.schema_arrow.names),'schema':{f.name:str(f.type) for f in p.schema_arrow}}
    dump(REPORT/'real_input_inventory.json',result)
    return result
