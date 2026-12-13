"""Development-only stock/weather simulation and isolated error injection."""
import numpy as np
import pandas as pd

from .config import SYN, RAW, KEY, INVENTORY, SEED
from .quality_checks import normalize_columns, dates, unique
from .audit import dump

COUNTS = {'duplicate_row': 100, 'category_label': 200, 'missing_day': 50, 'missing_discount': 100, 'negative_units': 20}


def simulate_inventory(sales, master, seed=SEED):
    rng = np.random.default_rng(seed)
    blocks = []
    leads = master.set_index('category_id').lead_time_mean_days
    for (store, category), group in sales.groupby(['store', 'category_id'], sort=True):
        group = group.sort_values('date').copy()
        demands = group.units_demand.to_numpy()
        # Fixture initialization uses the first 28 observations; not a forecast feature.
        stock = int(np.ceil(14 * demands[:28].mean()))
        pending, history, rows = [], [], []
        lead = int(leads[category])
        for row in group.itertuples():
            start = stock
            # Match the REAL delivery contract: overdue deliveries wait for an open day.
            delivered = sum(q for due, q in pending if due <= row.date) if row.open == 1 else 0
            if row.open == 1:
                pending = [(due, q) for due, q in pending if due > row.date]
            stock += delivered
            # Review at start of Monday; use only past demand and inventory position.
            if row.date.dayofweek == 0:
                past = np.asarray(history[-28:], dtype=float)
                mean = past.mean() if len(past) else 0
                std = past.std(ddof=0) if len(past) else 0
                target = int(np.ceil(mean * (lead + 7) + 1.65 * std * np.sqrt(lead)))
                order = max(0, target - stock - sum(q for _, q in pending))
                delay = lead + int(rng.integers(-1, 2)) + (3 if rng.random() < .05 else 0)
                if order:
                    pending.append((row.date + pd.Timedelta(days=delay), order))
            sold = min(stock, int(row.units_demand))
            stock -= sold
            rows.append((start, delivered, sold, stock, int(sold < row.units_demand)))
            history.append(row.units_demand)
        group[INVENTORY] = pd.DataFrame(rows, index=group.index, columns=INVENTORY)
        blocks.append(group)
    return pd.concat(blocks, ignore_index=True).sort_values(KEY).reset_index(drop=True)


def inject_errors(reference, counts=None, seed=SEED):
    counts = counts or COUNTS
    rng = np.random.default_rng(seed)
    dirty = reference.copy()
    remaining = set(dirty.index)
    manifest = []
    selections = {}
    # Restrict first, then choose other error types from disjoint eligible rows.
    for error in ['missing_discount', 'negative_units', 'category_label', 'missing_day', 'duplicate_row']:
        candidates = sorted(remaining)
        if error == 'missing_discount':
            candidates = [i for i in candidates if dirty.loc[i, 'promo'] == 1]
        if error == 'negative_units':
            candidates = [i for i in candidates if dirty.loc[i, 'units_sold'] > 0]
        if len(candidates) < counts[error]:
            raise ValueError(f'Insufficient eligible fixture rows for {error}')
        chosen = rng.choice(candidates, counts[error], replace=False)
        selections[error] = chosen
        remaining.difference_update(chosen)
        for i in chosen:
            r = reference.loc[i]
            field = {'category_label': 'category_id', 'missing_discount': 'discount_pct', 'negative_units': 'units_sold'}.get(error)
            manifest.append({**r[KEY].to_dict(), 'error_type': error, 'field': field or 'row', 'original_value': r[field] if field else 'present'})
    ix = selections['category_label']
    dirty.loc[ix, 'category_id'] = [c.replace('_', ' ').title() if j % 2 else c.upper() + ' ' for j, c in enumerate(dirty.loc[ix, 'category_id'])]
    dirty.loc[selections['missing_discount'], 'discount_pct'] = np.nan
    dirty.loc[selections['negative_units'], 'units_sold'] *= -1
    dirty = dirty.drop(index=selections['missing_day'])
    dirty = pd.concat([dirty, reference.loc[selections['duplicate_row']]], ignore_index=True)
    log = pd.DataFrame([{'error_type': error, 'rows_affected': count, 'description': 'MOCK development injection; disjoint source keys; seed 42'} for error, count in counts.items()])
    return dirty, log, pd.DataFrame(manifest)


def generate():
    folder = SYN / 'mock_member5'
    folder.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(SYN / 'category_master.csv')
    # Includes store 13 with the natural 2014 H2 gap; June supplies pre-gap observations.
    selected = list(range(1, 21))
    sales = pd.read_parquet(SYN / 'sales_category_daily.parquet', filters=[('store', 'in', selected), ('date', '>=', '2014-01-01'), ('date', '<=', '2014-12-31')])
    sales['date'] = dates(sales.date)
    unique(sales, KEY)
    sales = sales.sort_values(KEY).reset_index(drop=True)
    states = normalize_columns(pd.read_csv(RAW / 'store_states.csv'))
    reference = simulate_inventory(sales, master)
    reference = reference.merge(states, on='store', validate='many_to_one')
    weather = reference[['state', 'date']].drop_duplicates().sort_values(['state', 'date']).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    weather['temp_c'] = (10 + 13 * np.cos(2 * np.pi * (weather.date.dt.dayofyear - 200) / 365.25) + rng.normal(0, 3, len(weather))).clip(-10,35).round(2)
    weather['rain_mm'] = np.where(rng.random(len(weather)) < .4, rng.gamma(2, 2, len(weather)), 0).clip(0,60).round(2)
    weather['is_rainy'] = weather.rain_mm.gt(1).astype('int8')
    reference = reference.merge(weather, on=['state', 'date'], validate='many_to_one')
    dirty, error_log, manifest = inject_errors(reference)
    # Public fixture sources are legitimate inputs, analogous to Members 1/3 outputs.
    # The cleaning API never receives sales_reference or injection_manifest.
    sales.to_parquet(folder / 'sales_upstream_MOCK.parquet', index=False)
    reference[KEY + ['units_demand'] + INVENTORY].to_parquet(folder / 'inventory_daily_MOCK.parquet', index=False)
    weather.to_parquet(folder / 'weather_daily_MOCK.parquet', index=False)
    reference.to_parquet(folder / 'sales_reference_MOCK.parquet', index=False)
    dirty.to_parquet(folder / 'sales_synthetic_raw_MOCK.parquet', index=False)
    error_log.to_csv(folder / 'injected_errors_MOCK.csv', index=False)
    manifest.to_csv(folder / 'injection_manifest_MOCK.csv', index=False)
    dump(folder / 'fixture_metadata.json', {'seed': SEED, 'stores': selected, 'start': '2014-01-01', 'end': '2014-12-31', 'source_rows': len(sales), 'dirty_rows': len(dirty), 'stockout_rows': int(reference.is_stockout.sum()), 'natural_gap_keys': len(selected) * 365 * len(master) - len(sales), 'simplifications': ['Initial stock uses first 28 observed days; only fixture initialization.', 'At historical gaps pending deliveries are received on next observed date; no fictitious daily demand.', 'No expiry simulation; no supplier table; category master lead times used.']})
    return folder
