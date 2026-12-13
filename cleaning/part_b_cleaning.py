"""Reusable business-rule cleaners; no access to injection ground truth."""
import numpy as np
import pandas as pd

from .config import KEY, SALES, INVENTORY, WEATHER, RANGES
from .quality_checks import dates, unique


def event(df, mask, error_type, repaired=None, reason=''):
    result = df.loc[mask, KEY].copy()
    result['error_type'] = error_type
    result['repaired'] = True if repaired is None else np.asarray(repaired)
    result['reason'] = reason
    return result


def remove_duplicate_rows(df):
    mask = df.duplicated()
    return df.loc[~mask].copy(), event(df, mask, 'duplicate_row')


def normalize_category_labels(df, master):
    df = df.copy()
    original = df.category_id.astype('string')
    normalized = original.str.strip().str.lower().str.replace(r'[\s\-]+', '_', regex=True).str.replace(r'_+', '_', regex=True)
    valid = normalized.isin(master.category_id)
    changed = original.ne(normalized).fillna(False) & valid
    df.loc[valid, 'category_id'] = normalized.loc[valid]
    return df, event(df, changed, 'category_label')


def quarantine_conflicts(df, master):
    bad_category = ~df.category_id.isin(master.category_id)
    conflict = df.duplicated(KEY, keep=False)
    mask = bad_category | conflict | df[KEY].isna().any(axis=1)
    quarantine = df.loc[mask].copy()
    quarantine['quarantine_reason'] = np.where(bad_category.loc[mask], 'unknown_category', 'conflicting_or_null_business_key')
    return df.loc[~mask].copy(), quarantine


def handle_missing_days(df, expected, observed_keys=None, inventory=None, weather=None, states=None):
    """Anti-join against authoritative observed coverage, never a calendar product."""
    unique(expected, KEY)
    keys = df[KEY] if observed_keys is None else observed_keys
    missing = expected.merge(keys[KEY].drop_duplicates(), on=KEY, how='left', indicator=True)
    missing = missing.loc[missing['_merge'].eq('left_only')].drop(columns='_merge')
    if missing.empty:
        return df.assign(record_restored=False, record_incomplete=False), event(df, pd.Series(False, index=df.index), 'missing_day')
    if inventory is not None:
        unique(inventory, KEY)
        # Cross-check inventory units_demand with authoritative Member 2 demand.
        inv = inventory[KEY + INVENTORY + (['units_demand'] if 'units_demand' in inventory else [])]
        missing = missing.merge(inv, on=KEY, how='left', validate='one_to_one', suffixes=('', '_inventory'))
        if 'units_demand_inventory' in missing:
            bad = missing.units_demand_inventory.notna() & missing.units_demand.ne(missing.units_demand_inventory)
            missing.loc[bad, INVENTORY] = np.nan
            missing = missing.drop(columns='units_demand_inventory')
    if states is not None:
        unique(states, ['store'])
        missing = missing.merge(states, on='store', how='left', validate='many_to_one')
    if weather is not None and 'state' in missing:
        unique(weather, ['state', 'date'])
        missing = missing.merge(weather, on=['state', 'date'], how='left', validate='many_to_one')
    for col in SALES + INVENTORY + WEATHER:
        if col not in missing:
            missing[col] = np.nan
    missing['record_restored'] = True
    missing['record_incomplete'] = missing[SALES + INVENTORY + WEATHER].isna().any(axis=1)
    audit = event(missing, np.ones(len(missing), dtype=bool), 'missing_day', ~missing.record_incomplete, 'Restore from upstream only; unavailable fields remain null')
    df = df.assign(record_restored=False, record_incomplete=False)
    return pd.concat([df, missing], ignore_index=True), audit


def impute_missing_discounts(df, master, medians=None, expected=None):
    df = df.copy()
    mask = df.discount_pct.isna()
    df['discount_recovery_method'] = 'observed'
    if expected is not None and mask.any():
        unique(expected, KEY)
        reference = expected.set_index(KEY).reindex(pd.MultiIndex.from_frame(df.loc[mask, KEY]))
        reference.index = df.index[mask]
        verified = reference[KEY[:0] + ['open','promo','units_demand','demand_eur']].eq(df.loc[mask, ['open','promo','units_demand','demand_eur']]).all(axis=1)
        sensitivity = reference.index.to_series().map(df.category_id).map(master.set_index('category_id').promo_sensitivity)
        lo = sensitivity.map(lambda x: RANGES.get(x, (np.nan,np.nan))[0])
        hi = sensitivity.map(lambda x: RANGES.get(x, (np.nan,np.nan))[1])
        valid = (reference.promo.eq(0) & reference.discount_pct.eq(0)) | (reference.promo.eq(1) & reference.discount_pct.between(lo,hi))
        indices = reference.index[verified & valid]
        df.loc[indices,'discount_pct'] = reference.loc[indices,'discount_pct']
        df.loc[indices,'discount_recovery_method'] = 'authoritative_upstream'
    # Global valid promo-only medians may be provided for partitioned REAL runs.
    if medians is None:
        medians = {}
        for row in master.itertuples():
            lo, hi = RANGES[row.promo_sensitivity]
            values = df.loc[df.category_id.eq(row.category_id) & df.promo.eq(1) & df.discount_pct.between(lo, hi), 'discount_pct']
            medians[row.category_id] = float(values.median()) if len(values) else (lo + hi) / 2
    df['discount_imputed'] = mask
    remaining = df.discount_pct.isna()
    df.loc[remaining & df.promo.eq(0), 'discount_pct'] = 0
    df.loc[remaining & df.promo.eq(0), 'discount_recovery_method'] = 'non_promo_zero'
    df.loc[remaining & df.promo.eq(1), 'discount_pct'] = df.loc[remaining & df.promo.eq(1), 'category_id'].map(medians)
    df.loc[remaining & df.promo.eq(1), 'discount_recovery_method'] = 'promo_median_or_sensitivity_midpoint'
    audit = event(df, mask, 'missing_discount', df.loc[mask, 'discount_pct'].notna())
    audit['reason'] = df.loc[mask,'discount_recovery_method'].to_numpy()
    return df, audit


def repair_negative_units(df, inventory=None):
    df = df.copy()
    mask = df.units_sold.lt(0)
    available = df.stock_start + df.units_delivered
    balance = available - df.stock_end
    demand_rule = np.minimum(available, df.units_demand)
    valid = (balance.eq(demand_rule) & balance.ge(0) & balance.mod(1).eq(0) &
             df[['stock_start', 'units_delivered', 'stock_end', 'units_demand']].notna().all(axis=1) &
             df[['stock_start', 'units_delivered', 'stock_end', 'units_demand']].ge(0).all(axis=1) &
             df.is_stockout.eq(available.lt(df.units_demand).astype(int)))
    df['negative_units_repaired'] = mask & valid
    method = pd.Series('inventory_balance_and_demand',index=df.index)
    if inventory is not None and mask.any():
        unique(inventory, KEY)
        ref = inventory.set_index(KEY).reindex(pd.MultiIndex.from_frame(df.loc[mask,KEY]))
        ref.index = df.index[mask]
        match_cols = ['stock_start','units_delivered','stock_end','is_stockout'] + (['units_demand'] if 'units_demand' in ref else [])
        source_agrees = ref[match_cols].eq(df.loc[mask,match_cols]).all(axis=1) & ref.units_sold.eq(balance.loc[mask])
        # A contradictory authoritative row blocks inference from an otherwise plausible balance.
        contradicted = ref.units_sold.notna() & ~source_agrees
        valid.loc[ref.index[contradicted]] = False
        method.loc[ref.index[source_agrees]] = 'authoritative_inventory_cross_checked'
        method.loc[ref.index[contradicted]] = 'authoritative_inventory_disagrees'
    df['negative_units_repaired'] = mask & valid
    df.loc[mask & valid, 'units_sold'] = balance.loc[mask & valid]
    audit = event(df, mask, 'negative_units', valid.loc[mask])
    audit['reason'] = method.loc[mask].to_numpy()
    return df, audit


def align_authoritative_weather(df, weather):
    """Keep delivered weather lineage and use Member 1's verified state-date source."""
    df = df.copy()
    cols = ['temp_c','rain_mm','is_rainy']
    for col in cols:
        df[col + '_upstream_original'] = df[col]
        df.loc[df.record_restored,col + '_upstream_original'] = np.nan
    df['weather_refreshed'] = False
    if weather is None:
        return df
    unique(weather,['state','date'])
    ref = weather.set_index(['state','date']).reindex(pd.MultiIndex.from_frame(df[['state','date']]))
    ref.index = df.index
    if ref[cols].isna().any().any():
        raise ValueError('Authoritative weather does not cover output state-date keys')
    if not ref.temp_c.between(-10,35).all() or not ref.rain_mm.between(0,60).all() or not ref.is_rainy.eq(ref.rain_mm.gt(1)).all():
        raise ValueError('Authoritative weather violates documented domains')
    df['weather_refreshed'] = df[cols].ne(ref[cols]).any(axis=1) & ~df.record_restored
    df[cols] = ref[cols]
    return df


def handle_stockout_days(df):
    df = df.copy()
    df['demand_not_observed'] = df.open.eq(0)
    df['observed_sales_censored'] = df.is_stockout.eq(1)
    df['invalid_target'] = df.units_sold.isna() | df.units_sold.lt(0) | df.units_sold.mod(1).ne(0)
    df['exclude_from_demand_training'] = df.open.ne(1) | df.observed_sales_censored | df.invalid_target | df.record_incomplete
    df['eligible_for_units_demand_training'] = df.open.eq(1) & df.units_demand.notna() & df.units_demand.ge(0) & df.units_demand.mod(1).eq(0) & ~df.record_incomplete
    df['genuine_zero_demand'] = df.open.eq(1) & df.units_demand.eq(0) & ~df.record_incomplete
    return df


def validation_masks(df, master, stores=None):
    masks = {}
    incomplete = df.get('record_incomplete', pd.Series(False, index=df.index))
    masks['null_required'] = df[SALES + INVENTORY + WEATHER].isna().any(axis=1) & ~incomplete
    masks['invalid_dates'] = df.date.isna() | ~df.date.between('2013-01-01', '2015-07-31')
    masks['unknown_category'] = ~df.category_id.isin(master.category_id)
    masks['unknown_store'] = ~df.store.isin(stores) if stores is not None else df.store.isna() | df.store.le(0) | df.store.mod(1).ne(0)
    masks['duplicate_keys'] = df.duplicated(KEY, keep=False)
    masks['exact_duplicates'] = df.duplicated()
    for col in ['open', 'promo', 'is_stockout', 'is_rainy']:
        masks['binary_' + col] = df[col].notna() & ~df[col].isin([0, 1])
    for col in ['demand_eur', 'units_demand', 'stock_start', 'units_delivered', 'units_sold', 'stock_end', 'rain_mm']:
        masks['negative_' + col] = df[col].lt(0) | (df[col].notna() & ~np.isfinite(df[col]))
        if col not in ['rain_mm', 'demand_eur']:
            masks['fractional_' + col] = df[col].notna() & df[col].mod(1).ne(0)
    sensitivity = df.category_id.map(master.set_index('category_id').promo_sensitivity)
    lo, hi = sensitivity.map(lambda x: RANGES.get(x, (np.nan, np.nan))[0]), sensitivity.map(lambda x: RANGES.get(x, (np.nan, np.nan))[1])
    masks['invalid_discount'] = (df.promo.eq(0) & df.discount_pct.notna() & df.discount_pct.ne(0)) | (df.promo.eq(1) & df.discount_pct.notna() & ~df.discount_pct.between(lo, hi))
    known = df[INVENTORY + ['units_demand']].notna().all(axis=1)
    available = df.stock_start + df.units_delivered
    masks['inventory_balance'] = known & df.stock_end.ne(available - df.units_sold)
    masks['sales_above_available'] = known & df.units_sold.gt(available)
    masks['sales_demand_rule'] = known & df.units_sold.ne(np.minimum(available, df.units_demand))
    masks['stockout_semantics'] = known & df.is_stockout.ne(available.lt(df.units_demand).astype(int))
    masks['closed_demand'] = df.open.eq(0) & (df.units_demand.gt(0) | df.demand_eur.gt(0) | df.units_sold.gt(0))
    masks['rain_semantics'] = df.rain_mm.notna() & df.is_rainy.notna() & df.is_rainy.ne(df.rain_mm.gt(1).astype(int))
    masks['invalid_temperature'] = df.temp_c.notna() & ~np.isfinite(df.temp_c)
    if 'exclude_from_demand_training' in df:
        required = df.open.ne(1) | df.is_stockout.eq(1) | df.units_sold.isna() | df.units_sold.lt(0) | df.units_sold.mod(1).ne(0) | incomplete
        masks['training_eligibility'] = df.exclude_from_demand_training.ne(required)
        demand_ok = df.open.eq(1) & df.units_demand.notna() & df.units_demand.ge(0) & df.units_demand.mod(1).eq(0) & ~incomplete
        masks['demand_eligibility'] = df.eligible_for_units_demand_training.ne(demand_ok)
    return {k: v.fillna(False) for k, v in masks.items()}


def validate_synthetic_data(df, master, stores=None):
    return {name: int(mask.sum()) for name, mask in validation_masks(df, master, stores).items()}


def clean_partition(raw, expected, master, states, inventory=None, weather=None, medians=None):
    missing_columns = set(SALES + INVENTORY + WEATHER) - set(raw)
    if missing_columns:
        raise ValueError(f'Upstream schema missing columns: {sorted(missing_columns)}')
    raw = raw.copy()
    raw['date'] = dates(raw.date)
    expected = expected.copy()
    expected['date'] = dates(expected.date)
    df, duplicates = remove_duplicate_rows(raw)
    df, categories = normalize_category_labels(df, master)
    observed_keys = df[KEY].copy()
    df, duplicates_after = remove_duplicate_rows(df)
    df, conflicts = quarantine_conflicts(df, master)
    df, missing = handle_missing_days(df, expected, observed_keys, inventory, weather, states)
    df, discounts = impute_missing_discounts(df, master, medians, expected)
    df, negatives = repair_negative_units(df, inventory)
    df = align_authoritative_weather(df, weather)
    masks = validation_masks(df, master, states.store)
    # Verify upstream coverage and store-state relationships, including additional rows.
    expected_index = pd.MultiIndex.from_frame(expected[KEY])
    masks['unexpected_key'] = pd.Series(~pd.MultiIndex.from_frame(df[KEY]).isin(expected_index), index=df.index)
    state_map = states.set_index('store').state
    masks['state_foreign_key'] = df.state.notna() & df.state.ne(df.store.map(state_map))
    bad = pd.DataFrame(masks).any(axis=1)
    invalid = df.loc[bad].copy()
    invalid['quarantine_reason'] = pd.DataFrame(masks).loc[bad].apply(lambda r: ','.join(r.index[r]), axis=1) if bad.any() else pd.Series(dtype='string')
    df = handle_stockout_days(df.loc[~bad].copy())
    quarantine_parts = [part for part in [conflicts, invalid] if len(part)]
    quarantine = pd.concat(quarantine_parts, ignore_index=True) if quarantine_parts else conflicts.iloc[:0].copy()
    event_parts = [part for part in [duplicates, duplicates_after, categories, missing, discounts, negatives] if len(part)]
    events = pd.concat(event_parts, ignore_index=True) if event_parts else duplicates.iloc[:0].copy()
    if len(quarantine):
        qkeys = pd.MultiIndex.from_frame(quarantine[KEY])
        events.loc[pd.MultiIndex.from_frame(events[KEY]).isin(qkeys), 'repaired'] = False
    validation = validate_synthetic_data(df, master, states.store)
    if any(validation.values()):
        raise ValueError(f'Clean output validation failed: {validation}')
    return df, events, quarantine, validation


def reconcile(events, expected_log, quarantine):
    required = {'error_type', 'rows_affected', 'description'}
    if set(expected_log.columns) != required or expected_log.error_type.duplicated().any():
        raise ValueError('Injected error log must have unique error_type and exact documented schema')
    known = {'duplicate_row', 'category_label', 'missing_day', 'missing_discount', 'negative_units'}
    if set(expected_log.error_type) != known or not pd.to_numeric(expected_log.rows_affected, errors='coerce').ge(0).all() or not expected_log.rows_affected.mod(1).eq(0).all():
        raise ValueError('Invalid injected error types/counts')
    rows = []
    qkeys = pd.MultiIndex.from_frame(quarantine[KEY]) if len(quarantine) else None
    for r in expected_log.itertuples():
        found = events.loc[events.error_type.eq(r.error_type)]
        detected, repaired = len(found), int(found.repaired.sum())
        quarantined = int(pd.MultiIndex.from_frame(found.loc[~found.repaired, KEY]).isin(qkeys).sum()) if qkeys is not None else 0
        unresolved = detected - repaired - quarantined
        partial = int((~found.repaired & found.error_type.eq('missing_day')).sum()) - quarantined if r.error_type == 'missing_day' else 0
        partial = max(0,partial)
        unresolved -= partial
        rows.append({'error_type': r.error_type, 'expected_count': int(r.rows_affected), 'detected_count': detected,
                     'repaired_count': repaired, 'partially_repaired_count': partial, 'quarantined_count': quarantined, 'unresolved_count': unresolved,
                     'difference': detected - r.rows_affected, 'detection_rate': detected / r.rows_affected if r.rows_affected else None,
                     'repair_rate': repaired / detected if detected else None,
                     'status': 'PASS' if detected == r.rows_affected and repaired == detected else 'REVIEW',
                     'explanation': 'Count agreement is not record-level accuracy. Overlaps may change counts; incomplete recovery remains explicit.'})
    return pd.DataFrame(rows)
