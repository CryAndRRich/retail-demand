import argparse
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import ROOT, SYN, RAW, OUT, KEY, INVENTORY, WEATHER, SALES, RANGES
from .audit import Audit, dump
from .quality_checks import normalize_columns, dates, unique, profile
from .part_b_cleaning import clean_partition, reconcile, normalize_category_labels, validate_synthetic_data
from .mock_generator import generate
from .visualization import audit_charts, comparison
from .real_validation import ProfileAccumulator, streaming_discount_medians, validate_persisted


def select_mode(mode, sales_path=None, errors_path=None):
    sales_path = sales_path or SYN / 'sales_synthetic_raw.parquet'
    errors_path = errors_path or SYN / 'injected_errors.csv'
    presence = sales_path.exists(), errors_path.exists()
    if mode == 'mock':
        return 'mock'
    if mode == 'real':
        if not all(presence):
            raise FileNotFoundError('REAL requires both sales_synthetic_raw.parquet and injected_errors.csv')
        return 'real'
    if mode != 'auto':
        raise ValueError('Mode must be auto, mock or real')
    if any(presence) and not all(presence):
        raise FileNotFoundError('Incomplete upstream delivery: only one official Part B input exists; refusing MOCK fallback')
    return 'real' if all(presence) else 'mock'


def evaluate_mock(events, clean_path, folder):
    manifest = pd.read_csv(folder / 'injection_manifest_MOCK.csv', parse_dates=['date'])
    reference = pd.read_parquet(folder / 'sales_reference_MOCK.parquet').set_index(KEY)
    clean = pd.read_parquet(clean_path).set_index(KEY)
    results = []
    for error, truth in manifest.groupby('error_type'):
        predicted = events.loc[events.error_type.eq(error), KEY].drop_duplicates()
        truth_idx = pd.MultiIndex.from_frame(truth[KEY])
        pred_idx = pd.MultiIndex.from_frame(predicted)
        tp = len(truth_idx.intersection(pred_idx))
        fields = {'category_label': ['category_id'], 'missing_discount': ['discount_pct'], 'negative_units': ['units_sold'], 'missing_day': [c for c in reference.columns], 'duplicate_row': []}[error]
        recovered = 0
        absolute_errors = []
        for key in truth_idx:
            if key not in clean.index:
                continue
            if error in ['duplicate_row', 'category_label']:
                recovered += 1
            else:
                actual, target = clean.loc[key, fields], reference.loc[key, fields]
                equal = all(np.isclose(float(a), float(b)) if isinstance(b, (int, float, np.number)) else a == b for a, b in zip(actual, target))
                recovered += int(equal)
                if error == 'missing_discount':
                    absolute_errors.append(abs(float(actual.iloc[0]) - float(target.iloc[0])))
        results.append({'error_type': error, 'true_positives': tp, 'false_positives': len(pred_idx.difference(truth_idx)),
                        'false_negatives': len(truth_idx.difference(pred_idx)), 'exact_value_recoveries': recovered,
                        'mean_absolute_discount_error_percentage_points': np.mean(absolute_errors) if absolute_errors else None,
                        'note': 'Verified upstream values are exact recovery; median fallback is only statistical repair.'})
    return pd.DataFrame(results)


def run(mode='auto'):
    start = time.perf_counter()
    mode = select_mode(mode)
    mock = mode == 'mock'
    source = generate() if mock else SYN
    suffix = '_MOCK' if mock else ''
    folder = OUT / 'mock_member5' if mock else OUT
    folder.mkdir(parents=True, exist_ok=True)
    fig = ROOT / 'cleaning/figures' / ('part_b_mock' if mock else 'part_b_real')
    raw_path = source / f'sales_synthetic_raw{suffix}.parquet'
    base_path = source / 'sales_upstream_MOCK.parquet' if mock else SYN / 'sales_category_daily.parquet'
    inv_path = source / f'inventory_daily{suffix}.parquet'
    weather_path = source / f'weather_daily{suffix}.parquet'
    log_path = source / f'injected_errors{suffix}.csv'
    output = folder / f'sales_clean{suffix}.parquet'
    staging = folder / f'.sales_clean{suffix}.staging.parquet'
    master = pd.read_csv(SYN / 'category_master.csv')
    canonical = {'baby_care', 'hair_body_care', 'skin_care_cosmetics', 'household_cleaning', 'food_drinks', 'health_vitamins'}
    if set(master.category_id) != canonical or master.category_id.duplicated().any() or not master.promo_sensitivity.isin(RANGES).all():
        raise ValueError('Category master differs from canonical project schema')
    states = normalize_columns(pd.read_csv(RAW / 'store_states.csv'))
    unique(states, ['store'])
    weather = pd.read_parquet(weather_path) if weather_path.exists() else None
    if weather is not None:
        weather['date'] = dates(weather.date)
        unique(weather, ['state', 'date'])
    expected_log = pd.read_csv(log_path)
    required = set(SALES + INVENTORY + WEATHER)
    schema = pq.ParquetFile(raw_path).schema_arrow
    if not required.issubset(schema.names):
        raise ValueError(f'Missing upstream columns: {required - set(schema.names)}')
    # Exact weighted medians from a streaming histogram; no 6-million-row object frame.
    medians = streaming_discount_medians(raw_path,master)
    raw_stores = pd.read_parquet(raw_path, columns=['store']).store
    if raw_stores.isna().any() or raw_stores.mod(1).ne(0).any():
        raise ValueError('Null/noninteger store IDs require upstream correction before partitioning')
    store_ids = sorted(set(raw_stores.unique()) | set(states.store)) if not mock else sorted(raw_stores.unique())
    del raw_stores
    events_list, quarantines, validations = [], [], {}
    counts = {'input_rows': 0, 'expected_rows': 0, 'output_rows': 0, 'stockout_rows': 0, 'closed_rows': 0, 'excluded_rows': 0, 'incomplete_rows': 0, 'raw_duplicate_keys': 0,
              'weather_refreshed_rows':0,'upstream_discount_recoveries':0,'eligible_units_demand_rows':0,'zero_sales_stockout_rows':0,'partial_fulfillment_rows':0,'genuine_zero_demand_rows':0}
    profiles = {name:ProfileAccumulator() for name in ['sales_synthetic_raw','sales_category_daily','inventory_daily']}
    weather_observed = []
    writer = None
    print(f'Part B: {mode.upper()} mode, partitioning by store (25 stores per batch)', flush=True)
    try:
        for batch in [store_ids[i:i+25] for i in range(0, len(store_ids), 25)]:
            filters = [('store', 'in', batch)]
            raw = pd.read_parquet(raw_path, filters=filters)
            base = pd.read_parquet(base_path, filters=filters)
            inventory = pd.read_parquet(inv_path, filters=filters) if inv_path.exists() else None
            if inventory is not None:
                inventory['date'] = dates(inventory.date)
                profiles['inventory_daily'].update(inventory,KEY)
            profiles['sales_synthetic_raw'].update(raw,KEY)
            profiles['sales_category_daily'].update(base,KEY)
            weather_observed.append(raw[['state','date','temp_c','rain_mm','is_rainy']].drop_duplicates())
            counts['input_rows'] += len(raw)
            counts['expected_rows'] += len(base)
            counts['raw_duplicate_keys'] += int(raw.duplicated(KEY).sum())
            clean, events, quarantine, validation = clean_partition(raw, base, master, states, inventory, weather, medians)
            # Consistent physical schema between partitions, including incomplete rows.
            for col in SALES + INVENTORY + WEATHER:
                if col not in ['category_id', 'date', 'state']:
                    clean[col] = clean[col].astype('float64' if col in ['discount_pct','temp_c','rain_mm'] else 'Int64')
            for col in ['category_id', 'state']:
                clean[col] = clean[col].astype('string')
            table = pa.Table.from_pandas(clean.reset_index(drop=True), preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(staging, table.schema, compression='snappy')
            writer.write_table(table.cast(writer.schema))
            counts['output_rows'] += len(clean)
            counts['stockout_rows'] += int(clean.is_stockout.eq(1).sum())
            counts['closed_rows'] += int(clean.open.eq(0).sum())
            counts['excluded_rows'] += int(clean.exclude_from_demand_training.sum())
            counts['incomplete_rows'] += int(clean.record_incomplete.sum())
            counts['weather_refreshed_rows'] += int(clean.weather_refreshed.sum())
            counts['upstream_discount_recoveries'] += int(clean.discount_recovery_method.eq('authoritative_upstream').sum())
            counts['eligible_units_demand_rows'] += int(clean.eligible_for_units_demand_training.sum())
            counts['zero_sales_stockout_rows'] += int((clean.is_stockout.eq(1) & clean.units_sold.eq(0)).sum())
            counts['partial_fulfillment_rows'] += int((clean.is_stockout.eq(1) & clean.units_sold.gt(0)).sum())
            counts['genuine_zero_demand_rows'] += int(clean.genuine_zero_demand.sum())
            events_list.append(events)
            quarantines.append(quarantine)
            for k, v in validation.items():
                validations[k] = validations.get(k, 0) + v
            print(f'  Stores {batch[0]}-{batch[-1]}: {counts["input_rows"]:,} raw rows processed',flush=True)
    finally:
        if writer is not None:
            writer.close()
    if counts['input_rows'] != pq.ParquetFile(raw_path).metadata.num_rows:
        raise ValueError('Partition coverage did not include every raw record')
    events = pd.concat(events_list, ignore_index=True)
    quarantine = pd.concat(quarantines, ignore_index=True)
    reconciliation = reconcile(events, expected_log, quarantine)
    initial_profile = {name:p.result() for name,p in profiles.items()}
    for name,path in [('sales_synthetic_raw',raw_path),('sales_category_daily',base_path),('inventory_daily',inv_path)]:
        if path.exists():
            initial_profile[name].update({'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size})
    dump(folder/f'part_b_initial_profile{suffix}.json',initial_profile)
    reconciliation.to_csv(folder / f'error_reconciliation{suffix}.csv', index=False)
    events.to_csv(folder / f'error_detection_audit{suffix}.csv', index=False)
    events.loc[events.error_type.eq('missing_day')].to_csv(folder / f'sales_missing_days_audit{suffix}.csv', index=False)
    quarantine.to_parquet(folder / f'quarantine{suffix}.parquet', index=False)
    quarantine[KEY + ['quarantine_reason']].to_csv(folder / f'quarantine_audit{suffix}.csv', index=False)
    events.loc[~events.repaired].to_csv(folder / f'unresolved_errors{suffix}.csv', index=False)
    # Release partition frames before an independent full read-back validation.
    del raw,base,inventory,clean,table
    persisted = validate_persisted(staging,master,states,base_path,inv_path,weather)
    dump(folder/f'part_b_final_validation{suffix}.json',persisted)
    if persisted['rows'] != counts['output_rows']:
        raise ValueError('Output round-trip row count mismatch')
    if persisted['status'] != 'PASS':
        raise ValueError(f'Staged output failed full validation: {persisted["violations"]}')
    if counts['expected_rows'] != pq.ParquetFile(base_path).metadata.num_rows:
        raise ValueError('Expected source coverage was not fully processed')
    validations = persisted['violations']
    staging.replace(output)
    weather_audit = pd.concat(weather_observed,ignore_index=True).drop_duplicates()
    weather_audit['date'] = dates(weather_audit.date)
    unique(weather_audit,['state','date'])
    if weather is not None:
        weather_audit = weather_audit.merge(weather,on=['state','date'],how='left',validate='one_to_one',suffixes=('_upstream_original','_authoritative'))
        weather_audit['changed'] = pd.concat([weather_audit[f'{col}_upstream_original'].ne(weather_audit[f'{col}_authoritative']) for col in ['temp_c','rain_mm','is_rainy']],axis=1).any(axis=1)
    weather_audit.to_csv(folder/f'weather_lineage_audit{suffix}.csv',index=False)
    pd.DataFrame([{'check':k,'violations':v,'status':'PASS' if not v else 'FAIL'} for k,v in validations.items()]).to_csv(folder/f'part_b_quality_summary{suffix}.csv',index=False)
    # All records of a store were validated together before writing: global key uniqueness follows.
    log = Audit()
    rules = {'duplicate_row': ('Remove redundant exact copies, repeat after normalization', 'Preserve legitimate observations; quarantine conflicting keys'),
             'category_label': ('Canonicalize case, whitespace and separators', 'No fuzzy category changes; unknown labels quarantined'),
             'missing_day': ('Anti-join authoritative upstream keys and restore verified fields', 'Natural historical gaps are not injection errors; absent sources remain incomplete'),
             'missing_discount': ('Restore verified original upstream discount; promo-only median then sensitivity midpoint fallback', 'Percentage points; source context checked; no temporal aggregate is needed for exact recovery'),
             'negative_units': ('Verify authoritative inventory and cross-check stock balance and min(available, demand)', 'Contradictory inventory blocks recovery; never clip negative targets')}
    for i, row in enumerate(reconciliation.itertuples(), 1):
        rule, reason = rules[row.error_type]
        log.add(f'B{i:02}', row.error_type, rule, row.detected_count, row.detected_count, row.unresolved_count + row.partially_repaired_count + row.quarantined_count, reason)
    log.add('B06', 'Stockout sales training eligibility', 'Preserve stockouts; exclude censored observed sales targets', counts['stockout_rows'], counts['stockout_rows'], counts['stockout_rows'], 'Synthetic units_demand is not censored; use separate target eligibility', ([counts['stockout_rows']], [0], ['Stockout rows eligible for units_sold training without/with filter']))
    log.add('B07', 'Business-key conflicts and unknown categories', 'Quarantine unsupported records', len(quarantine), counts['raw_duplicate_keys'], 0, 'Exact duplicate removal and canonical-key validation; all quarantine rows remain auditable', ([counts['raw_duplicate_keys']], [0], ['Duplicate business keys in main data']))
    log.add('B08', 'Final validation', 'Check all domains, balances, foreign keys and training flags', len(quarantine), len(quarantine), 0, 'No invalid records accepted in clean main data; incomplete restored rows explicitly excluded')
    log.add('B09', 'Delivered weather differs from authoritative weather', 'Join verified Member 1 weather on state/date; retain original weather columns', counts['weather_refreshed_rows'],counts['weather_refreshed_rows'],0,'Delivered merge used a placeholder; source input unchanged; original values retained with weather_refreshed flag')
    log.frame().to_csv(folder / f'cleaning_log_part_b{suffix}.csv', index=False)
    a_path = OUT / 'cleaning_log_part_a.csv'
    if a_path.exists():
        combined = pd.concat([pd.read_csv(a_path), log.frame()], ignore_index=True)
        combined.to_csv(folder / 'cleaning_log_A_and_B_MOCK.csv' if mock else OUT / 'cleaning_log.csv', index=False)
    audit_charts(log, fig)
    comparison(fig / 'B09_reconciliation.png', f'{mode.upper()}: expected versus detected errors', reconciliation.expected_count, reconciliation.detected_count, reconciliation.error_type.tolist(), 'Records', ('Expected', 'Detected'))
    comparison(fig / 'B10_recovery.png', f'{mode.upper()}: repaired versus unresolved errors', reconciliation.repaired_count, reconciliation.unresolved_count + reconciliation.quarantined_count, reconciliation.error_type.tolist(), 'Records', ('Repaired', 'Unresolved / quarantined'))
    comparison(fig / 'B11_training_eligibility.png',f'{mode.upper()}: target-specific training eligibility',[counts['output_rows'],counts['output_rows']],[counts['output_rows']-counts['excluded_rows'],counts['eligible_units_demand_rows']],['Observed units_sold target','Unconstrained units_demand target'],'Rows')
    evaluation = evaluate_mock(events, output, source) if mock else None
    if evaluation is not None:
        evaluation.to_csv(folder / 'manifest_evaluation_MOCK.csv', index=False)
    summary = {'mode': mode.upper(), **counts, 'quarantine_rows': len(quarantine), 'validation': validations,
               'discount_medians_percentage_points': medians, 'reconciliation': reconciliation.to_dict('records'),
               'ground_truth_evaluation': evaluation.to_dict('records') if evaluation is not None else 'Not available: official log is aggregate only',
               'input_paths': [str(p.relative_to(ROOT)) for p in [raw_path, base_path, log_path, inv_path, weather_path] if p.exists()],
               'output_path': str(output.relative_to(ROOT)), 'duration_seconds': time.perf_counter() - start,
               'unresolved_issues': [f'{counts["incomplete_rows"]} incomplete restored records', f'{len(quarantine)} quarantined records'] if counts['incomplete_rows'] or len(quarantine) else [],
               'full_scale_real_verified': not mock and counts['expected_rows'] == 6103254}
    summary['output_metadata'] = persisted
    summary['missing_day_recovery'] = reconciliation.loc[reconciliation.error_type.eq('missing_day')].iloc[0].to_dict()
    summary['weather_changed_state_days'] = int(weather_audit.changed.sum()) if 'changed' in weather_audit else 0
    summary['unresolved_issues'] += [f'Error count discrepancy: {r.error_type}, difference={r.difference}' for r in reconciliation.itertuples() if r.difference != 0]
    dump(folder / f'part_b_quality_summary{suffix}.json', summary)
    print(f'Part B {mode.upper()} complete: {counts}; quarantine={len(quarantine)}', flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['auto', 'mock', 'real'], default='auto')
    run(parser.parse_args().mode)
